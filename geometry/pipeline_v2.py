"""BronzeAgents v2: Unified 2-20 fragment multi-agent closed-loop controller with Table 4 ablations.

Implements Algorithm 1 from the ICML manuscript:
  1. Geometry Agent: label-free fracture-patch analysis, phi(F), precondition verification V_j(F).
  2. Assembly Agent: executable knowledge-base retrieval / composition -> candidate pool H_0.
  3. Critic Agent: anonymous comparison with active spatial perception & counterbalanced VLM.
  4. Closed-Loop Controller: bounded cross-family re-exploration + rollback protection + freeze.
  5. Frozen-Pool Replay: isolates perception/review selection ablations on identical pools.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh

from .active_perception import compare_candidates, evaluate_global_layout_physics
from .fracture_patches import FragmentAnalysis, analyze_assembly, extract_object_descriptor
from .knowledge_base import ExecutableKnowledgeBase
from .scalable_graph import assemble_pose_graph
from .solver_families import SOLVER_REGISTRY, merge_edge_maps, run_solver_family


@dataclass
class PipelineConfig:
    kb_mode: str = "full"               # 'none' | 'programs' | 'full'
    perception_mode: str = "active"     # 'random' | 'fixed' | 'active'
    review_mode: str = "multi"          # 'single' | 'multi'
    enable_cross_family: bool = True
    enable_rollback: bool = True
    beam_width: int = 8
    keep: int = 5
    refine_steps: int = 4
    max_revisions: int = 2
    cost_lambda: float = 0.0005
    seed: int = 42


def _build_pair_trees(analyses: Dict[str, FragmentAnalysis]):
    from scipy.spatial import cKDTree
    return {
        k: (cKDTree(a.fracture_pts), cKDTree(a.surface_pts), cKDTree(a.intact_pts))
        for k, a in analyses.items()
    }


def _diagnose_failure(phys: Dict, n_parts: int) -> Tuple[bool, str, List[str]]:
    """Diagnose concrete failure type on incumbent layout for failure-driven KB retrieval."""
    reasons = []
    if phys["connected"] < n_parts:
        reasons.append(f"disconnected({phys['connected']}/{n_parts})")
    if phys.get("outlier_penalty", 0.0) > 0.15:
        reasons.append(f"outlier_gap({phys.get('max_gap_norm', 0.0):.2f})")
    if phys["intrusion"] > 0.12:
        reasons.append(f"intrusion({phys['intrusion']:.3f})")
    if phys.get("sealed_ratio", 0.0) < 0.58:
        reasons.append(f"unsealed({phys.get('sealed_ratio', 0.0):.2f})")

    if not reasons:
        return False, "none", []
    if phys["connected"] < n_parts or phys.get("sealed_ratio", 0.0) < 0.58 or phys.get("outlier_penalty", 0.0) > 0.15:
        return True, "unsealed_or_disconnected", reasons
    if phys["intrusion"] > 0.12:
        return True, "intrusion", reasons
    return True, "symmetry_ambiguity", reasons


def select_from_pool(
    analyses: Dict[str, FragmentAnalysis],
    pool: Sequence[Dict],
    *,
    perception_mode: str = "active",
    review_mode: str = "multi",
    vlm_model=None,
    trees: Optional[Dict] = None,
    save_dir: Optional[Path] = None,
    stage_prefix: str = "select",
    seed: int = 42,
) -> Tuple[Dict, Dict, List[Dict]]:
    """Select the best candidate from a frozen candidate pool under specified perception & review modes."""
    if not pool:
        raise ValueError("Candidate pool is empty")
    if trees is None:
        trees = _build_pair_trees(analyses)

    # Precompute physical metrics for every candidate in the pool
    phys_list = [
        c["physics"] if "physics" in c else evaluate_global_layout_physics(analyses, c["poses"], trees=trees)
        for c in pool
    ]
    for c, ph in zip(pool, phys_list):
        c["physics"] = ph

    # Single-role self-review ablation: trusts the assembly solver's own raw top-1 score without independent critic
    if review_mode == "single" or len(pool) == 1:
        best_idx = int(np.argmax([c.get("score", 0.0) for c in pool]))
        return pool[best_idx], phys_list[best_idx], [{
            "stage": f"{stage_prefix}_single_self",
            "chosen_idx": best_idx,
            "method": pool[best_idx].get("method"),
            "basis": "assembly_self_score",
        }]

    # Multi-role independent Critic: rank top-3 by physical utility + pairwise active comparison tournament
    order = sorted(range(len(pool)), key=lambda i: -phys_list[i]["utility"])
    shortlist = order[: min(3, len(order))]
    inc_idx = shortlist[0]
    decisions = []

    for round_i, chal_idx in enumerate(shortlist[1:]):
        cmp_res = compare_candidates(
            analyses,
            pool[inc_idx],
            pool[chal_idx],
            phys_a=phys_list[inc_idx],
            phys_b=phys_list[chal_idx],
            perception_mode=perception_mode,
            vlm_model=vlm_model,
            save_dir=save_dir,
            stage=f"{stage_prefix}_r{round_i}",
            seed=seed + round_i,
        )
        winner_local = cmp_res["winner"]
        prev_idx = inc_idx
        if winner_local == 1:
            inc_idx = chal_idx
        decisions.append({
            "stage": f"{stage_prefix}_r{round_i}",
            "inc_idx": prev_idx,
            "chal_idx": chal_idx,
            "winner_idx": inc_idx,
            "margin": cmp_res["margin"],
            "basis": cmp_res["basis"],
            "seam_pair": cmp_res["seam_probe"]["pair"],
            "vlm_used": cmp_res["vlm_detail"] is not None,
        })

    return pool[inc_idx], phys_list[inc_idx], decisions


def run_bronze_pipeline(
    meshes: Dict[str, trimesh.Trimesh],
    kb: ExecutableKnowledgeBase,
    config: PipelineConfig,
    *,
    vlm_model=None,
    save_dir: Optional[Path] = None,
    precomputed_analyses: Optional[Dict[str, FragmentAnalysis]] = None,
    solver_cache: Optional[Dict[str, Tuple[List[Dict], Dict, float]]] = None,
) -> Dict:
    """Execute the full BronzeAgents v2 closed-loop pipeline on 2..20+ fragments."""
    t0 = time.perf_counter()
    trace: List[Dict] = []
    sim_solver_sec = 0.0

    def _exec_solver(sid: str, seed_val: int):
        nonlocal sim_solver_sec
        if solver_cache is not None and sid in solver_cache:
            cands_raw, em, sec = solver_cache[sid]
            sim_solver_sec += sec
            # Shallow copy dicts so physics cache doesn't cross-contaminate across ablations
            return [dict(c) for c in cands_raw], em, sec
        cands, em, sec = run_solver_family(
            sid, analyses, seed=seed_val, beam_width=config.beam_width, keep=config.keep, refine_steps=config.refine_steps
        )
        if solver_cache is not None:
            solver_cache[sid] = ([dict(c) for c in cands], em, sec)
        return cands, em, sec

    # 1. Geometry Agent: label-free fracture-patch analysis & morphological descriptor phi(F)
    analyses = precomputed_analyses if precomputed_analyses is not None else analyze_assembly(meshes, seed=config.seed)
    phi = extract_object_descriptor(analyses)
    anchor = max(analyses.keys(), key=lambda k: analyses[k].area)
    trees = _build_pair_trees(analyses)

    # 2. Knowledge Base retrieval & precondition verification
    plan = kb.plan_solvers(phi, kb_mode=config.kb_mode, cost_lambda=config.cost_lambda)
    trace.append({"role": "geometry", "phi": phi, "plan": plan})

    # 3. Assembly Agent: run primary solver(s)
    executed_edges: Dict[str, Dict] = {}
    primary_pool: List[Dict] = []
    for sid in plan["primary_solvers"]:
        cands, em, sec = _exec_solver(sid, config.seed)
        executed_edges[sid] = em
        primary_pool.extend(cands)
        trace.append({"role": "assembly", "stage": "primary", "solver": sid, "n_cands": len(cands), "seconds": sec})

    # If KB composed 2 primary complementary solvers, also assemble their fused edge graph!
    if len(plan["primary_solvers"]) >= 2:
        t_fus = time.perf_counter()
        fused_em = merge_edge_maps([executed_edges[s] for s in plan["primary_solvers"]], analyses, keep_per_pair=8)
        fused_cands = assemble_pose_graph(
            analyses, fused_em, anchor=anchor, beam_width=config.beam_width, keep=config.keep,
            refine_steps=config.refine_steps, method_name="+".join(plan["primary_solvers"]),
        )
        primary_pool.extend(fused_cands)
        trace.append({
            "role": "assembly", "stage": "primary_compose", "solvers": plan["primary_solvers"],
            "n_cands": len(fused_cands), "seconds": float(time.perf_counter() - t_fus),
        })

    if not primary_pool:
        raise RuntimeError("Primary solvers produced no candidates")

    # 4. Initial Critic Selection on primary pool
    inc, inc_phys, init_dec = select_from_pool(
        analyses, primary_pool,
        perception_mode=config.perception_mode,
        review_mode=config.review_mode,
        vlm_model=vlm_model,
        trees=trees,
        save_dir=save_dir,
        stage_prefix="init",
        seed=config.seed,
    )
    trace.append({"role": "critic", "stage": "initial_review", "decisions": init_dec, "inc_method": inc["method"], "inc_utility": inc_phys["utility"]})

    all_pool = list(primary_pool)

    # 5. Bounded Closed-Loop Failure-Driven Cross-Family Re-Exploration + Strict Rollback Guard
    revisions_used = 0
    tried_solvers = list(plan["primary_solvers"])
    needs_rev, failure_type, rev_reasons = _diagnose_failure(inc_phys, len(analyses))

    if needs_rev and config.enable_cross_family:
        while revisions_used < config.max_revisions:
            if config.kb_mode == "full":
                fb_sid = kb.retrieve_for_failure(failure_type, phi, tried_solvers)
            else:
                rem = [s for s in plan["fallback_solvers"] if s not in tried_solvers]
                fb_sid = rem[0] if rem else None
            if fb_sid is None:
                break

            revisions_used += 1
            tried_solvers.append(fb_sid)

            # Targeted bridge repair when only a subset of fragments are unsealed (fast & surgical!)
            unsealed = inc_phys.get("unsealed_frags", [])
            keys_all = sorted(analyses.keys(), key=int)
            use_targeted = (
                solver_cache is None
                and failure_type == "unsealed_or_disconnected"
                and 0 < len(unsealed) < len(keys_all) - 1
                and len(keys_all) >= 6
            )
            if use_targeted:
                t_pairs = set()
                for u in unsealed:
                    for v in keys_all:
                        if u != v:
                            t_pairs.add((u, v) if int(u) < int(v) else (v, u))
                fb_cands, fb_em, fb_sec = run_solver_family(
                    fb_sid, analyses, seed=config.seed + revisions_used,
                    beam_width=config.beam_width, keep=config.keep, refine_steps=config.refine_steps,
                    target_pairs=t_pairs,
                )
            else:
                fb_cands, fb_em, fb_sec = _exec_solver(fb_sid, config.seed + revisions_used)
            executed_edges[fb_sid] = fb_em

            # Cross-family exploration: keep independent clean graph from fb_sid, and ONLY fuse
            # high-confidence edges (min_frac_support=0.72, low intrusion) to prevent noisy edge pollution!
            base_ems = [executed_edges[s] for s in plan["primary_solvers"] if s in executed_edges]
            comp_em = merge_edge_maps(base_ems + [fb_em], analyses, keep_per_pair=8, min_frac_support=0.72)
            comp_cands = assemble_pose_graph(
                analyses, comp_em, anchor=anchor, beam_width=config.beam_width, keep=max(2, config.keep - 2),
                refine_steps=config.refine_steps, method_name=f"{plan['primary_solvers'][0]}+{fb_sid}",
            ) if comp_em else []
            new_batch = (comp_cands if use_targeted else (fb_cands + comp_cands))
            all_pool.extend(new_batch)

            if not new_batch:
                continue

            chal, chal_phys, chal_dec = select_from_pool(
                analyses, new_batch,
                perception_mode=config.perception_mode,
                review_mode=config.review_mode,
                vlm_model=vlm_model,
                trees=trees,
                save_dir=save_dir,
                stage_prefix=f"rev{revisions_used}",
                seed=config.seed + 100 * revisions_used,
            )

            if config.enable_rollback:
                # Strict Outlier & Compactness Guard + Independent Critic Comparison
                outlier_veto = (
                    chal_phys.get("outlier_penalty", 0.0) > inc_phys.get("outlier_penalty", 0.0) + 0.12
                    or chal_phys["connected"] < inc_phys["connected"]
                )
                cmp_res = compare_candidates(
                    analyses, inc, chal,
                    phys_a=inc_phys, phys_b=chal_phys,
                    perception_mode=config.perception_mode,
                    vlm_model=vlm_model,
                    save_dir=save_dir,
                    stage=f"rollback_check_{revisions_used}",
                    seed=config.seed + 200 * revisions_used,
                )
                accepted = (
                    (not outlier_veto)
                    and (cmp_res["winner"] == 1)
                    and (chal_phys["utility"] > inc_phys["utility"] + 0.25)
                )
                if accepted:
                    inc, inc_phys = chal, chal_phys
                    action = "accept_revision"
                else:
                    action = "rollback_outlier_veto" if outlier_veto else "rollback_to_incumbent"
                trace.append({
                    "role": "controller",
                    "stage": f"revision_{revisions_used}",
                    "failure_type": failure_type,
                    "trigger_reasons": rev_reasons,
                    "fallback_solver": fb_sid,
                    "targeted_bridge": use_targeted,
                    "seconds": fb_sec,
                    "action": action,
                    "margin": cmp_res["margin"],
                    "inc_utility": inc_phys["utility"],
                    "chal_utility": chal_phys["utility"],
                })
            else:
                inc, inc_phys = chal, chal_phys
                trace.append({
                    "role": "controller",
                    "stage": f"revision_{revisions_used}",
                    "failure_type": failure_type,
                    "trigger_reasons": rev_reasons,
                    "fallback_solver": fb_sid,
                    "seconds": fb_sec,
                    "action": "overwrite_no_rollback",
                    "inc_utility": inc_phys["utility"],
                })

            needs_rev, failure_type, rev_reasons = _diagnose_failure(inc_phys, len(analyses))
            if not needs_rev:
                break

    verdict = "accepted" if not needs_rev else "unresolved"
    return {
        "poses": inc["poses"],
        "selected_method": inc["method"],
        "verdict": verdict,
        "unresolved_reasons": rev_reasons,
        "physics": {k: v for k, v in inc_phys.items() if k != "pair_scores"},
        "anchor": anchor,
        "phi": phi,
        "plan": plan,
        "primary_pool": primary_pool,
        "all_pool": all_pool,
        "revisions_used": revisions_used,
        "seconds": float(time.perf_counter() - t0 + sim_solver_sec),
        "config": asdict(config),
        "trace": trace,
    }
