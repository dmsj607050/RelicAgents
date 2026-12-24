"""RelicWorldEnv: Stateful 3D Spatial Interactive Environment with Fast/Slow Path Routing."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from geometry.active_perception import evaluate_global_layout_physics
from geometry.fracture_patches import FragmentAnalysis, analyze_assembly, extract_object_descriptor
from geometry.orthogonal_solvers import run_orthogonal_paradigm
from .actions import ActionSpec, execute_action, generate_legal_actions
from .pomdp import ACTION_COSTS, belief_entropy, compute_belief
from .renderer import render_diagnostic_board, render_global_multiview
from .state import (
    RelicWorldState,
    CandidateHypothesis,
    EpisodeMemory,
    Snapshot,
    compute_conflict_map,
    copy_poses,
    diagnose_state,
    plan_active_subgoal,
)


@dataclass
class RelicWorldConfig:
    """Environment configuration (thresholds calibrated strictly on dev_train / official_train)."""
    max_steps: int = 5
    max_vlm_calls: int = 3
    cost_lambda: float = 0.08
    beta_phys: float = 2.5
    beta_vlm: float = 1.2
    tile_size: int = 336
    beam_width: int = 8
    keep: int = 5
    refine_steps: int = 4
    # Fast-path early settlement thresholds (aligned with pipeline_v2._diagnose_failure)
    fast_sealed_thresh: float = 0.58
    fast_intrusion_thresh: float = 0.12
    fast_outlier_thresh: float = 0.15
    fast_margin_thresh: float = 0.25
    fast_entropy_thresh: float = 0.35
    seed: int = 42


class RelicWorldEnv:
    """Gym-like stateful 3D interactive environment for 2-20 fragment rigid reassembly.

    Key properties:
      - Holds raw trimesh.Trimesh dictionary in state for exact mesh_plane cross-sections.
      - Runs RelicGeometry unified_fracture in reset(); high-confidence self-consistent assemblies settle
        immediately on the fast path with zero VLM / zero extra solver overhead.
      - Unresolved / intrusion / unsealed / symmetry-tie assemblies enter the slow path with
        multi-modal spatial observations, structured discrete repair actions, and snapshot rollback.
    """

    def __init__(self, config: Optional[RelicWorldConfig] = None):
        self.config = config or RelicWorldConfig()
        self.state: Optional[RelicWorldState] = None

    def reset(
        self,
        meshes: Dict[str, trimesh.Trimesh],
        *,
        precomputed_analyses: Optional[Dict[str, FragmentAnalysis]] = None,
        solver_cache: Optional[Dict[str, Tuple[List[Dict], Dict, float]]] = None,
        render_initial_obs: bool = False,
    ) -> Tuple[Dict, Dict]:
        """Initialize episode: Geometry Agent + RelicGeometry unified_fracture fast-path check."""
        t0 = time.perf_counter()
        analyses = precomputed_analyses if precomputed_analyses is not None else analyze_assembly(meshes, seed=self.config.seed)
        phi = extract_object_descriptor(analyses)
        anchor = max(analyses.keys(), key=lambda k: analyses[k].area)
        scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
        tau = max(scale / 38.0, 1e-4)
        trees = {
            k: (cKDTree(a.fracture_pts), cKDTree(a.surface_pts), cKDTree(a.intact_pts))
            for k, a in analyses.items()
        }

        # Fast-path RelicGeometry geometry kernel
        if solver_cache is not None and "unified_fracture" in solver_cache:
            cands_raw, uf_em, uf_sec = solver_cache["unified_fracture"]
            cands = [dict(c) for c in cands_raw]
        else:
            cands, uf_em, uf_sec = run_orthogonal_paradigm(
                "unified_fracture",
                analyses,
                seed=self.config.seed,
                beam_width=self.config.beam_width,
                keep=self.config.keep,
                refine_steps=self.config.refine_steps,
            )
            if solver_cache is not None:
                solver_cache["unified_fracture"] = ([dict(c) for c in cands], uf_em, uf_sec)

        if not cands:
            raise RuntimeError("RelicGeometry unified_fracture produced no candidates in RelicWorldEnv.reset()")

        pool: List[CandidateHypothesis] = []
        for idx, c in enumerate(cands):
            poses = copy_poses(c["poses"])
            phys = evaluate_global_layout_physics(analyses, poses, trees=trees)
            pool.append(CandidateHypothesis(
                cand_id=idx,
                poses=poses,
                physics=phys,
                method=str(c.get("method", "unified_fracture")),
                source_action="init_geometry",
                parent_id=None,
                is_out_of_pool=False,
                vlm_score=0.0,
                raw_score=float(c.get("raw_score", phys["utility"])),
            ))

        # Sort initial pool by physical utility descending and assign sequential IDs
        pool.sort(key=lambda h: -float(h.physics["utility"]))
        for idx, h in enumerate(pool):
            h.cand_id = idx

        incumbent_id = 0
        belief = compute_belief(pool, beta_phys=self.config.beta_phys, beta_vlm=self.config.beta_vlm)
        cm = compute_conflict_map(analyses, pool[incumbent_id].poses, pool[incumbent_id].physics, tau=tau, stride=2)
        diag = diagnose_state(
            analyses, pool, incumbent_id, cm, belief, anchor, scale,
            fast_sealed_thresh=self.config.fast_sealed_thresh,
            fast_intrusion_thresh=self.config.fast_intrusion_thresh,
            fast_outlier_thresh=self.config.fast_outlier_thresh,
            fast_margin_thresh=self.config.fast_margin_thresh,
            fast_entropy_thresh=self.config.fast_entropy_thresh,
        )

        snap0 = Snapshot(
            snap_id=0,
            step=0,
            incumbent_id=incumbent_id,
            poses=copy_poses(pool[incumbent_id].poses),
            utility=float(pool[incumbent_id].physics["utility"]),
            belief=belief.copy(),
            note="initial_geometry_incumbent",
        )

        subgoal0 = plan_active_subgoal(analyses, pool[incumbent_id].physics, cm, diag, anchor)
        mem0 = EpisodeMemory(locked_core=list(subgoal0.locked_core_frags))

        route = "slow_path" if diag.needs_interaction else "fast_path"
        self.state = RelicWorldState(
            meshes=meshes,
            analyses=analyses,
            phi=phi,
            trees=trees,
            anchor=anchor,
            scale=scale,
            tau=tau,
            edge_cache={"unified_fracture": uf_em},
            pool=pool,
            incumbent_id=incumbent_id,
            belief=belief,
            snapshots=[snap0],
            diagnostic=diag,
            conflict_map=cm,
            route=route,
            step_count=0,
            vlm_calls_used=0,
            budget_spent=0.0,
            history=[],
            tried_actions=set(),
            subgoal=subgoal0,
            memory=mem0,
        )

        done = (route == "fast_path")
        legal = [] if done else generate_legal_actions(self.state, cost_lambda=self.config.cost_lambda)
        # On-demand active perception: reset() provides ONLY a lightweight 2-view global overview
        # (never dumps cross-section or conflict map upfront unless explicitly requested via OBSERVE_*)
        overview_img = (
            render_global_multiview(
                analyses, pool[incumbent_id].poses, views=((0.0, 82.0), (65.0, 24.0)), size=280, show_ids=True
            )
            if (render_initial_obs and not done)
            else None
        )
        obs = {
            "route": route,
            "done": done,
            "step": 0,
            "incumbent_id": incumbent_id,
            "incumbent_utility": float(pool[incumbent_id].physics["utility"]),
            "diagnostic": diag,
            "belief": belief.copy(),
            "belief_entropy": belief_entropy(belief),
            "legal_actions": legal,
            "overview_image": overview_img,
            "diagnostic_image": overview_img,
        }
        info = {
            "reset_seconds": float(time.perf_counter() - t0),
            "geometry_seconds": float(uf_sec),
            "initial_pool_size": len(pool),
            "route": route,
        }
        return obs, info

    def update_vlm_evidence(self, cand_a_id: int, cand_b_id: int, counterbalanced_margin: float) -> None:
        """Incorporate order-counterbalanced VLM log-odds evidence into belief b_t(h).

        Positive margin favors cand_a; negative margin favors cand_b.
        """
        assert self.state is not None
        delta = float(np.clip(counterbalanced_margin, -4.0, 4.0))
        self.state.pool[cand_a_id].vlm_score += 0.5 * delta
        self.state.pool[cand_b_id].vlm_score -= 0.5 * delta
        self.state.vlm_calls_used += 1
        self.state.belief = compute_belief(
            self.state.pool, beta_phys=self.config.beta_phys, beta_vlm=self.config.beta_vlm
        )

    def step(
        self,
        action: ActionSpec,
        *,
        render_next_obs: bool = False,
    ) -> Tuple[Dict, float, bool, Dict]:
        """Execute one structured discrete action and advance the POMDP state."""
        if self.state is None:
            raise RuntimeError("Call reset() before step()")
        st = self.state
        prev_util = float(st.incumbent.physics["utility"])

        exec_res = execute_action(st, action, tile_size=self.config.tile_size)
        st.step_count += 1
        step_cost = float(ACTION_COSTS.get(action.action_type, 0.2))
        st.budget_spent += step_cost

        # Recompute belief, conflict map, and diagnosis
        st.belief = compute_belief(st.pool, beta_phys=self.config.beta_phys, beta_vlm=self.config.beta_vlm)
        st.conflict_map = compute_conflict_map(
            st.analyses, st.incumbent.poses, st.incumbent.physics, tau=st.tau, stride=2
        )
        st.diagnostic = diagnose_state(
            st.analyses, st.pool, st.incumbent_id, st.conflict_map, st.belief, st.anchor, st.scale,
            fast_sealed_thresh=self.config.fast_sealed_thresh,
            fast_intrusion_thresh=self.config.fast_intrusion_thresh,
            fast_outlier_thresh=self.config.fast_outlier_thresh,
            fast_margin_thresh=self.config.fast_margin_thresh,
            fast_entropy_thresh=self.config.fast_entropy_thresh,
        )
        st.subgoal = plan_active_subgoal(
            st.analyses, st.incumbent.physics, st.conflict_map, st.diagnostic, st.anchor
        )
        st.memory.locked_core = list(st.subgoal.locked_core_frags)
        if action.action_type.startswith("OBSERVE_"):
            st.memory.observations.append({
                "step": st.step_count,
                "modality": action.action_type,
                "pair": str(action.params.get("pair", "")),
                "plane": str(action.params.get("plane_mode", "")),
                "failure_ctx": st.diagnostic.primary_failure,
            })

        new_util = float(st.incumbent.physics["utility"])
        reward = float((new_util - prev_util) - self.config.cost_lambda * step_cost)
        done = bool(exec_res["done"] or st.step_count >= self.config.max_steps)

        st.history.append({
            "step": st.step_count,
            "action_type": action.action_type,
            "signature": action.signature,
            "pomdp_gain": action.pomdp_gain,
            "pomdp_cost": step_cost,
            "new_candidates": exec_res["new_candidates"],
            "incumbent_id": st.incumbent_id,
            "incumbent_method": st.incumbent.method,
            "prev_utility": prev_util,
            "new_utility": new_util,
            "reward": reward,
            "seconds": exec_res["seconds"],
            "note": exec_res["note"],
        })

        legal = [] if done else generate_legal_actions(st, cost_lambda=self.config.cost_lambda)
        obs = {
            "route": st.route,
            "done": done,
            "step": st.step_count,
            "incumbent_id": st.incumbent_id,
            "incumbent_utility": new_util,
            "diagnostic": st.diagnostic,
            "belief": st.belief.copy(),
            "belief_entropy": belief_entropy(st.belief),
            "legal_actions": legal,
            "action_image": exec_res["image"],
            "action_image_rev": exec_res["image_rev"],
            "focus_pair": exec_res["focus_pair"],
            "new_candidates": exec_res["new_candidates"],
            "diagnostic_image": (
                render_diagnostic_board(st, tile_size=self.config.tile_size)
                if (render_next_obs and not done and exec_res["image"] is None)
                else exec_res["image"]
            ),
        }
        info = {
            "seconds": exec_res["seconds"],
            "note": exec_res["note"],
            "pool_size": len(st.pool),
            "n_out_of_pool": sum(1 for h in st.pool if h.is_out_of_pool),
            "vlm_calls_used": st.vlm_calls_used,
            "config": asdict(self.config),
        }
        return obs, reward, done, info

    def export_result(self) -> Dict:
        """Export final episode summary including final poses, pool, and trajectory."""
        if self.state is None:
            raise RuntimeError("No active episode")
        st = self.state
        inc = st.incumbent
        return {
            "poses": copy_poses(inc.poses),
            "selected_cand_id": inc.cand_id,
            "selected_method": inc.method,
            "source_action": inc.source_action,
            "is_out_of_pool": inc.is_out_of_pool,
            "route": st.route,
            "anchor": st.anchor,
            "physics": {k: v for k, v in inc.physics.items() if k != "pair_scores"},
            "steps_used": st.step_count,
            "vlm_calls_used": st.vlm_calls_used,
            "budget_spent": st.budget_spent,
            "pool_size": len(st.pool),
            "n_out_of_pool": sum(1 for h in st.pool if h.is_out_of_pool),
            "pool": [
                {
                    "cand_id": h.cand_id,
                    "method": h.method,
                    "source_action": h.source_action,
                    "is_out_of_pool": h.is_out_of_pool,
                    "utility": float(h.physics["utility"]),
                    "sealed_ratio": float(h.physics["sealed_ratio"]),
                    "intrusion": float(h.physics["intrusion"]),
                    "connected": int(h.physics["connected"]),
                    "vlm_score": float(h.vlm_score),
                    "poses": h.poses,
                }
                for h in st.pool
            ],
            "history": list(st.history),
        }
