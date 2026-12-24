"""Hierarchical Action Space combining On-Demand Active Perception & Composable Geometric Ops.

Three clean action tiers:
  1. On-Demand Active Perception (agent decides When / What / Why to observe):
       - OBSERVE_SEAM_ZOOM(pair)
       - OBSERVE_CROSS_SECTION(pair, plane_mode)
       - OBSERVE_CONFLICT_MAP(focus_frags)
  2. Composable Geometric Operations (wraps existing RelicGeometry solvers via ops.py — no solver rewrite):
       - ESTIMATE_AXIS(frags)
       - MATCH_FRACTURE_PAIR(pair, matcher)
       - REPLACE_ADJACENCY(pair, alt_rank)
       - LOCAL_ICP_ALIGN(frag_id)
       - REARRANGE_SUBASSEMBLY(frags, strategy='flip_180'|'axial_ring'|'coplanar_jigsaw')
       - REGENERATE_ASSEMBLY(target_frags)
  3. State Management:
       - ADOPT_BRANCH(cand_id)
       - ROLLBACK_SNAPSHOT(snap_id)
       - COMMIT_AND_STOP()

Legacy action names (REPAIR_LOCAL_SEAM, FLIP_SYMMETRIC_SHARD, INVOKE_AXIAL_RING,
INVOKE_COPLANAR_JIGSAW, TARGETED_BRIDGE_REPAIR, INSPECT_SEAM, SLICE_SEAM, COMPARE_BRANCHES)
remain supported as clean aliases so all existing tests & ablations continue working.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional

from geometry.knowledge_base import verify_preconditions
from .ops import (
    op_chained_compose,
    op_estimate_axis,
    op_local_icp_align,
    op_locked_subassembly_repair,
    op_match_fracture_pair,
    op_rearrange_subassembly,
    op_regenerate_assembly,
    op_replace_adjacency,
)
from .pomdp import score_action_utility
from .renderer import (
    render_branch_comparison_board,
    render_cross_section_slice,
    render_diagnostic_board,
    render_seam_closeup,
    render_semantic_conflict_view,
)
from .state import RelicWorldState, Snapshot, copy_poses


@dataclass
class ActionSpec:
    """One structured discrete action in the RelicWorld legal menu."""
    action_type: str
    params: Dict = field(default_factory=dict)
    description: str = ""
    pomdp_gain: float = 0.0
    pomdp_cost: float = 0.0
    pomdp_score: float = 0.0

    @property
    def signature(self) -> str:
        items = sorted((k, str(v)) for k, v in self.params.items())
        return f"{self.action_type}({','.join(f'{k}={v}' for k, v in items)})"


def generate_legal_actions(
    state: RelicWorldState,
    *,
    cost_lambda: float = 0.08,
    include_obs_actions: bool = True,
    include_repair_actions: bool = True,
) -> List[ActionSpec]:
    """Generate the compact, precondition-filtered legal action menu A(s_t)."""
    actions: List[ActionSpec] = []
    diag = state.diagnostic
    keys = sorted(state.analyses.keys(), key=int)
    worst_pair = diag.worst_pairs[0] if diag.worst_pairs else (keys[0], keys[1])

    def _add(atype: str, params: Dict, desc: str):
        spec = ActionSpec(action_type=atype, params=params, description=desc)
        if spec.signature in state.tried_actions and atype not in ("ADOPT_BRANCH", "ROLLBACK_SNAPSHOT", "COMMIT_AND_STOP"):
            return
        sc = score_action_utility(state, atype, params, cost_lambda=cost_lambda)
        spec.pomdp_gain = sc["gain"]
        spec.pomdp_cost = sc["cost"]
        spec.pomdp_score = sc["net_score"]
        actions.append(spec)

    # 1. On-Demand Active Perception actions (P2.1: multi-target pairs + dual orthogonal cut planes!)
    if include_obs_actions:
        _add("OBSERVE_SEAM_ZOOM", {"pair": worst_pair},
             f"Zoom into primary contested seam {worst_pair} to inspect local fracture contact")
        _add("OBSERVE_CROSS_SECTION", {"pair": worst_pair, "plane_mode": "normal"},
             f"Cut exact 2D mesh cross-section (normal plane) through {worst_pair} to expose penetration/wall step-off")
        _add("OBSERVE_CROSS_SECTION", {"pair": worst_pair, "plane_mode": "orthogonal"},
             f"Cut orthogonal 2D mesh cross-section through {worst_pair} along wall thickness")
        _add("OBSERVE_CONFLICT_MAP", {"focus_frags": list(worst_pair)},
             f"Render 4-channel semantic conflict map (green=sealed, amber=gap, red=penetration)")
        if len(diag.worst_pairs) >= 2:
            p2 = diag.worst_pairs[1]
            _add("OBSERVE_SEAM_ZOOM", {"pair": p2},
                 f"Zoom into secondary contested seam {p2} to verify alternative conflict region")
            _add("OBSERVE_CROSS_SECTION", {"pair": p2, "plane_mode": "normal"},
                 f"Cut exact 2D mesh cross-section through secondary contested seam {p2}")

    # 2. Composable Geometric Operations (ops.py wrapping existing RelicGeometry solvers + P3.1 locked core + P3.2 chains)
    if include_repair_actions:
        # Target shard for local ICP / flip
        target_frag = (
            diag.intrusion_frags[0] if diag.intrusion_frags
            else (diag.unsealed_frags[0] if diag.unsealed_frags
                  else (worst_pair[1] if worst_pair[1] != state.anchor else worst_pair[0]))
        )
        n_core = len(state.subgoal.locked_core_frags) if state.subgoal is not None else 1

        # (a) Axis estimation (diagnostic prerequisite for axial rearrangement)
        if "axis_report" not in state.edge_cache:
            _add("ESTIMATE_AXIS", {},
                 "Estimate rotational symmetry axis consistency across fragments before axial rearrangement")

        # (b) Targeted fracture pair matching -> injects new edges into working graph
        _add("MATCH_FRACTURE_PAIR", {"pair": worst_pair, "matcher": "all"},
             f"Run targeted planar/partial/ribbon/3D fracture matchers on {worst_pair} and update working graph")

        # (c) Adjacency replacement with pose-graph propagation
        _add("REPLACE_ADJACENCY", {"pair": worst_pair, "alt_rank": 1},
             f"Down-weight current seam {worst_pair}, replace with alternative edge & propagate pose graph")

        # (d) P3.1 Locked Subassembly Repair (preserves sealed core on multi-part assemblies!)
        if n_core >= 2 and len(keys) >= 4:
            _add("LOCKED_SUBASSEMBLY_REPAIR", {"strategy": "bridge"},
                 f"Lock sealed core ({n_core} parts) rigidly and attach remaining free shards via bridge search")

        # (e) P3.2 Chained Composable Operations & Subassembly Rearrangements
        ax_chk = verify_preconditions("anchor_axial_ring", state.phi)
        if ax_chk["status"] != "contradicted":
            _add("CHAINED_COMPOSE", {"chain_type": "axis_to_axial"},
                 f"Chain ESTIMATE_AXIS -> locked multi-anchor axial_ring ({ax_chk['reason']})")
            _add("REARRANGE_SUBASSEMBLY", {"frags": list(diag.unsealed_frags[:4]), "strategy": "axial_ring"},
                 f"Rearrange curved vessel via multi-anchor axial ring ({ax_chk['reason']})")

        cj_chk = verify_preconditions("coplanar_jigsaw", state.phi)
        if cj_chk["status"] != "contradicted" or (
            diag.primary_failure == "intrusion" and state.phi.get("median_thinness", 0.5) < 0.35
        ):
            _add("CHAINED_COMPOSE", {"chain_type": "coplanar_locked"},
                 f"Chain coplanar 2D jigsaw non-overlap with sealed-core locking ({cj_chk['reason']})")
            _add("REARRANGE_SUBASSEMBLY", {"frags": list(diag.unsealed_frags[:4]), "strategy": "coplanar_jigsaw"},
                 f"Rearrange flat plate/mirror via coplanar 2D jigsaw non-overlap ({cj_chk['reason']})")

        _add("REARRANGE_SUBASSEMBLY", {"frags": [target_frag], "strategy": "flip_180"},
             f"Flip shard #{target_frag} by 180 deg around seam/axis & propagate pose graph")

        if (diag.unsealed_frags or diag.primary_failure in ("disconnected", "unsealed", "outlier")) and len(keys) >= 3:
            _add("CHAINED_COMPOSE", {"chain_type": "match_to_locked"},
                 f"Chain MATCH_FRACTURE_PAIR on {diag.worst_pairs[:2]} -> locked-core bridge attachment")
            t_frags = list(diag.unsealed_frags[:4]) if diag.unsealed_frags else list(worst_pair)
            _add("REGENERATE_ASSEMBLY", {"target_frags": t_frags},
                 f"Regenerate global assembly with targeted partial/ribbon/3D bridges for shards {t_frags}")

        _add("LOCAL_ICP_ALIGN", {"frag_id": target_frag},
             f"Tighten shard #{target_frag} via local opposing-normal fracture ICP & joint refinement")

    # 3. State Management
    if diag.runner_up_id is not None:
        _add("ADOPT_BRANCH", {"cand_id": diag.runner_up_id},
             f"Adopt runner-up branch #{diag.runner_up_id} (U={state.pool[diag.runner_up_id].physics['utility']:.2f})")

    if len(state.snapshots) >= 2:
        best_snap = max(state.snapshots[:-1], key=lambda s: s.utility)
        if best_snap.incumbent_id != state.incumbent_id:
            _add("ROLLBACK_SNAPSHOT", {"snap_id": best_snap.snap_id},
                 f"Rollback to snapshot #{best_snap.snap_id} (U={best_snap.utility:.2f})")

    _add("COMMIT_AND_STOP", {}, "Accept current incumbent layout and finish episode")
    return actions


def select_diverse_op_menu(
    legal: List[ActionSpec],
    *,
    max_ops: int = 5,
    deprioritize_types: Optional[set] = None,
) -> List[ActionSpec]:
    """Select a paradigm-diverse, POMDP-ranked composable op menu so axial_ring, coplanar_jigsaw,
    flip_180, and REGENERATE_ASSEMBLY are NEVER silently truncated by low-level ops.
    """
    depri = deprioritize_types or set()
    op_types = {
        "LOCKED_SUBASSEMBLY_REPAIR", "CHAINED_COMPOSE",
        "REPLACE_ADJACENCY", "REARRANGE_SUBASSEMBLY", "REGENERATE_ASSEMBLY",
        "LOCAL_ICP_ALIGN", "MATCH_FRACTURE_PAIR", "ESTIMATE_AXIS",
    }
    ops = [a for a in legal if a.action_type in op_types]
    # Rank by POMDP score, penalizing already-failed op families so the agent pivots cleanly
    ops.sort(key=lambda a: (
        -1.0 if a.action_type in depri else 0.0,
        a.pomdp_score,
    ), reverse=True)

    # Guarantee paradigm diversity: prioritize locked-core, chained ops, axial_ring, coplanar_jigsaw, replace
    picked: List[ActionSpec] = []
    used_sigs = set()
    for a in ops:
        if a.action_type in (
            "LOCKED_SUBASSEMBLY_REPAIR", "CHAINED_COMPOSE",
            "REARRANGE_SUBASSEMBLY", "REGENERATE_ASSEMBLY", "REPLACE_ADJACENCY",
        ):
            if a.signature not in used_sigs:
                picked.append(a)
                used_sigs.add(a.signature)
        if len(picked) >= max_ops:
            break
    if len(picked) < max_ops:
        for a in ops:
            if a.signature not in used_sigs:
                picked.append(a)
                used_sigs.add(a.signature)
            if len(picked) >= max_ops:
                break
    return picked


def execute_action(
    state: RelicWorldState,
    action: ActionSpec,
    *,
    tile_size: int = 336,
) -> Dict:
    """Execute one discrete action (active observation, composable geometric op, or state transition)."""
    t0 = time.perf_counter()
    atype = action.action_type
    params = action.params
    state.tried_actions.add(action.signature)

    result: Dict = {
        "action_type": atype,
        "signature": action.signature,
        "new_candidates": [],
        "image": None,
        "image_rev": None,
        "focus_pair": None,
        "adopted_id": None,
        "done": False,
        "note": "",
        "feedback": {},
    }

    # --- Tier 1: On-Demand Active Perception ---
    if atype == "OBSERVE_SEAM_ZOOM":
        pair = tuple(params["pair"])
        result["focus_pair"] = pair
        result["image"] = render_seam_closeup(state.analyses, state.incumbent.poses, pair, size=tile_size)
        result["note"] = f"Observed high-res seam close-up for {pair}"

    elif atype == "OBSERVE_CROSS_SECTION":
        pair = tuple(params["pair"])
        pmode = params.get("plane_mode", "normal")
        result["focus_pair"] = pair
        result["image"] = render_cross_section_slice(
            state.meshes, state.analyses, state.incumbent.poses, state.conflict_map, pair,
            plane_mode=pmode, tau=state.tau, size=tile_size,
        )
        result["note"] = f"Observed exact mesh_plane cross-section ({pmode}) for {pair}"

    elif atype == "OBSERVE_CONFLICT_MAP":
        result["image"] = render_semantic_conflict_view(state.conflict_map, size=tile_size)
        result["note"] = "Observed 4-channel semantic conflict highlight map"

    elif atype == "INSPECT_SEAM":
        pair = tuple(params["pair"])
        result["focus_pair"] = pair
        result["image"] = render_diagnostic_board(state, focus_pair=pair, slice_mode="normal", tile_size=tile_size)
        result["note"] = f"Inspected seam {pair} with 2x2 board"

    elif atype == "SLICE_SEAM":
        pair = tuple(params["pair"])
        pmode = params.get("plane_mode", "orthogonal")
        result["focus_pair"] = pair
        result["image"] = render_diagnostic_board(state, focus_pair=pair, slice_mode=pmode, tile_size=tile_size)
        result["note"] = f"Sliced seam {pair} ({pmode})"

    elif atype == "COMPARE_BRANCHES":
        ca = state.pool[int(params["cand_a"])]
        cb = state.pool[int(params["cand_b"])]
        pair = tuple(params["pair"])
        result["focus_pair"] = pair
        result["image"] = render_branch_comparison_board(state, ca, cb, focus_pair=pair, tile_size=240)
        result["image_rev"] = render_branch_comparison_board(state, cb, ca, focus_pair=pair, tile_size=240)
        result["note"] = f"Rendered 5-channel comparison board for #{ca.cand_id} vs #{cb.cand_id}"

    # --- Tier 2: Composable Geometric Operations (ops.py) ---
    elif atype == "ESTIMATE_AXIS":
        rep = op_estimate_axis(state, params.get("frags"))
        result["feedback"] = rep
        result["note"] = (
            f"Axis check: valid_ratio={rep['valid_ratio']:.2f}, "
            f"median_res={rep['median_residual']:.3f}, rec={rep['recommended']}"
        )

    elif atype == "MATCH_FRACTURE_PAIR":
        rep = op_match_fracture_pair(state, tuple(params["pair"]), matcher=params.get("matcher", "all"))
        result["feedback"] = rep
        result["note"] = f"Matched pair {rep['pair']}: +{rep['n_discovered']} edges (best={rep['best_edge_score']:.2f})"

    elif atype in ("REPLACE_ADJACENCY", "REPAIR_LOCAL_SEAM"):
        added = op_replace_adjacency(state, tuple(params["pair"]), alt_rank=int(params.get("alt_rank", 1)))
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Replaced adjacency {params['pair']} -> {len(added)} novel propagated candidate(s)"

    elif atype == "LOCAL_ICP_ALIGN":
        added = op_local_icp_align(state, str(params["frag_id"]))
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Local ICP align on #{params['frag_id']} -> {len(added)} refined candidate(s)"

    elif atype == "REARRANGE_SUBASSEMBLY":
        strat = params.get("strategy", "flip_180")
        added = op_rearrange_subassembly(state, params.get("frags", []), strategy=strat)
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Rearranged subassembly ({strat}) -> {len(added)} novel candidate(s)"

    elif atype == "FLIP_SYMMETRIC_SHARD":
        added = op_rearrange_subassembly(state, [str(params["frag_id"])], strategy="flip_180")
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Flipped shard #{params['frag_id']} -> {len(added)} novel candidate(s)"

    elif atype == "INVOKE_AXIAL_RING":
        added = op_rearrange_subassembly(state, [], strategy="axial_ring")
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Multi-anchor axial ring -> {len(added)} novel candidate(s)"

    elif atype == "INVOKE_COPLANAR_JIGSAW":
        added = op_rearrange_subassembly(state, [], strategy="coplanar_jigsaw")
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Coplanar 2D jigsaw -> {len(added)} novel candidate(s)"

    elif atype == "LOCKED_SUBASSEMBLY_REPAIR":
        strat = params.get("strategy", "bridge")
        added = op_locked_subassembly_repair(state, strategy=strat)
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Locked-core repair ({strat}) -> {len(added)} novel candidate(s)"

    elif atype == "CHAINED_COMPOSE":
        ctype = params.get("chain_type", "axis_to_axial")
        added, chain_trace = op_chained_compose(state, chain_type=ctype)
        result["new_candidates"] = [c.cand_id for c in added]
        result["feedback"] = chain_trace
        result["note"] = f"Chained op ({ctype}) -> {len(added)} novel candidate(s)"

    elif atype in ("REGENERATE_ASSEMBLY", "TARGETED_BRIDGE_REPAIR"):
        added = op_regenerate_assembly(state, target_frags=params.get("target_frags"))
        result["new_candidates"] = [c.cand_id for c in added]
        result["note"] = f"Regenerated bridge-augmented assembly -> {len(added)} novel candidate(s)"

    # --- Tier 3: State Management ---
    elif atype == "ADOPT_BRANCH":
        cid = int(params["cand_id"])
        if 0 <= cid < len(state.pool):
            state.incumbent_id = cid
            result["adopted_id"] = cid
            state.snapshots.append(Snapshot(
                snap_id=len(state.snapshots),
                step=state.step_count + 1,
                incumbent_id=cid,
                poses=copy_poses(state.pool[cid].poses),
                utility=float(state.pool[cid].physics["utility"]),
                belief=state.belief.copy(),
                note=f"adopted #{cid} ({state.pool[cid].method})",
            ))
            result["note"] = f"Adopted branch #{cid} ({state.pool[cid].method})"

    elif atype == "ROLLBACK_SNAPSHOT":
        sid = int(params["snap_id"])
        if 0 <= sid < len(state.snapshots):
            snap = state.snapshots[sid]
            state.incumbent_id = snap.incumbent_id
            result["adopted_id"] = snap.incumbent_id
            result["note"] = f"Rolled back to snapshot #{sid} (incumbent #{snap.incumbent_id})"

    elif atype == "COMMIT_AND_STOP":
        result["done"] = True
        result["note"] = f"Committed incumbent #{state.incumbent_id} ({state.incumbent.method})"

    else:
        raise ValueError(f"Unknown RelicWorld action_type: {atype}")

    result["seconds"] = float(time.perf_counter() - t0)
    return result
