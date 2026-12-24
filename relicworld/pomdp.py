"""Quantifiable Active Perception & Finite-Budget POMDP Objective for RelicWorld.

Maintains strict 1-to-1 correspondence with the manuscript equations:
  1. Calibrated candidate belief:
       b_t(h) \propto exp(beta_phys * U_phys(h) + beta_vlm * S_vlm(h))
  2. Belief entropy:
       H(b_t) = -sum_h b_t(h) log b_t(h)
  3. Computable Expected Information Gain (EIG) for sensing actions a_obs:
       EIG(a_obs | b_t) = sum_{h != h'} b_t(h) b_t(h') D_obs(h, h'; a_obs)
  4. Finite-budget action utility:
       J(a | s_t) = Gain(a | b_t, diag_t) - lambda_c * c(a)
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from geometry.fracture_patches import FragmentAnalysis
from geometry.knowledge_base import verify_preconditions
from geometry.scalable_graph import _inv_se3
from .state import RelicWorldState, CandidateHypothesis

# Normalized relative compute cost c(a) per action type (seconds-equivalent scale)
ACTION_COSTS: Dict[str, float] = {
    # On-demand active perception actions (low cost, agent decides When/What/Why)
    "OBSERVE_SEAM_ZOOM": 0.15,
    "OBSERVE_CROSS_SECTION": 0.20,
    "OBSERVE_CONFLICT_MAP": 0.18,
    "INSPECT_SEAM": 0.20,
    "SLICE_SEAM": 0.25,
    "COMPARE_BRANCHES": 0.85,
    # Composable geometric operation library (ops.py)
    "ESTIMATE_AXIS": 0.10,
    "MATCH_FRACTURE_PAIR": 0.45,
    "REPLACE_ADJACENCY": 0.65,
    "LOCAL_ICP_ALIGN": 0.35,
    "REARRANGE_SUBASSEMBLY": 0.90,
    "LOCKED_SUBASSEMBLY_REPAIR": 0.85,
    "CHAINED_COMPOSE": 1.00,
    "REGENERATE_ASSEMBLY": 1.35,
    # Legacy aliases kept for backward compatibility
    "REPAIR_LOCAL_SEAM": 0.65,
    "FLIP_SYMMETRIC_SHARD": 0.70,
    "INVOKE_AXIAL_RING": 1.10,
    "INVOKE_COPLANAR_JIGSAW": 0.80,
    "TARGETED_BRIDGE_REPAIR": 1.40,
    # State management
    "ADOPT_BRANCH": 0.05,
    "ROLLBACK_SNAPSHOT": 0.05,
    "COMMIT_AND_STOP": 0.00,
}


def compute_belief(
    pool: List[CandidateHypothesis],
    *,
    beta_phys: float = 2.5,
    beta_vlm: float = 1.2,
) -> np.ndarray:
    """Compute calibrated posterior belief distribution b_t(h) over active candidates H_t."""
    if not pool:
        return np.zeros(0, dtype=np.float64)
    logits = np.array(
        [beta_phys * float(c.physics["utility"]) + beta_vlm * float(c.vlm_score) for c in pool],
        dtype=np.float64,
    )
    logits -= float(np.max(logits))
    w = np.exp(logits)
    s = float(w.sum())
    return w / s if s > 0 else np.full(len(pool), 1.0 / len(pool), dtype=np.float64)


def belief_entropy(belief: np.ndarray) -> float:
    """Shannon entropy H(b_t) in nats."""
    if len(belief) <= 1:
        return 0.0
    b = np.clip(belief, 1e-12, 1.0)
    b = b / b.sum()
    return float(-np.sum(b * np.log(b)))


def compute_pair_divergence(
    analyses: Dict[str, FragmentAnalysis],
    poses_a: Dict[str, np.ndarray],
    poses_b: Dict[str, np.ndarray],
    phys_a: Dict,
    phys_b: Dict,
    pair: Tuple[str, str],
    scale: float,
    *,
    emphasize_intrusion: bool = False,
) -> float:
    """Pair-level geometric + physical divergence D_obs(h_a, h_b; pair) used in EIG."""
    ki, kj = pair
    Ta = _inv_se3(poses_a[ki]) @ poses_a[kj]
    Tb = _inv_se3(poses_b[ki]) @ poses_b[kj]
    cj = analyses[kj].surface_pts.mean(axis=0)
    shift = float(np.linalg.norm((Ta[:3, :3] @ cj + Ta[:3, 3]) - (Tb[:3, :3] @ cj + Tb[:3, 3])) / max(scale, 1e-9))
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Ta[:3, :3] @ Tb[:3, :3].T) - 1.0) * 0.5, -1.0, 1.0)))) / 180.0

    pa = phys_a.get("pair_scores", {}).get(pair, {"score": 0.0, "frac": 0.0, "pen": 0.0})
    pb = phys_b.get("pair_scores", {}).get(pair, {"score": 0.0, "frac": 0.0, "pen": 0.0})
    phys_delta = abs(float(pa.get("score", 0.0)) - float(pb.get("score", 0.0)))
    pen_delta = abs(float(pa.get("pen", 0.0)) - float(pb.get("pen", 0.0)))
    active_contact = max(float(pa.get("frac", 0.0)), float(pb.get("frac", 0.0)))

    base = (shift + ang) * (0.25 + active_contact) + 0.45 * phys_delta
    if emphasize_intrusion:
        base += 2.0 * pen_delta + 0.8 * max(float(pa.get("pen", 0.0)), float(pb.get("pen", 0.0)))
    return float(np.tanh(base))


def compute_obs_eig(
    state: RelicWorldState,
    pair: Tuple[str, str],
    action_type: str = "INSPECT_SEAM",
) -> float:
    """Computable Expected Information Gain: sum_{h != h'} b_t(h) b_t(h') D_obs(h, h'; a)."""
    pool = state.pool
    b = state.belief
    if len(pool) < 2:
        # Single-hypothesis diagnostic gain (driven by seam conflict severity)
        for sc in state.conflict_map.seam_conflicts:
            if sc["pair"] == pair:
                return float(0.25 * np.tanh(max(0.0, sc["severity"])))
        return 0.05

    emph_pen = (action_type == "SLICE_SEAM")
    # Restrict to top-4 belief mass hypotheses for fast O(1) evaluation
    top_idx = np.argsort(-b)[: min(4, len(pool))]
    eig = 0.0
    for i_pos in range(len(top_idx)):
        ia = int(top_idx[i_pos])
        if b[ia] < 1e-3:
            continue
        for j_pos in range(i_pos + 1, len(top_idx)):
            ib = int(top_idx[j_pos])
            if b[ib] < 1e-3:
                continue
            d_obs = compute_pair_divergence(
                state.analyses,
                pool[ia].poses,
                pool[ib].poses,
                pool[ia].physics,
                pool[ib].physics,
                pair,
                state.scale,
                emphasize_intrusion=emph_pen,
            )
            eig += 2.0 * float(b[ia] * b[ib]) * d_obs
    return float(eig)


def compute_repair_expected_gain(
    state: RelicWorldState,
    action_type: str,
    params: Dict,
) -> float:
    """Expected utility gain for mid-level geometric repair actions based on V_j(phi) & diagnosis."""
    diag = state.diagnostic
    phi = state.phi
    inc_phys = state.incumbent.physics

    if action_type == "INVOKE_AXIAL_RING":
        chk = verify_preconditions("anchor_axial_ring", phi)
        compat = 1.0 if chk["status"] == "supported" else (0.55 if chk["status"] == "insufficient" else 0.0)
        fail_match = 1.0 if diag.primary_failure in ("unsealed", "disconnected", "symmetry_tie", "outlier") else 0.45
        return float(0.85 * compat * fail_match)

    if action_type == "INVOKE_COPLANAR_JIGSAW":
        chk = verify_preconditions("coplanar_jigsaw", phi)
        compat = 1.0 if chk["status"] == "supported" else (0.55 if chk["status"] == "insufficient" else 0.0)
        fail_match = 1.0 if diag.primary_failure in ("intrusion", "unsealed", "disconnected", "outlier") else 0.40
        return float(0.90 * compat * fail_match)

    if action_type == "ESTIMATE_AXIS":
        return 0.30 if "axis_report" not in state.edge_cache else 0.02

    if action_type == "MATCH_FRACTURE_PAIR":
        return 0.55 if diag.primary_failure in ("unsealed", "disconnected") else 0.30

    if action_type in ("REPLACE_ADJACENCY", "REPAIR_LOCAL_SEAM"):
        pair = params.get("pair")
        sev = 0.4
        for sc in state.conflict_map.seam_conflicts:
            if sc["pair"] == pair:
                sev = float(np.tanh(max(0.1, sc["severity"])))
                break
        return float(0.75 * sev)

    if action_type == "LOCAL_ICP_ALIGN":
        return 0.45 if diag.primary_failure in ("unsealed", "intrusion") else 0.20

    if action_type == "REARRANGE_SUBASSEMBLY":
        strat = params.get("strategy", "flip_180")
        if strat == "axial_ring":
            return compute_repair_expected_gain(state, "INVOKE_AXIAL_RING", params)
        if strat == "coplanar_jigsaw":
            return compute_repair_expected_gain(state, "INVOKE_COPLANAR_JIGSAW", params)
        frags = params.get("frags") or ["1"]
        return compute_repair_expected_gain(state, "FLIP_SYMMETRIC_SHARD", {"frag_id": str(frags[0])})

    if action_type == "FLIP_SYMMETRIC_SHARD":
        frag_k = params.get("frag_id")
        pen_k = state.conflict_map.per_frag_intrusion.get(frag_k, 0.0)
        uns_k = state.conflict_map.per_frag_unsealed.get(frag_k, 0.0)
        thin_bonus = 0.25 if phi.get("median_thinness", 0.5) < 0.32 else 0.0
        return float(min(1.0, 1.4 * pen_k + 0.55 * uns_k + thin_bonus))

    if action_type in ("LOCKED_SUBASSEMBLY_REPAIR", "CHAINED_COMPOSE"):
        strat = params.get("strategy") or params.get("chain_type", "bridge")
        n_core = len(state.subgoal.locked_core_frags) if state.subgoal is not None else 1
        core_bonus = 0.20 if n_core >= 2 else 0.0
        if "axial" in strat:
            return float(min(1.0, compute_repair_expected_gain(state, "INVOKE_AXIAL_RING", params) + core_bonus))
        if "coplanar" in strat:
            return float(min(1.0, compute_repair_expected_gain(state, "INVOKE_COPLANAR_JIGSAW", params) + core_bonus))
        return float(min(1.0, compute_repair_expected_gain(state, "REGENERATE_ASSEMBLY", params) + core_bonus))

    if action_type in ("REGENERATE_ASSEMBLY", "TARGETED_BRIDGE_REPAIR"):
        n_uns = len(diag.unsealed_frags)
        if n_uns == 0:
            return 0.05
        return float(min(0.95, 0.35 + 0.15 * n_uns + (0.25 if inc_phys["connected"] < len(state.analyses) else 0.0)))

    return 0.10


def score_action_utility(
    state: RelicWorldState,
    action_type: str,
    params: Dict,
    *,
    cost_lambda: float = 0.08,
) -> Dict[str, float]:
    """Compute J(a | s_t) = Gain(a | b_t, diag_t) - lambda_c * c(a)."""
    cost = float(ACTION_COSTS.get(action_type, 0.2))
    if action_type in ("OBSERVE_SEAM_ZOOM", "OBSERVE_CROSS_SECTION", "OBSERVE_CONFLICT_MAP", "INSPECT_SEAM", "SLICE_SEAM"):
        pair = params.get("pair") or (state.diagnostic.worst_pairs[0] if state.diagnostic.worst_pairs else ("1", "2"))
        atype_eff = "SLICE_SEAM" if action_type in ("OBSERVE_CROSS_SECTION", "SLICE_SEAM") else "INSPECT_SEAM"
        gain = compute_obs_eig(state, pair, action_type=atype_eff)
    elif action_type == "COMPARE_BRANCHES":
        pair = params.get("pair") or (state.diagnostic.worst_pairs[0] if state.diagnostic.worst_pairs else ("1", "2"))
        gain = 1.2 * compute_obs_eig(state, pair, action_type="SLICE_SEAM")
    elif action_type in (
        "ESTIMATE_AXIS",
        "MATCH_FRACTURE_PAIR",
        "REPLACE_ADJACENCY",
        "LOCAL_ICP_ALIGN",
        "REARRANGE_SUBASSEMBLY",
        "LOCKED_SUBASSEMBLY_REPAIR",
        "CHAINED_COMPOSE",
        "REGENERATE_ASSEMBLY",
        "REPAIR_LOCAL_SEAM",
        "FLIP_SYMMETRIC_SHARD",
        "INVOKE_AXIAL_RING",
        "INVOKE_COPLANAR_JIGSAW",
        "TARGETED_BRIDGE_REPAIR",
    ):
        gain = compute_repair_expected_gain(state, action_type, params)
    elif action_type == "ADOPT_BRANCH":
        cid = int(params["cand_id"])
        du = float(state.pool[cid].physics["utility"] - state.incumbent.physics["utility"])
        gain = max(0.0, du)
    elif action_type == "ROLLBACK_SNAPSHOT":
        sid = int(params["snap_id"])
        du = float(state.snapshots[sid].utility - state.incumbent.physics["utility"])
        gain = max(0.0, du)
    else:  # COMMIT_AND_STOP
        gain = 0.05 if not state.diagnostic.needs_interaction else 0.0

    net = float(gain - cost_lambda * cost)
    return {"gain": float(gain), "cost": cost, "net_score": net}
