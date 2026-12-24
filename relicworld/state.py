"""Stateful representations, semantic conflict maps, and failure diagnostics for RelicWorld."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from geometry.fracture_patches import FragmentAnalysis, _unit
from geometry.scalable_graph import _inv_se3, _pose_delta


class SemanticChannel(IntEnum):
    """Per-point semantic classes for RelicWorld conflict highlighting."""
    INTACT = 0
    SEALED_FRACTURE = 1
    UNSEALED_FRACTURE = 2
    INTRUSION = 3


@dataclass
class ConflictMap:
    """World-frame semantic conflict annotation and ranked seam diagnostics."""
    point_coords: Dict[str, np.ndarray]        # frag_id -> (M, 3) world coords
    point_normals: Dict[str, np.ndarray]       # frag_id -> (M, 3) world normals
    point_labels: Dict[str, np.ndarray]        # frag_id -> (M,) int8 SemanticChannel
    per_frag_intrusion: Dict[str, float]       # frag_id -> fraction of penetrating pts
    per_frag_unsealed: Dict[str, float]        # frag_id -> fraction of unsealed fracture pts
    seam_conflicts: List[Dict]                 # ranked list of problematic pairs (i, j)


@dataclass
class DiagnosticReport:
    """Structured failure diagnosis driving slow-path entry and legal repair menu."""
    needs_interaction: bool
    primary_failure: str                       # none | disconnected | unsealed | intrusion | symmetry_tie | outlier
    reasons: List[str]
    unsealed_frags: List[str]
    intrusion_frags: List[str]
    worst_pairs: List[Tuple[str, str]]
    runner_up_id: Optional[int]
    phys_margin_to_runner_up: float
    max_rot_diff_deg: float
    belief_entropy: float


@dataclass
class CandidateHypothesis:
    """One candidate assembly in the dynamic hypothesis pool H_t."""
    cand_id: int
    poses: Dict[str, np.ndarray]
    physics: Dict
    method: str
    source_action: str = "init_geometry"
    parent_id: Optional[int] = None
    is_out_of_pool: bool = False               # True when created by a RelicWorld repair action
    vlm_score: float = 0.0                     # accumulated order-counterbalanced VLM log-odds
    raw_score: float = 0.0


@dataclass
class Snapshot:
    """Immutable state snapshot for monotonic-safety rollback."""
    snap_id: int
    step: int
    incumbent_id: int
    poses: Dict[str, np.ndarray]
    utility: float
    belief: np.ndarray
    note: str = ""


@dataclass
class SubgoalPlan:
    """Explicit hierarchical subgoal decomposition for 2-20p autonomous planning (P1.1)."""
    phase: str                                 # LOCK_CORE | RESOLVE_INTRUSION | ATTACH_UNSEALED | DISAMBIGUATE_TIE | VERIFY_COMMIT
    target_frags: List[str]
    target_pairs: List[Tuple[str, str]]
    locked_core_frags: List[str]
    rationale: str


@dataclass
class EpisodeMemory:
    """Structured multi-turn state memory with physical rejection attribution (P1.2)."""
    observations: List[Dict] = field(default_factory=list)   # {step, modality, pair, plane, failure_ctx}
    attempts: List[Dict] = field(default_factory=list)       # {step, action, outcome, delta_u, delta_pen, delta_out, vlm_margin, reason}
    rejected_families: set = field(default_factory=set)
    locked_core: List[str] = field(default_factory=list)

    def summarize_for_prompt(self, max_items: int = 5) -> str:
        parts: List[str] = []
        if self.locked_core:
            parts.append(f"已锁定密封核={self.locked_core}")
        if self.observations:
            obs_s = ", ".join(
                f"s{o['step']}:{o['modality']}({o.get('pair','')})" for o in self.observations[-max_items:]
            )
            parts.append(f"已获取观察=[{obs_s}]")
        if self.attempts:
            att_s = "; ".join(
                f"s{a['step']}:{a['action']}->{a['outcome']}({a['reason']})" for a in self.attempts[-max_items:]
            )
            parts.append(f"历史尝试=[{att_s}]")
        if self.rejected_families:
            parts.append(f"已拒收家族={sorted(self.rejected_families)}")
        return " | ".join(parts) if parts else "仅全局双视角概览（尚未请求局部/截面/冲突观察）"


@dataclass
class RelicWorldState:
    """Full Markov/POMDP internal state of a RelicWorld episode."""
    meshes: Dict[str, trimesh.Trimesh]
    analyses: Dict[str, FragmentAnalysis]
    phi: Dict[str, float]
    trees: Dict[str, Tuple[cKDTree, cKDTree, cKDTree]]
    anchor: str
    scale: float
    tau: float
    edge_cache: Dict[str, Dict]
    pool: List[CandidateHypothesis]
    incumbent_id: int
    belief: np.ndarray
    snapshots: List[Snapshot]
    diagnostic: DiagnosticReport
    conflict_map: ConflictMap
    route: str = "slow_path"                   # fast_path | slow_path
    step_count: int = 0
    vlm_calls_used: int = 0
    budget_spent: float = 0.0
    history: List[Dict] = field(default_factory=list)
    tried_actions: set = field(default_factory=set)
    subgoal: Optional[SubgoalPlan] = None
    memory: EpisodeMemory = field(default_factory=EpisodeMemory)

    @property
    def incumbent(self) -> CandidateHypothesis:
        return self.pool[self.incumbent_id]


def copy_poses(poses: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {k: np.asarray(T, dtype=np.float64).copy() for k, T in poses.items()}


def max_layout_rot_diff_deg(
    analyses: Dict[str, FragmentAnalysis],
    poses_a: Dict[str, np.ndarray],
    poses_b: Dict[str, np.ndarray],
    anchor: str,
    scale: float,
) -> Tuple[float, float]:
    """Return (max_rot_diff_deg, max_shift_norm) between two layouts in the anchor frame."""
    Ta_inv = _inv_se3(poses_a[anchor])
    Tb_inv = _inv_se3(poses_b[anchor])
    max_ang = 0.0
    max_sh = 0.0
    for k in sorted(analyses.keys(), key=int):
        if k == anchor:
            continue
        Pa = Ta_inv @ poses_a[k]
        Pb = Tb_inv @ poses_b[k]
        c = analyses[k].surface_pts.mean(axis=0)
        ang, sh = _pose_delta(Pa, Pb, c, scale)
        if ang > max_ang:
            max_ang = ang
        if sh > max_sh:
            max_sh = sh
    return float(max_ang), float(max_sh)


def compute_conflict_map(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    phys: Dict,
    *,
    tau: Optional[float] = None,
    stride: int = 2,
) -> ConflictMap:
    """Compute world-frame 4-channel semantic conflict labels and rank problematic seams.

    Channels:
      - INTACT: intact outer wall without penetration/sandwich
      - SEALED_FRACTURE: fracture point mating an opposing fracture face (d < 2.5*tau, dot < -0.6)
      - UNSEALED_FRACTURE: exposed fracture point with no valid mate
      - INTRUSION: surface point penetrating another fragment (signed < -0.6*tau) or intact sandwich
    """
    keys = sorted(analyses.keys(), key=int)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    if tau is None:
        tau = max(scale / 38.0, 1e-4)

    # Transform fracture, intact, and surface points into world frame once
    f_pts_w: Dict[str, np.ndarray] = {}
    f_nrm_w: Dict[str, np.ndarray] = {}
    i_pts_w: Dict[str, np.ndarray] = {}
    i_nrm_w: Dict[str, np.ndarray] = {}
    s_pts_w: Dict[str, np.ndarray] = {}
    s_nrm_w: Dict[str, np.ndarray] = {}
    for k in keys:
        R, t = poses[k][:3, :3], poses[k][:3, 3]
        a = analyses[k]
        f_pts_w[k] = a.fracture_pts[::stride] @ R.T + t
        f_nrm_w[k] = a.fracture_normals[::stride] @ R.T
        i_pts_w[k] = a.intact_pts[::stride] @ R.T + t
        i_nrm_w[k] = a.intact_normals[::stride] @ R.T
        s_pts_w[k] = a.surface_pts[::stride] @ R.T + t
        s_nrm_w[k] = a.surface_normals[::stride] @ R.T

    # Build global pooled KD-trees with fragment ownership index for O(N log N) cross-fragment query
    all_f_pts = np.vstack([f_pts_w[k] for k in keys if len(f_pts_w[k]) > 0])
    all_f_nrm = np.vstack([f_nrm_w[k] for k in keys if len(f_pts_w[k]) > 0])
    all_f_own = np.concatenate([np.full(len(f_pts_w[k]), int(k), dtype=np.int32) for k in keys if len(f_pts_w[k]) > 0])
    f_tree = cKDTree(all_f_pts) if len(all_f_pts) > 0 else None

    all_s_pts = np.vstack([s_pts_w[k] for k in keys if len(s_pts_w[k]) > 0])
    all_s_nrm = np.vstack([s_nrm_w[k] for k in keys if len(s_pts_w[k]) > 0])
    all_s_own = np.concatenate([np.full(len(s_pts_w[k]), int(k), dtype=np.int32) for k in keys if len(s_pts_w[k]) > 0])

    # Per-fragment surface trees for fast cross-fragment intrusion check
    s_trees = {k: cKDTree(s_pts_w[k]) for k in keys if len(s_pts_w[k]) > 0}
    f_trees = {k: cKDTree(f_pts_w[k]) for k in keys if len(f_pts_w[k]) > 0}
    i_trees = {k: cKDTree(i_pts_w[k]) for k in keys if len(i_pts_w[k]) > 0}
    centers = {k: s_pts_w[k].mean(axis=0) for k in keys if len(s_pts_w[k]) > 0}

    point_coords: Dict[str, np.ndarray] = {}
    point_normals: Dict[str, np.ndarray] = {}
    point_labels: Dict[str, np.ndarray] = {}
    per_frag_intrusion: Dict[str, float] = {}
    per_frag_unsealed: Dict[str, float] = {}

    # Track pairwise contact centers & conflicts
    pair_intrusion_pts: Dict[Tuple[str, str], List[np.ndarray]] = {}
    pair_gap_pts: Dict[Tuple[str, str], List[np.ndarray]] = {}

    for k in keys:
        fp, fn = f_pts_w[k], f_nrm_w[k]
        ip, inrm = i_pts_w[k], i_nrm_w[k]
        lbl_f = np.full(len(fp), SemanticChannel.UNSEALED_FRACTURE, dtype=np.int8)
        lbl_i = np.full(len(ip), SemanticChannel.INTACT, dtype=np.int8)

        # Find nearby neighbor fragments within bounding sphere
        nbs = []
        ck = centers[k]
        for other in keys:
            if other == k:
                continue
            if float(np.linalg.norm(ck - centers[other])) <= 0.75 * (analyses[k].extent + analyses[other].extent) + 5.0 * tau:
                nbs.append(other)

        for other in nbs:
            pair_key = (k, other) if int(k) < int(other) else (other, k)
            # 1. Fracture sealing check against other's fracture points
            if len(fp) > 0 and other in f_trees:
                d_f, idx_f = f_trees[other].query(fp, workers=1)
                dot_f = np.einsum("ij,ij->i", fn, f_nrm_w[other][idx_f])
                sealed_mask = (d_f < 2.6 * tau) & (dot_f < -0.58)
                lbl_f[sealed_mask] = SemanticChannel.SEALED_FRACTURE

            # 2. Intrusion check on intact points against other's surface
            if len(ip) > 0 and other in s_trees:
                d_s, idx_s = s_trees[other].query(ip, workers=1)
                signed = np.einsum("ij,ij->i", ip - s_pts_w[other][idx_s], s_nrm_w[other][idx_s])
                sdot = np.einsum("ij,ij->i", inrm, s_nrm_w[other][idx_s])
                pen_mask = (d_s < 5.5 * tau) & (signed < -0.60 * tau) & (sdot > -0.75)
                # Also detect outer-wall sandwich (two intact faces pressed together with opposing normals)
                if other in i_trees:
                    d_i, idx_i = i_trees[other].query(ip, workers=1)
                    idot = np.einsum("ij,ij->i", inrm, i_nrm_w[other][idx_i])
                    sand_mask = (d_i < 2.0 * tau) & (idot < -0.35)
                    pen_mask = pen_mask | sand_mask
                if np.any(pen_mask):
                    lbl_i[pen_mask] = SemanticChannel.INTRUSION
                    pair_intrusion_pts.setdefault(pair_key, []).append(ip[pen_mask])

            # 3. Also check fracture points deeply penetrating other's interior
            if len(fp) > 0 and other in s_trees:
                d_fs, idx_fs = s_trees[other].query(fp, workers=1)
                signed_f = np.einsum("ij,ij->i", fp - s_pts_w[other][idx_fs], s_nrm_w[other][idx_fs])
                sdot_f = np.einsum("ij,ij->i", fn, s_nrm_w[other][idx_fs])
                f_pen = (d_fs < 5.0 * tau) & (signed_f < -0.80 * tau) & (sdot_f > -0.65)
                if np.any(f_pen):
                    lbl_f[f_pen] = SemanticChannel.INTRUSION
                    pair_intrusion_pts.setdefault(pair_key, []).append(fp[f_pen])

        # Combine intact + fracture samples for rendering
        if len(ip) > 0 and len(fp) > 0:
            point_coords[k] = np.vstack([ip, fp])
            point_normals[k] = np.vstack([inrm, fn])
            point_labels[k] = np.concatenate([lbl_i, lbl_f])
        elif len(ip) > 0:
            point_coords[k] = ip
            point_normals[k] = inrm
            point_labels[k] = lbl_i
        else:
            point_coords[k] = fp
            point_normals[k] = fn
            point_labels[k] = lbl_f

        per_frag_unsealed[k] = float(np.mean(lbl_f == SemanticChannel.UNSEALED_FRACTURE)) if len(lbl_f) > 0 else 0.0
        per_frag_intrusion[k] = float(np.mean(point_labels[k] == SemanticChannel.INTRUSION)) if len(point_labels[k]) > 0 else 0.0

    # Rank seam conflicts across all pairs
    pair_scores = phys.get("pair_scores", {})
    seam_conflicts: List[Dict] = []
    for ki, kj in combinations(keys, 2):
        ps = pair_scores.get((ki, kj))
        has_pen = (ki, kj) in pair_intrusion_pts
        unsealed_ij = 0.5 * (per_frag_unsealed.get(ki, 0.0) + per_frag_unsealed.get(kj, 0.0))
        pen_val = float(ps["pen"]) if ps is not None else 0.0
        frac_val = float(ps["frac"]) if ps is not None else 0.0
        dist_c = float(np.linalg.norm(centers[ki] - centers[kj]))
        is_close = (ps is not None) or has_pen or (dist_c < 0.70 * (analyses[ki].extent + analyses[kj].extent) + 4.0 * tau)
        if not is_close:
            continue

        # Compute contact midpoint and canonical slice normal (perpendicular to seam wall!)
        if has_pen:
            p_arr = np.vstack(pair_intrusion_pts[(ki, kj)])
            c_mid = p_arr.mean(axis=0)
        else:
            c_mid = 0.5 * (centers[ki] + centers[kj])

        # Slice normal: vector connecting centroids projected orthogonal to dominant fracture normal
        # so the slice plane cuts ACROSS both fragments and the mating interface!
        sep = _unit(centers[kj] - centers[ki])
        # Build an auxiliary normal perpendicular to sep so the plane contains sep (cuts through both shards!)
        aux = np.array([0.0, 0.0, 1.0]) if abs(sep[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        slice_n = _unit(np.cross(sep, aux))

        severity = 3.2 * pen_val + 1.5 * (0.25 if has_pen else 0.0) + 1.1 * unsealed_ij - 0.15 * max(0.0, frac_val - 1.0)
        reason = "intrusion" if (pen_val > 0.08 or has_pen) else ("unsealed" if unsealed_ij > 0.35 else "seam_contact")
        seam_conflicts.append({
            "pair": (ki, kj),
            "severity": float(severity),
            "intrusion": float(pen_val),
            "frac_support": float(frac_val),
            "unsealed_mean": float(unsealed_ij),
            "contact_center": c_mid,
            "slice_normal": slice_n,
            "sep_axis": sep,
            "reason": reason,
        })

    seam_conflicts.sort(key=lambda d: -d["severity"])
    # Fallback if all fragments are completely separated
    if not seam_conflicts and len(keys) >= 2:
        ki, kj = keys[0], keys[1]
        sep = _unit(centers[kj] - centers[ki])
        aux = np.array([0.0, 0.0, 1.0]) if abs(sep[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        seam_conflicts.append({
            "pair": (ki, kj),
            "severity": 1.0,
            "intrusion": 0.0,
            "frac_support": 0.0,
            "unsealed_mean": 1.0,
            "contact_center": 0.5 * (centers[ki] + centers[kj]),
            "slice_normal": _unit(np.cross(sep, aux)),
            "sep_axis": sep,
            "reason": "disconnected",
        })

    return ConflictMap(
        point_coords=point_coords,
        point_normals=point_normals,
        point_labels=point_labels,
        per_frag_intrusion=per_frag_intrusion,
        per_frag_unsealed=per_frag_unsealed,
        seam_conflicts=seam_conflicts,
    )


def diagnose_state(
    analyses: Dict[str, FragmentAnalysis],
    pool: List[CandidateHypothesis],
    incumbent_id: int,
    conflict_map: ConflictMap,
    belief: np.ndarray,
    anchor: str,
    scale: float,
    *,
    fast_sealed_thresh: float = 0.72,
    fast_intrusion_thresh: float = 0.08,
    fast_outlier_thresh: float = 0.10,
    fast_margin_thresh: float = 0.35,
    fast_entropy_thresh: float = 0.25,
    min_distinct_rot_deg: float = 12.0,
) -> DiagnosticReport:
    """Evaluate fast/slow path criteria and produce concrete failure diagnosis."""
    inc = pool[incumbent_id]
    phys = inc.physics
    n_parts = len(analyses)

    # Belief entropy
    b = np.clip(belief, 1e-12, 1.0)
    b = b / b.sum()
    ent = float(-np.sum(b * np.log(b)))

    # Find strongest structurally distinct runner-up
    runner_up_id: Optional[int] = None
    best_alt_util = -1e9
    max_rot_diff = 0.0
    for c in pool:
        if c.cand_id == incumbent_id:
            continue
        ang, _ = max_layout_rot_diff_deg(analyses, inc.poses, c.poses, anchor, scale)
        if ang >= min_distinct_rot_deg:
            u = float(c.physics["utility"])
            if u > best_alt_util:
                best_alt_util = u
                runner_up_id = c.cand_id
                max_rot_diff = ang

    phys_margin = float(phys["utility"] - best_alt_util) if runner_up_id is not None else 99.0

    reasons: List[str] = []
    # Dominant unambiguous winner with near-zero penetration settles on fast path
    # even on curved/organic shapes whose fracture area fraction is naturally small.
    dominant_clean = (
        phys["connected"] == n_parts
        and phys["intrusion"] <= 0.015
        and phys.get("outlier_penalty", 0.0) <= fast_outlier_thresh
        and phys_margin >= 0.45
    )
    if phys["connected"] < n_parts:
        reasons.append(f"disconnected({phys['connected']}/{n_parts})")
    if (not dominant_clean) and phys.get("sealed_ratio", 0.0) < fast_sealed_thresh:
        reasons.append(f"unsealed({phys.get('sealed_ratio', 0.0):.2f})")
    if phys["intrusion"] > fast_intrusion_thresh:
        reasons.append(f"intrusion({phys['intrusion']:.3f})")
    if phys.get("outlier_penalty", 0.0) > fast_outlier_thresh:
        reasons.append(f"outlier({phys.get('outlier_penalty', 0.0):.2f})")
    if runner_up_id is not None and abs(phys_margin) <= fast_margin_thresh and ent >= fast_entropy_thresh:
        reasons.append(f"symmetry_tie(margin={phys_margin:.2f},H={ent:.2f})")

    if not reasons:
        primary_failure = "none"
    elif phys["connected"] < n_parts:
        primary_failure = "disconnected"
    elif phys["intrusion"] > fast_intrusion_thresh:
        primary_failure = "intrusion"
    elif phys.get("outlier_penalty", 0.0) > fast_outlier_thresh:
        primary_failure = "outlier"
    elif phys.get("sealed_ratio", 0.0) < fast_sealed_thresh:
        primary_failure = "unsealed"
    else:
        primary_failure = "symmetry_tie"

    unsealed_frags = list(phys.get("unsealed_frags", []))
    if not unsealed_frags:
        unsealed_frags = [k for k, v in sorted(conflict_map.per_frag_unsealed.items(), key=lambda x: -x[1]) if v >= 0.40]

    intrusion_frags = [
        k for k, v in sorted(conflict_map.per_frag_intrusion.items(), key=lambda x: -x[1]) if v >= 0.03
    ]
    worst_pairs = [tuple(sc["pair"]) for sc in conflict_map.seam_conflicts[:4]]

    return DiagnosticReport(
        needs_interaction=bool(reasons),
        primary_failure=primary_failure,
        reasons=reasons,
        unsealed_frags=unsealed_frags,
        intrusion_frags=intrusion_frags,
        worst_pairs=worst_pairs,
        runner_up_id=runner_up_id,
        phys_margin_to_runner_up=float(phys_margin),
        max_rot_diff_deg=float(max_rot_diff),
        belief_entropy=ent,
    )


def identify_locked_sealed_core(
    analyses: Dict[str, FragmentAnalysis],
    phys: Dict,
    conflict_map: ConflictMap,
    anchor: str,
) -> List[str]:
    """Identify the largest high-confidence sealed & intrusion-free connected core subassembly (P3.1)."""
    keys = sorted(analyses.keys(), key=int)
    if len(keys) <= 2:
        return [anchor]

    adj: Dict[str, List[str]] = {k: [] for k in keys}
    for (u, v), ps in phys.get("pair_scores", {}).items():
        if float(ps.get("frac", 0.0)) >= 0.42 and float(ps.get("pen", 0.0)) < 0.08:
            if conflict_map.per_frag_intrusion.get(u, 0.0) < 0.08 and conflict_map.per_frag_intrusion.get(v, 0.0) < 0.08:
                adj[u].append(v)
                adj[v].append(u)

    # Find connected components of cleanly sealed fragments
    visited = set()
    comps: List[List[str]] = []
    for k in keys:
        if k in visited:
            continue
        stack = [k]
        comp = []
        visited.add(k)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comps.append(sorted(comp, key=int))

    # Prefer the component containing anchor if >=2 parts, else largest sealed component
    anchor_comp = next((c for c in comps if anchor in c), [anchor])
    best_comp = max(comps, key=lambda c: (len(c), sum(analyses[x].area for x in c)))
    chosen = anchor_comp if len(anchor_comp) >= 2 else best_comp
    return chosen if 2 <= len(chosen) < len(keys) else [anchor]


def plan_active_subgoal(
    analyses: Dict[str, FragmentAnalysis],
    phys: Dict,
    conflict_map: ConflictMap,
    diagnostic: DiagnosticReport,
    anchor: str,
) -> SubgoalPlan:
    """Explicit hierarchical subgoal decomposition for 2-20p autonomous planning (P1.1)."""
    locked_core = identify_locked_sealed_core(analyses, phys, conflict_map, anchor)
    if not diagnostic.needs_interaction:
        return SubgoalPlan(
            phase="VERIFY_COMMIT",
            target_frags=[],
            target_pairs=[],
            locked_core_frags=locked_core,
            rationale="Layout is physically self-consistent; ready to commit.",
        )

    if diagnostic.primary_failure == "intrusion":
        return SubgoalPlan(
            phase="RESOLVE_INTRUSION",
            target_frags=list(diagnostic.intrusion_frags[:4]),
            target_pairs=list(diagnostic.worst_pairs[:2]),
            locked_core_frags=locked_core,
            rationale=f"Eliminate wall penetration/stacking on {diagnostic.intrusion_frags[:3]} while preserving core {locked_core}.",
        )

    if diagnostic.primary_failure in ("disconnected", "unsealed", "outlier"):
        free = [k for k in sorted(analyses.keys(), key=int) if k not in set(locked_core)]
        tgt = list(diagnostic.unsealed_frags[:4]) if diagnostic.unsealed_frags else free[:4]
        return SubgoalPlan(
            phase="ATTACH_UNSEALED" if len(locked_core) >= 2 else "LOCK_CORE",
            target_frags=tgt,
            target_pairs=list(diagnostic.worst_pairs[:2]),
            locked_core_frags=locked_core,
            rationale=f"Lock sealed core {locked_core} and attach/rearrange unsealed shards {tgt}.",
        )

    return SubgoalPlan(
        phase="DISAMBIGUATE_TIE",
        target_frags=list(diagnostic.worst_pairs[0]) if diagnostic.worst_pairs else [],
        target_pairs=list(diagnostic.worst_pairs[:2]),
        locked_core_frags=locked_core,
        rationale=f"Resolve symmetry/branch tie (margin={diagnostic.phys_margin_to_runner_up:.2f}) via active perception.",
    )
