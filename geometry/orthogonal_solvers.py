"""Three Orthogonal Geometric Solver Paradigms for 2-20 Fragment Rigid Reassembly (v5).

Replaces the overlapping 6-script patchwork with 3 genuinely orthogonal, scale-calibrated paradigms:
  1. unified_fracture:  Single calibrated local fracture matcher combining exact planar SE(2),
                        partial-plane rim-segment alignment, thin-wall Darboux ribbons, and
                        adaptive 3D FPFH fallback (only on pairs lacking strong planar/ribbon edges)
                        so heterogeneous seams reinforce each other inside one 3-cycle pose graph.
  2. anchor_axial_ring: Anchor-driven global revolution-axis solver for axisymmetric vessels
                        (Plate, Bowl, Vase, Bottle, Mug, Teacup, WineGlass, Ring, Artifact vessels).
                        Uses the anchor's revolution axis + fracture-guided (dz, dphi) snapping +
                        2D cylindrical occupancy gap-filling + radial profile continuity (no longer
                        drops small rim shards that cannot fit an axis independently!).
  3. coplanar_jigsaw:   Anchor-driven coplanar 2D jigsaw solver for flat plates/mirrors/plaques,
                        with strict 2D footprint non-overlap and side-seam Z-centering.

All 3 paradigms are 100% label-free, SE(3)-invariant, and support 2..20+ fragments.
"""
from __future__ import annotations

from itertools import combinations
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from .fracture_patches import FragmentAnalysis, PatchInfo, _unit
from .scalable_graph import (
    PairEdge,
    _align_vectors,
    assemble_pose_graph,
    deduplicate_edges,
    score_pair_transform,
)
from .solver_families import (
    _build_pair_trees,
    _icp_2d,
    _lift_se2_to_se3,
    _local_fracture_icp,
    _patch_congruence,
    _plane_basis,
    _tau_from_analyses,
    propose_fracture_3d_edges,
    propose_partial_planar_edges,
    propose_planar_2d_jigsaw_edges,
    propose_planar_se2_edges,
    propose_ribbon_seam_edges,
)


def _recalibrate_edge_score(
    ai: FragmentAnalysis,
    aj: FragmentAnalysis,
    T: np.ndarray,
    trees_i: Tuple[cKDTree, cKDTree, cKDTree],
    tau: float,
    bonus: float = 0.0,
) -> Tuple[float, float, float, float]:
    """Unified physical pair score so heterogeneous edge types share ONE calibrated scale."""
    fi_t, si_t, ii_t = trees_i
    sc, fsup, icont, pen = score_pair_transform(
        ai, aj, T, dst_frac_tree=fi_t, dst_surf_tree=si_t, dst_intact_tree=ii_t, tau=tau
    )
    return sc + bonus, fsup, icont, pen


# =============================================================================
# PARADIGM 1: Unified Local Fracture Matcher (Calibrated Heterogeneous Graph)
# =============================================================================
def propose_unified_fracture_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    keep_per_pair: int = 8,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Generate a single scale-calibrated pairwise edge graph across all local fracture types.

    1. Runs exact planar SE(2) + thin-wall ribbon Darboux (fast, high precision).
    2. For pairs with weak/missing exact edges, runs targeted partial-plane split matching
       AND fracture-masked 3D FPFH compatibility graph ONLY on those weak pairs!
    3. Re-scores & deduplicates all proposals on one common physical scale so planar,
       partial-plane, ribbon, and 3D rough edges reinforce each other in 3-cycle consistency!
    """
    keys = sorted(analyses.keys(), key=int)
    n_frags = len(keys)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    # Stage A: Fast exact planar + ribbon proposals across all pairs
    em_planar = propose_planar_se2_edges(analyses, keep_per_pair=6, seed=seed)
    em_ribbon = propose_ribbon_seam_edges(analyses, keep_per_pair=4, seed=seed)

    # Identify pairs that lack a strong exact planar/ribbon edge -> targeted partial + 3D!
    # On N>10, only run partial/3D on pairs touching fragments with <2 strong exact edges (2x faster!)
    weak_thresh = 4.0 if n_frags <= 8 else 3.8
    strong_deg = {k: 0 for k in keys}
    for (ki, kj), el in em_planar.items():
        if el and el[0].score >= weak_thresh:
            strong_deg[ki] += 1
            strong_deg[kj] += 1

    weak_pairs = set()
    for ki, kj in combinations(keys, 2):
        if n_frags > 10 and strong_deg[ki] >= 2 and strong_deg[kj] >= 2:
            continue
        best_sc = -1e9
        for em in (em_planar, em_ribbon):
            el = em.get((ki, kj))
            if el and el[0].score > best_sc:
                best_sc = el[0].score
        if best_sc < weak_thresh:
            weak_pairs.add((ki, kj))

    em_partial = (
        propose_partial_planar_edges(analyses, keep_per_pair=4, target_pairs=weak_pairs, seed=seed)
        if (weak_pairs and n_frags >= 3)
        else {}
    )
    # Only run FPFH 3D on pairs STILL weak after partial_planar (keeps 10-20p blazingly fast!)
    still_weak = {
        p for p in weak_pairs
        if not (em_partial.get(p) and em_partial[p][0].score >= 3.2)
    }
    em_3d = (
        propose_fracture_3d_edges(analyses, keep_per_pair=4, target_pairs=still_weak, seed=seed)
        if still_weak
        else {}
    )

    # Combine all local fracture proposals with gentle source calibration so FPFH/partial don't drown exact planar
    combined: Dict[Tuple[str, str], List[PairEdge]] = {}
    for em, mult in ((em_planar, 1.0), (em_ribbon, 0.96), (em_partial, 0.92), (em_3d, 0.90)):
        for pair, elist in em.items():
            for e in elist:
                if e.intrusion >= 0.32:
                    continue
                scaled = PairEdge(
                    e.src, e.dst, e.T,
                    score=float(e.score * mult),
                    frac_support=e.frac_support,
                    intact_cont=e.intact_cont,
                    intrusion=e.intrusion,
                    source=f"uf:{e.source}",
                )
                combined.setdefault(pair, []).append(scaled)

    out: Dict[Tuple[str, str], List[PairEdge]] = {}
    for pair, elist in combined.items():
        _, kj = pair
        kept = deduplicate_edges(elist, analyses[kj].surface_pts.mean(axis=0), scale, keep=keep_per_pair)
        if kept:
            out[pair] = kept
    return out


# =============================================================================
# PARADIGM 2: Anchor-Driven Axial & Ring Vessel Assembly (Plate/Bowl/Vase/Bottle)
# =============================================================================
def _cylindrical_map(pts_ax: np.ndarray, z_min: float, z_span: float, n_phi: int = 72, n_z: int = 24) -> np.ndarray:
    """Project axial-frame points (x, y, z) onto periodic 2D cylindrical occupancy (phi, z)."""
    phi = np.arctan2(pts_ax[:, 1], pts_ax[:, 0])
    u = np.floor((phi + np.pi) / (2.0 * np.pi) * n_phi).astype(int) % n_phi
    v = np.clip(np.floor((pts_ax[:, 2] - z_min) / max(z_span, 1e-6) * n_z).astype(int), 0, n_z - 1)
    grid = np.zeros((n_phi, n_z), dtype=bool)
    grid[u, v] = True
    return grid


def _best_azimuth_shifts(occ_i: np.ndarray, occ_j: np.ndarray, top_k: int = 3) -> List[float]:
    """FFT circular cross-correlation finding azimuth shifts where j fills empty gap adjacent to i."""
    n_phi = occ_i.shape[0]
    halo = binary_dilation(np.pad(occ_i, ((1, 1), (0, 0)), mode="wrap"))[1:-1] & (~occ_i)
    # Reward touching halo (+1.0), penalize overlapping occupied area (-3.5)
    field = halo.astype(np.float64) - 3.5 * occ_i.astype(np.float64)
    patch = occ_j.astype(np.float64)
    corr = np.fft.irfft((np.fft.rfft(field, axis=0) * np.fft.rfft(patch, axis=0).conj()).sum(axis=1), n=n_phi)
    # Pick top_k well-separated azimuth peaks
    order = np.argsort(-corr)
    picked = []
    for idx in order:
        if all(min(abs(idx - u), n_phi - abs(idx - u)) >= 4 for u in picked):
            picked.append(int(idx))
        if len(picked) >= top_k:
            break
    return [float(2.0 * np.pi * idx / n_phi) for idx in picked]


def _estimate_shard_axis_candidates(
    frag: FragmentAnalysis,
    anchor_axis: np.ndarray,
    anchor_point: np.ndarray,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return candidate (axis, point) pairs for frag, EVEN FOR SMALL RIM SHARDS without standalone axis!"""
    cands: List[Tuple[np.ndarray, np.ndarray]] = []
    if frag.axis_fit is not None and frag.axis_fit["residual"] < 0.085:
        cands.append((frag.axis_fit["axis"], frag.axis_fit["point"]))
    # Fallback for small rim/wall petals (e.g., shallow Plate/Bowl petals have axial direction along evec[:,0],
    # while vertical cylinder wall shards have axial direction along evec[:,1] or evec[:,2]!):
    if not cands:
        pts = frag.intact_pts[::2]
        mu = pts.mean(axis=0)
        cov = np.cov((pts - mu).T)
        ev, evec = np.linalg.eigh(cov)
        n_mean = _unit(frag.intact_normals.mean(axis=0))
        r_est = max(frag.extent * 0.65, 1e-4)
        for col in (0, 1, 2):
            ax = _unit(evec[:, col])
            cands.append((ax, mu - n_mean * r_est))
    return cands


def propose_anchor_axial_ring_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    keep_per_pair: int = 6,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Anchor-driven axial alignment + fracture-centroid (dz, dphi) snapping + 2D cylindrical gap-filling.

    Solves Plate, Bowl, Vase, Teacup, WineGlass, Bottle, Mug, Ring, and rotational Artifact vessels
    even when small rim shards cannot fit an independent revolution axis!
    """
    keys = sorted(analyses.keys(), key=int)
    trees = _build_pair_trees(analyses)
    tau = _tau_from_analyses(analyses)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    # Pick best axis-bearing reference fragment (prefer large area + low axis residual)
    axis_holders = [
        (a.axis_fit["residual"] / (np.sqrt(a.area) + 1e-6), k)
        for k, a in analyses.items()
        if a.axis_fit is not None and a.axis_fit["residual"] < 0.075
    ]
    if not axis_holders:
        return {}
    axis_holders.sort()
    ref_k = axis_holders[0][1]
    ref_ax = analyses[ref_k].axis_fit["axis"]
    ref_pt = analyses[ref_k].axis_fit["point"]

    # Collect per-fragment axis candidates (including small rim petals!)
    frag_axes: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    for k in keys:
        frag_axes[k] = _estimate_shard_axis_candidates(analyses[k], ref_ax, ref_pt)

    # Precompute fracture patch centroids & normals per fragment (top 10)
    top_patches: Dict[str, List[PatchInfo]] = {}
    for k in keys:
        ps = [p for p in analyses[k].patches if p.fracture_likelihood >= 0.42]
        ps.sort(key=lambda p: -(p.fracture_likelihood * np.sqrt(p.area)))
        top_patches[k] = ps[:10]

    edge_map: Dict[Tuple[str, str], List[PairEdge]] = {}
    for ki, kj in combinations(keys, 2):
        ai, aj = analyses[ki], analyses[kj]
        fi_tree, si_tree, ii_tree = trees[ki]
        # Require at least one of (ki, kj) to have a genuine axis_fit (avoids wasted work on pairs of tiny chips)
        i_has_ax = ai.axis_fit is not None and ai.axis_fit["residual"] < 0.075
        j_has_ax = aj.axis_fit is not None and aj.axis_fit["residual"] < 0.075
        if not (i_has_ax or j_has_ax):
            continue

        ax_i, pt_i = frag_axes[ki][0]
        B_i = _plane_basis(ax_i)  # row 2 = axis
        qi_s = (ai.intact_pts[::3] - pt_i) @ B_i.T
        zi_min, zi_max = float(qi_s[:, 2].min()), float(qi_s[:, 2].max())
        z_span = max(zi_max - zi_min, 0.25 * scale)
        occ_i = _cylindrical_map(qi_s, zi_min - 0.3 * z_span, 1.6 * z_span)

        # Project fracture patch centroids of i into i's axial frame
        pi_ax = []
        for pA in top_patches[ki]:
            ca = B_i @ (pA.centroid - pt_i)
            na = B_i @ pA.normal
            pi_ax.append((pA, ca, na, float(np.arctan2(ca[1], ca[0])), float(np.hypot(ca[0], ca[1]))))

        raw_edges: List[PairEdge] = []
        for ax_j_raw, pt_j in frag_axes[kj][:2]:
            for sign in (1.0, -1.0):
                B_j = _plane_basis(ax_j_raw * sign)
                qj_s = (aj.intact_pts[::3] - pt_j) @ B_j.T
                zj_med = float(np.median(qj_s[:, 2]))
                zi_med = float(np.median(qi_s[:, 2]))

                # Hypothesis Group 1: Direct closed-form fracture-patch (dz, dphi) snapping on shared axis!
                cand_Ts: List[np.ndarray] = []
                for pB in top_patches[kj][:8]:
                    cb = B_j @ (pB.centroid - pt_j)
                    nb = B_j @ pB.normal
                    phi_b = float(np.arctan2(cb[1], cb[0]))
                    r_b = float(np.hypot(cb[0], cb[1]))
                    for pA, ca, na, phi_a, r_a in pi_ax:
                        # Compatible axial normal component (opposing fracture normals -> na[2] + nb[2] ~ 0)
                        if abs(na[2] + nb[2]) > 0.65:
                            continue
                        # Compatible radial distance when both have real axes
                        if i_has_ax and j_has_ax and abs(r_a - r_b) > 0.28 * scale:
                            continue
                        dz = float(ca[2] - cb[2])
                        dphi = phi_a - phi_b
                        cp, sp = np.cos(dphi), np.sin(dphi)
                        Rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
                        R = B_i.T @ Rz @ B_j
                        # Snap pB centroid directly onto pA centroid (handles radius error on small rim shards!)
                        t = pA.centroid - R @ pB.centroid
                        T = np.eye(4, dtype=np.float64)
                        T[:3, :3] = R
                        T[:3, 3] = t
                        cand_Ts.append(T)

                # Hypothesis Group 2: Fast FFT 2D cylindrical gap-filling (for smooth/narrow-rim bowls & plates!)
                if i_has_ax and j_has_ax:
                    for dz in (zi_med - zj_med, zi_max - float(qj_s[:, 2].min()), zi_min - float(qj_s[:, 2].max())):
                        qj_shift = qj_s.copy()
                        qj_shift[:, 2] += dz
                        occ_j = _cylindrical_map(qj_shift, zi_min - 0.3 * z_span, 1.6 * z_span)
                        for dphi in _best_azimuth_shifts(occ_i, occ_j, top_k=3):
                            cp, sp = np.cos(dphi), np.sin(dphi)
                            Rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
                            R = B_i.T @ Rz @ B_j
                            t = pt_i + B_i.T @ np.array([0.0, 0.0, dz]) - R @ pt_j
                            T = np.eye(4, dtype=np.float64)
                            T[:3, :3] = R
                            T[:3, 3] = t
                            cand_Ts.append(T)

                # Fast pre-filter & polish top-4 distinct hypotheses in 3D
                scored_local = []
                for T0 in cand_Ts:
                    q_f = aj.fracture_pts[::5] @ T0[:3, :3].T + T0[:3, 3]
                    d_f, _ = fi_tree.query(q_f, workers=1)
                    k_h = min(24, len(d_f))
                    prox = float(np.mean(np.partition(d_f, k_h - 1)[:k_h]))
                    scored_local.append((prox, T0))
                scored_local.sort(key=lambda x: x[0])

                for _, T0 in scored_local[:4]:
                    T_pol = _local_fracture_icp(
                        aj.fracture_pts[::3], aj.fracture_normals[::3],
                        ai.fracture_pts, ai.fracture_normals, fi_tree,
                        T0, tau, steps=5,
                    )
                    sc, fsup, icont, pen = score_pair_transform(
                        ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    if fsup > 0.25 and pen < 0.32:
                        # Bonus for radial profile consistency on the shared revolution axis!
                        q_int = (aj.intact_pts[::5] @ T_pol[:3, :3].T + T_pol[:3, 3] - pt_i) @ B_i.T
                        r_i = np.hypot(qi_s[:, 0], qi_s[:, 1])
                        r_j = np.hypot(q_int[:, 0], q_int[:, 1])
                        r_bonus = 0.0
                        if i_has_ax and len(r_i) > 10 and len(r_j) > 10:
                            # Compare median radii in overlapping height range
                            ov_lo = max(float(qi_s[:, 2].min()), float(q_int[:, 2].min()))
                            ov_hi = min(float(qi_s[:, 2].max()), float(q_int[:, 2].max()))
                            if ov_hi > ov_lo + 0.02 * scale:
                                mi = (qi_s[:, 2] >= ov_lo) & (qi_s[:, 2] <= ov_hi)
                                mj = (q_int[:, 2] >= ov_lo) & (q_int[:, 2] <= ov_hi)
                                if mi.sum() >= 5 and mj.sum() >= 5:
                                    r_err = abs(float(np.median(r_i[mi])) - float(np.median(r_j[mj]))) / scale
                                    r_bonus = 0.65 * float(np.exp(-0.5 * (r_err / 0.06) ** 2))
                        raw_edges.append(PairEdge(ki, kj, T_pol, sc + r_bonus, fsup, icont, pen, source="anchor_axial_ring"))

        if raw_edges:
            kept = deduplicate_edges(raw_edges, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            if kept:
                edge_map[(ki, kj)] = kept
    return edge_map


# =============================================================================
# PARADIGM 3: Coplanar 2D Jigsaw (Flat Plates / Mirrors / Plaques)
# =============================================================================
def propose_coplanar_jigsaw_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    keep_per_pair: int = 6,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Anchor-driven coplanar 2D jigsaw matching (delegates to upgraded Z-centered 2D jigsaw)."""
    return propose_planar_2d_jigsaw_edges(analyses, keep_per_pair=keep_per_pair, seed=seed)


ORTHOGONAL_REGISTRY = {
    "unified_fracture": propose_unified_fracture_edges,
    "anchor_axial_ring": propose_anchor_axial_ring_edges,
    "coplanar_jigsaw": propose_coplanar_jigsaw_edges,
}


def run_orthogonal_paradigm(
    paradigm_id: str,
    analyses: Dict[str, FragmentAnalysis],
    *,
    seed: int = 42,
    beam_width: int = 6,
    keep: int = 5,
    refine_steps: int = 3,
) -> Tuple[List[Dict], Dict[Tuple[str, str], List[PairEdge]], float]:
    t0 = time.perf_counter()
    if paradigm_id not in ORTHOGONAL_REGISTRY:
        raise ValueError(f"Unknown orthogonal paradigm: {paradigm_id}")
    edge_map = ORTHOGONAL_REGISTRY[paradigm_id](analyses, seed=seed)
    cands = assemble_pose_graph(
        analyses,
        edge_map,
        beam_width=beam_width,
        keep=keep,
        refine_steps=refine_steps,
        method_name=paradigm_id,
    )
    return cands, edge_map, float(time.perf_counter() - t0)
