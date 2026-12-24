"""Four complementary, 2-20 fragment geometric solver families for BronzeAgents.

Each solver exposes:
  - propose_edges(analyses, *, seed) -> Dict[(i, j), List[PairEdge]]
  - solve(analyses, *, seed, beam_width, keep) -> List[CandidateDict]

Solver families:
  1. planar_se2:   Planar / piecewise-planar fracture-patch SE(2) contour matching.
  2. ribbon_seam:  Thin-wall ribbon Darboux-frame (fracture normal + intact rim normal) matching.
  3. fracture_3d:  Fracture-masked 3D FPFH + geometric compatibility-graph matching.
  4. axial_shell:  Surface-of-revolution axis alignment + 2-DoF (dz, dphi) vessel assembly.

All solvers are strictly label-free, scale-adaptive, and support 2..20+ fragments.
"""
from __future__ import annotations

from itertools import combinations
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .fracture_patches import FragmentAnalysis, PatchInfo, _unit
from .scalable_graph import (
    PairEdge,
    assemble_pose_graph,
    deduplicate_edges,
    score_pair_transform,
)


def _plane_basis(normal: np.ndarray, ref_vec: Optional[np.ndarray] = None) -> np.ndarray:
    """Right-handed 3x3 basis [u, v, n] where rows are u, v, n (maps world -> local)."""
    n = _unit(normal)
    if ref_vec is not None:
        u = ref_vec - n * float(ref_vec @ n)
        if np.linalg.norm(u) > 1e-6:
            u = _unit(u)
            v = _unit(np.cross(n, u))
            return np.vstack([u, v, n])
    # Deterministic fallback axis
    aux = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = _unit(aux - n * float(aux @ n))
    v = _unit(np.cross(n, u))
    return np.vstack([u, v, n])


def _icp_2d(src_2d: np.ndarray, tgt_2d: np.ndarray, tgt_tree: cKDTree, theta0: float, t0: np.ndarray, steps: int = 6):
    """Fast 2D rigid ICP aligning src_2d -> tgt_2d. Returns (theta, t_2d, mean_dist)."""
    c, s = np.cos(theta0), np.sin(theta0)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    t = t0.copy()
    for _ in range(steps):
        q = src_2d @ R.T + t
        d, idx = tgt_tree.query(q, workers=1)
        med = float(np.median(d)) + 1e-9
        mask = d <= max(2.2 * med, 1e-4)
        if mask.sum() < 4:
            break
        A = q[mask]
        B = tgt_2d[idx[mask]]
        mu_a = A.mean(axis=0)
        mu_b = B.mean(axis=0)
        H = (A - mu_a).T @ (B - mu_b)
        U, _, Vt = np.linalg.svd(H)
        dR = Vt.T @ U.T
        if np.linalg.det(dR) < 0:
            Vt[-1] *= -1
            dR = Vt.T @ U.T
        dt = mu_b - dR @ mu_a
        R = dR @ R
        t = dR @ t + dt
    q = src_2d @ R.T + t
    d1, _ = tgt_tree.query(q, workers=1)
    d2, _ = cKDTree(q).query(tgt_2d, workers=1)
    err = float(np.mean(d1) + np.mean(d2))
    theta = float(np.arctan2(R[1, 0], R[0, 0]))
    return theta, t, err


def _lift_se2_to_se3(
    c_dst: np.ndarray, B_dst: np.ndarray,
    c_src: np.ndarray, B_src: np.ndarray,
    theta: float, t2d: np.ndarray,
) -> np.ndarray:
    """Lift a 2D rigid transform (theta, t2d) from src patch frame to dst patch frame into 3D SE(3).

    B_dst rows = [u_d, v_d, +n_d], B_src rows = [u_s, v_s, -n_s] (both right-handed!).
    """
    c, s = np.cos(theta), np.sin(theta)
    R2 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t3_local = np.array([t2d[0], t2d[1], 0.0], dtype=np.float64)
    # p_dst = c_dst + B_dst^T (R2 @ B_src (p_src - c_src) + t3_local)
    R = B_dst.T @ R2 @ B_src
    t = c_dst + B_dst.T @ t3_local - R @ c_src
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def _local_fracture_icp(
    src_pts: np.ndarray, src_nrm: np.ndarray,
    dst_pts: np.ndarray, dst_nrm: np.ndarray, dst_tree: cKDTree,
    T_init: np.ndarray, tau: float, steps: int = 5,
) -> np.ndarray:
    """Fast local opposing-normal rigid ICP refinement on fracture points."""
    T = T_init.copy()
    for _ in range(steps):
        R, t = T[:3, :3], T[:3, 3]
        q = src_pts @ R.T + t
        qn = src_nrm @ R.T
        d, idx = dst_tree.query(q, workers=1)
        dot = np.einsum("ij,ij->i", qn, dst_nrm[idx])
        good = (d < 3.5 * tau) & (dot < -0.55)
        if good.sum() < 8:
            break
        A = q[good]
        B = dst_pts[idx[good]]
        w = 1.0 / (1.0 + (d[good] / (1.5 * tau)) ** 2)
        w /= w.sum() + 1e-12
        mu_a = (A * w[:, None]).sum(axis=0)
        mu_b = (B * w[:, None]).sum(axis=0)
        H = ((A - mu_a) * w[:, None]).T @ (B - mu_b)
        U, _, Vt = np.linalg.svd(H)
        dR = Vt.T @ U.T
        if np.linalg.det(dR) < 0:
            Vt[-1] *= -1
            dR = Vt.T @ U.T
        dt = mu_b - dR @ mu_a
        ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))))
        if ang > 20.0 or float(np.linalg.norm(dt)) > 6.0 * tau:
            break
        delta = np.eye(4, dtype=np.float64)
        delta[:3, :3] = dR
        delta[:3, 3] = dt
        T = delta @ T
        if ang < 0.08 and float(np.linalg.norm(dt)) < 0.03 * tau:
            break
    return T


def _patch_congruence(pA: PatchInfo, pB: PatchInfo, T: np.ndarray, tau: float) -> float:
    """Bidirectional patch-to-patch congruence score in [0, 1] using PATCH-LOCAL tolerance.

    Using tau_p = min(tau, 0.14 * patch_ext) ensures narrow/small fracture facets on 9-20p
    thin-walled bowls/plates/mirrors sharply reject 20-30 deg false matches while rewarding
    sub-millimeter exact mating facets with ~1.000!
    """
    R, t = T[:3, :3], T[:3, 3]
    p_ext = max(float(np.sqrt(pA.eigvals[2])), float(np.sqrt(pB.eigvals[2])), 1e-6)
    tau_p = max(min(tau, 0.14 * p_ext), 1e-4)

    # Surface bidirectional hit
    qB = pB.sample_pts @ R.T + t
    qBn = pB.sample_normals @ R.T
    d1, i1 = cKDTree(pA.sample_pts).query(qB, workers=1)
    dot1 = np.einsum("ij,ij->i", qBn, pA.sample_normals[i1])
    hit_ba = float(np.mean((d1 < 2.0 * tau_p) & (dot1 < -0.7)))

    d2, i2 = cKDTree(qB).query(pA.sample_pts, workers=1)
    dot2 = np.einsum("ij,ij->i", pA.sample_normals, qBn[i2])
    hit_ab = float(np.mean((d2 < 2.0 * tau_p) & (dot2 < -0.7)))

    # Boundary contour bidirectional hit & sharp exponential proximity (separates 0.000 exact from 0.005 false!)
    bB = pB.boundary_pts @ R.T + t
    db1, _ = cKDTree(pA.boundary_pts).query(bB, workers=1)
    db2, _ = cKDTree(bB).query(pA.boundary_pts, workers=1)
    b_hit = 0.5 * (float(np.mean(db1 < 1.8 * tau_p)) + float(np.mean(db2 < 1.8 * tau_p)))
    mean_b = 0.5 * (float(np.mean(db1)) + float(np.mean(db2)))
    b_prox = float(np.exp(-0.5 * (mean_b / (0.85 * tau_p)) ** 2))

    surf_bidir = min(hit_ba, hit_ab) * 0.6 + 0.5 * (hit_ba + hit_ab) * 0.4
    return float(0.42 * surf_bidir + 0.28 * b_hit + 0.30 * b_prox)


def _build_pair_trees(analyses: Dict[str, FragmentAnalysis]):
    return {
        k: (cKDTree(a.fracture_pts), cKDTree(a.surface_pts), cKDTree(a.intact_pts))
        for k, a in analyses.items()
    }


def _tau_from_analyses(analyses: Dict[str, FragmentAnalysis]) -> float:
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    return max(scale / 38.0, 1e-4)


# =============================================================================
# Solver Family 1: Planar / Piecewise-Planar Fracture Contour SE(2) Matcher
# =============================================================================
def propose_planar_se2_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    max_patches_per_frag: Optional[int] = None,
    keep_per_pair: int = 6,
    target_pairs: Optional[set] = None,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    keys = sorted(analyses.keys(), key=int)
    n_frags = len(keys)
    if max_patches_per_frag is None:
        max_patches_per_frag = 24 if n_frags <= 10 else 20
    trees = _build_pair_trees(analyses)
    tau = _tau_from_analyses(analyses)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    # Select candidate planar fracture patches (exclude low-likelihood intact surfaces when fracture patches exist!)
    patch_bank: Dict[str, List[Tuple]] = {}
    for k in keys:
        all_pl = [p for p in analyses[k].patches if p.planarity >= 0.86 and len(p.boundary_pts) >= 5]
        high_lik = [p for p in all_pl if p.fracture_likelihood >= 0.50]
        cands = high_lik if len(high_lik) >= 2 else all_pl
        cands.sort(key=lambda p: -(p.fracture_likelihood * np.sqrt(p.area)))
        cands = cands[:max_patches_per_frag]
        entries = []
        for p in cands:
            B_pos = _plane_basis(p.normal, p.eigvecs[:, 2])
            B_neg = _plane_basis(-p.normal, p.eigvecs[:, 2])
            b2_pos = ((p.boundary_pts - p.centroid) @ B_pos.T)[:, :2]
            b2_neg = ((p.boundary_pts - p.centroid) @ B_neg.T)[:, :2]
            if len(b2_pos) > 48:
                ix = np.linspace(0, len(b2_pos) - 1, 48, dtype=int)
                b2_pos = b2_pos[ix]
                b2_neg = b2_neg[ix]
            entries.append((p, B_pos, B_neg, b2_pos, b2_neg, cKDTree(b2_pos)))
        patch_bank[k] = entries

    angles_sweep = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    cos_sw = np.cos(angles_sweep)
    sin_sw = np.sin(angles_sweep)

    edge_map: Dict[Tuple[str, str], List[PairEdge]] = {}
    for ki, kj in combinations(keys, 2):
        if target_pairs is not None and (ki, kj) not in target_pairs:
            continue
        ai, aj = analyses[ki], analyses[kj]
        fi_tree, si_tree, ii_tree = trees[ki]
        pi_list, pj_list = patch_bank[ki], patch_bank[kj]
        if not pi_list or not pj_list:
            continue
        raw_edges: List[PairEdge] = []
        for pA, B_dst, _, bA_2d, _, tree_A in pi_list:
            extA = float(np.sqrt(pA.eigvals[2])) + 1e-9
            for pB, _, B_src, _, bB_2d, _ in pj_list:
                # Area, extent & aspect compatibility (tighter prefilter on N>10 keeps 20-patch bank blazingly fast!)
                a_min = 0.32 if n_frags <= 8 else 0.50
                a_ratio = min(pA.area, pB.area) / (max(pA.area, pB.area) + 1e-12)
                if a_ratio < a_min:
                    continue
                extB = float(np.sqrt(pB.eigvals[2])) + 1e-9
                if min(extA, extB) / max(extA, extB) < (0.48 if n_frags <= 8 else 0.62):
                    continue
                aspA = min(pA.aspect, 20.0)
                aspB = min(pB.aspect, 20.0)
                if min(aspA, aspB) / max(aspA, aspB) < (0.42 if n_frags <= 8 else 0.55):
                    continue

                # Coarse 16-angle sweep in 2D
                cand_thetas = []
                # Always include PCA axes (0 and pi) plus sweep
                for idx_a, th in enumerate(angles_sweep):
                    c, s = cos_sw[idx_a], sin_sw[idx_a]
                    rot = np.column_stack([bB_2d[:, 0] * c - bB_2d[:, 1] * s,
                                           bB_2d[:, 0] * s + bB_2d[:, 1] * c])
                    d, _ = tree_A.query(rot, workers=1)
                    cand_thetas.append((float(np.mean(d)), float(th)))

                # Also add rim-intact-normal predicted angle if both patches have rim normals
                if pA.rim_intact_normal is not None and pB.rim_intact_normal is not None:
                    rA = (B_dst @ pA.rim_intact_normal)[:2]
                    rB = (B_src @ pB.rim_intact_normal)[:2]
                    if np.linalg.norm(rA) > 0.15 and np.linalg.norm(rB) > 0.15:
                        th_rim = float(np.arctan2(rA[1], rA[0]) - np.arctan2(rB[1], rB[0]))
                        cand_thetas.append((-1.0, th_rim))  # prioritize checking rim-aligned angle

                cand_thetas.sort(key=lambda x: x[0])
                # Take top 2 distinct angles, run 2D ICP + 3D scoring
                picked_th = []
                for _, th in cand_thetas:
                    if all(abs(np.arctan2(np.sin(th - u), np.cos(th - u))) > np.radians(20.0) for u in picked_th):
                        picked_th.append(th)
                    if len(picked_th) >= 2:
                        break

                best_local = None
                best_cong = 0.0
                for th in picked_th:
                    th_ref, t2_ref, err2d = _icp_2d(bB_2d, bA_2d, tree_A, th, np.zeros(2), steps=5)
                    if err2d > 0.42 * (extA + extB):
                        continue
                    T = _lift_se2_to_se3(pA.centroid, B_dst, pB.centroid, B_src, th_ref, t2_ref)
                    cong = _patch_congruence(pA, pB, T, tau)
                    if cong < 0.28:
                        continue
                    sc, fsup, icont, pen = score_pair_transform(
                        ai, aj, T, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    total_sc = sc + 4.4 * cong
                    if best_local is None or total_sc > best_local.score:
                        best_local = PairEdge(ki, kj, T, total_sc, fsup + cong, icont, pen, source="planar_se2")
                        best_cong = cong
                # Gate on patch congruence (works even when mating facet is 1% of a 15-piece fragment!)
                if best_local is not None and (best_cong >= 0.35 or best_local.frac_support > 0.45) and best_local.intrusion < 0.35:
                    T_pol = _local_fracture_icp(
                        pB.sample_pts, pB.sample_normals,
                        pA.sample_pts, pA.sample_normals, cKDTree(pA.sample_pts),
                        best_local.T, tau, steps=4,
                    )
                    cong2 = _patch_congruence(pA, pB, T_pol, tau)
                    sc2, fsup2, icont2, pen2 = score_pair_transform(
                        ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    total_sc2 = sc2 + 4.4 * cong2
                    if total_sc2 > best_local.score and pen2 < 0.35:
                        best_local = PairEdge(ki, kj, T_pol, total_sc2, fsup2 + cong2, icont2, pen2, source="planar_se2")
                    raw_edges.append(best_local)

        if raw_edges:
            kept = deduplicate_edges(raw_edges, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            if kept:
                edge_map[(ki, kj)] = kept
    return edge_map


# =============================================================================
# Solver Family 1b: Partial-Plane / Multi-Shard Split Fracture Matcher (9-20p!)
# =============================================================================
def propose_partial_planar_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    max_patches_per_frag: Optional[int] = None,
    keep_per_pair: int = 6,
    target_pairs: Optional[set] = None,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Match smaller planar fracture facets onto sub-regions of larger planar fracture facets.

    Essential for 5-20 fragment assemblies where one fracture plane was split across multiple shards.
    Aligns straight outer boundary segments (eliminating centroid bias!) and scores by one-way
    smaller-patch containment + intact-shell continuity + body non-penetration.
    """
    keys = sorted(analyses.keys(), key=int)
    n_frags = len(keys)
    if max_patches_per_frag is None:
        max_patches_per_frag = 14 if n_frags <= 8 else 10
    trees = _build_pair_trees(analyses)
    tau = _tau_from_analyses(analyses)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    patch_bank: Dict[str, List[Tuple]] = {}
    for k in keys:
        cands = [
            p for p in analyses[k].patches
            if p.planarity >= 0.86 and p.boundary_segments_3d is not None and len(p.boundary_segments_3d) >= 1
        ]
        cands.sort(key=lambda p: -(p.fracture_likelihood * np.sqrt(p.area)))
        cands = cands[:max_patches_per_frag]
        entries = []
        for p in cands:
            B_pos = _plane_basis(p.normal, p.eigvecs[:, 2])
            B_neg = _plane_basis(-p.normal, p.eigvecs[:, 2])
            s2_pos = ((p.sample_pts[::2] - p.centroid) @ B_pos.T)[:, :2]
            s2_neg = ((p.sample_pts[::2] - p.centroid) @ B_neg.T)[:, :2]
            segs3 = p.boundary_segments_3d[:4]
            seg2_pos = np.einsum("ijk,lk->ijl", segs3 - p.centroid, B_pos)[:, :, :2]
            seg2_neg = np.einsum("ijk,lk->ijl", segs3 - p.centroid, B_neg)[:, :, :2]
            entries.append((p, B_pos, B_neg, s2_pos, s2_neg, seg2_pos, seg2_neg, cKDTree(s2_pos)))
        patch_bank[k] = entries

    def _one_way_containment(p_small: PatchInfo, p_big: PatchInfo, T_small_to_big: np.ndarray) -> float:
        R, t = T_small_to_big[:3, :3], T_small_to_big[:3, 3]
        qs = p_small.sample_pts @ R.T + t
        qsn = p_small.sample_normals @ R.T
        d, idx = cKDTree(p_big.sample_pts).query(qs, workers=1)
        dot = np.einsum("ij,ij->i", qsn, p_big.sample_normals[idx])
        return float(np.mean((d < 2.4 * tau) & (dot < -0.7)))

    edge_map: Dict[Tuple[str, str], List[PairEdge]] = {}
    for ki, kj in combinations(keys, 2):
        if target_pairs is not None and (ki, kj) not in target_pairs:
            continue
        ai, aj = analyses[ki], analyses[kj]
        fi_tree, si_tree, ii_tree = trees[ki]
        pi_list, pj_list = patch_bank[ki], patch_bank[kj]
        if not pi_list or not pj_list:
            continue
        raw_edges: List[PairEdge] = []

        for pA, B_Apos, B_Aneg, sA_pos, sA_neg, segA_pos, segA_neg, treeA_pos in pi_list:
            for pB, B_Bpos, B_Bneg, sB_pos, sB_neg, segB_pos, segB_neg, treeB_pos in pj_list:
                a_ratio = min(pA.area, pB.area) / (max(pA.area, pB.area) + 1e-12)
                if not (0.08 <= a_ratio <= 0.85):
                    continue

                swapped = pB.area > pA.area
                if not swapped:
                    p_big, B_dst, s_big, seg_big, tree_big = pA, B_Apos, sA_pos, segA_pos, treeA_pos
                    p_sml, B_src, s_sml, seg_sml = pB, B_Bneg, sB_neg, segB_neg
                else:
                    p_big, B_dst, s_big, seg_big, tree_big = pB, B_Bpos, sB_pos, segB_pos, treeB_pos
                    p_sml, B_src, s_sml, seg_sml = pA, B_Aneg, sA_neg, segA_neg

                cand_2d = []
                for sb in seg_sml[:2]:
                    vb = sb[1] - sb[0]
                    lb = float(np.linalg.norm(vb))
                    if lb < 1.5 * tau:
                        continue
                    ang_b = float(np.arctan2(vb[1], vb[0]))
                    mb = 0.5 * (sb[0] + sb[1])
                    for sa in seg_big[:3]:
                        va = sa[1] - sa[0]
                        la = float(np.linalg.norm(va))
                        if la < 0.5 * lb:
                            continue
                        ang_a = float(np.arctan2(va[1], va[0]))
                        ma = 0.5 * (sa[0] + sa[1])
                        for flip in (0.0, np.pi):
                            th = ang_a - ang_b + flip
                            c, s = np.cos(th), np.sin(th)
                            R2 = np.array([[c, -s], [s, c]])
                            anchors_t = [
                                ma - R2 @ mb,
                                sa[0] - R2 @ (sb[0] if flip == 0.0 else sb[1]),
                                sa[1] - R2 @ (sb[1] if flip == 0.0 else sb[0]),
                            ]
                            for t2 in anchors_t:
                                q2 = s_sml @ R2.T + t2
                                d2, _ = tree_big.query(q2, workers=1)
                                cov = float(np.mean(d2 < 2.6 * tau))
                                if cov >= 0.62:
                                    cand_2d.append((cov, -float(np.mean(d2)), th, t2))

                if not cand_2d:
                    continue
                cand_2d.sort(key=lambda x: (-x[0], -x[1]))

                best_e = None
                tested = []
                for cov2, _, th, t2 in cand_2d:
                    if any(abs(np.arctan2(np.sin(th - u), np.cos(th - u))) < np.radians(15) and np.linalg.norm(t2 - v) < 2.5 * tau for u, v in tested):
                        continue
                    tested.append((th, t2))
                    T_s2b = _lift_se2_to_se3(p_big.centroid, B_dst, p_sml.centroid, B_src, th, t2)
                    cont = _one_way_containment(p_sml, p_big, T_s2b)
                    if cont < 0.55:
                        continue
                    T_j2i = np.linalg.inv(T_s2b) if swapped else T_s2b
                    sc, fsup, icont, pen = score_pair_transform(
                        ai, aj, T_j2i, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    if pen >= 0.30:
                        continue
                    total_sc = sc + 2.4 * cont + 0.6 * cov2
                    if best_e is None or total_sc > best_e.score:
                        best_e = PairEdge(ki, kj, T_j2i, total_sc, fsup + cont, icont, pen, source="partial_planar")
                    if len(tested) >= 2:
                        break

                if best_e is not None and best_e.frac_support > 0.45:
                    T_pol = _local_fracture_icp(
                        aj.fracture_pts[::3], aj.fracture_normals[::3],
                        ai.fracture_pts, ai.fracture_normals, fi_tree,
                        best_e.T, tau, steps=4,
                    )
                    sc2, fsup2, icont2, pen2 = score_pair_transform(
                        ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    T_s2b_pol = np.linalg.inv(T_pol) if swapped else T_pol
                    cont2 = _one_way_containment(p_sml, p_big, T_s2b_pol)
                    total_sc2 = sc2 + 2.4 * cont2 + 0.5 * cont2
                    if pen2 < 0.30 and total_sc2 > best_e.score:
                        best_e = PairEdge(ki, kj, T_pol, total_sc2, fsup2 + cont2, icont2, pen2, source="partial_planar")
                    raw_edges.append(best_e)

        if raw_edges:
            kept = deduplicate_edges(raw_edges, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            if kept:
                edge_map[(ki, kj)] = kept
    return edge_map


# =============================================================================
# Solver Family 2: Thin-Wall Ribbon & Darboux-Frame Seam Matcher
# =============================================================================
def propose_ribbon_seam_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    max_ribbons_per_frag: Optional[int] = None,
    keep_per_pair: int = 6,
    target_pairs: Optional[set] = None,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    keys = sorted(analyses.keys(), key=int)
    n_frags = len(keys)
    if max_ribbons_per_frag is None:
        max_ribbons_per_frag = 18 if n_frags <= 6 else (14 if n_frags <= 10 else 11)
    trees = _build_pair_trees(analyses)
    tau = _tau_from_analyses(analyses)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    ribbon_bank: Dict[str, List[PatchInfo]] = {}
    for k in keys:
        cands = [p for p in analyses[k].patches if (p.aspect >= 3.0 or p.kind == "ribbon" or p.fracture_likelihood >= 0.55) and p.rim_dihedral_deg >= 22.0]
        if not cands:
            cands = [p for p in analyses[k].patches if p.fracture_likelihood >= 0.45]
        cands.sort(key=lambda p: -(p.fracture_likelihood * np.sqrt(p.eigvals[2])))
        ribbon_bank[k] = cands[:max_ribbons_per_frag]

    edge_map: Dict[Tuple[str, str], List[PairEdge]] = {}
    for ki, kj in combinations(keys, 2):
        if target_pairs is not None and (ki, kj) not in target_pairs:
            continue
        ai, aj = analyses[ki], analyses[kj]
        fi_tree, si_tree, ii_tree = trees[ki]
        ri_list, rj_list = ribbon_bank[ki], ribbon_bank[kj]
        if not ri_list or not rj_list:
            continue
        raw_edges: List[PairEdge] = []
        for pA in ri_list:
            lenA = float(np.sqrt(pA.eigvals[2])) + 1e-9
            widA = float(np.sqrt(pA.eigvals[1])) + 1e-9
            B_dst_t = _plane_basis(pA.normal, pA.eigvecs[:, 2])
            B_dst_r = _plane_basis(pA.normal, pA.rim_intact_normal) if pA.rim_intact_normal is not None else None
            for pB in rj_list:
                lenB = float(np.sqrt(pB.eigvals[2])) + 1e-9
                widB = float(np.sqrt(pB.eigvals[1])) + 1e-9
                if min(lenA, lenB) / max(lenA, lenB) < 0.35:
                    continue
                if min(widA, widB) / max(widA, widB) < 0.25:
                    continue
                # Build candidate Darboux-frame alignments (n_B -> -n_A, tangent -> +/- tangent, rim -> +rim)
                cand_Ts = []
                B_src_t = _plane_basis(-pB.normal, pB.eigvecs[:, 2])
                for th in (0.0, np.pi):
                    cand_Ts.append(_lift_se2_to_se3(pA.centroid, B_dst_t, pB.centroid, B_src_t, th, np.zeros(2)))
                if B_dst_r is not None and pB.rim_intact_normal is not None:
                    B_src_r = _plane_basis(-pB.normal, pB.rim_intact_normal)
                    cand_Ts.append(_lift_se2_to_se3(pA.centroid, B_dst_r, pB.centroid, B_src_r, 0.0, np.zeros(2)))

                best_e = None
                for T0 in cand_Ts:
                    T_pol = _local_fracture_icp(
                        pB.sample_pts, pB.sample_normals,
                        pA.sample_pts, pA.sample_normals, cKDTree(pA.sample_pts),
                        T0, tau, steps=5,
                    )
                    cong = _patch_congruence(pA, pB, T_pol, tau)
                    if cong < 0.20:
                        continue
                    sc, fsup, icont, pen = score_pair_transform(
                        ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    total_sc = sc + 3.0 * cong
                    if best_e is None or total_sc > best_e.score:
                        best_e = PairEdge(ki, kj, T_pol, total_sc, fsup + cong, icont, pen, source="ribbon_seam")
                if best_e is not None and best_e.frac_support > 0.42 and best_e.intrusion < 0.35:
                    raw_edges.append(best_e)

        if raw_edges:
            kept = deduplicate_edges(raw_edges, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            if kept:
                edge_map[(ki, kj)] = kept
    return edge_map


# =============================================================================
# Solver Family 3: Fracture-Masked 3D Descriptor & Compatibility Graph
# =============================================================================
def propose_fracture_3d_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    keep_per_pair: int = 6,
    target_pairs: Optional[set] = None,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    import open3d as o3d

    keys = sorted(analyses.keys(), key=int)
    trees = _build_pair_trees(analyses)
    tau = _tau_from_analyses(analyses)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    voxel = max(tau * 0.9, 1e-4)

    # Precompute FPFH ONLY on fracture_pts (both +normal and -normal for complementary surfaces)
    max_kp = 300 if len(keys) <= 8 else 150
    f_pos: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    f_neg: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in keys:
        pts = analyses[k].fracture_pts
        nrm = analyses[k].fracture_normals
        for sign, store in ((1.0, f_pos), (-1.0, f_neg)):
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
            pc.normals = o3d.utility.Vector3dVector(nrm * sign)
            pc = pc.voxel_down_sample(voxel)
            if len(pc.points) < 20:
                pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[::2]))
                pc.normals = o3d.utility.Vector3dVector(nrm[::2] * sign)
            feat = o3d.pipelines.registration.compute_fpfh_feature(
                pc, o3d.geometry.KDTreeSearchParamHybrid(radius=5.0 * voxel, max_nn=60)
            )
            arr_p = np.asarray(pc.points, dtype=np.float64).copy()
            arr_n = np.asarray(pc.normals, dtype=np.float64).copy()
            arr_f = np.asarray(feat.data, dtype=np.float64).T.copy()
            if len(arr_p) > max_kp:
                sel_k = np.linspace(0, len(arr_p) - 1, max_kp, dtype=int)
                arr_p, arr_n, arr_f = arr_p[sel_k], arr_n[sel_k], arr_f[sel_k]
            arr_f /= np.maximum(np.linalg.norm(arr_f, axis=1, keepdims=True), 1e-12)
            store[k] = (arr_p, arr_n, arr_f)

    rng = np.random.default_rng(seed)
    edge_map: Dict[Tuple[str, str], List[PairEdge]] = {}
    for ki, kj in combinations(keys, 2):
        if target_pairs is not None and (ki, kj) not in target_pairs:
            continue
        ai, aj = analyses[ki], analyses[kj]
        fi_tree, si_tree, ii_tree = trees[ki]
        ti, tni, tfi = f_pos[ki]
        sj, snj_flip, sfj = f_neg[kj]
        if min(len(ti), len(sj)) < 16:
            continue

        # Nearest feature matches + compatibility-graph triplet sampling (fast)
        k_nn = min(3 if len(keys) <= 8 else 2, len(ti))
        _, match = cKDTree(tfi).query(sfj, k=k_nn, workers=1)
        if match.ndim == 1:
            match = match[:, None]
        s_ids = np.repeat(np.arange(len(sj)), k_nn)
        t_ids = match.ravel()

        nb_k = min(18, len(sj))
        _, nb = cKDTree(sj).query(sj, k=nb_k, workers=1)
        nb = nb[:, 1:]

        edge_tol = 2.6 * voxel
        votes = np.zeros(len(s_ids), dtype=np.int32)
        compat = []
        for idx_c, (si_pt, tj_pt) in enumerate(zip(s_ids, t_ids)):
            alt = (nb[si_pt, :, None] * k_nn + np.arange(k_nn)).ravel()
            a_s, a_t = s_ids[alt], t_ids[alt]
            ds = sj[a_s] - sj[si_pt]
            dt = ti[a_t] - ti[tj_pt]
            ls = np.linalg.norm(ds, axis=1)
            lt = np.linalg.norm(dt, axis=1)
            cs = np.einsum("ij,j->i", snj_flip[a_s], snj_flip[si_pt])
            ct = np.einsum("ij,j->i", tni[a_t], tni[tj_pt])
            good = (np.abs(ls - lt) < edge_tol) & (np.abs(cs - ct) < 0.35) & (ls > 2.0 * voxel) & (a_t != tj_pt)
            sel = alt[good]
            compat.append(sel)
            votes[idx_c] = len(sel)

        max_piv = 70 if len(keys) <= 8 else 36
        pivots = np.argsort(-votes, kind="stable")[:max_piv]
        raw_edges: List[PairEdge] = []
        for c in pivots:
            alts = compat[c]
            if len(alts) < 2:
                continue
            for _ in range(2):
                a, b = rng.choice(alts, 2, replace=False)
                tri = np.array([c, a, b])
                xs, xt = sj[s_ids[tri]], ti[t_ids[tri]]
                if np.linalg.norm(np.cross(xs[1] - xs[0], xs[2] - xs[0])) < voxel ** 2:
                    continue
                if abs(np.linalg.norm(xs[1] - xs[2]) - np.linalg.norm(xt[1] - xt[2])) > edge_tol:
                    continue
                # Kabsch
                mu_s, mu_t = xs.mean(axis=0), xt.mean(axis=0)
                U, _, Vt = np.linalg.svd((xs - mu_s).T @ (xt - mu_t))
                R = Vt.T @ U.T
                if np.linalg.det(R) < 0:
                    Vt[-1] *= -1
                    R = Vt.T @ U.T
                # Check normal agreement on the triplet
                if float(np.mean(np.einsum("ij,ij->i", snj_flip[s_ids[tri]] @ R.T, tni[t_ids[tri]]))) < 0.6:
                    continue
                T = np.eye(4, dtype=np.float64)
                T[:3, :3] = R
                T[:3, 3] = mu_t - R @ mu_s
                sc, fsup, icont, pen = score_pair_transform(
                    ai, aj, T, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                )
                if fsup > 0.22 and pen < 0.35:
                    raw_edges.append(PairEdge(ki, kj, T, sc, fsup, icont, pen, source="fracture_3d"))

        if raw_edges:
            top = deduplicate_edges(raw_edges, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            polished = []
            for e in top:
                T_pol = _local_fracture_icp(
                    aj.fracture_pts[::3], aj.fracture_normals[::3],
                    ai.fracture_pts, ai.fracture_normals, fi_tree,
                    e.T, tau, steps=4,
                )
                sc2, fsup2, icont2, pen2 = score_pair_transform(
                    ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                )
                polished.append(PairEdge(ki, kj, T_pol, sc2, fsup2, icont2, pen2, source="fracture_3d") if sc2 > e.score else e)
            kept = deduplicate_edges(polished, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            if kept:
                edge_map[(ki, kj)] = kept
    return edge_map


# =============================================================================
# Solver Family 4: Surface-of-Revolution Axial Shell Solver
# =============================================================================
def propose_axial_shell_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    keep_per_pair: int = 6,
    target_pairs: Optional[set] = None,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    keys = sorted(analyses.keys(), key=int)
    trees = _build_pair_trees(analyses)
    tau = _tau_from_analyses(analyses)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    # Filter fragments with reliable revolution-axis fits (relaxed slightly so curved Vase/Bowl shards qualify!)
    valid = {
        k: a.axis_fit for k, a in analyses.items()
        if a.axis_fit is not None and a.axis_fit["residual"] < 0.068 and a.axis_fit.get("drift_deg", 90.0) < 14.0
    }
    if len(valid) < 2:
        return {}

    def axial_frame(axis: np.ndarray, point: np.ndarray, sign: float) -> Tuple[np.ndarray, np.ndarray]:
        B = _plane_basis(axis * sign)  # row 2 is axis*sign
        return B, point

    # Precompute radial profile r(z) for each valid fragment to match axial offsets accurately!
    def radial_profile(frag: FragmentAnalysis, B: np.ndarray, c: np.ndarray):
        q = (frag.intact_pts[::3] - c) @ B.T
        z = q[:, 2]
        r = np.hypot(q[:, 0], q[:, 1])
        return z, r

    edge_map: Dict[Tuple[str, str], List[PairEdge]] = {}
    phis = np.linspace(0.0, 2.0 * np.pi, 18, endpoint=False)

    for ki, kj in combinations(keys, 2):
        if target_pairs is not None and (ki, kj) not in target_pairs:
            continue
        if ki not in valid or kj not in valid:
            continue
        ai, aj = analyses[ki], analyses[kj]
        fi_tree, si_tree, ii_tree = trees[ki]
        B_i, c_i = axial_frame(valid[ki]["axis"], valid[ki]["point"], 1.0)
        qi_f = (ai.fracture_pts[::3] - c_i) @ B_i.T
        zi_min, zi_max = float(np.percentile(qi_f[:, 2], 5)), float(np.percentile(qi_f[:, 2], 95))
        zi_med = float(np.median(qi_f[:, 2]))
        zi_prof, ri_prof = radial_profile(ai, B_i, c_i)

        raw_edges: List[PairEdge] = []
        for sign in (1.0, -1.0):
            B_j, c_j = axial_frame(valid[kj]["axis"], valid[kj]["point"], sign)
            qj_f = (aj.fracture_pts[::3] - c_j) @ B_j.T
            zj_min, zj_max = float(np.percentile(qj_f[:, 2], 5)), float(np.percentile(qj_f[:, 2], 95))
            zj_med = float(np.median(qj_f[:, 2]))
            zj_prof, rj_prof = radial_profile(aj, B_j, c_j)

            # Match radial profile r(z) over candidate dz grid + natural fracture height alignments
            dz_base = [zi_med - zj_med, zi_max - zj_min, zi_min - zj_max]
            # Find best radial-profile matching dz on a 15-point grid spanning feasible overlap
            dz_lo = float(np.percentile(zi_prof, 5) - np.percentile(zj_prof, 95))
            dz_hi = float(np.percentile(zi_prof, 95) - np.percentile(zj_prof, 5))
            if dz_hi > dz_lo + 1e-5:
                grid_dz = np.linspace(dz_lo, dz_hi, 15)
                best_r_dz = None
                for dz_g in grid_dz:
                    # Compare median radii in overlapping z bins
                    zj_s = zj_prof + dz_g
                    ov_lo = max(float(zi_prof.min()), float(zj_s.min()))
                    ov_hi = min(float(zi_prof.max()), float(zj_s.max()))
                    if ov_hi - ov_lo < 0.05 * scale:
                        continue
                    edges_b = np.linspace(ov_lo, ov_hi, 7)
                    errs = []
                    for b0, b1 in zip(edges_b[:-1], edges_b[1:]):
                        mi = (zi_prof >= b0) & (zi_prof <= b1)
                        mj = (zj_s >= b0) & (zj_s <= b1)
                        if mi.sum() >= 3 and mj.sum() >= 3:
                            errs.append(abs(float(np.median(ri_prof[mi])) - float(np.median(rj_prof[mj]))))
                    if len(errs) >= 2:
                        e_val = float(np.mean(errs))
                        if best_r_dz is None or e_val < best_r_dz[0]:
                            best_r_dz = (e_val, float(dz_g))
                if best_r_dz is not None:
                    dz_base.append(best_r_dz[1])

            for dz in dz_base:
                # Coarse azimuthal sweep on fracture point proximity
                best_phis = []
                for phi in phis:
                    cp, sp = np.cos(phi), np.sin(phi)
                    R_z = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
                    R = B_i.T @ R_z @ B_j
                    t = c_i + B_i.T @ np.array([0.0, 0.0, dz]) - R @ c_j
                    T = np.eye(4, dtype=np.float64)
                    T[:3, :3] = R
                    T[:3, 3] = t
                    q = aj.fracture_pts[::5] @ R.T + t
                    d, _ = fi_tree.query(q, workers=1)
                    k_hit = min(30, len(d))
                    d_top = float(np.mean(np.partition(d, k_hit - 1)[:k_hit]))
                    best_phis.append((d_top, T))

                best_phis.sort(key=lambda x: x[0])
                for _, T0 in best_phis[:2]:
                    T_pol = _local_fracture_icp(
                        aj.fracture_pts[::3], aj.fracture_normals[::3],
                        ai.fracture_pts, ai.fracture_normals, fi_tree,
                        T0, tau, steps=5,
                    )
                    sc, fsup, icont, pen = score_pair_transform(
                        ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    if fsup > 0.22 and pen < 0.35:
                        raw_edges.append(PairEdge(ki, kj, T_pol, sc, fsup, icont, pen, source="axial_shell"))

        if raw_edges:
            kept = deduplicate_edges(raw_edges, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            if kept:
                edge_map[(ki, kj)] = kept
    return edge_map


def merge_edge_maps(
    edge_maps: List[Dict[Tuple[str, str], List[PairEdge]]],
    analyses: Dict[str, FragmentAnalysis],
    keep_per_pair: int = 8,
    min_frac_support: float = 0.38,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Fuse high-confidence pairwise SE(3) edge proposals from complementary solver families."""
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    combined: Dict[Tuple[str, str], List[PairEdge]] = {}
    for em in edge_maps:
        for pair, elist in em.items():
            filtered = [e for e in elist if e.frac_support >= min_frac_support and e.intrusion < 0.30]
            if filtered:
                combined.setdefault(pair, []).extend(filtered)
    out: Dict[Tuple[str, str], List[PairEdge]] = {}
    for pair, elist in combined.items():
        _, kj = pair
        out[pair] = deduplicate_edges(elist, analyses[kj].surface_pts.mean(axis=0), scale, keep=keep_per_pair)
    return out


# =============================================================================
# Solver Family 5: Coplanar 2D Jigsaw Contour Solver (Mirrors, Plates, Cookies!)
# =============================================================================
def propose_planar_2d_jigsaw_edges(
    analyses: Dict[str, FragmentAnalysis],
    *,
    keep_per_pair: int = 6,
    target_pairs: Optional[set] = None,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Coplanar 2D jigsaw matching for flat/thin plate-like objects (Mirror, Plate, Cookie).

    Aligns each fragment's dominant flat face onto a shared z=0 plane (eliminating 3 DoF
    and preventing flat front/back face-to-face stacking!), then matches side-edge fracture
    ribbons (perpendicular to the flat plane) in 2D with strict 2D footprint non-overlap.
    """
    keys = sorted(analyses.keys(), key=int)
    trees = _build_pair_trees(analyses)
    tau = _tau_from_analyses(analyses)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    # Identify dominant flat face + perpendicular side-fracture patches per fragment
    flat_bank: Dict[str, Tuple[PatchInfo, np.ndarray, np.ndarray, np.ndarray, List[Tuple[PatchInfo, np.ndarray, np.ndarray, float]]]] = {}
    for k in keys:
        a = analyses[k]
        flat_cands = [p for p in a.patches if p.planarity >= 0.92 and p.area_ratio >= 0.16]
        if not flat_cands:
            continue
        dom = max(flat_cands, key=lambda p: p.area)
        n_dom = _unit(dom.normal)
        B_pos = _plane_basis(n_dom, dom.eigvecs[:, 2])
        B_neg = _plane_basis(-n_dom, dom.eigvecs[:, 2])
        # 2D footprint of the flat face (for instant 2D overlap rejection!)
        fp2 = ((dom.sample_pts[::2] - dom.centroid) @ B_pos.T)[:, :2]
        # Side fracture patches: nearly perpendicular to dominant flat face
        sides = []
        for p in a.patches:
            if p.patch_id == dom.patch_id:
                continue
            if abs(float(p.normal @ n_dom)) < 0.45 and p.area > 0.0:
                seg_len = float(np.sqrt(p.eigvals[2])) * 2.0
                if seg_len >= 1.5 * tau:
                    sides.append((p, p.centroid, p.normal, seg_len))
        sides.sort(key=lambda x: -x[3])
        if sides:
            flat_bank[k] = (dom, B_pos, B_neg, fp2, sides[:10])

    if len(flat_bank) < 2:
        return {}

    edge_map: Dict[Tuple[str, str], List[PairEdge]] = {}
    for ki, kj in combinations(keys, 2):
        if target_pairs is not None and (ki, kj) not in target_pairs:
            continue
        if ki not in flat_bank or kj not in flat_bank:
            continue
        ai, aj = analyses[ki], analyses[kj]
        fi_tree, si_tree, ii_tree = trees[ki]
        dom_i, B_i_pos, _, fp2_i, sides_i = flat_bank[ki]
        dom_j, B_j_pos, B_j_neg, _, sides_j = flat_bank[kj]
        tree_fp_i = cKDTree(fp2_i)

        raw_edges: List[PairEdge] = []
        for pA, cA, nA, lenA in sides_i:
            cA2 = (B_i_pos @ (cA - dom_i.centroid))[:2]
            nA2 = (B_i_pos @ nA)[:2]
            nnA = float(np.linalg.norm(nA2))
            if nnA < 0.2:
                continue
            ang_nA = float(np.arctan2(nA2[1], nA2[0]))

            for pB, cB, nB, lenB in sides_j:
                # Compatible side-edge lengths (allow partial contact up to 2.8x)
                if min(lenA, lenB) / max(lenA, lenB) < 0.36:
                    continue
                best_e = None
                for B_j in (B_j_pos, B_j_neg):
                    cB2 = (B_j @ (cB - dom_j.centroid))[:2]
                    nB2 = (B_j @ nB)[:2]
                    if float(np.linalg.norm(nB2)) < 0.2:
                        continue
                    # Rotate in-plane so nB2 -> -nA2 (opposing side fracture normals!)
                    ang_nB = float(np.arctan2(nB2[1], nB2[0]))
                    th = ang_nA + np.pi - ang_nB
                    c, s = np.cos(th), np.sin(th)
                    R2 = np.array([[c, -s], [s, c]])
                    t2 = cA2 - R2 @ cB2

                    # Instant 2D footprint non-overlap check: shards on the same plate MUST NOT overlap!
                    fp2_j_local = ((dom_j.sample_pts[::3] - dom_j.centroid) @ B_j.T)[:, :2]
                    q_fp = fp2_j_local @ R2.T + t2
                    d_ov, _ = tree_fp_i.query(q_fp, workers=1)
                    if float(np.mean(d_ov < 1.2 * tau)) > 0.15:
                        continue

                    # Lift using pA.centroid <-> pB.centroid so front-vs-back flat faces never cause a 1x-thickness z-shift!
                    T = _lift_se2_to_se3(pA.centroid, B_i_pos, pB.centroid, B_j, th, np.zeros(2))
                    # Polish along the side seam with 3D fracture ICP
                    T_pol = _local_fracture_icp(
                        pB.sample_pts, pB.sample_normals,
                        pA.sample_pts, pA.sample_normals, cKDTree(pA.sample_pts),
                        T, tau, steps=4,
                    )
                    cong = _patch_congruence(pA, pB, T_pol, tau)
                    if cong < 0.22:
                        continue
                    sc, fsup, icont, pen = score_pair_transform(
                        ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                    )
                    # Reward coplanar flat faces + opposing side-edge congruence!
                    coplanar = abs(float((T_pol[:3, :3] @ dom_j.normal) @ dom_i.normal))
                    total_sc = sc + 3.2 * cong + 1.0 * coplanar
                    if pen < 0.30 and (best_e is None or total_sc > best_e.score):
                        best_e = PairEdge(ki, kj, T_pol, total_sc, fsup + cong, icont, pen, source="planar_2d_jigsaw")
                if best_e is not None:
                    raw_edges.append(best_e)

        if raw_edges:
            kept = deduplicate_edges(raw_edges, aj.surface_pts.mean(axis=0), scale, keep=keep_per_pair)
            if kept:
                edge_map[(ki, kj)] = kept
    return edge_map


SOLVER_REGISTRY = {
    "planar_se2": propose_planar_se2_edges,
    "partial_planar": propose_partial_planar_edges,
    "planar_2d_jigsaw": propose_planar_2d_jigsaw_edges,
    "ribbon_seam": propose_ribbon_seam_edges,
    "fracture_3d": propose_fracture_3d_edges,
    "axial_shell": propose_axial_shell_edges,
}


def run_solver_family(
    solver_id: str,
    analyses: Dict[str, FragmentAnalysis],
    *,
    seed: int = 42,
    beam_width: int = 8,
    keep: int = 6,
    refine_steps: int = 4,
    target_pairs: Optional[set] = None,
) -> Tuple[List[Dict], Dict[Tuple[str, str], List[PairEdge]], float]:
    """Run any named solver family (v5 orthogonal paradigms or legacy primitives)."""
    t0 = time.perf_counter()
    if solver_id in ("unified_fracture", "anchor_axial_ring", "coplanar_jigsaw"):
        from .orthogonal_solvers import ORTHOGONAL_REGISTRY
        edge_map = ORTHOGONAL_REGISTRY[solver_id](analyses, seed=seed)
    elif solver_id in SOLVER_REGISTRY:
        edge_map = SOLVER_REGISTRY[solver_id](analyses, target_pairs=target_pairs, seed=seed)
    else:
        raise ValueError(f"Unknown solver_id: {solver_id}")
    cands = assemble_pose_graph(
        analyses,
        edge_map,
        beam_width=beam_width,
        keep=keep,
        refine_steps=refine_steps,
        method_name=solver_id,
    )
    return cands, edge_map, float(time.perf_counter() - t0)
