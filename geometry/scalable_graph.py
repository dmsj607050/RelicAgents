"""Scalable 2-20 fragment global pose-graph assembly, 3-cycle verification, and joint refinement.

Operates strictly on input fragment analyses and pairwise rigid transform proposals.
No ground-truth labels, object IDs, or canonical coordinates are used.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .fracture_patches import FragmentAnalysis


@dataclass
class PairEdge:
    src: str        # fragment j (mapped into i's frame)
    dst: str        # fragment i
    T: np.ndarray   # (4, 4) SE(3) mapping src -> dst
    score: float
    frac_support: float
    intact_cont: float
    intrusion: float
    source: str = ""
    cycle_boost: float = 0.0


def _inv_se3(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -(R.T @ t)
    return out


def _pose_delta(T1: np.ndarray, T2: np.ndarray, center: np.ndarray, scale: float) -> Tuple[float, float]:
    """Return (geodesic_angle_deg, normalized_centroid_shift)."""
    rel = T1[:3, :3] @ T2[:3, :3].T
    tr = np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)
    ang = float(np.degrees(np.arccos(tr)))
    c1 = T1[:3, :3] @ center + T1[:3, 3]
    c2 = T2[:3, :3] @ center + T2[:3, 3]
    shift = float(np.linalg.norm(c1 - c2) / max(scale, 1e-9))
    return ang, shift


def score_pair_transform(
    frag_dst: FragmentAnalysis,
    frag_src: FragmentAnalysis,
    T_src_to_dst: np.ndarray,
    *,
    dst_frac_tree: cKDTree,
    dst_surf_tree: cKDTree,
    dst_intact_tree: cKDTree,
    tau: float,
) -> Tuple[float, float, float, float]:
    """Evaluate physical plausibility of placing frag_src onto frag_dst via T_src_to_dst.

    Returns (composite_score, fracture_support, intact_continuity, intrusion_penalty).
    Key anti-flip principle:
      - Fracture faces MUST touch with OPPOSING normals (dot < -0.6).
      - Intact surfaces near the seam MUST have CONSISTENT normals (dot > +0.3), NOT opposing!
      - Intact surfaces touching with opposing normals indicate a 180-degree outer-wall sandwich -> PENALIZED!
      - Points penetrating deeply behind the target surface (signed distance < -0.35*tau) -> PENALIZED!
    """
    R = T_src_to_dst[:3, :3]
    t = T_src_to_dst[:3, 3]

    # 1. Fracture-to-fracture opposing contact
    fp = frag_src.fracture_pts[::2]
    fn = frag_src.fracture_normals[::2]
    q_f = fp @ R.T + t
    qn_f = fn @ R.T
    d_f, idx_f = dst_frac_tree.query(q_f, workers=1)
    dot_f = np.einsum("ij,ij->i", qn_f, frag_dst.fracture_normals[idx_f])
    near_f = np.exp(-0.5 * (d_f / (1.4 * tau)) ** 2)
    opposing_f = np.maximum(0.0, -dot_f)
    w_f = near_f * (opposing_f ** 2)
    k_top = min(50, len(w_f))
    frac_support = float(np.mean(np.partition(w_f, -k_top)[-k_top:])) + 1.5 * float(np.mean(w_f))
    # Also check fraction of fracture points achieving tight contact (< 2.5*tau and dot < -0.6)
    tight_hit = float(np.mean((d_f < 2.5 * tau) & (dot_f < -0.6)))
    frac_support += 1.2 * tight_hit

    # 2. Intact-to-intact seam continuity vs anti-sandwich penalty
    ip = frag_src.intact_pts[::3]
    inrm = frag_src.intact_normals[::3]
    q_i = ip @ R.T + t
    qn_i = inrm @ R.T
    d_i, idx_i = dst_intact_tree.query(q_i, workers=1)
    dot_i = np.einsum("ij,ij->i", qn_i, frag_dst.intact_normals[idx_i])
    seam_band = (d_i < 3.5 * tau)
    if np.any(seam_band):
        # Smooth continuation across seam has dot_i > 0; 180-deg sandwich has dot_i < -0.3
        pos_cont = float(np.mean(np.maximum(0.0, dot_i[seam_band])))
        sandwich = float(np.mean(np.maximum(0.0, -dot_i[seam_band] - 0.25)))
        # Fraction of intact points in seam band (too large => overlapping whole shells!)
        overlap_frac = float(np.mean(d_i < 1.2 * tau))
        intact_cont = 0.6 * pos_cont - 2.2 * sandwich - 1.8 * max(0.0, overlap_frac - 0.12)
    else:
        intact_cont = -0.15

    # 3. Volumetric / surface intrusion check (using full surface of src vs dst)
    sp = frag_src.surface_pts[::4]
    q_s = sp @ R.T + t
    d_s, idx_s = dst_surf_tree.query(q_s, workers=1)
    # Signed distance relative to dst outward normal: negative => inside dst!
    signed = np.einsum("ij,ij->i", q_s - frag_dst.surface_pts[idx_s], frag_dst.surface_normals[idx_s])
    # Only flag interior intrusion (points clearly behind dst surface, not right on the mating seam)
    # Exclude points very close to opposing fracture contact
    sn = frag_src.surface_normals[::4] @ R.T
    sdot = np.einsum("ij,ij->i", sn, frag_dst.surface_normals[idx_s])
    in_body = (d_s < 6.0 * tau) & (signed < -0.6 * tau) & (sdot > -0.75)
    deep_pen = np.clip((-signed[in_body] / tau - 0.6), 0.0, 3.0) if np.any(in_body) else np.zeros(0)
    intrusion = float(deep_pen.sum() / max(len(q_s), 1))

    composite = 1.6 * frac_support + 0.9 * intact_cont - 4.5 * intrusion
    return composite, frac_support, intact_cont, intrusion


def deduplicate_edges(
    edges: List[PairEdge],
    src_center: np.ndarray,
    scale: float,
    *,
    ang_tol: float = 12.0,
    shift_tol: float = 0.05,
    keep: int = 8,
) -> List[PairEdge]:
    """Keep top diverse SE(3) proposals for a single ordered pair."""
    ordered = sorted(edges, key=lambda e: -e.score)
    kept: List[PairEdge] = []
    for e in ordered:
        is_dup = False
        for prev in kept:
            ang, sh = _pose_delta(e.T, prev.T, src_center, scale)
            if ang < ang_tol and sh < shift_tol:
                is_dup = True
                break
        if not is_dup:
            kept.append(e)
            if len(kept) >= keep:
                break
    return kept


def boost_cycle_consistency(
    edge_map: Dict[Tuple[str, str], List[PairEdge]],
    analyses: Dict[str, FragmentAnalysis],
    *,
    ang_tol: float = 12.0,
    shift_tol: float = 0.05,
    max_per_pair: int = 5,
) -> None:
    """In-place 3-cycle consistency boost across triples (i, j, k).

    Works cleanly up to N=20 (C(20,3)=1140 triples).
    If T_{j->i} @ T_{k->j} agrees with some proposal T_{k->i}, all three edges receive a boost.
    """
    keys = sorted(analyses.keys(), key=int)
    if len(keys) < 3:
        return
    centers = {k: analyses[k].surface_pts.mean(axis=0) for k in keys}
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9

    # Map every unordered pair (u, v) with u < v -> list of PairEdge mapping v -> u
    for i_idx in range(len(keys)):
        ki = keys[i_idx]
        for j_idx in range(i_idx + 1, len(keys)):
            kj = keys[j_idx]
            e_ij = edge_map.get((ki, kj), [])[:max_per_pair]
            if not e_ij:
                continue
            for k_idx in range(j_idx + 1, len(keys)):
                kk = keys[k_idx]
                e_jk = edge_map.get((kj, kk), [])[:max_per_pair]
                e_ik = edge_map.get((ki, kk), [])[:max_per_pair]
                if not e_jk or not e_ik:
                    continue
                ck = centers[kk]
                # Check triple consistency
                for a in e_ij:
                    for b in e_jk:
                        T_comp = a.T @ b.T
                        for c in e_ik:
                            ang, sh = _pose_delta(T_comp, c.T, ck, scale)
                            if ang < ang_tol and sh < shift_tol:
                                w = float(np.exp(-0.5 * ((ang / ang_tol) ** 2 + (sh / shift_tol) ** 2)))
                                a.cycle_boost += w
                                b.cycle_boost += w
                                c.cycle_boost += w


def _global_placement_penalty(
    placed_pts: np.ndarray,
    placed_nrm: np.ndarray,
    placed_tree: cKDTree,
    cand_frag: FragmentAnalysis,
    T_cand: np.ndarray,
    tau: float,
) -> Tuple[float, float]:
    """Fast O(|P_cand|) contact & intrusion score of cand_frag against ALL already-placed fragments."""
    R = T_cand[:3, :3]
    t = T_cand[:3, 3]
    # Intrusion on full surface
    sp = cand_frag.surface_pts[::4]
    sn = cand_frag.surface_normals[::4] @ R.T
    q = sp @ R.T + t
    d, idx = placed_tree.query(q, workers=1)
    signed = np.einsum("ij,ij->i", q - placed_pts[idx], placed_nrm[idx])
    dot = np.einsum("ij,ij->i", sn, placed_nrm[idx])

    # Fracture support against placed surfaces
    near = np.exp(-0.5 * (d / (1.6 * tau)) ** 2)
    opp = np.maximum(0.0, -dot)
    support = float(np.mean(near * (opp ** 2)))

    # Severe interior penetration
    in_body = (d < 5.0 * tau) & (signed < -0.65 * tau) & (dot > -0.75)
    intrusion = float(np.clip((-signed[in_body] / tau - 0.65), 0.0, 3.0).sum() / max(len(q), 1)) if np.any(in_body) else 0.0
    return support, intrusion


def refine_assembly_joint(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    anchor: str,
    tau: float,
    steps: int = 4,
) -> Dict[str, np.ndarray]:
    """Fast multi-piece alternating rigid seam refinement (Kabsch on opposing fracture contacts).

    Keeps anchor fixed; only updates a fragment if tight opposing fracture contacts exist and
    step size stays small (prevents drift on weak seams).
    """
    keys = sorted(poses.keys(), key=int)
    cur = {k: poses[k].copy() for k in keys}
    if len(keys) < 2 or steps <= 0:
        return cur

    # Subsample fracture points once
    fpts = {k: analyses[k].fracture_pts[::2] for k in keys}
    fnrm = {k: analyses[k].fracture_normals[::2] for k in keys}

    for _ in range(steps):
        changed = False
        for k in keys:
            if k == anchor:
                continue
            # Build combined target fracture cloud of all OTHER fragments in current global frame
            other_p = []
            other_n = []
            for o in keys:
                if o == k:
                    continue
                Ro, to = cur[o][:3, :3], cur[o][:3, 3]
                other_p.append(fpts[o] @ Ro.T + to)
                other_n.append(fnrm[o] @ Ro.T)
            op = np.vstack(other_p)
            on = np.vstack(other_n)
            tree = cKDTree(op)

            Rk, tk = cur[k][:3, :3], cur[k][:3, 3]
            qk = fpts[k] @ Rk.T + tk
            qnk = fnrm[k] @ Rk.T
            d, idx = tree.query(qk, workers=1)
            dot = np.einsum("ij,ij->i", qnk, on[idx])
            good = (d < 3.0 * tau) & (dot < -0.65)
            if good.sum() < 12:
                continue

            src_p = qk[good]
            tgt_p = op[idx[good]]
            # Robust Huber-like weights
            w = 1.0 / (1.0 + (d[good] / (1.2 * tau)) ** 2)
            w /= w.sum() + 1e-12
            mu_s = (src_p * w[:, None]).sum(axis=0)
            mu_t = (tgt_p * w[:, None]).sum(axis=0)
            H = ((src_p - mu_s) * w[:, None]).T @ (tgt_p - mu_t)
            U, _, Vt = np.linalg.svd(H)
            dR = Vt.T @ U.T
            if np.linalg.det(dR) < 0:
                Vt[-1] *= -1
                dR = Vt.T @ U.T
            dt = mu_t - dR @ mu_s

            # Bound single-step motion to prevent wild jumps
            ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) * 0.5, -1.0, 1.0))))
            shift = float(np.linalg.norm(dt))
            if ang > 8.0 or shift > 3.5 * tau:
                continue
            if ang > 0.05 or shift > 0.02 * tau:
                delta = np.eye(4, dtype=np.float64)
                delta[:3, :3] = dR
                delta[:3, 3] = dt
                cur[k] = delta @ cur[k]
                changed = True
        if not changed:
            break
    return cur


def _align_vectors(v_src: np.ndarray, v_dst: np.ndarray) -> np.ndarray:
    """3x3 proper rotation matrix mapping unit vector v_src -> v_dst."""
    a = v_src / max(float(np.linalg.norm(v_src)), 1e-12)
    b = v_dst / max(float(np.linalg.norm(v_dst)), 1e-12)
    c = float(np.clip(a @ b, -1.0, 1.0))
    if c > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-8:
        aux = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, aux)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return Rotation.from_rotvec(axis * np.pi).as_matrix()
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    axis /= max(s, 1e-12)
    ang = float(np.arctan2(s, c))
    return Rotation.from_rotvec(axis * ang).as_matrix()


def _compact_attach_cluster(
    analyses: Dict[str, FragmentAnalysis],
    placed_poses: Dict[str, np.ndarray],
    placed_pts: np.ndarray,
    placed_nrm: np.ndarray,
    cand_poses: Dict[str, np.ndarray],
    tau: float,
) -> np.ndarray:
    """Compactly attach a disconnected fragment/cluster onto an unsealed fracture face of the placed assembly.

    Replaces the old +X bounding-box push (which caused p99 CD > 200-700 outliers) with
    a physically compact opposing-fracture-centroid placement testing 4 in-plane rotations.
    Returns 4x4 SE(3) transform mapping cand_poses frame -> placed_poses frame.
    """
    # Collect fracture points of already-placed pieces and find those currently unsealed
    p_fpts, p_fnrm, p_fids = [], [], []
    for idx, (k, Tk) in enumerate(placed_poses.items()):
        R, t = Tk[:3, :3], Tk[:3, 3]
        fp = analyses[k].fracture_pts[::4] @ R.T + t
        fn = analyses[k].fracture_normals[::4] @ R.T
        p_fpts.append(fp)
        p_fnrm.append(fn)
        p_fids.append(np.full(len(fp), idx, dtype=np.int32))
    all_pf = np.vstack(p_fpts)
    all_pn = np.vstack(p_fnrm)
    all_pid = np.concatenate(p_fids)

    if len(placed_poses) > 1 and len(all_pf) >= 8:
        ft = cKDTree(all_pf)
        d, ix = ft.query(all_pf, k=min(6, len(all_pf)), workers=1)
        if d.ndim == 1:
            d, ix = d[:, None], ix[:, None]
        sealed = np.any((all_pid[ix] != all_pid[:, None]) & (d < 2.5 * tau), axis=1)
        unsealed_mask = ~sealed
    else:
        unsealed_mask = np.ones(len(all_pf), dtype=bool)

    if np.any(unsealed_mask):
        tgt_pts = all_pf[unsealed_mask]
        tgt_nrm = all_pn[unsealed_mask]
    else:
        tgt_pts = all_pf
        tgt_nrm = all_pn

    # Pick anchor target spot on unsealed placed fractures (median-nearest point to unsealed centroid)
    tgt_c = tgt_pts.mean(axis=0)
    nearest_i = int(np.argmin(np.linalg.norm(tgt_pts - tgt_c, axis=1)))
    p_anchor = tgt_pts[nearest_i]
    n_anchor = tgt_nrm[nearest_i]
    n_anchor = n_anchor / max(float(np.linalg.norm(n_anchor)), 1e-12)

    # Collect fracture & surface points of candidate cluster
    c_fpts, c_fnrm, c_spts, c_snrm = [], [], [], []
    for k, Tk in cand_poses.items():
        R, t = Tk[:3, :3], Tk[:3, 3]
        c_fpts.append(analyses[k].fracture_pts[::4] @ R.T + t)
        c_fnrm.append(analyses[k].fracture_normals[::4] @ R.T)
        c_spts.append(analyses[k].surface_pts[::6] @ R.T + t)
        c_snrm.append(analyses[k].surface_normals[::6] @ R.T)
    cf = np.vstack(c_fpts)
    cn = np.vstack(c_fnrm)
    cs = np.vstack(c_spts)
    csn = np.vstack(c_snrm)

    c_mid = cf.mean(axis=0)
    ci = int(np.argmin(np.linalg.norm(cf - c_mid, axis=1)))
    p_src = cf[ci]
    n_src = cn[ci]
    n_src = n_src / max(float(np.linalg.norm(n_src)), 1e-12)

    # Align n_src -> -n_anchor and try 4 in-plane rotations around n_anchor
    R_base = _align_vectors(n_src, -n_anchor)
    placed_tree = cKDTree(placed_pts)
    best_T = None
    best_sc = -1e9
    for ang_deg in (0.0, 90.0, 180.0, 270.0):
        R_spin = Rotation.from_rotvec(n_anchor * np.radians(ang_deg)).as_matrix()
        R = R_spin @ R_base
        t = (p_anchor + 0.5 * tau * n_anchor) - R @ p_src
        q = cs @ R.T + t
        qn = csn @ R.T
        d, idx = placed_tree.query(q, workers=1)
        signed = np.einsum("ij,ij->i", q - placed_pts[idx], placed_nrm[idx])
        dot = np.einsum("ij,ij->i", qn, placed_nrm[idx])
        near = np.exp(-0.5 * (d / (2.0 * tau)) ** 2)
        sup = float(np.mean(near * np.maximum(0.0, -dot)))
        in_b = (d < 5.0 * tau) & (signed < -0.65 * tau) & (dot > -0.75)
        pen = float(np.clip((-signed[in_b] / tau - 0.65), 0.0, 3.0).sum() / max(len(q), 1)) if np.any(in_b) else 0.0
        sc = sup - 3.5 * pen
        if sc > best_sc:
            best_sc = sc
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = R
            T[:3, 3] = t
            best_T = T
    return best_T


def _cluster_merge_assembly(
    analyses: Dict[str, FragmentAnalysis],
    adj: Dict[str, Dict[str, List[Tuple[float, np.ndarray, PairEdge]]]],
    keys: List[str],
    anchor: str,
    tau: float,
    scale: float,
    *,
    jitter_seed: int = 0,
) -> Optional[Tuple[float, Dict[str, np.ndarray], List]]:
    """Bottom-up Kruskal-style rigid cluster merging for scalable 9-20 fragment assembly.

    Merges highest-confidence (cycle-boosted) edges first into rigid sub-clusters,
    then scores every inter-cluster merge across ALL fragments in both clusters
    (multi-seam agreement - full cluster-to-cluster body collision).
    """
    rng = np.random.default_rng(jitter_seed) if jitter_seed > 0 else None

    # Gather all directed candidate edges globally
    all_edges = []
    for u in keys:
        for v, elist in adj[u].items():
            if int(u) >= int(v):
                continue
            for idx_e, (eff, T_vu, eobj) in enumerate(elist[:4]):
                noise = float(rng.normal(0.0, 0.25)) if rng is not None else 0.0
                all_edges.append((eff + noise, eff, u, v, T_vu, idx_e))
    all_edges.sort(key=lambda x: -x[0])

    # Union-Find clusters: each cluster root maps to {member: pose_in_cluster_frame}
    parent = {k: k for k in keys}
    clusters: Dict[str, Dict[str, np.ndarray]] = {k: {k: np.eye(4, dtype=np.float64)} for k in keys}
    cluster_pts: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        k: (analyses[k].surface_pts[::5], analyses[k].surface_normals[::5]) for k in keys
    }
    trace = []
    total_score = 0.0

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def eval_cluster_merge(root_a: str, root_b: str, T_b_to_a: np.ndarray) -> Tuple[float, float]:
        """Compute multi-piece fracture support + cross-edge agreement - body intrusion between clusters A and B."""
        pa, na = cluster_pts[root_a]
        pb, nb = cluster_pts[root_b]
        R, t = T_b_to_a[:3, :3], T_b_to_a[:3, 3]
        qb = pb @ R.T + t
        qnb = nb @ R.T
        tree_a = cKDTree(pa)
        d, idx = tree_a.query(qb, workers=1)
        signed = np.einsum("ij,ij->i", qb - pa[idx], na[idx])
        dot = np.einsum("ij,ij->i", qnb, na[idx])
        in_b = (d < 5.0 * tau) & (signed < -0.65 * tau) & (dot > -0.75)
        intrusion = float(np.clip((-signed[in_b] / tau - 0.65), 0.0, 3.0).sum() / max(len(qb), 1)) if np.any(in_b) else 0.0

        # Check multi-seam edge agreement across ALL pairs (u in A, v in B)
        agree = 0.0
        ca_poses = clusters[root_a]
        cb_poses = clusters[root_b]
        for u, Tu in ca_poses.items():
            for v, Tv in cb_poses.items():
                cands = adj[u].get(v)
                if not cands:
                    continue
                T_rel = _inv_se3(Tu) @ T_b_to_a @ Tv
                cv = analyses[v].surface_pts.mean(axis=0)
                for _, T_prop, _ in cands[:3]:
                    ang, sh = _pose_delta(T_rel, T_prop, cv, scale)
                    if ang < 15.0 and sh < 0.06:
                        agree += 1.0 * float(np.exp(-0.5 * ((ang / 15.0) ** 2 + (sh / 0.06) ** 2)))
                        break
        return agree, intrusion

    # Two passes: pass 0 strict collision rejection (<0.18), pass 1 relaxed (<0.40)
    for max_pen in (0.18, 0.42):
        for _, eff, u, v, T_vu, _ in all_edges:
            ra, rb = find(u), find(v)
            if ra == rb:
                continue
            # Keep larger cluster as root_a
            if len(clusters[ra]) < len(clusters[rb]):
                ra, rb = rb, ra
                u, v = v, u
                T_vu = _inv_se3(T_vu)
            # We want T_b_to_a such that (T_b_to_a @ T_v_in_b) == T_u_in_a @ T_vu
            T_b_to_a = clusters[ra][u] @ T_vu @ _inv_se3(clusters[rb][v])
            agree, pen = eval_cluster_merge(ra, rb, T_b_to_a)
            if pen > max_pen:
                continue
            # Commit merge rb -> ra
            for m, Tm in clusters[rb].items():
                clusters[ra][m] = T_b_to_a @ Tm
            pb, nb = cluster_pts[rb]
            R, t = T_b_to_a[:3, :3], T_b_to_a[:3, 3]
            cluster_pts[ra] = (
                np.vstack([cluster_pts[ra][0], pb @ R.T + t]),
                np.vstack([cluster_pts[ra][1], nb @ R.T]),
            )
            del clusters[rb]
            del cluster_pts[rb]
            parent[rb] = ra
            total_score += eff + 0.9 * agree - 4.0 * pen
            trace.append((u, v, float(eff), float(pen)))
            if len(clusters) == 1:
                break
        if len(clusters) == 1:
            break

    # Attach any remaining disconnected components compactly onto unsealed fracture faces (zero +X outlier train!)
    anchor_root = find(anchor)
    main_poses = dict(clusters[anchor_root])
    main_pts, main_nrm = cluster_pts[anchor_root]
    for r, cdict in list(clusters.items()):
        if r == anchor_root:
            continue
        T_sh = _compact_attach_cluster(analyses, main_poses, main_pts, main_nrm, cdict, tau)
        for m, Tm in cdict.items():
            main_poses[m] = T_sh @ Tm
        c_pts, c_nrm = cluster_pts[r]
        main_pts = np.vstack([main_pts, c_pts @ T_sh[:3, :3].T + T_sh[:3, 3]])
        main_nrm = np.vstack([main_nrm, c_nrm @ T_sh[:3, :3].T])
        total_score -= 1.5

    # Express final poses in anchor frame (T[anchor] = I)
    T_inv_anc = _inv_se3(main_poses[anchor])
    final_poses = {k: T_inv_anc @ main_poses[k] for k in keys}
    return total_score, final_poses, trace


def compute_fracture_sealing(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
) -> Dict[str, object]:
    """Label-free Fracture-Sealing Conservation Law + Compactness/Outlier Guard.

    In a valid brittle reassembly, opposing fracture surfaces seal back together
    with consistent intact-wall normals, zero body intrusion, full connectivity,
    and compact bounding volume (no far-flung outliers).
    Runs in <3ms even for 20 fragments via a single combined global KDTree.
    """
    keys = sorted(analyses.keys(), key=int)
    n = len(keys)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    tau = max(scale / 38.0, 1e-4)

    # Transform subsampled fracture & surface clouds into assembled global frame
    f_pts, f_nrm, f_ids = [], [], []
    s_pts, s_nrm, s_ids = [], [], []
    i_pts, i_nrm, i_ids = [], [], []
    per_frag_area = np.array([analyses[k].area for k in keys], dtype=np.float64)
    k_to_idx = {k: idx for idx, k in enumerate(keys)}

    for idx, k in enumerate(keys):
        R, t = poses[k][:3, :3], poses[k][:3, 3]
        fp = analyses[k].fracture_pts[::3] @ R.T + t
        fn = analyses[k].fracture_normals[::3] @ R.T
        f_pts.append(fp)
        f_nrm.append(fn)
        f_ids.append(np.full(len(fp), idx, dtype=np.int32))

        sp = analyses[k].surface_pts[::6] @ R.T + t
        sn = analyses[k].surface_normals[::6] @ R.T
        s_pts.append(sp)
        s_nrm.append(sn)
        s_ids.append(np.full(len(sp), idx, dtype=np.int32))

        ip = analyses[k].intact_pts[::5] @ R.T + t
        inrm = analyses[k].intact_normals[::5] @ R.T
        i_pts.append(ip)
        i_nrm.append(inrm)
        i_ids.append(np.full(len(ip), idx, dtype=np.int32))

    all_fp = np.vstack(f_pts)
    all_fn = np.vstack(f_nrm)
    all_fid = np.concatenate(f_ids)

    # Per-fragment sealed fracture fraction (query against all OTHER fragments' fracture points)
    adj_set = {k: set() for k in keys}
    per_frag_sealed: Dict[str, float] = {}
    sealed_num, sealed_den = 0.0, 0.0

    # Query k=6 nearest neighbors in combined fracture cloud (O(N log N), single tree!)
    ftree = cKDTree(all_fp)
    kq = min(8, len(all_fp))
    dists, idxs = ftree.query(all_fp, k=kq, workers=1)
    if dists.ndim == 1:
        dists, idxs = dists[:, None], idxs[:, None]

    # Mask out self-fragment neighbors
    other_mask = all_fid[idxs] != all_fid[:, None]
    # Opposing normal check across all kq neighbors
    dots = np.einsum("ij,ikj->ik", all_fn, all_fn[idxs])
    valid_seal = other_mask & (dists < 2.5 * tau) & (dots < -0.68)
    is_sealed = np.any(valid_seal, axis=1)

    # Extract touching pairs from sealed hits
    hit_rows, hit_cols = np.where(valid_seal)
    if len(hit_rows) > 0:
        src_f = all_fid[hit_rows]
        dst_f = all_fid[idxs[hit_rows, hit_cols]]
        pair_codes = np.minimum(src_f, dst_f) * n + np.maximum(src_f, dst_f)
        uniq_p, p_counts = np.unique(pair_codes, return_counts=True)
        for code, cnt in zip(uniq_p, p_counts):
            if cnt >= 5:
                u, v = keys[int(code // n)], keys[int(code % n)]
                adj_set[u].add(v)
                adj_set[v].add(u)

    unsealed_frags: List[str] = []
    for idx, k in enumerate(keys):
        m = all_fid == idx
        frac_s = float(is_sealed[m].mean()) if np.any(m) else 0.0
        per_frag_sealed[k] = frac_s
        w_k = float(np.sqrt(per_frag_area[idx]))
        sealed_num += w_k * frac_s
        sealed_den += w_k
        if frac_s < 0.30:
            unsealed_frags.append(k)
    sealed_ratio = float(sealed_num / max(sealed_den, 1e-12))

    # Largest connected component
    visited = set()
    max_cc = 0
    for k in keys:
        if k in visited:
            continue
        stack = [k]
        cc = 0
        while stack:
            u = stack.pop()
            if u in visited:
                continue
            visited.add(u)
            cc += 1
            stack.extend(adj_set[u] - visited)
        if cc > max_cc:
            max_cc = cc
    connected_ratio = float(max_cc / max(n, 1))

    # Intact continuity vs 180-deg sandwich across combined intact cloud
    all_ip = np.vstack(i_pts)
    all_in = np.vstack(i_nrm)
    all_iid = np.concatenate(i_ids)
    itree = cKDTree(all_ip)
    idist, iidx = itree.query(all_ip, k=min(6, len(all_ip)), workers=1)
    if idist.ndim == 1:
        idist, iidx = idist[:, None], iidx[:, None]
    i_other = (all_iid[iidx] != all_iid[:, None]) & (idist < 3.5 * tau)
    if np.any(i_other):
        idots = np.einsum("ij,ikj->ik", all_in, all_in[iidx])
        # Take nearest cross-fragment intact neighbor per point
        masked_d = np.where(i_other, idist, np.inf)
        best_c = np.argmin(masked_d, axis=1)
        has_nb = np.isfinite(masked_d[np.arange(len(all_ip)), best_c])
        ndot = idots[np.arange(len(all_ip)), best_c][has_nb]
        intact_cont = float(np.mean(np.maximum(0.0, ndot)) - 2.0 * np.mean(np.maximum(0.0, -ndot - 0.25)))
    else:
        intact_cont = -0.1

    # Fast global body intrusion via combined surface cloud
    all_sp = np.vstack(s_pts)
    all_sn = np.vstack(s_nrm)
    all_sid = np.concatenate(s_ids)
    stree = cKDTree(all_sp)
    sdist, sidx = stree.query(all_sp, k=min(6, len(all_sp)), workers=1)
    if sdist.ndim == 1:
        sdist, sidx = sdist[:, None], sidx[:, None]
    s_other = (all_sid[sidx] != all_sid[:, None]) & (sdist < 4.5 * tau)
    if np.any(s_other):
        masked_sd = np.where(s_other, sdist, np.inf)
        best_sc = np.argmin(masked_sd, axis=1)
        rows_s = np.arange(len(all_sp))
        has_sn = np.isfinite(masked_sd[rows_s, best_sc])
        nb_idx = sidx[rows_s[has_sn], best_sc[has_sn]]
        signed = np.einsum("ij,ij->i", all_sp[has_sn] - all_sp[nb_idx], all_sn[nb_idx])
        sdot = np.einsum("ij,ij->i", all_sn[has_sn], all_sn[nb_idx])
        in_b = (signed < -0.65 * tau) & (sdot > -0.72)
        intrusion = float(np.clip((-signed[in_b] / tau - 0.65), 0.0, 3.0).sum() / max(len(all_sp), 1)) if np.any(in_b) else 0.0
    else:
        intrusion = 0.0

    # Compactness / Outlier guard: flag far-flung disconnected fragments (kills CD=97+ outlier bug!)
    # Compare assembled span against sum of fragment extents (an assembled object MUST be more compact than
    # fragments laid end-to-end; an outlier placed far away inflates pairwise centroid spread dramatically!)
    centroids = np.array([sp.mean(axis=0) for sp in s_pts], dtype=np.float64)
    # Distance of each fragment centroid to its nearest OTHER fragment surface
    max_gap_norm = 0.0
    for idx in range(n):
        c_pts = s_pts[idx]
        # distance to nearest point on any other fragment
        other_sp = np.vstack([s_pts[j] for j in range(n) if j != idx])
        gap = float(cKDTree(other_sp).query(c_pts[::4], workers=1)[0].min()) / scale
        if gap > max_gap_norm:
            max_gap_norm = gap
    outlier_penalty = float(max(0.0, max_gap_norm - 0.12) * 3.0)

    # Unified physical utility combining Fracture-Sealing Conservation Law + Continuity - Intrusion - Outlier
    utility = (
        2.6 * sealed_ratio
        + 1.6 * connected_ratio
        + 0.7 * intact_cont
        - 4.5 * intrusion
        - 2.5 * outlier_penalty
    )
    return {
        "sealed_ratio": sealed_ratio,
        "connected": int(max_cc),
        "connected_ratio": connected_ratio,
        "intact_cont": intact_cont,
        "intrusion": intrusion,
        "max_gap_norm": float(max_gap_norm),
        "outlier_penalty": outlier_penalty,
        "utility": float(utility),
        "unsealed_frags": unsealed_frags,
        "per_frag_sealed": per_frag_sealed,
        "touching_pairs": int(sum(len(s) for s in adj_set.values()) // 2),
    }


def _synchronize_pose_graph(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    adj: Dict[str, Dict[str, List[Tuple[float, np.ndarray, PairEdge]]]],
    anchor: str,
    scale: float,
    steps: int = 3,
) -> Dict[str, np.ndarray]:
    """Global multi-edge IRLS SE(3) pose-graph synchronization to close cycle drift on 5-20p assemblies.

    For each non-anchor fragment k, gathers ALL pairwise edge proposals T_{k->u} from neighbors u
    that agree with the current global layout within (22 deg, 0.10*scale), and updates T_k to the
    Huber-reweighted Karcher mean on SO(3) x R^3.
    """
    keys = sorted(poses.keys(), key=int)
    cur = {k: poses[k].copy() for k in keys}
    if len(keys) < 3 or steps <= 0:
        return cur
    centers = {k: analyses[k].surface_pts.mean(axis=0) for k in keys}

    for _ in range(steps):
        changed = False
        for k in keys:
            if k == anchor:
                continue
            preds = []
            weights = []
            ck = centers[k]
            for u, elist in adj[k].items():
                # adj[k][u] stores T_{u -> k}; we want T_{k -> u} from adj[u][k]
                u_to_k_list = adj[u].get(k)
                if not u_to_k_list:
                    continue
                for eff, T_ku, _ in u_to_k_list[:4]:
                    T_prop = cur[u] @ T_ku
                    ang, sh = _pose_delta(T_prop, cur[k], ck, scale)
                    if ang < 22.0 and sh < 0.10:
                        w = max(0.1, float(eff)) / (1.0 + (ang / 8.0) ** 2 + (sh / 0.03) ** 2)
                        preds.append(T_prop)
                        weights.append(w)
                        break
            if len(preds) < 2:
                continue
            w_arr = np.asarray(weights, dtype=np.float64)
            w_arr /= w_arr.sum() + 1e-12
            # Weighted average rotation on SO(3) via SVD projection of weighted sum
            R_sum = sum(w * T[:3, :3] for w, T in zip(w_arr, preds))
            U, _, Vt = np.linalg.svd(R_sum)
            R_avg = U @ Vt
            if np.linalg.det(R_avg) < 0:
                U[:, -1] *= -1
                R_avg = U @ Vt
            # Weighted average centroid position -> recover translation
            c_avg = sum(w * (T[:3, :3] @ ck + T[:3, 3]) for w, T in zip(w_arr, preds))
            t_avg = c_avg - R_avg @ ck
            T_new = np.eye(4, dtype=np.float64)
            T_new[:3, :3] = R_avg
            T_new[:3, 3] = t_avg
            ang_d, sh_d = _pose_delta(T_new, cur[k], ck, scale)
            if ang_d > 0.1 or sh_d > 0.001:
                cur[k] = T_new
                changed = True
        if not changed:
            break
    return cur


def _run_beam_from_seed(
    analyses: Dict[str, FragmentAnalysis],
    adj: Dict[str, Dict[str, List[Tuple[float, np.ndarray, PairEdge]]]],
    keys: List[str],
    seed_anchor: str,
    final_anchor: str,
    tau: float,
    scale: float,
    beam_width: int,
) -> List[Tuple[float, Dict[str, np.ndarray], List]]:
    """Run incremental beam spanning-tree search starting from seed_anchor, expressed in final_anchor frame."""
    n = len(keys)
    init_p = analyses[seed_anchor].surface_pts[::4]
    init_n = analyses[seed_anchor].surface_normals[::4]
    beam = [(0.0, {seed_anchor: np.eye(4, dtype=np.float64)}, init_p, init_n, [])]

    for _ in range(n - 1):
        next_states = []
        for cur_score, poses, p_pts, p_nrm, trace in beam:
            placed_set = set(poses.keys())
            unplaced = [k for k in keys if k not in placed_set]
            placed_tree = cKDTree(p_pts)

            frontier = []
            for u in placed_set:
                for v in unplaced:
                    cands = adj[u].get(v)
                    if not cands:
                        continue
                    for idx_c, (eff, T_vu, eobj) in enumerate(cands[:3]):
                        frontier.append((eff, u, v, T_vu, eobj, idx_c))

            if frontier:
                frontier.sort(key=lambda x: -x[0])
                seen_v_count: Dict[str, int] = {}
                expanded = 0
                for eff, u, v, T_vu, eobj, idx_c in frontier:
                    if seen_v_count.get(v, 0) >= 2:
                        continue
                    T_v = poses[u] @ T_vu
                    sup, pen = _global_placement_penalty(p_pts, p_nrm, placed_tree, analyses[v], T_v, tau)

                    extra_agree = 0.0
                    for w in placed_set:
                        if w == u:
                            continue
                        w_cands = adj[w].get(v)
                        if not w_cands:
                            continue
                        T_rel_vw = _inv_se3(poses[w]) @ T_v
                        cv = analyses[v].surface_pts.mean(axis=0)
                        for _, T_vw_prop, _ in w_cands[:3]:
                            ang, sh = _pose_delta(T_rel_vw, T_vw_prop, cv, scale)
                            if ang < 15.0 and sh < 0.06:
                                extra_agree += 0.8 * float(np.exp(-0.5 * ((ang / 15.0) ** 2 + (sh / 0.06) ** 2)))
                                break

                    step_score = cur_score + eff + 0.5 * sup + extra_agree - 4.0 * pen
                    new_poses = dict(poses)
                    new_poses[v] = T_v
                    vp = analyses[v].surface_pts[::4] @ T_v[:3, :3].T + T_v[:3, 3]
                    vn = analyses[v].surface_normals[::4] @ T_v[:3, :3].T
                    next_states.append((
                        step_score,
                        new_poses,
                        np.vstack([p_pts, vp]),
                        np.vstack([p_nrm, vn]),
                        trace + [(u, v, float(eff), float(pen))],
                    ))
                    seen_v_count[v] = seen_v_count.get(v, 0) + 1
                    expanded += 1
                    if expanded >= 6:
                        break
            else:
                v = max(unplaced, key=lambda k: analyses[k].area)
                T_v = _compact_attach_cluster(
                    analyses, poses, p_pts, p_nrm, {v: np.eye(4, dtype=np.float64)}, tau
                )
                new_poses = dict(poses)
                new_poses[v] = T_v
                vp = analyses[v].surface_pts[::4] @ T_v[:3, :3].T + T_v[:3, 3]
                vn = analyses[v].surface_normals[::4] @ T_v[:3, :3].T
                next_states.append((
                    cur_score - 1.5,
                    new_poses,
                    np.vstack([p_pts, vp]),
                    np.vstack([p_nrm, vn]),
                    trace + [(seed_anchor, v, -1.5, 0.0)],
                ))

        next_states.sort(key=lambda s: -s[0])
        pruned = []
        for st in next_states:
            st_keys = set(st[1].keys())
            dup = False
            for prev in pruned:
                if set(prev[1].keys()) != st_keys:
                    continue
                for kk in st_keys:
                    if kk == seed_anchor:
                        continue
                    ang, sh = _pose_delta(st[1][kk], prev[1][kk], analyses[kk].surface_pts.mean(axis=0), scale)
                    if ang >= 10.0 or sh >= 0.04:
                        break
                else:
                    dup = True
                    break
            if not dup:
                pruned.append(st)
                if len(pruned) >= beam_width:
                    break
        beam = pruned

    out = []
    for raw_score, poses, _, _, trace in beam:
        T_inv = _inv_se3(poses[final_anchor])
        aligned = {k: T_inv @ poses[k] for k in keys}
        out.append((raw_score, aligned, trace))
    return out


def assemble_pose_graph(
    analyses: Dict[str, FragmentAnalysis],
    edge_map: Dict[Tuple[str, str], List[PairEdge]],
    *,
    anchor: Optional[str] = None,
    beam_width: int = 8,
    keep: int = 6,
    edges_per_pair: int = 6,
    refine_steps: int = 4,
    method_name: str = "pose_graph",
) -> List[Dict]:
    """Assemble 2..20+ fragments via cycle-boosted beam spanning-tree search + global collision checks.

    edge_map keys are ordered (i, j) with int(i) < int(j), containing PairEdge with T mapping j -> i.
    Returns list of candidate dicts: {'poses': {k: 4x4}, 'score': float, 'method': str, 'meta': dict}.
    """
    t0 = time.perf_counter()
    keys = sorted(analyses.keys(), key=int)
    n = len(keys)
    if n < 2 or n > 24:
        raise ValueError(f"Expected 2..24 fragments, got {n}")

    if anchor is None:
        anchor = max(keys, key=lambda k: analyses[k].area)

    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    tau = max(scale / 38.0, 1e-4)

    # 1. Cycle consistency boost
    boost_cycle_consistency(edge_map, analyses, max_per_pair=min(5, edges_per_pair))

    # Build bidirectional adjacency lookup: adj[u][v] = list of (eff_score, T_{v -> u}, edge_obj)
    adj: Dict[str, Dict[str, List[Tuple[float, np.ndarray, PairEdge]]]] = {k: {} for k in keys}
    for (u, v), elist in edge_map.items():
        if not elist:
            continue
        scored_uv = []
        scored_vu = []
        for e in elist[:edges_per_pair]:
            eff = e.score + 0.65 * min(e.cycle_boost, 4.0)
            scored_uv.append((eff, e.T, e))
            scored_vu.append((eff, _inv_se3(e.T), e))
        scored_uv.sort(key=lambda x: -x[0])
        scored_vu.sort(key=lambda x: -x[0])
        adj[u][v] = scored_uv
        adj[v][u] = scored_vu

    # 2. Multi-anchor beam search (largest-area anchor + highest-degree cycle-boosted hub)
    raw_layouts = _run_beam_from_seed(analyses, adj, keys, anchor, anchor, tau, scale, beam_width)[:keep]
    # Pick hub fragment with highest total positive edge confidence (helps when largest fragment has weak edges!)
    if n >= 5:
        hub = max(keys, key=lambda k: sum(max(0.0, el[0][0]) for el in adj[k].values() if el))
        if hub != anchor and adj[hub]:
            hub_layouts = _run_beam_from_seed(analyses, adj, keys, hub, anchor, tau, scale, max(3, beam_width // 2))
            raw_layouts.extend(hub_layouts[: max(2, keep // 2)])

    # 3. Bottom-up Kruskal hierarchical cluster merging portfolio (excels on 7-20 piece assemblies!)
    for jseed in (0, 17, 53, 97):
        cm = _cluster_merge_assembly(analyses, adj, keys, anchor, tau, scale, jitter_seed=jseed)
        if cm is not None:
            raw_layouts.append(cm)

    # Deduplicate combined multi-anchor beam + hierarchical cluster layouts before synchronization & refinement
    dedup_layouts = []
    for rsc, poses, trace in sorted(raw_layouts, key=lambda x: -x[0]):
        dup = False
        for _, prev_p, _ in dedup_layouts:
            if all(_pose_delta(poses[k], prev_p[k], analyses[k].surface_pts.mean(axis=0), scale)[0] < 8.0 for k in keys if k != anchor):
                dup = True
                break
        if not dup:
            dedup_layouts.append((rsc, poses, trace))
        if len(dedup_layouts) >= max(keep, 6):
            break

    # 4. Global IRLS pose-graph synchronization + joint seam refinement + Fracture-Sealing rescoring
    candidates = []
    for raw_score, poses, trace in dedup_layouts:
        synced = _synchronize_pose_graph(analyses, poses, adj, anchor, scale, steps=3) if n >= 4 else poses
        seal_sync = compute_fracture_sealing(analyses, synced)
        seal_pre = compute_fracture_sealing(analyses, poses)
        cur_p, cur_s = (synced, seal_sync) if seal_sync["utility"] >= seal_pre["utility"] - 0.01 else (poses, seal_pre)

        if refine_steps > 0:
            refined = refine_assembly_joint(analyses, cur_p, anchor, tau, steps=refine_steps)
            seal_ref = compute_fracture_sealing(analyses, refined)
            if seal_ref["utility"] >= cur_s["utility"] - 0.01:
                cur_p, cur_s = refined, seal_ref

        candidates.append({
            "poses": cur_p,
            "raw_score": float(raw_score),
            "score": float(cur_s["utility"]),
            "method": method_name,
            "sealing": {k: v for k, v in cur_s.items() if k != "per_frag_sealed"},
            "meta": {
                "anchor": anchor,
                "connected_edges": int(cur_s["touching_pairs"]),
                "sealed_ratio": float(cur_s["sealed_ratio"]),
                "total_pen": float(cur_s["intrusion"]),
                "max_gap_norm": float(cur_s["max_gap_norm"]),
                "seconds": float(time.perf_counter() - t0),
                "trace": trace,
            },
        })

    candidates.sort(key=lambda c: -c["score"])
    return candidates
