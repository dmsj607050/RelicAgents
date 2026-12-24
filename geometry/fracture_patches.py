"""Label-free fracture patch segmentation, contour/ribbon extraction, and SE(3)-invariant descriptors.

Works for arbitrary fragment counts (2..20+) and arbitrary input rigid poses/scales.
Uses zero ground-truth labels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh


@dataclass
class PatchInfo:
    patch_id: int
    face_indices: np.ndarray
    area: float
    area_ratio: float
    centroid: np.ndarray          # (3,)
    normal: np.ndarray            # (3,) unit area-weighted normal
    planarity: float              # ||sum a_f n_f|| / sum a_f in [0, 1]
    eigvals: np.ndarray           # (3,) ascending l0 <= l1 <= l2
    eigvecs: np.ndarray           # (3, 3) columns are eigenvectors
    aspect: float                 # sqrt(l2 / l1)
    kind: str                     # 'planar' | 'ribbon' | 'curved'
    boundary_pts: np.ndarray      # (M, 3) 3D points along patch perimeter
    sample_pts: np.ndarray        # (K, 3) area-sampled 3D points on patch
    sample_normals: np.ndarray    # (K, 3)
    rim_intact_normal: Optional[np.ndarray] = None   # (3,) mean normal of adjacent non-patch faces
    rim_dihedral_deg: float = 0.0                    # mean dihedral angle along patch border
    fracture_likelihood: float = 0.5                 # heuristic score in [0, 1]
    boundary_segments_3d: Optional[np.ndarray] = None  # (S, 2, 3) longest straight boundary segments


@dataclass
class FragmentAnalysis:
    frag_id: str
    mesh: trimesh.Trimesh
    area: float
    extent: float
    watertight: bool
    sharp_edge_ratio: float
    patches: List[PatchInfo]
    surface_pts: np.ndarray       # (S, 3) uniform surface samples
    surface_normals: np.ndarray   # (S, 3)
    fracture_pts: np.ndarray      # (F, 3) samples focused on likely fracture patches
    fracture_normals: np.ndarray  # (F, 3)
    intact_pts: np.ndarray        # (I, 3) samples on likely intact surface
    intact_normals: np.ndarray    # (I, 3)
    axis_fit: Optional[Dict] = None  # {'axis': (3,), 'point': (3,), 'residual': float}


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([0.0, 0.0, 1.0])


def segment_smooth_patches(mesh: trimesh.Trimesh, angle_deg: float = 35.0) -> np.ndarray:
    """Partition faces into smooth patches separated by sharp dihedral edges."""
    n_faces = len(mesh.faces)
    if n_faces == 0:
        return np.zeros(0, dtype=np.int32)
    adj = mesh.face_adjacency
    ang = mesh.face_adjacency_angles
    if len(adj) == 0:
        return np.arange(n_faces, dtype=np.int32)
    keep = ang < np.radians(angle_deg)
    edges = adj[keep]
    if len(edges) == 0:
        return np.arange(n_faces, dtype=np.int32)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    g = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_faces, n_faces))
    _, labels = connected_components(g, directed=False)
    return labels.astype(np.int32)


def _sample_faces(mesh: trimesh.Trimesh, face_indices: np.ndarray, n_samples: int, rng: np.random.Generator):
    """Area-weighted deterministic sampling on a subset of faces."""
    if len(face_indices) == 0 or n_samples <= 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    areas = np.maximum(mesh.area_faces[face_indices], 0.0)
    tot = float(areas.sum())
    if tot <= 1e-15:
        pts = mesh.triangles_center[face_indices[:n_samples]]
        nrm = mesh.face_normals[face_indices[:n_samples]]
        return np.asarray(pts, dtype=np.float64), np.asarray(nrm, dtype=np.float64)
    probs = areas / tot
    chosen = rng.choice(face_indices, size=n_samples, replace=True, p=probs)
    tris = mesh.vertices[mesh.faces[chosen]]
    u = np.sqrt(rng.random(n_samples))
    v = rng.random(n_samples)
    w0 = 1.0 - u
    w1 = u * (1.0 - v)
    w2 = u * v
    pts = w0[:, None] * tris[:, 0] + w1[:, None] * tris[:, 1] + w2[:, None] * tris[:, 2]
    nrm = mesh.face_normals[chosen]
    return np.asarray(pts, dtype=np.float64), np.asarray(nrm, dtype=np.float64)


def _patch_boundary_points_and_segments(
    mesh: trimesh.Trimesh, face_indices: np.ndarray, max_pts: int = 160, max_segs: int = 6
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 3D perimeter points AND top longest straight boundary segments (for partial-plane matching)."""
    faces = mesh.faces[face_indices]
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    sorted_e = np.sort(edges, axis=1)
    uniq, _, counts = np.unique(sorted_e, axis=0, return_index=True, return_counts=True)
    b_edges = uniq[counts == 1]
    if len(b_edges) == 0:
        pts = mesh.triangles_center[face_indices]
        segs = np.zeros((0, 2, 3), dtype=np.float64)
    else:
        v0 = mesh.vertices[b_edges[:, 0]]
        v1 = mesh.vertices[b_edges[:, 1]]
        pts = np.vstack([v0, 0.5 * (v0 + v1)])
        _, uidx = np.unique(np.round(pts, 6), axis=0, return_index=True)
        pts = pts[np.sort(uidx)]

        # Merge collinear consecutive boundary edges into maximal straight segments
        adj_v: Dict[int, List[int]] = {}
        for a, b in b_edges:
            a, b = int(a), int(b)
            adj_v.setdefault(a, []).append(b)
            adj_v.setdefault(b, []).append(a)
        used = set()
        raw_segs: List[Tuple[float, np.ndarray, np.ndarray]] = []
        verts = mesh.vertices
        for a, b in b_edges:
            ek = (int(a), int(b))
            if ek in used:
                continue
            used.add(ek)
            p_start, p_end = verts[a], verts[b]
            d_vec = p_end - p_start
            L = float(np.linalg.norm(d_vec))
            if L < 1e-9:
                continue
            d_unit = d_vec / L
            # Extend forward from b along nearly collinear boundary edges (< 12 deg)
            cur, prev = int(b), int(a)
            for _ in range(30):
                nbs = [x for x in adj_v.get(cur, []) if x != prev]
                extended = False
                for nxt in nbs:
                    ek2 = (min(cur, nxt), max(cur, nxt))
                    if ek2 in used:
                        continue
                    dv2 = verts[nxt] - verts[cur]
                    l2 = float(np.linalg.norm(dv2))
                    if l2 > 1e-9 and float((dv2 / l2) @ d_unit) > 0.975:
                        used.add(ek2)
                        p_end = verts[nxt]
                        prev, cur = cur, nxt
                        extended = True
                        break
                if not extended:
                    break
            # Extend backward from a
            cur, prev = int(a), int(b)
            for _ in range(30):
                nbs = [x for x in adj_v.get(cur, []) if x != prev]
                extended = False
                for nxt in nbs:
                    ek2 = (min(cur, nxt), max(cur, nxt))
                    if ek2 in used:
                        continue
                    dv2 = verts[cur] - verts[nxt]
                    l2 = float(np.linalg.norm(dv2))
                    if l2 > 1e-9 and float((dv2 / l2) @ d_unit) > 0.975:
                        used.add(ek2)
                        p_start = verts[nxt]
                        prev, cur = cur, nxt
                        extended = True
                        break
                if not extended:
                    break
            seg_len = float(np.linalg.norm(p_end - p_start))
            raw_segs.append((seg_len, p_start, p_end))
        raw_segs.sort(key=lambda x: -x[0])
        if raw_segs:
            segs = np.array([[s[1], s[2]] for s in raw_segs[:max_segs]], dtype=np.float64)
        else:
            segs = np.zeros((0, 2, 3), dtype=np.float64)

    if len(pts) > max_pts:
        sel = np.linspace(0, len(pts) - 1, max_pts, dtype=int)
        pts = pts[sel]
    return np.asarray(pts, dtype=np.float64), segs


def _fit_axis_once(pts: np.ndarray, normals: np.ndarray, extent: float) -> Optional[Dict]:
    if len(pts) < 32 or extent <= 1e-12:
        return None
    mu = pts.mean(axis=0)
    q = (pts - mu) / extent
    A = np.hstack([np.cross(q, normals), normals])

    def res(x):
        u = _unit(x[:3])
        m = np.cross(u, x[3:])
        return A @ np.concatenate([u, -m])

    best = None
    for init_u in np.eye(3):
        try:
            r = least_squares(res, np.concatenate([init_u, [0.0, 0.0, 0.0]]), loss="cauchy", f_scale=0.05, max_nfev=30)
        except Exception:
            continue
        u = _unit(r.x[:3])
        if u[int(np.argmax(np.abs(u)))] < 0:
            u = -u
        c_local = r.x[3:] - u * float(r.x[3:] @ u)
        c = mu + extent * c_local
        med_err = float(np.median(np.abs(r.fun)))
        if best is None or med_err < best["residual"]:
            best = {"axis": u, "point": c, "residual": med_err}
    return best


def fit_revolution_axis(pts: np.ndarray, normals: np.ndarray, extent: float, seed: int = 42) -> Optional[Dict]:
    """Fit a surface-of-revolution axis (u, c) WITH perturbation-resampling stability check V_j."""
    if len(pts) < 40 or extent <= 1e-12:
        return None
    step = max(1, len(pts) // 360)
    p = pts[::step]
    n = normals[::step]
    full = _fit_axis_once(p, n, extent)
    if full is None:
        return None
    # Stability test (Sec. 3.2.1): refit on two 70% random subsamples and measure angular drift
    rng = np.random.default_rng(seed)
    k_sub = max(32, int(0.70 * len(p)))
    drifts = []
    for _ in range(2):
        idx = rng.choice(len(p), size=k_sub, replace=False)
        sub = _fit_axis_once(p[idx], n[idx], extent)
        if sub is not None:
            cos_a = float(np.clip(abs(full["axis"] @ sub["axis"]), 0.0, 1.0))
            drifts.append(float(np.degrees(np.arccos(cos_a))))
    full["drift_deg"] = float(max(drifts)) if drifts else 90.0
    full["stable"] = bool(full["residual"] < 0.055 and full["drift_deg"] < 6.0)
    return full


def analyze_fragment(
    frag_id: str,
    mesh: trimesh.Trimesh,
    *,
    angle_deg: float = 35.0,
    min_patch_ratio: float = 0.0025,
    min_abs_area: Optional[float] = None,
    max_patches: int = 40,
    seed: int = 42,
) -> FragmentAnalysis:
    """Compute label-free patch decomposition, fracture/intact pools, and axiality for one fragment."""
    rng = np.random.default_rng(seed + int(frag_id) * 17)
    n_faces = len(mesh.faces)
    areas = np.maximum(np.asarray(mesh.area_faces, dtype=np.float64), 0.0)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    total_area = float(areas.sum()) + 1e-12
    extent = float(np.linalg.norm(np.ptp(mesh.vertices, axis=0))) + 1e-12
    watertight = bool(mesh.is_watertight)

    adj = mesh.face_adjacency
    ang = mesh.face_adjacency_angles
    sharp_edge_ratio = float(np.mean(ang >= np.radians(angle_deg))) if len(ang) > 0 else 0.0

    # Smooth-scan / eroded-edge fallback (for real scans like Fantastic Breaks & FRACTURA):
    # if 35-deg creases are nearly absent, drop crease threshold adaptively to 18-deg.
    eff_angle = angle_deg if sharp_edge_ratio >= 0.01 else 18.0
    labels = segment_smooth_patches(mesh, angle_deg=eff_angle)
    # Build face-level border info from adjacency across different patches
    border_angles: Dict[int, List[float]] = {}
    border_neighbor_normals: Dict[int, List[np.ndarray]] = {}
    if len(adj) > 0:
        diff = labels[adj[:, 0]] != labels[adj[:, 1]]
        b_adj = adj[diff]
        b_ang = ang[diff]
        for (f0, f1), a_rad in zip(b_adj, b_ang):
            l0, l1 = int(labels[f0]), int(labels[f1])
            deg = float(np.degrees(a_rad))
            border_angles.setdefault(l0, []).append(deg)
            border_angles.setdefault(l1, []).append(deg)
            border_neighbor_normals.setdefault(l0, []).append(normals[f1] * areas[f1])
            border_neighbor_normals.setdefault(l1, []).append(normals[f0] * areas[f0])

    # Collect significant patches.
    # CRITICAL: Use assembly-wide min_abs_area when available so large vessel bodies
    # do NOT discard small fracture rims matching tiny broken chips!
    raw_patches: List[PatchInfo] = []
    uniq_labels, counts = np.unique(labels, return_counts=True)
    area_by_label = np.bincount(labels, weights=areas)
    area_floor = min(min_patch_ratio * total_area, min_abs_area) if min_abs_area is not None else (min_patch_ratio * total_area)
    sig_labels = [int(l) for l in uniq_labels if area_by_label[int(l)] >= area_floor]
    # Keep largest intact patches PLUS top sharp-bordered small patches so chip rims are never dropped
    sig_labels.sort(key=lambda l: -area_by_label[l])
    if len(sig_labels) > max_patches:
        top_big = sig_labels[:12]
        rest = sig_labels[12:]
        rest.sort(key=lambda l: -(float(np.mean(border_angles[l])) if l in border_angles else 0.0) * np.sqrt(area_by_label[l]))
        sig_labels = top_big + rest[: max_patches - len(top_big)]

    for pid, l in enumerate(sig_labels):
        fidx = np.flatnonzero(labels == l)
        a = float(areas[fidx].sum())
        w = areas[fidx] / (a + 1e-12)
        c = (centers[fidx] * w[:, None]).sum(axis=0)
        n_vec = (normals[fidx] * areas[fidx, None]).sum(axis=0)
        planarity = float(np.linalg.norm(n_vec) / (a + 1e-12))
        n_unit = _unit(n_vec)

        # Vertex-based PCA avoids collinearity degeneracy on 2-triangle planar quads
        v_ids = np.unique(mesh.faces[fidx])
        v_pts = np.asarray(mesh.vertices[v_ids], dtype=np.float64)
        rel = v_pts - v_pts.mean(axis=0)
        cov = (rel.T @ rel) / max(len(v_pts), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-15)
        aspect = float(np.sqrt(eigvals[2] / eigvals[1]))
        if planarity >= 0.90 and aspect < 5.0:
            kind = "planar"
        elif aspect >= 5.0:
            kind = "ribbon"
        else:
            kind = "curved"

        b_pts, b_segs = _patch_boundary_points_and_segments(mesh, fidx, max_pts=140, max_segs=6)
        rim_deg = float(np.mean(border_angles[l])) if l in border_angles else 0.0
        rim_nrm = None
        if l in border_neighbor_normals:
            rn = np.sum(border_neighbor_normals[l], axis=0)
            if np.linalg.norm(rn) > 1e-12:
                rim_nrm = _unit(rn)

        # Label-free fracture likelihood:
        # High planarity + sharp border dihedral + non-dominant area ratio -> likely fracture face.
        # Narrow ribbons bounded by sharp edges -> also likely fracture strips on thin shells.
        area_ratio = a / total_area
        sharp_cue = np.clip((rim_deg - 25.0) / 55.0, 0.0, 1.0)
        planar_cue = np.clip((planarity - 0.72) / 0.25, 0.0, 1.0)
        ribbon_cue = np.clip((aspect - 3.0) / 6.0, 0.0, 1.0)
        size_cue = 1.0 if area_ratio < 0.42 else max(0.15, 1.0 - (area_ratio - 0.42) * 2.0)
        likelihood = float(np.clip(size_cue * (0.45 * max(planar_cue, ribbon_cue) + 0.55 * sharp_cue), 0.05, 0.99))
        # Ensure small fracture patches on huge bodies still get adequate surface samples
        n_patch_samples = min(200, max(48, int(360 * max(area_ratio, 0.08))))
        s_pts, s_nrm = _sample_faces(mesh, fidx, n_samples=n_patch_samples, rng=rng)

        raw_patches.append(
            PatchInfo(
                patch_id=pid,
                face_indices=fidx,
                area=a,
                area_ratio=area_ratio,
                centroid=c,
                normal=n_unit,
                planarity=planarity,
                eigvals=eigvals,
                eigvecs=eigvecs,
                aspect=aspect,
                kind=kind,
                boundary_pts=b_pts,
                sample_pts=s_pts,
                sample_normals=s_nrm,
                rim_intact_normal=rim_nrm,
                rim_dihedral_deg=rim_deg,
                fracture_likelihood=likelihood,
                boundary_segments_3d=b_segs,
            )
        )

    # Global surface samples
    all_faces = np.arange(n_faces, dtype=np.int64)
    surf_pts, surf_nrm = _sample_faces(mesh, all_faces, n_samples=1600, rng=rng)

    # Split likely fracture faces vs likely intact faces (with safe fallbacks)
    frac_face_list = [p.face_indices for p in raw_patches if p.fracture_likelihood >= 0.48]
    intact_face_list = [p.face_indices for p in raw_patches if p.fracture_likelihood < 0.48]
    if not frac_face_list and raw_patches:
        # Take top-half patches by fracture likelihood
        ordered = sorted(raw_patches, key=lambda p: -p.fracture_likelihood)
        frac_face_list = [p.face_indices for p in ordered[: max(1, len(ordered) // 2)]]
    if not intact_face_list and raw_patches:
        ordered = sorted(raw_patches, key=lambda p: p.fracture_likelihood)
        intact_face_list = [p.face_indices for p in ordered[: max(1, len(ordered) // 2)]]

    frac_faces = np.concatenate(frac_face_list) if frac_face_list else all_faces
    intact_faces = np.concatenate(intact_face_list) if intact_face_list else all_faces
    frac_pts, frac_nrm = _sample_faces(mesh, frac_faces, n_samples=1000, rng=rng)
    intact_pts, intact_nrm = _sample_faces(mesh, intact_faces, n_samples=1000, rng=rng)

    # Fit rotational axis on curved intact surface (or fallback to full intact surface for faceted bowls/plates!)
    axis_fit = None
    curved_intact = [p.face_indices for p in raw_patches if p.planarity < 0.90 and p.area_ratio >= 0.05]
    if curved_intact:
        c_faces = np.concatenate(curved_intact)
        cp, cn = _sample_faces(mesh, c_faces, n_samples=600, rng=rng)
        axis_fit = fit_revolution_axis(cp, cn, extent)
    elif len(intact_pts) >= 40:
        # Faceted bowls/plates have high-planarity intact strips whose normals still intersect the revolution axis!
        axis_fit = fit_revolution_axis(intact_pts, intact_nrm, extent)

    return FragmentAnalysis(
        frag_id=frag_id,
        mesh=mesh,
        area=total_area,
        extent=extent,
        watertight=watertight,
        sharp_edge_ratio=sharp_edge_ratio,
        patches=raw_patches,
        surface_pts=surf_pts,
        surface_normals=surf_nrm,
        fracture_pts=frac_pts,
        fracture_normals=frac_nrm,
        intact_pts=intact_pts,
        intact_normals=intact_nrm,
        axis_fit=axis_fit,
    )


def analyze_assembly(
    meshes: Dict[str, trimesh.Trimesh],
    *,
    angle_deg: float = 35.0,
    seed: int = 42,
) -> Dict[str, FragmentAnalysis]:
    """Analyze all fragments jointly using an assembly-wide minimum fracture-patch area floor."""
    min_frag_area = min(max(float(m.area), 1e-12) for m in meshes.values())
    min_abs_area = max(1e-7, 0.004 * min_frag_area)
    return {
        k: analyze_fragment(k, m, angle_deg=angle_deg, min_abs_area=min_abs_area, seed=seed)
        for k, m in sorted(meshes.items(), key=lambda kv: int(kv[0]))
    }


def extract_object_descriptor(analyses: Dict[str, FragmentAnalysis]) -> Dict[str, float]:
    """Compute SE(3)-invariant, scale-invariant morphological descriptor phi(F) for 2..20+ fragments."""
    frags = list(analyses.values())
    n = len(frags)
    areas = np.array([f.area for f in frags], dtype=np.float64)
    tot_area = float(areas.sum()) + 1e-12
    shares = areas / tot_area
    entropy = float(-np.sum(shares * np.log(np.maximum(shares, 1e-12))) / max(np.log(max(n, 2)), 1e-12))

    planar_counts, ribbon_counts, curved_counts = [], [], []
    planar_area_fracs, ribbon_area_fracs, curved_area_fracs = [], [], []
    thin_scores, axis_res = [], []

    for f in frags:
        p_cnt = sum(1 for p in f.patches if p.kind == "planar" and p.fracture_likelihood >= 0.45)
        r_cnt = sum(1 for p in f.patches if p.kind == "ribbon" and p.fracture_likelihood >= 0.45)
        c_cnt = sum(1 for p in f.patches if p.kind == "curved" and p.fracture_likelihood >= 0.45)
        planar_counts.append(p_cnt)
        ribbon_counts.append(r_cnt)
        curved_counts.append(c_cnt)
        planar_area_fracs.append(sum(p.area_ratio for p in f.patches if p.kind == "planar" and p.fracture_likelihood >= 0.45))
        ribbon_area_fracs.append(sum(p.area_ratio for p in f.patches if p.kind == "ribbon" and p.fracture_likelihood >= 0.45))
        curved_area_fracs.append(sum(p.area_ratio for p in f.patches if p.kind == "curved" and p.fracture_likelihood >= 0.45))

        # Thinness: ratio of smallest to largest fragment PCA singular value
        cov = np.cov(f.surface_pts.T)
        ev = np.maximum(np.linalg.eigvalsh(cov), 1e-15)
        thin_scores.append(float(np.sqrt(ev[0] / ev[2])))
        if f.axis_fit is not None:
            axis_res.append(f.axis_fit["residual"])

    return {
        "num_parts": float(n),
        "watertight_ratio": float(np.mean([1.0 if f.watertight else 0.0 for f in frags])),
        "largest_area_share": float(np.max(shares)),
        "area_entropy": entropy,
        "sharp_edge_ratio": float(np.mean([f.sharp_edge_ratio for f in frags])),
        "mean_planar_patches": float(np.mean(planar_counts)),
        "mean_ribbon_patches": float(np.mean(ribbon_counts)),
        "mean_curved_patches": float(np.mean(curved_counts)),
        "planar_area_frac": float(np.mean(planar_area_fracs)),
        "ribbon_area_frac": float(np.mean(ribbon_area_fracs)),
        "curved_area_frac": float(np.mean(curved_area_fracs)),
        "median_thinness": float(np.median(thin_scores)),
        "axial_valid_ratio": float(len(axis_res) / max(1, n)),
        "axial_stable_ratio": float(sum(1 for f in frags if f.axis_fit is not None and f.axis_fit.get("stable", False)) / max(1, n)),
        "median_axis_residual": float(np.median(axis_res)) if axis_res else 1.0,
        "median_axis_drift": float(np.median([f.axis_fit.get("drift_deg", 90.0) for f in frags if f.axis_fit is not None])) if axis_res else 90.0,
        "flat_plate_ratio": float(
            sum(
                1 for f in frags
                if any(p.planarity >= 0.94 and p.area_ratio >= 0.20 for p in f.patches)
            ) / max(1, n)
        ),
    }
