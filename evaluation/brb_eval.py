"""Unified 2-20 fragment Breaking Bad evaluation & transfer failure decomposition.

Aligns strictly with the Breaking Bad / PHFormer / PuzzleFusion++ metric definitions:
- Squared-L2 bidirectional Chamfer distance: CD(A, B) = mean(d_AB^2) + mean(d_BA^2).
- Part Accuracy (PA): fraction of parts with per-part squared CD < 0.01 (in %).
- Shape CD: whole-assembled point cloud squared CD * 1000.
- RMSE(R): per-part Euler-angle RMSE in degrees (plus geodesic rotation RMSE reported separately).
- RMSE(T): per-part translation RMSE * 100 (on centered part centroids).
- SR: strict whole-object success rate (all parts pass PA < 0.01).

For anchor-free / relative rigid assembly outputs (where global frame is unknown),
anchor alignment aligns the predicted assembly to GT using the largest-area anchor
fragment (or a specified anchor key) before computing metrics.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh


def _check_se3(T: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    T = np.asarray(T, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("Pose must be a finite 4x4 matrix")
    R = T[:3, :3]
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("Invalid homogeneous row in SE(3) matrix")
    if not np.allclose(R.T @ R, np.eye(3), atol=tol) or np.linalg.det(R) < 0.99:
        raise ValueError("Invalid rotation matrix in SE(3)")
    return T


def squared_chamfer(pts1: np.ndarray, pts2: np.ndarray) -> float:
    """Bidirectional squared-L2 Chamfer distance: mean(d1^2) + mean(d2^2)."""
    if len(pts1) == 0 or len(pts2) == 0:
        return float("inf")
    d1, _ = cKDTree(pts2).query(pts1, workers=1)
    d2, _ = cKDTree(pts1).query(pts2, workers=1)
    return float(np.mean(d1 ** 2) + np.mean(d2 ** 2))


def euler_rmse_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    """Euler-angle RMSE in degrees matching PHFormer/NSM rot_metrics."""
    e1 = Rotation.from_matrix(R_pred).as_euler("xyz", degrees=True)
    e2 = Rotation.from_matrix(R_gt).as_euler("xyz", degrees=True)
    diff = np.abs(e1 - e2)
    diff = np.minimum(diff, 360.0 - diff)
    return float(np.sqrt(np.mean(diff ** 2)))


def geodesic_deg(R_pred: np.ndarray, R_gt: np.ndarray) -> float:
    """Geodesic angular error in degrees."""
    rel = R_pred @ R_gt.T
    tr = np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(tr)))


def load_case_meshes(case_dir: Path, files: Sequence[str]) -> Dict[str, trimesh.Trimesh]:
    """Load canonical meshes keyed by '1'..'N' sorted by filename."""
    meshes: Dict[str, trimesh.Trimesh] = {}
    for idx, rel in enumerate(files, 1):
        p = case_dir / rel
        m = trimesh.load(p, force="mesh", process=False)
        if not isinstance(m, trimesh.Trimesh):
            raise ValueError(f"Expected Trimesh at {p}")
        meshes[str(idx)] = m
    return meshes


def scramble_case(
    meshes: Dict[str, trimesh.Trimesh],
    seed: int,
) -> Tuple[Dict[str, trimesh.Trimesh], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Independently center and randomly rotate/translate each fragment.

    Returns:
      scrambled_meshes: input meshes in independent random frames
      gt_poses: dict[k] = 4x4 SE(3) mapping scrambled_meshes[k] -> canonical GT frame
      canonical_centers: dict[k] = original centroid in canonical frame
    """
    rng = np.random.default_rng(seed)
    scrambled: Dict[str, trimesh.Trimesh] = {}
    gt_poses: Dict[str, np.ndarray] = {}
    centers: Dict[str, np.ndarray] = {}
    for k in sorted(meshes, key=int):
        m = meshes[k]
        v = np.asarray(m.vertices, dtype=np.float64)
        f = np.asarray(m.faces, dtype=np.int64)
        c = v.mean(axis=0)
        vc = v - c
        R_in = Rotation.random(random_state=rng).as_matrix()
        t_in = rng.uniform(-0.5, 0.5, size=3)
        v_in = vc @ R_in.T + t_in
        scrambled[k] = trimesh.Trimesh(vertices=v_in, faces=f.copy(), process=False)

        # Forward canonical -> input: x_in = R_in (x_gt - c) + t_in
        # Inverse input -> canonical: x_gt = R_in^T (x_in - t_in) + c
        T_gt = np.eye(4, dtype=np.float64)
        T_gt[:3, :3] = R_in.T
        T_gt[:3, 3] = c - R_in.T @ t_in
        gt_poses[k] = T_gt
        centers[k] = c
    return scrambled, gt_poses, centers


def sample_part_points(
    meshes: Dict[str, trimesh.Trimesh],
    n_points: int = 1000,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Deterministically sample surface points per fragment."""
    pts: Dict[str, np.ndarray] = {}
    for k in sorted(meshes, key=int):
        p, _ = trimesh.sample.sample_surface(meshes[k], n_points, seed=seed + int(k))
        pts[k] = np.asarray(p, dtype=np.float64)
    return pts


def evaluate_assembly(
    scrambled_pts: Dict[str, np.ndarray],
    pred_poses: Dict[str, np.ndarray],
    gt_poses: Dict[str, np.ndarray],
    anchor_key: Optional[str] = None,
    pa_threshold: float = 0.01,
    align_anchor: bool = True,
) -> Dict[str, float]:
    """Evaluate predicted poses (mapping scrambled -> assembled) against GT poses."""
    keys = sorted(gt_poses, key=int)
    if set(pred_poses) != set(keys):
        raise ValueError(f"Pose key mismatch: {set(pred_poses)} vs {set(keys)}")

    preds = {k: _check_se3(pred_poses[k]) for k in keys}
    gts = {k: _check_se3(gt_poses[k]) for k in keys}

    if align_anchor:
        if anchor_key is None:
            # Default anchor: part with largest bounding box extent (deterministic)
            anchor_key = max(keys, key=lambda k: float(np.linalg.norm(np.ptp(scrambled_pts[k], axis=0))))
        T_align = gts[anchor_key] @ np.linalg.inv(preds[anchor_key])
        aligned = {k: T_align @ preds[k] for k in keys}
    else:
        aligned = preds

    rot_eulers: List[float] = []
    rot_geos: List[float] = []
    trans_rmses: List[float] = []
    part_cds: Dict[str, float] = {}
    pred_all: List[np.ndarray] = []
    gt_all: List[np.ndarray] = []

    for k in keys:
        p = scrambled_pts[k]
        Tp = aligned[k]
        Tg = gts[k]
        qp = p @ Tp[:3, :3].T + Tp[:3, 3]
        qg = p @ Tg[:3, :3].T + Tg[:3, 3]
        pred_all.append(qp)
        gt_all.append(qg)

        cd_k = squared_chamfer(qp, qg)
        part_cds[k] = cd_k

        # Translation error evaluated on transformed part centroids (translation-frame invariant)
        cp = qp.mean(axis=0)
        cg = qg.mean(axis=0)
        trans_rmses.append(float(np.sqrt(np.mean((cp - cg) ** 2))))
        rot_eulers.append(euler_rmse_deg(Tp[:3, :3], Tg[:3, :3]))
        rot_geos.append(geodesic_deg(Tp[:3, :3], Tg[:3, :3]))

    pa = 100.0 * float(np.mean([cd < pa_threshold for cd in part_cds.values()]))
    sr = 100.0 if all(cd < pa_threshold for cd in part_cds.values()) else 0.0
    shape_cd = squared_chamfer(np.vstack(pred_all), np.vstack(gt_all)) * 1000.0

    return {
        "rmse_r": float(np.mean(rot_eulers)),
        "geodesic_r": float(np.mean(rot_geos)),
        "rmse_t": float(np.mean(trans_rmses) * 100.0),
        "pa": pa,
        "cd": float(shape_cd),
        "sr": sr,
        "anchor_key": str(anchor_key) if anchor_key is not None else "",
        "part_cds": part_cds,
    }


def decompose_transfer_failure(case_records: Sequence[Dict]) -> Dict[str, float]:
    """Compute exact 3-stage transfer failure decomposition (Eq. eq:transfer).

    Each record must provide boolean flags:
      B: union of all solver pools contains a successful candidate
      R: selected solver's pool contains a successful candidate
      Y: final selected candidate succeeds
    """
    n = len(case_records)
    if n == 0:
        return {"n": 0, "B": 0.0, "R": 0.0, "Y": 0.0, "P_B0": 0.0, "P_B1_R0": 0.0, "P_R1_Y0": 0.0}
    b = [bool(r["B"]) for r in case_records]
    r = [bool(r["R"]) for r in case_records]
    y = [bool(r["Y"]) for r in case_records]
    return {
        "n": n,
        "B": float(np.mean(b)),
        "R": float(np.mean(r)),
        "Y": float(np.mean(y)),
        "P_B0": float(np.mean([not bi for bi in b])),
        "P_B1_R0": float(np.mean([bi and not ri for bi, ri in zip(b, r)])),
        "P_R1_Y0": float(np.mean([ri and not yi for ri, yi in zip(r, y)])),
    }
