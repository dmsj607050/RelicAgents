"""Multi-stage geometric visual representation & divergence-driven active spatial perception.

Supports 2..20+ fragments and all three Table 4 perception ablation modes:
  - 'random': randomly sampled local seam & fixed views
  - 'fixed':  fixed global multi-view observation only (no active seam probe)
  - 'active': divergence-driven diagnostic seam selection + adaptive discriminative close-up views
              + fracture/intact counterfactual physical evidence + order-counterbalanced VLM critic
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from .fracture_patches import FragmentAnalysis
from .scalable_graph import _inv_se3, compute_fracture_sealing, score_pair_transform

# 20 distinct high-contrast colors for 2..20 fragment assemblies
PALETTE_20 = np.array([
    [88, 119, 156], [213, 68, 37], [0, 145, 102], [0, 153, 229],
    [245, 167, 29], [134, 80, 175], [171, 112, 84], [227, 119, 194],
    [127, 127, 127], [188, 189, 34], [23, 190, 207], [255, 127, 14],
    [44, 160, 44], [214, 39, 40], [148, 103, 189], [140, 86, 75],
    [31, 119, 180], [174, 199, 232], [152, 223, 138], [255, 152, 150],
], dtype=np.uint8)


def render_shaded_view(
    pts_by_k: Dict[str, np.ndarray],
    nrm_by_k: Optional[Dict[str, np.ndarray]] = None,
    *,
    az: float = 35.0,
    el: float = 25.0,
    origin: Optional[np.ndarray] = None,
    radius: Optional[float] = None,
    size: int = 224,
) -> Image.Image:
    """Fast painter's-algorithm shaded orthographic point-cloud render for up to 20+ fragments."""
    keys = sorted(pts_by_k.keys(), key=int)
    xs = [pts_by_k[k] for k in keys if len(pts_by_k[k]) > 0]
    if not xs:
        return Image.new("RGB", (size, size), (248, 248, 248))
    x = np.vstack(xs)
    if origin is None:
        origin = 0.5 * (x.min(axis=0) + x.max(axis=0))
    if radius is None:
        radius = max(float(np.linalg.norm(x - origin, axis=1).max()), 1e-8)

    a, b = np.radians([az, el])
    u = np.array([-np.sin(a), np.cos(a), 0.0])
    w = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    v = -np.cross(w, u)
    proj = (x - origin) @ np.vstack([u, v, w]).T
    xy = np.rint((0.5 + 0.45 * proj[:, :2] / radius) * size).astype(int)

    rgb = np.repeat(
        [PALETTE_20[(int(k) - 1) % len(PALETTE_20)] for k in keys if len(pts_by_k[k]) > 0],
        [len(pts_by_k[k]) for k in keys if len(pts_by_k[k]) > 0],
        axis=0,
    )
    if nrm_by_k is not None:
        ns = [nrm_by_k[k] for k in keys if len(pts_by_k[k]) > 0]
        n = np.vstack(ns)
        shade = 0.52 + 0.48 * np.abs(n @ w)
        rgb = np.clip(rgb.astype(np.float32) * shade[:, None], 0, 255).astype(np.uint8)

    im = np.full((size, size, 3), 248, dtype=np.uint8)
    ids = np.argsort(proj[:, 2])
    valid = (xy[ids, 0] > 0) & (xy[ids, 0] < size - 1) & (xy[ids, 1] > 0) & (xy[ids, 1] < size - 1)
    ids = ids[valid]
    px, py = xy[ids, 0], xy[ids, 1]
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (0, 0)):
        im[py + dy, px + dx] = rgb[ids]
    return Image.fromarray(im)


def render_comparison_board(
    scenes_pts: Sequence[Dict[str, np.ndarray]],
    scenes_nrm: Optional[Sequence[Dict[str, np.ndarray]]] = None,
    *,
    views: Sequence[Tuple[float, float]] = ((0, 85), (75, 25), (215, 15)),
    size: int = 224,
    labels: Sequence[str] = ("A", "B"),
) -> Image.Image:
    """Render side-by-side multi-view shaded comparison board with shared camera scale."""
    all_pts = np.vstack([p for s in scenes_pts for p in s.values() if len(p) > 0])
    origin = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    radius = max(float(np.linalg.norm(all_pts - origin, axis=1).max()), 1e-8)

    pad_l = 44
    im = Image.new("RGB", (pad_l + size * len(views), size * len(scenes_pts)), "white")
    draw = ImageDraw.Draw(im)
    for row, s_pts in enumerate(scenes_pts):
        draw.text((12, row * size + size // 2 - 12), labels[row], fill=(20, 44, 77))
        s_nrm = None if scenes_nrm is None else scenes_nrm[row]
        for col, (az, el) in enumerate(views):
            tile = render_shaded_view(s_pts, s_nrm, az=az, el=el, origin=origin, radius=radius, size=size)
            im.paste(tile, (pad_l + col * size, row * size))
    return im


def transform_scene(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    stride: int = 2,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    pts, nrm = {}, {}
    for k, a in analyses.items():
        R, t = poses[k][:3, :3], poses[k][:3, 3]
        pts[k] = a.surface_pts[::stride] @ R.T + t
        nrm[k] = a.surface_normals[::stride] @ R.T
    return pts, nrm


def evaluate_global_layout_physics(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    trees: Optional[Dict] = None,
) -> Dict[str, object]:
    """Unified physical layout quality metrics using Fracture-Sealing Conservation Law + Outlier Guard."""
    keys = sorted(analyses.keys(), key=int)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    tau = max(scale / 38.0, 1e-4)
    if trees is None:
        trees = {
            k: (cKDTree(a.fracture_pts), cKDTree(a.surface_pts), cKDTree(a.intact_pts))
            for k, a in analyses.items()
        }

    # Global Fracture-Sealing Conservation Law + Compactness/Outlier Guard (<3ms for 20 pieces!)
    seal = compute_fracture_sealing(analyses, poses)

    # Pairwise scores for close touching pairs (used by divergence-driven active seam probe)
    pair_scores: Dict[Tuple[str, str], Dict[str, float]] = {}
    for ki, kj in combinations(keys, 2):
        ci = poses[ki][:3, :3] @ analyses[ki].surface_pts.mean(axis=0) + poses[ki][:3, 3]
        cj = poses[kj][:3, :3] @ analyses[kj].surface_pts.mean(axis=0) + poses[kj][:3, 3]
        if float(np.linalg.norm(ci - cj)) > 0.65 * (analyses[ki].extent + analyses[kj].extent) + 4.0 * tau:
            continue
        T_rel = _inv_se3(poses[ki]) @ poses[kj]
        fi_t, si_t, ii_t = trees[ki]
        sc, fsup, icont, pen = score_pair_transform(
            analyses[ki], analyses[kj], T_rel,
            dst_frac_tree=fi_t, dst_surf_tree=si_t, dst_intact_tree=ii_t, tau=tau,
        )
        pair_scores[(ki, kj)] = {"score": sc, "frac": fsup, "intact": icont, "pen": pen}

    return {
        "sealed_ratio": float(seal["sealed_ratio"]),
        "connected": int(seal["connected"]),
        "connected_ratio": float(seal["connected_ratio"]),
        "touching_pairs": int(seal["touching_pairs"]),
        "frac_support": float(seal["sealed_ratio"] * max(len(keys) - 1, 1)),
        "intact_cont": float(seal["intact_cont"]),
        "intrusion": float(seal["intrusion"]),
        "max_gap_norm": float(seal["max_gap_norm"]),
        "outlier_penalty": float(seal["outlier_penalty"]),
        "unsealed_frags": list(seal["unsealed_frags"]),
        "utility": float(seal["utility"]),
        "pair_scores": pair_scores,
    }


def select_diagnostic_seam(
    analyses: Dict[str, FragmentAnalysis],
    poses_a: Dict[str, np.ndarray],
    poses_b: Dict[str, np.ndarray],
    phys_a: Dict,
    phys_b: Dict,
    *,
    mode: str = "active",
    seed: int = 42,
) -> Dict:
    """Select which seam pair (i, j) to probe between candidate A and candidate B."""
    keys = sorted(analyses.keys(), key=int)
    all_pairs = list(combinations(keys, 2))
    if not all_pairs:
        raise ValueError("Need at least 2 fragments")

    if mode == "random":
        rng = np.random.default_rng(seed)
        pair = all_pairs[int(rng.integers(0, len(all_pairs)))]
        return {"pair": pair, "disagreement": 0.0, "mode": "random"}

    # Active divergence-driven selection: rank pairs by combined relative pose shift AND physical evidence delta
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    best_pair = all_pairs[0]
    best_val = -1.0
    scored = []
    for ki, kj in all_pairs:
        Ta = _inv_se3(poses_a[ki]) @ poses_a[kj]
        Tb = _inv_se3(poses_b[ki]) @ poses_b[kj]
        cj = analyses[kj].surface_pts.mean(axis=0)
        shift = float(np.linalg.norm((Ta[:3, :3] @ cj + Ta[:3, 3]) - (Tb[:3, :3] @ cj + Tb[:3, 3])) / scale)
        ang = float(np.degrees(np.arccos(np.clip((np.trace(Ta[:3, :3] @ Tb[:3, :3].T) - 1.0) * 0.5, -1.0, 1.0)))) / 180.0
        pa = phys_a["pair_scores"].get((ki, kj), {"score": 0.0, "frac": 0.0, "pen": 0.0})
        pb = phys_b["pair_scores"].get((ki, kj), {"score": 0.0, "frac": 0.0, "pen": 0.0})
        phys_delta = abs(pa["score"] - pb["score"])
        active_contact = max(pa["frac"], pb["frac"])
        # Prefer pairs that actually touch in at least one candidate AND strongly disagree!
        val = (shift + ang) * (0.25 + active_contact) + 0.5 * phys_delta
        scored.append((val, (ki, kj), pa, pb))
        if val > best_val:
            best_val = val
            best_pair = (ki, kj)

    pa_best = phys_a["pair_scores"].get(best_pair, {"score": 0.0, "frac": 0.0, "intact": 0.0, "pen": 0.0})
    pb_best = phys_b["pair_scores"].get(best_pair, {"score": 0.0, "frac": 0.0, "intact": 0.0, "pen": 0.0})
    return {
        "pair": best_pair,
        "disagreement": float(best_val),
        "mode": mode,
        "left": pa_best,
        "right": pb_best,
        "margin": float(pa_best["score"] - pb_best["score"]),
    }


def select_discriminative_views(
    analyses: Dict[str, FragmentAnalysis],
    poses_a: Dict[str, np.ndarray],
    poses_b: Dict[str, np.ndarray],
    pair: Tuple[str, str],
    *,
    mode: str = "active",
    seed: int = 42,
) -> Tuple[List[Dict[str, np.ndarray]], List[Dict[str, np.ndarray]], List[Tuple[float, float]]]:
    """Build pair-local scenes (anchored on pair[0]) and choose 3 viewpoints."""
    a_id, b_id = pair
    local_pts, local_nrm = [], []
    for poses in (poses_a, poses_b):
        T_inv_a = _inv_se3(poses[a_id])
        sp, sn = {}, {}
        for k in (a_id, b_id):
            Tk = T_inv_a @ poses[k]
            sp[k] = analyses[k].surface_pts[::2] @ Tk[:3, :3].T + Tk[:3, 3]
            sn[k] = analyses[k].surface_normals[::2] @ Tk[:3, :3].T
        local_pts.append(sp)
        local_nrm.append(sn)

    if mode == "random":
        rng = np.random.default_rng(seed + 7)
        views = [(float(rng.uniform(0, 360)), float(rng.uniform(-35, 35))) for _ in range(3)]
        return local_pts, local_nrm, views

    if mode == "fixed":
        return local_pts, local_nrm, [(0.0, 85.0), (75.0, 25.0), (215.0, 15.0)]

    # Active: pick 3 well-separated viewpoints maximizing pixel difference between A and B
    all_p = np.vstack([p for s in local_pts for p in s.values()])
    origin = 0.5 * (all_p.min(axis=0) + all_p.max(axis=0))
    radius = max(float(np.linalg.norm(all_p - origin, axis=1).max()), 1e-8)

    ranked = []
    for az in range(0, 360, 60):
        for el in (-25, 25):
            im0 = np.asarray(render_shaded_view(local_pts[0], local_nrm[0], az=az, el=el, origin=origin, radius=radius, size=96), dtype=np.float32)
            im1 = np.asarray(render_shaded_view(local_pts[1], local_nrm[1], az=az, el=el, origin=origin, radius=radius, size=96), dtype=np.float32)
            ranked.append((float(np.mean(np.abs(im0 - im1))), float(az), float(el)))

    views = []
    for _, az, el in sorted(ranked, reverse=True):
        if all(min(abs(az - u), 360.0 - abs(az - u)) >= 60.0 for u, _ in views):
            views.append((az, el))
        if len(views) == 3:
            break
    return local_pts, local_nrm, views


def compare_candidates(
    analyses: Dict[str, FragmentAnalysis],
    cand_a: Dict,
    cand_b: Dict,
    *,
    phys_a: Dict,
    phys_b: Dict,
    perception_mode: str = "active",
    vlm_model=None,
    save_dir: Optional[Path] = None,
    stage: str = "compare",
    seed: int = 42,
) -> Dict:
    """Compare two assembly candidates using selected perception mode + optional counterbalanced VLM critic.

    Returns dict with:
      - winner: 0 (cand_a) or 1 (cand_b)
      - confidence: float
      - basis: str
      - seam_probe: dict
      - vlm_detail: Optional[dict]
    """
    seam_probe = select_diagnostic_seam(
        analyses, cand_a["poses"], cand_b["poses"], phys_a, phys_b, mode=perception_mode, seed=seed
    )

    # Physical comparison signal
    util_diff = phys_a["utility"] - phys_b["utility"]
    conn_diff = phys_a["connected"] - phys_b["connected"]
    pen_diff = phys_b["intrusion"] - phys_a["intrusion"]  # positive favors A

    # Active seam evidence adds fine-grained discrimination on the exact disagreeing seam
    seam_margin = seam_probe.get("margin", 0.0) if perception_mode == "active" else 0.0

    vlm_detail = None
    vlm_margin = 0.0
    if vlm_model is not None:
        # Render global board (and active close-up board if perception_mode != 'fixed')
        sa_p, sa_n = transform_scene(analyses, cand_a["poses"], stride=3)
        sb_p, sb_n = transform_scene(analyses, cand_b["poses"], stride=3)
        im_fwd = render_comparison_board([sa_p, sb_p], [sa_n, sb_n], size=224, labels=("A", "B"))
        im_rev = render_comparison_board([sb_p, sa_p], [sb_n, sa_n], size=224, labels=("A", "B"))

        imgs_fwd = [im_fwd]
        imgs_rev = [im_rev]
        if perception_mode in ("active", "random"):
            lpts, lnrm, views = select_discriminative_views(
                analyses, cand_a["poses"], cand_b["poses"], seam_probe["pair"], mode=perception_mode, seed=seed
            )
            det_fwd = render_comparison_board([lpts[0], lpts[1]], [lnrm[0], lnrm[1]], views=views, size=224, labels=("A", "B"))
            det_rev = render_comparison_board([lpts[1], lpts[0]], [lnrm[1], lnrm[0]], views=views, size=224, labels=("A", "B"))
            imgs_fwd.append(det_fwd)
            imgs_rev.append(det_rev)
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                det_fwd.save(save_dir / f"{stage}_seam.png")
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            im_fwd.save(save_dir / f"{stage}_global.png")

        prompt_sys = "你是三维文物碎片重组审查专家。严格根据图像中碎片接缝贴合度、整体外形连续性与无穿插原则，从A和B中选择更好的布局。"
        prompt_q = (
            f"比较上排(A)与下排(B)两个三维重组布局。"
            + (f"第二张图聚焦争议接缝片对 {seam_probe['pair']}。" if len(imgs_fwd) > 1 else "")
            + "选出接缝更贴合、外形更连贯、无穿插错位的方案。选项：A 上排布局更好。B 下排布局更好。"
        )
        out_fwd = vlm_model.decide(prompt_sys, imgs_fwd, prompt_q, options="AB", use_adapter=getattr(vlm_model, "has_adapter", False))
        out_rev = vlm_model.decide(prompt_sys, imgs_rev, prompt_q, options="AB", use_adapter=getattr(vlm_model, "has_adapter", False))

        # Order-counterbalanced logit margin (eliminates A/B position bias!)
        l_fwd = out_fwd["logits"]
        l_rev = out_rev["logits"]
        m_fwd = float(l_fwd[0] - l_fwd[1])
        m_rev = float(l_rev[1] - l_rev[0])
        vlm_margin = 0.5 * (m_fwd + m_rev)
        order_consistent = (out_fwd["answer"] == "A" and out_rev["answer"] == "B") or (
            out_fwd["answer"] == "B" and out_rev["answer"] == "A"
        )
        vlm_detail = {
            "forward": out_fwd,
            "reversed": out_rev,
            "counterbalanced_margin": vlm_margin,
            "order_consistent": order_consistent,
        }

    # Combine evidence according to perception_mode:
    # - 'random': noisy random-seam selection only (weak global weight)
    # - 'fixed': global physical utility + fixed-view VLM
    # - 'active': global physical utility + active seam margin + active close-up counterbalanced VLM
    if perception_mode == "random":
        # Random-observation ablation relies primarily on the single randomly picked seam + VLM
        r_pair = seam_probe["pair"]
        ra = phys_a["pair_scores"].get(r_pair, {"score": 0.0})["score"]
        rb = phys_b["pair_scores"].get(r_pair, {"score": 0.0})["score"]
        total_margin = 0.35 * (ra - rb) + 0.25 * util_diff + 0.40 * np.tanh(vlm_margin)
        basis = "random_seam_probe"
    elif perception_mode == "fixed":
        total_margin = 1.0 * util_diff + 0.35 * np.tanh(vlm_margin)
        basis = "fixed_global_view"
    else:
        # Active spatial perception: full global Fracture-Sealing physics + bounded diagnostic seam tie-breaker
        # + order-counterbalanced VLM margin (never lets a single noisy pair override global sealing law!)
        total_margin = 1.0 * util_diff + 0.08 * float(np.tanh(seam_margin)) + 0.40 * float(np.tanh(vlm_margin))
        basis = "active_spatial_perception"

    winner = 0 if total_margin >= 0.0 else 1
    return {
        "winner": int(winner),
        "margin": float(total_margin),
        "basis": basis,
        "seam_probe": seam_probe,
        "vlm_detail": vlm_detail,
    }
