"""100% Isomorphic Stage 2 Local VLM Visual Critic (Shared by Training & Inference).

Guarantees zero train/inference distribution mismatch by sharing:
  1. render_isomorphic_pair(): 1 unified 4-view board per ordering (3 global shaded views + 1 active seam close-up).
  2. build_isomorphic_inputs(): exact identical system & user prompt strings for training and inference.
  3. should_escalate_pair(): strict unresolved + non-tie + tight-margin escalation filter.
  4. decide_with_abstention(): strict order-consistent + calibrated-margin + outlier-safe switching gate.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .active_perception import (
    render_shaded_view,
    select_diagnostic_seam,
    select_discriminative_views,
    transform_scene,
)
from .fracture_patches import FragmentAnalysis

# Single source of truth for BOTH QLoRA training and Stage 2 inference (never diverge!)
ISOMORPHIC_SYSTEM_PROMPT = (
    "你是三维碎片重组几何审查专家。每张图包含上排(A)与下排(B)两个候选拼接方案，"
    "每排四列依次为顶视、前斜视、后斜视和争议接缝局部放大图。"
    "严格根据接缝贴合度、整体外形连续性与无穿插错位，选择更好的方案。"
)

ISOMORPHIC_USER_PROMPT = (
    "比较上排(A)与下排(B)两个三维碎片重组方案（前3列为整体多视角，第4列为争议接缝特写）。"
    "选出接缝更密合、外形更连贯、无穿插错位的方案。"
    "选项：A 上排方案更好。B 下排方案更好。仅回答一个选项字母。"
)


def render_isomorphic_pair(
    analyses: Dict[str, FragmentAnalysis],
    poses_top: Dict[str, np.ndarray],
    poses_bot: Dict[str, np.ndarray],
    *,
    seam_pair: Optional[Tuple[str, str]] = None,
    phys_top: Optional[Dict] = None,
    phys_bot: Optional[Dict] = None,
    tile_size: int = 210,
    seed: int = 42,
) -> Tuple[Image.Image, Tuple[str, str]]:
    """Render 1 unified 2-row x 4-col comparison board (3 global views + 1 active seam close-up)."""
    sa_p, sa_n = transform_scene(analyses, poses_top, stride=3)
    sb_p, sb_n = transform_scene(analyses, poses_bot, stride=3)

    if seam_pair is None:
        if phys_top is not None and phys_bot is not None:
            seam_info = select_diagnostic_seam(analyses, poses_top, poses_bot, phys_top, phys_bot, mode="active", seed=seed)
            seam_pair = tuple(seam_info["pair"])
        else:
            keys = sorted(analyses.keys(), key=int)
            seam_pair = (keys[0], keys[1])

    lpts, lnrm, seam_views = select_discriminative_views(
        analyses, poses_top, poses_bot, seam_pair, mode="active", seed=seed
    )
    best_seam_view = seam_views[0]

    # Shared global camera framing
    all_g = np.vstack([p for s in (sa_p, sb_p) for p in s.values() if len(p) > 0])
    g_origin = 0.5 * (all_g.min(axis=0) + all_g.max(axis=0))
    g_radius = max(float(np.linalg.norm(all_g - g_origin, axis=1).max()), 1e-8)

    # Shared local seam camera framing
    all_l = np.vstack([p for s in lpts for p in s.values() if len(p) > 0])
    l_origin = 0.5 * (all_l.min(axis=0) + all_l.max(axis=0))
    l_radius = max(float(np.linalg.norm(all_l - l_origin, axis=1).max()), 1e-8)

    global_views = [(0.0, 85.0), (70.0, 24.0), (220.0, 16.0)]
    pad_l = 36
    im = Image.new("RGB", (pad_l + tile_size * 4, tile_size * 2), "white")
    draw = ImageDraw.Draw(im)

    rows = [
        ("A", sa_p, sa_n, lpts[0], lnrm[0]),
        ("B", sb_p, sb_n, lpts[1], lnrm[1]),
    ]
    for r_idx, (lbl, gp, gn, lp, ln) in enumerate(rows):
        y0 = r_idx * tile_size
        draw.text((10, y0 + tile_size // 2 - 10), lbl, fill=(20, 44, 77))
        for c_idx, (az, el) in enumerate(global_views):
            tile = render_shaded_view(gp, gn, az=az, el=el, origin=g_origin, radius=g_radius, size=tile_size)
            im.paste(tile, (pad_l + c_idx * tile_size, y0))
        seam_tile = render_shaded_view(
            lp, ln, az=best_seam_view[0], el=best_seam_view[1], origin=l_origin, radius=l_radius, size=tile_size
        )
        im.paste(seam_tile, (pad_l + 3 * tile_size, y0))

    return im, seam_pair


def build_isomorphic_inputs(proc, image: Image.Image, device: str = "cuda"):
    """Exact shared chat-template encoder for both QLoRA training and Stage 2 inference."""
    msg = [
        {"role": "system", "content": [{"type": "text", "text": ISOMORPHIC_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": ISOMORPHIC_USER_PROMPT},
            ],
        },
    ]
    return proc.apply_chat_template(
        msg, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)


def should_escalate_pair(
    verdict: str,
    phys_inc: Dict,
    phys_alt: Dict,
    max_rot_diff_deg: float,
    *,
    max_phys_margin: float = 0.25,
    min_rot_diff_deg: float = 12.0,
) -> bool:
    """Escalate ONLY unresolved cases with a structurally distinct, physically competitive runner-up."""
    if verdict == "accepted":
        return False
    if max_rot_diff_deg < min_rot_diff_deg:
        return False
    if abs(float(phys_inc["utility"]) - float(phys_alt["utility"])) > max_phys_margin:
        return False
    return True


def decide_with_abstention(
    logits_fwd: Sequence[float],
    logits_rev: Sequence[float],
    phys_margin: float,
    inc_outlier: float,
    alt_outlier: float,
    *,
    vlm_margin_thresh: float = 0.65,
    max_phys_override: float = 0.25,
) -> Dict[str, object]:
    """Order-counterbalanced VLM decision with strict order-consistency & outlier abstention guard.

    fwd ordering: A = incumbent, B = runner-up
    rev ordering: A = runner-up, B = incumbent
    Positive vlm_margin favors incumbent; negative vlm_margin favors runner-up.
    """
    ans_fwd = "A" if float(logits_fwd[0]) >= float(logits_fwd[1]) else "B"
    ans_rev = "A" if float(logits_rev[0]) >= float(logits_rev[1]) else "B"
    order_consistent = (ans_fwd != ans_rev)

    m_fwd = float(logits_fwd[0]) - float(logits_fwd[1])
    m_rev = float(logits_rev[1]) - float(logits_rev[0])
    vlm_margin = 0.5 * (m_fwd + m_rev)

    # Strict abstention: switch to runner-up ONLY if BOTH orderings pick runner-up (ans_fwd='B' & ans_rev='A'),
    # confidence exceeds calibrated threshold, physical lead is not huge, and outlier does not worsen!
    wants_alt = (ans_fwd == "B" and ans_rev == "A")
    outlier_ok = (alt_outlier <= inc_outlier + 0.10)
    switch = bool(
        order_consistent
        and wants_alt
        and (vlm_margin <= -vlm_margin_thresh)
        and (phys_margin <= max_phys_override)
        and outlier_ok
    )
    reason = (
        "switch_order_consistent"
        if switch
        else (
            "abstain_inconsistent_order"
            if not order_consistent
            else (
                "abstain_outlier_veto"
                if not outlier_ok
                else ("keep_incumbent_agreed" if not wants_alt else "abstain_below_margin")
            )
        )
    )
    return {
        "switch": switch,
        "reason": reason,
        "ans_fwd": ans_fwd,
        "ans_rev": ans_rev,
        "order_consistent": order_consistent,
        "vlm_margin": float(vlm_margin),
    }
