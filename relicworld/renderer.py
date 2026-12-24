"""Multi-modal 3D Spatial Observation Renderer for RelicWorld.

Provides 4 complementary visual channels for local 8B VLM spatial reasoning:
  1. Global Multi-View Shaded Render (with crisp fragment ID badges #1..#N)
  2. Active Discriminative Seam Close-Up (zoomed tightly on contested/problematic pair)
  3. Orthogonal Cross-Section Slice View (exact trimesh.intersections.mesh_plane 2D wall
     contours + thin-slab point fallback + crimson penetration & amber gap overlays)
  4. Semantic Conflict Highlight View (4-channel high-contrast coloring:
     Intact gray / Sealed emerald / Unsealed amber / Intrusion crimson)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from geometry.active_perception import (
    PALETTE_20,
    render_shaded_view,
    select_discriminative_views,
    transform_scene,
)
from geometry.fracture_patches import FragmentAnalysis, _unit
from geometry.scalable_graph import _inv_se3
from geometry.solver_families import _plane_basis
from .state import RelicWorldState, CandidateHypothesis, ConflictMap, SemanticChannel, compute_conflict_map

# High-contrast semantic palette (RGB)
SEMANTIC_RGB = np.array([
    [175, 185, 195],   # 0: INTACT (muted cool-gray background)
    [34, 197, 94],     # 1: SEALED_FRACTURE (emerald green)
    [245, 158, 11],    # 2: UNSEALED_FRACTURE (bright amber)
    [239, 35, 60],     # 3: INTRUSION / SANDWICH (vivid crimson)
], dtype=np.uint8)


def _camera_basis(az: float, el: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b = np.radians([az, el])
    u = np.array([-np.sin(a), np.cos(a), 0.0], dtype=np.float64)
    w = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)], dtype=np.float64)
    v = -np.cross(w, u)
    return u, v, w


def _draw_header(im: Image.Image, text: str, bg=(24, 34, 52), fg=(245, 247, 250)) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, out.width, 20], fill=bg)
    draw.text((6, 4), text, fill=fg)
    return out


def render_global_multiview(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    *,
    views: Sequence[Tuple[float, float]] = ((0.0, 82.0), (65.0, 24.0), (215.0, 18.0)),
    size: int = 336,
    show_ids: bool = True,
) -> Image.Image:
    """Render high-res global multi-view shaded strip with fragment ID badges."""
    pts_by_k, nrm_by_k = transform_scene(analyses, poses, stride=2)
    all_p = np.vstack([p for p in pts_by_k.values() if len(p) > 0])
    origin = 0.5 * (all_p.min(axis=0) + all_p.max(axis=0))
    radius = max(float(np.linalg.norm(all_p - origin, axis=1).max()), 1e-8)

    board = Image.new("RGB", (size * len(views), size), "white")
    for idx, (az, el) in enumerate(views):
        tile = render_shaded_view(pts_by_k, nrm_by_k, az=az, el=el, origin=origin, radius=radius, size=size)
        if show_ids:
            u, v, w = _camera_basis(az, el)
            M = np.vstack([u, v, w]).T
            draw = ImageDraw.Draw(tile)
            for k in sorted(pts_by_k.keys(), key=int):
                p = pts_by_k[k]
                if len(p) == 0:
                    continue
                c = p.mean(axis=0)
                proj = (c - origin) @ M
                x_px = int(np.clip((0.5 + 0.45 * proj[0] / radius) * size, 8, size - 24))
                y_px = int(np.clip((0.5 + 0.45 * proj[1] / radius) * size, 22, size - 16))
                col = tuple(int(v) for v in PALETTE_20[(int(k) - 1) % len(PALETTE_20)])
                draw.rectangle([x_px - 2, y_px - 2, x_px + 18, y_px + 12], fill=(255, 255, 255), outline=col)
                draw.text((x_px, y_px - 1), str(k), fill=(15, 23, 42))
        board.paste(tile, (idx * size, 0))
    return board


def render_seam_closeup(
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    pair: Tuple[str, str],
    *,
    view: Optional[Tuple[float, float]] = None,
    size: int = 336,
    header: Optional[str] = None,
) -> Image.Image:
    """Zoomed shaded close-up of a specific fragment pair (i, j) in anchor-free local framing."""
    a_id, b_id = pair
    T_inv = _inv_se3(poses[a_id])
    lpts, lnrm = {}, {}
    for k in (a_id, b_id):
        Tk = T_inv @ poses[k]
        lpts[k] = analyses[k].surface_pts[::2] @ Tk[:3, :3].T + Tk[:3, 3]
        lnrm[k] = analyses[k].surface_normals[::2] @ Tk[:3, :3].T

    all_p = np.vstack([lpts[a_id], lpts[b_id]])
    origin = 0.5 * (all_p.min(axis=0) + all_p.max(axis=0))
    radius = max(float(np.linalg.norm(all_p - origin, axis=1).max()), 1e-8)

    if view is None:
        # Look roughly perpendicular to the vector joining centroids so the seam line faces camera
        sep = _unit(lpts[b_id].mean(axis=0) - lpts[a_id].mean(axis=0))
        az = float(np.degrees(np.arctan2(sep[1], sep[0])) + 90.0) % 360.0
        el = 22.0
        view = (az, el)

    tile = render_shaded_view(lpts, lnrm, az=view[0], el=view[1], origin=origin, radius=radius, size=size)
    lbl = header if header is not None else f"SEAM ZOOM ({a_id}, {b_id})"
    return _draw_header(tile, lbl)


def render_semantic_conflict_view(
    conflict_map: ConflictMap,
    *,
    focus_frags: Optional[Sequence[str]] = None,
    az: float = 55.0,
    el: float = 24.0,
    origin: Optional[np.ndarray] = None,
    radius: Optional[float] = None,
    size: int = 336,
    header: str = "CONFLICT: GREEN=SEALED AMBER=GAP RED=PEN",
) -> Image.Image:
    """Render 4-channel high-contrast semantic conflict view.

    Intrusion points receive a slight z-order priority boost so interior/wall penetrations
    punch through muted gray intact walls instead of being occluded.
    """
    keys = sorted(conflict_map.point_coords.keys(), key=int)
    if focus_frags is not None:
        focus_set = set(focus_frags)
        keys = [k for k in keys if k in focus_set]
    xs = [conflict_map.point_coords[k] for k in keys if len(conflict_map.point_coords[k]) > 0]
    if not xs:
        return _draw_header(Image.new("RGB", (size, size), (248, 248, 248)), header)

    x = np.vstack(xs)
    n = np.vstack([conflict_map.point_normals[k] for k in keys if len(conflict_map.point_coords[k]) > 0])
    lbl = np.concatenate([conflict_map.point_labels[k] for k in keys if len(conflict_map.point_coords[k]) > 0])

    if origin is None:
        origin = 0.5 * (x.min(axis=0) + x.max(axis=0))
    if radius is None:
        radius = max(float(np.linalg.norm(x - origin, axis=1).max()), 1e-8)

    u, v, w = _camera_basis(az, el)
    proj = (x - origin) @ np.vstack([u, v, w]).T
    xy = np.rint((0.5 + 0.45 * proj[:, :2] / radius) * size).astype(int)

    rgb = SEMANTIC_RGB[lbl].astype(np.float32)
    shade = 0.58 + 0.42 * np.abs(n @ w)
    # Keep vivid saturation for amber/crimson conflict channels
    shade = np.where(lbl >= SemanticChannel.UNSEALED_FRACTURE, 0.80 + 0.20 * np.abs(n @ w), shade)
    rgb = np.clip(rgb * shade[:, None], 0, 255).astype(np.uint8)

    # Painter's algorithm with z-priority boost for UNSEALED (+0.08*R) and INTRUSION (+0.20*R)
    z_order = proj[:, 2].copy()
    z_order += np.where(lbl == SemanticChannel.UNSEALED_FRACTURE, 0.08 * radius, 0.0)
    z_order += np.where(lbl == SemanticChannel.INTRUSION, 0.22 * radius, 0.0)

    im = np.full((size, size, 3), 246, dtype=np.uint8)
    ids = np.argsort(z_order)
    valid = (xy[ids, 0] > 1) & (xy[ids, 0] < size - 2) & (xy[ids, 1] > 21) & (xy[ids, 1] < size - 2)
    ids = ids[valid]
    px, py = xy[ids, 0], xy[ids, 1]
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (0, 0)):
        im[py + dy, px + dx] = rgb[ids]

    # Slightly thicker splat for intrusion points so they are unmistakably visible to 8B VLM
    pen_ids = ids[lbl[ids] == SemanticChannel.INTRUSION]
    if len(pen_ids) > 0:
        ppx, ppy = xy[pen_ids, 0], xy[pen_ids, 1]
        for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            ok = (ppx + dx >= 0) & (ppx + dx < size) & (ppy + dy >= 20) & (ppy + dy < size)
            im[ppy[ok] + dy, ppx[ok] + dx] = rgb[pen_ids[ok]]

    return _draw_header(Image.fromarray(im), header)


def render_cross_section_slice(
    meshes: Dict[str, trimesh.Trimesh],
    analyses: Dict[str, FragmentAnalysis],
    poses: Dict[str, np.ndarray],
    conflict_map: ConflictMap,
    pair: Tuple[str, str],
    *,
    plane_mode: str = "normal",
    tau: Optional[float] = None,
    size: int = 336,
    header: Optional[str] = None,
) -> Image.Image:
    """Render an exact orthogonal 2D cross-section slice through seam (i, j).

    Primary path: exact trimesh.intersections.mesh_plane on transformed raw meshes,
    producing razor-sharp 2D wall thickness polylines per fragment.
    Fallback path: thin-slab point-cloud projection if a mesh is degenerate/non-intersecting.
    Overlays crimson markers for detected penetrations and amber markers for unsealed gaps.
    """
    a_id, b_id = pair
    keys = sorted(analyses.keys(), key=int)
    scale = float(np.median([a.extent for a in analyses.values()])) + 1e-9
    if tau is None:
        tau = max(scale / 38.0, 1e-4)

    # Locate seam midpoint & slice plane normal from conflict_map or centroids
    c_mid = None
    sep = None
    slice_n = None
    for sc in conflict_map.seam_conflicts:
        if sc["pair"] == pair or sc["pair"] == (b_id, a_id):
            c_mid = np.asarray(sc["contact_center"], dtype=np.float64)
            sep = _unit(np.asarray(sc["sep_axis"], dtype=np.float64))
            slice_n = _unit(np.asarray(sc["slice_normal"], dtype=np.float64))
            break

    if c_mid is None:
        ca = poses[a_id][:3, :3] @ analyses[a_id].surface_pts.mean(axis=0) + poses[a_id][:3, 3]
        cb = poses[b_id][:3, :3] @ analyses[b_id].surface_pts.mean(axis=0) + poses[b_id][:3, 3]
        c_mid = 0.5 * (ca + cb)
        sep = _unit(cb - ca)
        aux = np.array([0.0, 0.0, 1.0]) if abs(sep[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
        slice_n = _unit(np.cross(sep, aux))

    if plane_mode == "orthogonal":
        # Second orthogonal cross-section plane perpendicular to the first, still cutting across the seam
        slice_n = _unit(np.cross(sep, slice_n))

    B = _plane_basis(slice_n, ref_vec=sep)  # rows: [u, v, slice_n]

    # Select fragments near the seam so the slice focuses cleanly on the local wall neighborhood
    local_r = 0.90 * (analyses[a_id].extent + analyses[b_id].extent) + 6.0 * tau
    active_keys = [a_id, b_id]
    for k in keys:
        if k in active_keys:
            continue
        ck = poses[k][:3, :3] @ analyses[k].surface_pts.mean(axis=0) + poses[k][:3, 3]
        if float(np.linalg.norm(ck - c_mid)) <= local_r:
            active_keys.append(k)

    # 1. Exact mesh_plane intersection per fragment
    segs_2d: Dict[str, np.ndarray] = {}
    fallback_pts_2d: Dict[str, np.ndarray] = {}
    all_2d_coords: List[np.ndarray] = []

    for k in active_keys:
        mesh_raw = meshes.get(k)
        got_exact = False
        if mesh_raw is not None and len(mesh_raw.faces) > 0:
            try:
                R, t = poses[k][:3, :3], poses[k][:3, 3]
                v_tf = np.asarray(mesh_raw.vertices, dtype=np.float64) @ R.T + t
                m_tf = trimesh.Trimesh(vertices=v_tf, faces=mesh_raw.faces, process=False)
                lines_3d = trimesh.intersections.mesh_plane(
                    m_tf, plane_normal=slice_n, plane_origin=c_mid
                )
                if lines_3d is not None and len(lines_3d) > 0:
                    # lines_3d shape: (M, 2, 3) -> project to (M, 2, 2)
                    p0 = ((lines_3d[:, 0, :] - c_mid) @ B[:2].T)
                    p1 = ((lines_3d[:, 1, :] - c_mid) @ B[:2].T)
                    segs = np.stack([p0, p1], axis=1)
                    segs_2d[k] = segs
                    all_2d_coords.append(segs.reshape(-1, 2))
                    got_exact = True
            except Exception:
                got_exact = False

        if not got_exact:
            # Thin-slab point-cloud fallback
            pts_w = conflict_map.point_coords.get(k)
            if pts_w is not None and len(pts_w) > 0:
                rel = pts_w - c_mid
                dist_pl = np.abs(rel @ slice_n)
                slab = dist_pl <= 3.0 * tau
                if np.any(slab):
                    q2 = rel[slab] @ B[:2].T
                    fallback_pts_2d[k] = q2
                    all_2d_coords.append(q2)

    # Collect intrusion and unsealed markers within the slice slab
    slab_pen_2d: List[np.ndarray] = []
    slab_gap_2d: List[np.ndarray] = []
    for k in active_keys:
        pts_w = conflict_map.point_coords.get(k)
        lbl_w = conflict_map.point_labels.get(k)
        if pts_w is None or lbl_w is None or len(pts_w) == 0:
            continue
        rel = pts_w - c_mid
        in_slab = np.abs(rel @ slice_n) <= 3.5 * tau
        pen_m = in_slab & (lbl_w == SemanticChannel.INTRUSION)
        gap_m = in_slab & (lbl_w == SemanticChannel.UNSEALED_FRACTURE)
        if np.any(pen_m):
            slab_pen_2d.append(rel[pen_m] @ B[:2].T)
        if np.any(gap_m):
            slab_gap_2d.append(rel[gap_m] @ B[:2].T)

    lbl_hdr = header if header is not None else f"SLICE-{plane_mode[:4].upper()} ({a_id},{b_id}) | RED=PEN"
    im = Image.new("RGB", (size, size), (250, 250, 252))
    draw = ImageDraw.Draw(im)

    if not all_2d_coords:
        draw.text((size // 4, size // 2), "Empty slice plane", fill=(100, 116, 139))
        return _draw_header(im, lbl_hdr)

    pts_all = np.vstack(all_2d_coords)
    c2 = 0.5 * (pts_all.min(axis=0) + pts_all.max(axis=0))
    span = max(float(np.max(pts_all.max(axis=0) - pts_all.min(axis=0))), 1e-6)
    usable = size - 44

    def to_px(xy2: np.ndarray) -> Tuple[int, int]:
        u_px = int(np.rint(22 + (xy2[0] - c2[0]) / span * usable * 0.88 + usable * 0.5))
        v_px = int(np.rint(32 + (c2[1] - xy2[1]) / span * usable * 0.88 + usable * 0.5))
        return u_px, v_px

    # Subtle technical grid background for visual thickness/alignment reference
    grid_col = (232, 236, 242)
    for g in range(32, size, max(24, size // 10)):
        draw.line([(0, g), (size, g)], fill=grid_col, width=1)
        draw.line([(g, 20), (g, size)], fill=grid_col, width=1)

    # Draw exact 2D mesh-plane wall contours (thick for target pair, thinner for neighbors)
    for k in active_keys:
        col = tuple(int(v) for v in PALETTE_20[(int(k) - 1) % len(PALETTE_20)])
        is_target = k in (a_id, b_id)
        lw = 3 if is_target else 2
        if k in segs_2d:
            for seg in segs_2d[k]:
                p0 = to_px(seg[0])
                p1 = to_px(seg[1])
                draw.line([p0, p1], fill=col, width=lw)
        elif k in fallback_pts_2d:
            r_pt = 2 if is_target else 1
            for pt in fallback_pts_2d[k]:
                px, py = to_px(pt)
                draw.ellipse([px - r_pt, py - r_pt, px + r_pt, py + r_pt], fill=col)

    # Overlay unsealed gaps (amber dots) and penetrations (hollow crimson rings, subsampled so wall contours stay crisp)
    if slab_gap_2d:
        for pt in np.vstack(slab_gap_2d)[::3]:
            px, py = to_px(pt)
            if 20 <= py < size:
                draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(245, 158, 11))
    if slab_pen_2d:
        pen_arr = np.vstack(slab_pen_2d)
        step_p = max(1, len(pen_arr) // 60)
        for pt in pen_arr[::step_p]:
            px, py = to_px(pt)
            if 20 <= py < size:
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], outline=(239, 35, 60), width=2)

    # Draw fragment legend badges at bottom-left
    lx = 6
    for k in (a_id, b_id):
        col = tuple(int(v) for v in PALETTE_20[(int(k) - 1) % len(PALETTE_20)])
        draw.rectangle([lx, size - 18, lx + 34, size - 4], fill=col)
        draw.text((lx + 4, size - 17), f"#{k}", fill=(255, 255, 255))
        lx += 38

    return _draw_header(im, lbl_hdr)


def render_diagnostic_board(
    state: RelicWorldState,
    *,
    focus_pair: Optional[Tuple[str, str]] = None,
    slice_mode: str = "normal",
    tile_size: int = 336,
) -> Image.Image:
    """Render a 2x2 multi-modal diagnostic board of the current incumbent state.

    Layout:
      Top-Left:     Global Shaded View (with fragment IDs)
      Top-Right:    Active Seam Close-Up on focus_pair
      Bottom-Left:  Semantic Conflict Highlight View (global/local)
      Bottom-Right: Exact Orthogonal Cross-Section Slice through focus_pair
    """
    inc = state.incumbent
    if focus_pair is None:
        if state.diagnostic.worst_pairs:
            focus_pair = state.diagnostic.worst_pairs[0]
        else:
            ks = sorted(state.analyses.keys(), key=int)
            focus_pair = (ks[0], ks[1])

    pts_g, nrm_g = transform_scene(state.analyses, inc.poses, stride=2)
    all_p = np.vstack([p for p in pts_g.values() if len(p) > 0])
    origin = 0.5 * (all_p.min(axis=0) + all_p.max(axis=0))
    radius = max(float(np.linalg.norm(all_p - origin, axis=1).max()), 1e-8)

    tl = render_shaded_view(pts_g, nrm_g, az=60.0, el=24.0, origin=origin, radius=radius, size=tile_size)
    tl = _draw_header(tl, f"GLOBAL #{inc.cand_id} ({inc.method}) U={inc.physics['utility']:.2f}")

    tr = render_seam_closeup(state.analyses, inc.poses, focus_pair, size=tile_size)

    bl = render_semantic_conflict_view(
        state.conflict_map, az=60.0, el=24.0, origin=origin, radius=radius, size=tile_size
    )

    br = render_cross_section_slice(
        state.meshes, state.analyses, inc.poses, state.conflict_map, focus_pair,
        plane_mode=slice_mode, tau=state.tau, size=tile_size,
    )

    board = Image.new("RGB", (tile_size * 2, tile_size * 2), "white")
    board.paste(tl, (0, 0))
    board.paste(tr, (tile_size, 0))
    board.paste(bl, (0, tile_size))
    board.paste(br, (tile_size, tile_size))
    return board


def render_branch_comparison_board(
    state: RelicWorldState,
    cand_top: CandidateHypothesis,
    cand_bot: CandidateHypothesis,
    *,
    focus_pair: Tuple[str, str],
    tile_size: int = 240,
    seed: int = 42,
) -> Image.Image:
    """Render 2-row (A vs B) x 5-col RelicWorld comparison board.

    Strict superset of multi-view global silhouette cues + spatial diagnostics:
      Col 0: Global Top Shaded View (az=0, el=82, shared camera)
      Col 1: Global Front-Iso Shaded View (az=65, el=24, shared camera)
      Col 2: Active Discriminative Seam Close-Up on focus_pair (shared camera)
      Col 3: Semantic Conflict Highlight View (GREEN=sealed, AMBER=gap, RED=penetration)
      Col 4: Exact Orthogonal Cross-Section Slice through focus_pair
    """
    sa_p, sa_n = transform_scene(state.analyses, cand_top.poses, stride=2)
    sb_p, sb_n = transform_scene(state.analyses, cand_bot.poses, stride=2)

    all_g = np.vstack([p for s in (sa_p, sb_p) for p in s.values() if len(p) > 0])
    g_origin = 0.5 * (all_g.min(axis=0) + all_g.max(axis=0))
    g_radius = max(float(np.linalg.norm(all_g - g_origin, axis=1).max()), 1e-8)

    lpts, lnrm, seam_views = select_discriminative_views(
        state.analyses, cand_top.poses, cand_bot.poses, focus_pair, mode="active", seed=seed
    )
    best_view = seam_views[0]
    all_l = np.vstack([p for s in lpts for p in s.values() if len(p) > 0])
    l_origin = 0.5 * (all_l.min(axis=0) + all_l.max(axis=0))
    l_radius = max(float(np.linalg.norm(all_l - l_origin, axis=1).max()), 1e-8)

    cm_top = compute_conflict_map(state.analyses, cand_top.poses, cand_top.physics, tau=state.tau, stride=2)
    cm_bot = compute_conflict_map(state.analyses, cand_bot.poses, cand_bot.physics, tau=state.tau, stride=2)

    pad_l = 36
    im = Image.new("RGB", (pad_l + tile_size * 5, tile_size * 2), "white")
    draw = ImageDraw.Draw(im)

    rows = [
        ("A", cand_top, sa_p, sa_n, lpts[0], lnrm[0], cm_top),
        ("B", cand_bot, sb_p, sb_n, lpts[1], lnrm[1], cm_bot),
    ]
    for r_idx, (lbl, cand, gp, gn, lp, ln, cm) in enumerate(rows):
        y0 = r_idx * tile_size
        draw.text((10, y0 + tile_size // 2 - 10), lbl, fill=(20, 44, 77))

        c0 = render_shaded_view(gp, gn, az=0.0, el=82.0, origin=g_origin, radius=g_radius, size=tile_size)
        c0 = _draw_header(c0, f"{lbl}: TOP")

        c1 = render_shaded_view(gp, gn, az=65.0, el=24.0, origin=g_origin, radius=g_radius, size=tile_size)
        c1 = _draw_header(c1, f"{lbl}: ISO")

        c2 = render_shaded_view(lp, ln, az=best_view[0], el=best_view[1], origin=l_origin, radius=l_radius, size=tile_size)
        c2 = _draw_header(c2, f"{lbl}: SEAM ({focus_pair[0]},{focus_pair[1]})")

        c3 = render_semantic_conflict_view(
            cm, az=65.0, el=24.0, origin=g_origin, radius=g_radius, size=tile_size,
            header=f"{lbl}: CONFLICT",
        )

        c4 = render_cross_section_slice(
            state.meshes, state.analyses, cand.poses, cm, focus_pair,
            plane_mode="normal", tau=state.tau, size=tile_size,
            header=f"{lbl}: SLICE ({focus_pair[0]},{focus_pair[1]})",
        )

        im.paste(c0, (pad_l + 0 * tile_size, y0))
        im.paste(c1, (pad_l + 1 * tile_size, y0))
        im.paste(c2, (pad_l + 2 * tile_size, y0))
        im.paste(c3, (pad_l + 3 * tile_size, y0))
        im.paste(c4, (pad_l + 4 * tile_size, y0))

    return im
