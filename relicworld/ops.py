"""Composable Geometric Operation Library (relicworld/ops.py).

Does NOT rewrite any RelicGeometry solver. Instead, exposes 6 fine-grained composable operations that
wrap and compose our existing RelicGeometry geometric primitives (fracture_patches, solver_families,
orthogonal_solvers, scalable_graph) so the 8B decision agent can inspect, compose, repair,
and regenerate assemblies on demand:

  1. op_estimate_axis:         Estimate & check rotational symmetry axis on target fragments
  2. op_match_fracture_pair:   Targeted fracture matching (planar/partial/ribbon/3d) on pair (i,j)
  3. op_replace_adjacency:     Down-weight bad edge on (i,j) & propagate via assemble_pose_graph
  4. op_local_icp_align:       Local opposing-normal fracture ICP + joint refinement on frag k
  5. op_rearrange_subassembly: Subassembly rearrangement (flip_180 / axial_ring / coplanar_jigsaw)
  6. op_regenerate_assembly:   Regenerate fresh global hypotheses from scratch when pool fails
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from geometry.active_perception import evaluate_global_layout_physics
from geometry.fracture_patches import FragmentAnalysis, _unit
from geometry.orthogonal_solvers import (
    _best_azimuth_shifts,
    _cylindrical_map,
    _estimate_shard_axis_candidates,
    propose_anchor_axial_ring_edges,
    propose_coplanar_jigsaw_edges,
)
from geometry.scalable_graph import (
    PairEdge,
    _inv_se3,
    _pose_delta,
    assemble_pose_graph,
    deduplicate_edges,
    refine_assembly_joint,
    score_pair_transform,
)
from geometry.solver_families import (
    _local_fracture_icp,
    _plane_basis,
    merge_edge_maps,
    propose_fracture_3d_edges,
    propose_partial_planar_edges,
    propose_planar_se2_edges,
    propose_ribbon_seam_edges,
)
from .state import (
    RelicWorldState,
    CandidateHypothesis,
    copy_poses,
    max_layout_rot_diff_deg,
)


def ordered_pair(u: str, v: str) -> Tuple[str, str]:
    return (u, v) if int(u) < int(v) else (v, u)


def shallow_copy_edge_map(edge_map: Dict[Tuple[str, str], List[PairEdge]]) -> Dict[Tuple[str, str], List[PairEdge]]:
    out: Dict[Tuple[str, str], List[PairEdge]] = {}
    for pair, elist in edge_map.items():
        out[pair] = [
            PairEdge(
                e.src, e.dst, e.T.copy(), float(e.score),
                float(e.frac_support), float(e.intact_cont), float(e.intrusion),
                source=e.source, cycle_boost=0.0,
            )
            for e in elist
        ]
    return out


def get_working_edge_map(state: RelicWorldState) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Return mutable working edge graph (initialized from RelicGeometry unified_fracture edge_cache)."""
    if "working" not in state.edge_cache:
        base = state.edge_cache.get("unified_fracture", {})
        state.edge_cache["working"] = shallow_copy_edge_map(base)
    return state.edge_cache["working"]


def register_novel_candidates(
    state: RelicWorldState,
    raw_cands: List[Dict],
    *,
    source_action: str,
    parent_id: Optional[int],
    min_rot_deg: float = 8.0,
    min_shift: float = 0.04,
) -> List[CandidateHypothesis]:
    """Evaluate global physics on newly generated layouts and append distinct out-of-pool hypotheses."""
    added: List[CandidateHypothesis] = []
    for c in raw_cands:
        poses = copy_poses(c["poses"])
        is_dup = False
        for existing in state.pool:
            ang, sh = max_layout_rot_diff_deg(state.analyses, poses, existing.poses, state.anchor, state.scale)
            if ang < min_rot_deg and sh < min_shift:
                is_dup = True
                break
        if is_dup:
            continue
        phys = evaluate_global_layout_physics(state.analyses, poses, trees=state.trees)
        cand = CandidateHypothesis(
            cand_id=len(state.pool),
            poses=poses,
            physics=phys,
            method=str(c.get("method", source_action)),
            source_action=source_action,
            parent_id=parent_id,
            is_out_of_pool=True,
            vlm_score=0.0,
            raw_score=float(c.get("raw_score", phys["utility"])),
        )
        state.pool.append(cand)
        added.append(cand)
    return added


# =============================================================================
# Op 1: ESTIMATE_AXIS (Wraps fracture_patches.FragmentAnalysis.axis_fit)
# =============================================================================
def op_estimate_axis(state: RelicWorldState, frags: Optional[Sequence[str]] = None) -> Dict:
    """Inspect rotational axis fits on target fragments to guide downstream axial composition."""
    keys = list(frags) if frags else sorted(state.analyses.keys(), key=int)
    valid = []
    for k in keys:
        a = state.analyses.get(k)
        if a is not None and a.axis_fit is not None and a.axis_fit["residual"] < 0.085:
            valid.append((k, float(a.axis_fit["residual"]), float(a.axis_fit.get("drift_deg", 0.0))))
    valid.sort(key=lambda x: x[1])
    ratio = len(valid) / max(1, len(keys))
    med_res = float(np.median([x[1] for x in valid])) if valid else 1.0
    recommended = "axial_ring" if (ratio >= 0.25 and med_res < 0.075) else "non_axial"
    report = {
        "valid_frags": [x[0] for x in valid[:5]],
        "valid_ratio": float(ratio),
        "median_residual": med_res,
        "recommended": recommended,
    }
    state.edge_cache["axis_report"] = report
    return report


# =============================================================================
# Op 2: MATCH_FRACTURE_PAIR (Wraps solver_families targeted pairwise matchers)
# =============================================================================
def op_match_fracture_pair(
    state: RelicWorldState,
    pair: Tuple[str, str],
    *,
    matcher: str = "all",   # 'planar' | 'partial' | 'ribbon' | '3d' | 'all'
) -> Dict:
    """Run targeted fracture matchers on pair (i, j) and inject discovered edges into working graph."""
    u, v = ordered_pair(pair[0], pair[1])
    t_set = {(u, v)}
    seed = 42 + state.step_count * 13

    fns = []
    if matcher in ("planar", "all"):
        fns.append(("planar_se2", propose_planar_se2_edges))
    if matcher in ("partial", "all"):
        fns.append(("partial_planar", propose_partial_planar_edges))
    if matcher in ("ribbon", "all"):
        fns.append(("ribbon_seam", propose_ribbon_seam_edges))
    if matcher in ("3d", "all"):
        fns.append(("fracture_3d", propose_fracture_3d_edges))

    discovered: List[PairEdge] = []
    for _, fn in fns:
        try:
            em = fn(state.analyses, keep_per_pair=5, target_pairs=t_set, seed=seed)
            discovered.extend(em.get((u, v), []))
        except Exception:
            continue

    work_em = get_working_edge_map(state)
    cv = state.analyses[v].surface_pts.mean(axis=0)
    combined = list(work_em.get((u, v), [])) + discovered
    if combined:
        work_em[(u, v)] = deduplicate_edges(combined, cv, state.scale, keep=10)

    best_sc = float(work_em[(u, v)][0].score) if work_em.get((u, v)) else -1.0
    return {
        "pair": (u, v),
        "matcher": matcher,
        "n_discovered": len(discovered),
        "n_total_edges": len(work_em.get((u, v), [])),
        "best_edge_score": best_sc,
    }


# =============================================================================
# Op 3: REPLACE_ADJACENCY (Down-weight bad edge + propagate via assemble_pose_graph)
# =============================================================================
def op_replace_adjacency(
    state: RelicWorldState,
    pair: Tuple[str, str],
    *,
    alt_rank: int = 1,
) -> List[CandidateHypothesis]:
    """Replace the current relative pose on pair (i, j) using alternative edges in working graph
    and propagate downstream poses coherently via assemble_pose_graph.
    """
    u, v = ordered_pair(pair[0], pair[1])
    work_em = shallow_copy_edge_map(get_working_edge_map(state))
    inc_poses = state.incumbent.poses
    T_cur = _inv_se3(inc_poses[u]) @ inc_poses[v]
    cv = state.analyses[v].surface_pts.mean(axis=0)

    elist = work_em.get((u, v), [])
    alts = []
    kept = []
    for e in elist:
        ang, sh = _pose_delta(e.T, T_cur, cv, state.scale)
        if ang < 18.0 and sh < 0.08:
            e.score = float(e.score * 0.25 - 1.4)
            kept.append(e)
        else:
            alts.append(e)

    # If too few alternatives exist, automatically compose MATCH_FRACTURE_PAIR on (u, v)
    if len(alts) < max(1, alt_rank):
        op_match_fracture_pair(state, (u, v), matcher="all")
        for e in get_working_edge_map(state).get((u, v), []):
            ang, sh = _pose_delta(e.T, T_cur, cv, state.scale)
            if ang >= 14.0 or sh >= 0.05:
                alts.append(PairEdge(e.src, e.dst, e.T.copy(), float(e.score), e.frac_support, e.intact_cont, e.intrusion, e.source))

    alts.sort(key=lambda e: -e.score)
    for idx, e in enumerate(alts):
        boost = 1.10 if (idx == alt_rank - 1) else 0.45
        e.score = float(e.score + boost)
        kept.append(e)

    if kept:
        work_em[(u, v)] = deduplicate_edges(kept, cv, state.scale, keep=8)

    cands = assemble_pose_graph(
        state.analyses,
        work_em,
        anchor=state.anchor,
        beam_width=6,
        keep=4,
        refine_steps=3,
        method_name=f"replace_adj_{u}_{v}",
    )
    return register_novel_candidates(
        state, cands, source_action=f"REPLACE_ADJACENCY({u},{v},rank={alt_rank})", parent_id=state.incumbent_id
    )


# =============================================================================
# Op 4: LOCAL_ICP_ALIGN (Wraps _local_fracture_icp + refine_assembly_joint)
# =============================================================================
def op_local_icp_align(state: RelicWorldState, frag_id: str) -> List[CandidateHypothesis]:
    """Tighten frag_id against all neighboring fragments via opposing-normal fracture ICP + joint polish."""
    if frag_id not in state.analyses:
        return []
    inc_poses = copy_poses(state.incumbent.poses)
    keys = sorted(state.analyses.keys(), key=int)
    other_pts, other_nrm = [], []
    for k in keys:
        if k == frag_id:
            continue
        R, t = inc_poses[k][:3, :3], inc_poses[k][:3, 3]
        other_pts.append(state.analyses[k].fracture_pts[::2] @ R.T + t)
        other_nrm.append(state.analyses[k].fracture_normals[::2] @ R.T)
    if not other_pts:
        return []

    dst_p = np.vstack(other_pts)
    dst_n = np.vstack(other_nrm)
    dst_tree = cKDTree(dst_p)
    ak = state.analyses[frag_id]

    T_pol = _local_fracture_icp(
        ak.fracture_pts[::2], ak.fracture_normals[::2],
        dst_p, dst_n, dst_tree,
        inc_poses[frag_id], state.tau, steps=8,
    )
    inc_poses[frag_id] = T_pol
    polished = refine_assembly_joint(state.analyses, inc_poses, state.anchor, state.tau, steps=4)
    return register_novel_candidates(
        state,
        [{"poses": polished, "method": f"local_icp_{frag_id}", "raw_score": 0.0}],
        source_action=f"LOCAL_ICP_ALIGN({frag_id})",
        parent_id=state.incumbent_id,
        min_rot_deg=2.5,
        min_shift=0.015,
    )


# =============================================================================
# Multi-Anchor Axial Ring Helper (Wraps orthogonal_solvers.propose_anchor_axial_ring_edges)
# =============================================================================
def _propose_multi_anchor_axial_edges(
    analyses: Dict[str, FragmentAnalysis],
    trees: Dict[str, Tuple[cKDTree, cKDTree, cKDTree]],
    tau: float,
    scale: float,
    *,
    keep_per_pair: int = 6,
    seed: int = 42,
) -> Dict[Tuple[str, str], List[PairEdge]]:
    """Invoke existing anchor_axial_ring plus secondary axial anchors (top-3 axis_holders)."""
    base_ax = propose_anchor_axial_ring_edges(analyses, keep_per_pair=keep_per_pair, seed=seed)
    keys = sorted(analyses.keys(), key=int)
    axis_holders = [
        (a.axis_fit["residual"] / (np.sqrt(a.area) + 1e-6), k)
        for k, a in analyses.items()
        if a.axis_fit is not None and a.axis_fit["residual"] < 0.088
    ]
    axis_holders.sort()
    if len(axis_holders) <= 1:
        return base_ax

    top_patches = {}
    for k in keys:
        ps = [p for p in analyses[k].patches if p.fracture_likelihood >= 0.38]
        ps.sort(key=lambda p: -(p.fracture_likelihood * np.sqrt(p.area)))
        top_patches[k] = ps[:8]

    extra: Dict[Tuple[str, str], List[PairEdge]] = {}
    for _, ref_k in axis_holders[1:3]:
        ref_ax = analyses[ref_k].axis_fit["axis"]
        ref_pt = analyses[ref_k].axis_fit["point"]
        B_ref = _plane_basis(ref_ax)
        ai = analyses[ref_k]
        qi_s = (ai.intact_pts[::3] - ref_pt) @ B_ref.T
        zi_min, zi_max = float(qi_s[:, 2].min()), float(qi_s[:, 2].max())
        z_span = max(zi_max - zi_min, 0.25 * scale)
        occ_i = _cylindrical_map(qi_s, zi_min - 0.3 * z_span, 1.6 * z_span)

        pi_ax = []
        for pA in top_patches[ref_k]:
            ca = B_ref @ (pA.centroid - ref_pt)
            na = B_ref @ pA.normal
            pi_ax.append((pA, ca, na, float(np.arctan2(ca[1], ca[0])), float(np.hypot(ca[0], ca[1]))))

        for other_k in keys:
            if other_k == ref_k:
                continue
            pair = ordered_pair(ref_k, other_k)
            if base_ax.get(pair) and base_ax[pair][0].score >= 4.2:
                continue
            aj = analyses[other_k]
            fi_tree, si_tree, ii_tree = trees[ref_k]
            cand_axes_j = _estimate_shard_axis_candidates(aj, ref_ax, ref_pt)
            j_has_ax = aj.axis_fit is not None and aj.axis_fit["residual"] < 0.088

            raw_edges: List[PairEdge] = []
            for ax_j_raw, pt_j in cand_axes_j[:2]:
                for sign in (1.0, -1.0):
                    B_j = _plane_basis(ax_j_raw * sign)
                    qj_s = (aj.intact_pts[::3] - pt_j) @ B_j.T
                    zi_med, zj_med = float(np.median(qi_s[:, 2])), float(np.median(qj_s[:, 2]))
                    cand_Ts: List[np.ndarray] = []

                    for pB in top_patches[other_k][:6]:
                        cb = B_j @ (pB.centroid - pt_j)
                        nb = B_j @ pB.normal
                        phi_b = float(np.arctan2(cb[1], cb[0]))
                        for pA, ca, na, phi_a, _ in pi_ax:
                            if abs(na[2] + nb[2]) > 0.70:
                                continue
                            dphi = phi_a - phi_b
                            cp, sp = np.cos(dphi), np.sin(dphi)
                            Rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
                            R = B_ref.T @ Rz @ B_j
                            t = pA.centroid - R @ pB.centroid
                            T = np.eye(4, dtype=np.float64)
                            T[:3, :3], T[:3, 3] = R, t
                            cand_Ts.append(T)

                    if j_has_ax:
                        for dz in (zi_med - zj_med, zi_max - float(qj_s[:, 2].min()), zi_min - float(qj_s[:, 2].max())):
                            qj_shift = qj_s.copy()
                            qj_shift[:, 2] += dz
                            occ_j = _cylindrical_map(qj_shift, zi_min - 0.3 * z_span, 1.6 * z_span)
                            for dphi in _best_azimuth_shifts(occ_i, occ_j, top_k=2):
                                cp, sp = np.cos(dphi), np.sin(dphi)
                                Rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]])
                                R = B_ref.T @ Rz @ B_j
                                t = ref_pt + B_ref.T @ np.array([0.0, 0.0, dz]) - R @ pt_j
                                T = np.eye(4, dtype=np.float64)
                                T[:3, :3], T[:3, 3] = R, t
                                cand_Ts.append(T)

                    scored_loc = []
                    for T0 in cand_Ts:
                        q_f = aj.fracture_pts[::5] @ T0[:3, :3].T + T0[:3, 3]
                        d_f, _ = fi_tree.query(q_f, workers=1)
                        k_h = min(20, len(d_f))
                        scored_loc.append((float(np.mean(np.partition(d_f, k_h - 1)[:k_h])), T0))
                    scored_loc.sort(key=lambda x: x[0])

                    for _, T0 in scored_loc[:3]:
                        T_pol = _local_fracture_icp(
                            aj.fracture_pts[::3], aj.fracture_normals[::3],
                            ai.fracture_pts, ai.fracture_normals, fi_tree,
                            T0, tau, steps=5,
                        )
                        sc, fsup, icont, pen = score_pair_transform(
                            ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=tau
                        )
                        if fsup > 0.22 and pen < 0.32:
                            if pair[0] == ref_k:
                                raw_edges.append(PairEdge(ref_k, other_k, T_pol, sc, fsup, icont, pen, source="multi_axial_ring"))
                            else:
                                raw_edges.append(PairEdge(other_k, ref_k, _inv_se3(T_pol), sc, fsup, icont, pen, source="multi_axial_ring"))
            if raw_edges:
                extra.setdefault(pair, []).extend(raw_edges)

    return merge_edge_maps([base_ax, extra], analyses, keep_per_pair=keep_per_pair)


# =============================================================================
# Op 5: REARRANGE_SUBASSEMBLY (flip_180 | axial_ring | coplanar_jigsaw)
# =============================================================================
def op_rearrange_subassembly(
    state: RelicWorldState,
    frags: Sequence[str],
    *,
    strategy: str = "flip_180",   # 'flip_180' | 'axial_ring' | 'coplanar_jigsaw'
) -> List[CandidateHypothesis]:
    """Rearrange a problematic shard/subassembly and propagate via assemble_pose_graph."""
    keys = sorted(state.analyses.keys(), key=int)
    work_em = shallow_copy_edge_map(get_working_edge_map(state))

    if strategy == "flip_180":
        frag_id = str(frags[0]) if frags else (keys[1] if len(keys) > 1 else keys[0])
        if frag_id not in state.analyses or len(keys) < 2:
            return []
        inc_poses = state.incumbent.poses
        c_k = inc_poses[frag_id][:3, :3] @ state.analyses[frag_id].surface_pts.mean(axis=0) + inc_poses[frag_id][:3, 3]
        best_nb = min(
            (o for o in keys if o != frag_id),
            key=lambda o: float(np.linalg.norm(c_k - (inc_poses[o][:3, :3] @ state.analyses[o].surface_pts.mean(axis=0) + inc_poses[o][:3, 3]))),
        )
        u, v = ordered_pair(best_nb, frag_id)
        ai, aj = state.analyses[u], state.analyses[v]
        fi_tree, si_tree, ii_tree = state.trees[u]
        T_cur = _inv_se3(inc_poses[u]) @ inc_poses[v]
        cv = aj.surface_pts.mean(axis=0)

        ak = state.analyses[frag_id]
        flip_axes: List[np.ndarray] = []
        f_patches = sorted(ak.patches, key=lambda p: -(p.fracture_likelihood * np.sqrt(p.area)))
        if f_patches:
            flip_axes.append(_unit(f_patches[0].normal))
        if ak.axis_fit is not None:
            flip_axes.append(_unit(ak.axis_fit["axis"]))
        pts_c = ak.surface_pts - ak.surface_pts.mean(axis=0)
        _, evecs = np.linalg.eigh(np.cov(pts_c.T))
        flip_axes.extend([_unit(evecs[:, 2]), _unit(evecs[:, 0])])

        ck_local = ak.surface_pts.mean(axis=0)
        injected, direct_cands = [], []
        for ax in flip_axes:
            R_flip = Rotation.from_rotvec(np.pi * ax).as_matrix()
            T_fl = np.eye(4, dtype=np.float64)
            T_fl[:3, :3], T_fl[:3, 3] = R_flip, ck_local - R_flip @ ck_local
            p_try = copy_poses(inc_poses)
            p_try[frag_id] = p_try[frag_id] @ T_fl
            T_rel_init = _inv_se3(p_try[u]) @ p_try[v]
            T_pol = _local_fracture_icp(
                aj.fracture_pts[::3], aj.fracture_normals[::3],
                ai.fracture_pts, ai.fracture_normals, fi_tree,
                T_rel_init, state.tau, steps=6,
            )
            sc, fsup, icont, pen = score_pair_transform(
                ai, aj, T_pol, dst_frac_tree=fi_tree, dst_surf_tree=si_tree, dst_intact_tree=ii_tree, tau=state.tau
            )
            if pen < 0.35:
                injected.append(PairEdge(u, v, T_pol, sc + 1.2, fsup, icont, pen, source="flip_symmetric"))
                p_dir = copy_poses(inc_poses)
                p_dir[frag_id] = (p_dir[u] @ T_pol) if (v == frag_id) else (p_dir[v] @ _inv_se3(T_pol))
                p_dir = refine_assembly_joint(state.analyses, p_dir, state.anchor, state.tau, steps=3)
                direct_cands.append({"poses": p_dir, "method": f"flip_direct_{frag_id}", "raw_score": sc})

        updated = []
        for e in work_em.get((u, v), []):
            ang, sh = _pose_delta(e.T, T_cur, cv, state.scale)
            if ang < 18.0 and sh < 0.08:
                e.score = float(e.score * 0.25 - 1.5)
            updated.append(e)
        updated.extend(injected)
        if updated:
            work_em[(u, v)] = deduplicate_edges(updated, cv, state.scale, keep=8)

        prop_cands = assemble_pose_graph(
            state.analyses, work_em, anchor=state.anchor, beam_width=6, keep=4, refine_steps=3,
            method_name=f"flip_prop_{frag_id}",
        )
        return register_novel_candidates(
            state, prop_cands + direct_cands, source_action=f"REARRANGE_SUBASSEMBLY(flip_180,{frag_id})", parent_id=state.incumbent_id
        )

    if strategy == "axial_ring":
        if "anchor_axial_ring" not in state.edge_cache:
            state.edge_cache["anchor_axial_ring"] = _propose_multi_anchor_axial_edges(
                state.analyses, state.trees, state.tau, state.scale, keep_per_pair=6, seed=42 + state.step_count
            )
        ax_em = state.edge_cache["anchor_axial_ring"]
        if not ax_em:
            return []
        raw_cands = assemble_pose_graph(
            state.analyses, ax_em, anchor=state.anchor, beam_width=6, keep=4, refine_steps=3, method_name="anchor_axial_ring"
        )
        fused_em = merge_edge_maps([work_em, ax_em], state.analyses, keep_per_pair=8, min_frac_support=0.68)
        if fused_em:
            raw_cands.extend(assemble_pose_graph(
                state.analyses, fused_em, anchor=state.anchor, beam_width=6, keep=4, refine_steps=3, method_name="uf+anchor_axial_ring"
            ))
        return register_novel_candidates(
            state, raw_cands, source_action="REARRANGE_SUBASSEMBLY(axial_ring)", parent_id=state.incumbent_id
        )

    if strategy == "coplanar_jigsaw":
        if "coplanar_jigsaw" not in state.edge_cache:
            state.edge_cache["coplanar_jigsaw"] = propose_coplanar_jigsaw_edges(
                state.analyses, keep_per_pair=6, seed=42 + state.step_count
            )
        cj_em = state.edge_cache["coplanar_jigsaw"]
        if not cj_em:
            return []
        raw_cands = assemble_pose_graph(
            state.analyses, cj_em, anchor=state.anchor, beam_width=6, keep=4, refine_steps=3, method_name="coplanar_jigsaw"
        )
        clean_base = {p: [e for e in el if e.intrusion < 0.14] for p, el in work_em.items()}
        clean_base = {k: v for k, v in clean_base.items() if v}
        fused_em = merge_edge_maps([clean_base, cj_em], state.analyses, keep_per_pair=8, min_frac_support=0.65)
        if fused_em:
            raw_cands.extend(assemble_pose_graph(
                state.analyses, fused_em, anchor=state.anchor, beam_width=6, keep=4, refine_steps=3, method_name="uf+coplanar_jigsaw"
            ))
        return register_novel_candidates(
            state, raw_cands, source_action="REARRANGE_SUBASSEMBLY(coplanar_jigsaw)", parent_id=state.incumbent_id
        )

    raise ValueError(f"Unknown rearrange strategy: {strategy}")


# =============================================================================
# Op 6: REGENERATE_ASSEMBLY (Bridge-Augmented Global Regeneration)
# =============================================================================
def op_regenerate_assembly(
    state: RelicWorldState,
    *,
    target_frags: Optional[Sequence[str]] = None,
) -> List[CandidateHypothesis]:
    """When existing candidates fail, augment edge graph with targeted partial/ribbon/3D bridges
    and regenerate fresh global layouts via assemble_pose_graph.
    """
    keys = sorted(state.analyses.keys(), key=int)
    t_frags = list(target_frags) if target_frags else list(state.diagnostic.unsealed_frags[:4])
    if not t_frags:
        t_frags = keys[: min(4, len(keys))]
    t_pairs = {ordered_pair(u, v) for u in t_frags for v in keys if u != v}

    em_p = propose_partial_planar_edges(state.analyses, keep_per_pair=5, target_pairs=t_pairs, seed=42 + state.step_count)
    em_r = propose_ribbon_seam_edges(state.analyses, keep_per_pair=5, target_pairs=t_pairs, seed=42 + state.step_count)
    em_3 = propose_fracture_3d_edges(state.analyses, keep_per_pair=5, target_pairs=t_pairs, seed=42 + state.step_count)

    fused_em = merge_edge_maps([get_working_edge_map(state), em_p, em_r, em_3], state.analyses, keep_per_pair=8, min_frac_support=0.50)
    if not fused_em:
        return []
    state.edge_cache["working"] = fused_em

    cands = assemble_pose_graph(
        state.analyses, fused_em, anchor=state.anchor, beam_width=6, keep=4, refine_steps=3,
        method_name="regenerated_bridge",
    )
    return register_novel_candidates(
        state, cands, source_action=f"REGENERATE_ASSEMBLY({','.join(t_frags)})", parent_id=state.incumbent_id
    )


# =============================================================================
# Op 7 (P3.1): LOCKED_SUBASSEMBLY_REPAIR (Preserve sealed core, repair only free shards!)
# =============================================================================
def op_locked_subassembly_repair(
    state: RelicWorldState,
    *,
    locked_core: Optional[Sequence[str]] = None,
    strategy: str = "bridge",   # 'bridge' | 'axial_ring' | 'coplanar_jigsaw'
) -> List[CandidateHypothesis]:
    """Lock the high-confidence sealed core subassembly as rigid internal edges (score +25.0)
    so assemble_pose_graph NEVER shatters already-correct shards, and re-solve ONLY the
    free/unsealed/intrusion shards against the locked core.
    """
    from .state import identify_locked_sealed_core

    keys = sorted(state.analyses.keys(), key=int)
    core = list(locked_core) if locked_core else identify_locked_sealed_core(
        state.analyses, state.incumbent.physics, state.conflict_map, state.anchor
    )
    core_set = set(core)
    free_frags = [k for k in keys if k not in core_set]
    if len(core) < 2 or not free_frags:
        # Fallback to standard regeneration/rearrangement when no multi-part core exists
        if strategy in ("axial_ring", "coplanar_jigsaw"):
            return op_rearrange_subassembly(state, free_frags, strategy=strategy)
        return op_regenerate_assembly(state, target_frags=free_frags or keys[:4])

    inc_poses = state.incumbent.poses
    locked_em: Dict[Tuple[str, str], List[PairEdge]] = {}

    # 1. Freeze internal pairwise transforms inside locked_core with dominant rigid-lock weight
    for i_idx in range(len(core)):
        for j_idx in range(i_idx + 1, len(core)):
            u, v = ordered_pair(core[i_idx], core[j_idx])
            T_rel = _inv_se3(inc_poses[u]) @ inc_poses[v]
            locked_em[(u, v)] = [
                PairEdge(u, v, T_rel, score=28.0, frac_support=1.0, intact_cont=1.0, intrusion=0.0, source="locked_core")
            ]

    # 2. Generate fresh cross-edges ONLY for pairs touching free_frags (never polluting core!)
    free_pairs = {ordered_pair(f, other) for f in free_frags for other in keys if f != other}
    seed = 42 + state.step_count * 17
    extra_ems: List[Dict[Tuple[str, str], List[PairEdge]]] = []

    if strategy == "axial_ring":
        if "anchor_axial_ring" not in state.edge_cache:
            state.edge_cache["anchor_axial_ring"] = _propose_multi_anchor_axial_edges(
                state.analyses, state.trees, state.tau, state.scale, keep_per_pair=6, seed=seed
            )
        ax_em = {p: el for p, el in state.edge_cache["anchor_axial_ring"].items() if p in free_pairs}
        extra_ems.append(ax_em)
    elif strategy == "coplanar_jigsaw":
        if "coplanar_jigsaw" not in state.edge_cache:
            state.edge_cache["coplanar_jigsaw"] = propose_coplanar_jigsaw_edges(
                state.analyses, keep_per_pair=6, seed=seed
            )
        cj_em = {p: el for p, el in state.edge_cache["coplanar_jigsaw"].items() if p in free_pairs}
        extra_ems.append(cj_em)

    # Always add targeted partial + ribbon + 3D bridges on free_pairs for high attachment recall
    em_p = propose_partial_planar_edges(state.analyses, keep_per_pair=5, target_pairs=free_pairs, seed=seed)
    em_r = propose_ribbon_seam_edges(state.analyses, keep_per_pair=5, target_pairs=free_pairs, seed=seed)
    em_3 = propose_fracture_3d_edges(state.analyses, keep_per_pair=5, target_pairs=free_pairs, seed=seed)
    extra_ems.extend([em_p, em_r, em_3])

    # Keep clean (non-intruding) existing working edges on free_pairs as secondary support
    base_free = {
        p: [e for e in el if e.intrusion < 0.14]
        for p, el in get_working_edge_map(state).items()
        if p in free_pairs
    }
    base_free = {k: v for k, v in base_free.items() if v}
    extra_ems.append(base_free)

    merged_free = merge_edge_maps(extra_ems, state.analyses, keep_per_pair=8, min_frac_support=0.45)
    for p, el in merged_free.items():
        if p not in locked_em:
            locked_em[p] = el

    core_anchor = state.anchor if state.anchor in core_set else core[0]
    cands = assemble_pose_graph(
        state.analyses,
        locked_em,
        anchor=core_anchor,
        beam_width=6,
        keep=4,
        refine_steps=3,
        method_name=f"locked_core_{strategy}",
    )
    # Re-express poses in global state.anchor frame for evaluation consistency
    aligned_cands = []
    for c in cands:
        T_inv = _inv_se3(c["poses"][state.anchor])
        aligned_cands.append({**c, "poses": {k: T_inv @ T for k, T in c["poses"].items()}})

    return register_novel_candidates(
        state, aligned_cands, source_action=f"LOCKED_SUBASSEMBLY_REPAIR({strategy},core={len(core)})", parent_id=state.incumbent_id
    )


# =============================================================================
# Op 8 (P3.2): CHAINED_COMPOSE (Multi-Step Parameterized Operation Chains)
# =============================================================================
def op_chained_compose(
    state: RelicWorldState,
    *,
    chain_type: str = "axis_to_axial",  # 'axis_to_axial' | 'match_to_locked' | 'coplanar_locked'
) -> Tuple[List[CandidateHypothesis], Dict]:
    """Execute a genuine multi-step parameterized operation chain passing intermediate results
    through state.edge_cache.
    """
    trace: Dict = {"chain_type": chain_type, "stages": []}

    if chain_type == "axis_to_axial":
        ax_rep = op_estimate_axis(state)
        trace["stages"].append({"op": "ESTIMATE_AXIS", "result": ax_rep})
        if ax_rep["valid_ratio"] >= 0.20:
            added = op_locked_subassembly_repair(state, strategy="axial_ring")
            trace["stages"].append({"op": "LOCKED_SUBASSEMBLY_REPAIR(axial_ring)", "n_added": len(added)})
            return added, trace
        # If non-axial, automatically pivot chain to bridge-locked repair
        added = op_locked_subassembly_repair(state, strategy="bridge")
        trace["stages"].append({"op": "LOCKED_SUBASSEMBLY_REPAIR(bridge_fallback)", "n_added": len(added)})
        return added, trace

    if chain_type == "match_to_locked":
        pairs = list(state.diagnostic.worst_pairs[:2])
        for p in pairs:
            m_rep = op_match_fracture_pair(state, p, matcher="all")
            trace["stages"].append({"op": f"MATCH_FRACTURE_PAIR({p})", "discovered": m_rep["n_discovered"]})
        added = op_locked_subassembly_repair(state, strategy="bridge")
        trace["stages"].append({"op": "LOCKED_SUBASSEMBLY_REPAIR(bridge)", "n_added": len(added)})
        return added, trace

    if chain_type == "coplanar_locked":
        added = op_locked_subassembly_repair(state, strategy="coplanar_jigsaw")
        trace["stages"].append({"op": "LOCKED_SUBASSEMBLY_REPAIR(coplanar_jigsaw)", "n_added": len(added)})
        return added, trace

    raise ValueError(f"Unknown chain_type: {chain_type}")
