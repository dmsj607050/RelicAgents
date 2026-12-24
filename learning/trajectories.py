"""Full Multi-Step Decision Trajectory Miner for RelicWorld (Strictly official_train).

Mines 3 coupled decision-making supervision tasks per episode from official `train`
(Everyday and Artifact strictly separated; 0 overlap with official `val` AND `dev_val`):

  1. observe_decision (When / What / Why to Observe):
     Given ONLY the lightweight 2-view global overview + physical summary, choose the
     optimal on-demand active observation (OBSERVE_CROSS_SECTION / OBSERVE_CONFLICT_MAP /
     OBSERVE_SEAM_ZOOM) or COMMIT_AND_STOP if RelicGeometry Top-1 is already optimal.
  2. repair_decision (Composable Geometric Operation Selection):
     Given [Global Overview, Requested Active Observation Image] + evidence feedback,
     choose the exact composable operation from ops.py (REPLACE_ADJACENCY /
     REARRANGE_SUBASSEMBLY / REGENERATE_ASSEMBLY / LOCAL_ICP_ALIGN) that maximizes
     offline GT PA, or COMMIT_AND_STOP if no operation beats the incumbent.
  3. verify_decision (Post-Execution Verification: Adopt vs Reject/Rollback):
     Given the 5-channel comparison board (Top | Front-Iso | Seam Zoom | Semantic Conflict |
     Exact Cross-Section) in both A/B orderings, choose the higher-PA branch.
"""
from __future__ import annotations

import os
os.environ.update(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from geometry.active_perception import select_diagnostic_seam
from geometry.fracture_patches import analyze_assembly
from evaluation.brb_eval import (
    evaluate_assembly,
    load_case_meshes,
    sample_part_points,
    scramble_case,
)
from relicworld import (
    ActionSpec,
    RelicWorldConfig,
    RelicWorldEnv,
    render_branch_comparison_board,
    render_cross_section_slice,
    render_global_multiview,
    render_seam_closeup,
    render_semantic_conflict_view,
)
from relicworld.actions import generate_legal_actions, select_diverse_op_menu
from learning.trajectories_base import _discover_train_cases


def _format_menu_prompt(st, step_idx: int, max_steps: int, evidence_str: str, menu: List[ActionSpec]) -> Tuple[str, str]:
    letters = "ABCDEFGHIJ"[: len(menu)]
    lines = [f"{ch}. [{act.action_type}] {act.description}" for ch, act in zip(letters, menu)]
    diag = st.diagnostic
    sg_str = (
        f"子目标={st.subgoal.phase}({st.subgoal.rationale})"
        if st.subgoal is not None
        else "子目标=GENERAL"
    )
    txt = (
        f"当前步={step_idx}/{max_steps}，主方案#{st.incumbent_id} ({st.incumbent.method})："
        f"连通={st.incumbent.physics['connected']}/{len(st.analyses)}, "
        f"密封率={st.incumbent.physics['sealed_ratio']:.2f}, "
        f"穿插={st.incumbent.physics['intrusion']:.3f}, "
        f"诊断={diag.primary_failure} ({', '.join(diag.reasons)})。\n"
        f"{sg_str}\n"
        f"状态记忆：{evidence_str}\n"
        f"可选动作菜单：\n" + "\n".join(lines) + f"\n请决定下一步动作（仅回答{letters}中的一个字母）。"
    )
    return txt, letters


def _mine_one_episode(args_tuple):
    idx, c, data_root_str, img_dir_str = args_tuple
    data_root = Path(data_root_str)
    img_dir = Path(img_dir_str)
    try:
        meshes = load_case_meshes(data_root, c["files"])
        scrambled, gt_poses, _ = scramble_case(meshes, seed=31000 + idx)
        pts = sample_part_points(scrambled, n_points=800, seed=32000 + idx)
        analyses = analyze_assembly(scrambled, seed=33000 + idx)
        anchor = max(analyses.keys(), key=lambda k: analyses[k].area)

        n = c["num_parts"]
        cfg = RelicWorldConfig(
            max_steps=6,
            beam_width=6 if n <= 10 else 4,
            keep=5 if n <= 10 else 4,
            refine_steps=3,
            tile_size=280,
            seed=34000 + idx,
        )
        env = RelicWorldEnv(cfg)
        obs, _ = env.reset(scrambled, precomputed_analyses=analyses, render_initial_obs=True)
        st = env.state
        assert st is not None
        if obs["done"]:
            return {"case_id": c["case_id"], "observe": [], "repair": [], "verify": [], "status": "fast_path"}

        img_dir.mkdir(parents=True, exist_ok=True)
        cid = c["case_id"]
        inc_pa = float(evaluate_assembly(pts, st.incumbent.poses, gt_poses, anchor_key=anchor)["pa"])

        # Snapshot initial legal menu (on-demand obs + paradigm-diverse composable ops — 100% isomorphic to Frozen8BAgent!)
        legal0 = generate_legal_actions(st, cost_lambda=cfg.cost_lambda)
        obs_menu = [a for a in legal0 if a.action_type.startswith("OBSERVE_")][:3]
        op_menu = select_diverse_op_menu(legal0, max_ops=5)
        commit_act = ActionSpec("COMMIT_AND_STOP", {}, "Accept current incumbent layout and finish episode")

        # Save lightweight 2-view global overview (Step 0 visual input)
        ov_img = obs["overview_image"] or render_global_multiview(
            st.analyses, st.incumbent.poses, views=((0.0, 82.0), (65.0, 24.0)), size=280, show_ids=True
        )
        ov_fname = f"{cid}_step0_overview.png"
        ov_img.save(img_dir / ov_fname)

        # Probe each candidate composable op offline (train-only Teacher!) to find the true winning op
        op_gains: List[Tuple[float, int, ActionSpec]] = []
        for op_i, op_act in enumerate(op_menu):
            before_n = len(st.pool)
            env.step(op_act, render_next_obs=False)
            new_hs = st.pool[before_n:]
            best_new_pa = inc_pa
            for h in new_hs:
                pa_h = float(evaluate_assembly(pts, h.poses, gt_poses, anchor_key=anchor)["pa"])
                if pa_h > best_new_pa:
                    best_new_pa = pa_h
            op_gains.append((best_new_pa - inc_pa, op_i, op_act))
            # Restore incumbent to 0 so all ops are evaluated fairly from initial state
            st.incumbent_id = 0

        op_gains.sort(key=lambda x: -x[0])
        best_gain = op_gains[0][0] if op_gains else 0.0
        best_op_idx = op_gains[0][1] if op_gains else -1

        observe_recs = []
        repair_recs = []
        verify_recs = []

        # --- Task 1: observe_decision (When / What / Why to observe) ---
        diag = st.diagnostic
        keys = sorted(st.analyses.keys(), key=int)
        wp = diag.worst_pairs[0] if diag.worst_pairs else (keys[0], keys[1])
        menu_step0 = obs_menu + [commit_act]
        if inc_pa >= 99.5 and best_gain < 5.0:
            # Incumbent is already exact -> Teacher teaches COMMIT_AND_STOP (don't waste budget!)
            tgt_obs_idx = len(menu_step0) - 1
            chosen_obs_type = "COMMIT_AND_STOP"
        else:
            # Choose the most diagnostic active observation modality for this failure mode
            if diag.primary_failure == "intrusion" or st.phi.get("median_thinness", 0.5) < 0.30:
                want = "OBSERVE_CROSS_SECTION"
            elif diag.primary_failure in ("unsealed", "disconnected", "outlier"):
                want = "OBSERVE_CONFLICT_MAP"
            else:
                want = "OBSERVE_SEAM_ZOOM"
            tgt_obs_idx = next((i for i, a in enumerate(menu_step0) if a.action_type == want), 0)
            chosen_obs_type = menu_step0[tgt_obs_idx].action_type

        txt0, letters0 = _format_menu_prompt(st, 0, 5, "仅全局双视角概览（尚未请求局部/截面/冲突观察）", menu_step0)
        observe_recs.append({
            "task": "observe_decision",
            "subset": c["subset"],
            "parent": c["parent"],
            "category": c["category"],
            "case_id": cid,
            "images": [ov_fname],
            "prompt": txt0,
            "options": letters0,
            "label": letters0[tgt_obs_idx],
            "target_action": chosen_obs_type,
            "primary_failure": diag.primary_failure,
        })

        # --- Task 2: repair_decision (Composable geometric operation selection after active observation) ---
        if chosen_obs_type != "COMMIT_AND_STOP":
            if chosen_obs_type == "OBSERVE_CROSS_SECTION":
                act_im = render_cross_section_slice(
                    st.meshes, st.analyses, st.incumbent.poses, st.conflict_map, wp, plane_mode="normal", tau=st.tau, size=280
                )
                ev_str = f"已获取接缝{wp}正交截面切片图（展示真实壁厚与红圈穿插）"
            elif chosen_obs_type == "OBSERVE_CONFLICT_MAP":
                act_im = render_semantic_conflict_view(st.conflict_map, size=280)
                ev_str = "已获取4通道语义冲突高亮图（绿=密封、琥珀=未密封缺口、红=穿插）"
            else:
                act_im = render_seam_closeup(st.analyses, st.incumbent.poses, wp, size=280)
                ev_str = f"已获取接缝{wp}局部放大图"

            obs_fname = f"{cid}_step1_obs.png"
            act_im.save(img_dir / obs_fname)

            menu_step1 = op_menu + [commit_act]
            if best_gain >= 8.0 and best_op_idx >= 0:
                tgt_op_idx = best_op_idx
                tgt_op_name = op_menu[best_op_idx].action_type
            else:
                tgt_op_idx = len(menu_step1) - 1
                tgt_op_name = "COMMIT_AND_STOP"

            txt1, letters1 = _format_menu_prompt(st, 1, 5, ev_str, menu_step1)
            repair_recs.append({
                "task": "repair_decision",
                "subset": c["subset"],
                "parent": c["parent"],
                "category": c["category"],
                "case_id": cid,
                "images": [ov_fname, obs_fname],
                "prompt": txt1,
                "options": letters1,
                "label": letters1[tgt_op_idx],
                "target_action": tgt_op_name,
                "pa_gain": float(best_gain),
            })

            # Step 2 Orthogonal Pivot supervision: if the winning op wasn't the first op in menu,
            # synthesize a rollback-and-pivot example where op_0 was rejected and agent pivots to best_op!
            if best_gain >= 8.0 and best_op_idx > 0:
                failed_act = op_menu[0]
                pivot_menu = [a for i_a, a in enumerate(op_menu) if i_a != 0] + [commit_act]
                pivot_tgt = next((i_a for i_a, a in enumerate(pivot_menu) if a.signature == op_menu[best_op_idx].signature), len(pivot_menu) - 1)
                ev_pivot = f"{ev_str}; Rejected {failed_act.action_type} branch (kept snapshot #0) -> pivot strategy"
                txt2, letters2 = _format_menu_prompt(st, 2, 5, ev_pivot, pivot_menu)
                repair_recs.append({
                    "task": "repair_decision",
                    "subset": c["subset"],
                    "parent": c["parent"],
                    "category": c["category"],
                    "case_id": cid,
                    "images": [ov_fname, obs_fname],
                    "prompt": txt2,
                    "options": letters2,
                    "label": letters2[pivot_tgt],
                    "target_action": pivot_menu[pivot_tgt].action_type,
                    "pa_gain": float(best_gain),
                    "is_pivot": True,
                })

        # --- Task 3: verify_decision (5-channel order-coupled A/B verification: adopt vs rollback) ---
        scored = []
        for h in st.pool:
            pa_h = float(evaluate_assembly(pts, h.poses, gt_poses, anchor_key=anchor)["pa"])
            scored.append((pa_h, float(h.physics["utility"]), h))
        scored.sort(key=lambda x: (-x[0], -x[1]))

        if len(scored) >= 2:
            best_pa, best_u, best_h = scored[0]
            negs = [x for x in scored[1:] if (best_pa - x[0]) >= 15.0]
            negs.sort(key=lambda x: -x[1])  # hardest physical distractors first
            rng = np.random.default_rng(35000 + idx)
            for p_idx, (bad_pa, bad_u, bad_h) in enumerate(negs[:2]):
                s_info = select_diagnostic_seam(
                    st.analyses, best_h.poses, bad_h.poses, best_h.physics, bad_h.physics, mode="active", seed=idx + p_idx
                )
                spair = tuple(s_info["pair"])
                good_top_0 = bool(rng.integers(0, 2) == 0)
                for flip in (0, 1):
                    gt_top = good_top_0 if flip == 0 else (not good_top_0)
                    im = (
                        render_branch_comparison_board(st, best_h, bad_h, focus_pair=spair, tile_size=240, seed=idx + p_idx)
                        if gt_top
                        else render_branch_comparison_board(st, bad_h, best_h, focus_pair=spair, tile_size=240, seed=idx + p_idx)
                    )
                    lbl = "A" if gt_top else "B"
                    vf = f"{cid}_ver_p{p_idx}_f{flip}.png"
                    im.save(img_dir / vf)
                    verify_recs.append({
                        "task": "verify_decision",
                        "subset": c["subset"],
                        "parent": c["parent"],
                        "category": c["category"],
                        "case_id": cid,
                        "pair_idx": p_idx,
                        "flip": flip,
                        "label": lbl,
                        "pa_good": best_pa,
                        "pa_bad": bad_pa,
                        "good_is_oop": bool(best_h.is_out_of_pool),
                        "seam_pair": list(spair),
                        "image": vf,
                    })

        return {
            "case_id": cid,
            "observe": observe_recs,
            "repair": repair_recs,
            "verify": verify_recs,
            "status": "ok",
        }
    except Exception as e:
        return {"case_id": c["case_id"], "observe": [], "repair": [], "verify": [], "status": f"err:{e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["everyday", "artifact"], required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--dev-manifest", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-cases", type=int, default=500)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args()

    exclude_parents = set()
    if args.dev_manifest is not None and args.dev_manifest.is_file():
        dm = json.loads(args.dev_manifest.read_text(encoding="utf-8"))
        for c in dm.get("cases", []):
            if c.get("split") == "dev_val":
                exclude_parents.add(c["parent"])

    cases = _discover_train_cases(args.data_root, args.subset, exclude_parents, args.max_cases, seed=args.seed)
    print(f"[{args.subset}] Mining multi-step decision trajectories on {len(cases)} train cases (0 val/dev_val overlap)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    obs_all, rep_all, ver_all = [], [], []
    fast_n = 0

    tasks = [(i, c, str(args.data_root), str(img_dir)) for i, c in enumerate(cases)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_mine_one_episode, t) for t in tasks]
        for done_i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            if r["status"] == "fast_path":
                fast_n += 1
            obs_all.extend(r["observe"])
            rep_all.extend(r["repair"])
            ver_all.extend(r["verify"])
            if done_i % 25 == 0 or done_i == len(tasks):
                rep_pos = sum(1 for x in rep_all if x["target_action"] != "COMMIT_AND_STOP")
                print(
                    f"  [{args.subset} {done_i}/{len(tasks)}] fast={fast_n} "
                    f"observe={len(obs_all)} repair={len(rep_all)}(active_op={rep_pos}) "
                    f"verify_pairs={len(ver_all)//2} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    # Mother-object-disjoint 85/15 train/holdout split across ALL 3 decision tasks
    all_parents = sorted({r["parent"] for r in obs_all + rep_all + ver_all})
    rng = random.Random(args.seed + 19)
    rng.shuffle(all_parents)
    hold_set = set(all_parents[: max(1, int(0.15 * len(all_parents)))])
    for lst in (obs_all, rep_all, ver_all):
        for r in lst:
            r["split"] = "holdout" if r["parent"] in hold_set else "train"

    summary = {
        "subset": args.subset,
        "cases_scanned": len(cases),
        "fast_path_cases": fast_n,
        "n_observe": len(obs_all),
        "n_repair": len(rep_all),
        "n_repair_active_op": sum(1 for x in rep_all if x["target_action"] != "COMMIT_AND_STOP"),
        "n_verify_logical_pairs": len(ver_all) // 2,
        "unique_parents": len(all_parents),
        "wall_seconds": float(time.perf_counter() - t0),
    }
    (args.out_dir / "decision_trajectories.json").write_text(
        json.dumps({"summary": summary, "observe": obs_all, "repair": rep_all, "verify": ver_all}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n=== DECISION TRAJECTORY MINING COMPLETE ({args.subset}) ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
