"""Full Official Breaking Bad Original Val (2-20 fragments) Evaluation on DLServer1 (CPU + GPU2 VLM).

Evaluates frozen RelicGeometry (domain knowledge base) strictly on:
  - Everyday official val 2-20 fragments (N = 7,679)
  - Artifact official val 2-20 fragments (N = 3,651)

Two-stage architecture for high throughput + real local VLM on GPU2:
  - Stage 1 (multi-core CPU): Runs Geometry Agent + KB v3 + Composable 2-20 Solvers +
    Failure-Driven Bridge Repair + Fracture-Sealing Critic. Saves per-case results +
    top-2 competing layouts for any case where the top-2 physical margin is ambiguous (< escalate_margin).
  - Stage 2 (single persistent GPU2 VLM process): Loads Qwen3-VL-8B-Instruct (NF4 + swap-trained
    QLoRA critic adapter, ~6.2 GB VRAM) or Qwen3-VL-2B-Instruct (~4.2 GB VRAM) ONCE on GPU2,
    resolves ALL escalated ambiguous top-2 pairs via order-counterbalanced global + active-seam
    visual review, and finalizes the exact official Table 2 metrics (RMSE(R), RMSE(T), PA, CD, SR).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]

from geometry.active_perception import evaluate_global_layout_physics
from geometry.fracture_patches import analyze_assembly
from geometry.knowledge_base import ExecutableKnowledgeBase
from geometry.pipeline_v2 import PipelineConfig, run_bronze_pipeline
from geometry.stage2_vlm import render_isomorphic_pair, should_escalate_pair
from evaluation.brb_eval import (
    evaluate_assembly,
    load_case_meshes,
    sample_part_points,
    scramble_case,
)

from configs.paths import BASE, BREAKING_BAD
BRB_BASE = BREAKING_BAD


def enumerate_official_val(subset: str):
    """Enumerate all official original val assemblies with 2..20 fragments (deterministic order)."""
    parents = [l.strip() for l in (BRB_BASE / "data_split" / f"{subset}.val.txt").read_text().splitlines() if l.strip()]
    items = []
    for parent in parents:
        pdir = BRB_BASE / parent
        if not pdir.is_dir():
            continue
        for sub in sorted(pdir.iterdir()):
            if not sub.is_dir():
                continue
            objs = sorted(sub.glob("piece_*.obj"))
            n = len(objs)
            if 2 <= n <= 20:
                items.append({
                    "sample_key": f"{parent}/{sub.name}",
                    "parent": parent,
                    "category": parent.split("/")[1] if subset == "everyday" else "artifact",
                    "fracture": sub.name,
                    "num_parts": n,
                    "files": [str(o.relative_to(BRB_BASE)) for o in objs],
                })
    return items


def _bucket(n: int) -> str:
    if n <= 4:
        return "2_4"
    if n <= 8:
        return "5_8"
    if n <= 12:
        return "9_12"
    return "13_20"


def _run_one_cpu(args_tuple):
    idx, item, kb_path_str, escalate_margin, img_dir_str, seed_base = args_tuple
    t0 = time.perf_counter()
    kb = ExecutableKnowledgeBase.load(Path(kb_path_str))
    meshes = load_case_meshes(BRB_BASE, item["files"])
    scrambled, gt_poses, _ = scramble_case(meshes, seed=seed_base + idx)
    pts = sample_part_points(scrambled, n_points=1000, seed=seed_base + 100000 + idx)

    analyses = analyze_assembly(scrambled, seed=seed_base + 200000 + idx)
    anchor = max(analyses.keys(), key=lambda k: analyses[k].area)

    # Bounded compute budget per case for scalable 2-20 throughput
    n = item["num_parts"]
    bw = 6 if n <= 10 else 4
    kp = 5 if n <= 10 else 4
    cfg = PipelineConfig(
        kb_mode="full",
        perception_mode="active",
        review_mode="multi",
        enable_cross_family=True,
        enable_rollback=True,
        beam_width=bw,
        keep=kp,
        refine_steps=3,
        max_revisions=2 if n <= 12 else 1,
        seed=seed_base + 300000 + idx,
    )
    res = run_bronze_pipeline(scrambled, kb, cfg, precomputed_analyses=analyses)

    # Rank distinct candidates in all_pool by unified Fracture-Sealing physics to get top-2 for optional VLM escalation
    pool = res["all_pool"]
    scored_pool = []
    for c in pool:
        ph = c.get("physics") or evaluate_global_layout_physics(analyses, c["poses"])
        scored_pool.append((ph["utility"], c, ph))
    scored_pool.sort(key=lambda x: -x[0])

    # Candidate 0 is res['poses'] (chosen by full closed-loop pipeline)
    ev0 = evaluate_assembly(pts, res["poses"], gt_poses, anchor_key=anchor, align_anchor=True)
    top0_util = res["physics"]["utility"]

    # Check if there is a genuinely distinct runner-up within escalate_margin for GPU2 VLM disambiguation
    escalated = None
    if len(scored_pool) >= 2:
        # Pick best candidate from pool that differs meaningfully from res['poses']
        cand_a_poses = res["poses"]
        phys_a = evaluate_global_layout_physics(analyses, cand_a_poses)
        runner = None
        for u_val, c_cand, c_ph in scored_pool:
            # Check pose difference against cand_a
            max_rot_diff = 0.0
            for k in cand_a_poses:
                if k == anchor:
                    continue
                rel = cand_a_poses[k][:3, :3] @ c_cand["poses"][k][:3, :3].T
                ang = float(np.degrees(np.arccos(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))))
                if ang > max_rot_diff:
                    max_rot_diff = ang
            if max_rot_diff >= 10.0:
                runner = (u_val, c_cand, c_ph)
                break

        if runner is not None and should_escalate_pair(
            res["verdict"], phys_a, runner[2], max_rot_diff_deg=max_rot_diff, max_phys_margin=escalate_margin
        ):
            # Render 100% ISOMORPHIC 4-view comparison boards (identical to train_stage2_isomorphic.py!)
            img_dir = Path(img_dir_str)
            img_dir.mkdir(parents=True, exist_ok=True)
            im_fwd, spair = render_isomorphic_pair(
                analyses, cand_a_poses, runner[1]["poses"], phys_top=phys_a, phys_bot=runner[2], seed=idx
            )
            im_rev, _ = render_isomorphic_pair(
                analyses, runner[1]["poses"], cand_a_poses, seam_pair=spair, phys_top=runner[2], phys_bot=phys_a, seed=idx
            )
            p_fwd = img_dir / f"{idx:05d}_iso_fwd.png"
            p_rev = img_dir / f"{idx:05d}_iso_rev.png"
            im_fwd.save(p_fwd)
            im_rev.save(p_rev)

            ev1 = evaluate_assembly(pts, runner[1]["poses"], gt_poses, anchor_key=anchor, align_anchor=True)
            escalated = {
                "pair": list(spair),
                "phys_margin": float(phys_a["utility"] - runner[2]["utility"]),
                "iso_img_fwd": str(p_fwd),
                "iso_img_rev": str(p_rev),
                "alt_metrics": {k: v for k, v in ev1.items() if k != "part_cds"},
                "alt_method": runner[1]["method"],
                "alt_outlier": float(runner[2].get("outlier_penalty", 0.0)),
                "inc_outlier": float(phys_a.get("outlier_penalty", 0.0)),
            }

    return {
        "idx": idx,
        "sample_key": item["sample_key"],
        "parent": item["parent"],
        "category": item["category"],
        "num_parts": n,
        "bucket": _bucket(n),
        "method": res["selected_method"],
        "verdict": res["verdict"],
        "revisions": res["revisions_used"],
        "cpu_seconds": float(time.perf_counter() - t0),
        "metrics": {k: v for k, v in ev0.items() if k != "part_cds"},
        "escalated": escalated,
    }


def resolve_escalated_on_gpu(records, weights: Path, adapter: Path | None, gpu_id: int):
    """Single persistent GPU2 VLM pass resolving all escalated ambiguous top-2 pairs."""
    escalated_recs = [r for r in records if r.get("escalated") is not None]
    if not escalated_recs:
        return {"n_escalated": 0, "n_switched": 0, "model_load_seconds": 0.0, "vlm_seconds": 0.0, "peak_vram_mb": 0.0}

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["BRONZE_WEIGHTS"] = str(weights.resolve())
    if adapter is not None:
        os.environ["BRONZE_CRITIC_ADAPTER"] = str(adapter.resolve())

    from PIL import Image
    import torch
    from models.local_vlm import Model

    t_load = time.perf_counter()
    vlm = Model()
    load_sec = time.perf_counter() - t_load

    t_inf = time.perf_counter()
    switched = 0
    prompt_sys = "你是三维文物碎片重组审查专家。严格根据图像中碎片接缝贴合度、整体外形连续性与无穿插原则，从A和B中选择更好的布局。"

    for i, r in enumerate(escalated_recs, 1):
        esc = r["escalated"]
        gf, gr, sf, sr = [Image.open(p).convert("RGB") for p in esc["imgs"]]
        prompt_q = (
            f"比较上排(A)与下排(B)两个三维重组布局。第二张图聚焦争议接缝片对 {tuple(esc['pair'])}。"
            "选出接缝更贴合、外形更连贯、无穿插错位的方案。选项：A 上排布局更好。B 下排布局更好。"
        )
        out_f = vlm.decide(prompt_sys, [gf, sf], prompt_q, options="AB", use_adapter=vlm.has_adapter)
        out_r = vlm.decide(prompt_sys, [gr, sr], prompt_q, options="AB", use_adapter=vlm.has_adapter)
        m_f = float(out_f["logits"][0] - out_f["logits"][1])
        m_r = float(out_r["logits"][1] - out_r["logits"][0])
        vlm_margin = 0.5 * (m_f + m_r)
        combined = esc["phys_margin"] + 0.25 * esc["seam_margin"] + 0.45 * float(np.tanh(vlm_margin))

        # Only allow VLM to switch if runner-up does NOT violate outlier compactness guard
        if combined < 0.0 and esc["alt_outlier"] <= esc["inc_outlier"] + 0.12:
            r["metrics_before_vlm"] = r["metrics"]
            r["metrics"] = esc["alt_metrics"]
            r["method"] = esc["alt_method"] + "+vlm"
            r["vlm_switched"] = True
            switched += 1
        else:
            r["vlm_switched"] = False
        r["vlm_margin"] = vlm_margin
        # Clean up temp pngs to keep disk spotless
        for p in esc["imgs"]:
            try:
                Path(p).unlink(missing_ok=True)
            except OSError:
                pass
        if i % 50 == 0 or i == len(escalated_recs):
            print(f"  [GPU{gpu_id} VLM {i}/{len(escalated_recs)}] switched={switched} ({time.perf_counter()-t_inf:.1f}s)", flush=True)

    peak_vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    return {
        "weights": str(weights),
        "adapter": str(adapter) if adapter else None,
        "gpu_id": gpu_id,
        "n_escalated": len(escalated_recs),
        "n_switched": switched,
        "model_load_seconds": load_sec,
        "vlm_seconds": float(time.perf_counter() - t_inf),
        "peak_vram_mb": peak_vram,
    }


def summarize_records(records):
    def agg(sub):
        if not sub:
            return {}
        return {
            "n": len(sub),
            "rmse_r": float(np.mean([r["metrics"]["rmse_r"] for r in sub])),
            "geodesic_r": float(np.mean([r["metrics"]["geodesic_r"] for r in sub])),
            "rmse_t": float(np.mean([r["metrics"]["rmse_t"] for r in sub])),
            "pa": float(np.mean([r["metrics"]["pa"] for r in sub])),
            "cd": float(np.mean([r["metrics"]["cd"] for r in sub])),
            "sr": float(np.mean([r["metrics"]["sr"] for r in sub])),
            "mean_cpu_sec": float(np.mean([r["cpu_seconds"] for r in sub])),
        }

    out = {"overall": agg(records), "by_bucket": {}, "by_category": {}}
    for b in ["2_4", "5_8", "9_12", "13_20"]:
        sub = [r for r in records if r["bucket"] == b]
        if sub:
            out["by_bucket"][b] = agg(sub)
    for cat in sorted({r["category"] for r in records}):
        out["by_category"][cat] = agg([r for r in records if r["category"] == cat])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["everyday", "artifact"], required=True)
    ap.add_argument("--kb", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="0 for full official val")
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--weights", type=Path, default=BASE)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--escalate-margin", type=float, default=0.35)
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kb_sha = hashlib.sha256(args.kb.read_bytes()).hexdigest()
    items = enumerate_official_val(args.subset)
    if args.limit > 0:
        items = items[: args.limit]
    print(f"=== Official Breaking Bad Original {args.subset.upper()} val (2-20p): N={len(items)} | KB={kb_sha[:16]} ===", flush=True)

    # Resume support: load already finished per-sample jsonl if present
    jsonl_path = args.out_dir / f"{args.subset}_cpu_results.jsonl"
    done_map = {}
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                done_map[obj["sample_key"]] = obj
    todo = [(i, it) for i, it in enumerate(items, 1) if it["sample_key"] not in done_map]
    print(f"Resumed {len(done_map)}, remaining {len(todo)}", flush=True)

    t0 = time.perf_counter()
    img_dir = args.out_dir / f"{args.subset}_esc_imgs"
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as ex, jsonl_path.open("a", encoding="utf-8") as fh:
            futs = {
                ex.submit(_run_one_cpu, (i, it, str(args.kb), args.escalate_margin, str(img_dir), args.seed * 1000)): it
                for i, it in todo
            }
            done_n = len(done_map)
            for fut in as_completed(futs):
                rec = fut.result()
                done_map[rec["sample_key"]] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done_n += 1
                if done_n % 100 == 0 or done_n == len(items):
                    cur_pa = np.mean([r["metrics"]["pa"] for r in done_map.values()])
                    cur_sr = np.mean([r["metrics"]["sr"] for r in done_map.values()])
                    cur_cd = np.mean([r["metrics"]["cd"] for r in done_map.values()])
                    elapsed = time.perf_counter() - t0
                    rate = (done_n - (len(items) - len(todo))) / max(elapsed, 1e-6)
                    eta_m = (len(items) - done_n) / max(rate, 1e-6) / 60.0
                    print(
                        f"  [{args.subset} {done_n:4d}/{len(items)}] PA={cur_pa:5.2f}% SR={cur_sr:5.2f}% "
                        f"CD={cur_cd:6.2f} | {rate:.2f} cases/s | ETA {eta_m:.1f}m",
                        flush=True,
                    )

    records = [done_map[it["sample_key"]] for it in items]
    cpu_summary = summarize_records(records)
    print(f"\n=== {args.subset.upper()} PRE-VLM SUMMARY ===", flush=True)
    print(json.dumps(cpu_summary["overall"], indent=2), flush=True)

    vlm_info = None
    if not args.skip_vlm:
        print(f"\n=== Stage 2: GPU{args.gpu} Persistent VLM Disambiguation ===", flush=True)
        vlm_info = resolve_escalated_on_gpu(records, args.weights, args.adapter, args.gpu)

    final_summary = {
        "subset": args.subset,
        "n_samples": len(records),
        "kb_path": str(args.kb),
        "kb_sha256": kb_sha,
        "seed": args.seed,
        "wall_seconds": float(time.perf_counter() - t0),
        "pre_vlm": cpu_summary["overall"],
        "final": summarize_records(records),
        "vlm_info": vlm_info,
    }
    (args.out_dir / f"{args.subset}_final_summary.json").write_text(
        json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n=== {args.subset.upper()} FINAL OFFICIAL VAL (2-20p) SUMMARY ===", flush=True)
    print(json.dumps(final_summary["final"]["overall"], indent=2), flush=True)
    print("BY BUCKET:", json.dumps(final_summary["final"]["by_bucket"], indent=2), flush=True)
    if vlm_info:
        print("VLM INFO:", json.dumps(vlm_info, indent=2), flush=True)


if __name__ == "__main__":
    main()
