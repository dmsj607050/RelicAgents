"""Full Official Breaking Bad Original Val (2-20p) Evaluation for RelicWorld + 8B Decision-Maker.

Strict isolation & zero-overwrite guarantees:
  - Reads existing RelicGeometry Stage 1 baseline `datasets/geometry/{subset}.jsonl`
    STRICTLY READ-ONLY (never modifies or overwrites RelicGeometry baselines!).
  - Fast-path accepted cases (verdict == 'accepted') settle directly using RelicGeometry Stage 1 poses/metrics.
  - Slow-path unresolved cases (verdict != 'accepted') enter RelicWorldEnv with the trained
    single-subset Qwen3-VL-8B Decision-Maker adapter (`bw_decision_8b_{subset}/adapter`),
    using the EXACT same scramble_case / sample_part_points seeds as RelicGeometry for 100% apples-to-apples
    comparison!
  - Full incremental JSONL checkpointing & resume support, plus per-action & active-perception stats.
"""
from __future__ import annotations

import os
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from geometry.fracture_patches import analyze_assembly
from geometry.orthogonal_solvers import run_orthogonal_paradigm
from evaluation.brb_eval import (
    evaluate_assembly,
    load_case_meshes,
    sample_part_points,
    scramble_case,
)
from relicworld import (
    AblationMode,
    RelicWorldConfig,
    RelicWorldEnv,
    LocalQwen3VLBackend,
    run_episode,
)

from configs.paths import BASE, BREAKING_BAD
BRB_BASE = BREAKING_BAD


def _cpu_prepare_case(args_tuple):
    """CPU worker: load meshes, scramble, analyze_assembly, and run RelicGeometry unified_fracture."""
    r, item, seed_base = args_tuple
    idx = int(r["idx"])
    n = item["num_parts"]
    try:
        meshes = load_case_meshes(BRB_BASE, item["files"])
        scrambled, gt_poses, _ = scramble_case(meshes, seed=seed_base + idx)
        pts = sample_part_points(scrambled, n_points=1000, seed=seed_base + 100000 + idx)
        analyses = analyze_assembly(scrambled, seed=seed_base + 200000 + idx)
        bw = 6 if n <= 10 else 4
        kp = 5 if n <= 10 else 4
        uf_res = run_orthogonal_paradigm(
            "unified_fracture", analyses,
            seed=seed_base + 300000 + idx, beam_width=bw, keep=kp, refine_steps=3,
        )
        return {"ok": True, "r": r, "item": item, "scrambled": scrambled, "gt_poses": gt_poses, "pts": pts, "analyses": analyses, "uf_res": uf_res}
    except Exception as e:
        return {"ok": False, "r": r, "item": item, "error": str(e)}


def enumerate_official_val(subset: str) -> Dict[str, Dict]:
    parents = [l.strip() for l in (BRB_BASE / "data_split" / f"{subset}.val.txt").read_text().splitlines() if l.strip()]
    items: Dict[str, Dict] = {}
    idx = 0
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
                idx += 1
                sk = f"{parent}/{sub.name}"
                items[sk] = {
                    "idx": idx,
                    "sample_key": sk,
                    "parent": parent,
                    "category": parent.split("/")[1] if subset == "everyday" else "artifact",
                    "fracture": sub.name,
                    "num_parts": n,
                    "files": [str(o.relative_to(BRB_BASE)) for o in objs],
                }
    return items


def summarize(records: List[Dict]) -> Dict:
    def agg(sub):
        if not sub:
            return {}
        return {
            "n": len(sub),
            "pa": float(np.mean([r["metrics"]["pa"] for r in sub])),
            "sr": float(np.mean([r["metrics"]["sr"] for r in sub])),
            "rmse_r": float(np.mean([r["metrics"]["rmse_r"] for r in sub])),
            "rmse_t": float(np.mean([r["metrics"]["rmse_t"] for r in sub])),
            "cd": float(np.mean([r["metrics"]["cd"] for r in sub])),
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
    ap.add_argument("--geometry-jsonl", type=Path, required=True, help="Read-only RelicGeometry Stage 1 baseline jsonl")
    ap.add_argument("--weights", type=Path, default=BASE)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--policy-adapter", type=Path, default=None, help="RelicAgents v2.0 Dual-LoRA policy adapter")
    ap.add_argument("--verifier-adapter", type=Path, default=None, help="RelicAgents v2.0 Dual-LoRA verifier adapter")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=5)
    ap.add_argument("--cpu-workers", type=int, default=16, help="CPU prefetch workers for geometry + RelicGeometry kernel")
    ap.add_argument("--shard-id", type=int, default=0, help="0-indexed shard ID for multi-GPU parallel eval")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-nf4", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    geometry_recs = [json.loads(l) for l in args.geometry_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    geometry_by_key = {r["sample_key"]: r for r in geometry_recs}
    items = enumerate_official_val(args.subset)
    seed_base = args.seed * 1000

    shard_suffix = f"_s{args.shard_id}of{args.num_shards}" if args.num_shards > 1 else ""
    out_jsonl = args.out_dir / f"{args.subset}_v2_results{shard_suffix}.jsonl"
    done_map: Dict[str, Dict] = {}
    if out_jsonl.is_file():
        for l in out_jsonl.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                done_map[obj["sample_key"]] = obj

    # Assign deterministic shard slice of geometry_recs (modulo idx so buckets are evenly balanced!)
    my_geometry_recs = [r for i_r, r in enumerate(geometry_recs) if (i_r % args.num_shards) == args.shard_id]

    # 1. Fast-path settle all RelicGeometry-accepted cases immediately (0 extra compute)
    fast_added = 0
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for r in my_geometry_recs:
            sk = r["sample_key"]
            if sk in done_map:
                continue
            if r.get("verdict") == "accepted":
                rec = {
                    "idx": r["idx"],
                    "sample_key": sk,
                    "parent": r["parent"],
                    "category": r["category"],
                    "num_parts": r["num_parts"],
                    "bucket": r["bucket"],
                    "route": "fast_path_geometry",
                    "method": r["method"],
                    "geometry_pa": float(r["metrics"]["pa"]),
                    "metrics": r["metrics"],
                    "is_out_of_pool": False,
                    "steps_used": 0,
                    "vlm_calls_used": 0,
                    "actions": [],
                    "seconds": 0.0,
                }
                done_map[sk] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fast_added += 1

    todo_slow = [r for r in my_geometry_recs if r["sample_key"] not in done_map]
    print(
        f"[{args.subset.upper()} Official Val{shard_suffix}] shard_total={len(my_geometry_recs)}, "
        f"fast_settled={len(done_map)} (+{fast_added}), slow_path_todo={len(todo_slow)}",
        flush=True,
    )

    # 2. Load 8B Decision-Maker ONCE (supports RelicAgents v2.0 Dual-LoRA!) and resolve all slow-path cases
    t0 = time.perf_counter()
    if todo_slow:
        backend = LocalQwen3VLBackend(
            args.weights,
            adapter_path=args.adapter,
            policy_adapter_path=args.policy_adapter,
            verifier_adapter_path=args.verifier_adapter,
            use_nf4=args.use_nf4,
        )
        helped = hurt = oop_wins = 0
        action_counts = Counter()

        n_workers = max(1, int(args.cpu_workers))
        max_inflight = max(4, n_workers * 2)
        print(f"Starting bounded CPU prefetch pool (workers={n_workers}, max_inflight={max_inflight})", flush=True)

        with ProcessPoolExecutor(max_workers=n_workers) as ex, out_jsonl.open("a", encoding="utf-8") as fh:
            pending = []
            next_submit = 0

            def _refill():
                nonlocal next_submit
                while next_submit < len(todo_slow) and len(pending) < max_inflight:
                    r_sub = todo_slow[next_submit]
                    pending.append(ex.submit(_cpu_prepare_case, (r_sub, items[r_sub["sample_key"]], seed_base)))
                    next_submit += 1

            _refill()
            s_i = 0
            while pending:
                # Pop oldest completed/next future in order for steady bounded memory
                fut = pending.pop(0)
                prep = fut.result()
                _refill()
                s_i += 1
                tc = time.perf_counter()
                r = prep["r"]
                item = prep["item"]
                sk = r["sample_key"]
                idx = int(r["idx"])
                n = item["num_parts"]

                try:
                    if not prep["ok"]:
                        raise RuntimeError(prep["error"])
                    scrambled = prep["scrambled"]
                    gt_poses = prep["gt_poses"]
                    pts = prep["pts"]
                    analyses = prep["analyses"]
                    uf_res = prep["uf_res"]
                    anchor = max(analyses.keys(), key=lambda k: analyses[k].area)

                    cfg = RelicWorldConfig(
                        max_steps=args.max_steps if n <= 12 else max(3, args.max_steps - 1),
                        beam_width=6 if n <= 10 else 4,
                        keep=5 if n <= 10 else 4,
                        refine_steps=3,
                        tile_size=280,
                        seed=seed_base + 300000 + idx,
                    )
                    env = RelicWorldEnv(cfg)
                    res = run_episode(
                        env, scrambled, mode=AblationMode.RELICWORLD_FULL,
                        vlm_backend=backend, precomputed_analyses=analyses,
                        solver_cache={"unified_fracture": uf_res},
                    )
                    ev = evaluate_assembly(pts, res["poses"], gt_poses, anchor_key=anchor, align_anchor=True)
                    ev_clean = {k: v for k, v in ev.items() if k != "part_cds"}
                    acts = [h["action_type"] for h in res["history"]]
                    for a in acts:
                        action_counts[a] += 1

                    geometry_pa = float(r["metrics"]["pa"])
                    new_pa = float(ev_clean["pa"])
                    if new_pa > geometry_pa + 1e-6:
                        helped += 1
                        if res["is_out_of_pool"]:
                            oop_wins += 1
                    elif new_pa < geometry_pa - 1e-6:
                        hurt += 1

                    rec = {
                        "idx": idx,
                        "sample_key": sk,
                        "parent": r["parent"],
                        "category": r["category"],
                        "num_parts": n,
                        "bucket": r["bucket"],
                        "route": res["route"],
                        "method": res["selected_method"],
                        "source_action": res["source_action"],
                        "geometry_pa": geometry_pa,
                        "metrics": ev_clean,
                        "is_out_of_pool": bool(res["is_out_of_pool"]),
                        "steps_used": int(res["steps_used"]),
                        "vlm_calls_used": int(res["vlm_calls_used"]),
                        "actions": acts,
                        "seconds": float(time.perf_counter() - tc),
                    }
                except Exception as e:
                    rec = {
                        "idx": idx,
                        "sample_key": sk,
                        "parent": r["parent"],
                        "category": r["category"],
                        "num_parts": n,
                        "bucket": r["bucket"],
                        "route": "fallback_geometry_err",
                        "method": r["method"],
                        "geometry_pa": float(r["metrics"]["pa"]),
                        "metrics": r["metrics"],
                        "is_out_of_pool": False,
                        "steps_used": 0,
                        "vlm_calls_used": 0,
                        "actions": [],
                        "error": str(e),
                        "seconds": float(time.perf_counter() - tc),
                    }

                done_map[sk] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()

                if s_i % 25 == 0 or s_i == len(todo_slow):
                    all_now = list(done_map.values())
                    cur_pa = float(np.mean([x["metrics"]["pa"] for x in all_now]))
                    cur_sr = float(np.mean([x["metrics"]["sr"] for x in all_now]))
                    el = time.perf_counter() - t0
                    eta_m = (len(todo_slow) - s_i) / max(s_i / max(el, 1e-6), 1e-6) / 60.0
                    print(
                        f"  [{args.subset} slow {s_i:4d}/{len(todo_slow)}] overall_PA={cur_pa:5.2f}% "
                        f"SR={cur_sr:5.2f}% | helped={helped}(oop={oop_wins}) hurt={hurt} | ETA {eta_m:.1f}m",
                        flush=True,
                    )

    final_records = [done_map[r["sample_key"]] for r in my_geometry_recs]
    geometry_sum = summarize(my_geometry_recs)
    bw_sum = summarize(final_records)
    act_hist = Counter(a for r in final_records for a in r.get("actions", []))

    report = {
        "subset": args.subset,
        "shard_id": args.shard_id,
        "num_shards": args.num_shards,
        "n_total": len(final_records),
        "geometry_stage1": geometry_sum["overall"],
        "relicagents_v2": bw_sum["overall"],
        "delta_pa_vs_geometry": float(bw_sum["overall"]["pa"] - geometry_sum["overall"]["pa"]),
        "delta_sr_vs_geometry": float(bw_sum["overall"]["sr"] - geometry_sum["overall"]["sr"]),
        "helped_vs_geometry": sum(1 for r in final_records if r["metrics"]["pa"] > r["geometry_pa"] + 1e-6),
        "hurt_vs_geometry": sum(1 for r in final_records if r["metrics"]["pa"] < r["geometry_pa"] - 1e-6),
        "oop_adopted": sum(1 for r in final_records if r.get("is_out_of_pool")),
        "action_histogram": dict(act_hist),
        "by_bucket": bw_sum["by_bucket"],
        "by_category": bw_sum["by_category"],
        "wall_seconds": float(time.perf_counter() - t0),
    }
    (args.out_dir / f"{args.subset}_v2_summary{shard_suffix}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== OFFICIAL VAL COMPLETE ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "by_category"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
