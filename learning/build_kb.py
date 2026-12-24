"""Build, cross-object admit, and dev_val-verify Executable Knowledge Base strictly on official train.

Zero access to official val. Runs across multi-core CPU workers on DLServer1.
Splits 240 distinct official train mother objects into:
  - kb_dev  (160 parents): fits pairwise relative-gain & composition-gain models
  - kb_gate (50 parents):  disjoint mother-object admission gate (kb_admit.py)
  - dev_val (30 parents):  disjoint unseen-parent Table 4 ablation verification
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]

from geometry.fracture_patches import analyze_assembly, extract_object_descriptor
from geometry.kb_admit import run_admission_gate
from geometry.knowledge_base import ALL_SOLVER_IDS, ExecutableKnowledgeBase
from geometry.pipeline_v2 import PipelineConfig, run_bronze_pipeline, select_from_pool
from geometry.scalable_graph import assemble_pose_graph
from geometry.solver_families import merge_edge_maps, run_solver_family
from evaluation.brb_eval import (
    decompose_transfer_failure,
    evaluate_assembly,
    load_case_meshes,
    sample_part_points,
    scramble_case,
)

from configs.paths import BASE, BREAKING_BAD
BRB_BASE = BREAKING_BAD
BUCKETS = [("2_4", 2, 4), ("5_8", 5, 8), ("9_12", 9, 12), ("13_20", 13, 20)]

TABLE4_CONFIGS = [
    ("1_no_kb",         PipelineConfig(kb_mode="none",     perception_mode="active", review_mode="multi",  enable_cross_family=False, enable_rollback=True)),
    ("2_programs_only", PipelineConfig(kb_mode="programs", perception_mode="active", review_mode="multi",  enable_cross_family=False, enable_rollback=True)),
    ("3_full_kb",       PipelineConfig(kb_mode="full",     perception_mode="active", review_mode="multi",  enable_cross_family=False, enable_rollback=True)),
    ("4_random_obs",    PipelineConfig(kb_mode="full",     perception_mode="random", review_mode="multi",  enable_cross_family=True,  enable_rollback=True)),
    ("5_fixed_obs",     PipelineConfig(kb_mode="full",     perception_mode="fixed",  review_mode="multi",  enable_cross_family=True,  enable_rollback=True)),
    ("6_active_obs",    PipelineConfig(kb_mode="full",     perception_mode="active", review_mode="multi",  enable_cross_family=True,  enable_rollback=True)),
    ("7_single_role",   PipelineConfig(kb_mode="full",     perception_mode="active", review_mode="single", enable_cross_family=True,  enable_rollback=True)),
    ("8_multi_role",    PipelineConfig(kb_mode="full",     perception_mode="active", review_mode="multi",  enable_cross_family=True,  enable_rollback=True)),
    ("9_no_cross_fam",  PipelineConfig(kb_mode="full",     perception_mode="active", review_mode="multi",  enable_cross_family=False, enable_rollback=True)),
    ("10_no_rollback",  PipelineConfig(kb_mode="full",     perception_mode="active", review_mode="multi",  enable_cross_family=True,  enable_rollback=False)),
    ("11_full_system",  PipelineConfig(kb_mode="full",     perception_mode="active", review_mode="multi",  enable_cross_family=True,  enable_rollback=True)),
]


def _load_split_list(name: str):
    return [l.strip() for l in (BRB_BASE / "data_split" / name).read_text().splitlines() if l.strip()]


def sample_train_cohort(seed: int = 20261219):
    """Sample 240 distinct official train mother objects (160 Everyday + 80 Artifact), 0 val overlap."""
    rng = random.Random(seed)
    ev_train = _load_split_list("everyday.train.txt")
    ev_val = set(_load_split_list("everyday.val.txt"))
    ar_train = _load_split_list("artifact.train.txt")
    ar_val = set(_load_split_list("artifact.val.txt"))
    assert set(ev_train).isdisjoint(ev_val)
    assert set(ar_train).isdisjoint(ar_val)

    def pick_frac(pdir: Path, b):
        _, lo, hi = b
        cands = []
        for sub in sorted(pdir.iterdir()):
            if not sub.is_dir():
                continue
            objs = sorted(sub.glob("piece_*.obj"))
            if lo <= len(objs) <= hi:
                cands.append((sub.name, [str(o.relative_to(BRB_BASE)) for o in objs]))
        return rng.choice(cands) if cands else None

    # Round-robin across Everyday categories
    by_cat = defaultdict(list)
    for p in ev_train:
        by_cat[p.split("/")[1]].append(p)
    for c in by_cat:
        rng.shuffle(by_cat[c])
    ev_pool = []
    idx = 0
    while len(ev_pool) < len(ev_train):
        added = False
        for c in sorted(by_cat):
            if idx < len(by_cat[c]):
                ev_pool.append(by_cat[c][idx])
                added = True
        if not added:
            break
        idx += 1
    ar_pool = list(ar_train)
    rng.shuffle(ar_pool)

    cases = []
    used = set()

    def collect(domain, pool, n_dev, n_gate, n_val, val_set):
        tot = n_dev + n_gate + n_val
        picked = []
        bi = 0
        for parent in pool:
            if len(picked) >= tot:
                break
            if parent in used or parent in val_set:
                continue
            pdir = BRB_BASE / parent
            if not pdir.is_dir():
                continue
            chosen = None
            cb = None
            for sh in range(len(BUCKETS)):
                b = BUCKETS[(bi + sh) % len(BUCKETS)]
                res = pick_frac(pdir, b)
                if res is not None:
                    chosen, cb = res, b[0]
                    break
            if chosen is None:
                continue
            used.add(parent)
            picked.append((parent, chosen[0], chosen[1], cb))
            bi += 1

        # Stratified assignment to kb_dev, kb_gate, dev_val
        by_b = defaultdict(list)
        for item in picked:
            by_b[item[3]].append(item)
        g_dev, g_gate, g_val = [], [], []
        for bname, _, _ in BUCKETS:
            items = by_b[bname]
            rng.shuffle(items)
            nv = round(len(items) * n_val / tot)
            ng = round(len(items) * n_gate / tot)
            g_val.extend(items[:nv])
            g_gate.extend(items[nv:nv + ng])
            g_dev.extend(items[nv + ng:])
        while len(g_val) > n_val:
            g_dev.append(g_val.pop())
        while len(g_gate) > n_gate:
            g_dev.append(g_gate.pop())
        while len(g_val) < n_val and g_dev:
            g_val.append(g_dev.pop())
        while len(g_gate) < n_gate and g_dev:
            g_gate.append(g_dev.pop())

        for sp, grp in [("kb_dev", g_dev), ("kb_gate", g_gate), ("dev_val", g_val)]:
            for parent, frac, files, bname in grp:
                assert parent not in val_set
                cases.append({
                    "case_id": f"{domain}_{sp}_{len(cases):03d}",
                    "domain": domain,
                    "split": sp,
                    "parent": parent,
                    "category": parent.split("/")[1] if domain == "everyday" else "artifact",
                    "fracture": frac,
                    "bucket": bname,
                    "num_parts": len(files),
                    "files": files,
                })

    collect("everyday", ev_pool, 106, 34, 20, ev_val)
    collect("artifact", ar_pool, 54, 16, 10, ar_val)

    # Assert strict mother-object disjointness across all three splits & official val
    p_dev = {c["parent"] for c in cases if c["split"] == "kb_dev"}
    p_gate = {c["parent"] for c in cases if c["split"] == "kb_gate"}
    p_val = {c["parent"] for c in cases if c["split"] == "dev_val"}
    assert p_dev.isdisjoint(p_gate) and p_dev.isdisjoint(p_val) and p_gate.isdisjoint(p_val)
    assert (p_dev | p_gate | p_val).isdisjoint(ev_val | ar_val)
    return cases


def _eval_pool(pts, cands, gt_poses, anchor):
    if not cands:
        return {
            "top1": {"pa": 0.0, "sr": 0.0, "rmse_r": 180.0, "geodesic_r": 180.0, "rmse_t": 100.0, "cd": 1000.0},
            "oracle": {"pa": 0.0, "sr": 0.0, "rmse_r": 180.0, "geodesic_r": 180.0, "rmse_t": 100.0, "cd": 1000.0},
            "n_cands": 0,
        }
    scores = [evaluate_assembly(pts, c["poses"], gt_poses, anchor_key=anchor, align_anchor=True) for c in cands]
    top1 = {k: v for k, v in scores[0].items() if k != "part_cds"}
    best = max(scores, key=lambda s: (s["sr"], s["pa"], -s["cd"]))
    oracle = {k: v for k, v in best.items() if k != "part_cds"}
    return {"top1": top1, "oracle": oracle, "n_cands": len(cands)}


def run_kb_matrix_case(args_tuple):
    idx, c = args_tuple
    t0 = time.perf_counter()
    meshes = load_case_meshes(BRB_BASE, c["files"])
    scrambled, gt_poses, _ = scramble_case(meshes, seed=10000 + idx)
    pts = sample_part_points(scrambled, n_points=800, seed=20000 + idx)
    analyses = analyze_assembly(scrambled, seed=30000 + idx)
    phi = extract_object_descriptor(analyses)
    anchor = max(analyses.keys(), key=lambda k: analyses[k].area)

    solvers_out = {}
    edge_maps = {}
    all_pool = []
    for sid in ALL_SOLVER_IDS:
        cands, em, sec = run_solver_family(sid, analyses, seed=40000 + idx, beam_width=6, keep=5, refine_steps=3)
        edge_maps[sid] = em
        all_pool.extend(cands)
        ev = _eval_pool(pts, cands, gt_poses, anchor)
        ev["seconds"] = sec
        ev["edge_pairs"] = len(em)
        solvers_out[sid] = ev

    # Measure pairwise composition lift of each secondary solver composed with planar_se2!
    for sid in ALL_SOLVER_IDS:
        if sid == "planar_se2":
            continue
        t_c = time.perf_counter()
        comp_em = merge_edge_maps([edge_maps["planar_se2"], edge_maps[sid]], analyses, keep_per_pair=8)
        comp_cands = assemble_pose_graph(
            analyses, comp_em, anchor=anchor, beam_width=6, keep=5, refine_steps=3, method_name=f"planar_se2+{sid}"
        )
        ev_c = _eval_pool(pts, comp_cands, gt_poses, anchor)
        ev_c["seconds"] = float(time.perf_counter() - t_c)
        solvers_out[f"planar_se2+{sid}"] = ev_c
        all_pool.extend(comp_cands)

    ev_union = _eval_pool(pts, all_pool, gt_poses, anchor)
    return {
        "idx": idx,
        "case_id": c["case_id"],
        "split": c["split"],
        "domain": c["domain"],
        "parent": c["parent"],
        "category": c["category"],
        "bucket": c["bucket"],
        "num_parts": c["num_parts"],
        "total_seconds": float(time.perf_counter() - t0),
        "phi": phi,
        "solvers": solvers_out,
        "union_oracle": ev_union["oracle"],
    }


def run_dev_val_ablation_case(args_tuple):
    idx, c, kb_path_str = args_tuple
    kb = ExecutableKnowledgeBase.load(Path(kb_path_str))
    meshes = load_case_meshes(BRB_BASE, c["files"])
    scrambled, gt_poses, _ = scramble_case(meshes, seed=50000 + idx)
    pts = sample_part_points(scrambled, n_points=800, seed=60000 + idx)
    t_an = time.perf_counter()
    analyses = analyze_assembly(scrambled, seed=70000 + idx)
    an_sec = time.perf_counter() - t_an
    anchor = max(analyses.keys(), key=lambda k: analyses[k].area)

    cfg_cache = {}
    solver_cache = {}
    rows = {}
    union_pool = []
    full_res = None

    for name, cfg in TABLE4_CONFIGS:
        key = (cfg.kb_mode, cfg.perception_mode, cfg.review_mode, cfg.enable_cross_family, cfg.enable_rollback)
        if key not in cfg_cache:
            cfg_run = PipelineConfig(
                kb_mode=cfg.kb_mode,
                perception_mode=cfg.perception_mode,
                review_mode=cfg.review_mode,
                enable_cross_family=cfg.enable_cross_family,
                enable_rollback=cfg.enable_rollback,
                beam_width=6, keep=5, refine_steps=3, seed=80000 + idx,
            )
            res = run_bronze_pipeline(scrambled, kb, cfg_run, precomputed_analyses=analyses, solver_cache=solver_cache)
            ev = evaluate_assembly(pts, res["poses"], gt_poses, anchor_key=anchor, align_anchor=True)
            cov = _eval_pool(pts, res["all_pool"], gt_poses, anchor)["oracle"]
            cfg_cache[key] = {
                "rmse_r": ev["rmse_r"], "geodesic_r": ev["geodesic_r"], "rmse_t": ev["rmse_t"],
                "pa": ev["pa"], "cd": ev["cd"], "sr": ev["sr"],
                "pool_oracle_pa": cov["pa"], "pool_oracle_sr": cov["sr"],
                "seconds": res["seconds"] + an_sec,
                "verdict": res["verdict"], "method": res["selected_method"],
            }
            union_pool.extend(res["all_pool"])
            if name == "11_full_system":
                full_res = res
        rows[name] = cfg_cache[key]

    union_orac = _eval_pool(pts, union_pool, gt_poses, anchor)["oracle"]
    fs = rows["11_full_system"]
    return {
        "idx": idx,
        "case_id": c["case_id"],
        "domain": c["domain"],
        "category": c["category"],
        "bucket": c["bucket"],
        "num_parts": c["num_parts"],
        "rows": rows,
        "union_oracle": union_orac,
        "decomp_sr": {"B": union_orac["sr"] >= 99.9, "R": fs["pool_oracle_sr"] >= 99.9, "Y": fs["sr"] >= 99.9},
        "decomp_pa80": {"B": union_orac["pa"] >= 80.0, "R": fs["pool_oracle_pa"] >= 80.0, "Y": fs["pa"] >= 80.0},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out-dir", type=Path, default=PROJECT / "outputs/kb")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    cases = sample_train_cohort(seed=20261219)
    (args.out_dir / "cohort_manifest.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")

    kb_cases = [c for c in cases if c["split"] in ("kb_dev", "kb_gate")]
    val_cases = [c for c in cases if c["split"] == "dev_val"]
    print(f"Sampled {len(cases)} official-train parents: kb_dev={sum(c['split']=='kb_dev' for c in cases)}, "
          f"kb_gate={sum(c['split']=='kb_gate' for c in cases)}, dev_val={len(val_cases)}", flush=True)

    # Phase 1: Parallel 5-solver + composition matrix on kb_dev + kb_gate (210 train cases)
    kb_records = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_kb_matrix_case, (i, c)): c for i, c in enumerate(kb_cases, 1)}
        done = 0
        for fut in as_completed(futs):
            rec = fut.result()
            kb_records.append(rec)
            done += 1
            if done % 20 == 0 or done == len(kb_cases):
                print(f"  [KB Matrix {done:3d}/{len(kb_cases)}] elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    kb_records.sort(key=lambda r: r["idx"])
    dev_recs = [r for r in kb_records if r["split"] == "kb_dev"]
    gate_recs = [r for r in kb_records if r["split"] == "kb_gate"]
    (args.out_dir / "kb_matrix_records.json").write_text(json.dumps(kb_records, indent=2), encoding="utf-8")

    # Print solver comparison on kb_dev + kb_gate
    print("\n=== 210 OFFICIAL-TRAIN SOLVER MATRIX ===", flush=True)
    for sid in ALL_SOLVER_IDS + [f"planar_se2+{s}" for s in ALL_SOLVER_IDS if s != "planar_se2"]:
        pa = float(np.mean([r["solvers"][sid]["top1"]["pa"] for r in kb_records]))
        ora = float(np.mean([r["solvers"][sid]["oracle"]["pa"] for r in kb_records]))
        sr = float(np.mean([r["solvers"][sid]["top1"]["sr"] for r in kb_records]))
        cd = float(np.mean([r["solvers"][sid]["top1"]["cd"] for r in kb_records]))
        sec = float(np.mean([r["solvers"][sid]["seconds"] for r in kb_records]))
        print(f"  {sid:26s} | PA={pa:5.2f}% (orac {ora:5.2f}%) SR={sr:5.2f}% CD={cd:6.2f} {sec:4.1f}s", flush=True)
    print(f"  {'UNION ORACLE':26s} | PA={np.mean([r['union_oracle']['pa'] for r in kb_records]):5.2f}% SR={np.mean([r['union_oracle']['sr'] for r in kb_records]):5.2f}%", flush=True)

    # Phase 2: Cross-Mother-Object Admission Gate -> Freeze knowledge_base.json
    kb_path = args.out_dir / "knowledge_base.json"
    report_path = args.out_dir / "admission_report.json"
    adm = run_admission_gate(
        dev_recs, gate_recs,
        base_solver="planar_se2",
        save_kb_path=kb_path,
        save_report_path=report_path,
    )
    kb_sha = hashlib.sha256(kb_path.read_bytes()).hexdigest()
    print(f"\n=== ADMISSION GATE COMPLETE (KB SHA256={kb_sha[:16]}) ===", flush=True)
    print(json.dumps(adm["admission"], indent=2, ensure_ascii=False), flush=True)

    # Phase 3: Disjoint dev_val Table 4 Ablations (30 unseen official-train parents)
    val_records = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(val_cases))) as ex:
        futs = {ex.submit(run_dev_val_ablation_case, (i, c, str(kb_path))): c for i, c in enumerate(val_cases, 1)}
        for fut in as_completed(futs):
            val_records.append(fut.result())
    val_records.sort(key=lambda r: r["idx"])

    table4 = {}
    print("\n=== DEV_VAL (30 UNSEEN TRAIN PARENTS) TABLE 4 ABLATION ===", flush=True)
    for name, _ in TABLE4_CONFIGS:
        vs = [r["rows"][name] for r in val_records]
        row = {
            "rmse_r": float(np.mean([v["rmse_r"] for v in vs])),
            "rmse_t": float(np.mean([v["rmse_t"] for v in vs])),
            "pa": float(np.mean([v["pa"] for v in vs])),
            "cd": float(np.mean([v["cd"] for v in vs])),
            "sr": float(np.mean([v["sr"] for v in vs])),
            "cand_cov_sr": float(np.mean([v["pool_oracle_sr"] for v in vs])),
            "cand_cov_pa": float(np.mean([v["pool_oracle_pa"] for v in vs])),
            "sec_per_case": float(np.mean([v["seconds"] for v in vs])),
        }
        table4[name] = row
        print(
            f"  {name:18s} | PA={row['pa']:5.2f}% SR={row['sr']:5.2f}% "
            f"RMSE(R)={row['rmse_r']:5.2f} RMSE(T)={row['rmse_t']:5.2f} CD={row['cd']:6.2f} "
            f"Cov(PA)={row['cand_cov_pa']:5.2f}% Cov(SR)={row['cand_cov_sr']:5.2f}% ({row['sec_per_case']:4.1f}s)",
            flush=True,
        )

    by_bucket = {}
    for b in ["2_4", "5_8", "9_12", "13_20"]:
        sub = [r["rows"]["11_full_system"] for r in val_records if r["bucket"] == b]
        if sub:
            by_bucket[b] = {
                "n": len(sub),
                "pa": float(np.mean([v["pa"] for v in sub])),
                "sr": float(np.mean([v["sr"] for v in sub])),
                "cd": float(np.mean([v["cd"] for v in sub])),
                "cov_pa": float(np.mean([v["pool_oracle_pa"] for v in sub])),
            }
    by_domain = {}
    for dom in ["everyday", "artifact"]:
        sub = [r["rows"]["11_full_system"] for r in val_records if r["domain"] == dom]
        if sub:
            by_domain[dom] = {
                "n": len(sub),
                "pa": float(np.mean([v["pa"] for v in sub])),
                "sr": float(np.mean([v["sr"] for v in sub])),
                "rmse_r": float(np.mean([v["rmse_r"] for v in sub])),
                "rmse_t": float(np.mean([v["rmse_t"] for v in sub])),
                "cd": float(np.mean([v["cd"] for v in sub])),
            }

    summary = {
        "kb_sha256": kb_sha,
        "wall_seconds": float(time.perf_counter() - t_start),
        "table4": table4,
        "by_domain": by_domain,
        "by_bucket": by_bucket,
        "transfer_sr": decompose_transfer_failure([r["decomp_sr"] for r in val_records]),
        "transfer_pa80": decompose_transfer_failure([r["decomp_pa80"] for r in val_records]),
    }
    (args.out_dir / "dev_val_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== BY DOMAIN ===", json.dumps(by_domain, indent=2), flush=True)
    print("=== BY BUCKET ===", json.dumps(by_bucket, indent=2), flush=True)
    print(f"Total wall time: {summary['wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
