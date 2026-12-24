"""100% Isomorphic Stage 2 Swap-Ranking QLoRA Trainer on REAL Stage 1 Hard Candidate Pairs.

Eliminates ALL three failure modes discovered in the earlier Artifact Stage 2 forensic audit:
  1. 100% identical image layout (1 unified 4-view global+seam board via core.stage2_vlm.render_isomorphic_pair)
     and exact identical prompts (build_isomorphic_inputs) between training and inference.
  2. Trains on REAL Stage 1 candidate pairs mined strictly from single-subset official `train`
     (where PA_winner - PA_loser >= 15%), NOT synthetic GT explosions.
  3. Strict single-subset mother-object isolation (0 overlap between train, holdout, and official val).

Works both locally (on dev_data with Qwen3-VL-2B) and on DLServer1 (on full official train with Qwen3-VL-8B NF4).
"""
from __future__ import annotations

import os
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]

from geometry.active_perception import evaluate_global_layout_physics
from geometry.fracture_patches import analyze_assembly
from geometry.knowledge_base import ExecutableKnowledgeBase
from geometry.pipeline_v2 import PipelineConfig, run_bronze_pipeline
from geometry.stage2_vlm import build_isomorphic_inputs, render_isomorphic_pair
from evaluation.brb_eval import evaluate_assembly, load_case_meshes, sample_part_points, scramble_case


def _mine_one_case(args_tuple):
    idx, c, data_base_str, kb_path_str, img_dir_str, split_name = args_tuple
    data_base = Path(data_base_str)
    kb_path = Path(kb_path_str)
    kb = ExecutableKnowledgeBase.load(kb_path) if kb_path.is_file() else ExecutableKnowledgeBase()
    meshes = load_case_meshes(data_base, c["files"])
    scrambled, gt_poses, _ = scramble_case(meshes, seed=11000 + idx)
    pts = sample_part_points(scrambled, n_points=800, seed=12000 + idx)
    analyses = analyze_assembly(scrambled, seed=13000 + idx)
    anchor = max(analyses.keys(), key=lambda k: analyses[k].area)

    n = c["num_parts"]
    cfg = PipelineConfig(
        kb_mode="full", perception_mode="active", review_mode="multi",
        enable_cross_family=True, enable_rollback=True,
        beam_width=6 if n <= 10 else 4, keep=5 if n <= 10 else 4,
        refine_steps=3, max_revisions=2 if n <= 12 else 1, seed=14000 + idx,
    )
    res = run_bronze_pipeline(scrambled, kb, cfg, precomputed_analyses=analyses)
    pool = res["all_pool"]
    if len(pool) < 2:
        return []

    # Score every real Stage 1 candidate against GT (STRICTLY train-only mining!)
    scored = []
    for ci, cand in enumerate(pool):
        ev = evaluate_assembly(pts, cand["poses"], gt_poses, anchor_key=anchor, align_anchor=True)
        ph = cand.get("physics") or evaluate_global_layout_physics(analyses, cand["poses"])
        scored.append((ev["pa"], ph["utility"], ci, cand, ph))
    scored.sort(key=lambda x: -x[0])

    # Pick up to 2 maximally informative real hard pairs: PA_good - PA_bad >= 15.0%
    img_dir = Path(img_dir_str)
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(15000 + idx)
    best_pa, best_u, _, best_c, best_ph = scored[0]

    # Prefer hard negatives (high physical utility despite lower PA!)
    negs = [x for x in scored[1:] if (best_pa - x[0]) >= 15.0]
    if not negs:
        return []
    negs.sort(key=lambda x: -x[1])  # hardest physical distractors first!

    records = []
    for p_idx, (bad_pa, bad_u, _, bad_c, bad_ph) in enumerate(negs[:2]):
        good_top_0 = bool(rng.integers(0, 2) == 0)
        for flip in (0, 1):
            gt_top = good_top_0 if flip == 0 else (not good_top_0)
            if gt_top:
                im, spair = render_isomorphic_pair(analyses, best_c["poses"], bad_c["poses"], phys_top=best_ph, phys_bot=bad_ph, seed=idx + p_idx)
                lbl = "A"
            else:
                im, spair = render_isomorphic_pair(analyses, bad_c["poses"], best_c["poses"], phys_top=bad_ph, phys_bot=best_ph, seed=idx + p_idx)
                lbl = "B"
            fname = f"{split_name}_{c['case_id']}_p{p_idx}_f{flip}.png"
            out_p = img_dir / fname
            im.save(out_p)
            records.append({
                "split": split_name,
                "parent": c["parent"],
                "case_id": c["case_id"],
                "pair_idx": p_idx,
                "flip": flip,
                "label": lbl,
                "pa_good": float(best_pa),
                "pa_bad": float(bad_pa),
                "phys_margin": float(best_u - bad_u),
                "seam_pair": list(spair),
                "image": fname,
            })
    return records


def evaluate_pairs(model, proc, ids, pairs, img_dir: Path, torch_mod):
    model.eval()
    swap_ok = both_ok = same_let = 0
    with torch_mod.inference_mode():
        for key in sorted(pairs):
            rr = pairs[key]
            ls = []
            for flip in (0, 1):
                im = Image.open(img_dir / rr[flip]["image"]).convert("RGB")
                batch = build_isomorphic_inputs(proc, im)
                with torch_mod.autocast("cuda", dtype=torch_mod.bfloat16):
                    lg = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float().tolist()
                ls.append(lg)
            a0 = "A" if ls[0][0] >= ls[0][1] else "B"
            a1 = "A" if ls[1][0] >= ls[1][1] else "B"
            if a0 == a1:
                same_let += 1
            if a0 == rr[0]["label"] and a1 == rr[1]["label"]:
                both_ok += 1
            margin = (ls[0][0] - ls[0][1]) - (ls[1][0] - ls[1][1])
            pred = "A" if margin >= 0.0 else "B"
            if pred == rr[0]["label"]:
                swap_ok += 1
    n = max(1, len(pairs))
    return {
        "n_pairs": len(pairs),
        "swap_acc_pct": 100.0 * swap_ok / n,
        "both_correct_pct": 100.0 * both_ok / n,
        "same_letter_pct": 100.0 * same_let / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["everyday", "artifact"], required=True)
    ap.add_argument("--manifest", type=Path, required=True, help="Train-only cohort manifest JSON")
    ap.add_argument("--data-base", type=Path, required=True)
    ap.add_argument("--kb", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--use-nf4", action="store_true", help="Use NF4 4-bit quantization (for 8B on 4090)")
    ap.add_argument("--mine-only", action="store_true", help="Only mine real Stage 1 pairs without GPU training")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = args.out_dir / "images"
    raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = raw_manifest["cases"] if isinstance(raw_manifest, dict) and "cases" in raw_manifest else raw_manifest
    dom_cases = [c for c in cases if c["domain"] == args.subset]

    # Split strictly by mother object into train (80%) and holdout (20%)
    parents = sorted({c["parent"] for c in dom_cases})
    rng = random.Random(20261219)
    rng.shuffle(parents)
    n_ho = max(2, int(round(0.20 * len(parents))))
    ho_parents = set(parents[:n_ho])
    tr_parents = set(parents[n_ho:])
    assert tr_parents.isdisjoint(ho_parents)

    tasks = []
    for idx, c in enumerate(dom_cases, 1):
        sp = "holdout" if c["parent"] in ho_parents else "train"
        tasks.append((idx, c, str(args.data_base), str(args.kb), str(img_dir), sp))

    t0 = time.perf_counter()
    all_recs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_mine_one_case, t) for t in tasks]
        for fut in as_completed(futs):
            all_recs.extend(fut.result())

    (args.out_dir / "mined_pairs.json").write_text(json.dumps(all_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    tr_pairs, ho_pairs = {}, {}
    for r in all_recs:
        key = (r["case_id"], r["pair_idx"])
        tgt = tr_pairs if r["split"] == "train" else ho_pairs
        tgt.setdefault(key, {})[r["flip"]] = r
    tr_pairs = {k: v for k, v in tr_pairs.items() if 0 in v and 1 in v}
    ho_pairs = {k: v for k, v in ho_pairs.items() if 0 in v and 1 in v}
    print(f"Mined real Stage 1 pairs ({args.subset}): train={len(tr_pairs)}, holdout={len(ho_pairs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    if args.mine_only or not tr_pairs:
        return

    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    from peft import LoraConfig, get_peft_model

    proc = AutoProcessor.from_pretrained(str(args.weights), local_files_only=True)
    if args.use_nf4:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        base = Qwen3VLForConditionalGeneration.from_pretrained(str(args.weights), local_files_only=True, quantization_config=qcfg, device_map={"": 0}, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    else:
        base = Qwen3VLForConditionalGeneration.from_pretrained(str(args.weights), local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16, attn_implementation="sdpa")

    ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in "AB"]
    base_ho = evaluate_pairs(base, proc, ids, ho_pairs, img_dir, torch) if ho_pairs else {}
    print("Base holdout:", base_ho, flush=True)

    lcfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.05, bias="none")
    model = get_peft_model(base, lcfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    keys_tr = sorted(tr_pairs)
    model.train()
    for ep in range(args.epochs):
        rng.shuffle(keys_tr)
        losses = []
        opt.zero_grad()
        for step, k in enumerate(keys_tr, 1):
            rr = tr_pairs[k]
            im0 = Image.open(img_dir / rr[0]["image"]).convert("RGB")
            im1 = Image.open(img_dir / rr[1]["image"]).convert("RGB")
            b0 = build_isomorphic_inputs(proc, im0)
            b1 = build_isomorphic_inputs(proc, im1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                l0 = model(**b0, use_cache=False, logits_to_keep=1).logits[0, -1, ids]
                l1 = model(**b1, use_cache=False, logits_to_keep=1).logits[0, -1, ids]
                y0 = torch.tensor(0 if rr[0]["label"] == "A" else 1, device="cuda")
                y1 = torch.tensor(0 if rr[1]["label"] == "A" else 1, device="cuda")
                # Combined single-image CE + order-counterbalanced differential margin loss
                ce = 0.5 * (F.cross_entropy(l0.unsqueeze(0), y0.unsqueeze(0)) + F.cross_entropy(l1.unsqueeze(0), y1.unsqueeze(0)))
                sign = 1.0 if rr[0]["label"] == "A" else -1.0
                diff = sign * ((l0[0] - l0[1]) - (l1[0] - l1[1]))
                margin_loss = F.softplus(-diff)
                loss = (0.5 * ce + 0.5 * margin_loss) / 4.0
            loss.backward()
            losses.append(float(loss.item() * 4.0))
            if step % 4 == 0 or step == len(keys_tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
        print(f"Epoch {ep+1}/{args.epochs}: mean_loss={np.mean(losses):.4f}", flush=True)

    ad_ho = evaluate_pairs(model, proc, ids, ho_pairs, img_dir, torch) if ho_pairs else {}
    print("Adapter holdout:", ad_ho, flush=True)
    ad_dir = args.out_dir / "adapter"
    model.save_pretrained(str(ad_dir))
    summary = {
        "subset": args.subset,
        "train_pairs": len(tr_pairs),
        "holdout_pairs": len(ho_pairs),
        "base_holdout": base_ho,
        "adapter_holdout": ad_ho,
        "adapter_dir": str(ad_dir),
        "isomorphic_contract": "core.stage2_vlm.render_isomorphic_pair + build_isomorphic_inputs",
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
