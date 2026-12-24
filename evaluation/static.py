"""100% Isomorphic Stage 2 Local VLM Inference (Matches train_stage2_isomorphic.py Byte-for-Byte).

Reads Stage 1 CPU jsonl (with isomorphic 4-view escalation PNGs), loads local VLM + optional
single-subset QLoRA adapter ONCE, computes order-counterbalanced logits using the EXACT same
`core.stage2_vlm.build_isomorphic_inputs`, and applies `decide_with_abstention` (only switching
when order-consistent, above calibrated margin, and outlier-safe).
"""
from __future__ import annotations

import os
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]

from geometry.stage2_vlm import build_isomorphic_inputs, decide_with_abstention


def summarize(records):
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
        }

    out = {"overall": agg(records), "by_bucket": {}}
    for b in ["2_4", "5_8", "9_12", "13_20"]:
        sub = [r for r in records if r["bucket"] == b]
        if sub:
            out["by_bucket"][b] = agg(sub)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-jsonl", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", type=str, default="stage2_iso")
    ap.add_argument("--margin-thresh", type=float, default=0.65)
    ap.add_argument("--use-nf4", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(l) for l in args.cpu_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    pre_summary = summarize(records)
    esc_recs = [r for r in records if r.get("escalated") is not None]
    print(f"Loaded {len(records)} records, {len(esc_recs)} escalated ({100*len(esc_recs)/max(1,len(records)):.1f}%)", flush=True)

    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    t_load = time.perf_counter()
    proc = AutoProcessor.from_pretrained(str(args.weights), local_files_only=True)
    if args.use_nf4:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
        base = Qwen3VLForConditionalGeneration.from_pretrained(str(args.weights), local_files_only=True, quantization_config=qcfg, device_map={"": 0}, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    else:
        base = Qwen3VLForConditionalGeneration.from_pretrained(str(args.weights), local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16, attn_implementation="sdpa")

    if args.adapter is not None and (args.adapter / "adapter_model.safetensors").is_file():
        from peft import PeftModel
        model = PeftModel.from_pretrained(base, str(args.adapter), is_trainable=False).eval()
        has_adapter = True
    else:
        model = base.eval()
        has_adapter = False

    ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in "AB"]
    load_sec = time.perf_counter() - t_load

    t_inf = time.perf_counter()
    switched = helped = hurt = oc_count = 0
    logits_out = []

    with torch.inference_mode():
        for i, r in enumerate(esc_recs, 1):
            esc = r["escalated"]
            im_fwd = Image.open(args.cpu_jsonl.parent / esc["iso_img_fwd"]).convert("RGB")
            im_rev = Image.open(args.cpu_jsonl.parent / esc["iso_img_rev"]).convert("RGB")
            bf = build_isomorphic_inputs(proc, im_fwd)
            br = build_isomorphic_inputs(proc, im_rev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lf = model(**bf, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float().tolist()
                lr = model(**br, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float().tolist()

            dec = decide_with_abstention(
                lf, lr,
                phys_margin=float(esc["phys_margin"]),
                inc_outlier=float(esc.get("inc_outlier", 0.0)),
                alt_outlier=float(esc.get("alt_outlier", 0.0)),
                vlm_margin_thresh=args.margin_thresh,
            )
            if dec["order_consistent"]:
                oc_count += 1
            if dec["switch"]:
                old_pa = r["metrics"]["pa"]
                new_pa = esc["alt_metrics"]["pa"]
                r["metrics"] = esc["alt_metrics"]
                r["method"] = esc["alt_method"] + "+vlm_iso"
                switched += 1
                if new_pa > old_pa + 1e-6:
                    helped += 1
                elif new_pa < old_pa - 1e-6:
                    hurt += 1
            logits_out.append({"sample_key": r.get("sample_key", r.get("case_id")), "logits_fwd": lf, "logits_rev": lr, **dec})
            if i % 25 == 0 or i == len(esc_recs):
                print(f"  [VLM {i}/{len(esc_recs)}] oc={oc_count} switched={switched} (helped={helped}, hurt={hurt})", flush=True)

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    post_summary = summarize(records)
    out = {
        "prefix": args.prefix,
        "has_adapter": has_adapter,
        "n_total": len(records),
        "n_escalated": len(esc_recs),
        "order_consistent_pct": 100.0 * oc_count / max(1, len(esc_recs)),
        "n_switched": switched,
        "switched_pa_helped": helped,
        "switched_pa_hurt": hurt,
        "model_load_seconds": load_sec,
        "vlm_inference_seconds": float(time.perf_counter() - t_inf),
        "peak_vram_mb": peak_vram_mb,
        "pre_vlm": pre_summary,
        "post_vlm": post_summary,
    }
    (args.out_dir / f"{args.prefix}_logits.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in logits_out) + ("\n" if logits_out else ""),
        encoding="utf-8",
    )
    (args.out_dir / f"{args.prefix}_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"pre_vlm": pre_summary["overall"], "post_vlm": post_summary["overall"], "oc_pct": out["order_consistent_pct"], "switched": switched, "helped": helped, "hurt": hurt}, indent=2))


if __name__ == "__main__":
    main()
