"""Multi-Task Decision-Maker QLoRA Trainer for Qwen3-VL-8B-Instruct on RelicWorld.

Jointly trains ONE single-subset QLoRA adapter (Everyday OR Artifact strictly separated)
across all 3 stages of the RelicWorld decision loop:
  1. observe_decision: When / What / Why to request active observation (zoom / slice / conflict / stop)
  2. repair_decision:  Choosing the winning composable geometric operation from ops.py
  3. verify_decision:  Order-coupled 5-channel A/B verification (adopt vs reject/rollback)

Uses 100% byte-for-byte isomorphic encoders (`build_bw_action_inputs` & `build_bw_compare_inputs`).
"""
from __future__ import annotations

import os
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time

from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from relicworld.agent import build_bw_action_inputs, build_bw_compare_inputs


def eval_action_task(model, proc, recs, img_dir: Path, torch_mod):
    if not recs:
        return {"n": 0, "acc_pct": 0.0, "active_op_recall_pct": 0.0}
    model.eval()
    ok = act_tot = act_ok = 0
    with torch_mod.inference_mode():
        for r in recs:
            imgs = [Image.open(img_dir / fn).convert("RGB") for fn in r["images"]]
            batch = build_bw_action_inputs(proc, imgs, r["prompt"])
            opt_ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in r["options"]]
            with torch_mod.autocast("cuda", dtype=torch_mod.bfloat16):
                lg = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, opt_ids].float().tolist()
            pred = r["options"][int(max(range(len(lg)), key=lambda i: lg[i]))]
            if pred == r["label"]:
                ok += 1
            if r.get("target_action") and r["target_action"] != "COMMIT_AND_STOP":
                act_tot += 1
                if pred == r["label"]:
                    act_ok += 1
    return {
        "n": len(recs),
        "acc_pct": 100.0 * ok / len(recs),
        "active_op_recall_pct": (100.0 * act_ok / act_tot) if act_tot > 0 else 0.0,
    }


def eval_verify_task(model, proc, pairs, img_dir: Path, torch_mod):
    if not pairs:
        return {"n_pairs": 0, "swap_acc_pct": 0.0, "both_correct_pct": 0.0}
    model.eval()
    ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in "AB"]
    swap_ok = both_ok = 0
    with torch_mod.inference_mode():
        for key in sorted(pairs):
            rr = pairs[key]
            ls = []
            for flip in (0, 1):
                rec = rr[flip]
                im = Image.open(img_dir / rec["image"]).convert("RGB")
                batch = build_bw_compare_inputs(proc, im, tuple(rec["seam_pair"]))
                with torch_mod.autocast("cuda", dtype=torch_mod.bfloat16):
                    lg = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, ids].float().tolist()
                ls.append(lg)
            a0 = "A" if ls[0][0] >= ls[0][1] else "B"
            a1 = "A" if ls[1][0] >= ls[1][1] else "B"
            if a0 == rr[0]["label"] and a1 == rr[1]["label"]:
                both_ok += 1
            margin = (ls[0][0] - ls[0][1]) - (ls[1][0] - ls[1][1])
            pred = "A" if margin >= 0.0 else "B"
            if pred == rr[0]["label"]:
                swap_ok += 1
    n = len(pairs)
    return {"n_pairs": n, "swap_acc_pct": 100.0 * swap_ok / n, "both_correct_pct": 100.0 * both_ok / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-json", type=Path, required=True)
    ap.add_argument("--img-dir", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--role", choices=["joint", "policy", "verifier"], default="joint",
                    help="Dual-LoRA decoupling (P4.1): train dedicated policy (obs+rep), verifier (ver), or joint")
    ap.add_argument("--balance-repair", action="store_true", help="Class-balance active composable ops vs COMMIT_AND_STOP")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data = json.loads(args.traj_json.read_text(encoding="utf-8"))
    obs_tr = [r for r in data["observe"] if r["split"] == "train"]
    obs_ho = [r for r in data["observe"] if r["split"] == "holdout"]
    rep_tr = [r for r in data["repair"] if r["split"] == "train"]
    rep_ho = [r for r in data["repair"] if r["split"] == "holdout"]

    if args.balance_repair:
        rng_b = random.Random(args.seed + 99)
        rep_act = [r for r in rep_tr if r.get("target_action") != "COMMIT_AND_STOP"]
        rep_stop = [r for r in rep_tr if r.get("target_action") == "COMMIT_AND_STOP"]
        rng_b.shuffle(rep_stop)
        keep_stop = rep_stop[: max(1, int(0.45 * len(rep_act)))]
        rep_tr = rep_act + rep_act + keep_stop
        print(f"[Balance-Repair] active_op={len(rep_act)}x2, stop={len(keep_stop)} -> total rep_tr={len(rep_tr)}", flush=True)

    ver_tr_map, ver_ho_map = defaultdict(dict), defaultdict(dict)
    for r in data["verify"]:
        key = (r["case_id"], r["pair_idx"])
        (ver_ho_map if r["split"] == "holdout" else ver_tr_map)[key][r["flip"]] = r
    ver_tr = [v for v in ver_tr_map.values() if 0 in v and 1 in v]
    ver_ho = {k: v for k, v in ver_ho_map.items() if 0 in v and 1 in v}

    print(
        f"Loaded train: obs={len(obs_tr)}, rep={len(rep_tr)}, ver_pairs={len(ver_tr)} | "
        f"holdout: obs={len(obs_ho)}, rep={len(rep_ho)}, ver_pairs={len(ver_ho)}",
        flush=True,
    )

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    proc = AutoProcessor.from_pretrained(str(args.weights), local_files_only=True)
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        str(args.weights), local_files_only=True, quantization_config=qcfg,
        device_map={"": 0}, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none", task_type="CAUSAL_LM",
    ))
    ab_ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in "AB"]

    pre_eval = {
        "observe": eval_action_task(model, proc, obs_ho, args.img_dir, torch),
        "repair": eval_action_task(model, proc, rep_ho, args.img_dir, torch),
        "verify": eval_verify_task(model, proc, ver_ho, args.img_dir, torch),
    }
    print(f"[Pre-Train Holdout] {pre_eval}", flush=True)

    # Build role-specific training schedule (P4.1: Dual-LoRA eliminates policy-vs-verifier seesaw!)
    if args.role == "policy":
        train_items = [("obs", r) for r in obs_tr] + [("rep", r) for r in rep_tr]
    elif args.role == "verifier":
        train_items = [("ver", p) for p in ver_tr]
    else:
        train_items = [("obs", r) for r in obs_tr] + [("rep", r) for r in rep_tr] + [("ver", p) for p in ver_tr]
    print(f"[Role={args.role}] Total training items per epoch: {len(train_items)}", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.out_dir / "adapter"
    best_score = -1.0
    history = [{"epoch": 0, "holdout": pre_eval}]

    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_items)
        opt.zero_grad()
        tot_loss = 0.0
        for step_i, (kind, item) in enumerate(train_items, 1):
            if kind in ("obs", "rep"):
                imgs = [Image.open(args.img_dir / fn).convert("RGB") for fn in item["images"]]
                batch = build_bw_action_inputs(proc, imgs, item["prompt"])
                opt_ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in item["options"]]
                tgt_idx = item["options"].index(item["label"])
                tgt = torch.tensor([tgt_idx], device="cuda", dtype=torch.long)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, opt_ids].unsqueeze(0)
                    loss = F.cross_entropy(lg, tgt) / args.grad_accum
            else:
                # Backward per flip sequentially so only ONE Qwen3-VL activation graph lives in VRAM (~7.8 GiB peak!)
                pair_loss_val = 0.0
                for flip in (0, 1):
                    rec = item[flip]
                    im = Image.open(args.img_dir / rec["image"]).convert("RGB")
                    batch = build_bw_compare_inputs(proc, im, tuple(rec["seam_pair"]))
                    tgt = torch.tensor([0 if rec["label"] == "A" else 1], device="cuda", dtype=torch.long)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, ab_ids].unsqueeze(0)
                        ce = F.cross_entropy(lg, tgt)
                        m_win = (lg[0, 0] - lg[0, 1]) if rec["label"] == "A" else (lg[0, 1] - lg[0, 0])
                        floss = (0.5 * ce + 0.15 * F.softplus(1.0 - m_win)) / args.grad_accum
                    floss.backward()
                    pair_loss_val += float(floss.item() * args.grad_accum)
                    del batch, lg, ce, m_win, floss
                tot_loss += pair_loss_val
                loss = None

            if loss is not None:
                loss.backward()
                tot_loss += float(loss.item() * args.grad_accum)
                del loss
            if step_i % args.grad_accum == 0 or step_i == len(train_items):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step_i % 100 == 0 or step_i == len(train_items):
                print(f"  [Ep {ep} {step_i}/{len(train_items)}] mean_loss={tot_loss/step_i:.4f}", flush=True)

        ev = {
            "observe": eval_action_task(model, proc, obs_ho, args.img_dir, torch),
            "repair": eval_action_task(model, proc, rep_ho, args.img_dir, torch),
            "verify": eval_verify_task(model, proc, ver_ho, args.img_dir, torch),
        }
        print(f"[Epoch {ep} Holdout] {ev}", flush=True)
        history.append({"epoch": ep, "train_loss": tot_loss / max(1, len(train_items)), "holdout": ev})
        if args.role == "policy":
            score = 0.40 * ev["observe"]["acc_pct"] + 0.60 * ev["repair"]["active_op_recall_pct"]
        elif args.role == "verifier":
            score = 0.50 * ev["verify"]["swap_acc_pct"] + 0.50 * ev["verify"]["both_correct_pct"]
        else:
            score = 0.25 * ev["observe"]["acc_pct"] + 0.35 * ev["repair"]["acc_pct"] + 0.40 * ev["verify"]["swap_acc_pct"]
        if score >= best_score:
            best_score = score
            adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(adapter_dir))

    summary = {
        "train_counts": {"observe": len(obs_tr), "repair": len(rep_tr), "verify_pairs": len(ver_tr)},
        "holdout_counts": {"observe": len(obs_ho), "repair": len(rep_ho), "verify_pairs": len(ver_ho)},
        "epochs": args.epochs,
        "wall_seconds": float(time.perf_counter() - t0),
        "history": history,
        "adapter_dir": str(adapter_dir),
    }
    (args.out_dir / "train_decision_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
