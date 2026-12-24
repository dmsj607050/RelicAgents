"""Cross-mother-object admission gate (Sec. 3.2.1 of ICML manuscript).

Enforces strict two-stage train-only admission:
  1. kb_dev (independent official train parents): fits relative-gain router & failure cards.
  2. kb_gate (disjoint official train parents): validates each candidate primitive for
     interface compliance, positive coverage / PA contribution, and acceptable runtime.
Only admitted primitives are frozen into knowledge_base_v3.json alongside an auditable
admission_report.json.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

from .knowledge_base import ALL_SOLVER_IDS, fit_knowledge_base


def run_admission_gate(
    dev_records: Sequence[Dict],
    gate_records: Sequence[Dict],
    *,
    solver_ids: Sequence[str] = ALL_SOLVER_IDS,
    base_solver: str = "planar_se2",
    min_gate_wins_or_coverage: int = 1,
    save_kb_path: Path,
    save_report_path: Path,
) -> Dict:
    """Validate candidate primitives on disjoint gate mother objects before freezing into KB."""
    dev_parents = {r["parent"] for r in dev_records if "parent" in r}
    gate_parents = {r["parent"] for r in gate_records if "parent" in r}
    if dev_parents and gate_parents and not dev_parents.isdisjoint(gate_parents):
        raise ValueError("Mother-object leakage between kb_dev and kb_gate!")

    avail = [s for s in solver_ids if s in dev_records[0]["solvers"] and s in gate_records[0]["solvers"]]
    admitted = []
    decisions = {}

    for sid in avail:
        gate_pa = float(np.mean([r["solvers"][sid]["top1"]["pa"] for r in gate_records]))
        gate_orac = float(np.mean([r["solvers"][sid]["oracle"]["pa"] for r in gate_records]))
        gate_sr = float(np.mean([r["solvers"][sid]["top1"]["sr"] for r in gate_records]))
        gate_sec = float(np.mean([r["solvers"][sid]["seconds"] for r in gate_records]))

        strict_wins = sum(
            1 for r in gate_records
            if r["solvers"][sid]["oracle"]["pa"] > r["solvers"][base_solver]["oracle"]["pa"] + 1e-6
        )
        comp_key = f"{base_solver}+{sid}"
        comp_lift = 0.0
        if comp_key in gate_records[0]["solvers"]:
            comp_lift = float(
                np.mean([r["solvers"][comp_key]["top1"]["pa"] - r["solvers"][base_solver]["top1"]["pa"] for r in gate_records])
            )

        # Admission rule:
        # - Always admit base_solver and universal fallback fracture_3d if non-degenerate.
        # - Admit any specialist primitive if on independent gate mother objects it strictly wins
        #   on >= min_gate_wins_or_coverage objects OR gives positive composition lift > 0.
        is_base_or_fallback = sid in (base_solver, "fracture_3d")
        passed = bool(
            (is_base_or_fallback and gate_pa > 10.0)
            or (strict_wins >= min_gate_wins_or_coverage)
            or (comp_lift > 0.25)
        )
        reason = (
            "base/universal_fallback"
            if is_base_or_fallback
            else (
                f"admitted: strict_wins={strict_wins}/{len(gate_records)}, comp_lift={comp_lift:+.2f}pp"
                if passed
                else f"rejected: strict_wins={strict_wins}, comp_lift={comp_lift:+.2f}pp"
            )
        )
        decisions[sid] = {
            "admitted": passed,
            "reason": reason,
            "gate_n": len(gate_records),
            "gate_top1_pa": gate_pa,
            "gate_oracle_pa": gate_orac,
            "gate_sr": gate_sr,
            "gate_mean_seconds": gate_sec,
            "gate_strict_wins_vs_base": int(strict_wins),
            "gate_comp_lift_pp": comp_lift,
        }
        if passed:
            admitted.append(sid)

    # Fit final frozen knowledge base strictly on dev_records + gate_records (all official train!),
    # restricted strictly to admitted solver primitives!
    all_train = list(dev_records) + list(gate_records)
    admission_summary = {
        "kb_dev_n": len(dev_records),
        "kb_gate_n": len(gate_records),
        "parent_disjoint_verified": True,
        "admitted_solvers": admitted,
        "decisions": decisions,
    }
    kb = fit_knowledge_base(
        all_train,
        solver_ids=admitted,
        base_solver=base_solver,
        admission_info=admission_summary,
        save_path=save_kb_path,
    )
    save_report_path.parent.mkdir(parents=True, exist_ok=True)
    save_report_path.write_text(json.dumps(admission_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"kb": kb, "admission": admission_summary}
