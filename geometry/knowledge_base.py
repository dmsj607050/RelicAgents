"""Second-Generation Executable Solver Knowledge Base K = {k_j = (P_j, H_j, V_j, E_j)} (Schema v3).

Key upgrades over v2:
  1. Five seam-level composable primitives: planar_se2, partial_planar, ribbon_seam, fracture_3d, axial_shell.
  2. Stability-checked preconditions V_j(F) (including resampling axis drift check).
  3. Pairwise relative-gain router Delta q_j(phi(F)) with explicit abstention margin
     (prevents overfitting to global num_parts difficulty and avoids noisy blind fusion).
  4. Failure-driven retrieval map: diagnoses concrete failure modes (unsealed_or_disconnected,
     intrusion, symmetry_ambiguity) and retrieves targeted bridge-repair primitives.
  5. Cross-mother-object admission gate metadata recorded inside knowledge_base_v3.json.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import fracture_patches, scalable_graph, solver_families

FEATURE_KEYS = [
    "num_parts",
    "watertight_ratio",
    "largest_area_share",
    "area_entropy",
    "sharp_edge_ratio",
    "mean_planar_patches",
    "mean_ribbon_patches",
    "mean_curved_patches",
    "planar_area_frac",
    "ribbon_area_frac",
    "curved_area_frac",
    "median_thinness",
    "axial_valid_ratio",
    "axial_stable_ratio",
    "median_axis_residual",
    "median_axis_drift",
    "flat_plate_ratio",
]

ALL_SOLVER_IDS = ["planar_se2", "planar_2d_jigsaw", "partial_planar", "ribbon_seam", "fracture_3d", "axial_shell"]
ORTHOGONAL_SOLVER_IDS = ["unified_fracture", "anchor_axial_ring", "coplanar_jigsaw"]

SOLVER_CARDS_META = {
    "unified_fracture": {
        "display": "Unified Multi-Scale Local Fracture Matcher (Planar/Partial/Ribbon/3D)",
        "hypotheses": [
            "Fragments meet along locally distinctive planar, split-planar, ribbon, or rough 3D fracture surfaces.",
            "Patch-local congruence scale separates sub-millimeter exact matches from accidental contacts.",
        ],
        "limitations": [
            "Purely symmetric featureless rims may require global axial or VLM semantic disambiguation.",
        ],
        "remedies_failures": ["general_initial", "unsealed_or_disconnected"],
    },
    "anchor_axial_ring": {
        "display": "Anchor-Driven Global Revolution-Axis & Cylindrical Ring Solver",
        "hypotheses": [
            "Curved vessel fragments share a common rotational symmetry axis anchored by the primary body.",
            "Fracture-guided (dz, dphi) snapping + 2D cylindrical gap-filling resolves narrow/symmetric rims.",
        ],
        "limitations": [
            "Contradicted on non-axisymmetric irregular objects.",
        ],
        "remedies_failures": ["unsealed_or_disconnected", "symmetry_ambiguity", "axial_wall_gap"],
    },
    "coplanar_jigsaw": {
        "display": "Anchor-Driven Coplanar 2D Jigsaw Contour Solver",
        "hypotheses": [
            "Flat plate/mirror/plaque fragments share a common plane with perpendicular side fracture edges.",
            "Strict 2D footprint non-overlap eliminates flat front/back face stacking.",
        ],
        "limitations": [
            "Contradicted on curved 3D vessels or bulky solids.",
        ],
        "remedies_failures": ["unsealed_or_disconnected", "flat_plate_stacking", "intrusion"],
    },
    "planar_se2": {
        "display": "Exact Planar Fracture Contour SE(2) + 2-20 Pose Graph",
        "hypotheses": [
            "Fragments meet along approximately planar polygonal fracture facets (planarity >= 0.86).",
            "Mating fracture facets have comparable area (ratio >= 0.28) and sharp dihedral boundaries.",
            "Intact surfaces continue smoothly across seams without body penetration.",
        ],
        "limitations": [
            "Misses asymmetric multi-shard split planes (area ratio < 0.28).",
            "Degrades on smoothly eroded fractures lacking sharp creases.",
        ],
        "remedies_failures": ["general_initial"],
    },
    "planar_2d_jigsaw": {
        "display": "Coplanar 2D Jigsaw Contour Matcher (Mirrors, Plates, Cookies)",
        "hypotheses": [
            "Fragments come from a thin flat plate/mirror/plaque sharing a common plane.",
            "Side fracture faces are perpendicular to the dominant flat face and mate with zero 2D footprint overlap.",
        ],
        "limitations": [
            "Contradicted on curved 3D vessels, bulky statues, or non-planar objects.",
        ],
        "remedies_failures": ["unsealed_or_disconnected", "flat_plate_stacking"],
    },
    "partial_planar": {
        "display": "Partial-Plane Split-Fracture Rim-Segment Matcher (5-20p)",
        "hypotheses": [
            "One large planar fracture cut was split across multiple smaller adjacent shards (area ratio 0.08..0.85).",
            "Straight outer boundary segments anchor 2D translation & rotation without centroid bias.",
            "Smaller facet achieves high one-way containment (>= 0.55) inside the larger facet.",
        ],
        "limitations": [
            "Requires detectable straight boundary segments on planar cuts.",
            "On 2-3 piece simple breaks, exact planar_se2 is already sufficient and faster.",
        ],
        "remedies_failures": ["unsealed_or_disconnected", "split_plane_gap"],
    },
    "ribbon_seam": {
        "display": "Thin-Wall Ribbon Darboux-Frame Seam Matcher",
        "hypotheses": [
            "Thin-walled vessels or shells produce elongated fracture ribbons bounded by intact walls.",
            "Opposing fracture normals + consistent adjacent intact normals determine a 6-DoF Darboux frame.",
        ],
        "limitations": [
            "Less informative on bulky solid fragments with compact low-aspect fracture faces.",
        ],
        "remedies_failures": ["intrusion", "thin_wall_flip", "unsealed_or_disconnected"],
    },
    "fracture_3d": {
        "display": "Fracture-Masked 3D FPFH & Compatibility-Graph Solver (Curvature Fallback)",
        "hypotheses": [
            "Local 3D geometric relief on segmented fracture surfaces supports opposing-normal matching.",
            "Works on curved, rough, or smooth-scanned fractures without sharp 35-deg creases.",
        ],
        "limitations": [
            "Flat featureless fracture planes yield weaker local 3D distinctiveness.",
        ],
        "remedies_failures": ["unsealed_or_disconnected", "no_sharp_creases", "curved_fracture"],
    },
    "axial_shell": {
        "display": "Stability-Gated Surface-of-Revolution Axial Alignment Solver",
        "hypotheses": [
            "Curved intact surfaces share a common rotational symmetry axis with low resampling drift (< 6 deg).",
            "Aligning axes reduces relative pose search to axial shift (dz) and azimuth (dphi).",
        ],
        "limitations": [
            "Contradicted on non-axisymmetric or unstable-axis fragments.",
            "Can leave non-axial attachments disconnected; strictly guarded by compactness & outlier check.",
        ],
        "remedies_failures": ["symmetry_ambiguity", "axial_wall_gap"],
    },
}

# Explicit failure-mode -> prioritized remedial primitive map (supports both v5 orthogonal and legacy v3/v4 KBs)
FAILURE_REMEDY_MAP = {
    "unsealed_or_disconnected": ["anchor_axial_ring", "coplanar_jigsaw", "unified_fracture", "planar_2d_jigsaw", "fracture_3d", "ribbon_seam", "axial_shell", "partial_planar"],
    "intrusion": ["coplanar_jigsaw", "anchor_axial_ring", "planar_2d_jigsaw", "ribbon_seam", "fracture_3d", "partial_planar"],
    "symmetry_ambiguity": ["anchor_axial_ring", "axial_shell", "ribbon_seam", "fracture_3d"],
}


def code_version() -> Dict[str, str]:
    out = {}
    for mod in (fracture_patches, scalable_graph, solver_families):
        p = Path(mod.__file__)
        out[mod.__name__] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


def verify_preconditions(solver_id: str, phi: Dict[str, float]) -> Dict[str, object]:
    """Stability-checked label-free precondition verifier V_j(F)."""
    if solver_id == "unified_fracture":
        return {"status": "supported", "reason": "universal calibrated local fracture matcher"}

    if solver_id == "anchor_axial_ring":
        av = phi.get("axial_valid_ratio", 0.0)
        ar = phi.get("median_axis_residual", 1.0)
        if av >= 0.25 and ar < 0.075:
            return {"status": "supported", "reason": f"anchor_axial(valid={av:.2f}, res={ar:.3f})"}
        if av >= 0.15 and ar < 0.10:
            return {"status": "insufficient", "reason": f"partial axiality (valid={av:.2f}, res={ar:.3f})"}
        return {"status": "contradicted", "reason": f"non-axisymmetric (valid={av:.2f}, res={ar:.3f})"}

    if solver_id == "coplanar_jigsaw":
        fp = phi.get("flat_plate_ratio", 0.0)
        thin = phi.get("median_thinness", 0.5)
        if fp >= 0.45 and thin < 0.30:
            return {"status": "supported", "reason": f"flat_plate={fp:.2f}, thinness={thin:.2f}"}
        if fp >= 0.30 and thin < 0.38:
            return {"status": "insufficient", "reason": f"partial flat plate ({fp:.2f}, thin={thin:.2f})"}
        return {"status": "contradicted", "reason": f"not a flat plate (flat={fp:.2f}, thin={thin:.2f})"}

    if solver_id == "planar_se2":
        mp = phi.get("mean_planar_patches", 0.0)
        se = phi.get("sharp_edge_ratio", 0.0)
        if mp >= 0.75 and se >= 0.01:
            return {"status": "supported", "reason": f"planar_patches={mp:.2f}, sharp_edges={se:.3f}"}
        if mp >= 0.25:
            return {"status": "insufficient", "reason": f"sparse planar facets ({mp:.2f})"}
        return {"status": "contradicted", "reason": f"almost no planar facets ({mp:.2f})"}

    if solver_id == "planar_2d_jigsaw":
        fp = phi.get("flat_plate_ratio", 0.0)
        thin = phi.get("median_thinness", 0.5)
        if fp >= 0.50 and thin < 0.30:
            return {"status": "supported", "reason": f"flat_plate={fp:.2f}, thinness={thin:.2f}"}
        if fp >= 0.35 and thin < 0.38:
            return {"status": "insufficient", "reason": f"partial flat plate ({fp:.2f}, thin={thin:.2f})"}
        return {"status": "contradicted", "reason": f"not a flat plate (flat={fp:.2f}, thin={thin:.2f})"}

    if solver_id == "partial_planar":
        n = phi.get("num_parts", 2.0)
        mp = phi.get("mean_planar_patches", 0.0)
        se = phi.get("sharp_edge_ratio", 0.0)
        if n >= 4.0 and mp >= 0.75 and se >= 0.01:
            return {"status": "supported", "reason": f"multi-part(N={int(n)}) planar splits (mp={mp:.2f})"}
        if mp >= 0.40 and se >= 0.01:
            return {"status": "insufficient", "reason": f"few parts (N={int(n)}) for split-plane overhead"}
        return {"status": "contradicted", "reason": f"no planar split structure (mp={mp:.2f})"}

    if solver_id == "ribbon_seam":
        mr = phi.get("mean_ribbon_patches", 0.0)
        thin = phi.get("median_thinness", 0.5)
        se = phi.get("sharp_edge_ratio", 0.0)
        if (mr >= 0.50 or thin < 0.28) and se >= 0.01:
            return {"status": "supported", "reason": f"ribbon={mr:.2f}, thinness={thin:.2f}"}
        if mr >= 0.15 or thin < 0.38:
            return {"status": "insufficient", "reason": f"moderate ribbon/thinness ({mr:.2f}, {thin:.2f})"}
        return {"status": "contradicted", "reason": f"bulky non-ribbon geometry (ribbon={mr:.2f}, thin={thin:.2f})"}

    if solver_id == "axial_shell":
        av = phi.get("axial_valid_ratio", 0.0)
        ar = phi.get("median_axis_residual", 1.0)
        drift = phi.get("median_axis_drift", 90.0)
        if av >= 0.40 and ar < 0.068 and drift < 14.0:
            return {"status": "supported", "reason": f"axial_valid={av:.2f}, res={ar:.3f}, drift={drift:.1f}deg"}
        if av >= 0.25 and ar < 0.09 and drift < 20.0:
            return {"status": "insufficient", "reason": f"partial axiality ({av:.2f}, drift={drift:.1f}deg)"}
        return {"status": "contradicted", "reason": f"unstable/non-axial (valid={av:.2f}, drift={drift:.1f}deg)"}

    if solver_id == "fracture_3d":
        return {"status": "supported", "reason": "universal curvature/fracture-masked 3D fallback"}

    raise ValueError(f"Unknown solver_id: {solver_id}")


def _phi_vec(phi: Dict[str, float], keys: Sequence[str] = FEATURE_KEYS) -> np.ndarray:
    return np.array([float(phi.get(k, 0.0)) for k in keys], dtype=np.float64)


def fit_knowledge_base(
    train_records: Sequence[Dict],
    *,
    solver_ids: Sequence[str] = ALL_SOLVER_IDS,
    base_solver: str = "planar_se2",
    ridge_alpha: float = 18.0,
    abstain_margin: float = 0.025,
    admission_info: Optional[Dict] = None,
    save_path: Optional[Path] = None,
) -> Dict:
    """Fit schema-v3 ExecutableKnowledgeBase with pairwise relative-gain routing strictly on train_records."""
    if not train_records:
        raise ValueError("Cannot fit knowledge base on empty records")

    # Determine available solvers in records
    avail = [s for s in solver_ids if s in train_records[0]["solvers"]]
    if base_solver not in avail:
        base_solver = avail[0]

    X = np.vstack([_phi_vec(r["phi"]) for r in train_records])
    mean = X.mean(axis=0)
    scale = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Z = (X - mean) / scale
    A = np.hstack([Z, np.ones((len(Z), 1), dtype=np.float64)])
    reg = np.eye(A.shape[1], dtype=np.float64) * ridge_alpha
    reg[-1, -1] = 0.0

    # Baseline anchor utility per training case
    y_base = np.array([
        0.55 * (r["solvers"][base_solver]["top1"]["pa"] / 100.0)
        + 0.45 * (r["solvers"][base_solver]["oracle"]["pa"] / 100.0)
        for r in train_records
    ], dtype=np.float64)

    entries = {}
    for sid in avail:
        y_q = np.array([
            0.55 * (r["solvers"][sid]["top1"]["pa"] / 100.0)
            + 0.45 * (r["solvers"][sid]["oracle"]["pa"] / 100.0)
            for r in train_records
        ], dtype=np.float64)
        # Fit RELATIVE gain over base_solver (cancels global num_parts difficulty!)
        y_delta = y_q - y_base
        y_c = np.array([float(r["solvers"][sid]["seconds"]) for r in train_records], dtype=np.float64)

        w_q = np.linalg.solve(A.T @ A + reg, A.T @ y_q)
        w_rel = np.linalg.solve(A.T @ A + reg, A.T @ y_delta)
        w_c = np.linalg.solve(A.T @ A + reg, A.T @ y_c)

        # Also check pairwise complementarity if edge-fusion stats were logged
        comp_key = f"{base_solver}+{sid}"
        comp_gain_mean = 0.0
        w_comp = np.zeros(len(FEATURE_KEYS) + 1, dtype=np.float64)
        if comp_key in train_records[0]["solvers"]:
            y_comp = np.array([
                0.55 * (r["solvers"][comp_key]["top1"]["pa"] / 100.0)
                + 0.45 * (r["solvers"][comp_key]["oracle"]["pa"] / 100.0)
                for r in train_records
            ], dtype=np.float64) - y_base
            w_comp = np.linalg.solve(A.T @ A + reg, A.T @ y_comp)
            comp_gain_mean = float(np.mean(y_comp))

        buckets = {}
        for b in ["2_4", "5_8", "9_12", "13_20"]:
            sub = [r for r in train_records if r["bucket"] == b]
            if sub:
                buckets[b] = {
                    "n": len(sub),
                    "mean_top1_pa": float(np.mean([r["solvers"][sid]["top1"]["pa"] for r in sub])),
                    "mean_oracle_pa": float(np.mean([r["solvers"][sid]["oracle"]["pa"] for r in sub])),
                    "mean_sr": float(np.mean([r["solvers"][sid]["top1"]["sr"] for r in sub])),
                    "mean_seconds": float(np.mean([r["solvers"][sid]["seconds"] for r in sub])),
                }

        strict_wins = sum(
            1 for r in train_records
            if r["solvers"][sid]["oracle"]["pa"] > r["solvers"][base_solver]["oracle"]["pa"] + 1e-6
        )

        meta = SOLVER_CARDS_META[sid]
        entries[sid] = {
            "id": sid,
            "display": meta["display"],
            "hypotheses": meta["hypotheses"],
            "limitations": meta["limitations"],
            "remedies_failures": meta["remedies_failures"],
            "admitted": True,
            "empirical": {
                "train_n": len(train_records),
                "mean_top1_pa": float(np.mean([r["solvers"][sid]["top1"]["pa"] for r in train_records])),
                "mean_oracle_pa": float(np.mean([r["solvers"][sid]["oracle"]["pa"] for r in train_records])),
                "mean_top1_sr": float(np.mean([r["solvers"][sid]["top1"]["sr"] for r in train_records])),
                "mean_oracle_sr": float(np.mean([r["solvers"][sid]["oracle"]["sr"] for r in train_records])),
                "mean_rel_gain_vs_base": float(np.mean(y_delta)),
                "mean_comp_gain_vs_base": comp_gain_mean,
                "strict_wins_vs_base": int(strict_wins),
                "mean_seconds": float(np.mean(y_c)),
                "by_bucket": buckets,
            },
            "utility_weights": w_q[:-1].tolist(),
            "utility_intercept": float(w_q[-1]),
            "rel_gain_weights": w_rel[:-1].tolist(),
            "rel_gain_intercept": float(w_rel[-1]),
            "comp_gain_weights": w_comp[:-1].tolist(),
            "comp_gain_intercept": float(w_comp[-1]),
            "cost_weights": w_c[:-1].tolist(),
            "cost_intercept": float(w_c[-1]),
        }

    kb = {
        "schema": 3,
        "base_solver": base_solver,
        "abstain_margin": abstain_margin,
        "code_version": code_version(),
        "feature_keys": FEATURE_KEYS,
        "feature_mean": mean.tolist(),
        "feature_scale": scale.tolist(),
        "train_cases": [r["case_id"] for r in train_records],
        "admission": admission_info or {},
        "entries": entries,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(kb, indent=2, ensure_ascii=False), encoding="utf-8")
    return kb


class ExecutableKnowledgeBase:
    """Runtime solver selector, composer, and failure-driven retriever supporting Table 4 KB ablations."""

    def __init__(self, kb_data: Optional[Dict] = None):
        self.kb = kb_data

    @classmethod
    def load(cls, path: Path) -> "ExecutableKnowledgeBase":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def admitted_solvers(self) -> List[str]:
        if self.kb is None or "entries" not in self.kb:
            return list(ALL_SOLVER_IDS)
        return [sid for sid, ent in self.kb["entries"].items() if ent.get("admitted", True)]

    def plan_solvers(
        self,
        phi: Dict[str, float],
        *,
        kb_mode: str = "full",
        cost_lambda: float = 0.0005,
    ) -> Dict:
        """Select primary & composable solvers using relative-gain routing with abstention guard."""
        avail = self.admitted_solvers()
        if not avail:
            avail = ["planar_se2", "fracture_3d"]

        if kb_mode == "none":
            return {
                "kb_mode": "none",
                "primary_solvers": ["fracture_3d"],
                "compose_primary": False,
                "fallback_solvers": [],
                "checks": {},
                "rankings": [("fracture_3d", 0.0, 0.0, 0.0, "default")],
            }

        if kb_mode == "programs":
            # Ablation: solver programs exist, but NO precondition checks V_j, NO relative router E_j, NO composition
            return {
                "kb_mode": "programs",
                "primary_solvers": ["planar_se2"],
                "compose_primary": False,
                "fallback_solvers": [s for s in avail if s != "planar_se2"],
                "checks": {},
                "rankings": [(s, 0.0, 0.0, 0.0, "blind") for s in avail],
            }

        if kb_mode != "full":
            raise ValueError(f"Invalid kb_mode: {kb_mode}")

        checks = {sid: verify_preconditions(sid, phi) for sid in avail}
        base_sid = self.kb.get("base_solver", "planar_se2") if self.kb else "planar_se2"
        if base_sid not in avail:
            base_sid = avail[0]
        abstain_margin = max(0.04, float(self.kb.get("abstain_margin", 0.04)) if self.kb else 0.04)

        rankings = []
        comp_gains: Dict[str, float] = {}
        if self.kb is not None and "entries" in self.kb:
            fkeys = self.kb.get("feature_keys", FEATURE_KEYS)
            mean = np.asarray(self.kb["feature_mean"], dtype=np.float64)
            scale = np.asarray(self.kb["feature_scale"], dtype=np.float64)
            z = (_phi_vec(phi, fkeys) - mean) / scale
            for sid in avail:
                ent = self.kb["entries"][sid]
                if "rel_gain_weights" in ent:
                    rel_hat = float(z @ np.asarray(ent["rel_gain_weights"]) + ent["rel_gain_intercept"])
                else:
                    # Schema v2 backward compatibility
                    q_s = float(z @ np.asarray(ent["utility_weights"]) + ent["utility_intercept"])
                    b_ent = self.kb["entries"][base_sid]
                    q_b = float(z @ np.asarray(b_ent["utility_weights"]) + b_ent["utility_intercept"])
                    rel_hat = q_s - q_b
                if "comp_gain_weights" in ent:
                    comp_gains[sid] = float(z @ np.asarray(ent["comp_gain_weights"]) + ent["comp_gain_intercept"])
                else:
                    comp_gains[sid] = 0.0
                c_hat = float(max(0.05, z @ np.asarray(ent["cost_weights"]) + ent["cost_intercept"]))
                status = checks[sid]["status"]
                penalty = 0.0 if status == "supported" else (0.10 if status == "insufficient" else 2.0)
                net = rel_hat - cost_lambda * c_hat - penalty
                rankings.append((sid, rel_hat, c_hat, net, status))
        else:
            # Heuristic priors when no fitted KB json is loaded
            priors = {"planar_se2": 0.0, "partial_planar": 0.03 if phi.get("num_parts", 2) >= 5 else -0.05,
                      "ribbon_seam": -0.02, "fracture_3d": -0.08, "axial_shell": -0.10}
            for sid in avail:
                status = checks[sid]["status"]
                penalty = 0.0 if status == "supported" else (0.12 if status == "insufficient" else 2.0)
                rel = priors.get(sid, -0.05)
                comp_gains[sid] = 0.04 if (sid == "partial_planar" and phi.get("num_parts", 2) >= 5) else 0.0
                rankings.append((sid, rel, 1.0, rel - penalty, status))

        rankings.sort(key=lambda x: -x[3])
        admissible = [r for r in rankings if r[4] != "contradicted"]
        if not admissible:
            admissible = [rankings[0]]

        # Abstention-guarded primary selection:
        # Stick to base_solver (if supported) unless an admissible challenger beats it by >= abstain_margin!
        base_entry = next((r for r in admissible if r[0] == base_sid), None)
        top_entry = admissible[0]
        if base_entry is not None and base_entry[4] == "supported":
            if top_entry[0] != base_sid and (top_entry[3] - base_entry[3]) >= abstain_margin:
                primary = [top_entry[0]]
            else:
                primary = [base_sid]
        else:
            primary = [top_entry[0]]

        # Seam-level composition decision: compose ONLY a supported partner whose empirical
        # composition lift on train is positive AND predicted instance gain >= 0.002.
        compose_primary = False
        best_partner = None
        best_cg = 0.002
        for r in admissible:
            sid = r[0]
            if sid in primary or r[4] != "supported":
                continue
            emp_comp = 0.0
            if self.kb is not None and sid in self.kb.get("entries", {}):
                emp_comp = float(self.kb["entries"][sid].get("empirical", {}).get("mean_comp_gain_vs_base", 0.0))
            cg = comp_gains.get(sid, 0.0)
            if emp_comp > 0.0 and cg > best_cg:
                best_cg = cg
                best_partner = sid
        if best_partner is not None:
            primary.append(best_partner)
            compose_primary = True

        fallback = [r[0] for r in admissible if r[0] not in primary]
        return {
            "kb_mode": "full",
            "primary_solvers": primary,
            "compose_primary": compose_primary,
            "fallback_solvers": fallback,
            "checks": checks,
            "rankings": rankings,
            "comp_gains": comp_gains,
        }

    def retrieve_for_failure(
        self,
        failure_type: str,
        phi: Dict[str, float],
        tried: Sequence[str],
    ) -> Optional[str]:
        """Failure-driven knowledge retrieval: pick the highest-priority admitted, supported remedy."""
        admitted = set(self.admitted_solvers())
        tried_set = set(tried)
        order = FAILURE_REMEDY_MAP.get(failure_type, ["partial_planar", "ribbon_seam", "fracture_3d"])
        for sid in order:
            if sid not in admitted or sid in tried_set:
                continue
            chk = verify_preconditions(sid, phi)
            if chk["status"] != "contradicted":
                return sid
        return None
