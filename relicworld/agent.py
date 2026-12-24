"""Strictly Separated Control Policies for RelicWorld:

  1. POMDPGeometryPolicy (Zero VLM):
     Pure geometric / POMDP controller using only physical utility, precondition compatibility,
     and failure diagnosis — measures the standalone gain of RelicWorld's repair actions &
     awakened solvers without any VLM.

  2. Frozen8BAgent (True Multimodal Local 8B Policy — NO rule hijacking!):
     Runs the EXACT same frozen Qwen3-VL-8B-Instruct under 4 controlled ablation modes:
       - TEXT_ONLY:            8B sees only structured text coordinates/metrics (no images).
       - PASSIVE_STATIC:       8B sees only static 3-view global A/B board on frozen RelicGeometry pool.
       - RELICWORLD_OBS_ONLY: 8B sees 4-channel RelicWorld board (Global + Seam Zoom +
                               Semantic Conflict Highlight + Exact Mesh-Plane Cross-Section)
                               on the frozen RelicGeometry pool (isolates observation system gain).
       - RELICWORLD_FULL:     8B views the 2x2 multi-modal diagnostic board at each turn to
                               choose discrete actions from A(s_t), and views the 4-channel A/B
                               comparison board (order-counterbalanced) to adopt or rollback
                               out-of-pool repair branches.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from geometry.active_perception import render_comparison_board, transform_scene
from geometry.stage2_vlm import decide_with_abstention
from .actions import ActionSpec, select_diverse_op_menu
from .env import RelicWorldEnv
from .renderer import render_branch_comparison_board, render_diagnostic_board


class AblationMode(str, Enum):
    POMDP_GEOMETRY = "pomdp_geometry"
    TEXT_ONLY = "text_only"
    PASSIVE_STATIC = "passive_static"
    RELICWORLD_OBS_ONLY = "relicworld_obs_only"
    FIXED_BOARD_OBS = "fixed_board_obs"
    RELICWORLD_FULL = "relicworld_full"


# =============================================================================
# Local Qwen3-VL-8B-Instruct Backend (Single-Base Dual-LoRA: policy + verifier!)
# =============================================================================
class LocalQwen3VLBackend:
    """Thin offline wrapper around ONE local Qwen3-VL-8B-Instruct base model.

    Supports P4.1 Dual-LoRA decoupling on the exact same 8B base weights:
      - adapter_name='policy':   active perception (observe) + composable op selection (repair/pivot)
      - adapter_name='verifier': 5-channel order-coupled A/B verification (adopt vs rollback)
    Zero extra base parameters; instant <0.1ms adapter switching via PEFT `set_adapter()`.
    """

    def __init__(
        self,
        weights_path: Path,
        *,
        adapter_path: Optional[Path] = None,
        policy_adapter_path: Optional[Path] = None,
        verifier_adapter_path: Optional[Path] = None,
        use_nf4: bool = True,
        device: str = "cuda",
    ):
        import os
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_DISABLE_TELEMETRY="1",
        )
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

        self.device = device
        self.proc = AutoProcessor.from_pretrained(str(weights_path), local_files_only=True)
        if use_nf4:
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base = Qwen3VLForConditionalGeneration.from_pretrained(
                str(weights_path),
                local_files_only=True,
                quantization_config=qcfg,
                device_map={"": 0},
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
        else:
            base = Qwen3VLForConditionalGeneration.from_pretrained(
                str(weights_path),
                local_files_only=True,
                device_map={"": 0},
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )

        self.has_adapter = False
        self.loaded_roles: set = set()
        self.images_viewed_count: int = 0

        p_path = policy_adapter_path or adapter_path
        v_path = verifier_adapter_path or adapter_path
        p_ok = p_path is not None and (Path(p_path) / "adapter_model.safetensors").is_file()
        v_ok = v_path is not None and (Path(v_path) / "adapter_model.safetensors").is_file()

        if p_ok or v_ok:
            from peft import PeftModel
            if p_ok:
                self.model = PeftModel.from_pretrained(base, str(p_path), adapter_name="policy", is_trainable=False).eval()
                self.loaded_roles.add("policy")
                if v_ok and Path(v_path).resolve() != Path(p_path).resolve():
                    self.model.load_adapter(str(v_path), adapter_name="verifier")
                    self.loaded_roles.add("verifier")
                elif v_ok:
                    self.loaded_roles.add("verifier_shared_with_policy")
            else:
                self.model = PeftModel.from_pretrained(base, str(v_path), adapter_name="verifier", is_trainable=False).eval()
                self.loaded_roles.add("verifier")
            self.has_adapter = True
        else:
            self.model = base.eval()

    def _activate_role(self, role: str) -> None:
        if not self.has_adapter:
            return
        if role == "verifier" and "verifier" in self.loaded_roles:
            self.model.set_adapter("verifier")
        elif role == "policy" and "policy" in self.loaded_roles:
            self.model.set_adapter("policy")
        elif "policy" in self.loaded_roles:
            self.model.set_adapter("policy")
        elif "verifier" in self.loaded_roles:
            self.model.set_adapter("verifier")

    def decide_options(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        images: Optional[Sequence[Image.Image]] = None,
        options: str = "AB",
        adapter_role: str = "policy",
    ) -> Dict[str, object]:
        """Compute exact next-token logits over discrete option letters using the requested LoRA role."""
        import torch

        self._activate_role(adapter_role)
        content = []
        if images:
            self.images_viewed_count += len(images)
            for im in images:
                content.append({"type": "image", "image": im})
        content.append({"type": "text", "text": user_prompt})
        msg = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content},
        ]
        batch = self.proc.apply_chat_template(
            msg, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        opt_ids = [self.proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in options]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, opt_ids].float().tolist()
        best_i = int(np.argmax(logits))
        return {
            "answer": options[best_i],
            "logits": logits,
            "options": options,
            "adapter_role": adapter_role,
        }


# =============================================================================
# Control Path 1: Pure POMDP Geometric Policy (Zero VLM)
# =============================================================================
class POMDPGeometryPolicy:
    """Zero-VLM geometric POMDP baseline: selects highest-utility repairs & monotonic adoption."""

    def __init__(self, min_adopt_gain: float = 0.15):
        self.min_adopt_gain = min_adopt_gain

    def run(self, env: RelicWorldEnv, obs: Dict) -> Dict:
        done = obs["done"]
        while not done:
            st = env.state
            assert st is not None
            legal: List[ActionSpec] = obs["legal_actions"]

            # 1. Check if any candidate in pool strictly improves incumbent utility safely
            inc = st.incumbent
            best_adopt = None
            best_gain = self.min_adopt_gain
            for h in st.pool:
                if h.cand_id == inc.cand_id:
                    continue
                outlier_ok = (
                    h.physics.get("outlier_penalty", 0.0) <= inc.physics.get("outlier_penalty", 0.0) + 0.10
                    and h.physics["connected"] >= inc.physics["connected"]
                )
                du = float(h.physics["utility"] - inc.physics["utility"])
                if outlier_ok and du > best_gain:
                    best_gain = du
                    best_adopt = h.cand_id

            if best_adopt is not None:
                act = ActionSpec("ADOPT_BRANCH", {"cand_id": best_adopt}, f"Adopt improved branch #{best_adopt}")
                obs, _, done, _ = env.step(act)
                continue

            # 2. Pick highest-scoring untried composable geometric operation
            repairs = [
                a for a in legal
                if a.action_type in (
                    "REPLACE_ADJACENCY",
                    "REARRANGE_SUBASSEMBLY",
                    "REGENERATE_ASSEMBLY",
                    "LOCAL_ICP_ALIGN",
                    "MATCH_FRACTURE_PAIR",
                    "INVOKE_AXIAL_RING",
                    "INVOKE_COPLANAR_JIGSAW",
                    "REPAIR_LOCAL_SEAM",
                    "FLIP_SYMMETRIC_SHARD",
                    "TARGETED_BRIDGE_REPAIR",
                )
                and a.pomdp_score > 0.02
            ]
            if not repairs:
                act = ActionSpec("COMMIT_AND_STOP", {}, "No further beneficial geometric repair")
                obs, _, done, _ = env.step(act)
                break

            repairs.sort(key=lambda a: -a.pomdp_score)
            obs, _, done, _ = env.step(repairs[0])

            # Immediately adopt best novel candidate if it beats incumbent safely
            if not done and obs.get("new_candidates"):
                st = env.state
                inc = st.incumbent
                cand_ids = obs["new_candidates"]
                best_new = max(cand_ids, key=lambda cid: float(st.pool[cid].physics["utility"]))
                h_new = st.pool[best_new]
                outlier_ok = (
                    h_new.physics.get("outlier_penalty", 0.0) <= inc.physics.get("outlier_penalty", 0.0) + 0.10
                    and h_new.physics["connected"] >= inc.physics["connected"]
                )
                if outlier_ok and float(h_new.physics["utility"]) > float(inc.physics["utility"]) + self.min_adopt_gain:
                    act_adopt = ActionSpec("ADOPT_BRANCH", {"cand_id": best_new}, f"Adopt novel #{best_new}")
                    obs, _, done, _ = env.step(act_adopt)

        return env.export_result()


# =============================================================================
# Control Path 2: Frozen 8B Multimodal Policy (4 Controlled Ablations)
# =============================================================================
class Frozen8BAgent:
    """True multimodal local 8B agent without rule hijacking.

    Uses the exact same frozen Qwen3-VL-8B-Instruct model across all 4 ablation modes:
      - TEXT_ONLY
      - PASSIVE_STATIC
      - RELICWORLD_OBS_ONLY
      - RELICWORLD_FULL
    """

    SYS_COMPARE_STATIC = (
        "你是三维碎片重组几何审查专家。图像包含上排(A)与下排(B)两个候选拼接方案的多视角整体图。"
        "严格根据接缝贴合度、整体外形连续性与无穿插错位，选择更好的方案。"
    )
    SYS_COMPARE_BW = (
        "你是三维碎片重组空间诊断专家。每张图包含上排(A)与下排(B)两个候选方案，每排五列依次为："
        "第1列整体顶视图、第2列整体前斜视图、第3列争议接缝局部放大图、"
        "第4列语义冲突高亮图（绿=密封断裂面、琥珀=未密封缺口、红=内部穿插）、"
        "第5列正交截面切片图（展示真实壁厚轮廓，红圈=穿插重叠）。"
        "请严格结合整体外形连贯性、截面壁厚对齐、穿插红区与接缝密合度，选择更优方案。"
    )
    USER_COMPARE_BW_TEMPLATE = (
        "比较上排(A)与下排(B)两个三维碎片重组方案（顶视、前斜视、争议接缝{pair}放大、语义冲突高亮与正交截面切片）。"
        "选出整体外形更连贯、截面壁厚连续、无红区穿插、接缝更密合的方案。"
        "选项：A 上排方案更好。B 下排方案更好。仅回答一个选项字母。"
    )
    SYS_ACTION_BW = (
        "你是三维碎片交互式重组决策智能体。你可以按需请求主动空间观察（局部接缝放大、正交截面切片、语义冲突高亮），"
        "并组合调用几何操作库（轴线估计、断口匹配、邻接替换、局部ICP配准、子装配重排、全局重生成）来修复重组缺陷，"
        "或采纳/回退/终止。请根据当前已获取的视觉与物理证据，从给定动作菜单中选择最有效的一个动作字母。"
    )
    SYS_TEXT_ONLY = (
        "你是三维碎片重组专家。根据提供的碎片位姿与物理指标文本，严格从给定选项字母中选择最优方案或动作。"
    )

    def __init__(
        self,
        backend: LocalQwen3VLBackend,
        mode: AblationMode,
        *,
        vlm_margin_thresh: float = 0.55,
        max_phys_override: float = 0.45,
    ):
        self.backend = backend
        self.mode = mode
        self.vlm_margin_thresh = vlm_margin_thresh
        self.max_phys_override = max_phys_override

    def _format_candidate_text(self, env: RelicWorldEnv, cand_id: int) -> str:
        st = env.state
        assert st is not None
        h = st.pool[cand_id]
        ph = h.physics
        # Compact pose centroid summary (no raw dump of 2000 floats)
        c_strs = []
        for k in sorted(st.analyses.keys(), key=int)[:6]:
            c = h.poses[k][:3, :3] @ st.analyses[k].surface_pts.mean(axis=0) + h.poses[k][:3, 3]
            c_strs.append(f"#{k}:({c[0]:.2f},{c[1]:.2f},{c[2]:.2f})")
        return (
            f"方案#{cand_id} ({h.method}): utility={ph['utility']:.2f}, "
            f"connected={ph['connected']}/{len(st.analyses)}, "
            f"sealed={ph['sealed_ratio']:.2f}, intrusion={ph['intrusion']:.3f}, "
            f"outlier={ph.get('outlier_penalty', 0.0):.2f}, centroids=[{', '.join(c_strs)}]"
        )

    def _compare_two_branches_vlm(
        self,
        env: RelicWorldEnv,
        cand_a_id: int,
        cand_b_id: int,
        focus_pair: Tuple[str, str],
        *,
        visual_mode: str,   # 'text' | 'static' | 'relicworld'
    ) -> Dict:
        """Order-counterbalanced A/B judgment by frozen 8B under the specified observation mode."""
        st = env.state
        assert st is not None
        ca, cb = st.pool[cand_a_id], st.pool[cand_b_id]

        if visual_mode == "text":
            ta = self._format_candidate_text(env, cand_a_id)
            tb = self._format_candidate_text(env, cand_b_id)
            q_fwd = f"比较方案A与方案B：\nA: {ta}\nB: {tb}\n哪一个更合理？仅回答A或B。"
            q_rev = f"比较方案A与方案B：\nA: {tb}\nB: {ta}\n哪一个更合理？仅回答A或B。"
            out_f = self.backend.decide_options(self.SYS_TEXT_ONLY, q_fwd, images=None, options="AB", adapter_role="verifier")
            out_r = self.backend.decide_options(self.SYS_TEXT_ONLY, q_rev, images=None, options="AB", adapter_role="verifier")
        elif visual_mode == "static":
            sa_p, sa_n = transform_scene(st.analyses, ca.poses, stride=2)
            sb_p, sb_n = transform_scene(st.analyses, cb.poses, stride=2)
            im_f = render_comparison_board([sa_p, sb_p], [sa_n, sb_n], size=280, labels=("A", "B"))
            im_r = render_comparison_board([sb_p, sa_p], [sb_n, sa_n], size=280, labels=("A", "B"))
            q = "比较上排(A)与下排(B)两个三维碎片重组方案的整体多视角图。选出接缝更密合、外形更连贯、无穿插的方案。仅回答A或B。"
            out_f = self.backend.decide_options(self.SYS_COMPARE_STATIC, q, images=[im_f], options="AB", adapter_role="verifier")
            out_r = self.backend.decide_options(self.SYS_COMPARE_STATIC, q, images=[im_r], options="AB", adapter_role="verifier")
        else:
            im_f = render_branch_comparison_board(st, ca, cb, focus_pair=focus_pair, tile_size=240)
            im_r = render_branch_comparison_board(st, cb, ca, focus_pair=focus_pair, tile_size=240)
            q = self.USER_COMPARE_BW_TEMPLATE.format(pair=focus_pair)
            out_f = self.backend.decide_options(self.SYS_COMPARE_BW, q, images=[im_f], options="AB", adapter_role="verifier")
            out_r = self.backend.decide_options(self.SYS_COMPARE_BW, q, images=[im_r], options="AB", adapter_role="verifier")

        phys_margin = float(ca.physics["utility"] - cb.physics["utility"])
        dec = decide_with_abstention(
            out_f["logits"],
            out_r["logits"],
            phys_margin=phys_margin,
            inc_outlier=float(ca.physics.get("outlier_penalty", 0.0)),
            alt_outlier=float(cb.physics.get("outlier_penalty", 0.0)),
            vlm_margin_thresh=self.vlm_margin_thresh,
            max_phys_override=self.max_phys_override,
        )
        env.update_vlm_evidence(cand_a_id, cand_b_id, float(dec["vlm_margin"]))
        return dec

    def _choose_action_vlm(
        self,
        env: RelicWorldEnv,
        menu: List[ActionSpec],
        obs_images: List[Image.Image],
        obs_notes: List[str],
    ) -> Tuple[ActionSpec, Dict]:
        """Let 8B decision-maker (policy LoRA) view subgoal, structured memory & images to pick action."""
        st = env.state
        assert st is not None
        letters = "ABCDEFGHIJ"[: len(menu)]
        lines = [f"{ch}. [{act.action_type}] {act.description}" for ch, act in zip(letters, menu)]
        diag = st.diagnostic
        sg_str = (
            f"子目标={st.subgoal.phase}({st.subgoal.rationale})"
            if st.subgoal is not None
            else "子目标=GENERAL"
        )
        mem_str = st.memory.summarize_for_prompt(max_items=5)
        if obs_notes:
            mem_str = f"{mem_str} | 最新反馈={obs_notes[-1]}"
        status_txt = (
            f"当前步={st.step_count}/{env.config.max_steps}，主方案#{st.incumbent_id} ({st.incumbent.method})："
            f"连通={st.incumbent.physics['connected']}/{len(st.analyses)}, "
            f"密封率={st.incumbent.physics['sealed_ratio']:.2f}, "
            f"穿插={st.incumbent.physics['intrusion']:.3f}, "
            f"诊断={diag.primary_failure} ({', '.join(diag.reasons)})。\n"
            f"{sg_str}\n"
            f"状态记忆：{mem_str}\n"
            f"可选动作菜单：\n" + "\n".join(lines) + f"\n请决定下一步动作（仅回答{letters}中的一个字母）。"
        )
        imgs = obs_images[-2:] if obs_images else None
        if not imgs:
            out = self.backend.decide_options(self.SYS_TEXT_ONLY, status_txt, images=None, options=letters, adapter_role="policy")
        else:
            out = self.backend.decide_options(self.SYS_ACTION_BW, status_txt, images=imgs, options=letters, adapter_role="policy")
        idx = letters.index(str(out["answer"]))
        return menu[idx], {"prompt": status_txt, "chosen_letter": out["answer"], "logits": out["logits"]}

    def run(self, env: RelicWorldEnv, obs: Dict) -> Dict:
        """Execute episode under the configured controlled ablation mode."""
        if obs["done"]:
            return env.export_result()
        st = env.state
        assert st is not None

        # Modes 1-3 (Frozen-pool comparisons): compare incumbent vs runner-up only (no repair actions)
        if self.mode in (AblationMode.TEXT_ONLY, AblationMode.PASSIVE_STATIC, AblationMode.RELICWORLD_OBS_ONLY):
            diag = st.diagnostic
            if diag.runner_up_id is not None:
                vis = (
                    "text" if self.mode == AblationMode.TEXT_ONLY
                    else ("static" if self.mode == AblationMode.PASSIVE_STATIC else "relicworld")
                )
                pair = diag.worst_pairs[0] if diag.worst_pairs else (
                    sorted(st.analyses.keys(), key=int)[0], sorted(st.analyses.keys(), key=int)[1]
                )
                dec = self._compare_two_branches_vlm(env, st.incumbent_id, diag.runner_up_id, pair, visual_mode=vis)
                if dec["switch"]:
                    env.step(ActionSpec("ADOPT_BRANCH", {"cand_id": diag.runner_up_id}, f"8B({vis}) adopted runner-up"))
            env.step(ActionSpec("COMMIT_AND_STOP", {}, f"8B({self.mode.value}) settled frozen pool"))
            return env.export_result()

        # Mode 4 & 5: FIXED_BOARD_OBS (passive dumped 2x2 board, no active OBSERVE_* choices)
        #          vs RELICWORLD_FULL (true on-demand active perception + composable ops + rollback/pivot)
        is_fixed_board = (self.mode == AblationMode.FIXED_BOARD_OBS)
        done = obs["done"]
        start_imgs = getattr(self.backend, "images_viewed_count", 0)

        # Phase A: Check competitive pool-internal runner-up first via 5-channel verifier
        if (not done) and st.diagnostic.runner_up_id is not None and abs(st.diagnostic.phys_margin_to_runner_up) <= self.max_phys_override:
            pair0 = st.diagnostic.worst_pairs[0] if st.diagnostic.worst_pairs else (
                sorted(st.analyses.keys(), key=int)[0], sorted(st.analyses.keys(), key=int)[1]
            )
            dec0 = self._compare_two_branches_vlm(
                env, st.incumbent_id, st.diagnostic.runner_up_id, pair0, visual_mode="relicworld"
            )
            if dec0["switch"]:
                obs, _, done, _ = env.step(
                    ActionSpec("ADOPT_BRANCH", {"cand_id": st.diagnostic.runner_up_id}, "8B adopted pool runner-up"),
                    render_next_obs=False,
                )

        # Phase B: Multi-turn autonomous exploration (active perception vs fixed board) + composable ops
        if is_fixed_board:
            # Passive fixed-board ablation: dump full 2x2 diagnostic board upfront without on-demand selection
            init_img = render_diagnostic_board(st, tile_size=env.config.tile_size)
        else:
            init_img = obs.get("overview_image") or obs.get("diagnostic_image")
        obs_images: List[Image.Image] = [init_img] if init_img is not None else []
        obs_notes: List[str] = []
        obs_done = is_fixed_board

        while not done:
            st = env.state
            assert st is not None
            legal: List[ActionSpec] = obs["legal_actions"]

            if is_fixed_board:
                # Fixed board never offers on-demand OBSERVE_* actions; directly picks ops from dumped 2x2 board
                op_menu = select_diverse_op_menu(legal, max_ops=5, deprioritize_types=st.memory.rejected_families)
                menu = list(op_menu)
            else:
                obs_menu = [a for a in legal if a.action_type.startswith("OBSERVE_")][: (4 if not obs_done else 1)]
                op_menu = select_diverse_op_menu(legal, max_ops=5, deprioritize_types=st.memory.rejected_families)
                menu = (obs_menu + op_menu[:2]) if not obs_done else (op_menu[:5] + obs_menu)

            if not any(a.action_type == "COMMIT_AND_STOP" for a in menu):
                menu.append(ActionSpec("COMMIT_AND_STOP", {}, "Accept current incumbent layout and finish episode"))

            chosen, _ = self._choose_action_vlm(env, menu, obs_images, obs_notes)
            obs, _, done, info = env.step(chosen, render_next_obs=False)

            if done:
                break

            if chosen.action_type.startswith("OBSERVE_"):
                obs_done = True

            if obs.get("action_image") is not None:
                obs_images.append(obs["action_image"])
            if info.get("note"):
                obs_notes.append(str(info["note"]))

            # Post-execution 5-channel verification + structured physical rejection attribution (P1.2)
            if obs.get("new_candidates") and st.vlm_calls_used < env.config.max_vlm_calls:
                best_new = max(obs["new_candidates"], key=lambda cid: float(st.pool[cid].physics["utility"]))
                h_inc = st.incumbent
                h_new = st.pool[best_new]
                pair = st.diagnostic.worst_pairs[0] if st.diagnostic.worst_pairs else (
                    sorted(st.analyses.keys(), key=int)[0], sorted(st.analyses.keys(), key=int)[1]
                )
                dec = self._compare_two_branches_vlm(env, st.incumbent_id, best_new, pair, visual_mode="relicworld")
                du = float(h_new.physics["utility"] - h_inc.physics["utility"])
                dpen = float(h_new.physics["intrusion"] - h_inc.physics["intrusion"])
                dout = float(h_new.physics.get("outlier_penalty", 0.0) - h_inc.physics.get("outlier_penalty", 0.0))
                outlier_ok = (dout <= 0.12)

                if dec["switch"] or (outlier_ok and du >= 0.45 and dec["ans_fwd"] == "B" and dec["ans_rev"] == "A"):
                    obs, _, done, _ = env.step(
                        ActionSpec("ADOPT_BRANCH", {"cand_id": best_new}, f"8B adopted novel #{best_new}"),
                        render_next_obs=False,
                    )
                    st.memory.attempts.append({
                        "step": st.step_count, "action": chosen.action_type, "outcome": "ADOPTED",
                        "delta_u": round(du, 2), "delta_pen": round(dpen, 3), "delta_out": round(dout, 2),
                        "vlm_margin": round(float(dec["vlm_margin"]), 2), "reason": "verified_gain",
                    })
                    obs_notes.append(f"Adopted #{best_new} (dU={du:+.2f}, dPen={dpen:+.3f})")
                    if is_fixed_board and not done:
                        obs_images = [render_diagnostic_board(st, tile_size=env.config.tile_size)]
                else:
                    # Structured physical + visual attribution for next-turn orthogonal pivot
                    if not outlier_ok:
                        reason = f"outlier_worsened({dout:+.2f})"
                    elif dpen > 0.03:
                        reason = f"intrusion_worsened({dpen:+.3f})"
                    else:
                        reason = f"vlm_rejected(m={dec['vlm_margin']:+.2f},dU={du:+.2f})"
                    st.memory.rejected_families.add(chosen.action_type)
                    st.memory.attempts.append({
                        "step": st.step_count, "action": chosen.action_type, "outcome": "REJECTED_ROLLBACK",
                        "delta_u": round(du, 2), "delta_pen": round(dpen, 3), "delta_out": round(dout, 2),
                        "vlm_margin": round(float(dec["vlm_margin"]), 2), "reason": reason,
                    })
                    obs_notes.append(f"Rejected {chosen.action_type} #{best_new}: {reason} -> pivot")
            elif chosen.action_type in (
                "LOCKED_SUBASSEMBLY_REPAIR", "CHAINED_COMPOSE",
                "REPLACE_ADJACENCY", "REARRANGE_SUBASSEMBLY", "REGENERATE_ASSEMBLY", "LOCAL_ICP_ALIGN",
            ):
                st.memory.rejected_families.add(chosen.action_type)
                st.memory.attempts.append({
                    "step": st.step_count, "action": chosen.action_type, "outcome": "NO_NOVEL_CAND",
                    "delta_u": 0.0, "delta_pen": 0.0, "delta_out": 0.0, "vlm_margin": 0.0, "reason": "no_novel_layout",
                })
                obs_notes.append(f"{chosen.action_type} yielded no novel layout -> pivot")

        res = env.export_result()
        res["n_images_viewed"] = int(getattr(self.backend, "images_viewed_count", 0) - start_imgs)
        res["observations_log"] = list(st.memory.observations)
        res["attempts_log"] = list(st.memory.attempts)
        return res


def build_bw_action_inputs(proc, images: Sequence[Image.Image], status_txt: str, device: str = "cuda"):
    """100% isomorphic multi-modal encoder for RelicWorld decision-maker action selection."""
    content = [{"type": "image", "image": im} for im in images]
    content.append({"type": "text", "text": status_txt})
    msg = [
        {"role": "system", "content": [{"type": "text", "text": Frozen8BAgent.SYS_ACTION_BW}]},
        {"role": "user", "content": content},
    ]
    return proc.apply_chat_template(
        msg, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)


def build_bw_compare_inputs(proc, image: Image.Image, focus_pair: Tuple[str, str], device: str = "cuda"):
    """100% isomorphic chat-template encoder shared by RelicWorld QLoRA training & inference."""
    q = Frozen8BAgent.USER_COMPARE_BW_TEMPLATE.format(pair=tuple(focus_pair))
    msg = [
        {"role": "system", "content": [{"type": "text", "text": Frozen8BAgent.SYS_COMPARE_BW}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": q},
            ],
        },
    ]
    return proc.apply_chat_template(
        msg, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(device)


def run_episode(
    env: RelicWorldEnv,
    meshes: Dict,
    *,
    mode: AblationMode = AblationMode.POMDP_GEOMETRY,
    vlm_backend: Optional[LocalQwen3VLBackend] = None,
    precomputed_analyses: Optional[Dict] = None,
    solver_cache: Optional[Dict] = None,
) -> Dict:
    """Unified entry point to run one episode under any controlled ablation mode."""
    render_init = (mode == AblationMode.RELICWORLD_FULL)
    obs, reset_info = env.reset(
        meshes,
        precomputed_analyses=precomputed_analyses,
        solver_cache=solver_cache,
        render_initial_obs=render_init,
    )
    if mode == AblationMode.POMDP_GEOMETRY:
        policy = POMDPGeometryPolicy()
        res = policy.run(env, obs)
    else:
        if vlm_backend is None:
            raise ValueError(f"AblationMode {mode} requires a LocalQwen3VLBackend instance")
        agent = Frozen8BAgent(vlm_backend, mode=mode)
        res = agent.run(env, obs)

    res["ablation_mode"] = mode.value
    res["reset_info"] = reset_info
    return res
