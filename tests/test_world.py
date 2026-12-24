"""Unit & integration tests for RelicWorldEnv (strictly using dev_train cases only)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from evaluation.brb_eval import load_case_meshes, scramble_case
from relicworld import (
    AblationMode,
    ActionSpec,
    RelicWorldConfig,
    RelicWorldEnv,
    Frozen8BAgent,
    POMDPGeometryPolicy,
    render_branch_comparison_board,
    render_cross_section_slice,
    render_diagnostic_board,
    render_semantic_conflict_view,
    run_episode,
)


class _Mock8BBackend:
    """Deterministic mock backend verifying Dual-LoRA adapter_role routing & all ablation paths."""

    def __init__(self):
        self.calls = []
        self.images_viewed_count = 0

    def decide_options(self, system_prompt, user_prompt, *, images=None, options="AB", adapter_role="policy"):
        n_im = 0 if images is None else len(images)
        self.images_viewed_count += n_im
        self.calls.append({"n_images": n_im, "options": options, "adapter_role": adapter_role})
        if len(options) == 2:
            return {"answer": "B", "logits": [0.2, 1.8], "options": options, "adapter_role": adapter_role}
        return {"answer": options[0], "logits": [2.0] + [0.0] * (len(options) - 1), "options": options, "adapter_role": adapter_role}


class TestRelicWorldEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads((PROJECT / "datasets/dev" / "manifest.json").read_text(encoding="utf-8"))
        dev_train = [c for c in manifest["cases"] if c["split"] == "dev_train"]
        # Pick 1 small 3-4p case and 1 harder 5-8p vessel/plate case strictly from dev_train
        cls.easy_case = next(c for c in dev_train if c["num_parts"] in (3, 4))
        cls.hard_case = next(
            (c for c in dev_train if c["num_parts"] >= 5 and c["category"] in ("Bowl", "Plate", "Mirror", "Ring", "WineGlass", "Teacup")),
            dev_train[10],
        )

    def _load_scrambled(self, case_meta, seed=2026):
        meshes = load_case_meshes(PROJECT / "datasets/dev", case_meta["files"])
        scrambled, gt_poses, _ = scramble_case(meshes, seed=seed)
        return scrambled, gt_poses

    def test_reset_render_and_pomdp_policy(self):
        meshes, _ = self._load_scrambled(self.hard_case, seed=2026)
        env = RelicWorldEnv(RelicWorldConfig(max_steps=4, tile_size=280, seed=42))
        obs, info = env.reset(meshes, render_initial_obs=True)
        self.assertIn(obs["route"], ("fast_path", "slow_path"))
        self.assertIsNotNone(env.state)
        self.assertEqual(len(env.state.meshes), len(meshes))

        # Test all multimodal renderers (including exact mesh_plane cross-section!)
        st = env.state
        pair = st.diagnostic.worst_pairs[0]
        im_slice = render_cross_section_slice(
            st.meshes, st.analyses, st.incumbent.poses, st.conflict_map, pair, plane_mode="normal", tau=st.tau, size=280
        )
        self.assertIsInstance(im_slice, Image.Image)
        self.assertEqual(im_slice.size, (280, 280))

        im_conf = render_semantic_conflict_view(st.conflict_map, size=280)
        self.assertEqual(im_conf.size, (280, 280))

        im_diag = render_diagnostic_board(st, focus_pair=pair, tile_size=280)
        self.assertEqual(im_diag.size, (560, 560))

        out_dir = PROJECT / "outputs/world_debug"
        out_dir.mkdir(parents=True, exist_ok=True)
        im_diag.save(out_dir / f"{self.hard_case['case_id']}_diag.png")

        if len(st.pool) >= 2:
            im_cmp = render_branch_comparison_board(st, st.pool[0], st.pool[1], focus_pair=pair, tile_size=224)
            im_cmp.save(out_dir / f"{self.hard_case['case_id']}_cmp.png")

        # Run POMDP pure-geometry policy end-to-end
        policy = POMDPGeometryPolicy()
        res = policy.run(env, obs)
        self.assertEqual(len(res["poses"]), len(meshes))
        self.assertIn("pool_size", res)

    def test_propagated_repair_and_rollback(self):
        meshes, _ = self._load_scrambled(self.easy_case, seed=2027)
        # Force slow path by raising fast_sealed_thresh so we exercise repair + rollback
        env = RelicWorldEnv(RelicWorldConfig(max_steps=5, fast_sealed_thresh=1.01, seed=42))
        obs, _ = env.reset(meshes)
        self.assertEqual(obs["route"], "slow_path")
        init_id = env.state.incumbent_id
        pair = env.state.diagnostic.worst_pairs[0]

        # Test pose-graph-propagated REPAIR_LOCAL_SEAM
        obs2, _, _, _ = env.step(ActionSpec("REPAIR_LOCAL_SEAM", {"pair": pair}, "test repair"))
        # Test pose-graph-propagated FLIP_SYMMETRIC_SHARD
        other_frag = pair[1] if pair[1] != env.state.anchor else pair[0]
        obs3, _, _, _ = env.step(ActionSpec("FLIP_SYMMETRIC_SHARD", {"frag_id": other_frag}, "test flip"))
        # Test ROLLBACK_SNAPSHOT back to snap 0
        obs4, _, _, _ = env.step(ActionSpec("ROLLBACK_SNAPSHOT", {"snap_id": 0}, "rollback"))
        self.assertEqual(env.state.incumbent_id, init_id)

    def test_all_four_8b_ablation_modes_with_mock(self):
        meshes, _ = self._load_scrambled(self.easy_case, seed=2028)
        solver_cache = {}
        for mode in (
            AblationMode.TEXT_ONLY,
            AblationMode.PASSIVE_STATIC,
            AblationMode.RELICWORLD_OBS_ONLY,
            AblationMode.FIXED_BOARD_OBS,
            AblationMode.RELICWORLD_FULL,
        ):
            mock = _Mock8BBackend()
            env = RelicWorldEnv(RelicWorldConfig(max_steps=3, fast_sealed_thresh=1.01, tile_size=224, seed=42))
            res = run_episode(env, meshes, mode=mode, vlm_backend=mock, solver_cache=solver_cache)
            self.assertEqual(res["ablation_mode"], mode.value)
            if mode == AblationMode.TEXT_ONLY:
                self.assertTrue(all(c["n_images"] == 0 for c in mock.calls))
            elif mode == AblationMode.RELICWORLD_FULL:
                self.assertTrue(any(c["adapter_role"] == "policy" for c in mock.calls))
                self.assertIsNotNone(env.state.subgoal)

        # Also test P3.1 LOCKED_SUBASSEMBLY_REPAIR & P3.2 CHAINED_COMPOSE directly
        env2 = RelicWorldEnv(RelicWorldConfig(max_steps=4, fast_sealed_thresh=1.01, seed=42))
        env2.reset(meshes, solver_cache=solver_cache)
        env2.step(ActionSpec("LOCKED_SUBASSEMBLY_REPAIR", {"strategy": "bridge"}, "test locked core"))
        env2.step(ActionSpec("CHAINED_COMPOSE", {"chain_type": "match_to_locked"}, "test chained compose"))


if __name__ == "__main__":
    unittest.main()
