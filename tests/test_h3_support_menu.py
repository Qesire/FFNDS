"""Offline scaling controls on uneven toy blocks and a two-block CPU fixture."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_h3_author_calibrator as fixture

torch = fixture.torch
if torch is not None:
    from test_h3_joint_runtime import Layout, run_cpu
    from tools.h3_author_compare.support_menu import build_menu, pooled_scores, verify_ceiling
    from tools.h3_author_compare import support_replay as replay


@unittest.skipIf(torch is None, "requires torch")
class SupportTests(unittest.TestCase):
    def test_nested_and_uneven_integer_costs(self):
        source = torch.tensor([0, 1, 1, 1, 1, 2, 2, 5, 6, 6])
        target, protected = source >= 5, source == 0
        base = torch.ones(2, 10, 10, dtype=torch.bool)
        base[0, 1, 5:7] = False  # one source initially absent
        sizes = torch.arange(1, 11)
        menu = build_menu(base, protected, source, target, torch.zeros_like(base, dtype=torch.float), 2)
        verify_ceiling(menu, protected, source, target)
        self.assertEqual(torch.cat(menu.groups).sort().values.tolist(), list(range(1, 7)))
        self.assertTrue(torch.equal(base, menu.apply([0, 0])))
        original = replay._budget(base, sizes)
        last = base
        for level in range(1, 5):
            mask = menu.apply([level, level])
            self.assertFalse((mask & ~last).any())
            saved = replay.costs(base, mask, sizes, original)["saved"]
            self.assertEqual(
                saved["pairs"], sum((i + 1) * (j + 1) for _, i, j in torch.nonzero(base ^ mask).tolist())
            )
            last = mask
        self.assertEqual(torch.where(last[0, 1])[0].tolist(), [0, 1, 7, 8])
        self.assertEqual(torch.where(last[1, 1])[0].tolist(), [0, 1, 5, 7, 8])
        for invalid in ([0], [0, 5], [-1, 0], [0.25, 1]):
            with self.assertRaises(ValueError):
                menu.apply(invalid)

    def test_pooled_scores_on_noncontiguous_rows(self):
        ids = torch.tensor([1, 0, 1, 0, 1, 2])
        sizes = torch.bincount(ids)
        q = torch.arange(24).view(2, 6, 2).float()
        mean = torch.stack([q[:, ids == b].mean(1) for b in range(3)], 1)
        expected = mean @ mean.transpose(-2, -1) / (2**0.5) + sizes.log()
        torch.testing.assert_close(pooled_scores(q, q, ids, sizes), expected)

    def test_negative_pair_savings_not_clipped(self):
        samples = dict(m5=[1, 2, 3], q1=[2, 3, 2])
        budget = replay.timing_budget(samples, 4)["q1"]
        self.assertEqual(budget["break_even_ms"]["22"], -22)
        self.assertEqual(budget["after_menu_ms"]["23"], -27)
        self.assertEqual(budget["faster_pairs"], 1)

    def test_two_block_replay(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(1024)
        layout = Layout()
        mask = torch.eye(16, dtype=torch.bool).expand(2, -1, -1).clone()
        mask[:, :4, :] = mask[:, :, :4] = True
        mask[:, 4:, 4:7] = True
        mask[:, 4:, 12:14] = True
        snapshot = mask.clone()
        model = fixture.FixtureModel(fixture.FixtureSparse(layout)).eval()
        cfg = replay.CalibrationConfig(
            layers=(0,), actor_heads=(0, 1), candidate_swaps=16, modal_kl_slack=10.0
        )
        phase = torch.arange(32, dtype=torch.float32)[:, None].repeat(1, 2) * 0.11
        ctx = replay._BlockInput(
            torch.randn(1, 32, 8),
            torch.randn(1, 4),
            layout.block_source[layout.block_id] % 3,
            (phase.cos(), phase.sin()),
        )
        inputs = (*model.transformer_blocks, ctx, fixture.rotate, layout, mask, mask.clone(), [], [])
        previous = dict(
            layer=0, record_step=5, accepted_swaps=0, joint={"baseline": {}}, actor_block_ids=[]
        )
        log = dict(layer=0, step=5, baseline={})
        times = dict(ms={k: [1, 2] for k in ("m5", "q1", "q2", "q4")})
        with (
            torch.inference_mode(),
            patch.object(replay, "_run", run_cpu),
            patch.object(replay, "CalibrationConfig", return_value=cfg),
            patch.object(replay, "measure_masks", return_value=times),
        ):
            result = replay.replay(inputs, log, previous, layout.protected)
        self.assertEqual(result["old_drop_max_saved"], dict(tiles=4, pairs=16))
        self.assertTrue(result["q2_composed_exactly"])
        self.assertTrue(torch.equal(snapshot, mask))
        self.assertGreater(result["actions"]["q4"]["saved"]["pairs"], 16)
        self.assertGreater(result["actions"]["q4"]["vs_m5"]["audio"]["changed_rows"], 0)
