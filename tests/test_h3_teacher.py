"""P1-A frozen panel and dense output contracts without model weights."""

from itertools import product
from types import SimpleNamespace
import unittest

from tools.h3_author_compare.response_analysis import (
    ROLES,
    SCOPES,
    TEACHERS,
    TERMS,
    compare_panel,
    pilots,
    summarize,
    suffix_diagnostics,
)

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import teacher_replay as replay
    from tools.h3_author_compare.joint_runtime import _score
    from tools.h3_author_compare.velocity import project_velocity, relative_sse, time_rows


class ResponseTest(unittest.TestCase):
    def test_separate_actions_and_shared_choice(self):
        actions = list(product(range(4), repeat=4))
        design = pilots(actions)
        self.assertEqual(len(design), 14)
        self.assertNotIn(0, design)
        self.assertEqual(sum(sum(bool(i) for i in actions[j]) == 1 for j in design), 12)
        by_role = {"audio": [4, 1, 5] + [7] * 253, "video": [6, 7, 4] + [7] * 253}
        scores = {k: {s: by_role for s in SCOPES} for k in (*TEACHERS, "motion", *TERMS)}
        summary = summarize(scores, design)
        self.assertEqual(summary["held_actions"], 241)
        self.assertEqual(summary["selections"]["ctrl_design"], 1)
        self.assertEqual(summary["readers"]["ctrl"]["design"]["unseen_video"]["gain"], -1)
        fake = {"base": dict(audio=0.1, video=0.2), "1": dict(audio=0.4, video=0.1)}
        out = suffix_diagnostics(
            scores, summary["selections"], {"relative_sse": dict(dense=fake, m5=fake)}
        )
        self.assertEqual(out["unique_including_base"], 2)
        self.assertEqual(out["selected"]["ctrl_design"]["video"]["velocity_gain_rel"], 0.5)
        self.assertLess(out["selected"]["ctrl_design"]["audio"]["velocity_gain"], 0)
        self.assertIsNone(compare_panel([1, 1], [1, 1], [0, 1])["rho_joint"])


@unittest.skipIf(torch is None, "requires torch")
class PairedTests(unittest.TestCase):
    def test_control_scope(self):
        m = torch.zeros(3, 5, 5, dtype=torch.bool)
        ctrl, all_heads = replay.teacher_masks(
            SimpleNamespace(mask=m, menus=[dict(head=2, block=3), dict(head=0, block=4)])
        )
        self.assertEqual((ctrl.sum().item(), all_heads.sum().item()), (10, 30))
        self.assertFalse(m.any())
        self.assertFalse((ctrl & ~all_heads).any())

    def test_signed_teacher_gain_and_denominators(self):
        x = torch.tensor([[5.0], [3.0]])
        z = x + torch.tensor([[1.0], [-2.0]])
        teachers = {"all": x + 3, "ctrl": x - 1}
        expected = torch.tensor([8.0, -16.0], dtype=torch.float64)
        self.assertTrue(torch.equal(replay.checks(x, z, teachers), expected.expand(2, -1)))
        self.assertLess(float(replay.gains_check(x, z, teachers, [1, 1])[:, [0, 2, 3]].max()), 1e-14)

    def test_disjoint_roles_position_holdout_and_weighted_ratios(self):
        n = 64
        tokens = {"audio": torch.arange(n), "video": torch.arange(n, 2 * n)}
        old = torch.tensor([0, 1, n, n + 1, 2, 3, n + 2, n + 3, 4, 5, n + 4, n + 5])
        w = SimpleNamespace(
            reader=old,
            dev="cpu",
            ids=torch.arange(2 * n) // 4,
            next_mask=torch.ones(2, 32, 32, dtype=torch.bool),
            actors=[0],
        )
        g = torch.Generator().manual_seed(100)
        x, z, t = torch.randn(3, 2 * n, 4, generator=g).unbind()
        previous = dict(train_reader_ids=[6, n + 6], heldout_reader_ids=[7, n + 7])
        splits, _ = replay.make_scopes(w, tokens, x, [z], previous)
        for i, role in enumerate(ROLES):
            pool = splits[role]
            self.assertEqual(set(pool), set(SCOPES))
            self.assertTrue(torch.equal(pool["unseen"][0], torch.arange(9, n, 4) + n * i))
            for key in ("design", "uniform", "audit", "original"):
                self.assertFalse(torch.isin(pool[key][0], pool["unseen"][0]).any())
            for key in ("design", "uniform"):
                self.assertTrue((pool[key][0] >= n * i + 8).all())
        refs = {name: t * (i + 1) for i, name in enumerate(TEACHERS)}
        loss = [_score(state[old], t[old]) for state in (x, z)]
        oracle = {"losses": {k: [m[k].item() for m in loss] for k in loss[0]}}
        table, _ = replay.reduce_panel(enumerate([x, z]), splits, refs, x, oracle, old)
        for role in ROLES:
            ids, weights = splits[role]["design"]
            denom = weights @ replay.energy(t[ids])
            sse = weights @ replay.energy(z[ids].double() - t[ids].double())
            self.assertAlmostEqual(table["all"]["design"][role][1], (sse / denom).item())
            alignment = -2 * (t[ids].double() - x[ids]) * (z[ids].double() - x[ids])
            self.assertAlmostEqual(
                table["all_alignment"]["design"][role][1], ((weights @ alignment.sum(-1)) / denom).item()
            )

    def test_full_output_then_gather(self):
        calls = []

        def head(x):
            calls.append(tuple(x.shape))
            return x

        def norm(x, temb, ids):
            return x + temb[ids]

        heads = SimpleNamespace(proj_out=torch.nn.Identity(), audio_proj_out=head, norm_out=norm)
        heads.proj_out.weight = torch.empty(1, dtype=torch.float32)
        ctx = SimpleNamespace(temb=torch.tensor([[1.0], [4.0]]), indices=torch.tensor([2, 4, 3, 1]))
        x = torch.zeros(1, 4, 1)
        y = project_velocity(
            heads, x, ctx, {"video": torch.tensor([1, 0]), "audio": torch.tensor([2])}, 3
        )
        self.assertEqual(calls, [(1, 4, 1)])
        self.assertEqual(y["video"].tolist(), [[4.0], [1.0]])
        self.assertEqual(relative_sse(y["audio"] * 2, y["audio"]), 1)
        with self.assertRaises(ValueError):
            time_rows(ctx.indices, 3, 1)
        with self.assertRaises(ValueError):
            relative_sse(x, x)
