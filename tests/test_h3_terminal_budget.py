"""Uneven blocks, real row coordinates and equal-work E3 controls."""

from itertools import product
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import terminal_budget as budget
    from tools.h3_author_compare.support_menu import pooled_scores


@unittest.skipIf(torch is None, "requires torch")
class TerminalBudgetTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(93)
        src = torch.arange(64) % 7
        self.lengths = torch.arange(64) % 3 + 2
        ids = torch.arange(64).repeat_interleave(self.lengths)
        ids = ids[torch.randperm(len(ids), generator=g)]
        self.layout = SimpleNamespace(block_id=ids, block_source=src)
        self.protected = src == 0
        self.base = torch.ones(3, len(src), len(src), dtype=torch.bool)
        self.base[0, 1, src == 2] = False
        self.q, self.k = torch.randn(2, 3, len(ids), 8, generator=g)

    def build(self):
        return budget.build(self.base, self.protected, self.layout, self.q, self.k)

    def test_exact_per_head_length_histogram_and_original_rows(self):
        source, ids = self.layout.block_source, self.layout.block_id
        menu = self.build()
        json.dumps(menu.stats, allow_nan=False)
        unchanged = self.protected | (source == 5) | (source == 6)
        self.assertTrue(torch.equal(torch.cat(menu.rows).sort().values, torch.where(~unchanged[ids])[0]))
        for blocks, rows in zip(menu.groups, menu.rows, strict=True):
            self.assertTrue(torch.equal(rows, torch.where(torch.isin(ids, blocks))[0]))
        self.assertTrue(torch.equal(menu.mask_at([0] * 4), self.base))
        primary = self.base ^ menu.mask_at([1] * 4)
        self.assertTrue(primary.any())
        for action in product((1, 2, 3), repeat=4):
            m = menu.mask_at(action)
            self.assertFalse((m & ~self.base).any())
            delta = m ^ self.base
            self.assertFalse(delta.diagonal(dim1=1, dim2=2).any())
            self.assertFalse(delta[:, unchanged].any())
            self.assertFalse(delta[:, :, self.protected].any())
            for s in source.unique():
                self.assertTrue(
                    torch.equal(m[:, :, source == s].any(-1), self.base[:, :, source == s].any(-1))
                )
            for length in self.lengths.unique():
                cols = self.lengths == length
                self.assertTrue(torch.equal(delta[:, :, cols].sum(-1), primary[:, :, cols].sum(-1)))
            self.assertEqual(budget._budget(delta, self.lengths), menu.stats["saved"])
        for i in range(4):
            single = menu.mask_at([2 * int(j == i) for j in range(4)])
            changed = (self.base ^ single).any(0).any(-1)
            self.assertFalse(changed[~torch.isin(torch.arange(len(source)), menu.groups[i])].any())
            self.assertTrue(changed.any())

    def test_mean_score_and_variance_correction(self):
        # One feature makes the diagonal variance approximation exact.
        ids = self.layout.block_id
        q, k = self.q[:, :, :1], self.k[:, :, :1]
        raw, corrected = budget._scores(q, k, ids, self.lengths)
        torch.testing.assert_close(raw, pooled_scores(q, k, ids, self.lengths))
        for i, j in ((0, 5), (2, 11), (23, 23)):
            logits = (q[:, ids == i] @ k[:, ids == j].transpose(1, 2)).flatten(1)
            expected = logits.var(-1, unbiased=False) * 0.5
            torch.testing.assert_close(corrected[:, i, j] - raw[:, i, j], expected)

    def test_invalid_or_degenerate_alternatives(self):
        menu = self.build()
        for a in ((0, 1, 2), (0, 1, 2, 4), (2, 1, False, 0), (1, 1, 1, 1.0)):
            with self.assertRaises(ValueError):
                menu.mask_at(a)
        self.q.zero_()
        self.k.zero_()
        with self.assertRaisesRegex(ValueError, "degenerate"):
            self.build()

    def test_timing_deduplicates_mass_and_keeps_negative_savings(self):
        menu = self.build()
        samples = dict(m5=[1, 2, 1], **{"1111": [2, 3, 2], "1232": [0.5, 0.6, 0.7]})
        with patch.object(budget, "measure_masks", return_value={"ms": samples}) as fn:
            timing = budget.measure(
                menu, (self.q, self.k, self.k), [(1, 1, 1, 1), (1, 2, 3, 2), (1, 2, 3, 2)]
            )
        masks = fn.call_args.args[2]
        self.assertEqual(list(masks), list(samples))
        self.assertTrue(torch.equal(masks["1232"], menu.mask_at([1, 2, 3, 2])))
        self.assertEqual(timing["paired"]["1111"]["break_even_ms"]["22"], -22)
        self.assertEqual(timing["paired"]["1232"]["faster_pairs"], 3)
