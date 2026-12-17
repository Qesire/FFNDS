"""Functional-routing math, native finalist interfaces and sparse work tests."""
import math
import os
import types
import unittest

try:
    import torch
    from torch import nn
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.functional_runtime import (
        key_moments, log_mass_intervals, probability_bounds, exact_block_mass,
        interval_boundary, modal_competition, finite_head_outputs,
        next_reader_partition, next_reader_replace, finite_tail_estimate, drift_probe,
        ReaderPartitionTable, ModalMassTable,
    )
    from tools.h3_author_compare.math_ops import masked_row_attention
    from tools.h3_author_compare.sparse_executor import gathered_attention, packed_layout, flex_block_attention


@unittest.skipIf(torch is None, "requires torch")
class FunctionalRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(20261217)
        self.ids = torch.tensor([0, 1, 2, 0, 3, 2, 1, 3, 2, 4, 3, 1, 2])
        self.k = torch.randn(len(self.ids), 8)
        self.v = torch.randn_like(self.k)
        self.q = torch.randn(5, 8)
        self.logits = self.q @ self.k.T / math.sqrt(8)
        self.keep = torch.tensor([True, True, True, False, True])

    def test_bounds_enclose_actual_ragged_tiles(self):
        moments = key_moments(self.k, self.ids, 5, rank=2)
        lo, hi = log_mass_intervals(self.q, moments)
        actual = torch.stack([self.logits[:, self.ids == i].logsumexp(-1)
                              for i in range(5)], -1)
        self.assertTrue(bool((lo <= actual + 1e-5).all()))
        self.assertTrue(bool((actual <= hi + 1e-5).all()))
        a, b = probability_bounds(lo, hi)
        p = exact_block_mass(self.logits, self.ids, 5)
        self.assertTrue(bool((a <= p + 1e-5).all()))
        self.assertTrue(bool((p <= b + 1e-5).all()))

    def test_finite_action_zu_preserves_joint_value_and_denominator(self):
        swaps = [(1, 3), (2, 3), (4, 3)]
        outputs = finite_head_outputs(self.logits, self.v, self.ids, self.keep, swaps)
        for i, (drop, add) in enumerate(swaps):
            keep = self.keep.clone()
            keep[drop], keep[add] = False, True
            direct = self.logits.masked_fill(~keep[self.ids], -math.inf).softmax(-1) @ self.v
            torch.testing.assert_close(outputs[i], direct, atol=2e-6, rtol=2e-6)

    def test_fixed_reader_complement_reused_exactly_fp32(self):
        q, k, v = self.q[None], self.k[None], self.v[None]
        rows = torch.tensor([2, 5, 8])
        common = next_reader_partition(q, k, v, rows)
        kb, vb = k[:, rows] + 0.2, v[:, rows] - 0.1
        actual = next_reader_replace(q, common, kb, vb)
        newk, newv = k.clone(), v.clone()
        newk[:, rows], newv[:, rows] = kb, vb
        expected = masked_row_attention(q, newk, newv)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_cached_reader_table_combines_committed_and_candidate_states(self):
        q, k, v = self.q[None], self.k[None], self.v[None]
        a, b = torch.tensor([0, 3]), torch.tensor([2, 5, 8, 12])
        table = ReaderPartitionTable(q, k, v, {0: a, 2: b})
        ka, va = k[:, a] + .2, v[:, a] + .4
        table.replace(0, ka, va)
        kb, vb = k[:, b] - .3, v[:, b] + .1
        result = next_reader_replace(q, table.complement(2), kb, vb)
        kk, vv = k.clone(), v.clone()
        kk[:, a], vv[:, a] = ka, va
        kk[:, b], vv[:, b] = kb, vb
        torch.testing.assert_close(result, masked_row_attention(q, kk, vv), atol=2e-6, rtol=2e-6)

    def test_cached_modal_table_preserves_group_identity(self):
        source = torch.tensor([0, 0, 1, 2, 3])
        table = ModalMassTable(self.logits, self.ids, source)
        retained = table.retained(self.keep)
        kl, lost, mask = table.swapped(self.keep, retained, 4, 3)
        keep = self.keep.clone()
        keep[4], keep[3] = False, True
        expected, count, missing = modal_competition(
            self.logits, source[self.ids], keep[self.ids], return_missing=True)
        self.assertAlmostEqual(kl, expected, places=6)
        self.assertEqual(lost, count)
        self.assertTrue(torch.equal(mask, missing))
        _, _, before = table.score(retained)
        self.assertTrue(bool((mask & ~before).any()))
        self.assertEqual(int(before.sum()), int(mask.sum()))

    def test_modal_competition_captures_shared_denominator(self):
        logits = torch.zeros(1, 4)
        source = torch.tensor([0, 0, 1, 1])
        kl0, lost0 = modal_competition(logits, source, torch.ones(4, dtype=torch.bool))
        kl1, lost1 = modal_competition(logits, source, torch.tensor([True, False, True, True]))
        kl2, lost2 = modal_competition(logits, source, torch.tensor([False, False, True, True]))
        self.assertEqual((kl0, lost0), (0., 0))
        self.assertGreater(kl1, kl0)
        self.assertEqual(lost1, 0)
        self.assertGreater(kl2, kl1)
        self.assertEqual(lost2, 1)

    def test_drift_bound_and_sampled_actual_coverage(self):
        keep = self.keep[self.ids]
        old_mass = (self.logits.softmax(-1)*keep).sum(-1)
        new_logits = self.logits + torch.randn_like(self.logits)*0.4
        report, actual = drift_probe(new_logits, self.logits, keep, old_mass,
                                     mass_drop=.05, absolute_floor=.9)
        self.assertLessEqual(report["min_certificate"], float(actual.min()) + 1e-6)
        self.assertAlmostEqual(report["min_actual"], float(actual.min()), places=6)
        self.assertGreaterEqual(report["max_span"], 0.)

    def test_finite_tail_uses_original_low_dimensional_action_span(self):
        dim, inner, n, h, d = 64, 80, 3, 2, 32
        class Swi(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(dim, 2*inner, bias=False)
        fused = Swi()
        down = nn.Linear(inner, dim, bias=False)
        wo = nn.Linear(h*d, dim, bias=False)
        norm = nn.RMSNorm(dim, eps=1e-5)
        shift = torch.randn(n, dim)*0.1
        scale = torch.randn(n, dim)*0.1
        gate = torch.randn(n, dim)*0.2
        ga = torch.randn(n, dim)*0.2
        block = types.SimpleNamespace(
            ff=types.SimpleNamespace(net=[fused, None, down]), norm2=norm,
            attn=types.SimpleNamespace(to_out=[wo, nn.Identity()]),
            adaln_proj=lambda _: (shift, scale, ga, shift, scale, gate))
        context = types.SimpleNamespace(hidden=torch.randn(1, n, dim), indices=torch.arange(n), temb=None)
        heads = torch.randn(h, n, d)
        atoms = torch.randn(2, n, d)*0.1
        coeff = torch.randn(16, 2)
        candidates = heads[0][None] + torch.einsum("ri,imd->rmd", coeff, atoms)
        states, report = finite_tail_estimate(block, context, torch.arange(n), heads, 0, candidates,
                                             rank_rtol=1e-4, span_rtol=1e-3)
        self.assertTrue(report["used"], report)
        self.assertLess(report["projection_mac_ratio"], 1.)
        for i, estimate in enumerate(states):
            actual_heads = heads.clone()
            actual_heads[0] = candidates[i]
            z = context.hidden[0] + ga*wo(actual_heads.transpose(0, 1).flatten(1, 2))
            up, g = fused.proj(norm(z)*(1+scale)+shift).chunk(2, -1)
            actual = z + gate*down(up*torch.nn.functional.silu(g))
            torch.testing.assert_close(estimate[0], actual, atol=2e-5, rtol=2e-5)

    def test_actual_gather_skips_masked_keys_and_inverse_packing(self):
        n = len(self.ids)
        q, k, v = [torch.randn(2, n, 8) for _ in range(3)]
        mask = torch.rand(2, 5, 5) > .5
        mask |= torch.eye(5, dtype=torch.bool)[None]
        actual = gathered_attention(q, k, v, mask, self.ids, 2)
        dense = masked_row_attention(q, k, v, mask[:, self.ids][:, :, self.ids])
        torch.testing.assert_close(actual, dense, atol=2e-6, rtol=2e-6)
        gather, valid = packed_layout(self.ids, 5, tile_size=4)
        torch.testing.assert_close(gather[valid].sort().values, torch.arange(n))
        self.assertEqual(int(valid.sum()), n)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available() and os.environ.get("H3_TEST_FLEX") == "1",
                         "opt-in CUDA flex kernel smoke")
    def test_flex_ragged_native_identity(self):
        ids = self.ids.cuda()
        n = len(ids)
        q, k, v = [torch.randn(2, n, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        mask = (torch.rand(2, 5, 5, device="cuda") > .5) | torch.eye(5, device="cuda", dtype=torch.bool)[None]
        actual = flex_block_attention(q, k, v, mask, ids)
        expected = gathered_attention(q, k, v, mask, ids)
        torch.testing.assert_close(actual.float(), expected.float(), atol=.025, rtol=.035)


if __name__ == "__main__":
    unittest.main()
