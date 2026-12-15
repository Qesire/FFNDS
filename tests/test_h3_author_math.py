"""Real torch checks for H3 comparison mathematics, no model/assets required.

Skip only when torch is unavailable. These tests do not use NumPy substitutes,
load H3 weights, assert generation quality, or claim a measured GPU speedup.
"""
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:
    raise unittest.SkipTest("optional H3 mathematics checks require PyTorch") from exc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
op = import_module("h3_author_compare.math_ops")

class H3AuthorMathTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(20261216)

    def rand(self, *shape, dtype=None):
        return torch.randn(*shape, generator=self.rng, dtype=dtype or torch.float64)

    def tail(self, rows=3, dim=10, inner=17, dtype=None):
        dtype = dtype or torch.float64
        return dict(
            norm_weight=(.7 + .2*self.rand(dim)).to(dtype),
            eps=1e-5,
            scale=(.1*self.rand(rows, dim)).to(dtype),
            shift=(.1*self.rand(rows, dim)).to(dtype),
            gate=(.4 + .1*self.rand(rows, dim)).to(dtype),
            w_gate=(self.rand(inner, dim)/dim**.5).to(dtype),
            w_up=(self.rand(inner, dim)/dim**.5).to(dtype),
            w_down=(self.rand(dim, inner)/inner**.5).to(dtype),
        )

    def test_native_bf16_qk_softmax_cast_pv_semantics(self):
        q, k, v = (self.rand(*shape).to(torch.bfloat16)
                   for shape in ((3, 5, 7), (3, 11, 7), (3, 11, 6)))
        keep = torch.rand(3, 5, 11, generator=self.rng) > .35
        keep[..., 0] = True
        logits = (q @ k.transpose(-1, -2)) * (7**-.5)
        probs = torch.softmax(logits.masked_fill(~keep, -torch.inf).float(), -1)
        expected = probs.to(q.dtype) @ v
        actual, actual_probs = op.masked_row_attention(q, k, v, keep, return_probabilities=True)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual_probs, probs))
        self.assertEqual(actual.dtype, torch.bfloat16)
        # Upcasting QK before the matmul is a different experiment.
        altered = torch.softmax(((q.float() @ k.float().transpose(-1, -2)) * 7**-.5)
                                .masked_fill(~keep, -torch.inf), -1).to(q.dtype) @ v
        self.assertGreater(float((altered.float()-actual.float()).abs().max()), 0)

    def test_same_cost_native_row_swap_and_no_input_mutation(self):
        q, k, v = (self.rand(*shape).to(torch.bfloat16)
                   for shape in ((1, 4, 6), (1, 8, 6), (1, 8, 5)))
        keep = torch.tensor([True, True, True, True, False, True, False, False])
        original = keep.clone()
        result = op.swap_row_attention(q, k, v, keep, [2, 3], [6, 7])
        expected_keep = keep.clone()
        expected_keep[[2, 3]], expected_keep[[6, 7]] = False, True
        self.assertTrue(torch.equal(keep, original))
        self.assertTrue(torch.equal(result.baseline_output, op.masked_row_attention(q, k, v, keep)))
        self.assertTrue(torch.equal(result.candidate_output, op.masked_row_attention(q, k, v, expected_keep)))
        self.assertEqual(result.delta.dtype, torch.float32)
        self.assertTrue(torch.equal(result.delta,
                                    result.candidate_output.float()-result.baseline_output.float()))
        self.assertTrue(torch.equal(result.candidate_keep.sum(-1), keep.sum().expand(1, 4)))
        with self.assertRaises(ValueError):
            op.swap_row_attention(q, k, v, keep, [2], [6, 7])
        with self.assertRaises(ValueError):
            op.masked_row_attention(q, k, v, torch.zeros(8, dtype=torch.bool))

    def block_fixture(self):
        sizes = torch.tensor([2, 4, 4, 3, 3])
        protected = torch.tensor([True, False, False, False, False])
        mask = torch.eye(5, dtype=torch.bool)[None].repeat(2, 1, 1)
        mask[:, 0, :] = True
        mask[:, :, 0] = True
        mask[1, 1, 3] = True
        return sizes, protected, mask

    def test_ragged_budget_protection_and_diagonal(self):
        sizes, protected, mask = self.block_fixture()
        original = mask.clone()
        result = op.validate_block_swap(mask, head=1, query_block=1,
                                       drop_blocks=[3], add_blocks=[4],
                                       block_sizes=sizes, protected_blocks=protected)
        self.assertEqual(result.before_token_pairs, result.after_token_pairs)
        self.assertEqual(result.removed_key_tokens, 3)
        self.assertEqual(result.query_tokens, 4)
        self.assertTrue(torch.equal(mask, original))
        self.assertTrue(torch.equal(result.mask[0], mask[0]))
        self.assertTrue(result.mask[:, protected, :].all())
        self.assertTrue(result.mask[:, :, protected].all())
        self.assertTrue(result.mask.diagonal(dim1=-2, dim2=-1).all())
        for changes in (dict(query_block=0, drop_blocks=[3], add_blocks=[4]),
                        dict(query_block=1, drop_blocks=[0], add_blocks=[4]),
                        dict(query_block=1, drop_blocks=[1], add_blocks=[2]),
                        dict(query_block=1, drop_blocks=[3], add_blocks=[2])):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                op.validate_block_swap(mask, head=1, block_sizes=sizes,
                                       protected_blocks=protected, **changes)

    def test_exact_pair_count_is_not_number_of_tiles(self):
        sizes, _, mask = self.block_fixture()
        explicit = 0
        for h in range(2):
            for i in range(5):
                for j in range(5):
                    if mask[h, i, j]:
                        explicit += int(sizes[i]*sizes[j])
        self.assertEqual(op.block_token_pair_count(mask, sizes), explicit)
        self.assertNotEqual(explicit, int(mask.sum()) * 4*4)

    def test_scaled_zu_merge_extreme_logits_and_empty_partition(self):
        q = torch.ones(2, 3, 1, dtype=torch.float64)
        k = torch.tensor([[[1000.], [999.], [-1000.], [997.]],
                          [[-1000.], [-999.], [-998.], [-997.]]], dtype=torch.float64)
        v = self.rand(2, 4, 5)
        parts = [op.scaled_zu(q, k[:, :2], v[:, :2], accum_dtype=torch.float64),
                 op.scaled_zu(q, k[:, 2:], v[:, 2:], accum_dtype=torch.float64)]
        merged = op.merge_zu(parts)
        expected = torch.softmax(q @ k.transpose(-1, -2), -1) @ v
        torch.testing.assert_close(op.zu_output(merged), expected, atol=1e-13, rtol=1e-13)
        empty = op.scaled_zu(q, k[:, :0], v[:, :0], accum_dtype=torch.float64)
        torch.testing.assert_close(op.zu_output(op.merge_zu([merged, empty])), expected,
                                   atol=1e-13, rtol=1e-13)
        with self.assertRaises(ValueError):
            op.zu_output(empty)

    def test_zu_replacement_matches_full_recompute_and_batch_broadcast(self):
        q, k, v = self.rand(2, 4, 3)*.2, self.rand(2, 9, 3)*.2, self.rand(2, 9, 5)
        newk, newv = self.rand(3, 2, 2, 3)*.2, self.rand(3, 2, 2, 5)
        total = op.scaled_zu(q, k, v, accum_dtype=torch.float64)
        old = op.scaled_zu(q, k[:, :2], v[:, :2], accum_dtype=torch.float64)
        remaining = op.scaled_zu(q, k[:, 2:], v[:, 2:], accum_dtype=torch.float64)
        new = op.scaled_zu(q, newk, newv, accum_dtype=torch.float64)
        replaced = op.replace_zu(total, old, new)
        direct_complement = op.replace_zu(total, old, new, remaining=remaining)
        kk = torch.cat([newk, k[None, :, 2:].expand(3, -1, -1, -1)], -2)
        vv = torch.cat([newv, v[None, :, 2:].expand(3, -1, -1, -1)], -2)
        expected = torch.softmax((q @ kk.transpose(-1, -2))*3**-.5, -1) @ vv
        torch.testing.assert_close(op.zu_output(replaced), expected, atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(op.zu_output(direct_complement), expected, atol=1e-13, rtol=1e-13)

    def test_zu_subtraction_cancellation_requires_positive_complement(self):
        q = torch.ones(1, 1, 1, dtype=torch.float64)
        old = op.scaled_zu(q, torch.tensor([[[1000.]]], dtype=torch.float64),
                          torch.tensor([[[1.]]], dtype=torch.float64), accum_dtype=torch.float64)
        remaining = op.scaled_zu(q, torch.tensor([[[0.]]], dtype=torch.float64),
                                torch.tensor([[[2.]]], dtype=torch.float64), accum_dtype=torch.float64)
        new = op.scaled_zu(q, torch.tensor([[[-1000.]]], dtype=torch.float64),
                          torch.tensor([[[3.]]], dtype=torch.float64), accum_dtype=torch.float64)
        total = op.merge_zu([old, remaining])
        with self.assertRaises(op.ZUCancellationError):
            op.replace_zu(total, old, new)
        actual = op.replace_zu(total, old, new, remaining=remaining)
        self.assertEqual(float(op.zu_output(actual)), 2.)

    def test_zu_does_not_claim_native_bf16_probability_rounding(self):
        q, k, v = (self.rand(*shape).to(torch.bfloat16)
                   for shape in ((2, 7, 5), (2, 13, 5), (2, 13, 4)))
        real_stats = op.zu_output(op.scaled_zu(q, k, v, accum_dtype=torch.float64))
        native = op.masked_row_attention(q, k, v)
        self.assertTrue(torch.isfinite(real_stats).all())
        # The distinction survives casting the statistical readout back to BF16.
        self.assertGreater(float((real_stats.to(torch.bfloat16).float()-native.float()).abs().max()), 0.)

    def test_modal_loss_balances_modalities_not_token_counts(self):
        reference = torch.zeros(3, 1)
        candidate = torch.tensor([[2.], [1.], [1.]])
        ids = torch.tensor([0, 1, 1])
        result = op.modal_state_objective(candidate, reference, modality_ids=ids,
                                         normalization="mean_squared")
        self.assertAlmostEqual(float(result.total), 2.5)
        self.assertEqual(result.token_counts, {0: 1, 1: 2})
        weighted = op.modal_state_objective(candidate, reference, modality_ids=ids,
                                           modality_weights={0: 3., 1: 1.},
                                           normalization="mean_squared")
        self.assertAlmostEqual(float(weighted.total), 3.25)
        candidates = torch.stack([candidate, candidate*2])
        batched = op.modal_state_objective(candidates, reference, modality_ids=ids,
                                          normalization="mean_squared")
        torch.testing.assert_close(batched.total, torch.tensor([2.5, 10.]))
        with self.assertRaises(ValueError):
            op.modal_state_objective(candidate, reference, modality_ids=ids,
                                    modality_weights={0: 1.})

    def test_native_bf16_rounding_can_increase_finite_action_rank(self):
        rng = torch.Generator().manual_seed(9616)
        q = torch.randn(1, 1, 16, generator=rng).bfloat16()
        k = torch.randn(1, 16, 16, generator=rng).bfloat16()
        v = torch.randn(1, 16, 20, generator=rng).bfloat16()
        keep = torch.zeros(16, dtype=torch.bool)
        keep[:8] = True
        logits = (q @ k.transpose(-1, -2))*16**-.5
        def real(mask):
            return (torch.softmax(logits.double().masked_fill(~mask, -torch.inf), -1)
                    @ v.double()).reshape(-1)
        base_real = real(keep)
        base_native = op.masked_row_attention(q, k, v, keep).float().reshape(-1)
        exact, native = [], []
        # Sixteen one-for-one swaps, only eight variable key atoms.
        for old in range(4, 8):
            for new in range(8, 12):
                mask = keep.clone()
                mask[old], mask[new] = False, True
                exact.append(real(mask)-base_real)
                native.append(op.masked_row_attention(q, k, v, mask).float().reshape(-1)-base_native)
        real_rank = int(torch.linalg.matrix_rank(torch.stack(exact), atol=1e-10, rtol=0))
        native_rank = int(torch.linalg.matrix_rank(torch.stack(native), atol=1e-6, rtol=0))
        self.assertLessEqual(real_rank, 8)
        self.assertGreater(native_rank, 8)

    def test_next_reader_objective_keeps_all_head_cross_terms(self):
        reference = torch.zeros(2, 3, 1)
        candidate = torch.ones(2, 3, 1)
        wo = torch.tensor([[1., -1.]])  # two head directions cancel AFTER WO
        result = op.next_reader_objective(candidate, reference, out_weight=wo,
                                          attention_gate=torch.ones(3, 1),
                                          modality_ids=torch.tensor([0, 1, 1]),
                                          normalization="mean_squared")
        self.assertEqual(float(result.total), 0.)
        with self.assertRaises(ValueError):
            op.next_reader_objective(candidate[:1], reference[:1], out_weight=wo,
                                     attention_gate=torch.ones(3, 1),
                                     modality_ids=torch.tensor([0, 1, 1]))

    def test_rms_tail_matches_duck_typed_learned_norm_and_fused_order(self):
        rows, dim, inner = 3, 10, 17
        params = self.tail(rows, dim, inner)
        norm = torch.nn.RMSNorm(dim, eps=params["eps"], dtype=torch.float64)
        norm.weight.data.copy_(params["norm_weight"])
        fused = torch.nn.Linear(dim, 2*inner, bias=False, dtype=torch.float64)
        fused.weight.data.copy_(torch.cat([params["w_up"], params["w_gate"]], 0))
        down = torch.nn.Linear(inner, dim, bias=False, dtype=torch.float64)
        down.weight.data.copy_(params["w_down"])
        block = SimpleNamespace(norm2=norm, ff=SimpleNamespace(
            net=[SimpleNamespace(proj=fused), torch.nn.Identity(), down]))
        adapter = op.tail_parameters_from_h3(block, scale=params["scale"], shift=params["shift"],
                                             gate=params["gate"], fused_gate_first=False)
        z = self.rand(rows, dim)
        n = norm(z)*(1+params["scale"])+params["shift"]
        up, gate_pre = fused(n).chunk(2, -1)
        expected = z + params["gate"]*down(up*F.silu(gate_pre))
        actual = op.rms_swiglu_tail(z, **adapter)
        torch.testing.assert_close(actual, expected, atol=1e-13, rtol=1e-13)

    def test_finite_rms_amortization_is_exact_in_float64(self):
        rows, dim, rank, count = 3, 10, 2, 12
        z = self.rand(rows, dim)
        basis = torch.linalg.qr(self.rand(rows, dim, rank)).Q
        coords = .25*self.rand(count, rows, rank)
        delta = torch.einsum("mds,rms->rmd", basis, coords)
        params = self.tail(rows, dim)
        result = op.amortized_rms_swiglu_tail(z, delta, basis=basis, coords=coords,
                                             compute_dtype=torch.float64, **params)
        direct = torch.stack([op.rms_swiglu_tail(z+dd, **params) for dd in delta])
        torch.testing.assert_close(result.output, direct, atol=2e-13, rtol=2e-13)
        torch.testing.assert_close(result.reference_output, op.rms_swiglu_tail(z, **params),
                                   atol=2e-13, rtol=2e-13)
        self.assertEqual(result.rank, rank)
        self.assertLess(float(result.reconstruction_error), 1e-14)
        self.assertLess(result.projection_mac_ratio, 1.)
        self.assertAlmostEqual(result.projection_mac_ratio,
                               (2*3+count+2*count*3/dim)/(3*count))
        self.assertEqual(result.reference_projection_macs, 3*rows*dim*17)
        self.assertEqual(result.total_projection_macs,
                         result.amortized_projection_macs + result.reference_projection_macs)
        n0 = (F.rms_norm(z, (dim,), params["norm_weight"], params["eps"])
              * (1 + params["scale"]) + params["shift"])
        cache = (F.linear(n0, params["w_gate"]), F.linear(n0, params["w_up"]))
        reused = op.amortized_rms_swiglu_tail(
            z, delta, basis=basis, coords=coords, compute_dtype=torch.float64,
            reference_preactivations=cache,
            reference_state=op.rms_swiglu_tail(z, **params), **params)
        self.assertEqual(reused.reference_projection_macs, 0)
        torch.testing.assert_close(reused.output, direct, atol=2e-13, rtol=2e-13)
        auto = op.amortized_rms_swiglu_tail(z, delta, compute_dtype=torch.float64, **params)
        self.assertEqual(auto.rank, rank)
        torch.testing.assert_close(auto.output, direct, atol=2e-13, rtol=2e-13)

    def test_false_low_rank_basis_is_rejected(self):
        rows, dim, count = 2, 8, 5
        z, delta = self.rand(rows, dim), .2*self.rand(count, rows, dim)
        false_basis = torch.zeros(rows, dim, 1, dtype=torch.float64)
        false_basis[:, 0, 0] = 1
        with self.assertRaisesRegex(ValueError, "outside"):
            op.amortized_rms_swiglu_tail(z, delta, basis=false_basis,
                                        compute_dtype=torch.float64, **self.tail(rows, dim))

    def test_zero_action_family_and_rms_cancellation(self):
        z = self.rand(2, 8)
        params = self.tail(2, 8)
        zero = torch.zeros(3, 2, 8, dtype=torch.float64)
        result = op.amortized_rms_swiglu_tail(z, zero, compute_dtype=torch.float64, **params)
        self.assertEqual(result.rank, 0)
        direct = op.rms_swiglu_tail(z, **params)
        torch.testing.assert_close(result.output, direct[None].expand(3, -1, -1),
                                   atol=2e-13, rtol=2e-13)
        # z+delta nearly vanishes: avoid catastrophic small-Gram norm subtraction.
        delta = torch.stack([-z, -z + 1e-12])
        result = op.amortized_rms_swiglu_tail(z, delta, compute_dtype=torch.float64, **params)
        direct = torch.stack([op.rms_swiglu_tail(z+dd, **params) for dd in delta])
        torch.testing.assert_close(result.output, direct, atol=2e-10, rtol=2e-10)

    def test_bf16_amortization_reports_numerical_not_bitwise_equivalence(self):
        rows, dim, count = 3, 10, 12
        z = self.rand(rows, dim).to(torch.bfloat16)
        native_candidates = (z[None] + .1*self.rand(count, rows, dim).to(torch.bfloat16))
        # Preserve the actual candidate entry states, including native addition rounding.
        deltas = native_candidates.float()-z.float()
        params = self.tail(rows, dim, dtype=torch.bfloat16)
        result = op.amortized_rms_swiglu_tail(z, deltas, compute_dtype=torch.float32, **params)
        direct = torch.stack([op.rms_swiglu_tail(x, **params) for x in native_candidates])
        relative = torch.linalg.vector_norm(result.output.float()-direct.float()) / direct.float().norm()
        self.assertTrue(torch.isfinite(result.output).all())
        self.assertEqual(result.output.dtype, torch.bfloat16)
        self.assertLess(float(relative), .03)
        self.assertGreater(float((result.output.float()-direct.float()).abs().max()), 0.)
        # Numerical rank is measured from actual candidates, not assumed from a symbolic atom count.
        self.assertEqual(result.basis.shape[1], dim)

    def test_protected_query_fixed_but_all_next_heads_can_change(self):
        n, heads, dh, dim = 8, 2, 3, 5  # WO is rectangular, as in real H3.
        x = self.rand(n, dim)
        wo = self.rand(dim, heads*dh)/((heads*dh)**.5)
        ga = .3 + .1*self.rand(n, dim)
        tail = self.tail(n, dim, 11)
        wq, wk, wv = (self.rand(heads*dh, dim)/dim**.5 for _ in range(3))
        gamma = .7 + .2*self.rand(dh)

        def qkv(state):
            nn = F.rms_norm(state, (dim,), torch.linspace(.8, 1.2, dim, dtype=torch.float64), 1e-5)
            qq, kk, vv = (F.linear(nn, w).reshape(n, heads, dh).transpose(0, 1)
                          for w in (wq, wk, wv))
            qq = F.rms_norm(qq, (dh,), gamma, 1e-5)
            kk = F.rms_norm(kk, (dh,), gamma, 1e-5)
            angle = torch.arange(n, dtype=torch.float64)*.37
            def rotate(t):
                a, b = t[..., 0].clone(), t[..., 1].clone()
                result = t.clone()
                result[..., 0] = a*angle.cos()-b*angle.sin()
                result[..., 1] = a*angle.sin()+b*angle.cos()
                return result
            return rotate(qq), rotate(kk), vv

        q, k, v = qkv(x)
        mask0 = torch.ones(heads, n, n, dtype=torch.bool)
        mask0[0, 3, 6] = False
        mask1 = mask0.clone()
        mask1[0, 3, 5], mask1[0, 3, 6] = False, True
        def current(mask):
            out = op.masked_row_attention(q, k, v, mask)
            z = x + ga*F.linear(out.transpose(0, 1).reshape(n, heads*dh), wo)
            return op.rms_swiglu_tail(z, **tail)
        y0, y1 = current(mask0), current(mask1)
        self.assertTrue(torch.equal(y0[:2], y1[:2]))
        q0, k0, v0 = qkv(y0)
        q1, k1, v1 = qkv(y1)
        self.assertTrue(torch.equal(q0[:, :2], q1[:, :2]))
        self.assertTrue(((k1[:, 3]-k0[:, 3]).abs().sum(-1) > 1e-6).all())
        self.assertTrue(((v1[:, 3]-v0[:, 3]).abs().sum(-1) > 1e-6).all())
        out0 = op.masked_row_attention(q0[:, :2], k0, v0)
        out1 = op.masked_row_attention(q1[:, :2], k1, v1)
        self.assertGreater(float((out1-out0).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()

