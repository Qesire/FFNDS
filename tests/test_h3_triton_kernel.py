"""Sparse-plan tests plus opt-in interpreter, CUDA and SM80 compilation gates.

CPU plan/oracle tests run with the repository suite. To exercise the actual
Triton source without a GPU (FP16 only):
  TRITON_INTERPRET=1 python -m unittest discover -s tests -p test_h3_triton_kernel.py -v
For A100 machine-code generation without running it, use H3_COMPILE_TRITON=1.
For real CUDA execution set H3_TEST_TRITON=1; this includes BF16 and FP16.
"""
import importlib.util
import math
import os
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.kernels import prepare_plan, reference_attention, sparse_attention


@unittest.skipIf(torch is None, "requires torch")
class SparsePlanTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([2, 0, 1, 2, 0, 3, 2, 1, 3, 2, 4, 3, 1])
        generator = torch.Generator().manual_seed(691)
        self.mask = torch.rand(2, 5, 5, generator=generator) > .5
        self.mask |= torch.eye(5, dtype=torch.bool)[None]
        self.plan = prepare_plan(self.ids, self.mask)

    def test_original_membership_and_csr_are_exact(self):
        plan = self.plan
        restored = torch.zeros_like(self.mask)
        rows = []
        for tile in range(5):
            valid = plan.row_indices[tile, :plan.counts[tile]]
            self.assertTrue(bool((self.ids[valid] == tile).all()))
            rows.extend(valid.tolist())
        self.assertEqual(sorted(rows), list(range(len(self.ids))))
        for h in range(2):
            for tile in range(5):
                r = h * 5 + tile
                cols = plan.col_indices[plan.row_ptr[r]:plan.row_ptr[r + 1]].long()
                restored[h, tile, cols] = True
        self.assertTrue(torch.equal(restored, self.mask))
        token_mask = self.mask[:, self.ids][:, :, self.ids]
        self.assertEqual(plan.metadata()["selected_pairs"], int(token_mask.sum()))
        self.assertEqual(plan.metadata()["selected_tiles"], int(self.mask.sum()))
        self.assertEqual(plan.metadata()["padded_pairs"], int(self.mask.sum()) * 64 * 64)

    def test_plan_owns_layout_and_route_after_source_mutation(self):
        old_rows = self.plan.row_indices.clone()
        old_cols = self.plan.col_indices.clone()
        self.ids.fill_(0)
        self.mask.logical_not_()
        self.assertTrue(torch.equal(old_rows, self.plan.row_indices))
        self.assertTrue(torch.equal(old_cols, self.plan.col_indices))

    def test_ragged_full_64_and_one_token_blocks(self):
        ids = torch.cat([torch.zeros(64, dtype=torch.int64), torch.ones(1, dtype=torch.int64)])
        plan = prepare_plan(ids, torch.ones(1, 2, 2, dtype=torch.bool))
        self.assertEqual(plan.counts.tolist(), [64, 1])
        self.assertEqual(plan.selected_pairs, 65 * 65)
        self.assertIs(plan.to("cpu"), plan)

    def test_bad_layouts_and_masks_raise(self):
        examples = [
            (torch.tensor([0, 0]), torch.ones(1, 2, 2, dtype=torch.bool)),
            (torch.zeros(65, dtype=torch.long), torch.ones(1, 1, 1, dtype=torch.bool)),
            (torch.tensor([-1, 0]), torch.ones(1, 1, 1, dtype=torch.bool)),
            (torch.tensor([0.]), torch.ones(1, 1, 1, dtype=torch.bool)),
            (torch.tensor([0]), torch.ones(1, 1, 1)),
        ]
        for ids, mask in examples:
            with self.subTest(ids=ids.shape, mask=mask.shape):
                with self.assertRaises(ValueError):
                    prepare_plan(ids, mask)

    def test_reference_matches_independent_dense_mask_and_empty_support(self):
        torch.manual_seed(121)
        q, k, v = [torch.randn(2, len(self.ids), 64) for _ in range(3)]
        mask = self.mask.clone()
        mask[0, 1].fill_(False)
        plan = prepare_plan(self.ids, mask)
        actual, lse = reference_attention(q, k, v, plan, return_lse=True)
        token_mask = mask[:, self.ids][:, :, self.ids]
        score = ((q @ k.transpose(-1, -2)) / math.sqrt(64)).masked_fill(~token_mask, -math.inf)
        expected = torch.nan_to_num(score.softmax(-1)) @ v
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(lse, score.logsumexp(-1), atol=2e-6, rtol=2e-6)
        self.assertFalse(bool(actual.isnan().any()))

    def test_reference_native_probability_cast(self):
        torch.manual_seed(900)
        q, k, v = [torch.randn(2, len(self.ids), 64, dtype=torch.bfloat16) for _ in range(3)]
        actual = reference_attention(q, k, v, self.plan, mode="native")
        token_mask = self.mask[:, self.ids][:, :, self.ids]
        score = (q @ k.transpose(-1, -2) * (64 ** -.5)).float().masked_fill(~token_mask, -math.inf)
        expected = score.softmax(-1).to(q.dtype) @ v
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_cuda_backend_does_not_silently_use_cpu_reference(self):
        if os.environ.get("TRITON_INTERPRET") == "1":
            self.skipTest("interpreter explicitly enabled")
        q = torch.zeros(2, len(self.ids), 64, dtype=torch.float16)
        with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
            sparse_attention(q, q, q, self.plan)


_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
_CUDA = torch is not None and torch.cuda.is_available() and os.environ.get("H3_TEST_TRITON") == "1"
_TRITON = importlib.util.find_spec("triton") is not None


@unittest.skipUnless(torch is not None and _TRITON and (_INTERPRET or _CUDA),
                     "requires opt-in Triton interpreter or CUDA execution")
class SparseKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def tensors(self, dim=128, dtype=None, scale=1.):
        dtype = torch.float16 if dtype is None else dtype
        device = "cuda" if _CUDA and not _INTERPRET else "cpu"
        torch.manual_seed(5103)
        # Interleaving tests original-row addressing; both tensor strides and
        # logical membership differ from contiguous tile packing.
        ids = torch.repeat_interleave(torch.arange(4), torch.tensor([64, 3, 37, 1]))
        ids = ids[torch.randperm(len(ids))].to(device)
        mask = (torch.rand(2, 4, 4, device=device) > .5) | torch.eye(4, device=device, dtype=torch.bool)[None]
        mask[0, 1] = False
        q, k, v = [torch.randn(len(ids), 2, dim * 2, device=device, dtype=dtype)
                    .permute(1, 0, 2)[..., ::2] for _ in range(3)]
        q, k = q * scale, k * scale
        return q, k, v, prepare_plan(ids, mask, device=device)

    def test_ragged_strided_fp16_and_bf16_against_fp32_oracle(self):
        dtypes = (torch.float16, torch.bfloat16) if _CUDA and not _INTERPRET else (torch.float16,)
        for dtype in dtypes:
            for dim in (64, 128):
                with self.subTest(dtype=dtype, dim=dim):
                    q, k, v, plan = self.tensors(dim, dtype)
                    actual, lse = sparse_attention(q, k, v, plan, return_lse=True)
                    expected, expected_lse = reference_attention(q, k, v, plan, return_lse=True)
                    tol = .012 if dtype == torch.bfloat16 else .002
                    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
                    torch.testing.assert_close(lse, expected_lse, atol=2e-4, rtol=2e-4)
                    self.assertFalse(bool(actual.isnan().any()))

    def test_extreme_logits_stay_finite(self):
        q, k, v, plan = self.tensors(scale=40.)
        actual, lse = sparse_attention(q, k, v, plan, return_lse=True)
        expected, expected_lse = reference_attention(q, k, v, plan, return_lse=True)
        torch.testing.assert_close(actual, expected, atol=.015, rtol=.015)
        torch.testing.assert_close(lse, expected_lse, atol=.04, rtol=2e-4)
        self.assertTrue(bool(actual.isfinite().all()))

    def test_empty_all_rows_and_joint_token_permutation(self):
        q, k, v, plan = self.tensors(dim=64)
        ids = torch.empty(plan.n_tokens, device=q.device, dtype=torch.long)
        mask = torch.zeros(plan.n_heads, plan.n_blocks, plan.n_blocks,
                           device=q.device, dtype=torch.bool)
        ptr = plan.row_ptr.cpu().tolist()
        for tile, count in enumerate(plan.counts.cpu().tolist()):
            ids[plan.row_indices[tile, :count]] = tile
        for h in range(plan.n_heads):
            for tile in range(plan.n_blocks):
                row = h * plan.n_blocks + tile
                mask[h, tile, plan.col_indices[ptr[row]:ptr[row + 1]].long()] = True
        empty = prepare_plan(ids, torch.zeros_like(mask), device=q.device)
        zeros, empty_lse = sparse_attention(q, k, v, empty, return_lse=True)
        self.assertEqual(int(torch.count_nonzero(zeros)), 0)
        self.assertTrue(bool(torch.isneginf(empty_lse).all()))
        permutation = torch.randperm(plan.n_tokens, device=q.device)
        permuted_plan = prepare_plan(ids[permutation], mask, device=q.device)
        original = sparse_attention(q, k, v, plan)
        permuted = sparse_attention(q[:, permutation], k[:, permutation], v[:, permutation], permuted_plan)
        torch.testing.assert_close(permuted, original[:, permutation], atol=.002, rtol=.002)

    def test_preallocated_output_and_lse_are_reused(self):
        q, k, v, plan = self.tensors()
        out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
        lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
        actual, actual_lse = sparse_attention(q, k, v, plan, out=out, lse=lse, return_lse=True)
        self.assertIs(actual, out)
        self.assertIs(actual_lse, lse)
        torch.testing.assert_close(actual, reference_attention(q, k, v, plan), atol=.002, rtol=.002)

    def test_output_alias_and_shape_are_rejected(self):
        q, k, v, plan = self.tensors()
        with self.assertRaises(ValueError):
            sparse_attention(q, k, v, plan, out=q)
        with self.assertRaises(ValueError):
            sparse_attention(q, k, v, plan, out=torch.empty_like(q)[:1])
        with self.assertRaises(ValueError):
            sparse_attention(q, k, v, plan, lse=torch.empty(q.shape[:2], device=q.device))


@unittest.skipUnless(_TRITON and os.environ.get("H3_COMPILE_TRITON") == "1" and not _INTERPRET,
                     "opt-in offline SM80 compilation")
class SparseKernelCompileTests(unittest.TestCase):
    def test_a100_compact_reader_full_checkpoint_and_resume(self):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        from tools.h3_author_compare.kernels._reader_triton import _reader
        pointers = dict(Q="*bf16", K="*bf16", V="*bf16", Rows="*i32",
                        Counts="*i32", QIds="*i32", Ptr="*i32", Cols="*i32",
                        Owner="*i32", Alt="*i32", Cuts="*i32", Actions="*i32",
                        Mass="*fp32", Numerator="*fp32", Out="*bf16")
        for mode in (0, 1, 2):
            with self.subTest(mode=mode):
                constants = dict(H=56, R=16, N=26500, T=9, D=128, G=4,
                                 SCALE_LOG2=128**-.5*1.4426950408889634, MODE=mode, M=16, B=64)
                compiled = triton.compile(ASTSource(_reader, pointers, constants),
                                           target=GPUTarget("cuda", 80, 32),
                                           options={"num_warps": 4, "num_stages": 2,
                                                    "enable_fp_fusion": True})
                self.assertTrue(compiled.asm["cubin"])
                self.assertIn(".target sm_80", compiled.asm["ptx"])

    def test_a100_bf16_fp16_head_dimensions_and_lse_compile(self):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        from tools.h3_author_compare.kernels._triton import _sparse_forward
        for dtype in ("fp16", "bf16"):
            for dim in (64, 128):
                for save_lse in (False, True):
                    with self.subTest(dtype=dtype, dim=dim, save_lse=save_lse):
                        pointers = dict(Q="*"+dtype, K="*"+dtype, V="*"+dtype,
                                        Rows="*i64", Counts="*i32", Ptr="*i64", Cols="*i32",
                                        Out="*"+dtype, Lse="*fp32" if save_lse else "*"+dtype)
                        constants = dict(qh=dim, qn=2*dim, qd=1, kh=dim, kn=2*dim, kd=1,
                                         vh=dim, vn=2*dim, vd=1, N=105, T=4, D=dim,
                                         SCALE_LOG2=dim**-.5*1.4426950408889634, SAVE_LSE=save_lse, B=64)
                        compiled = triton.compile(ASTSource(_sparse_forward, pointers, constants),
                                                  target=GPUTarget("cuda", 80, 32),
                                                  options={"num_warps": 4, "num_stages": 2,
                                                           "enable_fp_fusion": True})
                        self.assertTrue(compiled.asm["cubin"])
                        self.assertIn(".target sm_80", compiled.asm["ptx"])


if __name__ == "__main__":
    unittest.main()
