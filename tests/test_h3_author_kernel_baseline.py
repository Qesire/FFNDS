"""External author adapter contracts, without storing private kernel source."""
from dataclasses import replace
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import author_kernel_baseline as author
    from tools.h3_author_compare.kernels import prepare_plan, reference_attention


@unittest.skipIf(torch is None, "requires torch")
class AuthorKernelAdapterTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([2, 0, 1, 0, 2, 1, 2])
        self.mask = torch.tensor([
            [[True, False, True], [False, False, False], [False, True, True]],
            [[False, True, False], [True, False, True], [True, True, True]],
        ])
        self.plan = prepare_plan(self.ids, self.mask)

    def _fixture(self, root):
        path = Path(root) / author.AUTHOR_KERNEL_PATH
        path.parent.mkdir(parents=True)
        # This intentionally inert test fixture was written for this adapter.
        # It contains none of the author's kernel implementation.
        path.write_text(
            'BLOCK = 64\nHAS_TRITON = False\n'
            'def forward(*args, **kwargs):\n'
            '    raise AssertionError("CPU fixture must never be timed")\n',
            encoding="utf-8",
        )
        return path

    def test_csr_translation_preserves_rows_empty_support_and_key_order(self):
        table = author._author_lists(self.plan)
        counts = self.plan.counts
        for h in range(self.plan.n_heads):
            for q in range(self.plan.n_blocks):
                length = int(table["num"][0, h, q])
                selected = table["index"][0, h, q, :length]
                torch.testing.assert_close(selected.long(), self.mask[h, q].nonzero().flatten())
        valid = torch.arange(64)[None] < counts[:, None]
        packed = table["rows"].reshape(self.plan.n_blocks, 64)
        torch.testing.assert_close(packed[valid].long(), self.plan.row_indices[valid])
        torch.testing.assert_close(packed.flatten()[table["lse_slots"]].long(), torch.arange(len(self.ids)))
        self.assertTrue(bool((packed[~valid] == 0).all()))

    def test_duplicate_keys_and_missing_token_are_rejected(self):
        cols = self.plan.col_indices.clone()
        cols[1] = cols[0]
        with self.assertRaisesRegex(ValueError, "duplicate CSR"):
            author._author_lists(replace(self.plan, col_indices=cols))
        rows = self.plan.row_indices.clone()
        rows[0, 1] = rows[0, 0]
        with self.assertRaisesRegex(ValueError, "exactly once"):
            author._author_lists(replace(self.plan, row_indices=rows))

    def test_strict_binding_checks_actual_bytes_before_import(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._fixture(root)
            path.write_text('raise AssertionError("this mismatched file must not execute")\n')
            with mock.patch.object(author, "_checkout_commit", return_value=author.AUTHOR_COMMIT):
                with self.assertRaisesRegex(ValueError, "differs from the pinned"):
                    author.prepare_author_kernel(root, self.plan)

    def test_explicit_unpinned_fixture_is_labelled_and_cannot_time_cpu(self):
        with tempfile.TemporaryDirectory() as root:
            self._fixture(root)
            with mock.patch.object(author, "_checkout_commit", return_value="synthetic-fixture"):
                kernel = author.prepare_author_kernel(root, self.plan, allow_unpinned=True)
            info = kernel.metadata()
            self.assertFalse(info["source_pinned"])
            self.assertTrue(info["allow_unpinned"])
            self.assertEqual(info["commit"], "synthetic-fixture")
            q = torch.zeros(2, len(self.ids), 128, dtype=torch.bfloat16)
            with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
                kernel(q, q, q)
            with self.assertRaisesRegex(ValueError, "requires BF16"):
                kernel(q.float(), q.float(), q.float())

    def test_pinned_fixture_metadata_and_log2_lse_inverse_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            path = self._fixture(root)
            blob = author._git_blob(path.read_bytes())
            with mock.patch.object(author, "_checkout_commit", return_value=author.AUTHOR_COMMIT), \
                    mock.patch.object(author, "AUTHOR_KERNEL_BLOB", blob):
                kernel = author.prepare_author_kernel(root, self.plan)
            self.assertTrue(kernel.metadata()["source_pinned"])
            original_log2 = torch.arange(2*len(self.ids), dtype=torch.float32).reshape(2, -1)
            slots = kernel.lists["lse_slots"]
            packed = torch.full((2, self.plan.n_blocks*64), float("nan"))
            packed[:, slots] = original_log2
            torch.testing.assert_close(kernel._restore_lse(packed), original_log2*math.log(2))

    @unittest.skipUnless(
        torch is not None and torch.cuda.is_available() and os.environ.get("H3_AUTHOR_KERNEL_DIR"),
        "requires CUDA and explicit pinned H3_AUTHOR_KERNEL_DIR checkout",
    )
    def test_real_external_kernel_matches_same_mask_fp32_oracle(self):
        plan = self.plan.to("cuda")
        kernel = author.prepare_author_kernel(os.environ["H3_AUTHOR_KERNEL_DIR"], plan)
        gen = torch.Generator(device="cuda").manual_seed(20261217)
        q, k, v = [torch.randn(2, len(self.ids), 128, device="cuda", dtype=torch.bfloat16,
                               generator=gen) for _ in range(3)]
        actual, lse = kernel(q, k, v, return_lse=True)
        expected, expected_lse = reference_attention(q, k, v, plan, return_lse=True)
        torch.testing.assert_close(actual.float(), expected.float(), atol=.025, rtol=.035)
        torch.testing.assert_close(lse, expected_lse, atol=.01, rtol=.005)


if __name__ == "__main__":
    unittest.main()
