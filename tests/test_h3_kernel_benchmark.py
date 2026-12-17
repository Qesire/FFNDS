"""Reference arithmetic and evidence boundaries for the operator benchmark."""
import argparse
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None

from tools.h3_author_compare import benchmark_kernels as bench


@unittest.skipIf(torch is None, "requires torch")
class KernelBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        self.case = {"name": "cpu_fixture", "tokens": 131, "heads": 2, "head_dim": 64,
                     "keep_fraction": .25, "layout": "interleaved", "protected_tiles": 1}

    def fixture(self, dtype=torch.float32 if torch is not None else None):
        return bench.make_fixture(self.case, dtype=dtype, device=torch.device("cpu"), seed=29)

    @staticmethod
    def full_oracle(q, k, v, ids, mask, *, native=False):
        scores = ((q @ k.transpose(-1, -2)) if native else
                  (q.float() @ k.float().transpose(-1, -2))) * q.shape[-1] ** -.5
        support = mask[:, ids][:, :, ids]
        scores = scores.float().masked_fill(~support, -math.inf)
        probability = torch.nan_to_num(scores.softmax(-1), nan=0.)
        result = (probability.to(q.dtype) @ v) if native else probability @ v.float()
        return result.float(), scores.logsumexp(-1)

    def test_fixture_is_seeded_ragged_and_protects_both_directions(self):
        from tools.h3_author_compare.kernels import prepare_plan
        self.case["keep_fraction"] = 0.
        a, b = self.fixture(), self.fixture()
        for first, second in zip(a, b):
            self.assertTrue(torch.equal(first, second))
        q, _, _, ids, mask = a
        self.assertEqual(torch.bincount(ids).tolist(), [64, 64, 3])
        self.assertTrue(bool(mask[:, 0, :].all()))
        self.assertTrue(bool(mask[:, :, 0].all()))
        self.assertTrue(bool(mask.diagonal(dim1=-2, dim2=-1).all()))
        self.assertFalse(bool((ids[:-1] <= ids[1:]).all()))
        plan = prepare_plan(ids, mask)
        selected = int(mask[:, ids][:, :, ids].sum())
        self.assertEqual(plan.selected_pairs, selected)
        self.assertAlmostEqual(plan.metadata()["pair_density"], selected / (q.shape[0]*q.shape[1]**2))

    def test_sampled_fp32_oracle_matches_independent_dense_and_gather(self):
        from tools.h3_author_compare.sparse_executor import gathered_attention
        q, k, v, ids, mask = self.fixture()
        rows = torch.tensor([130, 0, 1, 63, 64, 129])
        value, lse = bench.sampled_reference(q, k, v, ids, mask, rows)
        expected, expected_lse = self.full_oracle(q, k, v, ids, mask)
        torch.testing.assert_close(value, expected[:, rows], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(lse, expected_lse[:, rows], atol=2e-6, rtol=2e-6)
        gathered = gathered_attention(q, k, v, mask, ids)
        torch.testing.assert_close(value, gathered[:, rows], atol=2e-6, rtol=2e-6)
        dense, _ = bench.sampled_reference(q, k, v, ids, mask, rows, dense=True)
        full = ((q @ k.transpose(-1, -2)) * q.shape[-1] ** -.5).softmax(-1) @ v
        torch.testing.assert_close(dense, full[:, rows], atol=2e-6, rtol=2e-6)

    def test_empty_support_zero_output_and_negative_infinite_lse(self):
        q, k, v, ids, mask = self.fixture()
        mask[0, 1] = False
        rows = torch.cat((torch.where(ids == 1)[0][:2], torch.where(ids == 2)[0]))
        output, lse = bench.sampled_reference(q, k, v, ids, mask, rows)
        expected, expected_lse = self.full_oracle(q, k, v, ids, mask)
        torch.testing.assert_close(output, expected[:, rows], atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(lse, expected_lse[:, rows], atol=2e-6, rtol=2e-6)
        self.assertTrue(bool((output[0, :2] == 0).all()))
        self.assertTrue(bool(torch.isneginf(lse[0, :2]).all()))
        self.assertTrue(bool(torch.isfinite(output).all()))

    def test_native_bf16_oracle_keeps_both_native_rounding_boundaries(self):
        q, k, v, ids, mask = self.fixture(torch.bfloat16)
        rows = torch.tensor([0, 4, 64, 100, 130])
        result, lse = bench.sampled_reference(q, k, v, ids, mask, rows, native=True)
        expected, expected_lse = self.full_oracle(q, k, v, ids, mask, native=True)
        torch.testing.assert_close(result, expected[:, rows], atol=0., rtol=0.)
        torch.testing.assert_close(lse, expected_lse[:, rows], atol=1e-6, rtol=1e-6)
        fp32, _ = bench.sampled_reference(q, k, v, ids, mask, rows)
        self.assertGreater(float((result-fp32).abs().max()), 0.)

    def test_masked_reference_backend_preserves_native_operator(self):
        from tools.h3_author_compare.kernels import prepare_plan
        q, k, v, ids, mask = self.fixture(torch.bfloat16)
        plan = prepare_plan(ids, mask)
        args = argparse.Namespace(row_chunk=17, author_kernel_dir=None)
        fn, info = bench.make_backend("masked", q, k, v, plan, ids, mask, args)
        expected, _ = self.full_oracle(q, k, v, ids, mask, native=True)
        torch.testing.assert_close(fn().float(), expected, atol=0., rtol=0.)
        self.assertEqual(info["operator"], "fixed_mask_attention")
        with self.assertRaisesRegex(ValueError, "unknown backend"):
            bench.make_backend("missing_backend", q, k, v, plan, ids, mask, args)
        with self.assertRaisesRegex(ValueError, "author-kernel-dir"):
            bench.make_backend("author_packed", q, k, v, plan, ids, mask, args)

    def test_invalid_cases_fail_before_allocation(self):
        invalid = [{"tokens": 0}, {"tokens": True}, {"heads": -1}, {"head_dim": 32},
                   {"keep_fraction": float("nan")}, {"keep_fraction": 1.1},
                   {"layout": "unknown"}, {"protected_tiles": 4}, {"protected_tiles": -1}]
        for update in invalid:
            with self.subTest(update=update), self.assertRaises(ValueError):
                bench.validate_case(dict(self.case, **update))

    def test_error_metrics_rejects_nonfinite_and_checks_scale(self):
        expected = torch.tensor([3., 4.])
        info = bench.error_metrics(expected*1.1, expected)
        self.assertTrue(info["finite"])
        self.assertAlmostEqual(info["relative_l2"], .1, places=6)
        self.assertAlmostEqual(info["max_abs"], .4, places=6)
        self.assertFalse(bench.error_metrics(torch.tensor([float("nan"), 4.]), expected)["finite"])
        self.assertFalse(bench.passes({"finite": False}, {"max_abs": .1}))
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            bench.error_metrics(expected[None], expected)

    def test_lse_empty_support_requires_negative_infinity_and_json_safe_failures(self):
        expected = torch.tensor([1., -math.inf, 2.])
        valid = bench.lse_metrics(expected.clone(), expected)
        self.assertTrue(valid["passed"])
        self.assertEqual(valid["max_abs"], 0.)
        empty = torch.full((2,), -math.inf)
        self.assertTrue(bench.lse_metrics(empty, empty)["passed"])
        failures = []
        for values in ([1., math.nan, 2.], [1., math.inf, 2.],
                       [math.nan, -math.inf, 2.], [1., 0., 2.], [1., -math.inf, math.inf]):
            with self.subTest(values=values):
                report = bench.lse_metrics(torch.tensor(values), expected)
                self.assertFalse(report["passed"])
                self.assertFalse(report["finite_and_empty_patterns_match"])
                self.assertIsNone(report["max_abs"])
                failures.append(report)
        failures.append(bench.error_metrics(torch.tensor([math.inf]), torch.tensor([0.])))
        # A failed validation must still produce an ordinary strict JSON receipt.
        self.assertEqual(json.loads(json.dumps(failures, allow_nan=False)), failures)
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            bench.lse_metrics(expected[None], expected)

    def test_validation_sampling_prioritizes_ragged_singletons_and_protected_queries(self):
        # Put two ragged blocks at arbitrary original positions: 1 and 2 tokens.
        ids = torch.tensor([0]*64 + [1]*2 + [2]*64 + [3])
        ids = ids[torch.randperm(len(ids), generator=torch.Generator().manual_seed(66))]
        mask = torch.eye(4, dtype=torch.bool)[None].repeat(2, 1, 1)
        mask[:, 0] = True
        mask[:, :, 0] = True
        singleton = int(torch.where(ids == 3)[0][0])
        ragged = torch.where(ids == 1)[0].tolist()
        protected = int(torch.where(ids == 0)[0][0])
        self.assertEqual(bench.validation_rows(ids, mask, 1).tolist(), [singleton])
        selected = bench.validation_rows(ids, mask, 4)
        self.assertEqual(set(selected.tolist()), {singleton, *ragged, protected})
        full = bench.validation_rows(ids, mask, len(ids)+8)
        self.assertTrue(torch.equal(full, torch.arange(len(ids))))

    def test_source_identity_records_actual_kernel_bytes(self):
        identity = bench.source_identity()
        self.assertIn("tools/h3_author_compare/benchmark_kernels.py", identity["sha256"])
        self.assertIn("tools/h3_author_compare/kernels/block_sparse.py", identity["sha256"])
        self.assertIn("tools/h3_author_compare/kernels/_triton.py", identity["sha256"])
        for relative, expected in identity["sha256"].items():
            self.assertEqual(hashlib.sha256((bench.ROOT/relative).read_bytes()).hexdigest(), expected)

    def test_cpu_receipt_and_cuda_unavailable_never_publish_gpu_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / "suite.json"
            suite.write_text(json.dumps({"name": "cpu_check", "cases": [self.case]}))
            output = root / "cpu.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = bench.main(["--device", "cpu", "--suite", str(suite), "--output", str(output),
                                   "--warmup", "1", "--repeats", "1", "--validation-rows", "8"])
            self.assertEqual(code, 0)
            receipt = json.loads(output.read_text())
            self.assertEqual(receipt["status"], "cpu_reference_validated")
            self.assertFalse(receipt["gpu_latency_measured"])
            self.assertFalse(receipt["full_model_validated"])
            self.assertEqual(receipt["cases"][0]["backends"], [])
            self.assertNotIn("operator_speedup", output.read_text())
            self.assertNotIn("eager_cuda_ms", output.read_text())
            blocked = root / "cuda.json"
            with mock.patch.object(bench.torch.cuda, "is_available", return_value=False), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = bench.main(["--device", "cuda", "--suite", str(suite), "--output", str(blocked)])
            self.assertEqual(code, 2)
            receipt = json.loads(blocked.read_text())
            self.assertEqual(receipt["status"], "environment_blocked")
            self.assertFalse(receipt["gpu_latency_measured"])
            self.assertEqual(receipt["cases"], [])
            self.assertNotIn("eager_cuda_ms", blocked.read_text())

    def test_invalid_suite_writes_failed_receipt_and_existing_receipt_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / "bad.json"
            suite.write_text(json.dumps({"cases": []}))
            output = root / "failed.json"
            with contextlib.redirect_stdout(io.StringIO()):
                code = bench.main(["--device", "cpu", "--suite", str(suite), "--output", str(output)])
            self.assertEqual(code, 1)
            before = output.read_bytes()
            receipt = json.loads(before)
            self.assertEqual(receipt["status"], "failed")
            self.assertFalse(receipt["gpu_latency_measured"])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bench.main(["--device", "cpu", "--suite", str(suite), "--output", str(output)])
            self.assertEqual(output.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
