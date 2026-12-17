"""CPU interface checks for cached GPU dispatch; kernel numerics live separately."""
from collections import defaultdict
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

try:
    import numpy as np
    import torch
except ImportError:
    torch = None

from tools.h3_author_compare import cli

if torch is not None:
    from tools.h3_author_compare.sparse_executor import SparseExecution, gathered_attention


@unittest.skipIf(torch is None, "requires torch")
class RecordedKernelDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(71)
        self.ids = torch.tensor([0, 1, 0, 2, 1, 2, 2])
        self.tiling = types.SimpleNamespace(
            block_id=self.ids, block_source=torch.tensor([0, 5, 6]), num_blocks=3)
        self.masks = torch.eye(3, dtype=torch.bool)[None].repeat(3, 1, 1)
        self.masks[:, :, 0] = True
        self.q, self.k, self.v = [torch.randn(1, 7, 3, 8) for _ in range(3)]
        self.native = mock.Mock(name="native_teacher")
        self.module = types.ModuleType("h3attn.sparse")
        self.module.masked_attention = self.native
        self.module.pair_density = self._density
        self.build = mock.Mock(side_effect=self._prepare)
        self.execute = mock.Mock(side_effect=self._execute)
        self.kernels = types.ModuleType("tools.h3_author_compare.kernels")
        self.kernels.prepare_plan, self.kernels.sparse_attention = self.build, self.execute
        replacements = {
            "h3attn": types.ModuleType("h3attn"), "h3attn.sparse": self.module,
            "tools.h3_author_compare.kernels": self.kernels,
        }
        saved = {name: sys.modules.get(name) for name in replacements}
        sys.modules.update(replacements)
        def restore_modules():
            # Preserve unrelated lazy Torch imports: removing them from
            # sys.modules can register their C++ operators twice next test.
            for name, original in saved.items():
                if original is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = original
        self.addCleanup(restore_modules)
        self.original = mock.Mock(name="original_attend")
        self.sparse = types.SimpleNamespace(
            attend=self.original, recorded_rows="all", dense_quadrants=(), dense_rows=lambda: None,
            head_group=2, row_chunk=3, tiling_of=lambda: self.tiling,
            recorded={}, sparse_calls=0, density_sum=defaultdict(float))
        self._store_masks()

    def _store_masks(self):
        for start in (0, 2):
            self.sparse.recorded[(4, start)] = np.packbits(self.masks[start:start + 2].numpy(), axis=-1)

    @staticmethod
    def _prepare(ids, mask, *, device):
        assert ids.device.type == mask.device.type == "cpu"
        return types.SimpleNamespace(ids=ids.clone(), mask=mask.clone(),
                                     metadata=lambda: {"index_bytes": 17})

    @staticmethod
    def _execute(q, k, v, plan):
        return gathered_attention(q, k, v, plan.mask, plan.ids)

    @staticmethod
    def _density(mask, tiling):
        assert mask.device.type == "cpu"
        sizes = torch.bincount(tiling.block_id, minlength=tiling.num_blocks).double()
        pairs = sizes[:, None] * sizes[None, :]
        return {"all": float((mask.double().mean(0) * pairs).sum() / pairs.sum())}

    def _expected(self):
        return gathered_attention(*(x[0].transpose(0, 1) for x in (self.q, self.k, self.v)),
                                  self.masks, self.ids).transpose(0, 1)[None]

    def _install(self, backend="triton"):
        installed = SparseExecution(self.sparse, backend)
        self.addCleanup(installed.remove)
        return installed

    def test_recorded_plans_reused_and_native_teacher_untouched(self):
        installed = self._install()
        self.module.masked_attention("warmup_or_shadow")
        for _ in range(2):
            actual = self.sparse.attend(4, self.q, self.k, self.v)
            torch.testing.assert_close(actual, self._expected())
        self.assertIs(self.module.masked_attention, self.native)
        self.assertEqual(self.native.call_count, 1)
        self.original.assert_not_called()
        self.assertEqual(self.sparse.sparse_calls, 2)
        self.assertAlmostEqual(self.sparse.density_sum["all"], 2*self._density(self.masks, self.tiling)["all"])
        stats = installed.report()
        self.assertEqual(stats["head_group_calls"], 4)
        self.assertEqual(stats["route_cache"]["builds"], 2)
        self.assertEqual(stats["route_cache"]["hits"], 2)
        self.assertEqual(stats["route_cache"]["index_bytes"], 34)

    def test_same_object_mutation_and_equal_replacement_use_correct_routes(self):
        installed = self._install()
        self.sparse.attend(4, self.q, self.k, self.v)
        # The same ndarray changes in place, as an external refresh could do.
        self.masks[0, 1, 2] = True
        self.sparse.recorded[(4, 0)][:] = np.packbits(self.masks[:2].numpy(), axis=-1)
        actual = self.sparse.attend(4, self.q, self.k, self.v)
        torch.testing.assert_close(actual, self._expected())
        self.assertEqual(installed.plan_builds, 3)
        self.assertEqual(installed.plan_invalidations, 1)
        self.sparse.recorded[(4, 0)] = self.sparse.recorded[(4, 0)].copy()
        self.sparse.attend(4, self.q, self.k, self.v)
        self.assertEqual(installed.plan_builds, 3)
        self.assertEqual(installed.plan_hits, 3)

    def test_layout_and_source_mutation_invalidate_plans(self):
        installed = self._install()
        self.sparse.attend(4, self.q, self.k, self.v)
        self.ids[:2] = torch.tensor([1, 0])
        actual = self.sparse.attend(4, self.q, self.k, self.v)
        torch.testing.assert_close(actual, self._expected())
        self.assertEqual(installed.plan_builds, 4)
        self.assertEqual(installed.layout_invalidations, 1)
        self.tiling.block_source[0] = 1
        self.sparse.attend(4, self.q, self.k, self.v)
        self.assertEqual(installed.plan_builds, 6)
        self.assertEqual(installed.layout_invalidations, 2)

    def test_inference_tensor_layout_remains_mutation_safe(self):
        with torch.inference_mode():
            self.tiling.block_id = self.ids.clone()
            installed = self._install()
            self.sparse.attend(4, self.q, self.k, self.v)
            self.tiling.block_id[:2] = torch.tensor([1, 0])
            self.sparse.attend(4, self.q, self.k, self.v)
        self.assertEqual(installed.plan_builds, 4)

    def test_kernel_failure_does_not_fallback_or_change_teacher(self):
        installed = self._install()
        self.execute.side_effect = RuntimeError("synthetic kernel failure")
        with self.assertRaisesRegex(RuntimeError, "kernel failure"):
            self.sparse.attend(4, self.q, self.k, self.v)
        self.original.assert_not_called()
        self.native.assert_not_called()
        self.assertIs(self.module.masked_attention, self.native)
        self.assertEqual(self.sparse.sparse_calls, 0)
        self.assertFalse(self.sparse.density_sum)
        installed.remove()
        installed.remove()
        self.assertIs(self.sparse.attend, self.original)
        self.assertFalse(installed._plans)

    def test_missing_warmup_and_unsupported_dynamic_contract_fail(self):
        installed = self._install()
        self.sparse.recorded.clear()
        with self.assertRaisesRegex(RuntimeError, "completed warmup"):
            self.sparse.attend(4, self.q, self.k, self.v)
        self._store_masks()
        self.sparse.dense_rows = lambda: torch.tensor([False, True, False])
        with self.assertRaisesRegex(ValueError, "dense-row"):
            self.sparse.attend(4, self.q, self.k, self.v)
        installed.remove()
        self.sparse.recorded_rows = "condition"
        with self.assertRaisesRegex(ValueError, "all-row"):
            SparseExecution(self.sparse, "triton")
        self.assertIs(self.sparse.attend, self.original)

    def test_nontriton_compatibility_restores_module_after_error(self):
        def fail(*args, **kwargs):
            self.assertIsNot(self.module.masked_attention, self.native)
            raise RuntimeError("original attend failed")
        self.sparse.attend = fail
        installed = self._install("gather")
        with self.assertRaisesRegex(RuntimeError, "original attend failed"):
            self.sparse.attend(4, self.q, self.k, self.v)
        self.assertIs(self.module.masked_attention, self.native)
        installed.remove()
        self.assertIs(self.sparse.attend, fail)


class KernelRecipeReportingTests(unittest.TestCase):
    def test_paired_arms_share_triton_recipe_and_original_author_arguments(self):
        path = cli.ROOT / "configs/h3_author_compare/full_functional_triton.json"
        recipe = cli.read_json(path)
        cli.validate_recipe(recipe, "author")
        cli.validate_recipe(recipe, "block_offload")
        self.assertEqual(recipe["sparse_backend"], "triton")
        a = cli.author_argv("author_m5", "example", 0, Path("/tmp/results"), recipe)
        b = cli.author_argv("functional_m5", "example", 0, Path("/tmp/results"), recipe)
        b[b.index("--name") + 1] = "author_m5"
        self.assertEqual(a, b)

    def test_cost_summary_includes_refresh_fit_and_probe_once(self):
        data = {"windows": [{"wall_seconds": 4., "accepted_swaps": 2, "status": "initial"}],
                "refresh_checks": [{"probe_seconds": .1}, {"probe_seconds": .2, "calibration":
                                    {"wall_seconds": 3., "accepted_swaps": 1, "status": "refresh"}}]}
        costs = cli.calibration_cost_summary(data)
        self.assertEqual(costs["calibration_seconds"], 7.)
        self.assertAlmostEqual(costs["functional_overhead_seconds"], 7.3)
        self.assertEqual(costs["accepted_swaps"], 3)
        self.assertEqual(costs["selection_status"], "initial;refresh")
        self.assertIsNone(cli.calibration_cost_summary(None)["calibration_seconds"])


if __name__ == "__main__":
    unittest.main()
