"""Replacement lifecycle, per-role non-compensation, reversible M5 changes."""

from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import patch

from tools.h3_author_compare import cli
from tools.h3_author_compare.lazy_search import lazy_search

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_h3_author_calibrator as fixture

torch = fixture.torch
if torch is not None:
    import numpy as np
    from test_h3_joint_runtime import Layout, run_cpu
    from tools.h3_author_compare import calibrator as cal
    from tools.h3_author_compare import deployed, deploy_solver, deploy_runtime
    from tools.h3_author_compare.role_policy import gate, proposal, with_drop
    from tools.h3_author_compare.deploy_m5 import restore
    from tools.h3_author_compare.joint_runtime import _apply


class DeployContractTests(unittest.TestCase):
    def test_replacement_excludes_stacking(self):
        recipe = cli.read_json(cli.DEFAULT_CONFIG.with_name("protected_deployed_triton.json"))
        cli.validate_recipe(recipe, "block_offload")
        for change in (
            {"joint": {}},
            {"sparse_backend": "gather"},
            {"deployed": dict(recipe["deployed"], bucket="true")},
        ):
            with self.assertRaises(ValueError):
                cli.validate_recipe(dict(recipe, **change), "block_offload")

    def test_cost_orders_feasible_actions_only(self):
        def evaluate(actions):
            cols = [
                [(1.0, 1.0, 1.0), (0.6, 0.6, 0.6), (0.9, 0.8, 1.0), (0.7, 0.3, 1.1)][x] for (x,) in actions
            ]
            return dict(zip(("train", "train_audio", "train_video"), zip(*cols)))

        costs = [[0, 0, -4, -8]]
        self.assertEqual(lazy_search([4], evaluate, guard_roles=True)["pair"]["index"], 1)
        r = lazy_search([4], evaluate, guard_roles=True, pair_deltas=costs)
        self.assertEqual(r["pair"]["index"], 2)
        with self.assertRaises(ValueError):
            lazy_search([4], evaluate, pair_deltas=costs)


@unittest.skipIf(torch is None, "requires torch")
class PolicyTests(unittest.TestCase):
    def test_zero_and_role_guard_uses_no_audit(self):
        base = dict(train=1.0, train_audio=0.0, train_video=2.0, confirm_audio=1.0, confirm_video=1.0)
        better = dict(base, train=0.5, train_video=1.0, audit=object())
        self.assertEqual(gate(base, better), [])
        self.assertEqual(gate(base, dict(better, train_audio=0.01)), ["train_audio"])
        self.assertEqual(gate(base, dict(better, confirm_video=1.1, confirm_audio=0.2)), ["confirm_video"])
        self.assertEqual(gate(base, dict(better, confirm_audio=float("nan"))), ["confirm_audio"])
        self.assertEqual(gate(base, base), ["no_strict_train_gain"])
        self.assertFalse(gate(base, base, saving=True))

    def test_deletion_budget_diagonal_and_restore(self):
        sizes = torch.tensor([1, 3, 2, 2])
        mask = torch.eye(4, dtype=torch.bool)[None]
        mask[:, 0] = mask[:, :, 0] = True
        mask[0, 1, 2] = True
        protected = torch.tensor([True, False, False, False])
        menu = [
            dict(
                block=1,
                head=0,
                rows=3,
                options=[dict(drop=None, add=None), dict(drop=2, add=3), dict(drop=2, add=None)],
            )
        ]
        changed, _, count = proposal(mask, sizes, protected, menu, [2], allow_drop=True)
        self.assertEqual(count, 1)
        self.assertEqual(int(mask.sum() - changed.sum()), 1)
        self.assertFalse(changed[0, 1, 2])
        self.assertTrue(torch.equal(changed[0, 1], torch.tensor([True, True, False, False])))
        with self.assertRaises(RuntimeError):
            proposal(mask, sizes, protected, menu, [2], allow_drop=False)
        post = _apply(mask, menu, [1])
        old = dict(
            accepted_swaps=1,
            coordinates=[dict(head=0, query_block=1, accepted=menu[0]["options"][1])],
            deployment_token_pair_delta=0,
            selection_status="modified_and_whole_block_verified",
        )
        self.assertTrue(torch.equal(restore(post, old, protected, sizes), mask))
        self.assertTrue(torch.equal(restore(mask, dict(old, accepted_swaps=0), protected, sizes), mask))
        with self.assertRaises(ValueError):
            restore(mask, old, protected, sizes)
        for illegal in (0, 1, 3):
            menu[0]["options"][2]["drop"] = illegal
            with self.assertRaises(ValueError):
                proposal(mask, sizes, protected, menu, [2], allow_drop=True)

    def test_do_not_delete_last_source(self):
        layout = types.SimpleNamespace(block_id=torch.arange(4), block_source=torch.tensor([0, 1, 2, 3]))
        mask = torch.ones(1, 4, 4, dtype=torch.bool)
        protected = torch.tensor([True, False, False, False])
        menus = [dict(head=0, block=2, options=[dict(drop=None, add=None), dict(drop=3, add=1)])]
        q = torch.ones(1, 4, 2)
        cfg = types.SimpleNamespace(candidate_swaps=4, modal_kl_slack=10.0)
        self.assertEqual(with_drop(menus, mask, layout, protected, q, q, cfg), menus)
        layout.block_source[3] = 1
        updated = with_drop(menus, mask, layout, protected, q, q, cfg)
        self.assertIn(updated[0]["options"][-1]["drop"], (1, 3))
        self.assertIsNone(updated[0]["options"][-1]["add"])
        self.assertEqual(menus[0]["options"][-1]["add"], 1)

    def test_bucket_padding_and_original_indices(self):
        self.assertEqual(deployed.shape_rows("bucket", 48, 25000), 512)
        self.assertEqual(deployed.shape_rows("bucket", 600, 25000), 1024)
        self.assertEqual(deployed.shape_rows("bucket", 12000, 25000), 12288)
        self.assertEqual(deployed.shape_rows("bucket", 500, 511), 511)
        with self.assertRaises(ValueError):
            deployed._padded(torch.tensor([1, 3, 5]), 2)

    def test_replacement_skips_original_search_on_record_and_refresh(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(1024)
        layout = Layout()
        sparse = fixture.FixtureSparse(layout)
        mask = torch.eye(16, dtype=torch.bool).expand(2, -1, -1).clone()
        mask[:, :4, :] = mask[:, :, :4] = True
        mask[:, 4:, 4:7] = True
        mask[:, 4:, 12:14] = True
        sparse.base_mask = mask
        model = fixture.FixtureModel(sparse).eval()
        cfg = cal.CalibrationConfig(
            layers=(0,),
            actor_blocks=4,
            actor_heads=(0, 1),
            candidate_swaps=16,
            functional_estimator=True,
            refresh_check_every=1,
            refresh_max_interval=1,
            train_readers_per_modality=1,
            heldout_readers_per_modality=1,
            modal_kl_slack=10.0,
        )
        tracker = types.SimpleNamespace(step=5)
        phase = torch.arange(32, dtype=torch.float32)[:, None].repeat(1, 2) * 0.11
        args = (
            torch.randn(1, 32, 8),
            torch.randn(1, 4),
            (layout.block_source % 3)[layout.block_id],
            (phase.cos(), phase.sin()),
        )

        class CpuKernel:
            def __init__(self, w, groups, *, train_only):
                self.w, self.groups = w, groups
                self.count = len(w.reader) // 3 if train_only else len(w.reader)
                self.sizes = [len(s) + 1 for r, s in groups]
                self.meta = types.SimpleNamespace(edge_counts=lambda a: {})

            def build(self):
                pass

            def __call__(self, actions, **kw):
                return self.w.original_heads(self.groups, actions)[:, :, : self.count]

        def cpu_attn(q, k, v, plan):
            return run_cpu(q, k, v, layout, plan, 8)

        with TemporaryDirectory() as root, ExitStack() as stack:
            stack.enter_context(torch.inference_mode())
            stack.enter_context(patch.dict(sys.modules, fixture.external_modules()))
            for module in (deployed, deploy_solver):
                stack.enter_context(patch.object(module, "prepare_plan", lambda ids, m, **kw: m))
                stack.enter_context(patch.object(module, "sparse_attention", cpu_attn))
            stack.enter_context(patch.object(deployed, "_run", run_cpu))
            stack.enter_context(patch.object(deploy_runtime, "kernel_for", CpuKernel))
            expected = model(*args)
            sparse.recorded.clear()
            sparse.attention_calls = 0
            inst = cal.install_calibrator(model, tracker, sparse, cfg)
            stack.callback(inst.remove)
            legacy = stack.enter_context(
                patch.object(inst, "_calibrate", side_effect=AssertionError("legacy called"))
            )
            remember = stack.enter_context(
                patch.object(inst, "_remember_probes", wraps=inst._remember_probes)
            )
            opts = dict(readers_per_role_split=2, allow_drop=False, bucket=False)
            folder = Path(root) / "replacement"
            deploy_runtime.attach(inst, folder, opts)
            actual = model(*args)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(remember.call_count, 1)
            self.assertEqual(sparse.attention_calls, 2)
            initial = inst.finalize()["windows"][0]
            self.assertFalse(initial["legacy_search"])
            self.assertEqual(initial["status"], "completed")
            self.assertTrue((folder / "s5-l0.json").exists())
            successor = sparse.recorded[1, 0].copy()
            tracker.step = 6
            sparse.mode = lambda layer: "sparse"
            model(*args)
            self.assertEqual(remember.call_count, 2)
            self.assertEqual(inst.finalize()["refresh_counts"], {0: 1})
            self.assertTrue((folder / "s6-l0.json").exists())
            self.assertTrue(np.array_equal(sparse.recorded[1, 0], successor))
            legacy.assert_not_called()
