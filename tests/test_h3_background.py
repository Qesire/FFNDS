"""Contract checks for fixed-background replay, independent of private windows."""

from contextlib import ExitStack
from itertools import product
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import (
        background,
        background_replay,
        deployed,
        deploy_solver,
        joint_runtime,
    )
    from tools.h3_author_compare.calibrator import _BlockInput
    from tools.h3_author_compare.kernels import prepare_plan, sparse_attention, reference_attention
    from tools.h3_author_compare.kernels.reader import ReaderKernel, routes


@unittest.skipIf(torch is None, "requires torch")
class BackgroundTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([0, 1, 3, 4, 4, 2, 3, 1, 2, 2])
        self.actors = [3, 1]
        self.readers = torch.tensor([0, 3, 5, 4])
        self.mask = torch.ones(2, 5, 5, dtype=torch.bool)
        self.mask[0, 4, [1, 3]] = False
        self.mask[1, 2, 3] = False
        self.mask[1, 0, [0, 2, 4]] = False

    def test_identical_support_and_cuts_by_actor_id(self):
        old = prepare_plan(self.ids, self.mask)
        new = background.successor_plan(self.ids, self.mask, self.actors, background_first=True)
        self.assertEqual(old.metadata(), new.metadata())
        self.assertTrue(torch.equal(old.row_indices, new.row_indices))
        self.assertTrue(torch.equal(old.row_ptr, new.row_ptr))
        for i in range(10):
            sl = slice(old.row_ptr[i], old.row_ptr[i + 1])
            self.assertEqual(
                new.col_indices[sl].tolist(),
                sorted(old.col_indices[sl].tolist(), key=lambda b: b in self.actors),
            )

        def meta(reorder):
            return routes(self.ids, self.mask, self.readers, self.actors, background_first=reorder)

        packed = meta(True)
        for i, (start, end) in enumerate(zip(packed.ptr, packed.ptr[1:])):
            h, chunk = divmod(i, len(packed.qids))
            query = self.ids[self.readers[packed.qids[chunk, 0]]]
            j = int(h * 5 + query)
            self.assertTrue(
                torch.equal(packed.cols[start:end], new.col_indices[new.row_ptr[j] : new.row_ptr[j + 1]])
            )
            for a, cut in zip(self.actors, packed.cuts[i]):
                if self.mask[h, query, a]:
                    self.assertEqual(int(packed.cols[cut]), a)
                    self.assertTrue(set(packed.cols[cut:end].tolist()) <= set(self.actors))
                else:
                    self.assertEqual(int(cut), int(end))
        actions = list(product(range(2), repeat=2))
        self.assertLess(packed.edge_counts(actions)["resumed"], meta(False).edge_counts(actions)["resumed"])
        self.assertEqual(packed.edge_counts([(0, 0)])["resumed"], 0)
        for actors in ([], [1, 1], [-1], [5]):
            with self.assertRaises(ValueError):
                background.successor_plan(self.ids, self.mask, actors, background_first=True)

    @unittest.skipUnless(os.environ.get("H3_TEST_TRITON") == "1", "opt-in CUDA test")
    def test_gpu_recurrence(self):
        gen = torch.Generator(device="cuda").manual_seed(27)

        def rand(n):
            return torch.randn((2, n, 128), dtype=torch.bfloat16, device="cuda", generator=gen)

        q, k, v = [rand(len(self.ids)) for _ in range(3)]
        groups = []
        for actor in self.actors:
            rows = torch.where(self.ids == actor)[0].cuda()
            groups.append((rows, [(rand(len(rows)), rand(len(rows)))]))
        kernel = ReaderKernel(
            q, k, v, self.ids, self.mask, self.readers, self.actors, groups, background_first=True
        )
        anchor = kernel.build()
        plan = background.successor_plan(
            self.ids, self.mask, self.actors, background_first=True, device="cuda"
        )
        actions = list(product(range(2), repeat=2))
        full = []
        for action in actions:
            ka, va = k.clone(), v.clone()
            for choice, (rows, states) in zip(action, groups):
                if choice:
                    ka[:, rows], va[:, rows] = states[0]
            full.append(sparse_attention(q, ka, va, plan)[:, self.readers])
        full = torch.stack(full)
        self.assertTrue(torch.equal(anchor, full[:1]))
        self.assertTrue(torch.equal(kernel(actions), full))
        self.assertTrue(torch.equal(kernel(actions, resume=False), full))

    def test_captured_search_excludes_teacher_and_reuses_identity(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        hidden = torch.randn((1, 24, 8), generator=torch.Generator().manual_seed(104))
        ctx = _BlockInput(hidden, None, None, None)
        layout = SimpleNamespace(block_id=torch.arange(12).repeat_interleave(2))
        mask = torch.ones(2, 12, 12, dtype=torch.bool)
        mask[:, :, 9] = False
        menus = [
            dict(block=b, head=h, options=[dict(), dict(drop=8, add=9)]) for h, b in enumerate(self.actors)
        ]
        readers = torch.tensor([0, 1, 4, 5, 12, 13])
        args = (None, None, ctx, None, layout, mask, mask, menus, readers)

        def project(block, y, ctx, rotary, **kw):
            x = y[0].view(-1, 2, 4).transpose(0, 1)
            return x, x * 0.5, x * 0.8

        def shadow(block, ctx, heads, rows=None):
            base = ctx.hidden if rows is None else ctx.hidden[:, rows]
            return base + heads.transpose(0, 1).reshape_as(base)

        class CPU:
            def __init__(
                self, q, k, v, ids, mask, readers, actors, groups, *, background_first=False, width=None
            ):
                self.groups, self.readers = groups, readers
                self.q, self.k, self.v = q, k, v
                self.sizes = tuple(len(s) + 1 for _, s in groups)
                self.plan = background.successor_plan(ids, mask, actors, background_first=background_first)
                self.meta = routes(ids, mask, readers, actors, background_first=background_first)

            def build(self):
                return self([(0, 0)])

            def __call__(self, actions, **kw):
                result = []
                for a in actions:
                    k, v = self.k.clone(), self.v.clone()
                    for choice, (r, states) in zip(a, self.groups):
                        if choice:
                            k[:, r], v[:, r] = states[choice - 1]
                    result.append(reference_attention(self.q, k, v, self.plan)[:, self.readers])
                return torch.stack(result)

        with ExitStack() as stack:
            for module in (background, deployed, deploy_solver):
                stack.enter_context(patch.object(module, "_project", project))
                stack.enter_context(patch.object(module, "_shadow_block", shadow))
                stack.enter_context(patch.object(module, "ReaderKernel", CPU, create=True))
            for module in (background, deployed, deploy_solver, joint_runtime):
                stack.enter_context(patch.object(module, "sparse_attention", reference_attention))
            ref = deployed.Window(*args)
            native, _ = ref.original_table()
            actions = deployed.actions_of(native)
            oracle = dict(
                actions=[list(a) for a in actions],
                losses=ref.score_table(ref.original_heads(native, actions)),
            )
            log = dict(budget=ref.budget, baseline=ref.baseline, panel=oracle)
            result = background_replay.profile(args, log, oracle, None)
            for name in ("original", "background"):
                r = result[name]
                self.assertEqual(r["menu_size"], 4)
                self.assertEqual(r["exact"]["all_losses"], 36)
                self.assertEqual(sum(r["gpu_batches"]), len(r["visited"]) - 1)
                self.assertTrue(r["optimal"])
