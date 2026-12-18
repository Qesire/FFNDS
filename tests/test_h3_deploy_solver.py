"""Policy, metric and fixed-reader CSR checks. Set H3_TEST_TRITON=1 on CUDA."""

from itertools import product
import os
import random
import unittest

from tools.h3_author_compare.decision_metrics import compare, perturbation
from tools.h3_author_compare.lazy_search import lazy_search

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.joint_solver import _search
    from tools.h3_author_compare.kernels import prepare_plan, sparse_attention
    from tools.h3_author_compare.kernels.reader import ReaderKernel, routes


class LazyTests(unittest.TestCase):
    def test_joint_escape_without_materializing_menu(self):
        seen = set()

        def value(a):
            if a[2:] == (0, 0) and a[:2] == (1, 1):
                return 0.5
            return 1 + sum(a)

        def call(actions):
            self.assertTrue(actions)
            self.assertFalse(seen.intersection(actions))
            self.assertEqual(len(set(actions)), len(actions))
            seen.update(actions)
            return {"train": list(map(value, actions)), "audit": None}

        result = lazy_search([4] * 4, call)
        self.assertEqual(result["coordinate"]["evaluations"], 13)
        self.assertEqual(result["coordinate_local"]["index"], 0)
        self.assertEqual(result["pair"]["action"], [1, 1, 0, 0])
        self.assertEqual(result["pair"]["evaluations"], len(seen))
        self.assertEqual(sum(result["batches"]), len(seen))
        self.assertLess(len(seen), 256)
        self.assertNotIn((3, 3, 3, 3), seen)

    def test_role_guard_does_not_read_holdout(self):
        def evaluate(batch):
            return dict(
                train=[1 - 0.25 * x for (x,) in batch],
                train_audio=[1 + 0.1 * x for (x,) in batch],
                train_video=[1 - 0.6 * x for (x,) in batch],
                confirm=object(),
                audit=object(),
            )

        self.assertEqual(lazy_search([2], evaluate)["pair"]["index"], 1)
        self.assertEqual(lazy_search([2], evaluate, guard_roles=True)["pair"]["index"], 0)

    @unittest.skipIf(torch is None, "joint_solver imports torch")
    def test_same_paths_as_table_even_with_ties(self):
        gen = random.Random(314)
        for sizes in ([1], [3], [1, 2, 4], [4] * 4):
            actions = list(product(*(range(n) for n in sizes)))
            for _ in range(12):
                values = [gen.randrange(13) for a in actions]
                target = _search(actions, sizes, values)
                scores = dict(zip(actions, values))
                result = lazy_search(sizes, lambda batch: dict(train=[scores[x] for x in batch]))
                for key in ("identity", "coordinate", "coordinate_local", "pair"):
                    self.assertEqual(result[key], {k: v for k, v in target[key].items() if k != "gap"})

    def test_input_contract(self):
        for sizes in ([], [0], [3, -1], [True]):
            with self.assertRaises(ValueError):
                lazy_search(sizes, lambda a: {})
        with self.assertRaises(ValueError):
            lazy_search([2], lambda a: dict(train=[]))
        with self.assertRaises(FloatingPointError):
            lazy_search([2], lambda a: dict(train=[float("nan")]))

    def test_noise_and_ties(self):
        report = perturbation([2, 1, 2, 2], [1, 2, 2, 3], [(0, 1), (1, 2), (2, 3)])
        self.assertEqual(report["ties_broken"], 1)
        self.assertEqual(report["inversions"], 1)
        self.assertEqual(report["collapsed"], 1)
        self.assertEqual(report["median_noise_to_gap"], 1.5)
        report = compare([2, 3, 1], [4, 1, 1], [(0,), (1,), (2,)])
        self.assertTrue(report["optimal"])
        self.assertEqual(report["regret_rel"], 0.0)
        with self.assertRaises(ValueError):
            compare([2], [2], [(1,)])


@unittest.skipIf(torch is None, "requires torch")
class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([2, 0, 1, 2, 0, 3, 2, 1, 3, 2, 4, 3, 1])
        self.readers = torch.tensor([3, 10, 5, 0])
        self.actors = [1, 0]
        self.mask = torch.ones(2, 5, 5, dtype=torch.bool)
        self.mask[:, 4, :2] = False
        self.mask[0, 3, 0] = False

    def test_first_visible_change_and_ragged_rows(self):
        meta = routes(self.ids, self.mask, self.readers, self.actors)
        self.assertEqual(meta.qids.shape, (3, 16))
        self.assertEqual(sorted(meta.qids[meta.qids >= 0].tolist()), [0, 1, 2, 3])
        self.assertEqual(meta.rows[1, :3].tolist(), [2, 7, 12])
        self.assertEqual(meta.edge_counts([(0, 0)])["resumed"], 0)
        self.assertEqual(meta.edge_counts([(0, 1)])["resumed"], 15)
        self.assertEqual(meta.edge_counts([(1, 0)])["resumed"], 16)
        self.assertEqual(meta.edge_counts([(1, 1)])["resumed"], 19)
        self.assertEqual(meta.edge_counts([(1, 1)])["full"], 25)

    def test_reject_overlap_empty_and_repeated(self):
        for r, a in (
            (self.readers, [2]),
            (self.readers, [0, 0]),
            (torch.tensor([3, 3]), [1]),
            (self.readers, []),
        ):
            with self.assertRaises(ValueError):
                routes(self.ids, self.mask, r, a)
        self.mask[1, 4] = False
        with self.assertRaises(ValueError):
            routes(self.ids, self.mask, self.readers, self.actors)

    @unittest.skipUnless(os.environ.get("H3_TEST_TRITON") == "1", "opt-in CUDA test")
    def test_deployed_recurrence_cpu_plan_gpu_arithmetic(self):
        gen = torch.Generator(device="cuda").manual_seed(36)
        for dtype, d in (
            (torch.bfloat16, 128),
            (torch.float16, 64),
            (torch.bfloat16, 64),
            (torch.float16, 128),
        ):

            def rand(n):
                return torch.randn(2, n, d, generator=gen, device="cuda", dtype=dtype)

            ids = torch.cat([self.ids, torch.arange(5).repeat(60)])
            r = torch.where(ids >= 2)[0][::3]
            groups = []
            for b in self.actors:
                rows = torch.where(ids == b)[0].cuda()
                groups.append((rows, [(rand(len(rows)), rand(len(rows))) for _ in range(2)]))
            q, k, v = (rand(len(ids)) for _ in range(3))
            plan = prepare_plan(ids, self.mask, device="cuda")
            actions = list(product(range(3), repeat=2))
            expected = []
            for a in actions:
                kk, vv = k.clone(), v.clone()
                for i, (rows, states) in zip(a, groups):
                    if i:
                        kk[:, rows], vv[:, rows] = states[i - 1]
                expected.append(sparse_attention(q, kk, vv, plan)[:, r])
            expected = torch.stack(expected)
            narrow = dtype == torch.bfloat16 and d == 128 and torch.cuda.get_device_capability() == (8, 0)
            if not narrow:
                with self.assertRaises(ValueError):
                    ReaderKernel(q, k, v, ids, self.mask, r, self.actors, groups, width=16)
            for width in (None, 64) if narrow else (None,):
                kernel = ReaderKernel(q, k, v, ids, self.mask, r, self.actors, groups, width=width)
                self.assertEqual(kernel.qids.size(1), 16 if width is None and narrow else 64)
                with self.assertRaises(RuntimeError):
                    kernel(actions)
                base = kernel.build()
                for name, actual, target in (
                    ("anchor", base, expected[:1]),
                    ("resumed", kernel(actions), expected),
                    ("direct", kernel(actions, resume=False), expected),
                ):
                    with self.subTest(dtype=dtype, d=d, width=width, method=name):
                        self.assertTrue(
                            torch.equal(actual, target),
                            (int((actual != target).sum()), float((actual - target).abs().max())),
                        )
                with self.assertRaises(ValueError):
                    kernel([(0, 3)])
