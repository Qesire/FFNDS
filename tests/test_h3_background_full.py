"""Complete search uses the captured identity and scores each nonzero action once."""

from itertools import product
from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.background_full import check_scores, exhaustive
    from tools.h3_author_compare.lazy_search import lazy_search


@unittest.skipIf(torch is None, "requires torch")
class FullTests(unittest.TestCase):
    def test_hidden_joint_minimum_and_all_columns(self):
        sizes = [4] * 4
        actions = list(product(range(4), repeat=4))
        losses = dict(train=[0.25 if a == (3,) * 4 else 1.0 + sum(a) for a in actions])
        for j in range(8):
            losses[str(j)] = [float(i + j) for i in range(len(actions))]
        rows = {a: {k: col[i] for k, col in losses.items()} for i, a in enumerate(actions)}
        obj = SimpleNamespace(scores={}, batches=[], rows=48, w=SimpleNamespace(ids=range(24576)))

        def evaluate(batch):
            self.assertFalse(obj.scores.keys() & set(batch))
            if batch != [actions[0]]:
                obj.batches.append(len(batch))
            obj.scores.update({a: rows[a].copy() for a in batch})
            return dict(train=[rows[a]["train"] for a in batch], audit=object())

        for policy in (lazy_search, exhaustive):
            obj.scores.clear()
            obj.batches.clear()
            result = policy(sizes, evaluate)
            complete = policy is exhaustive
            check_scores(result, obj, actions, losses, full=complete)
            self.assertEqual(result["optimal"], complete)
            if complete:
                self.assertEqual(result["winner"]["index"], 255)
                self.assertEqual(result["native_equal_values"], 2304)
                self.assertEqual(result["tail_buckets"], [12288])
                self.assertEqual(obj.batches, [255])
            else:
                self.assertEqual(result["winner"]["index"], 0)
                self.assertEqual(result["regret_rel"], 0.75)

        obj.scores[actions[-1]]["7"] += 1
        with self.assertRaisesRegex(RuntimeError, "nine-column"):
            check_scores(dict(result, pair=result["winner"]), obj, actions, losses, full=True)

    def test_tie_break_and_invalid_scores(self):
        result = exhaustive([2, 3], lambda batch: {"train": [1.0] * len(batch)})
        self.assertEqual(result["pair"]["index"], 0)
        for values in ([], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                exhaustive([2], lambda batch: {"train": values})
