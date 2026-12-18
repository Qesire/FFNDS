"""Independent full-key oracle and finite-menu search controls."""
import itertools
import json
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.joint_solver import solve_joint


@unittest.skipIf(torch is None, "requires torch")
class JointSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_all_256_masked_packages_against_independent_nonlinear_tail(self):
        gen = torch.Generator().manual_seed(12182026)

        def rand(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.float64)

        q, k, v = rand(2, 3, 4), rand(2, 10, 4), rand(2, 10, 4)
        mask = rand(2, 3, 10) > 0
        mask[..., 3] = True
        mask[0, 0] = False
        mask[0, 0, 2] = True  # Entire fixed complement invisible to this reader.
        mask[0, 1] = False
        mask[0, 1, 3] = True  # All actor contributions masked for another reader.
        groups = [(torch.tensor(rows), [(rand(2, len(rows), 4), rand(2, len(rows), 4))
                                        for _ in range(3)])
                  for rows in ([7, 2], [1], [9, 0, 4], [8, 6])]
        wo, up, down = rand(8, 8), rand(8, 12), rand(12, 8)
        hidden, target = rand(3, 8), rand(3, 8)

        def scores(heads):
            x = hidden + heads.transpose(1, 2).flatten(2) @ wo
            output = x + torch.tanh(x @ up) @ down
            error = (output - target).square().mean(-1)
            return {"train": error[:, :2].mean(-1), "heldout": error[:, 2]}

        heads = []

        def callback(batch):
            heads.append(batch)
            return scores(batch)

        result = solve_joint(q, k, v, mask, groups, callback, chunk=13)
        self.assertEqual(result["state_counts"], [4] * 4)
        self.assertEqual(result["table_terms"], 17)
        self.assertEqual(result["exhaustive"]["evaluations"], 256)
        json.dumps(result, allow_nan=False)
        direct = []
        for i, package in enumerate(itertools.product(range(4), repeat=4)):
            self.assertEqual(result["actions"][i], list(package))
            kk, vv = k.clone(), v.clone()
            for state, (rows, options) in zip(package, groups):
                if state:
                    kk[:, rows], vv[:, rows] = options[state - 1]
            logits = q @ kk.transpose(-1, -2) / 2
            direct.append(logits.masked_fill(~mask, -torch.inf).softmax(-1) @ vv)
        expected = torch.stack(direct)
        torch.testing.assert_close(torch.cat(heads), expected, atol=2e-14, rtol=2e-14)
        for name, col in scores(expected).items():
            actual = torch.tensor(result["losses"][name], dtype=torch.float64)
            torch.testing.assert_close(actual, col, atol=2e-12, rtol=2e-12)
        self.assertEqual(result["exhaustive"]["index"], int(scores(expected)["train"].argmin()))
        keys = ["identity", "coordinate", "coordinate_local", "pair", "exhaustive"]
        for a, b in zip(keys, keys[1:]):
            self.assertGreaterEqual(result[a]["train"], result[b]["train"])
            self.assertLessEqual(result[a]["evaluations"], result[b]["evaluations"])

    def test_only_pair_improves_train_and_heldout_cannot_select(self):
        q = torch.zeros(1, 1, 1, dtype=torch.bfloat16)
        k = v = q.expand(-1, 2, -1)
        groups = [([0], [(q, q + 3)]), ([1], [(q, q - 2)])]

        def score(heads):
            self.assertEqual(heads.dtype, q.dtype)
            x = heads.flatten().float()
            return {"train": (x - .5).square(), "heldout": x.square()}

        result = solve_joint(q, k, v, torch.ones(2, dtype=torch.bool), groups, score, chunk=3)
        self.assertEqual(result["coordinate_local"]["action"], [0, 0])
        self.assertEqual(result["pair"]["action"], [1, 1])
        self.assertEqual(result["pair"]["gap"], 0.)
        self.assertEqual(result["exhaustive"]["train"], 0.)
        self.assertEqual(result["losses"]["heldout"][3], .25)
        self.assertEqual(result["losses"]["heldout"][0], 0.)

    def test_three_way_escape_and_all_masked_group(self):
        q = torch.zeros(1, 1, 1)
        k = v = q.expand(-1, 4, -1)
        groups = [([j], [(q, q + x)]) for j, x in enumerate([4, 4, -7, 1000])]
        mask = torch.tensor([True, True, True, False])
        result = solve_joint(q, k, v, mask, groups,
                             lambda h: {"train": (3 * h.flatten() - 1).square()})
        self.assertEqual(result["pair"]["action"], [0] * 4)
        self.assertEqual(result["exhaustive"]["action"], [1, 1, 1, 0])
        self.assertGreater(result["pair"]["gap"], 0.)

    def test_single_sweep_and_revisited_coordinate_are_distinct(self):
        q = torch.zeros(1, 1, 1)
        k = v = q.expand(-1, 2, -1)
        groups = [([0], [(q, q - 1)]), ([1], [(q, q + 3)])]
        result = solve_joint(q, k, v, torch.ones(2, dtype=torch.bool), groups,
                             lambda h: {"train": (h.flatten() - 1).square()})
        self.assertEqual(result["coordinate"]["action"], [0, 1])
        self.assertEqual(result["coordinate_local"]["action"], [1, 1])

    def test_invalid_inputs_fail_before_selection(self):
        x = torch.zeros(1, 1, 1)
        k = x.expand(-1, 3, -1)
        mask = torch.ones(3, dtype=torch.bool)
        group = ([0], [(x, x)])

        def run(keep, groups):
            return solve_joint(x, k, k, keep, groups,
                               lambda h: {"train": h.flatten() * torch.nan})

        with self.assertRaises(TypeError):
            run(None, [group])
        with self.assertRaises(ValueError):
            run(~mask, [group])
        with self.assertRaises(ValueError):
            run(mask, [group, group])
        with self.assertRaises(ValueError):
            run(mask, [([1, 1], [])])
        with self.assertRaises(ValueError):
            run(mask, [([0], [(k, k)])])
        with self.assertRaises(FloatingPointError):
            run(mask, [group])


if __name__ == "__main__":
    unittest.main()
