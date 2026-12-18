"""Finite signed suffix regressions. All fixtures are synthetic."""

from itertools import product
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import terminal_fit
    from tools.h3_author_compare.terminal_fit import fit_terminal


@unittest.skipIf(torch is None, "requires torch")
class TerminalFitTests(unittest.TestCase):
    def setUp(self):
        self.actions = [(0, 0), (1, 0), (2, 0), (0, 1), (0, 2), (1, 1), (2, 2), (1, 2)]
        self.reader = torch.tensor([5, 9, 6, 7, 3, 12, 2, 10]).reshape(-1, 1, 1).float()
        # Reader interactions at rows 5,6,7 are +1,-2,+3. The residual is
        # exactly the interaction times the signed vector [2,-1].
        self.truth = torch.tensor(
            [
                [0, 0],
                [1, 1],
                [-1, 0],
                [0, 2],
                [1, 0],
                [3, 2],
                [-4, 2],
                [8, -2],
            ]
        ).float()
        self.error = torch.tensor([-3, -1]).float()

    def fit(self, **kwargs):
        args = dict(
            actions=self.actions,
            fit_ids=[5, 6],
            test_ids=[7],
            reader=self.reader,
            delta=self.truth,
            error=self.error,
        )
        return fit_terminal(**{**args, **kwargs})

    def test_signed_interaction_additivity_and_gain(self):
        result = self.fit(ridge=0.1)
        # Fit interaction energy 1+4 = 5; lambda = 0.1 * 5/2.
        expected = torch.tensor([2, 1], dtype=torch.float64) + torch.tensor([6, -3]).double() * 5 / 5.25
        torch.testing.assert_close(result["reader"]["delta"][7], expected)
        # Joint row 7 matches neither entire training pair.
        self.assertEqual(result["add"]["delta"][7].tolist(), [2, 1])
        self.assertTrue(torch.equal(result["action"]["delta"][7], result["add"]["delta"][7]))
        self.assertLess(result["reader"]["rel_l2"][7], result["add"]["rel_l2"][7])
        for row in result.values():
            self.assertTrue(torch.equal(row["delta"][:5], self.truth[:5].double()))
            self.assertEqual(row["rel_l2"][0], 0)
            torch.testing.assert_close(row["gain"], self.error.double().square().sum() - row["sse"])
            torch.testing.assert_close(row["norm2"], row["delta"].square().sum(1))
        self.assertGreater(result["actual"]["gain"][5], 0)
        self.assertLess(result["actual"]["gain"][7], 0)

    def test_no_test_label_leakage_or_reference_leakage(self):
        expected = self.fit()
        edited = self.truth.clone()
        edited[7] *= -100
        changed = self.fit(delta=edited)
        edited[7] = torch.nan
        unlabelled = self.fit(delta=edited, test_ids=[])
        alternate = self.fit(error=10 * self.error)
        for key in ("add", "action", "reader"):
            for variant in (changed, unlabelled, alternate):
                self.assertTrue(torch.equal(variant[key]["delta"], expected[key]["delta"]))
            self.assertTrue(torch.equal(unlabelled[key]["gain"], expected[key]["gain"]))
            self.assertTrue(torch.isnan(unlabelled[key]["rel_l2"][7]))
        self.assertTrue(torch.isnan(unlabelled["actual"]["delta"][7]).all())
        self.assertNotEqual(changed["actual"]["gain"][7], expected["actual"]["gain"][7])
        with self.assertRaises(ValueError):
            self.fit(delta=edited)

    def test_action_pair_features_generalize_to_triples(self):
        actions = list(product(range(2), repeat=3))
        # Two fitted pairs share one coordinate with one another. They both
        # match a different pair in the held-out triple.
        delta = torch.tensor([0, 1, 2, 7, 3, 5, 4, 11]).reshape(-1, 1).float()
        reader = torch.zeros(8, 1, 1)
        result = fit_terminal(actions, [3, 5], [6, 7], reader, delta, torch.ones(1), ridge=0.25)
        self.assertEqual(result["add"]["delta"][7].item(), 6)
        self.assertEqual(result["action"]["delta"][6].item(), 5)
        self.assertAlmostEqual(result["action"]["delta"][7].item(), 6 + (4 + 1) / 1.25)
        self.assertTrue(torch.equal(result["reader"]["delta"], result["add"]["delta"]))

    def test_empty_training_and_silent_response(self):
        truth = self.truth.clone()
        truth[7] = 0
        out = self.fit(fit_ids=[], test_ids=[5, 6, 7], delta=truth)
        self.assertEqual(out["actual"]["rel_l2"][7], 0)
        for key in ("reader", "action"):
            self.assertTrue(torch.isinf(out[key]["rel_l2"][7]))
            self.assertTrue(torch.equal(out[key]["delta"], out["add"]["delta"]))

    def test_high_dimensional_strided_streaming(self):
        rng = torch.Generator().manual_seed(123)
        for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            reader = torch.randn(8, 5376, 4, generator=rng).to(dev).transpose(1, 2)
            target = torch.randn(8, 12, 128, generator=rng).to(dev).transpose(1, 2)
            target[0].zero_()
            error = torch.randn(128, 12, generator=rng).to(dev)
            args = dict(reader=reader, delta=target, error=error)
            direct = self.fit(**args)
            with patch.object(terminal_fit, "_BLOCK_ELEMENTS", 4096):
                streamed = self.fit(**args, return_delta=False)
            for key, row in streamed.items():
                self.assertNotIn("delta", row)
                for field, value in row.items():
                    self.assertEqual(value.dtype, torch.float64)
                    torch.testing.assert_close(value, direct[key][field], atol=1e-9, rtol=1e-11)

    def test_contract(self):
        for args in (
            dict(fit_ids=[5, 7]),
            dict(fit_ids=[5, 5]),
            dict(test_ids=[8]),
            dict(test_ids=[0]),
            dict(fit_ids=[1]),
            dict(ridge=0),
            dict(ridge=float("inf")),
            dict(error=self.error[:1]),
            dict(reader=self.reader * torch.nan),
            dict(delta=self.truth + 1),
            dict(actions=[*self.actions[:-1], (3, 1)]),
            dict(actions=[*self.actions[:-1], (1, 1)]),
        ):
            with self.assertRaises(ValueError):
                self.fit(**args)
