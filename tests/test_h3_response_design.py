"""Checks for teacher-free pilot quadrature."""

import json
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.response_design import design


@unittest.skipIf(torch is None, "requires torch")
class ResponseDesignTests(unittest.TestCase):
    def test_signed_cross_terms(self):
        # All norms are identical. Only the off-diagonals reveal this stratum.
        x = torch.ones(2, 100, 3)
        x[1, :7] = -1
        rows, weights, info = design(x, torch.ones(100, 2), width=2)
        self.assertGreater(info["uniform_relative_gram_error"], 0.05)
        self.assertLess(info["relative_gram_error"], 1e-6)
        self.assertAlmostEqual(float(weights[rows < 7].sum()), 0.07, places=6)
        for a in (torch.tensor([1.0, 1.0]), torch.tensor([1.0, -1.0])):
            energy = (a @ x.flatten(1)).view(100, 3).square().sum(1)
            self.assertAlmostEqual(float(weights @ energy[rows]), float(energy.mean()), places=5)

    def test_rare_large_response(self):
        x = torch.zeros(2, 200, 3)
        x[0, 0] = 100
        x[1, 1:] = 1
        rows, weights, info = design(x, torch.ones(200, 1))
        self.assertAlmostEqual(float(weights[rows == 0].sum()), 1 / 200, places=6)
        self.assertLess(info["relative_gram_error"], 1e-6)

    def test_response_across_chunk_boundary(self):
        # One actor's only response is in the partial final chunk.
        x = torch.zeros(2, 513, 1)
        x[1, -1] = 1
        rows, weights, info = design(x.expand(-1, -1, 4096), torch.ones(513, 1))
        self.assertAlmostEqual(float(weights[rows == 512].sum()), 1 / 513, places=7)
        self.assertLess(info["relative_gram_error"], 1e-6)

    def test_silent_pool_and_visibility(self):
        x = torch.zeros(3, 80, 4)
        vis = torch.zeros(80, 3)
        rows, weights, info = design(x, vis)
        self.assertEqual(rows.tolist(), list(range(5, 80, 10)))
        self.assertEqual(info["effective_readers"], 8)
        vis[:4, 0] = 0.75
        rows, weights, info = design(x, vis)
        self.assertAlmostEqual(float(weights[rows < 4].sum()), 0.05, places=6)
        self.assertGreater(info["uniform_visibility_rmse"], 0)
        self.assertLess(info["visibility_rmse"], 1e-6)
        self.assertEqual(info["relative_gram_error"], 0)
        json.dumps(info, allow_nan=False)

    def test_contract_and_independent_error(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            rng = torch.Generator().manual_seed(214)
            x = torch.randn(19, 5, 37, generator=rng).transpose(0, 1).to(device)
            vis = torch.rand(19, 4, generator=rng).to(device)
            g = torch.einsum("ind,jnd->nij", x.double(), x.double())
            for width in (1, 7, 8, 19):
                rows, weights, info = design(x, vis, width)
                self.assertEqual(rows.unique().numel(), width)
                self.assertEqual(rows.dtype, torch.long)
                self.assertEqual(weights.dtype, torch.float32)
                self.assertEqual(rows.device, x.device)
                self.assertEqual(weights.device, x.device)
                self.assertTrue((weights >= 0).all())
                self.assertAlmostEqual(float(weights.sum()), 1, places=6)
                approx = torch.einsum("n,nij->ij", weights.double(), g[rows])
                actual = ((approx - g.mean(0)).norm() / g.mean(0).norm()).item()
                self.assertAlmostEqual(info["relative_gram_error"], actual, places=6)
                self.assertLessEqual(actual, info["uniform_relative_gram_error"] + 1e-6)
                again = design(x, vis, width)
                self.assertTrue(torch.equal(rows, again[0]))
                self.assertTrue(torch.equal(weights, again[1]))
                json.dumps(info, allow_nan=False)

    def test_invalid(self):
        x = torch.ones(3, 8, 5)
        vis = torch.ones(8, 2)
        for bad in (0, 9, True, 1.5):
            with self.assertRaises(ValueError):
                design(x, vis, bad)
        for bad in (x[0], x.half(), x[:0], x * torch.nan):
            with self.assertRaises(ValueError):
                design(bad, vis)
        for bad in (vis[:7], vis[:, :0], vis * 2, vis * torch.nan):
            with self.assertRaises(ValueError):
                design(x, bad)
