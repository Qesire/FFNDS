"""Independent direct masked attention checks for protected-query transport."""

import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.chain_read import compose, readback, scores


@unittest.skipIf(torch is None, "requires torch")
class ChainReadTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(114)
        self.ids = torch.tensor([0, 4, 1, 2, 3, 5, 2, 1, 3, 2, 0, 3])
        self.readers = torch.tensor([1, 5, 10, 0])
        self.labels = torch.tensor([-1, -1, 0, 1, 2, -1, 1, 0, 2, 1, -1, 2])
        self.mask = torch.rand((3, 6, 6), generator=rng) > 0.4
        self.mask.diagonal(dim1=1, dim2=2).fill_(True)
        self.mask[1, 4, 2] = False
        self.layout = self.mask, self.ids, self.readers, self.labels
        self.q, self.k, self.v, dk, dv = torch.randn(5, 3, 12, 8, generator=rng)
        changed = (self.labels >= 0)[None, :, None]
        self.k1 = self.k + dk * changed
        self.v1 = self.v + dv * changed
        self.inputs = self.q, self.k, self.v, self.k1, self.v1

    def actual(self, k, v):
        visible = self.mask[:, self.ids[self.readers, None], self.ids]
        logits = self.q[:, self.readers].double() @ k.double().transpose(-2, -1)
        weights = (logits / 8**0.5).masked_fill(~visible, -torch.inf).softmax(-1)
        return weights @ v.double()

    def test_reader_identity_and_counterfactuals(self):
        x = readback(*self.inputs, *self.layout, chunk=2)
        self.assertLess(x["max_abs"], 2e-6)
        self.assertTrue(torch.equal(x["z"][3], torch.zeros_like(x["z"][3])))
        self.assertEqual(x["z"][1, 1, 0], 0)  # Invisible group.
        a, b, c = self.actual(self.k, self.v), self.actual(self.k1, self.v), self.actual(self.k1, self.v1)
        for name, target in (("key_only", b - a), ("value_only", c - b), ("joint", c - a)):
            torch.testing.assert_close(x[name], target.float(), atol=2e-6, rtol=1e-5)
        self.assertTrue((x["joint"].norm(dim=-1) <= x["bound"] + 1e-6).all())
        additive = 0
        for i in range(3):
            chosen = (self.labels == i)[None, :, None]
            y = self.actual(torch.where(chosen, self.k1, self.k), torch.where(chosen, self.v1, self.v))
            additive = additive + (y - a)
        torch.testing.assert_close(x["add"], additive.float(), atol=2e-6, rtol=1e-5)
        self.assertGreater((x["add"] - x["joint"]).abs().max(), 1e-3)
        role = scores(x, {"audio": [0, 2], "video": torch.tensor([False, True, False, True])})
        expected = (c[:, [0, 2]] - a[:, [0, 2]]).square().sum() / a[:, [0, 2]].square().sum()
        torch.testing.assert_close(role["joint"]["audio"], expected.float())
        self.assertGreaterEqual(role["bound"]["video"], role["joint"]["video"])

    def test_compose_mixed_group_actions(self):
        x = readback(*self.inputs, *self.layout)
        other = readback(self.q, self.k, self.v, self.k, self.v1, *self.layout)
        combined = compose(x["base"], *(
            torch.stack([x[name][0], other[name][1]]) for name in ("z", "key", "value")
        ))
        k = torch.where((self.labels == 0)[None, :, None], self.k1, self.k)
        v = torch.where(((self.labels == 0) | (self.labels == 1))[None, :, None], self.v1, self.v)
        torch.testing.assert_close(
            combined["base"] + combined["joint"], self.actual(k, v).float(), atol=2e-6, rtol=1e-5
        )

    def test_large_logits_no_op_and_guards(self):
        x = readback(self.q, self.k + 3000, self.v, self.k + 3000, self.v, *self.layout)
        self.assertEqual(x["joint"].abs().max(), 0)
        self.assertLess(x["max_abs"], 2e-6)
        with self.assertRaisesRegex(ValueError, "background"):
            readback(self.q, self.k, self.v, self.k1, self.v1 + 1, *self.layout)
        with self.assertRaisesRegex(ValueError, "protected readers"):
            readback(*self.inputs, self.mask, self.ids, [2], self.labels)
        with self.assertRaises(FloatingPointError):
            readback(*self.inputs, torch.zeros_like(self.mask), self.ids, self.readers, self.labels)
        with self.assertRaisesRegex(ValueError, "role"):
            scores(x, {"audio": [0, 0]})
