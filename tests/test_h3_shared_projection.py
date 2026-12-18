"""P2 direct-vs-composed projections on a small H3-shaped fixture."""
import types
import unittest

try:
    import torch
    from torch import nn
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.shared_projection import SharedProjectionCache, shared_tail_estimate


@unittest.skipIf(torch is None, "requires torch")
class SharedProjectionTests(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(501)
        self.rand = lambda *shape: torch.randn(*shape, generator=rng, dtype=torch.float64)

        def linear(n, m, bias=False):
            layer = nn.Linear(n, m, bias=bias, dtype=torch.float64)
            with torch.no_grad():
                layer.weight.copy_(self.rand(m, n) / n**.5)
                if bias:
                    layer.bias.copy_(self.rand(m) * .05)
            return layer

        ns = types.SimpleNamespace
        self.m = [self.rand(5, 12) * .3 for _ in range(6)]
        self.block = ns(
            # H3 concatenates more attention channels than its residual width.
            attn=ns(to_out=nn.ModuleList([linear(16, 12, True), nn.Identity()])),
            ff=ns(net=[ns(proj=linear(12, 36)), None, linear(18, 12)]),
            norm2=nn.RMSNorm(12, eps=1e-6, dtype=torch.float64),
            adaln_proj=lambda _: self.m)
        with torch.no_grad():
            self.block.norm2.weight.copy_(1 + self.rand(12) * .2)
        self.ctx = ns(indices=torch.tensor([1, 4, 1, 1, 4, 4, 1]),
                      hidden=self.rand(1, 7, 12), temb=None)
        self.cache = SharedProjectionCache()

    def direct(self, rows, h):
        b = self.block
        ga, shift, scale, gf = [m[self.ctx.indices[rows]] for m in self.m[2:]]
        z = self.ctx.hidden[0, rows] + ga * b.attn.to_out[0](h.transpose(0, 1).flatten(1))
        p = b.ff.net[0].proj(b.norm2(z) * (1 + scale) + shift)
        u, g = p.chunk(2, -1)
        return z + gf * b.ff.net[2](u * nn.functional.silu(g)), p

    def check(self, ids, head=1, capture=False, count=9):
        rows = torch.tensor(ids)
        h = self.rand(4, len(ids), 4)
        actions = self.rand(count, len(ids), 4)
        actions[0] = h[head]
        p = self.direct(rows, h)[1] if capture else None
        states, report = shared_tail_estimate(
            self.block, self.ctx, rows, h, head, actions, rank_rtol=.01, span_rtol=1e-6,
            cache=self.cache, reference_preactivations=p)
        self.assertTrue(report["used"])
        self.assertEqual(report["base_projection_rows"], 0 if capture else len(ids))
        self.assertEqual(len(states), count)
        self.assertGreater(report["cache_bytes"], 0)
        for a, state in zip(actions, states):
            changed = h.clone()
            changed[head] = a
            torch.testing.assert_close(state[0], self.direct(rows, changed)[0], rtol=1e-12, atol=1e-12)
        return report

    def test_actual_indices_and_full_rank_actions(self):
        # Indices 1 and 4 share a modality label but different time slots.
        first = self.check([3, 1, 4, 0])
        self.assertEqual(first["cache_misses"], 2)
        second = self.check([2, 5, 6], capture=True)
        self.assertEqual(second["cache_hits"], 2)
        self.assertLess(second["projection_mac_ratio"], first["projection_mac_ratio"])
        third = self.check([1, 5], head=0)
        self.assertEqual(third["cache_misses"], 1)

    def test_single_group_and_reference_only(self):
        self.check([1, 5], capture=True, count=1)
        self.assertEqual(self.check([4])["cache_hits"], 1)

    def test_different_context_needs_new_cache(self):
        self.check([0, 1])
        self.ctx = types.SimpleNamespace(**vars(self.ctx))
        with self.assertRaisesRegex(ValueError, "another block or context"):
            self.check([2])
        self.cache.clear()
        self.assertEqual(self.cache.nbytes, 0)
        self.assertEqual(self.check([2])["cache_misses"], 1)


if __name__ == "__main__":
    unittest.main()
