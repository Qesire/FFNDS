"""CSR plans must match all CPU geometry, order, offsets and work counters."""

from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import chain_menu, chain_plan
    from tools.h3_author_compare.kernels import prepare_plan


@unittest.skipIf(torch is None, "requires torch")
class ChainPlanTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setup_case(self, max_rows, device="cpu", stage=False):
        g = torch.Generator().manual_seed(503)
        src = torch.arange(55) % 7
        sizes = torch.arange(len(src)) % 4 + 1
        sizes[2] = max_rows
        ids = torch.arange(len(src)).repeat_interleave(sizes)
        ids = ids[torch.randperm(len(ids), generator=g)]
        layout = SimpleNamespace(block_id=ids, block_source=src)
        base = torch.rand(5, len(src), len(src), generator=g) < 0.89
        base.diagonal(dim1=1, dim2=2).fill_(True)
        p = chain_menu.prepare(base, src == 0, layout, device, stage_base=stage)
        q, k = torch.randn(2, 5, len(ids), 8, generator=g).to(device)
        first, finite = p.device_levels(q, k)
        self.assertTrue(finite.item())
        return p, first

    def parity(self, max_rows, device="cpu", stage=False):
        p, first = self.setup_case(max_rows, device, stage)
        menu = chain_menu.Menu(p, first.cpu())
        packer = chain_plan.Packer(p, chunk=2)
        for action in ((0, 0, 0, 0), (2, 2, 2, 2), (0, 1, 2, 3), (3, 3, 3, 3)):
            mask = menu.mask_at(action)
            result = packer.pack(first, action)
            self.assertEqual([s for s, _ in result], [slice(0, 2), slice(2, 4), slice(4, 6)])
            for sl, got in result:
                expected = prepare_plan(p.ids, mask[sl])
                self.assertEqual(got.metadata(), expected.metadata())
                for field in ("row_indices", "counts", "row_ptr", "col_indices"):
                    value = getattr(got, field)
                    self.assertTrue(value.is_contiguous())
                    torch.testing.assert_close(value.cpu(), getattr(expected, field), rtol=0, atol=0)
                self.assertIs(got.row_indices, packer.rows)
                self.assertIs(got.counts, packer.counts)

    def test_padded_and_full(self):
        self.parity(4)
        self.parity(64)
        self.parity(4, stage=True)

    @unittest.skipUnless(torch is not None and torch.cuda.is_available(), "requires CUDA")
    def test_cuda(self):
        self.parity(64, "cuda")
        self.parity(64, "cuda", stage=True)

    def test_bad_inputs(self):
        p, first = self.setup_case(4)
        packer = chain_plan.Packer(p)
        for bad in [first.float(), first[:, :-1], first * 0, first + 4, torch.ones_like(first)]:
            with self.assertRaises(ValueError):
                packer.pack(bad, [2] * 4)
        for action in ([0] * 3, [True] * 4, [4] * 4, [-1] * 4):
            with self.assertRaises(ValueError):
                packer.pack(first, action)
        with self.assertRaises(ValueError):
            chain_plan.Packer(p, chunk=0)
        with self.assertRaises(ValueError):
            chain_plan.Packer(self.setup_case(65)[0])
