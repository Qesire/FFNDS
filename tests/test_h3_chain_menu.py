"""One pooled ranking compared to the historical primary intervention."""

from types import SimpleNamespace
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import chain_menu, terminal_budget


@unittest.skipIf(torch is None, "requires torch")
class ChainMenuTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(93)
        src = torch.arange(64) % 7
        ids = torch.arange(64).repeat_interleave(torch.arange(64) % 3 + 2)
        ids = ids[torch.randperm(len(ids), generator=g)]
        self.layout = SimpleNamespace(block_id=ids, block_source=src)
        self.protected = src == 0
        self.base = torch.ones(3, 64, 64, dtype=torch.bool)
        self.base[0, 1, src == 2] = False
        self.q, self.k = torch.randn(2, 3, len(ids), 8, generator=g)

    def plan(self, **kw):
        return chain_menu.prepare(self.base, self.protected, self.layout, self.q.device, **kw)

    def test_reference_and_nesting(self):
        old = terminal_budget.build(self.base, self.protected, self.layout, self.q, self.k)
        menu = chain_menu.build(self.base, self.protected, self.layout, self.q, self.k)
        self.assertTrue(menu.audit())
        self.assertTrue(menu.check_reference(self.q, self.k))
        self.assertTrue(torch.equal(menu.mask_at([2] * 4), old.mask_at([1] * 4)))
        self.assertTrue(torch.equal(menu.mask_at([0] * 4), self.base))
        for left, right in zip(old.rows, menu.rows, strict=True):
            self.assertTrue(torch.equal(left, right))
        request = (3, 1, 2, 0)
        mixed = menu.mask_at(request)
        for i, blocks in enumerate(menu.groups):
            self.assertTrue(torch.equal(mixed[:, blocks], menu.mask_at([request[i]] * 4)[:, blocks]))

    def test_ties_partial_support_and_absent_source(self):
        self.q.zero_()
        self.k.zero_()
        self.base[:, 2, 3:] = False
        self.base[:, 2, self.protected] = True
        menu = self.plan().build(self.q, self.k)
        self.assertTrue(menu.audit())
        self.assertTrue(menu.check_reference(self.q, self.k))

    def test_independent_row_column_guards(self):
        self.base[:, 1, self.protected] = False
        self.base[:, self.protected, 1] = False
        columns = self.layout.block_source == 4
        plan = self.plan(protected_cols=columns)
        menu = plan.build(self.q, self.k)
        self.assertTrue(menu.audit())
        mask = menu.mask_at([3] * 4)
        self.assertTrue(torch.equal(mask[:, :, columns], self.base[:, :, columns]))
        self.assertTrue(torch.equal(mask[:, self.protected], self.base[:, self.protected]))
        self.assertTrue((mask[:, :, self.protected] ^ self.base[:, :, self.protected]).any())
        with self.assertRaises(ValueError):
            menu.check_reference(self.q, self.k)

    def test_invalid_input(self):
        plan = self.plan()
        menu = plan.build(self.q, self.k)
        for action in ([0], (3, 1, 1, -1), (0, 2, True, 3), [4] * 4):
            with self.assertRaises(ValueError):
                menu.mask_at(action)
        self.k.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            plan.build(self.q, self.k)
        self.base[0, 7, 7] = False
        with self.assertRaisesRegex(ValueError, "diagonal"):
            self.plan()
