"""Actor-restricted derivatives against full autograd on tiny masked sequences."""

from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import terminal_adjoint as adj
    from tools.h3_author_compare.kernels import reference_attention


@unittest.skipIf(torch is None, "requires torch")
class AdjointTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.rng = torch.Generator().manual_seed(210)
        self.ids = torch.tensor([3, 1, 2, 1, 2, 0, 1, 3, 0])
        self.mask = torch.rand(3, 4, 4, generator=self.rng) < 0.6
        self.mask.diagonal(dim1=1, dim2=2).fill_(True)
        self.rows = torch.tensor([7, 1, 3, 6, 0])

    def attention(self, q, k, v):
        scores = (q @ k.transpose(1, 2)) / (q.size(-1) ** 0.5)
        mask = self.mask[:, self.ids][:, :, self.ids]
        logits = scores.masked_fill(~mask, -torch.inf)
        return logits.softmax(-1) @ v, logits.logsumexp(-1)

    def test_actor_rectangles_equal_dense_derivative(self):
        args = [torch.randn(3, 9, 4, generator=self.rng, requires_grad=True) for _ in range(3)]
        heads, logz = self.attention(*args)
        grad = torch.randn(heads.size(), generator=self.rng)
        full = torch.autograd.grad(heads, args, grad)
        for chunk in (1, 2, 4):
            got = adj.actor_vjp(*args, heads, logz, grad, self.mask, self.ids, self.rows, chunk=chunk)
            for x, ref in zip(got, full, strict=True):
                torch.testing.assert_close(x, ref[:, self.rows], rtol=2e-5, atol=1e-6)

    def test_direction_sign_factor_and_original_row_order(self):
        rows = torch.tensor([1, 4, 7])
        g = torch.tensor([[2.0], [-3.0], [5.0]])
        change = (torch.tensor([7, 1]), torch.tensor([[[1.0], [-2.0]]]))
        self.assertEqual(adj._directions(rows, [change], {"audio": g}), {"audio": [2.0]})
        with self.assertRaises(ValueError):
            adj._directions(rows, [(torch.tensor([1, 1]), change[1])], {"audio": g})

    def test_streamed_two_roles_in_inference_context(self):
        class Block(torch.nn.Module):
            def forward(self, x, *args):
                return x + 0.1 * torch.sin(x.mean(1, keepdim=True)) + 0.2 * torch.tanh(x)

        class Norm(torch.nn.Module):
            def forward(self, x, temb, indices):
                return x + temb[indices]

        def project(block, x, ctx, rotary, **kw):
            y = x[0].view(9, 3, 4).transpose(0, 1)
            return 0.7 * y, torch.sin(y), 0.5 * y.square()

        def shadow(block, context, heads, hidden=None):
            x = context.hidden if hidden is None else hidden
            return (x + heads.transpose(0, 1).reshape_as(x)).tanh()

        def linear(n):
            return torch.nn.Linear(12, n, bias=False)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            heads = torch.nn.ModuleDict(
                dict(norm_out=Norm(), proj_out=linear(5), audio_proj_out=linear(3))
            ).requires_grad_(False)
        ctx = adj._BlockInput(
            torch.randn(1, 9, 12, generator=self.rng),
            torch.randn(2, 12, generator=self.rng),
            torch.arange(9) % 6,
            (torch.zeros(9), torch.ones(9)),
        )
        targets = {"audio": torch.tensor([2, 4]), "video": torch.tensor([5, 8])}
        error = {
            "audio": torch.randn(2, 3, generator=self.rng),
            "video": torch.randn(2, 5, generator=self.rng),
        }
        changes = [
            (self.rows, torch.randn(len(self.rows), 12, generator=self.rng)),
            (self.rows[2:], torch.randn(3, 12, generator=self.rng)),
        ]
        x = ctx.hidden.clone().requires_grad_()
        y = shadow(None, ctx, self.attention(*project(None, x, ctx, None))[0], hidden=x)
        model = Block()
        velocity = adj.project_velocity(heads, model(model(y)), ctx, targets, 3)
        exact = {}
        for role, e in error.items():
            (g,) = torch.autograd.grad(velocity[role], x, e, retain_graph=True)
            exact[role] = [float(2 * (g[0, rows] * delta).sum()) for rows, delta in changes]
        module = "diffusers.models.transformers.transformer_minimax_h3"
        with ExitStack() as stack, torch.inference_mode():
            stack.enter_context(
                patch.dict(sys.modules, {module: SimpleNamespace(MINIMAX_H3_MODALITY_NUM=3)})
            )
            stack.enter_context(patch.object(adj.cli, "read_json", return_value=dict(num_layers=4)))
            stack.enter_context(patch.object(adj, "load_block", side_effect=lambda *args: Block()))
            stack.enter_context(patch.object(adj, "output_heads", return_value=heads))
            stack.enter_context(patch.object(adj, "_project", project))
            stack.enter_context(patch.object(adj, "_shadow_block", shadow))
            stack.enter_context(patch.object(adj, "sparse_attention", reference_attention))
            ctx = adj._BlockInput(
                ctx.hidden.clone(),
                ctx.temb.clone(),
                ctx.indices.clone(),
                tuple(r.clone() for r in ctx.rope),
            )
            q, k, v = project(None, ctx.hidden, ctx, None)
            w = SimpleNamespace(
                y=ctx.hidden,
                dev=ctx.hidden.device,
                ctx=ctx,
                ids=self.ids.clone(),
                next_mask=self.mask.clone(),
                rq=q,
                k=k,
                v=v,
                rotary=None,
                chunk=2,
                nxt=Block(),
            )
            targets = {r: t.clone() for r, t in targets.items()}
            changes = [(rows.clone(), d.clone()) for rows, d in changes]
            error = {r: e.clone() for r, e in error.items()}
            with torch.no_grad():
                h, _ = adj._capture(w)
                y = shadow(None, ctx, h)
                expected = adj.project_velocity(heads, model(model(y)), ctx, targets, 3)
            args = (Path("."), 0, w, targets, changes, error)
            result = adj.evaluate(*args, expected=expected)
            self.assertTrue(result["expected_exact"])
            self.assertEqual(result["dense_blocks"], 2)
            self.assertEqual(result["dense_recompute_changed"], 0)
            self.assertEqual(result["actor_rows"], len(self.rows))
            for role in error:
                for linear_change, ref in zip(result["linear_change"][role], exact[role], strict=True):
                    self.assertAlmostEqual(linear_change, ref, delta=2e-5)
            expected["audio"] += 1
            with self.assertRaisesRegex(RuntimeError, "base velocity"):
                adj.evaluate(*args, expected=expected)
