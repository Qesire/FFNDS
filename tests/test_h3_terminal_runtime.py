"""CPU integration contracts for packed H3 interventions and two suffix modes."""

from contextlib import ExitStack, redirect_stdout
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_h3_author_calibrator as fixture

torch = fixture.torch
if torch is not None:
    from test_h3_joint_runtime import Layout, run_cpu
    from tools.h3_author_compare import deployed, joint_runtime, kernels
    from tools.h3_author_compare import terminal_capture as capture, terminal_check as check
    from tools.h3_author_compare import terminal_run as run


@unittest.skipIf(torch is None, "requires torch")
class TerminalRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.callback(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.stack.enter_context(torch.random.fork_rng(devices=[]))
        torch.manual_seed(317)
        self.stack.enter_context(torch.inference_mode())
        for mod in (kernels, deployed, joint_runtime):
            self.stack.enter_context(patch.object(mod, "sparse_attention", kernels.reference_attention))
        layout = self.layout = Layout()
        self.sparse = fixture.FixtureSparse(layout)
        model = fixture.FixtureModel(self.sparse).eval()
        ids = layout.block_id
        phase = torch.arange(32)[:, None].repeat(1, 2) * 0.07
        self.ctx = run._BlockInput(
            torch.randn(1, 32, 8),
            torch.randn(1, 4),
            layout.block_source[ids] % 3,
            (phase.cos(), phase.sin()),
        )
        base = torch.ones(2, 16, 16, dtype=torch.bool)
        base[:, 4:8, 9:12] = False
        next_mask = torch.ones_like(base)
        next_mask[0, 12:, 7] = False
        next_mask[1, 12:, 6] = False
        menus = [
            dict(block=b, head=b % 2, options=[{}, *(dict(drop=8, add=j) for j in (9, 10, 11))])
            for b in range(4, 8)
        ]
        self.w = deployed.Window(
            *model.transformer_blocks,
            self.ctx,
            fixture.rotate,
            layout,
            base,
            next_mask,
            menus,
            run._readers(layout, 1),
            chunk=1,
        )
        self.roles, self.targets = run.targets_of(self.w)

    def test_anchor_keeps_original_and_records_reversible_raw_difference(self):
        old = torch.ones(2, 5, 5, dtype=torch.bool)
        raw = old.clone()
        raw[0, 1, 2] = False
        masks, observed = {36: raw, 37: old}, {}
        self.assertEqual(capture.anchor(masks, 36, old, observed), 1)
        self.assertEqual(capture.anchor(masks, 37, old, observed), 0)
        self.assertEqual(set(observed), {36})
        rebuilt = masks[36].clone()
        self.assertTrue(torch.equal(rebuilt, old))
        rebuilt[tuple(observed[36].T)] ^= True
        self.assertTrue(torch.equal(rebuilt, raw))
        with self.assertRaisesRegex(RuntimeError, "drift"):
            capture.anchor(masks, 37, ~old, observed)

    def test_panel_reassembles_entire_states_and_rejects_target_writes(self):
        w = self.w

        def mask_at(a):
            mask = w.mask.clone()
            for block, level in zip(w.actors, a, strict=True):
                if level:
                    mask[:, block, level + 11] = False
            return mask

        cases, info = run.local_panel(w, "preserve", w.mask, w.rows, mask_at, self.roles, None)
        self.assertEqual(len(cases), 37)
        self.assertTrue(torch.equal(info["reader"][0], w.identity))
        for i, a in enumerate(info["actions"]):
            # Recompute both complete blocks at the current mask. The target
            # residual and query are invariant only before successor attention.
            z = run.whole(w, mask_at(a), self.targets)
            self.assertTrue(torch.equal(z, cases[i]))
            self.assertTrue(torch.equal(z[0, w.reader], info["reader"][i]))
        for role in self.roles:
            self.assertEqual(float(info["local"][role][0]), 0)
            self.assertGreater(float(info["local"][role].max()), 0)

        def illegal(a):
            mask = mask_at(a)
            if any(a):
                mask[:, 12, 6] = False
            return mask

        with self.assertRaisesRegex(RuntimeError, "fixed residual"):
            run.local_panel(w, "preserve", w.mask, w.rows, illegal, self.roles, None)

    def test_repair_actor_signs_and_full_panel_use_only_fit_labels(self):
        w = self.w

        class Kernel:
            def __init__(self, window, table):
                self.w, self.table = window, table

            def build(self):
                pass

            def __call__(self, actions):
                return self.w.original_heads(self.table, actions)

        def mask_at(action):
            return joint_runtime._apply(w.mask, w.menus, action)

        def native_tail(block, ctx, rows, batch, **options):
            # Tiny fixture has fewer tokens than a real H3 packed batch.
            return torch.cat([deployed.tail(block, ctx, rows, x[None], full=True) for x in batch])

        with patch.object(run, "kernel_for", Kernel), patch.object(run, "tail", native_tail):
            cases, info = run.local_panel(
                w, "repair", w.mask, w.rows, mask_at, self.roles, run.dense_pair(w)
            )
        self.assertEqual(len(info["all_readers"]), 256)
        self.assertEqual(len(info["actor_deltas"]), 12)
        for action, (rows, d) in zip(info["actions"][1:13], info["actor_deltas"], strict=True):
            heads = run._run(*w.qkv, w.layout, mask_at(action), w.chunk)
            changed = run._shadow_block(w.block, w.ctx, heads)
            self.assertTrue(torch.equal(changed[:, self.targets], w.y[:, self.targets]))
            self.assertTrue(torch.equal(d, changed[0, rows] - w.y[0, rows]))
        # Perturb only the held joint labels. Full-menu minimizers must be
        # independent of these values, including unlabelled menu entries.
        v = {r: torch.stack([z[0, rows] for z in cases]) for r, rows in self.roles.items()}
        ref = {r: 1.1 * x[0] for r, x in v.items()}
        first = check.full_control(info, v, ref)
        for x in v.values():
            x[info["test"]] += 10.0
        self.assertEqual(first, check.full_control(info, v, ref))

    def test_sparse_suffix_uses_original_routes_and_signed_outputs(self):
        w = self.w
        blocks = {j: fixture.MiniMaxH3TransformerBlock(j, self.sparse).eval() for j in (48, 49)}
        routes = {48: w.mask, 49: w.next_mask}
        initial = [w.y, w.y + 0.25 * torch.randn_like(w.y), w.y.clone()]
        heads = SimpleNamespace(
            norm_out=lambda x, t, i: x,
            proj_out=torch.nn.Linear(8, 3),
            audio_proj_out=torch.nn.Linear(8, 2),
        )
        external = {
            "diffusers.models.transformers.transformer_minimax_h3": SimpleNamespace(
                MINIMAX_H3_MODALITY_NUM=3
            )
        }
        outputs = {}
        with (
            patch.dict(sys.modules, external),
            patch.object(run.cli, "read_json", return_value={}),
            patch.object(run, "load_block", side_effect=lambda path, i: blocks[i]),
            patch.object(run, "output_heads", return_value=heads),
            redirect_stdout(io.StringIO()),
        ):
            for sparse in (False, True):
                values, _ = run.suffix(w, initial, routes, Path("."), 46, self.roles, sparse)
                outputs[sparse] = values
                for i, x in enumerate(initial):
                    for layer, block in blocks.items():
                        ctx = run._BlockInput(x, w.ctx.temb, w.ctx.indices, w.ctx.rope)
                        if sparse:
                            qkv = run._project(block, x, ctx, w.rotary, need_query=True)
                            h = run_cpu(*qkv, w.layout, routes[layer], w.chunk)
                            x = run._shadow_block(block, ctx, h)
                        else:
                            x = block(x, ctx.temb, ctx.indices, ctx.rope)
                    for key, v in run.project_velocity(heads, x, ctx, self.roles, 3).items():
                        torch.testing.assert_close(values[key][i], v)
                stored = {r: dict(base=v[0], delta=v - v[0]) for r, v in values.items()}
                recovered = check.signed({"suffix": stored}, "suffix")
                for r, v in values.items():
                    torch.testing.assert_close(recovered[r], v.double(), atol=1e-6, rtol=1e-6)
                with self.assertRaisesRegex(RuntimeError, "nonrepeatable"):
                    run.suffix(w, initial[:2], routes, Path("."), 46, self.roles, sparse)
        self.assertFalse(torch.equal(outputs[True]["video"], outputs[False]["video"]))

    def test_warmup_only_preserves_ragged_packed_columns(self):
        class IdentityBlock(torch.nn.Module):
            def forward(self, hidden_states, temb, adaln_indices, rotary_emb):
                return hidden_states

        ctx = self.ctx
        blocks = torch.nn.ModuleList([IdentityBlock() for _ in range(50)])
        tracker = SimpleNamespace(step=5)
        n = 11
        layout = SimpleNamespace(
            num_blocks=n, block_id=torch.arange(32) % n, block_source=torch.arange(n) % 7
        )
        routes = {}
        packed = {}
        for layer in range(24, 50):
            m = torch.rand(56, n, n) > 0.4
            m.diagonal(dim1=1, dim2=2).fill_(True)
            routes[layer] = m
            for h in range(0, 56, 8):
                packed[layer, h] = fixture.np.packbits(m[h : h + 8].numpy(), axis=-1)
        sparse = SimpleNamespace(head_group=8, tiling_of=lambda: layout, recorded=packed)
        pipeline = SimpleNamespace(REPO_ID="old")
        generate = SimpleNamespace(install=lambda t, s, f: f(0), load_pipeline=None)

        def main():
            generate.install(
                SimpleNamespace(transformer_blocks=blocks),
                tracker,
                lambda i: SimpleNamespace(sparse=sparse),
            )
            for block in blocks:
                block(ctx.hidden, ctx.temb, ctx.indices, ctx.rope)
            self.fail("capture must stop before generation")

        generate.main = main
        cfg = (
            Path(__file__).resolve().parents[1] / "configs/h3_author_compare/protected_joint_triton.json"
        )
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for layer in (24, 36):
                ref = capture.original_prefix(root, "fixture", layer)
                ref.parent.mkdir(exist_ok=True, parents=True)
                torch.save(
                    dict(
                        hidden=ctx.hidden + 1,
                        block_id=layout.block_id,
                        block_source=layout.block_source,
                        temb=ctx.temb,
                        indices=ctx.indices,
                        rope=ctx.rope,
                    ),
                    ref.with_suffix(".pt"),
                )
            env = dict(H3_CONFIG=str(cfg), H3_UPSTREAM_DIR=str(root), H3_MODEL_PATH=str(root))
            with (
                patch.dict(os.environ, env),
                patch.object(
                    run.cli, "model_identity", return_value=(root, {"snapshot_name": root.name})
                ),
                patch.object(run.cli, "validate_upstream"),
                patch.object(run.cli, "import_author", return_value=(generate, pipeline, {})),
                redirect_stdout(io.StringIO()),
            ):
                capture.capture(root, root, "fixture", 1)
            self.assertEqual(pipeline.REPO_ID, "old")
            out = root / "fixture-1"
            stored = torch.load(out / "routes.pt", weights_only=True)
            self.assertEqual(set(stored), set(routes))
            self.assertTrue(all(torch.equal(stored[i], m) for i, m in routes.items()))
            self.assertEqual(
                set(run.cli.read_json(out / "receipt.json")["files"]),
                {"input-24.pt", "input-36.pt", "routes.pt"},
            )
            args = SimpleNamespace(case="fixture", seed=1, capture=root, original=root)
            self.assertEqual(run.input_path(args, 24), out / "input-24.pt")
            args.seed = 0
            self.assertEqual(
                run.input_path(args, 24), capture.original_prefix(root, "fixture", 24).with_suffix(".pt")
            )
