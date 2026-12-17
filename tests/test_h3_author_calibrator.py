"""Adapter contracts, not H3 quality validation.

The small interface fixture below tests hooks, original-position indexing,
equal-pair constraints and atomic route writes without private inputs/weights.
Only the separate paired full-H3 generation entry can provide model evidence.
"""

from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    from torch import nn
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if torch is not None:
    from tools.h3_author_compare import calibrator as cal
    from tools.h3_author_compare.math_ops import masked_row_attention

    def rotate(x, cos, sin):
        first, second = x[..., :2].chunk(2, -1)
        turn = torch.cat((-second, first), -1)
        rotated = x[..., :2] * cos[None, :, None, :] + turn * sin[None, :, None, :]
        return torch.cat((rotated, x[..., 2:]), -1)

    class Modulation(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.projection = nn.Linear(4, width * 6 * 3, bias=False)

        def forward(self, temb):
            return self.projection(torch.nn.functional.silu(temb)).reshape(-1, 6, 8).unbind(1)

    class FixtureProcessor:
        def __init__(self, layer, sparse):
            self.layer, self.sparse = layer, sparse

        def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
            q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1)))
            k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1)))
            v = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
            if rotary_emb is not None:
                q, k = rotate(q, *rotary_emb), rotate(k, *rotary_emb)
            heads = self.attend(q, k, v, attention_mask)
            return attn.to_out[1](attn.to_out[0](heads.flatten(2, 3)))

        def attend(self, q, k, v, attention_mask):
            self.sparse.attention_calls += 1
            if self.sparse.mode(self.layer) == "record":
                self.sparse.record_routes(self.layer, q, k)
                heads = masked_row_attention(*(x[0].transpose(0, 1) for x in (q, k, v)))
            elif self.sparse.mode(self.layer) == "sparse":
                mask = torch.from_numpy(np.unpackbits(
                    self.sparse.recorded[(self.layer, 0)], axis=-1,
                    count=self.sparse.tiling.num_blocks)).bool()
                heads = fixture_masked_attention(
                    *(x[0].transpose(0, 1) for x in (q, k, v)),
                    mask, self.sparse.tiling.block_id, self.sparse.row_chunk)
            else:
                raise AssertionError("unexpected fixture mode")
            return heads.transpose(0, 1)[None]

    class FixtureAttention(nn.Module):
        def __init__(self, layer, sparse):
            super().__init__()
            self.heads, self.fused_projections = 2, False
            self.to_q, self.to_k, self.to_v = (nn.Linear(8, 8, bias=False) for _ in range(3))
            self.norm_q, self.norm_k = nn.RMSNorm(4), nn.RMSNorm(4)
            self.to_out = nn.ModuleList((nn.Linear(8, 8, bias=False), nn.Dropout(0)))
            self.processor = FixtureProcessor(layer, sparse)

        def set_processor(self, processor):
            self.processor = processor

        def forward(self, hidden, rope=None, mask=None):
            return self.processor(self, hidden, rope, mask)

    class MiniMaxH3TransformerBlock(nn.Module):
        """Shape/dispatch fixture with the public block interface; no checkpoint."""

        def __init__(self, layer, sparse):
            super().__init__()
            self.attn = FixtureAttention(layer, sparse)
            self.norm1, self.norm2 = nn.RMSNorm(8), nn.RMSNorm(8)
            self.adaln_proj = Modulation(8)
            self.ff = nn.Sequential(nn.Linear(8, 11), nn.SiLU(), nn.Linear(11, 8))

        def forward(self, hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None):
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.adaln_proj(temb)
            idx = adaln_indices
            attention_input = self.norm1(hidden_states) * (1 + scale_a[idx]) + shift_a[idx]
            after_attention = hidden_states + gate_a[idx] * self.attn(attention_input, rotary_emb, attention_mask)
            ffn_input = self.norm2(after_attention) * (1 + scale_f[idx]) + shift_f[idx]
            return after_attention + gate_f[idx] * self.ff(ffn_input)

    class FixtureModel(nn.Module):
        def __init__(self, sparse):
            super().__init__()
            self.transformer_blocks = nn.ModuleList([MiniMaxH3TransformerBlock(i, sparse) for i in range(2)])

        def forward(self, hidden, temb, indices, rope):
            for block in self.transformer_blocks:
                hidden = block(hidden, temb, indices, rope)
            return hidden

    class FixtureTiling:
        num_blocks = 8

        def __init__(self):
            self.block_id = torch.arange(8).repeat_interleave(2)
            self.block_source = torch.tensor([0, 4, 2, 3, 3, 6, 6, 6])
            self.protected = torch.tensor([True, True, True, False, False, False, False, False])

        def block_sizes(self):
            return torch.bincount(self.block_id)

    class FixtureSparse:
        def __init__(self, tiling):
            self.tiling = tiling
            self.config = types.SimpleNamespace(rule="paper", short_segment_tokens=2)
            self.recorded_rows, self.dense_quadrants = "all", ()
            self.head_group, self.row_chunk = 2, 3
            self.recorded, self.attention_calls = {}, 0
            self.base_mask = torch.eye(8, dtype=torch.bool)[None].repeat(2, 1, 1)
            self.base_mask[:, :3, :] = True
            self.base_mask[:, :, :3] = True
            for query in range(3, 8):
                self.base_mask[:, query, 3 + (query - 2) % 5] = True

        def tiling_of(self):
            return self.tiling

        def mode(self, layer):
            return "record"

        def record_routes(self, layer, q, k):
            self.recorded[(layer, 0)] = np.packbits(self.base_mask.numpy(), axis=-1)

    def fixture_masked_attention(q, k, v, mask, block_id, row_chunk):
        out = torch.empty_like(v)
        for start in range(0, q.shape[1], row_chunk):
            rows = slice(start, start + row_chunk)
            allowed = mask[:, block_id[rows]][:, :, block_id]
            out[:, rows] = masked_row_attention(q[:, rows], k, v, allowed)
        return out

    def external_modules():
        return {"h3attn": types.ModuleType("h3attn"),
                "h3attn.pipeline": types.SimpleNamespace(_apply_rotary_emb=rotate),
                "h3attn.routing": types.SimpleNamespace(protected_blocks=lambda tiling, _: tiling.protected),
                "h3attn.sparse": types.SimpleNamespace(masked_attention=fixture_masked_attention)}


@unittest.skipIf(torch is None, "PyTorch is optional for repository-only checks")
class H3CalibratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        torch.manual_seed(20261216)
        self.tiling = FixtureTiling()
        self.sparse = FixtureSparse(self.tiling)
        self.model = FixtureModel(self.sparse).eval()
        self.tracker = types.SimpleNamespace(step=5)
        self.config = cal.CalibrationConfig(layers=(0,), actor_blocks=2, actor_heads=(0, 1),
                                           candidate_swaps=2, train_readers_per_modality=1,
                                           heldout_readers_per_modality=1)
        self.hidden, self.temb = torch.randn(1, 16, 8), torch.randn(1, 4)
        self.indices = torch.tensor([1, 1, 2, 2] + [0] * 12)
        phase = torch.arange(16, dtype=torch.float32)[:, None].repeat(1, 2) * 0.371
        self.rope = (phase.cos(), phase.sin())
        self.args = (self.hidden, self.temb, self.indices, self.rope)

    def install(self, **changes):
        config = self.config if not changes else cal.CalibrationConfig(**{**cal.asdict(self.config), **changes})
        with patch.dict(sys.modules, external_modules()):
            return cal.install_calibrator(self.model, self.tracker, self.sparse, config)

    def test_config_and_real_next_layer_required(self):
        with self.assertRaises(ValueError):
            cal.CalibrationConfig(actor_heads=(0, 0))
        with self.assertRaises(ValueError):
            self.install(layers=(1,))
        with self.assertRaises(ValueError):
            self.install(actor_heads=(2,))

    def test_split_is_disjoint_deterministic_and_modality_aware(self):
        p = torch.arange(6)
        first = cal._reader_split(p, self.indices, self.config)
        second = cal._reader_split(p, self.indices, self.config)
        self.assertEqual(first[0].tolist(), second[0].tolist())
        self.assertEqual(first[1].tolist(), second[1].tolist())
        self.assertFalse(set(first[0].tolist()) & set(first[1].tolist()))
        self.assertEqual(set(self.indices[first[0]].tolist()), {0, 1, 2})
        self.assertEqual(set(self.indices[first[1]].tolist()), {0, 1, 2})

    def test_swaps_respect_ragged_cost_protected_columns_and_diagonal(self):
        keep = torch.tensor([True, True, True, False, False, False])
        sizes = torch.tensor([2, 1, 2, 1, 2, 3])
        protected = torch.tensor([True, False, False, False, False, False])
        mass = torch.tensor([0.3, 0.2, 0.15, 0.14, 0.13, 0.08])
        proposals = cal._equal_size_swaps(keep, mass, sizes, protected, 1, 4)
        self.assertEqual(proposals, [(2, 4)])

    def test_projection_preserves_noncontiguous_original_positions(self):
        context = cal._BlockInput.from_call(self.args, {})
        block = self.model.transformer_blocks[1]
        with torch.no_grad():
            full = cal._project(block, self.hidden, context, rotate, need_query=True)
            rows = torch.tensor([8, 2, 13])
            subset = cal._project(block, self.hidden[:, rows], context, rotate, rows=rows, need_query=True)
        for expected, observed in zip(full, subset):
            torch.testing.assert_close(observed, expected[:, rows], rtol=2e-6, atol=2e-6)

    def test_class_forward_shadow_does_not_enter_parent_offload_wrapper(self):
        block = self.model.transformer_blocks[1]
        original_processor = block.attn.processor
        context = cal._BlockInput.from_call(self.args, {})
        heads = torch.randn(2, 16, 4)
        with patch.object(block, "forward", side_effect=AssertionError("parent offload wrapper entered")):
            with torch.no_grad():
                result = cal._shadow_block(block, context, heads)
        self.assertEqual(result.shape, self.hidden.shape)
        self.assertIs(block.attn.processor, original_processor)

    def test_record_only_adapter_preserves_warmup_output_and_commits_equal_pair_routes(self):
        with torch.no_grad():
            expected = self.model(*self.args)
        original_processors = [block.attn.processor for block in self.model.transformer_blocks]
        installed = self.install()
        try:
            calls_before = self.sparse.attention_calls
            with torch.no_grad():
                observed = self.model(*self.args)
            report = installed.finalize()
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            self.assertEqual(self.tracker.step, 5)
            self.assertEqual(self.sparse.attention_calls - calls_before, 2)
            window = report["windows"][0]
            self.assertEqual(window["protected_current_state_max_abs_difference"], 0)
            self.assertEqual(window["deployment_token_pair_delta"], 0)
            self.assertEqual(window["candidate_count"], 8)
            self.assertGreater(window["accepted_swaps"], 0)
            self.assertTrue(window["whole_block_verification_performed"])
            self.assertEqual(window["selection_status"], "modified_and_whole_block_verified")
            self.assertTrue(window["joint_train_nonincrease"])
            self.assertFalse(report["heldout_used_for_selection"])
            selected = torch.from_numpy(np.unpackbits(self.sparse.recorded[(0, 0)], axis=-1, count=8)).bool()
            self.assertTrue(bool(selected[:, :3, :].all()))
            self.assertTrue(bool(selected[:, :, :3].all()))
            self.assertTrue(bool(selected.diagonal(dim1=1, dim2=2).all()))
            self.assertTrue(torch.equal(selected.sum(-1), self.sparse.base_mask.sum(-1)))
            untouched = np.unpackbits(self.sparse.recorded[(1, 0)], axis=-1, count=8)
            np.testing.assert_array_equal(untouched, self.sparse.base_mask.numpy())
        finally:
            installed.remove()
        for block, original in zip(self.model.transformer_blocks, original_processors):
            self.assertIs(block.attn.processor, original)
            self.assertNotIn("attend", original.__dict__)

    def test_full_estimator_is_used_and_native_rechecks_preserve_budget(self):
        installed = self.install(functional_estimator=True, candidate_swaps=4,
                                 native_finalists=4, modal_kl_slack=100.0)
        try:
            with torch.no_grad():
                self.model(*self.args)
            window = installed.finalize()["windows"][0]
            self.assertGreater(window["partition_builds"], 0)
            self.assertGreater(window["estimated_candidates"], 0)
            self.assertGreater(window["native_candidate_rechecks"], 0)
            self.assertTrue(window["joint_train_nonincrease"])
            self.assertTrue(all(c["interval"] is not None for c in window["coordinates"]))
            mask = torch.from_numpy(np.unpackbits(self.sparse.recorded[(0, 0)],
                                    axis=-1, count=8)).bool()
            self.assertTrue(torch.equal(mask.sum(-1), self.sparse.base_mask.sum(-1)))
            self.assertTrue(bool(mask[:, :3, :].all()) and bool(mask[:, :, :3].all()))
        finally:
            installed.remove()

    def test_refresh_precedes_sparse_execution_and_preserves_pair_budget(self):
        self.sparse.mode = lambda layer: "record" if self.tracker.step == 5 else "sparse"
        installed = self.install(functional_estimator=True, candidate_swaps=3,
                                 native_finalists=3, modal_kl_slack=100.,
                                 refresh_check_every=1, refresh_max_interval=1, max_refreshes=1)
        try:
            with torch.no_grad():
                self.model(*self.args)
                self.tracker.step = 6
                self.model(self.hidden + 0.1, *self.args[1:])
                self.tracker.step = 7
                self.model(self.hidden + 0.2, *self.args[1:])
            report = installed.finalize()
            self.assertEqual(len(report["refresh_checks"]), 1)
            self.assertTrue(report["refresh_checks"][0]["trigger"])
            self.assertTrue(report["refresh_checks"][0]["periodic_functional_recheck"])
            self.assertEqual(report["refresh_counts"][0], 1)
            mask = torch.from_numpy(np.unpackbits(self.sparse.recorded[(0, 0)],
                                    axis=-1, count=8)).bool()
            self.assertTrue(torch.equal(mask.sum(-1), self.sparse.base_mask.sum(-1)))
        finally:
            installed.remove()

    def test_failure_restores_processors_and_does_not_commit_partial_masks(self):
        installed = self.install()
        processor = self.model.transformer_blocks[0].attn.processor
        try:
            with patch.object(cal, "_project", side_effect=RuntimeError("injected projection failure")):
                with self.assertRaisesRegex(RuntimeError, "injected projection failure"), torch.no_grad():
                    self.model(*self.args)
            self.assertIs(self.model.transformer_blocks[0].attn.processor, processor)
            actual = np.unpackbits(self.sparse.recorded[(0, 0)], axis=-1, count=8)
            np.testing.assert_array_equal(actual, self.sparse.base_mask.numpy())
            self.assertFalse(installed._inputs)
            with self.assertRaisesRegex(RuntimeError, "did not execute"):
                installed.finalize()
        finally:
            installed.remove()
        self.assertNotIn("attend", processor.__dict__)

    def test_disabled_identity_and_wrong_step_are_explicit(self):
        installed = self.install(enabled=False)
        self.assertEqual(installed.finalize()["completed_layers"], [])
        installed.remove()
        installed = self.install(record_step=4)
        try:
            with torch.no_grad():
                self.model(*self.args)
            with self.assertRaisesRegex(RuntimeError, "record_step=4"):
                installed.finalize()
        finally:
            installed.remove()


if __name__ == "__main__":
    unittest.main()
