"""Small end-to-end test for the deferred next-mask hook, not H3 quality evidence."""
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_h3_author_calibrator as fixture
torch = fixture.torch

if torch is not None:
    from tools.h3_author_compare import joint_runtime as runtime
    from tools.h3_author_compare import calibrator as cal

    class Layout:
        num_blocks = 16

        def __init__(self):
            self.block_id = torch.arange(16).repeat_interleave(2)
            self.block_source = torch.tensor([5]*4+[3]*8+[6]*4)
            self.protected = self.block_source == 5

        def source_mask(self, *names):
            return torch.isin(self.block_source, torch.tensor([dict(tgt_vid=6, tgt_aud=5)[s] for s in names]))

        def block_sizes(self):
            return torch.bincount(self.block_id)

    def run_cpu(q, k, v, layout, masks, chunk):
        mask = masks[:, layout.block_id][:, :, layout.block_id]
        logits = (q @ k.transpose(1, 2)) * q.size(-1)**-0.5
        return logits.masked_fill(~mask, -torch.inf).softmax(-1).nan_to_num() @ v


@unittest.skipIf(torch is None, "requires torch")
class IntegrationTest(unittest.TestCase):
    def test_real_hook_lifecycle(self):
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        torch.manual_seed(1024)
        layout = Layout()
        sparse = fixture.FixtureSparse(layout)
        mask = torch.eye(16, dtype=torch.bool).expand(2, -1, -1).clone()
        mask[:, :4, :] = mask[:, :, :4] = True
        mask[:, 4:, 4:7] = True
        mask[:, 4:, 12:14] = True
        sparse.base_mask = mask
        model = fixture.FixtureModel(sparse).eval()
        cfg = cal.CalibrationConfig(layers=(0,), actor_blocks=4, actor_heads=(0, 1),
                                    train_readers_per_modality=1, heldout_readers_per_modality=1,
                                    candidate_swaps=16, modal_kl_slack=10.)
        tracker = types.SimpleNamespace(step=5)
        phase = torch.arange(32, dtype=torch.float32)[:, None].repeat(1, 2) * .11
        args = (torch.randn(1, 32, 8), torch.randn(1, 4), layout.block_source % 3,
                (phase.cos(), phase.sin()))
        args = (*args[:2], args[2][layout.block_id], args[3])
        with TemporaryDirectory() as root, patch.dict(sys.modules, fixture.external_modules()), \
                patch.object(runtime, "_run", run_cpu), torch.inference_mode():
            expected = model(*args)
            sparse.recorded.clear()
            sparse.attention_calls = 0
            installed = cal.install_calibrator(model, tracker, sparse, cfg)
            try:
                runtime.attach(installed, Path(root)/"joint",
                               dict(readers_per_role_split=2, snapshot_windows=[[5,0]]))
                state = torch.get_rng_state()
                actual = model(*args)
                self.assertTrue(torch.equal(expected, actual))
                self.assertTrue(torch.equal(state, torch.get_rng_state()))
                self.assertEqual(sparse.attention_calls, 2)
                result = installed.finalize()["windows"][0]["joint"]
                self.assertEqual(result["status"], "completed")
                self.assertTrue(result["deferred"])
                self.assertEqual(len(result["panel"]["actions"]), 256)
                self.assertLess(result["reader_support_fraction"], 1.)
                self.assertTrue(result["protected_query_equal"])
                self.assertEqual(len(set(result["reader_ids"])), 12)
                self.assertTrue((Path(root)/"joint/s5-l0.pt").is_file())
                from tools.h3_author_compare.joint_analysis import summarize
                summary = summarize(result)
                self.assertGreaterEqual(summary["coordinate_gap"], summary["pair_gap"])
                self.assertEqual(summary["combinations"], 256)
                from tools.h3_author_compare import joint_replay
                def replay_attn(q, k, v, plan):
                    return run_cpu(q, k, v, layout, plan, 8)
                cpu = torch.device("cpu")
                with patch.object(joint_replay, "_run", run_cpu), \
                        patch.object(joint_replay, "sparse_attention", replay_attn), \
                        patch.object(joint_replay, "prepare_plan", lambda ids, m, **kw: m), \
                        patch.object(torch, "device", lambda name: cpu), \
                        patch.object(torch.cuda, "get_device_name", lambda: "fixture"):
                    oracle = joint_replay.verify(Path(root)/"joint/s5-l0",
                                                 *model.transformer_blocks, fixture.rotate)
                    self.assertTrue(oracle["baseline_reproduced"])
                    self.assertEqual(len(oracle["losses"]["train"]), 256)
                    self.assertEqual(oracle["exhaustive"]["train"], min(oracle["losses"]["train"]))
            finally:
                installed.remove()
