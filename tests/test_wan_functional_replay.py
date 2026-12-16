"""Check capture provenance and train/heldout separation in the actual CLI path."""
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "NumPy is required for functional recovery replay")
class ReplayTests(unittest.TestCase):
    def setUp(self):
        from tools.wan_functional_recovery.cli import demo
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "demo"
        demo(self.root)

    def arrays(self, folder):
        with np.load(folder / "arrays.npz", allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def test_demo_is_explicitly_synthetic_and_selects_constructed_target(self):
        for kind in ("profile", "terminal", "history"):
            result = json.loads((self.root / f"result_{kind}.json").read_text())
            self.assertEqual(result["input_declared_origin"], "synthetic")
            self.assertFalse(result["native_runtime_verified"])
            self.assertEqual(result["evidence_level"], "float64_reference_replay")
            self.assertEqual(len(result["input_sha256"]["arrays.npz"]), 64)
        terminal = json.loads((self.root / "result_terminal.json").read_text())["result"]
        self.assertEqual(terminal["selected_alpha"], 0.5)
        self.assertFalse(terminal["selection_uses_heldout"])

    def test_modifying_only_heldout_truth_cannot_change_selected_gain(self):
        from tools.wan_functional_recovery.cli import replay
        folder = self.root / "capture_terminal"
        before = replay(folder)
        arrays = self.arrays(folder)
        arrays["truth"][arrays["heldout_rows"]] += 1000.0
        np.savez(folder / "arrays.npz", **arrays)
        after = replay(folder)
        self.assertEqual(before["result"]["selected_gain"], after["result"]["selected_gain"])
        self.assertNotEqual(before["result"]["heldout_mean_velocity_sse"],
                            after["result"]["heldout_mean_velocity_sse"])
        self.assertNotEqual(before["input_sha256"]["arrays.npz"],
                            after["input_sha256"]["arrays.npz"])

    def test_probe_overlap_is_rejected(self):
        from tools.wan_functional_recovery.cli import replay
        folder = self.root / "capture_terminal"
        arrays = self.arrays(folder)
        arrays["logical_token_ids"][0] = arrays["probe_ids"][0]
        np.savez(folder / "arrays.npz", **arrays)
        with self.assertRaisesRegex(ValueError, "original P"):
            replay(folder)

    def test_fp32_capture_gains_are_promoted_before_line_arithmetic(self):
        from tools.wan_functional_recovery.cli import replay
        folder = self.root / "capture_terminal"
        a = self.arrays(folder)
        a["gain0"] = np.ones(3, dtype=np.float32)
        a["gain_gate"] = np.array([1e8, 2, 3], dtype=np.float32)
        a["q_rows"] *= 1e-8
        a["k_rows"] *= 1e-8
        dg = a["gain_gate"].astype(np.float64) - a["gain0"].astype(np.float64)
        raw = (a["q_rows"] * dg) @ a["basis_emit"] - 0.5 * a["k_rows"] @ np.linalg.solve(
            a["h"], (a["qp"] * dg) @ a["basis_fit"]
        )
        z = a["state0"] + 0.5 * raw * a["outer_gate"]
        centered = z - z.mean(axis=-1, keepdims=True)
        normed = centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-6)
        a["truth"] = (normed * a["head_scale"] + a["head_shift"]) @ a["head_weight"].T + a["head_bias"]
        np.savez(folder / "arrays.npz", **a)
        result = replay(folder)["result"]
        self.assertEqual(result["selected_alpha"], 0.5)
        self.assertEqual(result["selected_gain"][0], 50000000.5)

    def test_train_heldout_overlap_is_rejected(self):
        from tools.wan_functional_recovery.cli import replay
        folder = self.root / "capture_terminal"
        arrays = self.arrays(folder)
        arrays["heldout_rows"][0] = arrays["train_rows"][0]
        np.savez(folder / "arrays.npz", **arrays)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            replay(folder)


if __name__ == "__main__":
    unittest.main()
