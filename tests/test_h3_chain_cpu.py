"""Signed CPU diagnostics for archived H3 preservation panels."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare import chain_cpu as c


@unittest.skipIf(torch is None, "requires torch")
class ChainCPU(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_split_order_and_energy_weights(self):
        reader = torch.ones(37, 3, 2, 8, 2)
        reader[:, 1, 0] *= 2
        reader[21, 0, 0] *= 2
        reader[22, 1, 1] *= 4
        reader[23, 2, 0] *= 4
        # Unused fit rows cannot affect readout decisions.
        reader[13:21] = float("nan")
        local = {r: torch.arange(37) for r in c.ROLES}
        scores = c.readouts(reader.flatten(1, 3), local)
        self.assertEqual(float(scores["r8"]["audio"][0]), 1.0)
        self.assertEqual(float(scores["r8"]["video"][0]), 0.0)
        self.assertEqual(float(scores["r16"]["audio"][0]), 1 / 5)
        self.assertEqual(float(scores["r16"]["video"][1]), 9 / 2)
        self.assertEqual(float(scores["r24"]["audio"][2]), 9 / 6)
        self.assertEqual(float(scores["full"]["mean"][0]), 21)
        with self.assertRaises(ValueError):
            c.readouts(reader.flatten(1, 3)[:, :40], local)

    def test_signed_composition(self):
        t = torch.zeros(37, 3)
        for index, action in enumerate(c.ACTIONS):
            t[index] = torch.tensor([sum(action), action[0], -action[1]])
        t[13:21] = float("nan")
        t[21:] *= -2
        loss, stats = c.composition(torch.ones(3), t)
        self.assertEqual(float(loss[0]), (16 + 1 + 1) * 4 / 3)
        self.assertEqual(stats["cos"], -1.0)
        self.assertEqual(stats["amplitude_ratio"], 0.5)
        self.assertEqual(stats["relative_l2"], 1.5)
        self.assertEqual(stats["median"]["alpha"], -2.0)
        self.assertEqual(stats["beats_zero"], 0)
        _, silent = c.composition(torch.ones(3), torch.zeros_like(t))
        self.assertIsNone(silent["cos"])
        self.assertEqual(silent["nonzero"], 0)
        t[0, 1] = 1
        with self.assertRaises(ValueError):
            c.composition(torch.ones(3), t)

    def test_minimax_and_mass(self):
        audio = torch.tensor([0.0, 6.0] + [10.0] * 14)
        video = torch.tensor([9.0, 6.0] + [10.0] * 14)
        scores = c._objectives(audio, video)
        truth = c._objectives(audio + 2, video + 1)
        self.assertEqual(c.decision(None, truth, "mean")["index"], 21)
        self.assertEqual(c.decision(scores, truth, "mean")["index"], 21)
        chosen = c.decision(scores, truth, "max")
        self.assertEqual(chosen["index"], 22)
        self.assertFalse(chosen["both"])
        self.assertEqual(chosen["rho_role"], {"audio": 1.0, "video": 1.0})

    def test_mmap_full_contract(self):
        d = torch.arange(37).float().view(-1, 1)
        vel = {r: dict(base=torch.ones(1), delta=d) for r in c.ROLES}
        panel = dict(
            actions=c.ACTIONS, fit=c.FIT, test=c.HOLD, dense=vel, m5=vel,
            local={r: d.flatten() for r in c.ROLES},
            reader=torch.ones(37, 48, 1).expand(37, 48, 5376),
        )
        budget = dict(groups=[{}] * 4, saved=dict(tiles=1, pairs=2),
                      base=dict(tiles=3, pairs=6), remaining=dict(tiles=2, pairs=4))
        data = dict(preserve=panel, step=5, seed=0, layer=24, case="fixture", budget=budget)
        with TemporaryDirectory() as root:
            torch.save(data, Path(root) / "fixture-0-24.pt")
            result = c.collect([Path(root)])
            json.dumps(result, allow_nan=False)
            window, = result["windows"]
            for k in ("m5", "dense"):
                self.assertEqual(window[k]["methods"]["r8_mean"]["index"], 21)
                self.assertEqual(window[k]["methods"]["r24_max"]["loss"]["audio"], 441)
                self.assertNotIn("reader", window[k])
        panel["test"] = c.HOLD[::-1]
        with self.assertRaises(ValueError):
            c.evaluate(data)
