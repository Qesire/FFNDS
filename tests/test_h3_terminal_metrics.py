"""One-window ranking, normalized decisions and action-label separation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.h3_author_compare.terminal_protocol import plan
from tools.h3_author_compare.terminal_summary import aggregate, vector_diagnostic


class VectorDiagnosticTests(unittest.TestCase):
    def test_better_than_controls_can_still_lose_to_zero(self):
        def row(a, b, c):
            return dict(
                methods={
                    k: dict(vector_rel_l2=dict(audio=x))
                    for k, x in zip(("add", "action", "reader"), (a, b, c), strict=True)
                }
            )

        panels = [
            row(2, 1.5, 1.2),
            row(0.8, 0.8, 0.8),
            row(2, 3, 1),
            row(None, None, None),
        ]
        result = vector_diagnostic(panels, "audio")
        self.assertEqual(result["measured"], 3)
        self.assertEqual(result["below_zero_prediction"], 1)
        self.assertEqual(result["below_both_models"], 2)


try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from tools.h3_author_compare.terminal_metrics import analyze, budget_gate


@unittest.skipIf(torch is None, "requires torch")
class TerminalMetricTests(unittest.TestCase):
    def test_predicted_budget_can_fail_without_changing_the_choice(self):
        truth = dict(audio=[0, 0.001, 0.008], video=[0, 0.0003, 0.0001])
        estimate = dict(audio=[0, 0.01, -0.1], video=[0, 0.0003, 0.00001])
        result = budget_gate(dict(oracle=truth, net_reader=estimate), [1, 2])
        self.assertFalse(result["tight"]["oracle"]["selected"])
        self.assertEqual(result["middle"]["oracle"]["index"], 1)
        self.assertEqual(result["middle"]["net_reader"]["index"], 2)
        self.assertFalse(result["middle"]["net_reader"]["valid"])

    def fixture(self, mode="repair"):
        actions, fit, test = plan(mode)
        n = len(actions)
        teacher = dict(audio=torch.ones(1, 1), video=torch.full((1, 1), 10.0))
        velocity = dict(
            audio=torch.full((n, 1, 1), 4.0), video=torch.full((n, 1, 1), 30.0)
        )
        for r in teacher:
            velocity[r][fit] = teacher[
                r
            ]  # A perfect fitted action is never selectable.
            velocity[r][0] = teacher[r]
        if mode == "repair":
            velocity["audio"][0] += 2
            velocity["video"][0] += 10
        velocity["audio"][test[0]] = 1
        velocity["video"][test[1]] = 10
        velocity["audio"][test[2]] = 2
        velocity["video"][test[2]] = 15
        local = dict(audio=torch.full((n,), 4.0), video=torch.full((n,), 4.0))
        for r in teacher:
            local[r][0] = 2
            local[r][test[2]] = 1.5
        local["audio"][test[0]] = 0
        local["video"][test[0]] = 2.5
        g = torch.Generator().manual_seed(210)
        reader = torch.randn(n, 3, 4, generator=g).bfloat16()
        return dict(
            actions=actions,
            fit_ids=fit,
            test_ids=test,
            reader=reader,
            velocity=velocity,
            teacher=teacher,
            local=local,
            mode=mode,
        )

    def test_common_action_and_separate_gates(self):
        panel = self.fixture()
        tests = panel["test_ids"]
        out = analyze(**panel)
        json.dumps(out, allow_nan=False)
        self.assertEqual(out["true_both_count"], 1)
        self.assertEqual(out["reference_loss"], {"audio": 4, "video": 1, "mean": 2.5})
        oracle, chosen = (out["methods"][k] for k in ("oracle", "local"))
        # A raw SSE ranking would pick tests[1] because video has higher scale.
        self.assertEqual(oracle["index"], tests[2])
        self.assertEqual(oracle["loss"]["mean"], 0.625)
        self.assertEqual(chosen["index"], tests[0])
        self.assertEqual(chosen["rank"], 2)
        self.assertEqual(chosen["gain"], {"audio": 4, "video": -3, "mean": 0.5})
        self.assertAlmostEqual(chosen["range_regret"], (2 - 0.625) / (6.5 - 0.625))
        self.assertFalse(chosen["both"])
        self.assertEqual(chosen["guarded"]["index"], tests[0])
        self.assertEqual(chosen["role_guarded"]["index"], tests[2])
        self.assertTrue(chosen["role_guarded"]["both"])
        for r in panel["local"]:
            panel["local"][r][tests] = 2
        tie = analyze(**panel)["methods"]["local"]
        self.assertEqual(tie["index"], tests[0])
        self.assertIsNone(tie["rho"])
        self.assertEqual(tie["guarded"]["index"], 0)
        self.assertEqual(tie["role_guarded"]["index"], 0)

    def test_mass_is_in_panel_and_zero_is_not_selectable(self):
        panel = self.fixture("preserve")
        tests = panel["test_ids"]
        out = analyze(**panel)
        mass = out["methods"]["mass"]
        self.assertEqual(mass["index"], tests[0])
        self.assertIsNone(mass["rho"])
        self.assertEqual(mass["gain"]["mean"], 0)
        self.assertIsNone(mass["gain_rel"]["audio"])
        for model in out["methods"].values():
            self.assertIn(model["index"], tests)
            self.assertIsNone(model["guarded"])
        json.dumps(out, allow_nan=False)
        with self.assertRaises(ValueError):
            analyze(**{**panel, "mode": "repair", "test_ids": tests[:-1]})
        panel["velocity"]["audio"][0] += 1
        with self.assertRaises(ValueError):
            analyze(**panel)

    def test_adjoint_uses_loss_increase_and_single_order(self):
        panel = self.fixture()
        signals = {}
        for role, v in panel["velocity"].items():
            v[1:13, 0, 0] = panel["teacher"][role] + torch.arange(1, 13) / 4
            raw = (v.double() - panel["teacher"][role]).square().flatten(1).sum(-1)
            signals[role] = (raw[1:13] - raw[0]).tolist()
        out = analyze(**panel, adjoint=dict(linear_change=signals))
        self.assertIn("adjoint", out["methods"])
        for item in out["adjoint_singles"].values():
            self.assertAlmostEqual(item["rho"], 1)
            self.assertAlmostEqual(item["rel_l2"], 0)
            self.assertEqual(item["sign_opposed"], 0)
            self.assertEqual(item["sign_agree"] + item["sign_ties"], 12)
        signals["audio"].pop()
        with self.assertRaises(ValueError):
            analyze(**panel, adjoint=dict(linear_change=signals))

    def test_export_uses_six_disjoint_panels_and_recomputes_pair_costs(self):
        record = dict(
            gpu="fixture",
            torch="test",
            step=5,
            peak_gb=1,
            local_s=dict(repair=1, preserve=2),
            dense_suffix_s=1,
            m5_suffix_s=2,
            budget=dict(
                groups=[dict(saved_tiles=1)] * 4,
                base=dict(tiles=10, pairs=100),
                remaining=dict(tiles=6, pairs=60),
                saved=dict(tiles=4, pairs=40),
                fraction=dict(tiles=0.4, pairs=0.4),
                menu_ms=15,
            ),
            adjoint=dict(
                expected_exact=True,
                elapsed_s=2,
                peak_allocated_bytes=3,
                peak_extra_bytes=2,
                dense_recompute_max_rel_l2=0,
                dense_recompute_changed=0,
            ),
            timing=dict(ms={"m5": [3] * 12}, median_ms={"m5": 3}, paired={}),
            scores={},
        )
        for mode in ("repair", "preserve"):
            data = self.fixture(mode)
            record["scores"][mode] = {}
            for suffix in ("dense", "m5"):
                adj = None
                if mode == "repair" and suffix == "dense":
                    adj = dict(
                        linear_change=dict(audio=list(range(12)), video=list(range(12)))
                    )
                panel = analyze(**data, adjoint=adj)
                if mode == "preserve":
                    for method in panel["methods"].values():
                        method["saved_ms"] = 1
                    for i in data["test_ids"]:
                        code = "".join(map(str, data["actions"][i]))
                        record["timing"]["ms"][code] = [2] * 12
                        record["timing"]["paired"][code] = dict(
                            saved_ms=1, after_menu_ms={"22": 7}
                        )
                record["scores"][mode][suffix] = panel
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for case in ("image_audio", "dancer_audio"):
                for seed, layer in ((0, 24), (0, 36), (1, 36)):
                    name = f"{case}-{seed}-{layer}"
                    record.update(
                        case=case,
                        seed=seed,
                        layer=layer,
                        source_sha=name,
                        digest=name,
                        route_sha=f"{case}-{seed}",
                    )
                    record["adjoint"]["dense_blocks"] = 48 - layer
                    path = root / (name + ".json")
                    path.write_text(json.dumps(record), encoding="utf8")
            out = aggregate(root, root)
            effect = out["descriptive_m5"]["preserve"]
            self.assertEqual(effect["gate"]["tight"]["total_tiles"], 60)
            self.assertEqual(
                effect["methods"]["mass"]["pooled_loss_reduction"]["mean"], 0
            )
            self.assertEqual(
                effect["methods"]["reader"]["after_menu_22_ms"]["median"], 7
            )
            self.assertEqual(out["original"]["repair"]["dense"]["joint_tests"], 64)
            self.assertEqual(
                out["fresh"]["preserve"]["m5"]["methods"]["reader"]["net_22_ms"], [7, 7]
            )
            for k in (
                "digest",
                "route_sha",
                "source_sha",
                "image_audio",
                "dancer_audio",
                "index",
            ):
                self.assertNotIn(k, json.dumps(out, allow_nan=False))
            record["timing"]["ms"]["1111"] = [1] * 12
            path.write_text(json.dumps(record), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "median"):
                aggregate(root, root)

    def test_no_held_label_selection_and_exact_vector_error(self):
        panel = self.fixture()
        a = analyze(**panel)["methods"]
        tests = panel["test_ids"]
        # Every isolated audio displacement is +1 here.
        counts = torch.tensor(
            [sum(k != 0 for k in panel["actions"][i]) for i in tests]
        ).double()
        v = panel["velocity"]["audio"].flatten()
        d = v[tests].double() - v[0]
        expected = ((counts - d).norm() / d.norm()).item()
        self.assertAlmostEqual(a["add"]["vector_rel_l2"]["audio"], expected)
        for role in panel["velocity"]:
            panel["velocity"][role][tests] = 100
        b = analyze(**panel)["methods"]
        self.assertNotEqual(a["oracle"]["index"], b["oracle"]["index"])
        for key in (
            "add",
            "reader",
            "action",
            "net_add",
            "net_reader",
            "net_action",
            "local",
        ):
            self.assertEqual(a[key]["index"], b[key]["index"])
            self.assertEqual(a[key]["guarded"]["index"], b[key]["guarded"]["index"])
            self.assertEqual(
                a[key]["role_guarded"]["index"], b[key]["role_guarded"]["index"]
            )
            self.assertIsNone(b[key]["range_regret"])
        json.dumps(b, allow_nan=False)
