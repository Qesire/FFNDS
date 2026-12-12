"""Check the public aggregates. Set FFNDS_HISTORY for an additional Git replay."""

import hashlib
import json
import os
from pathlib import Path
from statistics import geometric_mean, mean, median
import subprocess
import unittest


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def read(name):
    return json.loads((EVIDENCE / f"{name}.json").read_bytes())


class EvidenceTests(unittest.TestCase):
    def test_wide8192(self):
        data = read("wide8192")["summary"]
        self.assertEqual(data["source_count"] * data["formal_runs_per_arm_per_source"], 6)
        self.assertEqual(data["formal_pairs"], 6)
        self.assertEqual(data["faster_pairs"]["wall"], 6)
        agg = data["aggregate"]
        dense, wide = (agg["arms_s"][a] for a in ("dense", "wide8192"))
        for arm in (dense, wide):
            self.assertAlmostEqual(arm["anchor_steps"] + arm["hit_steps"], arm["ffn_with_post"])
        for key in dense:
            saving = dense[key] - wide[key]
            self.assertAlmostEqual(saving, agg["saved_s"][key])
            self.assertAlmostEqual(100 * saving / dense[key], agg["saved_pct_of_dense"][key])
            self.assertAlmostEqual(dense[key] / wide[key], agg["speedup"][key])
        self.assertAlmostEqual(agg["saved_pct_of_dense"]["wall"], 5.04, places=2)

    def test_j11_timing_and_memory(self):
        data = read("j11")["summary"]
        t = data["timing"]
        self.assertEqual(t["formal_requests"], 3 * t["n_source_clusters"] * t["rounds_per_source"])
        self.assertEqual(t["formal_requests"], 108)
        for intervals in t["by_interval"].values():
            for pair in intervals.values():
                # The geometric mean of paired ratios differs from the ratio of means.
                speed = pair["speedup"]
                self.assertAlmostEqual(1 - 1 / speed, pair["time_saving_fraction"])
                self.assertLessEqual(pair["speedup_ci95"][0], speed)
                self.assertLessEqual(speed, pair["speedup_ci95"][1])
            product = intervals["J11/M00"]["speedup"] * intervals["M00/D4"]["speedup"]
            self.assertAlmostEqual(product, intervals["J11/D4"]["speedup"])
        wall = t["by_interval"]["wall_s"]
        self.assertAlmostEqual(wall["J11/D4"]["speedup"], 1.1743, places=4)
        extra = wall["J11/M00"]["candidate_mean_seconds"] - wall["J11/M00"]["reference_mean_seconds"]
        self.assertAlmostEqual(extra, 0.346, places=3)
        peaks = data["peak1095"]
        saved = peaks["M00"]["peak_allocated_bytes"] - peaks["J11"]["peak_allocated_bytes"]
        self.assertAlmostEqual(saved / 2**30, 11.77, places=2)

    def test_j11_noninferiority(self):
        data = read("j11")["summary"]
        self.assertEqual(data["quality_sources"], 50)
        self.assertEqual(data["outputs"]["original_videos"], 150)
        self.assertEqual(data["outputs"]["human_review"], "NOT_REVIEWED")
        self.assertEqual(len(data["quality"]), 7)
        margin = data["quality_rule"]["margin"]
        self.assertEqual(margin, -0.005)
        for contrast, expected in (("J11/M00", []), ("J11/D4", ["aesthetic_quality", "imaging_quality"])):
            uncertain = []
            for name, row in data["quality"].items():
                result = row[contrast]
                self.assertEqual(result["n"], 50)
                delta = result["candidate_mean"] - result["reference_mean"]
                self.assertAlmostEqual(delta, result["delta"])
                self.assertAlmostEqual(100 * delta, result["delta_percentage_points"])
                low, high = result["ci95"]
                self.assertLessEqual(low, high)
                if low > margin + 1e-12:
                    self.assertEqual(result["noninferiority"], "PASS")
                else:
                    self.assertGreaterEqual(high, margin - 1e-12)
                    self.assertEqual(result["noninferiority"], "INCONCLUSIVE")
                    uncertain.append(name)
            self.assertCountEqual(uncertain, expected)
            self.assertCountEqual(uncertain, data["quality_verdicts"][contrast]["inconclusive_dimensions"])

    if os.environ.get("FFNDS_HISTORY"):
        def test_original_tables(self):
            """Read immutable Git objects locally. No files are restored or downloaded."""
            for name in ("wide8192", "j11"):
                entry = read(name)
                src = entry["source"]
                ref = src["commit"] + ":" + src["path"]
                raw = subprocess.check_output(["git", "-C", os.environ["FFNDS_HISTORY"], "show", ref],
                                              env=dict(os.environ, GIT_NO_LAZY_FETCH="1"))
                self.assertEqual(hashlib.sha256(raw).hexdigest(), src["sha256"])
                table = json.loads(raw)
                if name == "wide8192":
                    pairs = table.pop("pairs")
                    self.assertEqual(len(pairs), table["formal_pairs"])
                    savings = [p["arms_s"]["dense"]["wall"] - p["arms_s"]["wide8192"]["wall"] for p in pairs]
                    self.assertAlmostEqual(median(savings), table["wall_median_saving_s"])
                    for arm, intervals in table["aggregate"]["arms_s"].items():
                        for metric, reported in intervals.items():
                            self.assertAlmostEqual(mean(p["arms_s"][arm][metric] for p in pairs), reported)
                else:
                    table.pop("seals")
                    for group in table["timing"]["by_interval"].values():
                        for record in group.values():
                            rows = record.pop("by_source")
                            self.assertEqual(len(rows), 12)
                            speed = geometric_mean(r["reference_seconds"] / r["candidate_seconds"] for r in rows)
                            self.assertAlmostEqual(speed, record["speedup"])
                            for side in ("candidate", "reference"):
                                seconds = mean(r[side + "_seconds"] for r in rows)
                                self.assertAlmostEqual(seconds, record[side + "_mean_seconds"])
                    for group in table["quality"].values():
                        for record in group.values():
                            for field in ("worst_delta", "best_delta", "p10_delta"):
                                record.pop(field)
                self.assertEqual(table, entry["summary"])


if __name__ == "__main__":
    unittest.main()
