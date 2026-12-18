"""Aggregate-only fixtures. No access to H3 or any private job directory."""

import json
from pathlib import Path
import unittest

from tools.h3_author_compare.observability_summary import direction_counts, full_panel


class AggregateTests(unittest.TestCase):
    def test_deduplication_does_not_count_zero_or_multiple_labels(self):
        role = {"dense_gain": 1, "velocity_gain": 0.5}
        row = {"audio": role, "video": role}
        x = dict(
            panel=dict(selections=dict(zero=0, one=2, alias=2, two=3)),
            diagnostics=dict(
                selected=dict(
                    one=row, alias=row, two=dict(audio=role, video=dict(dense_gain=1, velocity_gain=-1))
                )
            ),
        )
        self.assertEqual(
            direction_counts([x]),
            dict(nonzero=2, hidden_both=2, velocity_both=1, all_four=1, windows_with_velocity_both=1),
        )

    def test_reject_unpaired_results(self):
        record = dict(exhaustive={}, lazy={}, oracle_sha256="a")
        with self.assertRaisesRegex(ValueError, "mismatched exhaustive"):
            full_panel([record], [{"oracle_sha256": "b"}])

    def test_frozen_summary(self):
        path = (
            Path(__file__).resolve().parents[1] / "research/h3_author_compare/OBSERVABILITY_RESULTS.json"
        )
        report = json.loads(path.read_bytes())
        a, b = report["p1a"], report["p1b"]
        self.assertEqual(report["windows"], 4)
        n = a["actions"] * report["windows"] * 9
        for arm in ("original", "background"):
            self.assertEqual(b[arm]["checked_scores"], n)
        self.assertEqual(report["p1b_exhaustive"]["checked_scores"], n)
        self.assertEqual(a["historical_scores"], n)
        self.assertEqual(a["joint_holdout"] + a["pilots"] + 1, a["actions"])
        counts = a["suffix_counts"]
        self.assertEqual(a["cases"], counts["nonzero"] + report["windows"])
        self.assertLessEqual(counts["all_four"], min(counts["velocity_both"], counts["hidden_both"]))
        self.assertEqual(a["repeat_relative_sse"], 0)
        for field in ("oracle_sha256", "receipt_sha256", "reader_ids", "path_indices", "SLURM_JOB_ID"):
            self.assertNotIn(field, json.dumps(report))
