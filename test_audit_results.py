"""Regression tests for the committed benchmark-result audit."""
from pathlib import Path
import json
import unittest

from audit_results import audit_arc, audit_santa

ROOT = Path(__file__).resolve().parent


def read_artifacts(folder, name):
    out = ROOT / folder / "results"
    return (out / name).read_text(), json.loads((out / "summary.json").read_text())


class ArtifactAuditTest(unittest.TestCase):
    def setUp(self):
        self.arc, self.arc_summary = read_artifacts("arc_2024", "tasks.csv")
        self.santa, self.santa_summary = read_artifacts("santa_2025", "metrics.csv")

    def test_published_results_reconcile(self):
        a = audit_arc(self.arc, self.arc_summary)
        s = audit_santa(self.santa, self.santa_summary)
        self.assertEqual(a["query_grids"], 419)
        self.assertEqual(a["extended_top2"], 4)
        self.assertEqual(a["fallback_tasks"]["extended"], 395)
        self.assertEqual(s["trees"], 20100)
        self.assertEqual(s["improved_groups"], 200)
        self.assertAlmostEqual(s["aggregate_improvement_pct"], 45.976)

    def test_duplicate_arc_task_is_rejected(self):
        rows = self.arc.splitlines()
        rows[2] = rows[1]
        with self.assertRaisesRegex(ValueError, "Duplicate ARC task"):
            audit_arc("\n".join(rows), self.arc_summary)

    def test_arc_summary_mismatch_is_rejected(self):
        bad = {**self.arc_summary, "extended_top2": 5}
        with self.assertRaisesRegex(ValueError, "summary mismatch"):
            audit_arc(self.arc, bad)

    def test_santa_score_mismatch_is_rejected(self):
        rows = self.santa.splitlines()
        first = rows[1].split(",")
        first[-1] = "0.5"
        rows[1] = ",".join(first)
        with self.assertRaisesRegex(ValueError, "Score does not match"):
            audit_santa("\n".join(rows), self.santa_summary)

    def test_santa_missing_group_is_rejected(self):
        rows = self.santa.splitlines()
        with self.assertRaisesRegex(ValueError, "Santa groups"):
            audit_santa("\n".join(rows[:-1]), self.santa_summary)


if __name__ == "__main__":
    unittest.main()
