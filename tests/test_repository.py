"""Check that the compact checkout can be read without the former tree."""
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class RepositoryTests(unittest.TestCase):
    def test_handoff(self):
        data = json.loads((ROOT / "research/CURRENT_HANDOFF.json").read_bytes())
        self.assertEqual([data[k]["method"] for k in ("baseline", "joint")], ["wide8192", "J11"])
        for obj in (data, data["baseline"], data["joint"]):
            for field in obj.values():
                if isinstance(field, str) and field.endswith((".md", ".py", ".json")):
                    self.assertTrue((ROOT / field).is_file(), field)

    def test_local_links(self):
        for path in ROOT.rglob("*.md"):
            for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf8")):
                if not link.startswith(("https://", "#")):
                    target = (path.parent / link.split("#")[0]).resolve()
                    self.assertTrue(ROOT in target.parents and target.exists(), (path, link))

    def test_motion_summary(self):
        stats = json.loads((ROOT / "evidence/motion.json").read_bytes())
        self.assertEqual(stats["sources"], 50)
        self.assertEqual([stats[k]["joint_pass"] for k in ("wide8192", "J11")], [9, 6])
        quality = json.loads((ROOT / "evidence/j11.json").read_bytes())["summary"]["quality"]
        for key in ("aesthetic", "imaging"):
            metric = quality[key + "_quality"]["J11/D4"]
            self.assertAlmostEqual(stats["J11"][key + "_delta"], metric["delta_percentage_points"], places=5)
