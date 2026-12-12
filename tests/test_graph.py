"""Keep the diagrams, annotations and paired motion results in sync."""
import json
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/method"


class GraphTests(unittest.TestCase):
    def test_node_annotations(self):
        graph = (DOCS / "COMPUTATION_GRAPH.md").read_text(encoding="utf8")
        names = re.findall(r"\]\(([a-z]+)\.svg\)", graph)
        self.assertEqual(names, ["schedule", "ffn", "attention", "evidence"])
        nodes = []
        for name in names:
            svg = ET.parse(DOCS / (name + ".svg"))
            ids = {el.get("id") for el in svg.iter() if el.get("id")}
            for item in svg.iter():
                if "marker-end" in item.attrib:
                    self.assertIn(item.get("marker-end")[5:-1], ids)
                if "data-node" in item.attrib:
                    self.assertEqual(item.get("id"), item.get("data-node"))
                    nodes.append(item.get("id"))
        self.assertEqual(len(set(nodes)), 28)
        self.assertEqual(nodes, re.findall(r"^### ([A-Z]\d+)\s", graph, re.M))
        anchors = set(re.findall(r'<a id="([^"]+)">', graph))
        self.assertTrue({n.lower() for n in nodes} <= anchors)
        for document in ROOT.rglob("*.md"):
            prefix = "" if document == DOCS / "COMPUTATION_GRAPH.md" else r"COMPUTATION_GRAPH\.md"
            for anchor in re.findall(prefix + r"#([a-z0-9]+)\)", document.read_text(encoding="utf8")):
                self.assertIn(anchor, anchors, document)

    def test_matched_controls(self):
        stats = json.loads((ROOT / "evidence/motion.json").read_bytes())
        diagram = ET.parse(DOCS / "evidence.svg")
        for code, name in (("E2", "wide8192"), ("E3", "attention_only"), ("E4", "M00"), ("E5", "J11")):
            group = diagram.find(f".//*[@id='{code}']")
            labels = [v.strip().replace("−", "-") for v in group.itertext()]
            row = stats[name]
            for key in ("motion_pct_dense", "curve_error_pct"):
                self.assertIn(f"{row[key]:.2f}%", labels)
            self.assertIn(f"{row['imaging_delta']:.3f}", labels)

        # All three scores have already been differenced against the same D4.
        for key in ("aesthetic_delta", "imaging_delta"):
            predicted = stats["M00"][key] - stats["wide8192"][key] - stats["attention_only"][key]
            self.assertAlmostEqual(predicted, stats["interaction"][key], delta=2e-6)
        interaction = "".join(diagram.find(".//*[@id='E6']").itertext())
        self.assertIn(f"{stats['interaction']['imaging_delta']:+.3f}", interaction)


if __name__ == "__main__":
    unittest.main()
