"""Validate graph, paper, source and metric joins; no scientific or GPU validation."""
from pathlib import Path
import csv
import json
import math
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def load(name):
    return json.loads((HERE / name).read_text())


def finite(value):
    if isinstance(value, float):
        assert math.isfinite(value)
    elif isinstance(value, dict):
        for item in value.values():
            finite(item)
    elif isinstance(value, list):
        for item in value:
            finite(item)


def main():
    for path in HERE.glob("*.json"):
        finite(json.loads(path.read_text()))
    graph = load("GRAPH.json")
    index = json.loads((ROOT / "research/literature/20261026/PRIMARY_LITERATURE_INDEX.json").read_text())
    papers = {p["id"] for p in index["records"]}
    nodes = {n["id"] for n in graph["nodes"]}
    assert len(papers) == len(index["records"]) == 140
    assert len(nodes) == len(graph["nodes"])
    assert {p["literature_id"] for p in graph["paper_links"]} == papers
    assert len(graph["paper_links"]) == len(papers)
    for paper in graph["paper_links"]:
        assert paper["nodes"] and set(paper["nodes"]) <= nodes
        for detail in paper["detail_records"]:
            assert (HERE / detail["file"]).is_file()
    for edge in graph["computational_and_state_edges"]:
        assert edge["from"] in nodes and edge["to"] in nodes
        assert edge["type"]
    known = papers | nodes
    relations = load("LINEAGE_RELATIONS.json")["edges"]
    assert len({e["id"] for e in relations}) == len(relations)
    for edge in relations:
        assert edge["from"] in known and edge["to"] in known
        assert (HERE / edge["evidence_file"]).is_file()
        assert edge["historical_influence_asserted"] == (edge["type"] in {"AUTHOR_EXTENSION", "AUTHOR_INTEGRATION"})
    with (HERE / "PAPER_GRAPH_MATRIX.csv").open(encoding="utf-8-sig", newline="") as handle:
        matrix = list(csv.DictReader(handle))
    assert len(matrix) == 140 and {r["literature_id"] for r in matrix} == papers
    for row in matrix:
        assert set(row["graph_nodes"].split(";")) <= nodes
        json.loads(row["speed_and_quality_join"])
    metrics = load("METRIC_EXTENSIONS.json")
    result_ids = set()
    for row in metrics["result_rows"]:
        assert row["result_id"] not in result_ids
        result_ids.add(row["result_id"])
        assert "speed" in row and "quality" in row
        assert row["literature_id"] is None or row["literature_id"] in papers
        assert row["source"] and row["locator"]
    source_ids = {s["id"] for s in load("SOURCE_LEDGER.json")["new_sources"]} | {"MAGCACHE"}
    assert all(r["source"] in source_ids for r in metrics["result_rows"])
    for item in metrics["metric_definitions"]:
        assert item["source"] in source_ids
        assert item["name"] and item["direction"] and item["definition"]
    with (HERE.parent / "RESULT_ROWS.csv").open(encoding="utf-8-sig", newline="") as handle:
        original_rows = {r["result_id"]: r for r in csv.DictReader(handle)}
    checked_result_joins = 0
    for method in load("attention_lineage.json")["methods"]:
        for result_id in method["results_reference"].get("result_ids", []):
            assert result_id in original_rows
            assert original_rows[result_id]["literature_id"] == method["id"]
            checked_result_joins += 1
    old = json.loads((ROOT / "research/agent_protocol/GRAPH_AGENT_BINDINGS.json").read_text())
    focus = json.loads((ROOT / "research/agent_protocol/PAPER_METHOD_FOCUS_GRAPH.json").read_text())
    old_ids = {n["id"] for n in old["nodes"]} | {n["id"] for n in focus["focus_nodes"]}
    assert {p["id"] for p in focus["paper_links"]} == papers
    assert len(focus["paper_links"]) == len(papers)
    for item in graph["legacy_crosswalk"]:
        assert item["legacy"] in old_ids and item["node"] in nodes
    for path in HERE.glob("*.md"):
        text = path.read_text()
        assert not re.search(r"turn\d+(?:view|search)\d+", text), path
        assert not any(ord(c) < 32 and c not in "\n\t" for c in text), path
        for dest in re.findall(r"\]\(([^)]+)\)", text):
            if dest.startswith(("http:", "https:", "#", "mailto:")):
                continue
            assert (path.parent / dest.split("#")[0]).exists(), (path.name, dest)
    bib = (HERE / "references.bib").read_text()
    keys = re.findall(r"^@\w+\{([^,]+),", bib, re.M)
    assert len(keys) == len(set(keys)) == 6
    report = {"status": "PASS", **load("COVERAGE.json"),
        "existing_result_joins_checked": checked_result_joins,
        "checks": ["unique IDs and all graph endpoints", "master index / focus graph / matrix equality",
            "typed historical dependency vs mechanism relations", "source scope and source IDs",
            "speed and quality both present in each extension row", "existing result-ID joins",
            "legacy graph crosswalk", "new Markdown links and encoding", "bibliography identities"],
        "independent_review": "Attention and FFN specialists reviewed the main derivations; explicit normalization, routing, state and metric conditions added.",
        "scientific_scope": "Static document and data integrity only; no author-result reproduction, GPU run or new video quality evidence."}
    (HERE / "VALIDATION.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
