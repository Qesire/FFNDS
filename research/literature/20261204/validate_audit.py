"""Validate literature IDs, source-table structure, configuration joins and exports.

This checks document/data integrity. It does not reproduce paper experiments.
Run: python research/literature/20261204/validate_audit.py
"""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text())


def csv_rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def finite(obj):
    if isinstance(obj, float):
        assert math.isfinite(obj), obj
    elif isinstance(obj, dict):
        for value in obj.values():
            finite(value)
    elif isinstance(obj, list):
        for value in obj:
            finite(value)


def main():
    for path in HERE.rglob("*.json"):
        finite(json.loads(path.read_text()))
    coverage = load("COVERAGE.json")
    papers = load("PAPER_AUDIT_INDEX.json")["papers"]
    assert len(papers) == coverage["focal_papers"] == 25
    ids = {p["arxiv_id"] for p in papers}
    assert len(ids) == 25
    assert all(p["authors"] and p["version"].startswith(p["arxiv_id"]) for p in papers)
    for p in papers:
        assert (HERE / p["audit_file"]).is_file()
        assert (HERE / p["metadata_file"]).is_file()

    configs = load("CONFIGURATIONS.json")["configs"]
    config_ids = {c["id"] for c in configs}
    assert len(config_ids) == len(configs) == coverage["configuration_records"]
    rows = csv_rows("RESULT_ROWS.csv")
    assert len(rows) == coverage["normalized_result_rows"] == 552
    assert len({r["result_id"] for r in rows}) == len(rows)
    expected_long = []
    for row in rows:
        assert row["config_id"] in config_ids, row["config_id"]
        assert row["paper_id"] in ids
        assert row["source_url"].startswith("https://")
        values = json.loads(row["values"])
        finite(values)
        json.loads(row["std"])
        json.loads(row["pairing_evidence"])
        ctx = json.loads(row["row_context"])
        if row["paper"] == "InstaGen" and row["method"].startswith("InstaGen") and row["table"] == "1":
            assert "exact_plus_sampled" in ctx and "warmup" in ctx
        expected_long.extend((row["result_id"], key) for key in values)
    long = csv_rows("MEASUREMENTS_LONG.csv")
    assert [(r["result_id"], r["field"]) for r in long] == expected_long
    assert len(long) == coverage["long_format_fields"]

    metrics = csv_rows("METRIC_REGISTRY.csv")
    assert len(metrics) == coverage["paper_metric_definition_records"]
    assert all(m["paper_id"] in ids and m["definition"] and m["direction"] for m in metrics)
    assert len(csv_rows("ATTACHMENT_NUMERIC_CLAIMS.csv")) == 106
    manifest = load("INPUT_MANIFEST.json")
    assert hashlib.sha256((HERE / "ATTACHMENT_SOURCE.md").read_bytes()).hexdigest() == manifest["sha256"]

    sys = load("systems_papers.json")
    system_rows = 0
    for paper in sys["papers"]:
        for table in paper["tables"]:
            assert all(len(row) == len(table["columns"]) for row in table["rows"])
            system_rows += len(table["rows"])
    assert system_rows == coverage["systems_table_rows"] == 141
    raw_count = sum(len(json.loads(p.read_text())["tables"]) for p in (HERE / "raw_tables/trainable").glob("*.json"))
    assert raw_count == coverage["trainable_numeric_table_containers"] == 114
    comp = load("compensation_papers.json")
    comp_rows = 0
    for rel in comp["data_files"].values():
        data = load(rel)
        assert all(r["source_url"] for r in data["measurements"])
        comp_rows += len(data["measurements"])
    assert comp_rows == coverage["compensation_measurement_rows"] == 351

    index = json.loads((HERE.parent / "20261026/PRIMARY_LITERATURE_INDEX.json").read_text())
    records = index["records"]
    # This audit captured135 records; later literature extensions may add records.
    # Preserve the original audited membership rather than freezing future size.
    assert coverage["master_index_records"] == 135
    audited_ids = {f"L{i:02d}" for i in range(1, 136)}
    assert len(audited_ids) == 135
    assert audited_ids <= {r["id"] for r in records}
    assert len({r["id"] for r in records}) == len(records)
    registered = {r["id"]: r for r in records}
    for p in papers:
        assert registered[p["literature_id"]]["arxiv_id"] == p["arxiv_id"]
    for old in load("INDEX_RECORDS_BEFORE_AUDIT.json")["records"]:
        assert old["id"] in registered
    bibkeys = re.findall(r"^@\w+\{([^,]+),", (HERE / "references.bib").read_text(), re.M)
    assert len(bibkeys) == len(set(bibkeys)) == coverage["bibtex_entries"] == 31

    # All relative Markdown links in the new audit package must resolve. HTTP
    # availability is a source-reading concern, not a local integrity assertion.
    for path in HERE.glob("*.md"):
        if path.name == "ATTACHMENT_SOURCE.md":
            continue
        for dest in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if dest.startswith(("http:", "https:", "#", "mailto:")):
                continue
            dest = dest.split("#")[0]
            assert (path.parent / dest).exists(), (path.name, dest)
    print(json.dumps({"status": "PASS", "focal_papers": 25,
        "supporting_bib_entries": 6, "master_index_records_at_audit": 135,
        "current_master_index_records": len(records),
        "result_rows": len(rows), "long_fields": len(long),
        "configurations": len(configs), "metric_definition_records": len(metrics),
        "gpu_experiments_reproduced": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
