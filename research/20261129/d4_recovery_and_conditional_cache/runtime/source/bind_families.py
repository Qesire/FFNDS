"""Bind the new family suite to the original source catalog and verified D4 media."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(stage, prior):
    reference = read(stage / "suite/RUNTIME_BINDINGS.json")
    binding = reference["archive_bindings"]
    assert digest(prior / "runs.json") == binding["generation_run_sha256"]
    assert digest(prior / "cohort/cohort.json") == binding["private_cohort_sha256"]
    assert digest(prior / "FROZEN_METHOD_BINDING.json") == binding["method_binding_sha256"]
    from eval_anchor10 import decode
    previous = read(prior / "metric_binding.json")
    assert previous["metric_scope_sha256"] == binding["metric_scope_sha256"]
    old_videos = {x["source"]: x["videos"]["centered"] for x in previous["records"]}
    cohort = {x["source_id"]: x for x in read(prior / "cohort/cohort.json")["sources"]}
    verified, inputs = [], []
    for source in reference["sources"]:
        sid = source["source_id"]
        row = cohort[sid]
        assert all(row[k] == source[k] for k in ("image_sha256", "prompt_sha256", "source_cluster_id", "seed"))
        assert digest(Path(row["image_path"])) == row["image_sha256"]
        assert hashlib.sha256(row["prompt"].encode()).hexdigest() == row["prompt_sha256"]
        old = old_videos[sid]
        pinned, = (v for v in source["reference_videos"] if v["arm"] == "centered")
        assert old["sha256"] == pinned["mp4_sha256"] and old["rgb_sha256"] == pinned["decoded_rgb24_sha256"]
        decode(old, (832, 464, 81, 16))
        inputs.append(row)
        verified.append(dict(source_id=sid, archived_generation_job=binding["generation_job"],
                             mp4_sha256=old["sha256"], decoded_rgb24_sha256=old["rgb_sha256"]))
    assert [x["source_id"] for x in inputs] == reference["source_order"]
    write(stage / "DEV_INPUTS.json", dict(sources=inputs))
    write(stage / "D0_ARCHIVE_VERIFIED.json", dict(status="PASS", family_id="d4_frozen_reference",
          videos=verified, fresh_requests=0, method_sha256=binding["method_binding_sha256"]))


if __name__ == "__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
