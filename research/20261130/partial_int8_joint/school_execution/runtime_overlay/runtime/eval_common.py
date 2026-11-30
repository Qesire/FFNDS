"""File identities, frozen queues, and per-arm trajectory contracts (CPU only)."""
from __future__ import annotations
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re

from combo_runtime import HERE, ARMS as ALL_ARMS, digest, load_snapshot

ROOT = HERE.parent
TIMING_ARMS = ("D4", "M00", "J11")
SELECTION_PATH = ROOT / "EVALUATION_SELECTION.json"
MAIN_ONLY = SELECTION_PATH.is_file()
ARMS = TIMING_ARMS if MAIN_ONLY else ALL_ARMS
NEW_ARMS = ("J11",) if MAIN_ONLY else ("F10", "A01", "J11")


def selection_sha():
    return digest(SELECTION_PATH) if MAIN_ONLY else None
DIMS = ("subject_consistency", "background_consistency", "aesthetic_quality",
        "motion_smoothness", "imaging_quality", "i2v_subject", "i2v_background")
ALIASES = {"D4": "dense", "M00": "centered"}
GEOMETRY = [832, 464, 81, 16]


def read(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if Path(path).suffix == ".gz" else raw)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".pending")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference_index():
    return read(ROOT / "evidence/REFERENCE_REUSE_INDEX.json")


def validate_cohort(path):
    cohort, frozen = read(path), read(ROOT / "COHORT_BINDING.json")
    people = cohort["sources"]
    require([r["source_id"] for r in people] == [r["source_id"] for r in frozen["sources"]],
            "Use the frozen 50-source cohort in original order")
    for actual, expected in zip(people, frozen["sources"]):
        sid = actual["source_id"]
        require(bool(re.fullmatch(r"[A-Za-z0-9_-]+", sid)), "Unsafe source ID")
        for key in ("source_cluster_id", "image_sha256", "prompt_sha256", "stratum", "category"):
            require(actual[key] == expected[key], sid + ": changed " + key)
        require(hashlib.sha256(actual["prompt"].encode()).hexdigest() == actual["prompt_sha256"],
                sid + ": prompt differs")
        require(actual.get("seed", cohort.get("seed", 42)) == 42, "Expected seed 42")
    for key in ("timing_source_ids", "blind_review_source_ids"):
        require(cohort[key] == frozen[key], "Changed frozen subset: " + key)
    return cohort


def quality_queue(cohort):
    ids = [r["source_id"] for r in cohort["sources"]]
    require("vbi_1095" in ids, "The user-selected source must be in the cohort")
    if MAIN_ONLY:
        yield "vbi_1095", NEW_ARMS
        yield from ((sid, NEW_ARMS) for sid in ids if sid != "vbi_1095")
        return
    yield "vbi_1095", ("J11", "F10", "A01")
    orders = tuple(itertools.permutations(NEW_ARMS))
    for i, sid in enumerate(s for s in ids if s != "vbi_1095"):
        yield sid, orders[i % 6]


def timing_order(index, repeat):
    base = TIMING_ARMS if index % 2 == 0 else (TIMING_ARMS[0], TIMING_ARMS[2], TIMING_ARMS[1])
    shift = (index // 2 + repeat) % 3
    return base[shift:] + base[:shift]


def check_pair(outputs):
    records = {a: w["record"] for a, w in outputs.items()}
    require(len({r["initial"] for r in records.values()}) == 1, "Paired initial latent differs")
    for field in ("flows", "latents"):
        require(all(len(r[field]) == 4 for r in records.values()), "Incomplete four-step trace")
        require(len({r[field][0] for r in records.values()}) == 1, "Native first step differs: " + field)
        if "A01" in records and "M00" in records:
            require(records["A01"][field][:3] == records["M00"][field][:3],
                    "Attention-only candidate changed the first three steps: " + field)
    # F10/J11 change step 1. Their later states are deliberately not equal-trace gated.


def load_previous_run(path):
    raw = Path(path).read_bytes()
    if Path(path).suffix == ".gz":
        raw = gzip.decompress(raw)
    index = reference_index()
    require(hashlib.sha256(raw).hexdigest() == index["generation_run_sha256"],
            "Expected the original complete job-206224 generation run")
    run = json.loads(raw)
    require(run["cohort_sha256"] == index["original_private_cohort_sha256"], "Archived cohort differs")
    return run


def artifact(output_root, sid, wrapped, verify_rgb=False):
    """Resolve original files without changing their bytes or historical receipt."""
    group = Path(wrapped["record"]["group"])
    require(not group.is_absolute() and ".." not in group.parts, "Invalid output group")
    directory = Path(output_root) / group
    receipt, full = directory / (sid + ".json"), directory / (sid + ".full_method.json")
    require(read(full) == wrapped, "Run and full-method sidecar differ: " + str(full))
    rec = wrapped["record"]
    require(read(receipt) == rec, "Original and wrapped receipt differ")
    evaluator = load_snapshot("eval_anchor10")
    identity = dict(source=sid, initial=rec["initial"], first_flow=rec["flows"][0], first_latent=rec["latents"][0])
    value = evaluator.checked_video(identity, directory / (sid + ".mp4"), receipt, digest(receipt),
                                    rec["video"]["mp4_sha256"], rec["video"]["decoded_rgb24_sha256"], GEOMETRY)
    latent = dict(wrapped["final_latent"])
    # A relocated archive keeps the original sidecar bytes; only this new binding resolves paths.
    latent["path"] = str((directory / Path(latent["path"]).name).resolve())
    require(digest(latent["path"]) == latent["sha256"], "Final latent differs")
    require(latent["capture_step"] == 3 and latent["tensor_name"] == "latent", "Unexpected final latent")
    value.update(full_method_receipt=str(full.resolve()), full_method_receipt_sha256=digest(full), final_latent=latent)
    if verify_rgb:
        evaluator.decode(value, GEOMETRY)
    return value


def old_source(previous, output_root, sid, verify_rgb=False):
    row = next(r for r in previous["quality"] if r["source_id"] == sid)
    expected = next(r for r in reference_index()["sources"] if r["source_id"] == sid)
    arms = {new: row["arms"][old] for new, old in ALIASES.items()}
    artifacts = {arm: artifact(output_root, sid, wrapped, verify_rgb) for arm, wrapped in arms.items()}
    for arm, a in artifacts.items():
        frozen = expected["videos"][arm]
        require((a["sha256"], a["rgb_sha256"]) == (frozen["mp4_sha256"], frozen["decoded_rgb24_sha256"]),
                "Reused video differs: " + sid + "/" + arm)
    return dict(source_id=sid, source_cluster_id=row["source_cluster_id"], arms=arms, artifacts=artifacts,
                reused_arms=list(ALIASES), new_arms=[], status="BASELINES_AVAILABLE")
