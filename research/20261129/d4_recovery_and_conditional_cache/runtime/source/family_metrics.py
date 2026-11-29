"""Build the sealed, model-specific VBench request and per-source video/latent metrics."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np
from safetensors.numpy import load_file

import eval_anchor10


GEOMETRY = (832, 464, 81, 16)
ARMS = {
    "d4": ("d4_frozen_reference", "d4_c64_sidecar", "d4_c64_decoded", "d4_c128i8_sidecar", "d4_c128i8_decoded"),
    "n40": ("n40_dense", "n40_flow_hold_s18", "n40_flow_vgen_s18", "n40_flow_scalar_s18", "n40_flow_ms_r2_s18"),
}


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_receipt(root):
    for line in (root / "OUTPUT.sha256").read_text().splitlines():
        expected, path = line.split(maxsplit=1)
        resolved = (root / path).resolve()
        assert resolved.is_relative_to(root) and digest(resolved) == expected
    result = read(root / "RESULT.json")
    assert result["status"] == "complete"
    return result


def from_record(path, record):
    assert digest(path) == record["mp4_sha256"]
    return dict(path=str(path), sha256=record["mp4_sha256"], rgb_sha256=record["decoded_rgb24_sha256"])


def tensor(path, key):
    if key == "latents":
        return load_file(str(path))[key][-1].astype(np.float64)
    import torch
    from safetensors.torch import load_file as torch_load
    return torch_load(str(path), device="cpu")[key].double().numpy()


def prepare(args):
    base, *candidates = ARMS[args.namespace]
    arms = (base, *candidates)
    prior = read(args.previous)
    cohort = args.core / "suite/protocol/COHORT.json"
    order = read(args.core / "suite/RUNTIME_BINDINGS.json")["source_order"]
    rows = {r["source"]: dict(r, videos={}) for r in prior["records"] if r["source"] in order}
    old_videos = {r["source"]: r["videos"]["centered"] for r in prior["records"] if r["source"] in order}
    results = {arm: {} for arm in arms}
    codes = {}
    for arm in arms:
        if args.namespace == "d4" and arm == base:
            for source in order:
                rows[source]["videos"][arm] = old_videos[source]
            continue
        root = args.core / arm if arm == base else args.stage / arm
        result = checked_receipt(root)
        assert result["family_id"] == arm
        records = result["clips" if args.namespace == "d4" else "sources"]
        assert set(records) == set(order)
        for source in order:
            filename = source + ".mp4"
            if args.namespace == "d4":
                video = from_record(root / "runtime/output/quality" / filename, records[source]["record"]["video"])
                codes[arm, source] = records[source]["code_sha256"]
            else:
                video = from_record(root / filename, records[source]["video"])
            rows[source]["videos"][arm] = video
    for source in order:
        if args.namespace == "d4":
            for codec in ("c64", "c128i8"):
                assert codes[f"d4_{codec}_sidecar", source] == codes[f"d4_{codec}_decoded", source]
        videos = rows[source]["videos"]
        reference = eval_anchor10.decode(videos[base], GEOMETRY)
        if args.namespace == "n40":
            reference_trace = args.core / base / (source + ".safetensors")
            old_latent = tensor(reference_trace, "latents")
        else:
            old_latent = tensor(args.d4_reference_latents / (source + ".final.safetensors"), "latent")
        for arm in arms:
            clip = reference if arm == base else eval_anchor10.decode(videos[arm], GEOMETRY)
            p = eval_anchor10.pixel_distance(clip, reference)
            where = args.stage / arm
            if arm == base:
                value = old_latent
            elif args.namespace == "n40":
                candidate_path = where / (source + ".safetensors")
                prior_trace = load_file(str(reference_trace))["latents"][:5]
                new_trace = load_file(str(candidate_path))["latents"][:5]
                assert np.array_equal(prior_trace, new_trace), "S18 first four native steps changed"
                value = tensor(candidate_path, "latents")
            else:
                value = tensor(where / (source + ".final.safetensors"), "latent")
            results[arm][source] = dict(rgb_rmse_0to1=p["mse"]**0.5/255,
                temporal_delta_rgb_mae_0to1=p["temporal_delta_mae"]/255,
                mean_adjacent_rgb_mae_0to1=fmean(float(np.abs(np.subtract(x,y,dtype=np.int16)).mean())
                                                 for x,y in zip(clip[1:],clip[:-1]))/255,
                final_latent_relative_l2=float(np.linalg.norm(value-old_latent)/np.linalg.norm(old_latent)))
    args.out.mkdir(parents=True, exist_ok=True)
    eval_anchor10.save(args.out / "VIDEO_AND_LATENT.json", results)
    eval_anchor10.save(args.out / "METRIC_BINDING.json", dict(arms=arms, sources=order, records=[rows[s] for s in order],
        geometry=GEOMETRY, cohort=str(cohort), cohort_sha256=digest(cohort),
        metric_scope=prior["metric_scope"], metric_scope_sha256=prior["metric_scope_sha256"],
        evaluator_sha256=digest(Path(eval_anchor10.__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namespace", choices=tuple(ARMS))
    for key in ("core", "stage", "previous", "out", "d4-reference-latents"):
        parser.add_argument("--" + key, type=lambda s: Path(s).resolve())
    prepare(parser.parse_args())
