"""Full-video and final-latent diagnostics for the five-arm matched study.

Uses the unchanged pixel_distance/decode and Farneback implementations.
Runs after generation, outside formal timing; no model inference or quality gate.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARMS = ("D4", "M00", "F10", "A01", "J11")
PRIMARY_ARMS = ("D4", "M00", "J11")
REFERENCES = ("D4", "M00")
GEOMETRY = [832, 464, 81, 16]
DEPENDENCIES = {
    "pixels": (ROOT / "runtime/source/eval_anchor10.py",
               "70de41c15205f3fd58ed150396252b081b556915fc6ec163e0b0335a9b80e4db"),
    "motion": (HERE / "source/ffnds_video_metrics.py",
               "0c6ab066674adb2a04097978ced52abcd7cbf1125918b74d59cf976a56ffec66"),
}


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def module(name):
    path, expected = DEPENDENCIES[name]
    require(sha(path) == expected, "Changed frozen diagnostic: " + name)
    spec = importlib.util.spec_from_file_location("joint_diagnostics_" + name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def latent(item):
    import numpy as np
    from safetensors.torch import load_file
    record = item["final_latent"]
    require(sha(record["path"]) == record["sha256"], "Final latent changed")
    require(record["capture_step"] == 3, "Expected own final step-3 latent")
    tensor = load_file(record["path"], device="cpu")[record["tensor_name"]]
    require(list(tensor.shape) == record["shape"] and str(tensor.dtype) == record["dtype"],
            "Final latent metadata differs")
    value = tensor.double().numpy()
    require(np.isfinite(value).all(), "Nonfinite final latent")
    return value


def relative_l2(candidate, reference):
    import numpy as np
    require(candidate.shape == reference.shape, "Final latent shapes differ")
    denominator = float(np.linalg.norm(reference))
    require(denominator > 0, "Zero reference latent norm")
    return float(np.linalg.norm(candidate - reference) / denominator)


def run(args):
    import numpy as np
    binding_path = args.binding.resolve()
    binding = read(binding_path)
    require(binding["geometry"] == GEOMETRY, "Expected complete 81-frame D4 study")
    arms = tuple(binding["analysis_arms"])
    selection_path = ROOT / "EVALUATION_SELECTION.json"
    expected = PRIMARY_ARMS if selection_path.is_file() else ARMS
    require(arms == expected, "Unexpected diagnostic arms")
    require(binding.get("execution_selection_sha256") == (sha(selection_path) if selection_path.is_file() else None),
            "Diagnostic execution selection differs")
    pairs = [("J11", ref) for ref in REFERENCES] if arms == PRIMARY_ARMS else [
        (arm, ref) for ref in REFERENCES for arm in arms if arm != ref]
    cohort = read(ROOT / "COHORT_BINDING.json")
    expected_sources = {r["source_id"]: r for r in cohort["sources"]}
    require(len(binding["records"]) == 50 and
            {r["source_id"] for r in binding["records"]} == set(expected_sources),
            "Binding must cover exactly the frozen 50 independent sources")
    binding_sha = sha(binding_path)
    adapter_sha = sha(__file__)
    pixels, motion = module("pixels"), module("motion")
    model = read(ROOT / "runtime/source/FROZEN_METHOD_BINDING.json")
    rows = sorted(binding["records"], key=lambda r: r["source_id"] != "vbi_1095")
    if args.source:
        require(args.source in expected_sources, "Source not in fixed cohort")
        rows = [r for r in rows if r["source_id"] == args.source]
    index = []
    for row in rows:
        sid = row["source_id"]
        expected = expected_sources[sid]
        for key in ("source_cluster_id", "image_sha256", "prompt_sha256", "stratum"):
            require(row[key] == expected[key], "Input identity changed: " + sid + " " + key)
        require(row.get("seed", binding.get("seed", 42)) == 42, "Seed changed")
        result_path = args.out / sid / "VIDEO_LATENT_AND_MOTION.json"
        if result_path.exists():
            old = read(result_path)
            require((old["metric_binding_sha256"], old["adapter_sha256"]) == (binding_sha, adapter_sha),
                    "Resume belongs to a different binding or adapter")
            # Resume must still name the same actual source artifacts.
            for arm in arms:
                video = row["videos"][arm]
                require(sha(video["path"]) == video["sha256"], "Resumed video changed")
                require(sha(video["final_latent"]["path"]) == video["final_latent"]["sha256"],
                        "Resumed latent changed")
            index.append(dict(source_id=sid, path=str(result_path.resolve()), sha256=sha(result_path)))
            continue
        clips, latents = {}, {}
        for arm in arms:
            item = row["videos"][arm]
            require(sha(item["full_method_receipt"]) == item["full_method_receipt_sha256"],
                    "Full method receipt changed")
            clips[arm] = pixels.decode(item, GEOMETRY)
            latents[arm] = latent(item)

        def identity(arm):
            return dict(source_id=sid, seed=42, expected_frames=81,
                        input_prompt_digest=row["prompt_sha256"],
                        model_digest=model["original_release_manifest_sha256"],
                        protocol_sha256=binding_sha,
                        run_sha256=row["videos"][arm]["full_method_receipt_sha256"])

        comparisons = []
        for arm, ref in pairs:
            pixel = pixels.pixel_distance(clips[arm], clips[ref])
            item, reference = row["videos"][arm], row["videos"][ref]
            raw = motion.evaluate(Path(item["path"]), Path(reference["path"]),
                                  dict(identity=identity(arm), reference_identity=identity(ref), cost={}))
            artifact = raw["metrics"]["artifact"]
            require(artifact["decoded_frames"] == artifact["verified_full_decode_frames"] == 81 and
                    artifact["frame_shape"] == [464,832,3] and abs(artifact["fps"] - 16) < 1e-3,
                    "Incomplete motion decode")
            observations = {k:v for k,v in raw["metrics"].items() if k != "runtime"}
            comparisons.append(dict(
                candidate_arm=arm, reference_arm=ref,
                final_latent_relative_l2=relative_l2(latents[arm], latents[ref]),
                rgb_rmse_0to1=float(pixel["mse"] ** 0.5 / 255),
                rgb_mae_0to1=float(pixel["rgb_mae"] / 255),
                temporal_delta_rgb_mae_0to1=float(pixel["temporal_delta_mae"] / 255),
                full_frame_diagnostics=observations,
                per_frame=raw["per_frame"], windows16=raw["windows16"]))
        result = dict(
            schema="FFNDS_PARTIAL_INT8_JOINT_DIAGNOSTICS_V1", status="COMPLETE",
            source_id=sid, source_cluster_id=row["source_cluster_id"], stratum=row["stratum"], seed=42,
            metric_binding_sha256=binding_sha, adapter_sha256=adapter_sha,
            dependency_sha256={k:v[1] for k,v in DEPENDENCIES.items()}, comparisons=comparisons,
            quality_acceptance="NOT_ASSESSED_BY_THESE_DIAGNOSTICS", human_review="NOT_REVIEWED",
            cost_reported=False,
            units="RGB and temporal differences normalized to 0..1; flow uses downsampled pixels, max side 320",
            aggregation="rgb_rmse uses whole-video MSE; motion helper also preserves its own mean-of-frame RMSE",
            scope="Own complete trajectories, all 81 frames and 80 transitions; no local-error prerequisite")
        if arms == ARMS:
            gamma = latents["J11"] - latents["F10"] - latents["A01"] + latents["M00"]
            result["latent_factorial_interaction"] = dict(
                formula="z_J11-z_F10-z_A01+z_M00",
                relative_l2_to_M00=float(np.linalg.norm(gamma) / np.linalg.norm(latents["M00"])),
                meaning="Full-trajectory numerical nonadditivity; not a unique mechanism attribution")
        save(result_path, result)
        index.append(dict(source_id=sid, path=str(result_path.resolve()), sha256=sha(result_path)))
        print("DIAGNOSTICS_COMPLETE", sid, flush=True)
        del clips, latents
    out = dict(schema="FFNDS_PARTIAL_INT8_JOINT_DIAGNOSTICS_INDEX_V1", metric_binding_sha256=binding_sha,
               adapter_sha256=adapter_sha, status="COMPLETE" if len(index) == 50 else "SOURCE_SUBSET_COMPLETE",
               records=index, independent_sources=len(index), expected_full_cohort_sources=50,
               comparisons_per_source=len(pairs), human_review="NOT_REVIEWED",
               cost_reported=False)
    save(args.out / "DIAGNOSTICS_INDEX.json", out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", help="Optional first complete-source diagnostic, e.g. vbi_1095")
    args = parser.parse_args()
    args.out = args.out.resolve()
    result = run(args)
    print(json.dumps({"status":result["status"], "sources":result["independent_sources"]}))


if __name__ == "__main__":
    main()
