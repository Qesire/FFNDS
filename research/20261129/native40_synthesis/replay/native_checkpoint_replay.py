"""Offline, fixed-window cross-replay at already-computed Native40 checkpoints.

No model inference and no scheduler updates. The default experiment has 20
candidate trajectories, 10 eligible native checkpoints each, and four frozen
prediction formulas per window. These 200 exploratory windows do not replace
the 60 preregistered skipped-step shadow windows.

The replay uses the frozen NumPy FP64 algebra reference. Saved model inputs
already contain the actual BF16 handoff. Forecast output casts and CUDA
Gram/eigh rounding are NOT reproduced; results are labelled precast reference.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "math"))
from response_geometry import diagnose_increment, diagnose_response, multisecant_components

_reference = Path(__file__).parent / "source/frozen_native40_algebra.py"
_spec = importlib.util.spec_from_file_location("frozen_native40_algebra", _reference)
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

FAMILIES = ("n40_flow_hold_s18", "n40_flow_vgen_s18", "n40_flow_scalar_s18", "n40_flow_ms_r2_s18")
PREDICTORS = ("hold", "vgen", "scalar", "ms_r2")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_source_snapshot():
    """Check the receipt, schedule and model contract against their source log."""
    needed = {"source/N40_GENERATION_VERIFIED.json", "source/NATIVE40_CONTRACT.json", "source/SCHEDULES.json"}
    binding = read_json(ROOT / "evidence/SOURCE_BINDING.json")
    found = set()
    for item in binding["files"]:
        if item["local"] in needed:
            path = ROOT / "evidence" / item["local"]
            if digest(path) != item["sha256"]:
                raise ValueError("Source snapshot SHA256 mismatch: " + item["local"])
            found.add(item["local"])
    if found != needed:
        raise ValueError("Source identity log lacks a required receipt or contract")


def eligible_windows(native_steps, expert_schedule):
    """History contains preceding same-expert native steps, never predictions."""
    native_steps = set(native_steps)
    history, previous_expert, windows = [], None, []
    for step, expert in enumerate(expert_schedule):
        if expert != previous_expert:
            history, previous_expert = [], expert
        if step in native_steps:
            if len(history) == 4:
                windows.append({"step": step, "expert": expert, "history_steps": history.copy()})
            history = (history + [step])[-4:]
    return windows


def make_manifest(stage, generation):
    """Caller supplies the actual stage; file names come from the frozen runner."""
    stage = Path(stage).resolve()
    return {"records": [{"family": family, "source": source,
                         "path": str(stage / family / (source + ".safetensors")),
                         "sha256": record["trace_sha256"]}
                        for family in FAMILIES
                        for source, record in generation[family]["sources"].items()]}


def validate_manifest(manifest, generation, root):
    expected = {(family, source): row["trace_sha256"]
                for family in FAMILIES
                for source, row in generation[family]["sources"].items()}
    received = set()
    records = []
    for row in manifest["records"]:
        key = (row["family"], row["source"])
        if key not in expected or key in received:
            raise ValueError("Unknown or duplicate family/source identity: " + str(key))
        if row.get("sha256") != expected[key]:
            raise ValueError("Manifest SHA256 must match the published generation receipt")
        path = Path(row["path"])
        path = path if path.is_absolute() else Path(root) / path
        records.append(dict(row, path=path.resolve()))
        received.add(key)
    if received != set(expected):
        raise ValueError("Missing trajectories; equal source/owner weighting requires the full set")
    return records


@contextmanager
def trace_arrays(path, expected_sha256, latent_shape, steps=40):
    """Authenticate bytes and read slices; safetensors is imported only on use."""
    path = Path(path)
    if digest(path) != expected_sha256:
        raise ValueError("Trace SHA256 mismatch: " + str(path))
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as arrays:
            latent, flow = arrays["latents"], arrays["guided"]
            if latent.shape != (steps + 1, *latent_shape) or flow.shape != (steps, *latent_shape):
                raise ValueError("Trace shapes do not match the native contract")
            yield lambda step: latent[step], lambda step: flow[step]
    elif path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(str(path), framework="np") as stream:
            latent, flow = stream.get_slice("latents"), stream.get_slice("guided")
            if tuple(latent.get_shape()) != (steps + 1, *latent_shape) or tuple(flow.get_shape()) != (steps, *latent_shape):
                raise ValueError("Trace shapes do not match the native contract")
            yield lambda step: latent[step:step+1][0], lambda step: flow[step:step+1][0]
    else:
        raise ValueError("Only .safetensors and synthetic .npz traces are accepted")


def predict_window(states, values, times, current, time):
    states, values, times, current = [np.asarray(x, dtype=np.float64) for x in (states, values, times, current)]
    if states.ndim != 2 or states.shape != values.shape or states.shape[0] != 4:
        raise ValueError("Expected four [D] native inputs and outputs")
    n = states.shape[1]
    if current.shape != (n,) or times.shape != (4,) or not np.all(np.diff(times) < 0) or time >= times[-1]:
        raise ValueError("Invalid current input or descending model times")
    if not all(np.isfinite(x).all() for x in (states, values, times, current)) or not np.isfinite(time):
        raise ValueError("Nonfinite input")
    xi = np.column_stack((states / np.sqrt(n), times))
    target = np.r_[current / np.sqrt(n), time]
    s = (xi[:3] - xi[-1]).T
    y = (values[:3] - values[-1]).T
    components = multisecant_components(s, y, target - xi[-1], rank_limit=2)
    q = np.vstack((values.T / np.sqrt(n), np.ones(4)))
    a, b = reference.generator_factors(q, times)
    vgen = reference.generator_action(a, b, q[:, -1], time - times[-1])
    predictions = {
        "hold": values[-1],
        "vgen": vgen[:-1] * np.sqrt(n),
        "scalar": reference.scalar_prediction(xi, values, times, target, time),
        "ms_r2": values[-1] + components["increment"],
    }
    if not all(np.isfinite(x).all() for x in predictions.values()):
        raise ValueError("Nonfinite forecast; preserve the failure instead of dropping this window")
    return predictions, components, {"vgen_affine_error": float(abs(vgen[-1] - 1)),
                                    "time_extrapolation_ratio": float((times[-1] - time) / (times[0] - times[-1]))}


def score_window(states, values, times, current, time, teacher):
    teacher = np.asarray(teacher, dtype=np.float64).reshape(-1)
    predictions, components, diagnostics = predict_window(states, values, times, current, time)
    if teacher.shape != predictions["hold"].shape or not np.isfinite(teacher).all():
        raise ValueError("Invalid current native teacher")
    teacher_sq = float(teacher @ teacher)
    denominator = max(teacher_sq ** .5, 1e-12)
    residual = teacher - predictions["hold"]
    scores = {}
    for name, prediction in predictions.items():
        increment = prediction - predictions["hold"]
        scores[name] = {
            "relative_l2": float(np.linalg.norm(prediction - teacher) / denominator),
            "gain_diagnostic": diagnose_increment(residual, increment),
        }
    return {"teacher_norm_sq": teacher_sq, "predictors": scores,
            "ms_response_geometry": diagnose_response(residual, components["response"], components["coefficients"]),
            "ms_input_rank": components["rank"],
            "ms_input_singular_values": components["input_singular_values"],
            "ms_input_perpendicular_norm": components["input_perpendicular_norm"],
            **diagnostics}


def aggregate(rows):
    sources = sorted({row["source"] for row in rows})
    if not sources:
        raise ValueError("No windows")
    per_source = {}
    for source in sources:
        owner_rows = {owner: [r for r in rows if r["source"] == source and r["history_owner"] == owner]
                      for owner in FAMILIES}
        counts = {owner: len(items) for owner, items in owner_rows.items()}
        if 0 in counts.values() or len(set(counts.values())) != 1:
            raise ValueError("Unbalanced source/owner windows")
        by_owner = {owner: {name: float(np.mean([r["predictors"][name]["relative_l2"] for r in items]))
                           for name in PREDICTORS} for owner, items in owner_rows.items()}
        per_source[source] = {"window_counts_by_owner": counts, "relative_l2_by_owner": by_owner,
                              "equal_owner_mean_relative_l2": {name: float(np.mean([v[name] for v in by_owner.values()]))
                                                               for name in PREDICTORS}}
    return {"statistical_unit": "source_cluster", "independent_sources": len(sources),
            "sources": per_source,
            "mean_source_relative_l2": {name: float(np.mean([v["equal_owner_mean_relative_l2"][name] for v in per_source.values()]))
                                        for name in PREDICTORS},
            "scope": "Exploratory native-checkpoint sample, not the preregistered skip-shadow estimand"}


def replay(records, contract, schedule):
    windows = eligible_windows(schedule["native_steps"], contract["expert_schedule"])
    model_times = np.asarray(contract["model_timesteps"], dtype=np.float64) / 1000
    rows = []
    for record in records:
        with trace_arrays(record["path"], record["sha256"], tuple(contract["latent_shape"])) as (latent_at, flow_at):
            for window in windows:
                step, history = window["step"], window["history_steps"]
                states = np.stack([latent_at(i).reshape(-1) for i in history]).astype(np.float64)
                values = np.stack([flow_at(i).reshape(-1) for i in history]).astype(np.float64)
                current = latent_at(step).reshape(-1).astype(np.float64)
                teacher = flow_at(step).reshape(-1).astype(np.float64)
                result = score_window(states, values, model_times[history], current, model_times[step], teacher)
                rows.append({"source": record["source"], "history_owner": record["family"], **window, **result})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--stage", type=Path, help="Actual directory containing the four candidate family directories")
    source.add_argument("--manifest", type=Path, help="Explicit path/SHA256 records; each must match the published receipt")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify_source_snapshot()
    generation = read_json(ROOT / "evidence/source/N40_GENERATION_VERIFIED.json")
    contract = read_json(ROOT / "evidence/source/NATIVE40_CONTRACT.json")
    schedule = read_json(ROOT / "evidence/source/SCHEDULES.json")["S18"]
    binding = read_json(Path(__file__).parent / "SOURCE_BINDING.json")
    if digest(_reference) != binding["sha256"]:
        raise ValueError("Frozen prediction algebra source was modified")
    manifest = read_json(args.manifest) if args.manifest else make_manifest(args.stage, generation)
    root = args.manifest.resolve().parent if args.manifest else Path.cwd()
    records = validate_manifest(manifest, generation, root)
    rows = replay(records, contract, schedule)
    result = {
        "status": "COMPLETE_CPU_PRECAST_REFERENCE_REPLAY", "new_model_calls": 0,
        "evidence_commit": "9cb1894a435aab5cc197837192b61d090995e216",
        "windows": len(rows), "predictions": len(rows) * len(PREDICTORS),
        "invalid_ms_geometry_windows": sum(not row["ms_response_geometry"]["decomposition_valid"] for row in rows),
        "dtype_scope": "FP64 mathematical forecast; recorded actual model inputs/teachers; no CUDA/cast equivalence claim",
        "actual_model_prediction_dtype": "Not serialized in the uploaded generation summary",
        "records": [dict(r, path=str(r["path"])) for r in records],
        "aggregate": aggregate(rows), "rows": rows,
        "limits": ["Checkpoint teacher is measured at the history owner's current state, never Dense's state",
                   "Owner checkpoint sampling is exploratory; it does not replace skip steps 6,21,32",
                   "Oracle coefficients/gains use current teacher offline and must not enter online prediction",
                   "Numerical rank flags must be checked before interpreting an error decomposition"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "windows", "predictions", "new_model_calls")}))


if __name__ == "__main__":
    main()
