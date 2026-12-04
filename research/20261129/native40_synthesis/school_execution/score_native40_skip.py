"""Score the preregistered skip-step windows against identical owner histories."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from safetensors.numpy import load_file


TARGETS = (6, 21, 32)
OWNER_TO_PREDICTOR = {
    "n40_flow_hold_s18": "hold",
    "n40_flow_vgen_s18": "vgen",
    "n40_flow_scalar_s18": "scalar",
    "n40_flow_ms_r2_s18": "ms_r2",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main(suite, flow, shadow, output):
    sys.path.insert(0, str(suite / "replay"))
    import native_checkpoint_replay as replay
    replay.verify_source_snapshot()
    assert digest(replay._reference) == read(suite / "replay/SOURCE_BINDING.json")["sha256"]
    frozen = suite / "evidence/source"
    generation = read(frozen / "N40_GENERATION_VERIFIED.json")
    contract = read(frozen / "NATIVE40_CONTRACT.json")
    schedule = read(frozen / "SCHEDULES.json")["S18"]
    policy = read(frozen / "METRIC_POLICY.json")["native40_direction_mechanism"]
    assert list(TARGETS) == policy["teacher_steps"] and list(OWNER_TO_PREDICTOR) == policy["history_owners"]
    experts = contract["expert_schedule"]
    times = np.asarray(contract["model_timesteps"], dtype=np.float64) / 1000
    native = schedule["native_steps"]
    windows = {s: [p for p in native if p < s and experts[p] == experts[s]][-4:] for s in TARGETS}
    assert all(len(v) == 4 for v in windows.values()) and not set(TARGETS).intersection(native)
    cases, evidence = [], {}
    skip_branches = control_branches = 0
    for arm, own_predictor in OWNER_TO_PREDICTOR.items():
        root = shadow / arm
        receipt_path = root / "RESULT.json"
        receipt = read(receipt_path)
        assert receipt["status"] == "complete" and receipt["family"] == arm
        assert receipt["source_owner_job"] == generation[arm]["job"] and receipt["targets"] == list(TARGETS)
        assert len(receipt["sources"]) == 5 and set(receipt["sources"]) == set(generation[arm]["sources"])
        evidence[arm] = dict(job=receipt["job"], receipt_sha256=digest(receipt_path), records={})
        for source, r in receipt["sources"].items():
            path = root / (source + ".safetensors")
            assert digest(path) == r["teacher_sha256"] and r["skip_branches"] == 6
            assert r["exact_entry_latents"] == 40 and r["exact_terminal_latent"]
            assert set(r["teacher_dtype"].values()) == {"torch.float32"}
            assert all(p["exact"] for p in r["positive_controls"].values())
            assert r["control_branches"] == 2 * len(r["positive_controls"])
            trace_sha = generation[arm]["sources"][source]["trace_sha256"]
            assert r["trace_sha256"] == trace_sha
            evidence[arm]["records"][source] = r
            skip_branches += r["skip_branches"]
            control_branches += r["control_branches"]
            teacher = load_file(str(path))
            assert set(teacher) == {f"step_{s}" for s in TARGETS}
            with replay.trace_arrays(flow / arm / (source + ".safetensors"), trace_sha,
                                     tuple(contract["latent_shape"])) as (z, v):
                for step, history in windows.items():
                    states = np.stack([z(h).reshape(-1) for h in history]).astype(np.float64)
                    values = np.stack([v(h).reshape(-1) for h in history]).astype(np.float64)
                    truth = teacher[f"step_{step}"].reshape(-1).astype(np.float64)
                    archived = v(step).reshape(-1).astype(np.float64)
                    pred, parts, diagnostic = replay.predict_window(states, values, times[history], z(step).reshape(-1), times[step])
                    assert truth.shape == pred["hold"].shape and np.isfinite(truth).all()
                    used = {k: p.astype(np.float32).astype(np.float64) for k, p in pred.items()}
                    denominator = max(float(np.linalg.norm(truth)), 1e-12)
                    residual = truth - pred["hold"]
                    results = {k: {"relative_l2": float(np.linalg.norm(p - truth) / denominator),
                                   "gain_diagnostic": replay.diagnose_increment(residual, p - pred["hold"])}
                               for k, p in used.items()}
                    geometry = replay.diagnose_response(residual, parts["response"], parts["coefficients"])
                    cast_delta = float(np.linalg.norm(used[own_predictor] - archived) /
                                       max(float(np.linalg.norm(archived)), 1e-12))
                    cases.append(dict(source=source, history_owner=arm, step=step, expert=experts[step],
                        history_steps=history, predictors=results, ms_response_geometry=geometry,
                        ms_input_rank=parts["rank"], ms_input_perpendicular_norm=parts["input_perpendicular_norm"],
                        archived_owner_relative_l2=float(np.linalg.norm(archived-truth) / denominator),
                        own_prediction_reference_vs_cuda_relative_l2=cast_delta, **diagnostic))
    assert len(cases) == 60 and skip_branches == 120 and control_branches == 16
    aggregate = replay.aggregate(cases)
    aggregate["scope"] = "Preregistered skipped steps 6/21/32, with all four owners per source"
    assert all(set(x["window_counts_by_owner"].values()) == {3} for x in aggregate["sources"].values())
    criteria = {}
    for comparator in ("vgen", "scalar"):
        ratios = {s: (x["equal_owner_mean_relative_l2"]["ms_r2"] + 1e-12) /
                     (x["equal_owner_mean_relative_l2"][comparator] + 1e-12)
                  for s, x in aggregate["sources"].items()}
        lower = sum(x < 1 for x in ratios.values())
        typical = median(ratios.values())
        criteria[comparator] = dict(source_ratios=ratios, below_one=lower, median_ratio=typical,
                                    pass_criterion=lower >= 4 and typical <= .90)
    gate = "SCREEN_SUPPORT" if all(r["pass_criterion"] for r in criteria.values()) else "NO_SCREEN_SUPPORT"
    result = dict(status="COMPLETE_PREREGISTERED_SKIP_SHADOW", windows=len(cases), compared_predictions=4*len(cases),
                  preregistered_native_branches=skip_branches, validation_control_native_branches=control_branches,
                  aggregate=aggregate, direction_gate=gate, criteria=criteria, teacher_evidence=evidence,
                  predictor_precision="Frozen NumPy FP64 reference, output cast to live-observed FP32 guided dtype",
                  geometry_precision="Precast FP64 response decomposition", rows=cases)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("SKIP_SCORE_COMPLETE", gate, aggregate["mean_source_relative_l2"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("suite", "flow", "shadow", "output"):
        parser.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=True)
    main(**vars(parser.parse_args()))
