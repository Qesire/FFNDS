"""CPU checks for trace identity, causal history selection and formula replay."""
import json
from pathlib import Path
import tempfile

import numpy as np

import native_checkpoint_replay as replay


def check_error(checks, name, error, tolerance=1e-10, **details):
    error = float(error)
    assert np.isfinite(error) and error <= tolerance, (name, error)
    checks.append(dict(name=name, status="PASS", max_absolute_error=error, tolerance=tolerance, **details))


def main():
    root = Path(__file__).resolve().parents[1]
    contract = replay.read_json(root / "evidence/source/NATIVE40_CONTRACT.json")
    schedule = replay.read_json(root / "evidence/source/SCHEDULES.json")["S18"]
    windows = replay.eligible_windows(schedule["native_steps"], contract["expert_schedule"])
    assert [w["step"] for w in windows] == [9, 14, 24, 28, 31, 33, 35, 37, 38, 39]
    assert windows[0]["history_steps"] == [0, 1, 2, 3]
    assert windows[2]["history_steps"] == [15, 16, 17, 18]
    for window in windows:
        assert all(i < window["step"] and i in schedule["native_steps"] for i in window["history_steps"])
        assert all(contract["expert_schedule"][i] == window["expert"] for i in window["history_steps"])
    checks = [dict(name="exact_schedule_causal_history_and_expert_reset", status="PASS", windows=10)]
    rng = np.random.default_rng(20261129)
    n = 17
    states, values, current = rng.normal(size=(4, n)), rng.normal(size=(4, n)), rng.normal(size=n)
    times, target = np.array([.999, .994, .989, .983]), .944
    predictions, components, _ = replay.predict_window(states, values, times, current, target)
    xi = np.c_[states / np.sqrt(n), times]
    delta = np.r_[current / np.sqrt(n), target] - xi[-1]
    expected = values[-1] + replay.reference.multisecant_increment((xi[:3] - xi[-1]).T,
                                                                  (values[:3] - values[-1]).T, delta)
    check_error(checks, "retained_response_replay_matches_frozen_multisecant_formula",
                np.max(np.abs(predictions["ms_r2"] - expected)))
    constant = np.repeat(values[-1:], 4, axis=0)
    const_predictions, _, _ = replay.predict_window(states, constant, times, current, target)
    check_error(checks, "constant_native_flow_all_predictors_reduce_to_hold",
                max(np.max(np.abs(x - constant[-1])) for x in const_predictions.values()))
    score_a = replay.score_window(states, values, times, current, target, predictions["ms_r2"])
    score_b = replay.score_window(states, values, times, current, target, predictions["ms_r2"] + .5)
    assert score_a["predictors"]["ms_r2"]["relative_l2"] == 0
    assert score_b["predictors"]["ms_r2"]["relative_l2"] > 0
    checks.append(dict(name="teacher_changes_offline_score_only", status="PASS"))
    tiny_contract = dict(contract, latent_shape=[n])
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        generation, records = {}, []
        for family in replay.FAMILIES:
            directory = stage / family
            directory.mkdir()
            path = directory / "synthetic.npz"
            latents = rng.normal(size=(41, n)).astype(np.float32)
            guided = rng.normal(size=(40, n)).astype(np.float32)
            np.savez(path, latents=latents, guided=guided)
            expected_hash = replay.digest(path)
            generation[family] = {"sources": {"synthetic": {"trace_sha256": expected_hash}}}
            records.append(dict(family=family, source="synthetic", path=str(path), sha256=expected_hash))
        validated = replay.validate_manifest({"records": records}, generation, stage)
        rows = replay.replay(validated, tiny_contract, schedule)
        assert len(rows) == 40
        summary = replay.aggregate(rows)
        assert summary["independent_sources"] == 1
        assert summary["sources"]["synthetic"]["window_counts_by_owner"] == {a: 10 for a in replay.FAMILIES}
        first = rows[0]
        with np.load(records[0]["path"], allow_pickle=False) as data:
            direct = replay.score_window(data["latents"][[0, 1, 2, 3]], data["guided"][[0, 1, 2, 3]],
                                         np.asarray(contract["model_timesteps"][:4]) / 1000,
                                         data["latents"][9], contract["model_timesteps"][9] / 1000,
                                         data["guided"][9])
        check_error(checks, "authenticated_trace_slice_replay_matches_independent_window_read",
                    max(abs(first["predictors"][k]["relative_l2"] - direct["predictors"][k]["relative_l2"])
                        for k in replay.PREDICTORS), windows=40, forecasts=160)
        try:
            with replay.trace_arrays(records[0]["path"], "0" * 64, (n,)):
                raise AssertionError("Bad hash accepted")
        except ValueError:
            pass
        try:
            replay.validate_manifest({"records": records[:-1]}, generation, stage)
            raise AssertionError("Missing owner accepted")
        except ValueError:
            pass
        checks.append(dict(name="reject_wrong_hash_and_missing_owner", status="PASS"))
    report = dict(status="PASS_SYNTHETIC_CPU_REFERENCE_ONLY", new_model_calls=0, checks=checks,
                  real_wan_traces_replayed=False,
                  safetensors_reader_executed=False,
                  note="NumPy .npz fixture executed; target .safetensors uses optional installed safetensors API. No CUDA/cast acceptance.")
    out = Path(__file__).with_name("CERTIFICATES.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": len(checks), "real_wan_traces_replayed": False}))


if __name__ == "__main__":
    main()
