"""Summarize owner-matched, source-weighted Native40 replay evidence."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean


METHODS = ("hold", "vgen", "scalar", "ms_r2")
GEOMETRY = ("span_miss_sq", "orientation_miss_sq", "gain_error_sq")
OWNER_METHOD = dict(zip(("n40_flow_hold_s18", "n40_flow_vgen_s18", "n40_flow_scalar_s18",
                         "n40_flow_ms_r2_s18"), METHODS, strict=True))


def read(path):
    return json.loads(path.read_bytes())


def average_by_source(rows, measure):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(measure(row))
    assert len(groups) == 5 and len({len(v) for v in groups.values()}) == 1
    return fmean(fmean(v) for v in groups.values())


def stats(rows):
    valid = [r for r in rows if r["ms_response_geometry"]["decomposition_valid"]]
    out = dict(windows=len(rows), valid_geometry_windows=len(valid),
               errors={key: average_by_source(rows, lambda x: x["predictors"][key]["relative_l2"]) for key in METHODS})
    if len(valid) == len(rows):
        out["ms_error_shares"] = {}
        for key in GEOMETRY:
            out["ms_error_shares"][key] = average_by_source(rows, lambda r: geometry_ratio(r, key))
        out["ms_space_oracle_relative_l2"] = average_by_source(
            rows, lambda r: from_hold(r, r["ms_response_geometry"]["oracle_span_error_sq"]))
        out["ms_current_teacher_gain_oracle_relative_l2"] = average_by_source(
            rows, lambda r: from_hold(r, r["predictors"]["ms_r2"]["gain_diagnostic"]["eta_clipped_error_sq"]))
    return out


def geometry_ratio(row, key):
    g = row["ms_response_geometry"]
    return g[key] / g["candidate_error_sq"] if g["candidate_error_sq"] else 0.0


def from_hold(row, error_sq):
    baseline = row["predictors"]["hold"]
    squared = baseline["gain_diagnostic"]["hold_error_sq"]
    assert squared > 0
    return baseline["relative_l2"] * math.sqrt(max(error_sq, 0.0) / squared)


def past_only_gains(checkpoint, target_rows):
    previous = defaultdict(list)
    for row in checkpoint:
        previous[(row["source"], row["history_owner"], row["expert"])].append(row)
    forecasts = []
    for row in target_rows:
        history = [x for x in previous[(row["source"], row["history_owner"], row["expert"])] if x["step"] < row["step"]]
        stats = [x["predictors"]["ms_r2"]["gain_diagnostic"] for x in history]
        denom = sum(x["increment_sq"] for x in stats)
        eta = min(1.0, max(0.0, sum(x["residual_increment_inner_product"] for x in stats) / denom)) if denom else 0.0
        g = row["predictors"]["ms_r2"]["gain_diagnostic"]
        err_sq = g["hold_error_sq"] + eta * eta * g["increment_sq"] - 2 * eta * g["residual_increment_inner_product"]
        forecasts.append(dict(source=row["source"], history_owner=row["history_owner"], expert=row["expert"],
                              step=row["step"], historical_teacher_steps=sorted(x["step"] for x in history),
                              eta=eta, relative_l2=from_hold(row, err_sq)))
    return dict(windows=len(forecasts), nonzero_gain_count=sum(x["eta"] != 0 for x in forecasts),
                mean_source_relative_l2=average_by_source(forecasts, lambda x: x["relative_l2"]),
                by_step={s: average_by_source([r for r in forecasts if r["step"] == s], lambda x: x["relative_l2"])
                         for s in sorted({r["step"] for r in forecasts})},
                rows=forecasts)


def run(directory, owner_receipts=None):
    source = read(directory / "NATIVE_CHECKPOINT_REPLAY.json")
    checkpoint = source["rows"]
    assert len(checkpoint) == 200 and source["new_model_calls"] == 0
    output = {"checkpoint": dict(stats(checkpoint), school_job=source["school_job"],
              by_expert={e: stats([r for r in checkpoint if r["expert"] == e]) for e in ("high", "low")}),
              "checkpoint_past_only_strength": past_only_gains(checkpoint, checkpoint)}
    if owner_receipts is not None:
        recorded = read(owner_receipts)
        owner_errors = {}
        for row in checkpoint:
            owner, sid, step = row["history_owner"], row["source"], row["step"]
            entries = recorded[owner]["sources"][sid]["predictions"]
            assert entries[step]["step"] == step and entries[step]["native"]
            live = entries[step]["native_checkpoint_forecast_relative_l2"]
            offline = row["predictors"][OWNER_METHOD[owner]]["relative_l2"]
            owner_errors.setdefault(owner, []).append(abs(offline-live))
        assert all(len(v) == 50 for v in owner_errors.values())
        output["checkpoint"]["offline_vs_archived_own_forecast_abs_delta"] = {
            owner: dict(mean=fmean(v), maximum=max(v)) for owner, v in owner_errors.items()
        }
    shadow = directory / "PREREGISTERED_SKIP_SHADOW.json"
    if shadow.is_file():
        fixed = read(shadow)
        rows = fixed["rows"]
        assert len(rows) == 60
        output["skip_shadow"] = dict(stats(rows), school_job=fixed["school_job"], direction_gate=fixed["direction_gate"],
            max_owner_reference_vs_cuda_relative_l2=max(r["own_prediction_reference_vs_cuda_relative_l2"] for r in rows),
            criteria=fixed["criteria"], by_step={step: stats([r for r in rows if r["step"] == step]) for step in (6, 21, 32)})
        output["skip_past_only_strength"] = past_only_gains(checkpoint, rows)
    (directory / "REPLAY_SUMMARY.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: {key: value for key, value in v.items() if key != "rows"} for k, v in output.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--owner-receipts", type=Path)
    args = parser.parse_args()
    run(args.directory, args.owner_receipts)
