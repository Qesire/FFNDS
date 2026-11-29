#!/usr/bin/env python3
"""Independently audit the uploaded native40 cross-replay scalar records.

Python standard library only. Run from any working directory. Inputs are pinned
by SOURCE_BINDING.json and checked before parsing. This script recomputes the
reported statistics and causal gain readouts; it does not re-run Wan, reconstruct
unuploaded full tensors, certify CUDA numerics, or generate new videos.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
METHODS = ("hold", "vgen", "scalar", "ms_r2")
EPS = 1e-12  # Preregistered ratio stabilizer; also a descriptive L2 tie threshold.
SHARES = ("span_miss_sq", "orientation_miss_sq", "gain_error_sq")


def read_bound_inputs():
    binding = json.loads((HERE / "SOURCE_BINDING.json").read_text())
    inputs, checks = {}, []
    for entry in binding["files"]:
        blob = (HERE / entry["local_path"]).read_bytes()
        actual = {
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
            "git_blob_sha1": hashlib.sha1(
                b"blob " + str(len(blob)).encode() + b"\0" + blob
            ).hexdigest(),
        }
        for key, value in actual.items():
            assert value == entry[key], (entry["name"], key, value, entry[key])
        checks.append({"name": entry["name"], **actual, "matched": True})
        if entry["name"].endswith(".json"):
            inputs[entry["name"]] = json.loads(blob)
    return binding, inputs, checks


def key(row):
    return row["source"], row["history_owner"], row["step"]


def equal_source_owner_mean(rows, value):
    """Average windows in owner, owners in source, then sources equally."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["source"]][row["history_owner"]].append(value(row))
    return mean(
        mean(mean(values) for values in owners.values())
        for owners in groups.values()
    )


def error(row, method):
    return row["predictors"][method]["relative_l2"]


def normalized_error_from_sq(row, squared_error):
    # The skip file does not serialize teacher_norm_sq. The Hold row supplies
    # exactly the same denominator through e_hold^2 = ||r||^2 / ||teacher||^2.
    rr = row["predictors"]["hold"]["gain_diagnostic"]["hold_error_sq"]
    assert rr > 0
    return error(row, "hold") * math.sqrt(max(squared_error, 0.0) / rr)


def space_oracle(row):
    return normalized_error_from_sq(row, row["ms_response_geometry"]["span_miss_sq"])


def gain_oracle(row):
    return normalized_error_from_sq(
        row, row["predictors"]["ms_r2"]["gain_diagnostic"]["eta_clipped_error_sq"]
    )


def capture_fraction(row):
    geometry = row["ms_response_geometry"]
    return 1 - geometry["span_miss_sq"] / geometry["hold_error_sq"]


def counts_and_margins(rows, candidate, control):
    gaps = [error(row, candidate) - error(row, control) for row in rows]
    wins = [gap for gap in gaps if gap < 0]
    losses = [gap for gap in gaps if gap > 0]
    return {
        "candidate": candidate,
        "control": control,
        "windows": len(rows),
        "candidate_strictly_better": len(wins),
        "candidate_exactly_equal": sum(gap == 0 for gap in gaps),
        "candidate_strictly_worse": len(losses),
        "candidate_better_beyond_1e_12": sum(gap < -EPS for gap in gaps),
        "ties_within_1e_12": sum(abs(gap) <= EPS for gap in gaps),
        "candidate_worse_beyond_1e_12": sum(gap > EPS for gap in gaps),
        "minimum_gap": min(gaps),
        "maximum_gap": max(gaps),
        "minimum_positive_gap": min(losses) if losses else None,
        "smallest_absolute_negative_gap": -max(wins) if wins else None,
        "minimum_absolute_gap": min(map(abs, gaps)),
        "minimum_gap_in_binary64_ulps_of_inputs": min(
            abs(error(row, candidate) - error(row, control))
            / max(math.ulp(error(row, candidate)), math.ulp(error(row, control)))
            for row in rows
        ),
        "margin_scope": "separation of serialized numbers; not a forward-error bound for model/CUDA computations",
    }


def direction_signs(rows):
    geometry = [row["ms_response_geometry"] for row in rows]
    negative = [g for g in geometry if g["residual_increment_inner_product"] < 0]
    etas = [g["eta_unconstrained"] for g in geometry]
    return {
        "negative_rd": len(negative),
        "zero_rd": sum(g["residual_increment_inner_product"] == 0 for g in geometry),
        "positive_rd": sum(g["residual_increment_inner_product"] > 0 for g in geometry),
        "all_increment_sq_strictly_positive": all(g["increment_sq"] > 0 for g in geometry),
        "closest_negative_rd_to_zero": max(
            (g["residual_increment_inner_product"] for g in negative), default=None
        ),
        "smallest_absolute_negative_cosine": min(
            (abs(g["increment_residual_cosine"]) for g in negative), default=None
        ),
        "negative_cosines_beyond_1e_12": sum(
            g["increment_residual_cosine"] < -EPS for g in geometry
        ),
        "eta_unconstrained_min": min(etas),
        "eta_unconstrained_median": median(etas),
        "eta_unconstrained_max": max(etas),
        "precast_vs_final_prediction_rd_sign_mismatches": sum(
            (row["ms_response_geometry"]["residual_increment_inner_product"] < 0)
            != (row["predictors"]["ms_r2"]["gain_diagnostic"]["residual_increment_inner_product"] < 0)
            for row in rows
        ),
    }


def summarize(rows):
    errors = {method: equal_source_owner_mean(rows, lambda row: error(row, method)) for method in METHODS}
    oracle = equal_source_owner_mean(rows, space_oracle)
    return {
        "windows": len(rows),
        "sources": len({row["source"] for row in rows}),
        "owners": len({row["history_owner"] for row in rows}),
        "valid_geometry_windows": sum(row["ms_response_geometry"]["decomposition_valid"] for row in rows),
        "errors": errors,
        "ms_error_shares": {
            part: equal_source_owner_mean(
                rows,
                lambda row: row["ms_response_geometry"][part]
                / row["ms_response_geometry"]["candidate_error_sq"],
            )
            for part in SHARES
        },
        "ms_space_oracle_relative_l2": oracle,
        "ms_current_teacher_gain_oracle_relative_l2": equal_source_owner_mean(rows, gain_oracle),
        "ms_space_oracle_improvement_from_hold_relative_l2_points": errors["hold"] - oracle,
        "ms_space_oracle_improvement_fraction_ratio_of_means": 1 - oracle / errors["hold"],
        "ms_response_capture_fraction_of_hold_residual_energy_mean_of_window_ratios": equal_source_owner_mean(rows, capture_fraction),
        "ms_response_capture_fraction_window_median": median(capture_fraction(row) for row in rows),
        "ms_response_capture_fraction_ratio_of_energy_sums": 1 - sum(row["ms_response_geometry"]["span_miss_sq"] for row in rows)
        / sum(row["ms_response_geometry"]["hold_error_sq"] for row in rows),
        "ms_over_hold_ratio_of_source_equal_mean_errors": errors["ms_r2"] / errors["hold"],
        "ms_over_hold_mean_of_window_ratios": equal_source_owner_mean(rows, lambda row: error(row, "ms_r2") / error(row, "hold")),
        "ms_direction_signs": direction_signs(rows),
        "paired_comparisons": {
            f"{method}_vs_{control}": counts_and_margins(rows, method, control)
            for method, control in [("vgen", "hold"), ("scalar", "hold"), ("ms_r2", "hold"), ("ms_r2", "vgen"), ("ms_r2", "scalar")]
        },
    }


def make_strata(rows):
    result = {"all": summarize(rows)}
    for field, label in [("source", "by_source"), ("history_owner", "by_owner"), ("step", "by_step"), ("expert", "by_expert")]:
        result[label] = {
            str(value): summarize([row for row in rows if row[field] == value])
            for value in sorted({row[field] for row in rows})
        }
    result["by_owner_step"] = {
        owner: {
            str(step): summarize([row for row in rows if row["history_owner"] == owner and row["step"] == step])
            for step in sorted({row["step"] for row in rows})
        }
        for owner in sorted({row["history_owner"] for row in rows})
    }
    return result


def validate_grid(rows, sources, owners, steps, native_steps, contract):
    actual = [key(row) for row in rows]
    expected = set(itertools.product(sources, owners, steps))
    assert len(actual) == len(set(actual)) == len(expected)
    assert set(actual) == expected
    for row in rows:
        step, expert = row["step"], row["expert"]
        assert expert == contract["expert_schedule"][step]
        past = [i for i in native_steps if i < step and contract["expert_schedule"][i] == expert]
        assert len(past) >= 4
        assert row["history_steps"] == past[-4:]
        assert set(row["predictors"]) == set(METHODS)
        assert row["ms_input_rank"] == 2
        assert row["ms_response_geometry"]["response_rank"] == 2
        for method in METHODS:
            assert math.isfinite(error(row, method)) and error(row, method) >= 0
    return {
        "complete_factorial_grid": True,
        "duplicate_or_missing_windows": 0,
        "windows": len(rows),
        "four_latest_native_same_expert_histories": True,
        "current_teacher_in_history": False,
        "sources": sources,
        "owners": owners,
        "steps": steps,
        "retained_input_and_response_rank": 2,
    }


def validate_scalar_geometry(rows):
    max_normalized_decomposition_residual = 0.0
    max_relative_quadratic_residual = 0.0
    max_relative_l2_reconstruction_delta = 0.0
    max_precast_vs_scored_relative_l2_delta = 0.0
    max_native_hold_denominator_delta = 0.0
    min_component_over_tolerance = 0.0
    for row in rows:
        geom = row["ms_response_geometry"]
        assert geom["decomposition_valid"]
        assert abs(geom["decomposition_residual"]) <= geom["decomposition_tolerance"]
        residual = sum(geom[part] for part in SHARES) - geom["candidate_error_sq"]
        max_normalized_decomposition_residual = max(max_normalized_decomposition_residual, abs(residual) / geom["candidate_error_sq"])
        for part in SHARES:
            assert geom[part] >= -geom["decomposition_tolerance"]
            min_component_over_tolerance = min(min_component_over_tolerance, geom[part] / geom["decomposition_tolerance"])
        if "teacher_norm_sq" in row:
            reconstructed = math.sqrt(row["predictors"]["hold"]["gain_diagnostic"]["hold_error_sq"] / row["teacher_norm_sq"])
            max_native_hold_denominator_delta = max(max_native_hold_denominator_delta, abs(reconstructed - error(row, "hold")))
        max_precast_vs_scored_relative_l2_delta = max(
            max_precast_vs_scored_relative_l2_delta,
            abs(normalized_error_from_sq(row, geom["candidate_error_sq"]) - error(row, "ms_r2")),
        )
        for method in METHODS:
            diagnostic = row["predictors"][method]["gain_diagnostic"]
            rr, dd, rd = (diagnostic[name] for name in ("hold_error_sq", "increment_sq", "residual_increment_inner_product"))
            raw = rr + dd - 2 * rd
            max_relative_quadratic_residual = max(max_relative_quadratic_residual, abs(raw - diagnostic["candidate_error_sq_raw"]) / max(rr, dd, abs(raw), 1.0))
            eta = min(1.0, max(0.0, rd / dd)) if dd else 0.0
            assert abs(eta - diagnostic["eta_clipped"]) <= EPS
            expected_oracle = rr + eta * eta * dd - 2 * eta * rd
            assert math.isclose(expected_oracle, diagnostic["eta_clipped_error_sq"], rel_tol=1e-12, abs_tol=1e-8)
            max_relative_l2_reconstruction_delta = max(
                max_relative_l2_reconstruction_delta,
                abs(normalized_error_from_sq(row, raw) - error(row, method)),
            )
    assert max_normalized_decomposition_residual < 1e-10
    assert max_relative_quadratic_residual < 1e-10
    assert max_relative_l2_reconstruction_delta < 1e-10
    return {
        "valid_ms_geometry_windows": len(rows),
        "max_normalized_decomposition_residual": max_normalized_decomposition_residual,
        "max_relative_quadratic_residual": max_relative_quadratic_residual,
        "max_absolute_relative_l2_reconstruction_delta": max_relative_l2_reconstruction_delta,
        "max_precast_geometry_vs_scored_ms_relative_l2_delta": max_precast_vs_scored_relative_l2_delta,
        "max_native_hold_denominator_relative_l2_delta": max_native_hold_denominator_delta,
        "minimum_component_divided_by_recorded_tolerance": min_component_over_tolerance,
        "scope": "internal audit of serialized scalar sufficient statistics; no independent reconstruction of unuploaded tensors",
    }


def gate(rows, sources):
    source_errors = {
        source: {
            method: equal_source_owner_mean([row for row in rows if row["source"] == source], lambda row: error(row, method))
            for method in METHODS
        }
        for source in sources
    }
    controls = {}
    for control in ("vgen", "scalar"):
        ratios = {source: (vals["ms_r2"] + EPS) / (vals[control] + EPS) for source, vals in source_errors.items()}
        below = sum(value < 1 for value in ratios.values())
        med = median(ratios.values())
        controls[control] = {
            "source_ratios": ratios,
            "below_one": below,
            "median_ratio": med,
            "pass_criterion": below >= 4 and med <= 0.90,
            "mean_source_ratios": mean(ratios.values()),
            "ratio_of_source_equal_mean_errors": (mean(v["ms_r2"] for v in source_errors.values()) + EPS) / (mean(v[control] for v in source_errors.values()) + EPS),
            "mean_of_window_ratios_NOT_gate": equal_source_owner_mean(rows, lambda row: (error(row, "ms_r2") + EPS) / (error(row, control) + EPS)),
        }
    return {
        "decision": "SCREEN_SUPPORT" if all(c["pass_criterion"] for c in controls.values()) else "NO_SCREEN_SUPPORT",
        "formula": "ratio of 12-window source mean errors, then median of five source ratios; never mean of window ratios",
        "stabilizer": EPS,
        "source_mean_relative_l2": source_errors,
        "controls": controls,
        "hold_is_not_a_gate_control": True,
        "scope": "five reused development sources, seed 42; relative local mechanism screen, not a quality or generalization result",
    }


def causal_strength(checkpoint_rows, target_rows):
    results = []
    for row in target_rows:
        prior = sorted(
            (past for past in checkpoint_rows if past["source"] == row["source"]
             and past["history_owner"] == row["history_owner"]
             and past["expert"] == row["expert"] and past["step"] < row["step"]),
            key=lambda past: past["step"],
        )
        rd_sum = sum(past["predictors"]["ms_r2"]["gain_diagnostic"]["residual_increment_inner_product"] for past in prior)
        dd_sum = sum(past["predictors"]["ms_r2"]["gain_diagnostic"]["increment_sq"] for past in prior)
        eta = min(1.0, max(0.0, rd_sum / dd_sum)) if dd_sum else 0.0
        current = row["predictors"]["ms_r2"]["gain_diagnostic"]
        rr, dd, rd = (current[name] for name in ("hold_error_sq", "increment_sq", "residual_increment_inner_product"))
        value = normalized_error_from_sq(row, rr + eta * eta * dd - 2 * eta * rd)
        results.append({
            "source": row["source"], "history_owner": row["history_owner"],
            "expert": row["expert"], "step": row["step"],
            "historical_teacher_steps": [past["step"] for past in prior],
            "history_count": len(prior), "eta": eta, "relative_l2": value,
            "hold_relative_l2": error(row, "hold"),
            "relative_l2_difference_from_hold": value - error(row, "hold"),
        })

    def stats(values):
        return {
            "windows": len(values),
            "no_prior_eligible_teacher_count": sum(row["history_count"] == 0 for row in values),
            "nonzero_gain_count": sum(row["eta"] > 0 for row in values),
            "mean_source_relative_l2": equal_source_owner_mean(values, lambda row: row["relative_l2"]),
            "mean_source_hold_relative_l2": equal_source_owner_mean(values, lambda row: row["hold_relative_l2"]),
            "mean_source_delta_from_hold": equal_source_owner_mean(values, lambda row: row["relative_l2_difference_from_hold"]),
            "better_than_hold_beyond_1e_12": sum(row["relative_l2_difference_from_hold"] < -EPS for row in values),
            "worse_than_hold_beyond_1e_12": sum(row["relative_l2_difference_from_hold"] > EPS for row in values),
        }

    return {
        "all": stats(results),
        "by_step": {str(step): stats([row for row in results if row["step"] == step]) for step in sorted({row["step"] for row in results})},
        "formula": "eta_t=clip(sum_past <r_j,d_j>/sum_past ||d_j||^2,0,1); only earlier native checkpoints with same source, owner, expert",
        "fit_loss": "raw squared flow error, not normalized relative squared error",
        "scope": "past-only coefficient on frozen owner trajectories; current teacher used for evaluation only; no rollout of the new readout",
        "rows": results,
    }


def teacher_receipts(skip, native, generation, sources, owners):
    evidence = skip["teacher_evidence"]
    assert set(evidence) == set(owners)
    native_records = {(record["family"], record["source"]): record["sha256"] for record in native["records"]}
    assert len(native_records) == len(owners) * len(sources)
    budgets = Counter()
    jobs = {}
    for owner in owners:
        receipt = evidence[owner]
        jobs[owner] = receipt["job"]
        assert set(receipt["records"]) == set(sources)
        for source in sources:
            record = receipt["records"][source]
            archived_sha = generation[owner]["sources"][source]["trace_sha256"]
            assert record["trace_sha256"] == native_records[(owner, source)] == archived_sha
            assert record["skip_branches"] == 6
            assert record["exact_entry_latents"] == 40
            assert record["exact_terminal_latent"] is True
            assert set(record["teacher_dtype"].values()) == {"torch.float32"}
            assert {"6", "21", "32"}.issubset(record["teacher_dtype"])
            for control in record["positive_controls"].values():
                assert control["exact"] is True and control["max_abs"] == 0
            budgets.update({
                "matched_trace_identities": 1,
                "skip_native_CFG_branches": record["skip_branches"],
                "positive_control_CFG_branches": record["control_branches"],
                "positive_control_windows": len(record["positive_controls"]),
                "exact_model_entry_latents": record["exact_entry_latents"],
                "exact_terminal_latents": int(record["exact_terminal_latent"]),
            })
    assert budgets["skip_native_CFG_branches"] == 120
    assert budgets["positive_control_CFG_branches"] == 16
    assert budgets["positive_control_windows"] == 8
    return {
        **dict(budgets),
        "per_owner_teacher_jobs": jobs,
        "teacher_dtype": "torch.float32",
        "checkpoint_new_model_calls": native["new_model_calls"],
        "receipt_scope": "cross-check uploaded receipts and archived trace SHA256; full model and teacher tensors not rerun locally",
        "reports_single_shadow_job_is_incomplete_provenance": len(set(jobs.values())) > 1,
    }


def published_consistency(native, skip, published, computed, strengths, gate_result):
    differences = []

    def check(a, b, location):
        if isinstance(a, bool) or isinstance(b, bool):
            assert a == b, location
        elif isinstance(a, (float, int)) and isinstance(b, (float, int)):
            delta = abs(a - b)
            assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12), (location, a, b)
            differences.append((delta, location))
        else:
            assert a == b, (location, a, b)

    def summary_check(a, b, location):
        for field in ("windows", "valid_geometry_windows", "ms_space_oracle_relative_l2", "ms_current_teacher_gain_oracle_relative_l2"):
            check(a[field], b[field], f"{location}/{field}")
        for field in ("errors", "ms_error_shares"):
            for name, value in a[field].items():
                check(value, b[field][name], f"{location}/{field}/{name}")

    for label, input_data, summary_name, strength_name in [
        ("native", native, "checkpoint", "checkpoint_past_only_strength"),
        ("skip", skip, "skip_shadow", "skip_past_only_strength"),
    ]:
        calc = computed[label]
        summary_check(calc["all"], published[summary_name], label)
        for method in METHODS:
            check(calc["all"]["errors"][method], input_data["aggregate"]["mean_source_relative_l2"][method], f"{label}/aggregate/{method}")
        for source, values in calc["by_source"].items():
            for method in METHODS:
                check(values["errors"][method], input_data["aggregate"]["sources"][source]["equal_owner_mean_relative_l2"][method], f"{label}/aggregate/{source}/{method}")
        stratum = "by_expert" if label == "native" else "by_step"
        for level, values in calc[stratum].items():
            summary_check(values, published[summary_name][stratum][level], f"{label}/{stratum}/{level}")
        actual = strengths[label]
        old = published[strength_name]
        for field in ("windows", "nonzero_gain_count", "mean_source_relative_l2"):
            check(actual["all"][field], old[field], f"{label}/past/{field}")
        for step, values in actual["by_step"].items():
            check(values["mean_source_relative_l2"], old["by_step"][step], f"{label}/past/{step}")
        old_rows = {key(row): row for row in old["rows"]}
        assert len(old_rows) == len(actual["rows"])
        for row in actual["rows"]:
            for field in ("historical_teacher_steps", "eta", "relative_l2"):
                check(row[field], old_rows[key(row)][field], f"{label}/past/{key(row)}/{field}")
    for control, values in gate_result["controls"].items():
        old = skip["criteria"][control]
        for field in ("below_one", "median_ratio", "pass_criterion"):
            check(values[field], old[field], f"gate/{control}/{field}")
        for source, ratio in values["source_ratios"].items():
            check(ratio, old["source_ratios"][source], f"gate/{control}/{source}")
    check(gate_result["decision"], skip["direction_gate"], "gate/decision")
    largest = max(differences)
    return {
        "scalar_comparisons": len(differences),
        "all_within_abs_1e_12_or_rel_1e_11": True,
        "maximum_absolute_difference": largest[0],
        "maximum_difference_location": largest[1],
        "native_archived_error_audit_not_independently_recomputed": published["checkpoint"]["offline_vs_archived_own_forecast_abs_delta"],
        "native_archived_error_audit_scope": "only aggregate deltas uploaded; unlike skip owner vector difference this compares scalar forecast errors",
    }


def write_csv(name, rows):
    assert rows
    with (HERE / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    binding, inputs, checks = read_bound_inputs()
    native = inputs["NATIVE_CHECKPOINT_REPLAY.json"]
    skip = inputs["PREREGISTERED_SKIP_SHADOW.json"]
    policy = inputs["METRIC_POLICY.json"]
    contract = inputs["NATIVE40_CONTRACT.json"]
    schedules = inputs["SCHEDULES.json"]
    cohort = inputs["COHORT.json"]
    sources = sorted(row["source_id"] for row in cohort["sources"])
    assert len(sources) == 5
    assert {row["seed"] for row in cohort["sources"]} == {42}
    assert {row["current_use"] for row in cohort["sources"]} == {"DEVELOPMENT_REUSED"}
    mechanism = policy["native40_direction_mechanism"]
    owners = mechanism["history_owners"]
    skip_steps = mechanism["teacher_steps"]
    native_steps = schedules["S18"]["native_steps"]
    eligible = [
        step for step in native_steps
        if len([past for past in native_steps if past < step and contract["expert_schedule"][past] == contract["expert_schedule"][step]]) >= 4
    ]
    assert set(skip_steps).isdisjoint(native_steps)
    assert native["windows"] == 200 and native["predictions"] == 800
    assert skip["windows"] == 60 and skip["compared_predictions"] == 240
    assert native["new_model_calls"] == 0
    rows_by_dataset = {"native": native["rows"], "skip": skip["rows"]}
    grids = {
        "native": validate_grid(native["rows"], sources, owners, eligible, native_steps, contract),
        "skip": validate_grid(skip["rows"], sources, owners, skip_steps, native_steps, contract),
    }
    scalar_checks = {label: validate_scalar_geometry(rows) for label, rows in rows_by_dataset.items()}
    computed = {label: make_strata(rows) for label, rows in rows_by_dataset.items()}
    gate_result = gate(skip["rows"], sources)
    strengths = {label: causal_strength(native["rows"], rows) for label, rows in rows_by_dataset.items()}
    receipts = teacher_receipts(skip, native, inputs["N40_GENERATION_VERIFIED.json"], sources, owners)
    consistency = published_consistency(native, skip, inputs["REPLAY_SUMMARY.json"], computed, strengths, gate_result)

    gate_rows = []
    for source, values in gate_result["source_mean_relative_l2"].items():
        gate_rows.append({"source": source, "seed": 42, "matched_windows": 12, **values,
            "MS_over_VGen_ratio_of_source_means": gate_result["controls"]["vgen"]["source_ratios"][source],
            "MS_over_Scalar_ratio_of_source_means": gate_result["controls"]["scalar"]["source_ratios"][source],
            "MS_over_Hold_ratio_of_source_means": values["ms_r2"] / values["hold"],
        })
    write_csv("source_gate.csv", gate_rows)

    strata_rows = []
    for label, all_strata in computed.items():
        entries = [("all", "all", all_strata["all"])]
        for dimension in ("by_source", "by_owner", "by_step", "by_expert"):
            entries.extend((dimension, level, value) for level, value in all_strata[dimension].items())
        for owner, values in all_strata["by_owner_step"].items():
            entries.extend(("by_owner_step", f"{owner}@{step}", value) for step, value in values.items())
        for dimension, level, values in entries:
            strata_rows.append({
                "dataset": label, "stratum": dimension, "level": level,
                "windows": values["windows"], "sources": values["sources"], "owners": values["owners"],
                **values["errors"], **values["ms_error_shares"],
                "space_oracle_relative_l2": values["ms_space_oracle_relative_l2"],
                "gain_oracle_relative_l2": values["ms_current_teacher_gain_oracle_relative_l2"],
                "hold_energy_capture_mean_of_window_ratios": values["ms_response_capture_fraction_of_hold_residual_energy_mean_of_window_ratios"],
                "hold_energy_capture_ratio_of_energy_sums": values["ms_response_capture_fraction_ratio_of_energy_sums"],
                "MS_negative_rd": values["ms_direction_signs"]["negative_rd"],
                "MS_strictly_better_Hold": values["paired_comparisons"]["ms_r2_vs_hold"]["candidate_strictly_better"],
                "MS_strictly_worse_Hold": values["paired_comparisons"]["ms_r2_vs_hold"]["candidate_strictly_worse"],
            })
    write_csv("strata_summary.csv", strata_rows)

    prediction_rows, geometry_rows, strength_rows = [], [], []
    for label, rows in rows_by_dataset.items():
        for row in sorted(rows, key=key):
            identity = {"dataset": label, "source": row["source"], "history_owner": row["history_owner"], "expert": row["expert"], "step": row["step"]}
            for method in METHODS:
                prediction_rows.append({**identity, "predictor": method, "relative_l2": error(row, method), "hold_relative_l2": error(row, "hold"), "delta_vs_hold": error(row, method) - error(row, "hold"), "ratio_vs_hold": error(row, method) / error(row, "hold")})
            g = row["ms_response_geometry"]
            geometry_rows.append({**identity, "history_steps": json.dumps(row["history_steps"]),
                **{part: g[part] for part in SHARES},
                "hold_error_sq": g["hold_error_sq"], "candidate_error_sq": g["candidate_error_sq"],
                "increment_sq": g["increment_sq"], "residual_increment_inner_product": g["residual_increment_inner_product"],
                "increment_residual_cosine": g["increment_residual_cosine"], "eta_unconstrained": g["eta_unconstrained"],
                "eta_clipped": g["eta_clipped"], "response_capture_fraction_of_hold_residual": capture_fraction(row),
                "space_oracle_relative_l2": space_oracle(row), "gain_oracle_relative_l2": gain_oracle(row),
                "time_extrapolation_ratio": row["time_extrapolation_ratio"],
                "precast_geometry": True,
            })
        for row in strengths[label]["rows"]:
            strength_rows.append({"dataset": label, **row, "historical_teacher_steps": json.dumps(row["historical_teacher_steps"])})
    write_csv("prediction_windows.csv", prediction_rows)
    write_csv("geometry_windows.csv", geometry_rows)
    write_csv("causal_strength.csv", strength_rows)

    standardizations = {}
    for target in ("native", "skip"):
        weights = {expert: len([row for row in rows_by_dataset[target] if row["expert"] == expert]) / len(rows_by_dataset[target]) for expert in ("high", "low")}
        standardizations[f"both_at_{target}_expert_mix"] = {
            "weights": weights,
            "errors": {
                label: {method: sum(weights[expert] * computed[label]["by_expert"][expert]["errors"][method] for expert in weights) for method in METHODS}
                for label in ("native", "skip")
            },
        }
    output = {
        "status": "INDEPENDENT_SCALAR_RECOMPUTATION_COMPLETE",
        "new_evidence_commit": binding["new_evidence_commit"],
        "input_checks": checks,
        "scope": {
            "independent_unit": "source_cluster", "sources": sources, "independent_sources": 5,
            "seed": 42, "development_reused": True, "heldout": False,
            "checkpoint_windows_exploratory": 200, "skip_windows_preregistered": 60,
            "total_matched_predictions": 1040,
            "aggregation": "equal windows within owner, equal owners within source, equal sources; all declared grids complete and balanced",
            "no_new_closed_loop_videos": True, "no_official_speed_measurement": True,
            "flow_relative_l2_is_video_quality": False,
        },
        "grids": grids,
        "scalar_geometry_checks": scalar_checks,
        "teacher_receipts": receipts,
        "published_summary_consistency": consistency,
        "preregistered_direction_gate": gate_result,
        "statistics": computed,
        "past_only_strength": strengths,
        "descriptive_expert_standardization": {
            **standardizations,
            "scope": "expert composition adjustment only; native/skip times and history gaps differ, so this is not a paired treatment effect",
        },
        "precision": {
            "native": native["dtype_scope"],
            "skip_predictors": skip["predictor_precision"],
            "skip_geometry": skip["geometry_precision"],
            "skip_owner_reference_vs_cuda_max_relative_l2": max(row["own_prediction_reference_vs_cuda_relative_l2"] for row in skip["rows"]),
            "skip_owner_match_scope": "own predictor on each archived owner; does not prove CUDA equivalence of all three counterfactual predictors on each owner",
            "descriptive_comparison_tolerance": EPS,
            "strict_sign_scope": "fixed serialized real quadratic. For rd<0 and dd>0, eta^2*dd-2*eta*rd>0 for eta>0; no distinct-rounded-output claim for arbitrarily tiny eta",
        },
        "limits": [
            "No confidence or population-generalization statement from 60 or 200 correlated windows; independent source clusters remain five.",
            "Direction gate is relative to VGen and Scalar and has no Hold margin condition.",
            "Current teacher space and gain oracles are diagnostics, not deployable predictions.",
            "Oracle limitation concerns the actually retained rank-2 response span, not all historical output differences or a rank-3 method.",
            "Past-only gain evaluation keeps original owner trajectories fixed; it is not a new recursively generated trajectory.",
            "Native checkpoints and skip targets are distinct schedule populations; do not pool 200 exploratory checkpoints into the preregistered 60-window gate.",
            "No original S18 video quality PASS is created by this local mechanism screen; conditional S14, rank-3 and timing gates remain separate.",
        ],
        "csv_rows": {"source_gate.csv": len(gate_rows), "strata_summary.csv": len(strata_rows), "prediction_windows.csv": len(prediction_rows), "geometry_windows.csv": len(geometry_rows), "causal_strength.csv": len(strength_rows)},
    }
    (HERE / "RECOMPUTED.json").write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": output["status"], "verified_source_blobs": len(checks),
        "gate": gate_result["decision"],
        "skip_errors": computed["skip"]["all"]["errors"],
        "skip_nonhold_worse_than_hold": sum(computed["skip"]["all"]["paired_comparisons"][f"{method}_vs_hold"]["candidate_strictly_worse"] for method in METHODS[1:]),
        "skip_ms_negative_rd": computed["skip"]["all"]["ms_direction_signs"]["negative_rd"],
        "native_ms_better_than_hold": computed["native"]["all"]["paired_comparisons"]["ms_r2_vs_hold"]["candidate_strictly_better"],
        "published_summary_max_abs_delta": consistency["maximum_absolute_difference"],
        "csv_rows": output["csv_rows"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
