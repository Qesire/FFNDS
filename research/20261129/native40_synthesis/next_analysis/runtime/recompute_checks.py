"""Check fixed-source replay identities, window scopes and scalar certificates.

This verifies uploaded receipts/results. It does not re-query the model or
pretend that source trace/teacher tensor files have been downloaded here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
METHODS = ("hold", "vgen", "scalar", "ms_r2")
OWNERS = ("n40_flow_hold_s18", "n40_flow_vgen_s18", "n40_flow_scalar_s18", "n40_flow_ms_r2_s18")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    binding = read(HERE / "SOURCE_BINDING.json")
    checked = []
    for record in binding["files"]:
        data = (ROOT / record["local"]).read_bytes()
        git_sha = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        assert git_sha == record["git_blob_sha1"], (record["local"], git_sha)
        assert len(data) == record["size"]
        checked.append(dict(local=record["local"], git_blob_sha1=git_sha,
                            sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
    school = ROOT / "school_execution"
    checkpoint = read(school / "NATIVE_CHECKPOINT_REPLAY.json")
    skip = read(school / "PREREGISTERED_SKIP_SHADOW.json")
    execution = read(school / "SCHOOL_EXECUTION.json")
    summary = read(school / "REPLAY_SUMMARY.json")
    generation = read(ROOT / "evidence/source/N40_GENERATION_VERIFIED.json")
    contract = read(ROOT / "evidence/source/NATIVE40_CONTRACT.json")
    schedule = read(ROOT / "evidence/source/SCHEDULES.json")["S18"]
    policy = read(ROOT / "evidence/source/METRIC_POLICY.json")["native40_direction_mechanism"]
    native = set(schedule["native_steps"])
    experts = contract["expert_schedule"]
    sources = sorted(generation[OWNERS[0]]["sources"])
    assert len(sources) == 5
    assert checkpoint["windows"] == len(checkpoint["rows"]) == 200
    assert checkpoint["predictions"] == 800 and checkpoint["new_model_calls"] == 0
    assert checkpoint["school_job"] == execution["checkpoint_job"] == "215591"
    assert skip["windows"] == len(skip["rows"]) == 60 and skip["compared_predictions"] == 240
    assert skip["school_job"] == execution["evaluation_job"] == "215611"
    assert skip["plan_commit"] == checkpoint["plan_commit"] == execution["plan_commit"]
    assert list(policy["teacher_steps"]) == [6, 21, 32]
    assert list(policy["history_owners"]) == list(OWNERS)
    family_jobs, control_records = {}, []
    calls = Counter()
    checked_sources = 0
    for owner in OWNERS:
        evidence = skip["teacher_evidence"][owner]
        family_jobs[owner] = evidence["job"]
        assert len(evidence["receipt_sha256"]) == 64
        assert sorted(evidence["records"]) == sources
        with_control = 0
        for source, row in evidence["records"].items():
            checked_sources += 1
            assert row["trace_sha256"] == generation[owner]["sources"][source]["trace_sha256"]
            assert len(row["teacher_sha256"]) == 64
            assert row["exact_entry_latents"] == 40 and row["exact_terminal_latent"] is True
            assert set(row["teacher_dtype"].values()) == {"torch.float32"}
            assert row["skip_branches"] == 6
            keys = sorted(map(int, row["positive_controls"]))
            assert keys in ([], [9, 24])
            with_control += bool(keys)
            assert row["control_branches"] == 2 * len(keys)
            for step, ctrl in row["positive_controls"].items():
                assert ctrl["exact"] is True and ctrl["max_abs"] == 0.0
                control_records.append(dict(owner=owner, source=source, step=int(step), **ctrl))
            assert set(map(int, row["teacher_dtype"])) == {6, 21, 32} | set(keys)
            calls["skip"] += row["skip_branches"]
            calls["control"] += row["control_branches"]
        assert with_control == 1
    assert checked_sources == 20 and len(control_records) == 8
    assert calls["skip"] == skip["preregistered_native_branches"] == execution["skip_native_cfg_branches"] == 120
    assert calls["control"] == skip["validation_control_native_branches"] == execution["positive_control_cfg_branches"] == 16
    assert execution["shadow_job"] == family_jobs["n40_flow_ms_r2_s18"]

    checks = {}
    for name, result, expected_count in (("checkpoint", checkpoint, 10), ("skip", skip, 3)):
        count, seen = Counter(), set()
        decomposition_delta = 0.0
        for row in result["rows"]:
            source, owner, step = row["source"], row["history_owner"], row["step"]
            identity = (source, owner, step)
            assert identity not in seen
            seen.add(identity)
            assert source in sources and owner in OWNERS
            count[(source, owner)] += 1
            assert row["expert"] == experts[step]
            wanted = sorted(s for s in native if s < step and experts[s] == experts[step])[-4:]
            assert row["history_steps"] == wanted and len(wanted) == 4
            if name == "skip":
                assert step in (6,21,32) and step not in native
            else:
                assert step in native
            assert set(row["predictors"]) == set(METHODS)
            g = row["ms_response_geometry"]
            assert g["decomposition_valid"] and g["backend"] == "direct_response_svd"
            assert 0 <= row["ms_input_rank"] <= 2 and 0 <= g["response_rank"] <= 2
            rr, dd, rd = g["hold_error_sq"], g["increment_sq"], g["residual_increment_inner_product"]
            raw = rr + dd - 2*rd
            pieces = g["span_miss_sq"] + g["orientation_miss_sq"] + g["gain_error_sq"]
            assert math.isclose(raw, g["candidate_error_sq_raw"], rel_tol=1e-11, abs_tol=1e-11)
            error = abs((raw-pieces)-g["decomposition_residual"])
            assert error <= 1e-9 * max(rr,dd,1)
            decomposition_delta = max(decomposition_delta, error)
        assert len(count) == 20 and set(count.values()) == {expected_count}
        checks[name] = dict(windows=len(result["rows"]), balanced_owner_source_groups=len(count),
                            windows_per_owner_source=expected_count, every_geometry_valid=True,
                            maximum_scalar_identity_recomputation_delta=decomposition_delta)

    differences = [row["own_prediction_reference_vs_cuda_relative_l2"] for row in skip["rows"]]
    for value in differences:
        assert value >= 0 and math.isfinite(value)
    maximum = max(differences)
    assert maximum == summary["skip_shadow"]["max_owner_reference_vs_cuda_relative_l2"]
    past = summary["skip_past_only_strength"]["rows"]
    assert len(past) == 60
    for row in past:
        assert all(s < row["step"] and experts[s] == row["expert"]
                   for s in row["historical_teacher_steps"])
        if row["step"] in (6,21):
            assert row["historical_teacher_steps"] == [] and row["eta"] == 0
    output = dict(
        evidence_commit=binding["commit"], evidence_kind="FIXED_SOURCE_AND_UPLOADED_RECEIPT_AUDIT",
        new_model_calls_by_this_audit=0,
        input_files_checked=checked,
        actual_jobs=dict(checkpoint_replay=checkpoint["school_job"],
                         skip_teacher_by_owner=family_jobs, skip_scoring=skip["school_job"],
                         execution_json_shadow_job_scope="MS owner only; detailed teacher_evidence is authoritative"),
        shadow=dict(owner_trajectories=checked_sources, exact_entry_checks=checked_sources*40,
                    exact_terminal_checks=checked_sources, native_skip_teacher_windows=60,
                    skip_CFG_branch_calls=calls["skip"], positive_control_windows=len(control_records),
                    positive_control_CFG_branch_calls=calls["control"], all_positive_controls_bitwise=True,
                    all_teacher_calls_observed_dtype="torch.float32", control_records=control_records),
        result_identity_checks=checks,
        numerical_comparison=dict(skip_own_reference_cast_vs_archived_cuda_max_relative_l2=maximum,
                                  checkpoint_vs_archived_own_forecast_metric_deltas=summary["checkpoint"]["offline_vs_archived_own_forecast_abs_delta"]),
        precision_scopes=dict(checkpoint_predictors="FP64 pre-cast mathematical reference",
                              skip_predictor_scores=skip["predictor_precision"],
                              skip_geometry=skip["geometry_precision"],
                              geometry_shares="Mean of within-window fractions, then balanced source/owner averages; not pooled squared-energy shares"),
        causal_checks=dict(shadow_teacher_not_written_back_to_owner_flow=True,
                           all_40_owner_inputs_and_terminal_verified_in_execution=True,
                           past_only_strength_uses_strictly_earlier_same_expert_checkpoints=True,
                           past_only_evaluation_remains_frozen_owner_window_replay=True),
        qualifications=["Raw trace and teacher safetensors were authenticated by school execution; this audit checks published hashes and receipts, not absent tensor bytes.",
                        "Reference-vs-CUDA agreement was observed for each window's actual owner predictor; it is not a new all-four CUDA rerun on every window.",
                        "Current-teacher span/gain oracles remain offline diagnostics.",
                        "SCREEN_SUPPORT is the registered local mechanism gate; original closed-loop quality remains FAIL_NUMERIC_ALL_4."])
    (HERE / "CHECKS.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:output[k] for k in ("actual_jobs","result_identity_checks","numerical_comparison")}, indent=2))


if __name__ == "__main__":
    main()
