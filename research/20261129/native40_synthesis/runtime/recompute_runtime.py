"""Recompute the N40 schedule, actual receipt counts and logical byte budget.

Pure Python; no model, Torch, CUDA or new school job is invoked.
"""
from __future__ import annotations

from collections import Counter, deque
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    binding = read("SOURCE_BINDING.json")
    checked = []
    for item in binding["records"]:
        data = (ROOT / item["local_path"]).read_bytes()
        git = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        assert git == item["git_blob_sha1"], (item["local_path"], git, item["git_blob_sha1"])
        checked.append(dict(local_path=item["local_path"], git_blob_sha1=git,
                            sha256=hashlib.sha256(data).hexdigest(), bytes=len(data)))
    contract = read("source/NATIVE40_CONTRACT.json")
    spec = read("source/families__n40_flow_hold_s18__SPEC.json")
    verified = read("source/runtime_v1__N40_GENERATION_VERIFIED.json")
    schedule = spec["recipe"]["schedule"]
    native = set(schedule["native_steps"])
    predicted = set(schedule["prediction_steps"])
    assert native.isdisjoint(predicted) and native | predicted == set(range(40))
    assert contract["infer_steps"] == 40 and contract["solver"] == "native order2 UniPC"
    experts, times = contract["expert_schedule"], contract["normalized_model_times"]
    assert experts == ["high"] * 15 + ["low"] * 25
    assert all(t == s / 1000 for t, s in zip(times, contract["model_timesteps"], strict=True))
    for kind in ("scalar", "ms_r2", "vgen"):
        other = read(f"source/families__n40_flow_{kind}_s18__SPEC.json")
        assert other["recipe"]["schedule"] == schedule
        assert other["source_ids"] == spec["source_ids"]
    history, previous = deque(maxlen=4), None
    ledger = []
    for step, (expert, time) in enumerate(zip(experts, times, strict=True)):
        reset = expert != previous
        if reset:
            history.clear()
        ready = len(history) == 4
        row = dict(step=step, expert=expert, model_time=time,
                   solver_sigma=contract["solver_sigmas_FP32"][step],
                   native=step in native, predictor_reset=reset,
                   solver_history_reset_at_expert_selection=False, native_history_before=list(history),
                   forecast_available=ready, native_checkpoint_forecast=ready and step in native)
        if ready:
            oldest, anchor = history[0], history[-1]
            span = times[oldest] - times[anchor]
            assert span > 0
            row.update(history_time_span=span, model_time_after_latest_native=times[anchor] - time,
                       rho_time=(times[anchor] - time) / span,
                       steps_since_latest_native=step - anchor)
        else:
            assert step in native
        ledger.append(row)
        if step in native:
            history.append(step)
        previous = expert
    skipped = [row for row in ledger if not row["native"]]
    assert len(skipped) == 22 and all(row["forecast_available"] for row in skipped)
    maximum = max(skipped, key=lambda row: row["rho_time"])
    above_one = [row["step"] for row in skipped if row["rho_time"] > 1]
    checkpoint_steps = [row["step"] for row in ledger if row["native_checkpoint_forecast"]]
    assert len(checkpoint_steps) == 10
    received = []
    for family, item in verified.items():
        assert set(item["sources"]) == set(spec["source_ids"])
        expected_calls = 80 if family == "n40_dense" else 36
        for source, record in item["sources"].items():
            assert record["native_branches"] == expected_calls
            assert record["audited_handoffs"] == 39
            assert record["native_rounded_handoff_steps"] == list(range(1,40))
            assert [record["video"][x] for x in ("frames", "width", "height", "fps")] == [81,832,464,16]
            assert len(record["trace_sha256"]) == 64
            received.append(dict(family=family, source=source, job=item["job"],
                                 native_branches=expected_calls, audited_cast_handoffs=39,
                                 uploaded_has_predictions="predictions" in record,
                                 uploaded_has_wall="instrumented_request_seconds" in record))
    assert len(received) == 25
    assert all(not row["uploaded_has_predictions"] and not row["uploaded_has_wall"] for row in received)
    elements = math.prod(contract["latent_shape"])
    field_bytes = elements * 4
    by_expert = {e: dict(total_steps=experts.count(e), native_steps=sum(experts[s] == e for s in native),
                         predicted_steps=sum(experts[s] == e for s in predicted)) for e in ("high", "low")}
    result = dict(
        schema="ffnds_native40_runtime_recomputation_v1",
        evidence_commit=binding["evidence_commit"],
        evidence_kind="STATIC_SOURCE_AND_PUBLISHED_RECEIPT_RECOMPUTATION",
        model_forward=False, gpu_execution=False,
        source_files_checked=checked,
        schedule=dict(id="S18", solver_steps=40, native_steps=sorted(native), prediction_steps=sorted(predicted),
                      by_expert=by_expert, switch_step=15,
                      denoiser_CFG_branches_dense=80, denoiser_CFG_branches_s18=36,
                      branch_call_reduction_fraction=1-36/80,
                      ideal_denoiser_only_ratio=40/18,
                      predictor_calls=40, cold_start_calls=8, actual_forecasts=32,
                      native_checkpoint_forecast_steps=checkpoint_steps,
                      native_history_observations=18, solver_step_post_calls=40,
                      fresh_current_internal_P_queries_on_prediction_steps=0),
        extrapolation=dict(definition="(tau_latest_native - tau_current)/(tau_oldest_native - tau_latest_native)",
                           maximum_skip=dict(step=maximum["step"], expert=maximum["expert"], rho_time=maximum["rho_time"]),
                           skip_steps_above_one=above_one, above_one_count=len(above_one),
                           above_one_fraction=len(above_one)/22,
                           first_high_skip_interval=[row for row in skipped if 4 <= row["step"] <= 8],
                           first_low_skip_interval=[row for row in skipped if 19 <= row["step"] <= 23],
                           first_intervals_skip_fraction=10/22,
                           high_first_two_intervals_skip_fraction=9/22,
                           interpretation="Static extrapolation distance only; no measured causal attribution."),
        logical_bytes=dict(latent_shape=contract["latent_shape"], elements=elements,
                           single_FP32_field=field_bytes,
                           four_native_pairs_FP32=8*field_bytes,
                           four_native_pairs_FP32_MiB=8*field_bytes/2**20,
                           quality_trace_stored_41_latents_plus40_flows=81*field_bytes,
                           instrumented_D2H_40_before40_flow40_after=120*field_bytes,
                           instrumented_D2H_GiB=120*field_bytes/2**30,
                           two_FP64_stacks_4_states4_flows=16*field_bytes,
                           scope="Logical payload; excludes model, solver states, allocator and other workspaces; not measured peak."),
        published_receipts=received,
        total=dict(videos=25, candidates=20, solver_updates=25*40,
                   CFG_branch_calls=sum(x["native_branches"] for x in received),
                   audited_rounded_handoffs=sum(x["audited_cast_handoffs"] for x in received),
                   already_available_candidate_native_checkpoint_teacher_windows=4*5*len(checkpoint_steps)),
        excluded_claims=["No clean paired latency or peak memory result is in the uploaded summary.",
                         "No same-input teacher at planned skip windows 6/21/32 is in the uploaded summary.",
                         "Native refresh does not reset the candidate latent or UniPC history to Dense."])
    (ROOT / "RUNTIME_RECOMPUTED.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "S18_STEP_LEDGER.json").write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(checked_files=len(checked), totals=result["total"], schedule=result["schedule"],
                         extrapolation_max=result["extrapolation"]["maximum_skip"], bytes=result["logical_bytes"]), indent=2))


if __name__ == "__main__":
    main()
