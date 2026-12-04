#!/usr/bin/env python3
"""Recompute the Native40 S18 dev5 evidence from committed UTF-8 snapshots.

Standard-library only. This reads summaries, checks their identities and
recomputes statistics; it does not run Wan or re-hash the remote video/trace
bytes. A source cluster is the unit. All candidate comparisons and the finite
selector envelope are descriptive analyses of these five reused sources.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REF = "n40_dense"
ARMS = [REF, "n40_flow_hold_s18", "n40_flow_vgen_s18",
        "n40_flow_scalar_s18", "n40_flow_ms_r2_s18"]
SHORT = dict(zip(ARMS, ["Dense40", "Hold", "VGen", "Scalar", "MS-r2"]))


def read(name):
    return json.loads((ROOT / "source" / name).read_text())


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def csv_write(name, rows):
    with (ROOT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(values):
    return {"mean": mean(values), "minimum": min(values), "maximum": max(values),
            "positive_sources": sum(v > 0 for v in values),
            "negative_sources": sum(v < 0 for v in values),
            "zero_sources": sum(v == 0 for v in values)}


def main():
    binding = json.loads((ROOT / "SOURCE_BINDING.json").read_text())
    for item in binding["files"]:
        raw = (ROOT / item["local"]).read_bytes()
        assert len(raw) == item["bytes"]
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == item["git_blob_sha1"]
    cohort, policy = read("COHORT.json"), read("METRIC_POLICY.json")
    sources = [r["source_id"] for r in cohort["sources"]]
    assert len(sources) == len(set(sources)) == 5
    assert len({r["source_cluster_id"] for r in cohort["sources"]}) == 5
    qfile = read("N40_VBENCH_VERIFIED.json")
    scores, diagnostic = qfile["scores"], read("N40_VIDEO_AND_LATENT.json")
    published_screen, generation = read("N40_QUALITY_SCREEN.json"), read("N40_GENERATION_VERIFIED.json")
    metrics = policy["quality"]["metrics"]
    assert len(metrics) == 7 and set(scores) == set(metrics)
    assert set(diagnostic) == set(generation) == set(ARMS)
    dmetrics = list(diagnostic[REF][sources[0]])
    assert set(dmetrics) == {"rgb_rmse_0to1", "temporal_delta_rgb_mae_0to1",
                             "mean_adjacent_rgb_mae_0to1", "final_latent_relative_l2"}
    qmeans, qdelta, dmeans, motion = {}, {}, {}, {}
    quality_rows, diagnostic_rows = [], []
    published_differences = []
    for arm in ARMS:
        assert set(generation[arm]["sources"]) == set(diagnostic[arm]) == set(sources)
        qmeans[arm], qdelta[arm], dmeans[arm], motion[arm] = {}, {}, {}, {}
        for metric in metrics:
            assert set(scores[metric]) == set(ARMS)
            assert set(scores[metric][arm]["sources"]) == set(sources)
            vals = [scores[metric][arm]["sources"][s] for s in sources]
            assert all(math.isfinite(v) for v in vals)
            qmeans[arm][metric] = mean(vals)
            delta = [100 * (scores[metric][arm]["sources"][s] - scores[metric][REF]["sources"][s]) for s in sources]
            qdelta[arm][metric] = summary(delta)
            published_differences.append(abs(mean(vals) - scores[metric][arm]["score"]))
            for source, value, diff in zip(sources, vals, delta):
                quality_rows.append(dict(arm=arm, source=source, metric=metric,
                                         score=value, dense_score=scores[metric][REF]["sources"][source],
                                         candidate_minus_dense_pp=diff))
        for metric in dmetrics:
            vals = [diagnostic[arm][s][metric] for s in sources]
            assert all(math.isfinite(v) and v >= 0 for v in vals)
            dmeans[arm][metric] = mean(vals)
            for source, value in zip(sources, vals):
                diagnostic_rows.append(dict(arm=arm, source=source, metric=metric,
                                            value=value, dense_value=diagnostic[REF][source][metric]))
        for source in sources:
            v, base = (diagnostic[a][source]["mean_adjacent_rgb_mae_0to1"] for a in (arm, REF))
            motion[arm][source] = {"absolute_delta": v-base,
                                   "relative_delta_percent": 100*(v/base-1)}
    assert len(quality_rows) == 175 and len(diagnostic_rows) == 100
    assert max(published_differences) < 1e-12

    screens, influence = {}, {}
    for arm in ARMS[1:]:
        failed = []
        mean_loss = {}
        for metric, limit in policy["quality"]["primary_mean_loss_max_pp"].items():
            loss = -qdelta[arm][metric]["mean"]
            mean_loss[metric] = loss
            if loss > limit:
                failed.append(metric)
            assert abs(loss-published_screen[arm]["mean_loss_pp"][metric]) < 1e-10
        worst = {}
        for metric, limit in policy["quality"]["maximum_single_source_loss_pp"].items():
            losses = {s: 100*(scores[metric][REF]["sources"][s]-scores[metric][arm]["sources"][s]) for s in sources}
            source = max(losses, key=losses.get)
            worst[metric] = {"source": source, "loss_pp": losses[source]}
            assert source == published_screen[arm]["worst_source"][metric]["source"]
            assert abs(losses[source]-published_screen[arm]["worst_source"][metric]["loss_pp"]) < 1e-10
            if losses[source] > limit:
                failed.append("worst_"+metric)
        status = "FAIL_NUMERIC" if failed else "PASS_NUMERIC"
        assert status == published_screen[arm]["status"]
        assert failed == published_screen[arm]["failed"]
        for metric in dmetrics:
            assert abs(dmeans[arm][metric]-published_screen[arm]["mean_diagnostics"][metric]) < 1e-12
        for source in sources:
            assert abs(motion[arm][source]["relative_delta_percent"]/100 - published_screen[arm]["relative_adjacent_rgb_change_by_source"][source]) < 1e-12
        screens[arm] = {"status": status, "failed": failed, "mean_loss_pp": mean_loss, "worst_source": worst}
        losses = {s: 100*(scores["imaging_quality"][REF]["sources"][s]-scores["imaging_quality"][arm]["sources"][s]) for s in sources}
        worst_source = max(losses, key=losses.get)
        influence[arm] = {"scope": "post-hoc descriptive source influence; frozen screen unchanged",
                          "imaging_leave_one_source_out_mean_loss_pp": {s:mean(v for k,v in losses.items() if k!=s) for s in sources},
                          "removed_worst_imaging_source": worst_source,
                          "remaining_four_mean_imaging_loss_pp": mean(v for k,v in losses.items() if k!=worst_source)}

    contrasts, contrast_rows = {}, []
    for base, candidate in itertools.combinations(ARMS[1:], 2):
        key = candidate+"_minus_"+base
        contrasts[key] = {"reference":base, "candidate":candidate, "quality_pp":{}, "diagnostics":{}}
        for metric in metrics:
            values = [100*(scores[metric][candidate]["sources"][s]-scores[metric][base]["sources"][s]) for s in sources]
            contrasts[key]["quality_pp"][metric] = summary(values)
            for s, v in zip(sources, values):
                contrast_rows.append(dict(comparison=key, source=s, measure=metric,
                                          unit="percentage_point", candidate_minus_reference=v))
        for metric in dmetrics:
            values = [diagnostic[candidate][s][metric]-diagnostic[base][s][metric] for s in sources]
            contrasts[key]["diagnostics"][metric] = summary(values)
            for s, v in zip(sources, values):
                contrast_rows.append(dict(comparison=key, source=s, measure=metric,
                                          unit="raw_diagnostic_scale", candidate_minus_reference=v))

    # Exact lower bound for selecting ONE already generated candidate video per
    # source. This does not bound per-step switching, blending, or a new method.
    oracle_rows = []
    for s in sources:
        winner = max(ARMS[1:], key=lambda a:scores["imaging_quality"][a]["sources"][s])
        loss = 100*(scores["imaging_quality"][REF]["sources"][s]-scores["imaging_quality"][winner]["sources"][s])
        oracle_rows.append(dict(source=s, selected_existing_arm=winner, imaging_loss_pp=loss))
    oracle = {"scope": "POSTHOC_EXACT_FINITE_SELECTOR_BOUND: one existing complete S18 video per source",
              "excluded_claims": ["not an executable online selector", "not a bound for within-trajectory switching or output mixtures", "not a population bound"],
              "rows":oracle_rows, "mean_imaging_loss_pp":mean(r["imaging_loss_pp"] for r in oracle_rows),
              "worst_imaging_loss_pp":max(r["imaging_loss_pp"] for r in oracle_rows),
              "mean_limit_pp":policy["quality"]["primary_mean_loss_max_pp"]["imaging_quality"],
              "tail_limit_pp":policy["quality"]["maximum_single_source_loss_pp"]["imaging_quality"]}

    ids = {"mp4":[], "decoded_rgb":[], "trace":[]}
    generation_rows = []
    for arm in ARMS:
        for s in sources:
            row = generation[arm]["sources"][s]
            assert row["native_branches"] == (80 if arm==REF else 36)
            assert row["audited_handoffs"] == 39
            assert row["native_rounded_handoff_steps"] == list(range(1,40))
            assert [row["video"][k] for k in ("width","height","frames","fps")] == [832,464,81,16]
            for key, value in (("mp4",row["video"]["mp4_sha256"]),
                               ("decoded_rgb",row["video"]["decoded_rgb24_sha256"]), ("trace",row["trace_sha256"])):
                assert len(value)==64 and all(c in "0123456789abcdef" for c in value)
                ids[key].append(value)
            generation_rows.append(dict(arm=arm, source=s, job=generation[arm]["job"],
                                        native_branches=row["native_branches"], audited_handoffs=row["audited_handoffs"]))
    assert all(len(v)==len(set(v))==25 for v in ids.values())
    specs = {a: read(a+".SPEC.json") for a in ARMS[1:]}
    schedule = read("SCHEDULES.json")["S18"]
    assert len(schedule["native_steps"]) == 18 and len(schedule["prediction_steps"]) == 22
    for a, spec in specs.items():
        assert spec["reference_family"] == REF and spec["seed"] == 42
        assert spec["source_ids"] == sources and spec["full_steps"] == schedule["native_steps"]
        assert spec["native_branch_calls_per_video"] == 36
        assert not spec["recipe"]["common_flow_contract"]["internal_current_P_teachers_on_predicted_steps"]
    strong = {"hold_lower_latent_and_rgb_than_every_other_candidate_on_every_source": all(
                  diagnostic[ARMS[1]][s][m] < diagnostic[a][s][m]
                  for a in ARMS[2:] for s in sources for m in ("final_latent_relative_l2","rgb_rmse_0to1")),
              "vgen_mean_scores_above_ms_r2_on_all_seven_metrics": all(qmeans[ARMS[2]][m]>qmeans[ARMS[4]][m] for m in metrics),
              "ms_r2_activity_above_dense_all_five_sources": all(motion[ARMS[4]][s]["relative_delta_percent"]>0 for s in sources),
              "every_family_imaging_mean_still_above_one_pp_after_removing_its_worst_source": all(v["remaining_four_mean_imaging_loss_pp"]>1 for v in influence.values())}
    result = {
        "evidence_kind":"CPU_RECOMPUTATION_OF_UPLOADED_NATIVE40_S18_SUMMARIES",
        "commit":binding["commit"], "source_files_verified":len(binding["files"]),
        "score_job":qfile["job"], "score_binding_sha256":qfile["binding_sha256"],
        "statistical_unit":"source_cluster", "sources":sources, "seed":42,
        "sample_scope":cohort["sample_scope"], "reference":REF,
        "quality_cells":len(quality_rows), "diagnostic_cells":len(diagnostic_rows),
        "max_published_mean_difference":max(published_differences),
        "quality_means":qmeans, "quality_candidate_minus_dense_pp":qdelta,
        "diagnostic_means":dmeans, "motion_activity_change":motion,
        "screens":screens, "candidate_contrasts":contrasts,
        "posthoc_source_influence":influence, "posthoc_existing_video_selector_bound":oracle,
        "descriptive_relations":strong,
        "generation_summary_checks":{"videos":25,"unique_mp4_hashes":len(set(ids["mp4"])),
            "unique_decoded_rgb_hashes":len(set(ids["decoded_rgb"])),"unique_trace_hashes":len(set(ids["trace"])),
            "reported_handoffs":25*39,"jobs":{a:generation[a]["job"] for a in ARMS},
            "dense_cfg_branches_per_video":80,"s18_cfg_branches_per_video":36,
            "native_branch_reduction_percent":55.0,"rows":generation_rows},
        "evidence_boundaries":{
            "initial_and_first_four_latent_identity":"reported in N40_RESULTS.md; hashes not expanded in uploaded generation summary",
            "source_summary_hashes_recomputed":True,"remote_video_and_trace_bytes_rehashed_here":False,
            "same_window_teacher_cross_replay":"not included in this result batch; no local direction-mechanism conclusion",
            "formal_latency_and_peak_memory":"not included; native-call reduction is not wall speedup",
            "human_visual_review":"no new blind-review evidence in these summaries",
            "method_scope":"original40 guided-flow S18 replacement; not D4 C-codec or layerwise cache compression",
            "baseline_scope":"new original40 Dense80-CFG-branch reference, not archived D4 centered reference",
            "negative_result_scope":"these four S18 implementations on five reused development sources at seed42",
            "source_snapshot_scope":"exact Git blobs verified; source/model binaries and school stage not independently rerun"}}
    (ROOT/"RECOMPUTED.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    csv_write("quality_cells_175.csv",quality_rows)
    csv_write("diagnostic_cells_100.csv",diagnostic_rows)
    csv_write("candidate_contrasts.csv",contrast_rows)
    csv_write("source_selector_bound.csv",oracle_rows)
    csv_write("arm_summary.csv",[dict(arm=a,**{m+"_delta_pp":qdelta[a][m]["mean"] for m in metrics},
                                          **dmeans[a],numeric_status=screens[a]["status"]) for a in ARMS[1:]])
    print(json.dumps({"status":"PASS_NATIVE40_SUMMARY_RECOMPUTATION",
                      "source_files_verified":len(binding["files"]),"quality_cells":len(quality_rows),
                      "max_mean_roundoff":max(published_differences),
                      "screen_status":{a:r["status"] for a,r in screens.items()},
                      "selector_imaging_loss_pp":oracle["mean_imaging_loss_pp"],
                      "descriptive_relations":strong},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
