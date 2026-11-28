#!/usr/bin/env python3
"""Standard-library CPU acceptance for the five-video planner and asset DAG.

All mutable fixtures live in TemporaryDirectory. No real images/prompts,
model loading, network operation, GPU job, or experiment execution is used.
"""
import argparse
from contextlib import redirect_stdout
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import sys
import tempfile
from types import SimpleNamespace


sys.dont_write_bytecode = True


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rejected(call):
    try:
        call()
    except (ValueError, AssertionError) as error:
        return str(error)
    raise AssertionError("Invalid fixture was accepted")


def output_of(call):
    stream = io.StringIO()
    with redirect_stdout(stream):
        call()
    return json.loads(stream.getvalue())


def snapshot(root):
    return {str(p.relative_to(root)): sha(p) for p in root.rglob("*") if p.is_file()}


def run(bundle):
    source = bundle / "tools/plan.py"
    imported_sha = sha(source)
    spec = importlib.util.spec_from_file_location("ffnds_planner_under_test", source)
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    _, suite, cohort = plan.load_bundle(bundle)
    results = []

    def case(name, call):
        try:
            details = call()
            results.append({"name": name, "status": "PASS", "details": details})
        except Exception as error:
            results.append({"name": name, "status": "FAIL",
                            "error_type": type(error).__name__, "error": str(error)})

    def build(names=None, mode="full", timing=True):
        families = plan.selection(suite, names)
        return plan.build_plan(suite, cohort, families, mode, timing)

    def core_budget():
        contract = plan.validate(suite, cohort)
        dag = build()
        budget = dag["budget"]
        require(budget["quality_slots"] == 60, "Core quality budget must be 60")
        require(budget["new_quality_originals_if_reuse_verified"] == 55,
                "Five verified archived references must leave 55 new originals")
        require(budget["max_archived_quality_reuse"] == 5, "Only five quality originals are reusable")
        order = {key: i for i, key in enumerate(dag["topological_order"])}
        expected = {s["source_id"] for s in cohort["sources"]}
        require(len(expected) == 5, "Five distinct sources required")
        for family in dag["selected_families"]:
            videos = [n for n in dag["nodes"] if n["kind"] == "video_artifact" and n["family_id"] == family]
            require(len(videos) == 5 and {n["source_id"] for n in videos} == expected,
                    "Family does not have exactly its five unique source slots: " + family)
        for node in dag["nodes"]:
            require(all(order[d] < order[node["id"]] for d in node["requires"]), "Invalid DAG ordering")
        bad = copy.deepcopy(cohort)
        bad["sources"].pop()
        require(bool(rejected(lambda: plan.validate(suite, bad))), "Four-source cohort was accepted")
        return {"core_families": contract["core_families"], "quality_slots": 60,
                "new_originals_after_verified_reuse": 55, "one_original_per_family_source": True}

    def prefix_cost():
        names = [f["family_id"] for f in suite["families"]
                 if f["model_namespace"] == "d4" and f["role"] == "candidate" and f["tier"] == "core"]
        require(len(names) == 4, "Four core D4 candidates required")
        full, fork = build(names), build(names, "prefix-fork")
        full_tasks = [n for n in full["nodes"] if n["kind"] == "quality_full_request" and n.get("family_id") in names]
        fork_tasks = [n for n in fork["nodes"] if n["kind"] == "quality_prefix_fork"]
        require(len(full_tasks) == 20 and len(fork_tasks) == 5, "Unexpected full/fork request counts")
        full_steps = sum(4 for _ in full_tasks)
        fork_steps = sum(len(n["shared_steps"]) + len(n["family_ids"]) for n in fork_tasks)
        require((full_steps, fork_steps) == (80, 35), "D4 symbolic step budget differs")
        require(all(not n["official_request_latency_eligible"] for n in fork_tasks),
                "Fork generation cannot become official request latency")
        require(full["budget"]["quality_slots"] == fork["budget"]["quality_slots"] == 25,
                "Forks changed the number of original quality videos")
        return {"four_candidate_full_steps": full_steps, "source_online_fork_steps": fork_steps,
                "candidate_originals": 20, "reference_slots": 5,
                "step_count_is_throughput_accounting_not_measured_speedup": True}

    def closure():
        w8 = set(build(["n40_layer_w8_host"])["selected_families"])
        require(w8 == {"n40_dense", "n40_layer_w4_host", "n40_layer_w8_host"}, "W8 prerequisite closure mismatch")
        base = {"n40_dense", "n40_flow_hold_s18", "n40_flow_vgen_s18",
                "n40_flow_scalar_s18", "n40_flow_ms_r2_s18"}
        paired_s14 = {"n40_flow_ms_r2_s14", "n40_flow_vgen_s14"}
        selected = {}
        for family in sorted(paired_s14):
            got = set(build([family])["selected_families"])
            require(got == base | paired_s14, "Paired S14 prerequisite closure mismatch: " + family)
            selected[family] = sorted(got)
        return {"W8": sorted(w8), "S14": selected}

    def gate_does_not_mask_online_leak():
        controlled = copy.deepcopy(suite)
        gate = next(a for a in controlled["assets"] if a["id"] == "gate:flow_extension")
        gate["requires"].append("capture:native40_dense_trace")
        families = plan.selection(controlled, ["n40_flow_ms_r2_s14"])
        # Prior offline evidence may legitimately inform a decision gate.
        plan.build_plan(controlled, cohort, families, "full", False)
        leaking = copy.deepcopy(controlled)
        leaking["assets"].append({"id": "synthetic:ordinary_codec_asset", "kind": "compiled_asset",
                                  "producer": "synthetic regression fixture",
                                  "requires": ["capture:native40_dense_trace"]})
        owner = next(f for f in leaking["families"] if f["family_id"] == "n40_flow_ms_r2_s14")
        require("gate:flow_extension" in owner["asset_requires"], "Fixture family must already have its gate")
        owner["asset_requires"].append("synthetic:ordinary_codec_asset")
        selected = plan.selection(leaking, ["n40_flow_ms_r2_s14"])
        message = rejected(lambda: plan.build_plan(leaking, cohort, selected, "full", False))
        require("Offline teacher trace in runtime dependency ancestry" in message,
                "Fixture was rejected for a reason other than the hidden oracle-data path")
        return {"gate_control_evidence_allowed": True, "ordinary_asset_oracle_path_rejected": message,
                "unrelated_gate_does_not_exempt_online_data_dependencies": True}

    def minimal_int8():
        dag = build(["d4_c128i8_sidecar"])
        ids = {n["id"] for n in dag["nodes"]}
        require("d4_c64_basis" not in ids and "d4_c_moments" not in ids,
                "Selecting INT8 alone incorrectly requests the C64 basis/moments")
        return {"selected": dag["selected_families"], "C64_training_dependency": False}

    def contrast_selection():
        dag = build(["d4_c64_sidecar", "d4_c128i8_sidecar"])
        ids = {n["id"] for n in dag["nodes"]}
        require("comparison:cg_d4_observation" not in ids,
                "Two sidecars provide no complete decoded-versus-sidecar observation contrast")
        require("comparison:cg_d4_codec" in ids, "The valid equal-interface codec contrast is missing")
        return {"empty_observation_report": False, "valid_codec_report": True}

    def diagnostics_and_timing():
        dag = build()
        by_id = {n["id"]: n for n in dag["nodes"]}
        source_ids = [s["source_id"] for s in cohort["sources"]]
        flow_families = [f for f in dag["selected_families"] if f.startswith("n40_flow_")]
        for family in flow_families:
            node = by_id["diagnostic:" + family]
            owners = [by_id[d] for d in node["requires"] if by_id[d]["kind"] == "candidate_owned_trace"]
            require(len(owners) == 1 and owners[0]["family_id"] == family,
                    "Flow diagnostics lack their own candidate trace: " + family)
            require(set(owners[0]["requires"]) == {"video:" + family + ":" + s for s in source_ids},
                    "Candidate trace is not bound to all five own trajectories")
            quality = [n for n in dag["nodes"] if n["kind"] == "quality_full_request"
                       and n.get("family_id") == family]
            require(not any("capture:native40_dense_trace" in n["requires"] for n in quality),
                    "Dense diagnostic trace is an online candidate input")
        timings = [n for n in dag["nodes"] if n["kind"] == "fresh_paired_full_requests"]
        require(len(timings) == 50, "Core timing should contain 50 fresh paired-source tasks")
        for node in timings:
            require(not node["archive_seconds_eligible"] and not node["prefix_fork_eligible"],
                    "Historical/fork time admitted into clean timing")
            require(node["same_allocation"] and "screen:" + node["family_id"] in node["requires"],
                    "Fresh paired timing lacks a same-allocation or screen prerequisite")
        return {"own_trace_flow_families": len(flow_families), "fresh_paired_source_tasks": 50,
                "historical_seconds_eligible": False, "diagnostics_feed_online_trajectory": False}

    def immutable_materialize():
        with tempfile.TemporaryDirectory(prefix="ffnds-plan-freeze-") as temporary:
            out = Path(temporary) / "work"
            args = SimpleNamespace(out=out, family=["d4_c128i8_sidecar"], include_conditional=False,
                                   quality_mode="full", include_timing=True, d4_reference="archive")
            output_of(lambda: plan.materialize(args, bundle, suite, cohort))
            first = snapshot(out)
            output_of(lambda: plan.materialize(args, bundle, suite, cohort))
            require(first == snapshot(out), "Identical materialization changed frozen bytes")
            changed = copy.copy(args)
            changed.family = ["d4_c64_sidecar"]
            message = rejected(lambda: output_of(lambda: plan.materialize(changed, bundle, suite, cohort)))
            require(first == snapshot(out), "Rejected selection mutation changed frozen output")
            requests = list(out.glob("families/*/requests/*.json"))
            require(len(requests) == 10, "One candidate and reference must yield ten quality requests")
            return {"same_spec_byte_idempotent": True, "selection_mutation_rejected": message,
                    "unchanged_after_rejection": True, "requests": 10}

    def fresh_reference_branch():
        with tempfile.TemporaryDirectory(prefix="ffnds-plan-fresh-reference-") as temporary:
            out = Path(temporary) / "fresh"
            args = SimpleNamespace(out=out, family=["d4_c128i8_sidecar"], include_conditional=False,
                                   quality_mode="full", include_timing=False, d4_reference="render")
            output_of(lambda: plan.materialize(args, bundle, suite, cohort))
            dag = json.loads((out / "TASK_DAG.json").read_text())
            nodes = {n["id"]: n for n in dag["nodes"]}
            require("d4_reference_archive" not in nodes,
                    "Fresh reference rendering is incorrectly blocked by the archive")
            reference_requests = [n for n in dag["nodes"]
                                  if n["kind"] == "quality_full_request"
                                  and n.get("family_id") == "d4_frozen_reference"]
            require(len(reference_requests) == 5, "Fresh reference must render all five sources")
            require(all(not n.get("archive_reuse") for n in reference_requests),
                    "Fresh rendering is mislabeled as archived reuse")
            require(dag["budget"]["max_archived_quality_reuse"] == 0 and
                    dag["budget"]["new_quality_originals_if_reuse_verified"] == 10,
                    "Fresh candidate-plus-reference budget must contain ten new originals")
            require(all("d4_frozen_runtime_binding" in n["requires"] for n in reference_requests),
                    "Fresh reference lacks its bound frozen runtime")
            return {"reference_render_tasks": 5, "archive_dependency": False,
                    "fresh_reference_runtime_binding": True, "new_quality_originals": 10}

    def receipt_safety():
        with tempfile.TemporaryDirectory(prefix="ffnds-plan-receipt-") as temporary:
            root = Path(temporary)
            (root / "receipts").mkdir()
            nodes = [{"id": "parent", "kind": "external_binding", "requires": [], "status": "PLANNED"},
                     {"id": "child", "kind": "compiled_asset", "requires": ["parent"], "status": "PLANNED"},
                     {"id": "consumer", "kind": "quality_full_request", "requires": ["child"], "status": "PLANNED"}]
            test_plan = {"suite_sha256": "a" * 64, "nodes": nodes,
                         "topological_order": ["parent", "child", "consumer"]}
            (root / "TASK_DAG.json").write_text(json.dumps(test_plan))
            payload = root / "synthetic.txt"
            payload.write_text("synthetic artifact\n")

            def receipt(node):
                return {"schema": "FFNDS_EXTERNAL_ARTIFACT_RECEIPT_V1", "suite_sha256": "a" * 64,
                        "asset_id": node["id"], "spec_sha256": plan.digest(node), "status": "COMPLETE",
                        "producer_identity": {"implementation_sha256": "b" * 64,
                                              "runtime_binding_sha256": "c" * 64},
                        "files": [{"path": "synthetic.txt", "sha256": sha(payload)}]}

            (root / "receipts/child.json").write_text(json.dumps(receipt(nodes[1])))
            missing = output_of(lambda: plan.status(SimpleNamespace(root=root)))
            require(missing["usable_with_dependencies"] == 0, "A child without its parent became usable")
            require(any(x["id"] == "child" for x in missing["observed_but_unusable"]),
                    "Missing-parent artifact was not distinguished from usable output")
            payload.write_text("modified after receipt\n")
            contaminated = output_of(lambda: plan.status(SimpleNamespace(root=root)))
            require(contaminated["usable_with_dependencies"] == 0 and contaminated["invalid_receipts"],
                    "Hash-contaminated artifact became usable")
            (root / "receipts/child.json").write_text(json.dumps(receipt(nodes[1])))
            (root / "receipts/parent.json").write_text(json.dumps(receipt(nodes[0])))
            valid = output_of(lambda: plan.status(SimpleNamespace(root=root)))
            require(valid["usable_with_dependencies"] == 2, "Valid complete dependency chain was rejected")
            require(any(x["id"] == "consumer" for x in valid["ready_for_its_named_producer"]),
                    "Consumer did not become ready after its real dependency chain")
            # A completed screen artifact with a failed decision cannot activate a consumer.
            nodes[1]["kind"] = "screen_decision"
            (root / "TASK_DAG.json").write_text(json.dumps(test_plan))
            gate = receipt(nodes[1]); gate["decision"] = "FAIL"
            (root / "receipts/child.json").write_text(json.dumps(gate))
            failed_gate = output_of(lambda: plan.status(SimpleNamespace(root=root)))
            require(failed_gate["usable_with_dependencies"] == 1,
                    "A FAIL screen became a usable prerequisite")
            return {"missing_parent_usable": False, "changed_payload_usable": False,
                    "valid_chain_usable_nodes": 2, "failed_screen_usable": False}

    def summary_guards():
        with tempfile.TemporaryDirectory(prefix="ffnds-plan-summary-") as temporary:
            root = Path(temporary)
            columns = ["family_id", "source_id", "reference_family", "metric", "candidate", "reference"]
            base_rows = [{"family_id": "d4_c64_sidecar", "source_id": s["source_id"],
                          "reference_family": "d4_frozen_reference", "metric": "imaging_quality",
                          "candidate": "0.91", "reference": "0.90"} for s in cohort["sources"]]

            def summarize(rows, name):
                path = root / (name + ".csv")
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=columns)
                    writer.writeheader(); writer.writerows(rows)
                out = root / (name + ".json")
                output_of(lambda: plan.summarize(SimpleNamespace(input=path, out=out), suite, cohort))
                return json.loads(out.read_text())

            partial = summarize(base_rows[:4], "partial")
            require(partial["groups"][0]["status"] == "PARTIAL", "A missing source was silently dropped")
            duplicate = rejected(lambda: summarize(base_rows + [base_rows[0]], "duplicate"))
            cross = copy.deepcopy(base_rows)
            for row in cross:
                row["reference_family"] = "n40_dense"
            cross_error = rejected(lambda: summarize(cross, "cross_namespace"))
            complete = summarize(base_rows, "five")
            require(complete["groups"][0]["n_sources"] == 5 and not complete["artifact_identity_verified"],
                    "A numeric CSV summary overstated artifact validation")
            return {"missing_source_status": "PARTIAL", "duplicate_rejected": duplicate,
                    "cross_model_rejected": cross_error, "five_source_numeric_summary": True}

    def cpu_fixture_is_not_runtime_acceptance():
        with tempfile.TemporaryDirectory(prefix="ffnds-plan-cpu-acceptance-") as temporary:
            root = Path(temporary)
            (root / "receipts").mkdir()
            acceptance = {"id": "acceptance:fixture", "kind": "acceptance", "requires": [], "status": "PLANNED"}
            consumer = {"id": "runtime:fixture", "kind": "quality_full_request",
                        "requires": [acceptance["id"]], "status": "PLANNED"}
            (root / "TASK_DAG.json").write_text(json.dumps({"suite_sha256": "a" * 64,
                "nodes": [acceptance, consumer], "topological_order": [acceptance["id"], consumer["id"]]}))
            payload = root / "cpu_fixture.txt"
            payload.write_text("CPU fixture protocol test only; no target-device evidence\n")
            receipt = {"schema": "FFNDS_EXTERNAL_ARTIFACT_RECEIPT_V1", "suite_sha256": "a" * 64,
                       "asset_id": acceptance["id"], "spec_sha256": plan.digest(acceptance),
                       "status": "COMPLETE", "decision": "PASS", "evidence_kind": "CPU_FIXTURE_ONLY",
                       "producer_identity": {"implementation_sha256": "b" * 64,
                                             "runtime_binding_sha256": "c" * 64},
                       "files": [{"path": payload.name, "sha256": sha(payload)}]}
            (root / "receipts/acceptance.json").write_text(json.dumps(receipt))
            result = output_of(lambda: plan.status(SimpleNamespace(root=root)))
            require(result["observed_valid_file_receipts"] == 1, "Fixture should remain a valid observed file receipt")
            require(result["usable_with_dependencies"] == 0,
                    "CPU-only PASS was promoted to target-device/model acceptance")
            require(any(n["id"] == consumer["id"] for n in result["blocked"]),
                    "CPU-only acceptance unblocked a runtime consumer")
            return {"PASS_CPU_fixture_observed": True, "usable_for_target_runtime": False,
                    "runtime_consumer_blocked": True, "actual_target_device_test_performed": False}

    def synthetic_input_hashes():
        with tempfile.TemporaryDirectory(prefix="ffnds-plan-inputs-") as temporary:
            root = Path(temporary)
            fixture_cohort = {"sources": []}
            catalog = []
            for i in range(5):
                image = root / ("synthetic_bytes_" + str(i) + ".bin")
                image.write_bytes(("SYNTHETIC_NOT_AN_IMAGE_" + str(i)).encode())
                prompt = "Synthetic prompt fixture " + str(i)
                source = "synthetic_" + str(i)
                fixture_cohort["sources"].append({"source_id": source, "source_cluster_id": "synthetic_cluster_" + str(i),
                    "image_sha256": sha(image), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "seed": 42})
                catalog.append({"source_id": source, "image_path": image.name, "prompt": prompt, "seed": 42})
            path = root / "catalog.json"
            path.write_text(json.dumps(catalog))
            args = SimpleNamespace(catalog=path, out=root / "resolved.json")
            valid = output_of(lambda: plan.bind_inputs(args, fixture_cohort))
            require(valid["status"] == "FIVE_INPUT_IDENTITIES_VERIFIED", "Valid synthetic identity set failed")
            catalog[0]["prompt"] += " changed"
            path.write_text(json.dumps(catalog))
            args.out = root / "invalid.json"
            message = rejected(lambda: output_of(lambda: plan.bind_inputs(args, fixture_cohort)))
            require(not args.out.exists(), "Wrong-prompt fixture produced a bound output")
            return {"synthetic_only": True, "valid_hashes": True, "wrong_prompt_rejected": message,
                    "real_images_or_prompts_used": False}

    case("fixed_five_sources_and_60_55_budget", core_budget)
    case("D4_prefix_fork_35_vs_80_symbolic_steps", prefix_cost)
    case("W8_and_S14_family_dependency_closure", closure)
    case("screen_control_edge_does_not_mask_online_oracle_leak", gate_does_not_mask_online_leak)
    case("INT8_only_avoids_C64_training", minimal_int8)
    case("partial_family_selection_preserves_valid_contrasts", contrast_selection)
    case("candidate_owned_diagnostics_and_fresh_timing", diagnostics_and_timing)
    case("materialize_idempotence_and_selection_freeze", immutable_materialize)
    case("D4_fresh_reference_render_avoids_archive_dependency", fresh_reference_branch)
    case("receipt_hash_dependency_and_decision_gates", receipt_safety)
    case("CPU_fixture_PASS_cannot_become_runtime_acceptance", cpu_fixture_is_not_runtime_acceptance)
    case("source_summary_missing_duplicate_cross_model_guards", summary_guards)
    case("synthetic_input_binding_prompt_hash", synthetic_input_hashes)
    unchanged = sha(source) == imported_sha
    if not unchanged:
        results.append({"name": "planner_source_stable_during_acceptance", "status": "FAIL",
                        "error": "plan.py changed during verification; rerun against the final source"})
    passed = sum(x["status"] == "PASS" for x in results)
    return {"schema": "FFNDS_PLANNER_CPU_ACCEPTANCE_V1",
            "status": "PASS_CPU_PLANNER_ACCEPTANCE" if passed == len(results) else "FAIL_CPU_PLANNER_ACCEPTANCE",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
            "dependency_scope": "Python standard library only",
            "evidence_kind": "CPU_STATIC_DAG_AND_SYNTHETIC_ARTIFACT_PROTOCOL_ACCEPTANCE",
            "new_GPU_jobs": 0, "new_model_forwards": 0, "new_videos": 0,
            "tested_artifacts": {"plan.py_sha256_at_import": imported_sha,
                                 "plan.py_unchanged_during_run": unchanged,
                                 "build_suite.py_sha256": sha(bundle / "tools/build_suite.py"),
                                 "SUITE.json_sha256": sha(bundle / "protocol/SUITE.json"),
                                 "COHORT.json_sha256": sha(bundle / "protocol/COHORT.json"),
                                 "verify_plan.py_sha256": sha(__file__)},
            "passed": passed, "failed": len(results) - passed, "checks": results,
            "scope": "Validates experiment planning, dependency and artifact bookkeeping; no CUDA adapter or model/video quality acceptance is implied."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    result = run(bundle)
    target = args.out or bundle / "PLANNER_ACCEPTANCE.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "passed": result["passed"], "failed": result["failed"],
                      "failures": [x for x in result["checks"] if x["status"] == "FAIL"],
                      "report": str(target), "new_GPU_jobs": 0}, ensure_ascii=False, indent=2))
    return 0 if result["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
