"""Bind all 250 original videos; score F/A/J and strictly reuse 700 D/M cells.

The alternative --rescore-baselines evaluates all five arms in one actual
metric context. It still reuses the original D/M videos, not historical timing.
"""
from __future__ import annotations
import argparse
from pathlib import Path

from combo_runtime import HERE, digest, load_snapshot, verify_bundle
from eval_common import (ROOT, ALIASES, ARMS, DIMS, GEOMETRY, NEW_ARMS, artifact, check_pair,
                         read, reference_index, require, save, selection_sha, validate_cohort)


def validate_reuse(previous_binding, scope_sha, evaluator_sha, cohort, records):
    index = reference_index()
    require(previous_binding is not None, "Pass the original school metric binding or choose --rescore-baselines")
    require(digest(previous_binding) == index["original_metric_binding_sha256"], "Original metric binding bytes differ")
    old = read(previous_binding)
    require(old["metric_scope_sha256"] == scope_sha == index["metric_scope_sha256"], "Metric context changed; rescore all five arms")
    require(old["evaluator_sha256"] == evaluator_sha == index["evaluator_sha256"], "Evaluator changed; rescore all five arms")
    require(old["generation_run_sha256"] == index["generation_run_sha256"], "Original score/generation link differs")
    require(old["cohort_sha256"] == index["original_private_cohort_sha256"], "Original metric cohort differs")
    old_rows = {r["source"]:r for r in old["records"]}
    frozen = {r["source_id"]:r for r in index["sources"]}
    reused = {d:{a:{"rows":[]} for a in ALIASES} for d in DIMS}
    for row in records:
        sid = row["source"]
        o, expected = old_rows[sid], frozen[sid]
        for key in ("image_sha256","prompt_sha256","source_cluster_id"):
            require(row[key] == o[key] == expected[key], "Old score input identity differs: " + sid + "/" + key)
        for arm, old_arm in ALIASES.items():
            video, old_video, frozen_video = row["videos"][arm], o["videos"][old_arm], expected["videos"][arm]
            require(video["sha256"] == old_video["sha256"] == frozen_video["mp4_sha256"], "Old score video differs")
            require(video["rgb_sha256"] == old_video["rgb_sha256"] == frozen_video["decoded_rgb24_sha256"], "Old score RGB differs")
            for dim in DIMS:
                reused[dim][arm]["rows"].append(dict(source=sid,score=frozen_video["scores"][dim],eligible=True,
                                                    provenance="exact original video and frozen raw-score identity"))
    return reused, dict(status="BOUND_REUSE", original_binding=str(previous_binding),
        original_binding_sha256=digest(previous_binding), reference_index_sha256=digest(ROOT/"evidence/REFERENCE_REUSE_INDEX.json"),
        raw_score_sha256=index["raw_score_sha256"], cells=700, scope_sha256=scope_sha,
        note="Public original scores were cross-checked against CSV and summary; school binding, inputs and original video bytes verified here")


def build(args):
    verify_bundle()
    cohort = validate_cohort(args.cohort)
    run, scope = read(args.run), read(args.metric_scope)
    require(run["status"] == "COMPLETE" and run["phase"] == "quality", "Expected complete quality generation")
    require(run.get("execution_selection_sha256") == selection_sha(), "Quality execution selection differs")
    require(run["cohort_sha256"] == digest(args.cohort), "Generation cohort differs")
    require(run["adapter_sha256"] == digest(HERE/"combo_runtime.py"), "Generation adapter differs")
    require(digest(args.metric_scope) == args.metric_scope_sha256, "Current metric scope differs")
    for key in ("metric_project_root","quality_reference_dir","quality_reference_sha256","metric_package_versions",
                "metric_cache_root","metric_site_packages","metric_asset_sha256","metric_code_sha256","metric_seed"):
        require(key in scope, "Metric scope missing: " + key)
    evaluator = load_snapshot("eval_anchor10")
    evaluator_path = HERE/"source/eval_anchor10.py"
    evaluator_sha = digest(evaluator_path)
    people = cohort["sources"]
    quality = {r["source_id"]:r for r in run["quality"]}
    require(len(run["quality"]) == len(quality) == 50, "Expected fifty unique completed quality source rows")
    require(set(quality) == {p["source_id"] for p in people}, "Unexpected/missing quality source")
    image_root = Path(scope["metric_project_root"])/"vbench2_beta_i2v/data/crop/16-9"
    records=[]
    for person in people:
        sid=person["source_id"]
        q=quality[sid]
        require(set(q["arms"]) == set(ARMS), "Incomplete comparison: " + sid)
        check_pair(q["arms"])
        image=Path(person["image_path"]).resolve()
        image_name=person.get("image_name",image.name)
        require(Path(image_name).name == image_name, "Invalid image basename")
        evaluator.verify(image,person["image_sha256"])
        evaluator.verify(image_root/image_name,person["image_sha256"])
        row={k:person[k] for k in ("source_id","source_cluster_id","image_sha256","prompt","prompt_sha256","stratum","category")}
        row.update(source=sid,seed=42,sample_index=0,image_name=image_name,image_path=str(image),
                   original_dimension_tags=person.get("original_dimension_tags",person.get("dimensions",[])),
                   dimensions=list(DIMS),videos={})
        for arm in ARMS:
            wrapped=q["arms"][arm]
            if arm in NEW_ARMS:
                require(wrapped["arm"] == arm and wrapped["source_manifest_sha256"] == run["cohort_sha256"], "Candidate input/arm identity differs")
                require(wrapped["runner_sha256"] == run["adapter_sha256"], "Candidate adapter identity differs")
            root=run["output_root"]
            if arm in ALIASES:
                root=run["archive_root"]
            elif arm in q["reused_arms"]:
                root=run["j11_resume_output_root"]
            row["videos"][arm]=artifact(root,sid,wrapped,verify_rgb=True)
            require(row["videos"][arm] == q["artifacts"][arm], "Saved and current artifact binding differ")
        records.append(row)
    if args.rescore_baselines:
        score_arms=list(ARMS)
        reused,provenance={},dict(status="ALL_SELECTED_ARMS_RESCORED",cells=0)
    else:
        score_arms=list(NEW_ARMS)
        reused,provenance=validate_reuse(args.previous_metric_binding,args.metric_scope_sha256,evaluator_sha,cohort,records)
    result=dict(schema="FFNDS_PARTIAL_INT8_JOINT_METRIC_BINDING_V1",evaluation_mode="CUSTOM_PAIRED",
        study_design="CUSTOM_PAIRED_MATCHED_EXTENSION_EXPOSED_COHORT",scoring_population="custom_all_50_bound_sources",
        cohort=str(args.cohort),cohort_sha256=digest(args.cohort),metric_scope=str(args.metric_scope),
        metric_scope_sha256=args.metric_scope_sha256,evaluator_path=str(evaluator_path),evaluator_sha256=evaluator_sha,
        builder_sha256=digest(__file__),generation_run=str(args.run),generation_run_sha256=digest(args.run),
        protocol_sha256=run["protocol_sha256"],execution_selection_sha256=selection_sha(),
        seed=42,geometry=GEOMETRY,arms=score_arms,analysis_arms=list(ARMS),
        sources=[p["source_id"] for p in people],source_count=50,source_cluster_count=50,
        real_samples_per_source_per_arm=1,decoded_rgb_verified=True,records=records,
        reused_scores=reused,reused_score_provenance=provenance,
        original_tag_counts={dim:sum(dim in r["original_dimension_tags"] for r in records) for dim in DIMS},
        human_review_status="NOT_REVIEWED")
    save(args.out,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","cohort","metric-scope","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--metric-scope-sha256",required=True)
    p.add_argument("--previous-metric-binding",type=Path)
    p.add_argument("--rescore-baselines",action="store_true")
    args=p.parse_args()
    args=argparse.Namespace(**{k:v.resolve() if isinstance(v,Path) else v for k,v in vars(args).items()})
    require(not args.out.exists(),"Choose a fresh binding output")
    result=build(args)
    print("BOUND",len(result["records"]),"sources; score arms",result["arms"],"reuse",result["reused_score_provenance"]["cells"],flush=True)


if __name__ == "__main__":
    main()
