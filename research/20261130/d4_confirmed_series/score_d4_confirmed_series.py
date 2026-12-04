"""Verify the clean D4 outputs, calculate paired errors/times, and bind VBench."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, geometric_mean

import numpy as np
from safetensors.torch import load_file

import eval_anchor10


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main(stage, prior, out):
    plan_file = stage / "PLAN.json"
    plan = read(plan_file)
    ids, arms = plan["sources"], plan["arms"]
    assert len(ids) == 5 and arms == ["dense", "wide8192", "centered", "int8_sidecar"]
    geometry = (832, 464, 81, 16)
    previous = read(prior)
    records = {r["source"]: dict(r, videos={}) for r in previous["records"] if r["source"] in ids}
    timings, quality = {}, {}
    for source in ids:
        task = stage / "jobs" / source
        r = read(task / "RESULT.json")
        assert r["status"] == "complete" and r["source"] == source and r["plan_sha256"] == digest(plan_file)
        assert set(r["arms"]) == set(r["warmups"]) == set(arms)
        assert len({entry["record"]["initial"] for entry in r["arms"].values()}) == 1
        summary, files = {}, {}
        for arm in arms:
            item = r["arms"][arm]
            rec = item["record"]
            assert item["exact_archive_trace"] and item["quality_capture_in_timing_window"] is False
            assert rec["job"] == r["job"] and rec["source"] == source and rec["experts"] == [0,0,1,1]
            video = task / "runtime/output" / arm / (source + ".mp4")
            meta = dict(path=str(video), sha256=rec["video"]["mp4_sha256"], rgb_sha256=rec["video"]["decoded_rgb24_sha256"])
            records[source]["videos"][arm] = meta
            latent_path = task / (arm + ".final.safetensors")
            assert digest(latent_path) == item["final_latent_sha256"]
            files[arm] = (eval_anchor10.decode(meta, geometry), load_file(str(latent_path))["latent"].double())
            summary[arm] = dict(wall=rec["wall"], gpu_steps=sum(rec["step_ms"])/1000,
                peak_allocated_gib=rec["peak_allocated"]/2**30, peak_reserved_gib=rec["peak_reserved"]/2**30,
                initial=rec["initial"], video_sha256=meta["sha256"])
        quality[source] = {}
        for arm, (clip, latent) in files.items():
            ref_results = {}
            adjacent = fmean(float(np.abs(np.subtract(x, y, dtype=np.int16)).mean()) for x,y in zip(clip[1:],clip[:-1]))/255
            for reference in ("dense", "centered"):
                ref_clip, ref_latent = files[reference]
                p = eval_anchor10.pixel_distance(clip, ref_clip)
                ref_results[reference] = dict(rgb_rmse_0to1=math.sqrt(p["mse"])/255,
                    temporal_delta_rgb_mae_0to1=p["temporal_delta_mae"]/255,
                    final_latent_relative_l2=float((latent-ref_latent).norm()/ref_latent.norm()))
            quality[source][arm] = dict(adjacent_rgb_mae_0to1=adjacent, relative_to=ref_results)
        timings[source] = dict(job=r["job"], order=r["order"], cold_init_seconds=r["cold_init_seconds"],
                               warmup_seconds=r["warmups"], arms=summary)
        print("D4_SERIES_DIAGNOSTICS_COMPLETE", source, flush=True)
    comparisons = {}
    for arm, reference in (("wide8192", "dense"), ("centered", "wide8192"), ("centered", "dense"),
                           ("int8_sidecar", "centered"), ("int8_sidecar", "dense")):
        per_source = {}
        for source, r in timings.items():
            m, b = r["arms"][arm], r["arms"][reference]
            per_source[source] = dict(wall_speedup=b["wall"]/m["wall"], gpu_speedup=b["gpu_steps"]/m["gpu_steps"],
                                      peak_allocated_delta_gib=m["peak_allocated_gib"]-b["peak_allocated_gib"])
        comparisons[f"{arm}_vs_{reference}"] = dict(per_source=per_source,
            wall_speedup_geomean=geometric_mean(x["wall_speedup"] for x in per_source.values()),
            gpu_speedup_geomean=geometric_mean(x["gpu_speedup"] for x in per_source.values()))
    out.mkdir(parents=True, exist_ok=True)
    eval_anchor10.save(out/"TIMING_AND_QUALITY.json", dict(sources=ids, arms=arms, quality=quality, timing=timings,
       comparisons=comparisons, protocol=plan["timing"]))
    eval_anchor10.save(out/"METRIC_BINDING.json", dict(arms=arms, sources=ids, records=[records[x] for x in ids],
       geometry=geometry, cohort=str(plan_file), cohort_sha256=digest(plan_file),
       metric_scope=previous["metric_scope"], metric_scope_sha256=previous["metric_scope_sha256"],
       evaluator_sha256=digest(Path(eval_anchor10.__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "prior", "out"):
        p.add_argument("--" + name, required=True, type=lambda x: Path(x).resolve())
    main(**vars(p.parse_args()))
