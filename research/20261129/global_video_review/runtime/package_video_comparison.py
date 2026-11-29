"""Authenticate complete native40 clips and build an unretimed 2x2 comparison.

Dense/Hold/VGen reuse the published native40 originals, never the D4 cohort's
old videos. mHold must be a completed single-source closed-loop run. An explicit
--archived-only mode can package the existing three clips without claiming a
new method video. The original clips remain byte-identical in the output.
The fixed source is user-selected vbi_1095, seed 42.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FROZEN = REPO / "research/20261129/native40_synthesis/evidence/source"
SOURCE = "vbi_1095"
FAMILIES = dict(dense="n40_dense", hold="n40_flow_hold_s18", vgen="n40_flow_vgen_s18",
                mhold="n40_flow_mhold_s18")


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_source_files():
    for entry in read(HERE / "SOURCE_BINDING.json")["files"]:
        if digest(REPO / entry["path"]) != entry["sha256"]:
            raise ValueError("Frozen source changed: " + entry["path"])


def geometry(path, ffprobe):
    process = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-count_frames",
                              "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
                              "-of", "json", str(path)], check=True, capture_output=True)
    stream, = json.loads(process.stdout)["streams"]
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    result = dict(width=int(stream["width"]), height=int(stream["height"]),
                  frames=int(stream["nb_read_frames"]), fps=numerator/denominator)
    if result != dict(width=832, height=464, frames=81, fps=16.):
        raise ValueError("Expected all 81 original 832x464 frames at 16 fps: " + str(path))
    timestamps = subprocess.run([ffprobe,"-v","error","-select_streams","v:0","-show_frames",
                                  "-show_entries","frame=best_effort_timestamp_time","-of","json",str(path)],
                                 check=True,capture_output=True)
    points = [float(r["best_effort_timestamp_time"]) for r in json.loads(timestamps.stdout)["frames"]]
    if len(points) != 81 or any(abs(t-points[0]-i/16)>1e-6 for i,t in enumerate(points)):
        raise ValueError("Original frames are not on the frozen uniform 16 fps grid")
    return result


def rgb_digest(path, ffmpeg):
    process = subprocess.Popen([ffmpeg, "-v", "error", "-i", str(path), "-map", "0:v:0",
                                "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    sha = hashlib.sha256()
    total = 0
    while data := process.stdout.read(1024*1024):
        sha.update(data)
        total += len(data)
    stderr = process.stderr.read()
    if process.wait() != 0:
        raise RuntimeError(stderr.decode(errors="replace"))
    if total != 81*832*464*3:
        raise ValueError("Unexpected RGB byte count")
    return sha.hexdigest()


def condition_binding(receipts, records, catalog_path):
    """Pair new output to the original private catalog, without inventing legacy metadata."""
    catalog = read(catalog_path)
    rows = [r for r in catalog["sources"] if r["source_id"] == SOURCE]
    if len(rows) != 1:
        raise ValueError("Input catalog lacks the fixed source")
    row = rows[0]
    frozen_rows = [r for r in read(FROZEN / "COHORT.json")["sources"] if r["source_id"] == SOURCE]
    if len(frozen_rows) != 1:
        raise ValueError("Frozen cohort lacks the unique user-selected source")
    frozen = frozen_rows[0]
    if any(row[key] != frozen[key] for key in ("source_id", "source_cluster_id", "seed", "image_sha256", "prompt_sha256")):
        raise ValueError("Input condition differs from the frozen source")
    if digest(Path(row["image_path"])) != row["image_sha256"]:
        raise ValueError("Actual input image hash mismatch")
    if hashlib.sha256(row["prompt"].encode()).hexdigest() != row["prompt_sha256"]:
        raise ValueError("Actual positive prompt hash mismatch")
    expected = dict(source_id=SOURCE, source_cluster_id=row["source_cluster_id"], seed=42,
                    image_sha256=row["image_sha256"], prompt_sha256=row["prompt_sha256"],
                    negative_prompt_sha256=hashlib.sha256(row.get("negative_prompt", "").encode()).hexdigest())
    catalog_hash = digest(catalog_path)
    if receipts["mhold"]["input_catalog_sha256"] != catalog_hash or records["mhold"]["condition"] != expected:
        raise ValueError("mHold condition/catalog does not match the original private inputs")
    missing_catalog, missing_condition = [], []
    for name, receipt in receipts.items():
        if "input_catalog_sha256" in receipt:
            if receipt["input_catalog_sha256"] != catalog_hash:
                raise ValueError("Paired input catalog changed: " + name)
        else:
            missing_catalog.append(name)
        if "condition" in records[name]:
            if any(records[name]["condition"].get(key) != value for key,value in expected.items()):
                raise ValueError("Paired source condition changed: " + name)
        else:
            missing_condition.append(name)
    return dict(input_catalog_sha256=catalog_hash, condition=expected,
                legacy_receipts_without_catalog_sha256=missing_catalog,
                legacy_receipts_without_condition_fields=missing_condition,
                scope="mHold is directly paired to the actual original private catalog; legacy absent fields are not reconstructed or claimed verified")


def verify_shared_native_prefix(roots, records):
    """Always used for the new candidate, independent of optional scoring."""
    import numpy as np
    from safetensors import safe_open
    contract = read(FROZEN / "NATIVE40_CONTRACT.json")
    baseline = None
    checks = {}
    for name, root in roots.items():
        path = root/(SOURCE+".safetensors")
        if digest(path) != records[name]["trace_sha256"]:
            raise ValueError("Trace SHA256 mismatch: " + name)
        with safe_open(str(path), framework="np") as stream:
            latent, flow = stream.get_slice("latents"), stream.get_slice("guided")
            if tuple(latent.get_shape()) != (41,*contract["latent_shape"]) or tuple(flow.get_shape()) != (40,*contract["latent_shape"]):
                raise ValueError("Trace shape mismatch: " + name)
            prefix = (latent[:5], flow[:4])
        if baseline is None:
            baseline = prefix
        if not all(a.dtype == b.dtype and a.shape == b.shape and
                   np.array_equal(a.view(np.uint8), b.view(np.uint8)) for a,b in zip(prefix,baseline)):
            raise ValueError("Actual shared native prefix changed: " + name)
        checks[name] = dict(shared_native_prefix_verified=True, entry_latents=5, guided_flows=4,
                            trace_sha256=records[name]["trace_sha256"])
    return dict(methods=checks, scope="Bitwise equality of actual prefix behavior; does not uniquely reconstruct any unrecorded prompt text")


def compare_metrics(roots, records, args):
    """Use the existing family_metrics/eval_anchor10 definitions unchanged."""
    import numpy as np
    if args.evaluator_dir:
        sys.path.insert(0, str(args.evaluator_dir.resolve()))
    sys.path.insert(0, str(REPO / "research/20261128/five_video_experiment_families/runtime_v1"))
    metrics = importlib.import_module("family_metrics")
    from safetensors import safe_open
    videos = {name: metrics.from_record(root / (SOURCE+".mp4"), records[name]["video"])
              for name, root in roots.items()}
    baseline = metrics.eval_anchor10.decode(videos["dense"], metrics.GEOMETRY)
    reference_trace = roots["dense"] / (SOURCE+".safetensors")
    baseline_end = metrics.tensor(reference_trace, "latents")
    with safe_open(str(reference_trace), framework="np") as stream:
        baseline_prefix = stream.get_slice("latents")[:5]
    results = {}
    for name, root in roots.items():
        clip = baseline if name == "dense" else metrics.eval_anchor10.decode(videos[name], metrics.GEOMETRY)
        pixel = metrics.eval_anchor10.pixel_distance(clip, baseline)
        trace = root / (SOURCE+".safetensors")
        if digest(trace) != records[name]["trace_sha256"]:
            raise ValueError("Trace hash mismatch: " + name)
        with safe_open(str(trace), framework="np") as stream:
            prefix = stream.get_slice("latents")[:5]
        if prefix.dtype != baseline_prefix.dtype or not np.array_equal(prefix.view(np.uint8), baseline_prefix.view(np.uint8)):
            raise ValueError("The shared first four native steps changed: " + name)
        endpoint = baseline_end if name == "dense" else metrics.tensor(trace, "latents")
        results[name] = dict(rgb_rmse_0to1=pixel["mse"]**.5/255,
            temporal_delta_rgb_mae_0to1=pixel["temporal_delta_mae"]/255,
            mean_adjacent_rgb_mae_0to1=float(np.mean([np.abs(np.subtract(x,y,dtype=np.int16)).mean()
                                                     for x,y in zip(clip[1:],clip[:-1])]))/255,
            final_latent_relative_l2=float(np.linalg.norm(endpoint-baseline_end)/np.linalg.norm(baseline_end)),
            exact_first_four_native_steps=True)
    return dict(status="COMPLETE_FULL_VIDEO_AND_TERMINAL_LATENT_METRICS", sources=1,
                methods=results, evaluator_sha256=digest(Path(metrics.eval_anchor10.__file__)),
                family_metrics_sha256=digest(Path(metrics.__file__)),
                scope="Existing four pixel/latent metrics; not a new VBench run, formal timing, or cohort-level quality pass")


def render_comparison(output, ffmpeg, ffprobe, font_path=None, mhold_present=True):
    """Presentation only: retain full image content and all 81 frame times.

    The montage is re-encoded for viewing; its pixels are not lossless copies.
    Separate originals remain byte-identical and are used for all metrics.
    """
    inputs = []
    for name in ("dense", "hold", "vgen"):
        inputs.extend(["-i", str(output/(name+".mp4"))])
    if mhold_present:
        inputs.extend(["-i", str(output/"mhold.mp4")])
    else:
        inputs.extend(["-f", "lavfi", "-i", "color=c=black:s=832x464:r=16:d=5.0625"])
    labels = ["Dense - 40 native steps", "Flow Hold - 18 native steps", "VGen - 18 native steps",
              "mHold - 18 native steps" if mhold_present else "mHold - no completed video"]
    filters = []
    for i,label in enumerate(labels):
        font = "" if font_path is None else "fontfile="+str(font_path.resolve()).replace(":", "\\:")+":"
        # Padding keeps every original 832x464 pixel visible; labels occupy a new 28-pixel bar.
        filters.append(f"[{i}:v]setpts=PTS-STARTPTS,pad=832:492:0:28:color=black,drawtext={font}text='{label}':x=10:y=6:fontsize=16:fontcolor=white[v{i}]")
    filters.extend(["[v0][v1]hstack=inputs=2[top]", "[v2][v3]hstack=inputs=2[bottom]",
                    "[top][bottom]vstack=inputs=2[out]"])
    comparison = output/"complete_comparison.mp4"
    command = [ffmpeg,"-v","error","-nostdin","-progress","pipe:1","-nostats",*inputs,"-filter_complex",";".join(filters),
               "-map","[out]","-an","-frames:v","81","-r","16","-fps_mode","cfr",
               "-c:v","libx264","-crf","18","-pix_fmt","yuv420p",str(comparison)]
    process = subprocess.run(command, check=True, capture_output=True, text=True)
    progress = dict(line.split("=",1) for line in process.stdout.splitlines() if "=" in line)
    assert int(progress["dup_frames"]) == 0 and int(progress["drop_frames"]) == 0, progress
    probe = subprocess.run([ffprobe,"-v","error","-select_streams","v:0","-count_frames",
                            "-show_entries","stream=width,height,nb_read_frames,avg_frame_rate","-of","json",str(comparison)],
                           capture_output=True,check=True)
    stream, = json.loads(probe.stdout)["streams"]
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    assert int(stream["nb_read_frames"]) == 81 and (int(stream["width"]),int(stream["height"])) == (1664,984), stream
    assert numerator / denominator == 16., "Comparison frame rate changed"
    stream.update(duplicated_frames=0,dropped_frames=0,encoding_policy="CFR on the verified original 16fps grid")
    return comparison, stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dense", "hold", "vgen"):
        parser.add_argument("--"+name+"-root", type=Path, required=True)
    parser.add_argument("--mhold-root", type=Path)
    parser.add_argument("--archived-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    parser.add_argument("--font", type=Path, help="Optional existing font file for labels")
    parser.add_argument("--with-metrics", action="store_true", help="Requires archived traces and the original eval_anchor10 environment")
    parser.add_argument("--evaluator-dir", type=Path)
    parser.add_argument("--input-catalog", type=Path, help="Original DEV_INPUTS.json; required to bind the new candidate's image and positive/negative prompts")
    args = parser.parse_args()
    if args.archived_only == (args.mhold_root is not None):
        parser.error("Provide --mhold-root, or explicitly use --archived-only")
    if args.mhold_root is not None and args.input_catalog is None:
        parser.error("--input-catalog is required with a new mHold video")
    if not args.ffmpeg or not args.ffprobe:
        parser.error("Both ffmpeg and ffprobe are required")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory")
    checked_source_files()
    generation = read(FROZEN / "N40_GENERATION_VERIFIED.json")
    roots = {name:getattr(args, name+"_root").resolve() for name in ("dense", "hold", "vgen")}
    if args.mhold_root:
        roots["mhold"] = args.mhold_root.resolve()
    receipts, records, verified = {}, {}, {}
    for name, root in roots.items():
        receipt = read(root / "RESULT.json")
        if receipt["status"] != "complete" or receipt["family_id"] != FAMILIES[name]:
            raise ValueError("Incomplete or wrong-family result: " + name)
        record = receipt["sources"][SOURCE]
        if name != "mhold":
            frozen = generation[FAMILIES[name]]
            if str(receipt["job"]) != str(frozen["job"]) or record["video"] != frozen["sources"][SOURCE]["video"]:
                raise ValueError("This is not the published Native40 original: " + name)
            if record["trace_sha256"] != frozen["sources"][SOURCE]["trace_sha256"]:
                raise ValueError("Archived trace identity mismatch: " + name)
        else:
            if not receipt.get("no_shadow_teacher") or not receipt.get("own_closed_loop_history"):
                raise ValueError("mHold must be the new online candidate, not fixed-window replay")
            if set(receipt["sources"]) != {SOURCE}:
                raise ValueError("The user-selected video experiment must contain exactly vbi_1095")
            if record["condition"]["seed"] != 42:
                raise ValueError("Wrong candidate seed")
        expected_branches = 80 if name == "dense" else 36
        if record["native_branches"] != expected_branches or record["audited_handoffs"] != 39:
            raise ValueError("Wrong native branch/handoff count: " + name)
        path = root / (SOURCE+".mp4")
        if digest(path) != record["video"]["mp4_sha256"]:
            raise ValueError("MP4 hash mismatch: " + name)
        observed = geometry(path, args.ffprobe)
        if rgb_digest(path, args.ffmpeg) != record["video"]["decoded_rgb24_sha256"]:
            raise ValueError("Decoded RGB hash mismatch; use the original bound ffmpeg: " + name)
        receipts[name], records[name] = receipt, record
        verified[name] = dict(family=FAMILIES[name], producer_job=str(receipt["job"]), geometry=observed,
                              original_file=str(path), packaged_file=name+".mp4", video=record["video"],
                              result_sha256=digest(root/"RESULT.json"), trace_sha256=record["trace_sha256"])
    if len({r["scope_sha256"] for r in receipts.values()}) != 1:
        raise ValueError("Methods do not share the original model/runtime scope")
    if len({r["contract_sha256"] for r in receipts.values()}) != 1:
        raise ValueError("Methods do not share the 40-step solver contract")
    conditions = condition_binding(receipts, records, args.input_catalog) if "mhold" in roots else None
    prefixes = verify_shared_native_prefix(roots, records) if "mhold" in roots else None
    args.out.mkdir(parents=True, exist_ok=True)
    for name, root in roots.items():
        shutil.copyfile(root/(SOURCE+".mp4"), args.out/(name+".mp4"))
        assert digest(args.out/(name+".mp4")) == records[name]["video"]["mp4_sha256"]
    comparison, stream = render_comparison(args.out, args.ffmpeg, args.ffprobe, args.font, "mhold" in roots)
    manifest = dict(status="COMPLETE_FOUR_ARM_VIDEO_COMPARISON" if "mhold" in roots else "COMPLETE_ARCHIVED_THREE_ARM_COMPARISON",
                    source=SOURCE,seed=42,statistical_unit="one previously exposed source; not a cohort-quality pass",
                    evidence_commit="a6906e8f69aaf3e2e3e80a9fc68bce0dd4942f90",originals=verified,
                    new_mhold_video_present="mhold" in roots,
                    comparison=dict(file=comparison.name,sha256=digest(comparison),frames=81,fps=16,
                                    width=1664,height=984,original_panel_width=832,original_panel_height=464,
                                    label_bar_height=28,retiming=False,interpolation=False,
                                    duplicated_frames=0,dropped_frames=0,original_frame_grid_verified=True,
                                    encoding="libx264 CRF18 yuv420p",lossless_pixel_copy=False,
                                    layout=[["dense","hold"],["vgen","mhold" if "mhold" in roots else "unavailable_panel"]]),
                    scope_sha256=next(iter(receipts.values()))["scope_sha256"],
                    input_condition_binding=conditions, shared_native_prefix=prefixes,
                    ffmpeg_sha256=digest(Path(args.ffmpeg)),packager_sha256=digest(Path(__file__)))
    if args.with_metrics:
        metrics = compare_metrics(roots, records, args)
        (args.out/"VIDEO_AND_LATENT.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n")
        manifest["metrics_sha256"] = digest(args.out/"VIDEO_AND_LATENT.json")
    else:
        manifest["metrics_status"] = "NOT_RECOMPUTED; supply --with-metrics and the archived traces"
    (args.out/"VIDEO_MANIFEST.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    videos = "\n".join(f'<section><h2>{name}</h2><video controls preload="metadata" src="{name}.mp4"></video></section>' for name in roots)
    (args.out/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>Native40 full video comparison</title>'
        '<style>body{font:16px system-ui;max-width:1200px;margin:32px auto;background:#151719;color:#eee}video{width:100%}section{margin:24px 0}a{color:#80bfff}</style>'
        f'<h1>{SOURCE} · seed 42 · all 81 frames</h1><p>Each original retains its full 832×464 content at 16 fps. '
        'The comparison adds labels outside the image. This is one development source.</p>'
        '<video controls preload="metadata" src="complete_comparison.mp4"></video>'
        '<p><a href="VIDEO_MANIFEST.json">Verified video manifest</a></p>'+videos)
    print(json.dumps(dict(status=manifest["status"],originals=list(roots),frames=81,new_mhold_video_present="mhold" in roots)))


if __name__ == "__main__":
    main()
