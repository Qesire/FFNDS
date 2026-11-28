#!/usr/bin/env python3
"""Compile a shared C128 -> rank64 basis from CAL-only uncentered moments.

This is an executable NumPy-only offline producer, not a CUDA runtime adapter.
The input is three sources x forty low layers of streamed C.T @ C statistics.
"""
import argparse
from collections import OrderedDict
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import tempfile
import zipfile

import numpy as np


INPUT_SCHEMA = "ffnds_c128_uncentered_moments_v1"
OUTPUT_SCHEMA = "ffnds_c128_raw_svd64_basis_v1"
ASSET_ID = "cal_c128_raw_svd64"
CAL_SOURCES = ("vbi_0032", "vbi_0304", "vbi_0456")
LAYERS = tuple(range(40))
HEADS, CHANNELS, RANK, TOKENS = 40, 128, 64, 31668
SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")
BINDING_KEYS = ("model_binding_sha256", "checkpoint_manifest_sha256",
                "calibration_binding_sha256", "runtime_binding_sha256")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def float32_to_bf16_bits(value):
    """IEEE round-to-nearest-even FP32 -> BF16, returned as explicit uint16 bits."""
    value = np.asarray(value, dtype=np.float32)
    if not np.isfinite(value).all():
        raise ValueError("BF16 basis input must be finite")
    bits = value.view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> 16) & np.uint32(1))
    return (rounded >> 16).astype(np.uint16)


def bf16_bits_to_float32(bits):
    bits = np.asarray(bits, dtype=np.uint16)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def equal_source_moment(grams, counts):
    """Mean of source-normalized raw second moments; never subtract a mean."""
    if len(grams) != 3 or len(counts) != 3:
        raise ValueError("Exactly three CAL source statistics are required")
    result = np.zeros_like(np.asarray(grams[0]), dtype=np.float64)
    for gram, count in zip(grams, counts):
        if type(count) is not int or count < 1:
            raise ValueError("row_count must be a positive integer")
        gram = np.asarray(gram, dtype=np.float64)
        if gram.shape != result.shape or not np.isfinite(gram).all():
            raise ValueError("Moment shapes must match and all entries must be finite")
        result += gram / count / 3.0
    return result


def principal_basis(moment, rank=RANK):
    """Float64 eigensolve, descending eigenvalues and a deterministic column sign."""
    moment = np.asarray(moment, dtype=np.float64)
    if moment.ndim != 2 or moment.shape[0] != moment.shape[1]:
        raise ValueError("One head moment must be a square matrix")
    if not np.isfinite(moment).all() or not 0 < rank <= len(moment):
        raise ValueError("Finite moments and an admissible rank are required")
    size = max(1.0, float(np.max(np.abs(moment))))
    if float(np.max(np.abs(moment-moment.T))) > 1e-10*size:
        raise ValueError("C.T C must be symmetric within the stated accumulation tolerance")
    symmetric = (moment+moment.T)*0.5
    values, vectors = np.linalg.eigh(symmetric)
    if values[0] < -1e-9*max(1.0, float(values[-1])):
        raise ValueError("Merged moment is not positive semidefinite")
    order = np.argsort(-values, kind="stable")
    values, vectors = values[order], vectors[:, order]
    basis = vectors[:, :rank].copy()
    # The smallest channel index resolves equal-magnitude pivot ties.
    pivots = np.argmax(np.abs(basis), axis=0)
    signs = np.where(basis[pivots, np.arange(rank)] < 0.0, -1.0, 1.0)
    basis *= signs[None, :]
    return basis, values


def write_deterministic_npz(path, arrays):
    """Stable ZIP timestamps and sorted members; arrays remain standard NumPy NPY."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(arrays):
            stream = io.BytesIO()
            np.save(stream, np.asarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(name+".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, stream.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)


def validate_manifest(data, input_root, *, allow_synthetic_fixture=False):
    if data.get("schema") != INPUT_SCHEMA:
        raise ValueError("Unexpected moment manifest schema")
    if data.get("expert") != "low" or data.get("anchor_step") != 2:
        raise ValueError("This asset binds the current D4 low anchor at step2")
    if data.get("split") != "CAL" or data.get("row_scope") != "all_anchor_tokens":
        raise ValueError("Only full-anchor CAL rows are admitted")
    if data.get("statistic") != "sum_outer_product_uncentered" or data.get("accumulation_dtype") != "float64":
        raise ValueError("Expected uncentered float64 C.T C sums")
    expected_geometry = {"tokens": TOKENS, "heads": HEADS, "channels": CHANNELS, "layers": len(LAYERS)}
    if data.get("geometry") != expected_geometry:
        raise ValueError("Moment geometry differs from frozen wide8192 attention")
    evidence = data.get("evidence_kind")
    if evidence not in ("MODEL_CAPTURE", "SYNTHETIC_FIXTURE"):
        raise ValueError("evidence_kind must explicitly describe the producer")
    if evidence == "SYNTHETIC_FIXTURE" and not allow_synthetic_fixture:
        raise ValueError("Synthetic fixtures require explicit opt-in and cannot become runtime CAL")
    sources = data.get("source_ids")
    if not isinstance(sources, list) or len(sources) != 3 or set(sources) != set(CAL_SOURCES):
        raise ValueError("Only exact CAL sources vbi_0032, vbi_0304, vbi_0456 are allowed; DEV/unknown sources rejected")
    binding = data.get("binding", {})
    if any(not isinstance(binding.get(key), str) or not SHA_PATTERN.fullmatch(binding[key]) for key in BINDING_KEYS):
        raise ValueError("Explicit model/checkpoint/CAL/runtime SHA256 bindings are required")
    if not isinstance(data.get("producer_run_id"), str) or not data["producer_run_id"]:
        raise ValueError("A source producer run identity is required")
    records = data.get("records")
    if not isinstance(records, list):
        raise ValueError("A complete per-source/per-layer record list is required")
    indexed = {}
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Malformed moment record")
        source, layer = item.get("source_id"), item.get("layer")
        if source not in CAL_SOURCES or item.get("split") != "CAL":
            raise ValueError("DEV or unknown source in moment records")
        if type(layer) is not int or layer not in LAYERS or item.get("expert") != "low":
            raise ValueError("Invalid low layer in moment record")
        if (source, layer) in indexed:
            raise ValueError("Duplicate source/layer statistic")
        if type(item.get("row_count")) is not int or item["row_count"] != TOKENS:
            raise ValueError("Every source/layer must cover all 31668 original anchor token rows")
        if not isinstance(item.get("sha256"), str) or not SHA_PATTERN.fullmatch(item["sha256"]):
            raise ValueError("Each moment payload needs a SHA256 identity")
        relative = Path(item.get("file", ""))
        if not item.get("file") or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Moment files must have contained relative paths")
        resolved = (input_root/relative).resolve()
        if not resolved.is_relative_to(input_root.resolve()):
            raise ValueError("Moment payload resolves outside input root")
        indexed[(source, layer)] = dict(item, resolved_file=resolved)
    expected = {(source, layer) for source in CAL_SOURCES for layer in LAYERS}
    if set(indexed) != expected:
        missing = sorted(expected-set(indexed))
        raise ValueError("Missing CAL source/layer statistics: "+str(missing[:6]))
    return indexed


def load_moment(record):
    path = record["resolved_file"]
    if digest(path) != record["sha256"]:
        raise ValueError("Moment payload hash differs: "+str(path))
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"ctc", "row_count"}:
            raise ValueError("Moment NPZ must contain exactly ctc and row_count")
        raw = data["ctc"]
        rows = data["row_count"]
        if raw.dtype.kind != "f" or raw.dtype.itemsize != 8 or raw.shape != (HEADS, CHANNELS, CHANNELS):
            raise ValueError("ctc must be float64 [40,128,128]")
        if rows.shape != () or rows.dtype.kind not in "iu" or int(rows) != record["row_count"]:
            raise ValueError("Payload row_count differs from manifest")
        gram = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(gram).all():
        raise ValueError("Nonfinite moment payload")
    magnitude = max(1.0, float(np.max(np.abs(gram))))
    if np.max(np.abs(gram-gram.transpose(0,2,1))) > 1e-10*magnitude:
        raise ValueError("Source C.T C is not symmetric")
    if np.min(np.diagonal(gram, axis1=1, axis2=2)) < -1e-10*magnitude:
        raise ValueError("Source C.T C has a negative diagonal")
    return gram, int(rows)


def compile_bundle(input_manifest, output_dir, *, allow_synthetic_fixture=False):
    input_manifest, output_dir = Path(input_manifest).resolve(), Path(output_dir).resolve()
    data = json.loads(input_manifest.read_text())
    records = validate_manifest(data, input_manifest.parent, allow_synthetic_fixture=allow_synthetic_fixture)
    if output_dir.exists():
        raise FileExistsError("Select a new asset directory; existing assets are immutable")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    payloads, metrics = [], []
    # Repeated moment blocks can share decompositions. This cache is bounded,
    # and does not retain full token fields or all source-layer Gram arrays.
    eigen_cache = OrderedDict()
    with tempfile.TemporaryDirectory(prefix="c64-build-", dir=output_dir.parent) as temporary:
        stage = Path(temporary)/"asset"
        stage.mkdir()
        for layer in LAYERS:
            moment = np.zeros((HEADS, CHANNELS, CHANNELS), dtype=np.float64)
            input_ids = []
            for source in CAL_SOURCES:
                record = records[(source, layer)]
                gram, count = load_moment(record)
                moment += gram/count/3.0
                input_ids.append({key:record[key] for key in ("source_id","layer","file","sha256","row_count")})
                del gram
            basis = np.empty((HEADS, CHANNELS, RANK), dtype=np.float64)
            eigenvalues = np.empty((HEADS, CHANNELS), dtype=np.float64)
            for head in range(HEADS):
                key = hashlib.sha256(moment[head].tobytes()).digest()
                cached = eigen_cache.get(key)
                if cached is None:
                    cached = principal_basis(moment[head])
                    eigen_cache[key] = cached
                    if len(eigen_cache) > 128:
                        eigen_cache.popitem(last=False)
                else:
                    eigen_cache.move_to_end(key)
                basis[head], eigenvalues[head] = cached
            fp32 = basis.astype(np.float32)
            bits = float32_to_bf16_bits(fp32)
            decoded = bf16_bits_to_float32(bits).astype(np.float64)
            eye = np.eye(RANK)
            fp32_orth = float(np.max(np.abs(fp32.astype(np.float64).transpose(0,2,1)@fp32.astype(np.float64)-eye)))
            bf16_orth = float(np.max(np.abs(decoded.transpose(0,2,1)@decoded-eye)))
            raw_energy = np.trace(moment, axis1=1, axis2=2)
            retained = np.maximum(eigenvalues[:,:RANK],0).sum(axis=1)
            fraction = np.divide(retained, raw_energy, out=np.ones_like(retained), where=raw_energy>0)
            filename = f"low{layer:02d}.npz"
            write_deterministic_npz(stage/filename, {
                "basis_fp32":fp32, "basis_bf16_bits":bits,
                "eigenvalues_float64":eigenvalues,
            })
            payloads.append({"expert":"low","layer":layer,"file":filename,
                "sha256":digest(stage/filename),"basis_shape":[HEADS,CHANNELS,RANK],
                "bf16_basis_array_sha256":hashlib.sha256(bits.tobytes(order="C")).hexdigest(),
                "source_inputs":input_ids})
            metrics.append({"layer":layer,"reference_orthogonality_max_abs":fp32_orth,
                "BF16_orthogonality_max_abs":bf16_orth,
                "raw_second_moment_energy_retained_min":float(np.min(fraction)),
                "raw_second_moment_energy_retained_mean":float(np.mean(fraction)),
                "cutoff_eigengap_min":float(np.min(eigenvalues[:,RANK-1]-eigenvalues[:,RANK])),
                "BF16_basis_rounding_max_abs":float(np.max(np.abs(decoded-fp32)))})
        manifest = {
            "schema":OUTPUT_SCHEMA,"asset_id":ASSET_ID,
            "status":"OFFLINE_ASSET_COMPILED" if data["evidence_kind"]=="MODEL_CAPTURE" else "CPU_FIXTURE_ONLY",
            "eligible_for_model_runtime":data["evidence_kind"]=="MODEL_CAPTURE",
            "evidence_kind":data["evidence_kind"],"new_model_forwards":0,"new_GPU_jobs":0,
            "expert":"low","anchor_step":2,"rank":RANK,"geometry":data["geometry"],
            "source_ids":list(CAL_SOURCES),"source_split":"CAL",
            "binding":{key:data["binding"][key] for key in BINDING_KEYS},
            "source_producer_run_id":data["producer_run_id"],
            "input_manifest_sha256":digest(input_manifest),
            "producer_sha256":digest(__file__),"python":platform.python_version(),"numpy":np.__version__,
            "recipe":{
                "moment":"(1/3)*sum_source(C.T@C/row_count), uncentered",
                "source_order":list(CAL_SOURCES),"accumulation":"float64",
                "decomposition":"NumPy eigh per head; descending eigenvalues; top64",
                "sign":"largest-absolute channel coordinate positive; smallest-index pivot tie",
                "storage":"FP32 reference plus FP32->BF16 RNE uint16 bits",
                "degenerate_eigenspaces":"sign fixing does not make repeated-eigenvalue subspaces unique across LAPACK versions; reuse frozen payload bytes",
                "symmetry_relative_tolerance":1e-10,"merged_PSD_relative_tolerance":1e-9,
            },
            "consumers":["d4_c64_sidecar","d4_c64_decoded"],
            "sharing_rule":"Both rank64 families use these exact BF16 basis bytes; INT8 families do not consume a learned basis.",
            "runtime_adapter_status":"NOT_PROVIDED_BY_THIS_NUMPY_PRODUCER",
            "files":payloads,"diagnostics":metrics,
        }
        (stage/"MANIFEST.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
        if output_dir.exists():
            raise FileExistsError(output_dir)
        os.rename(stage, output_dir)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--allow-synthetic-fixture",action="store_true")
    args=parser.parse_args()
    result=compile_bundle(args.input_manifest,args.output_dir,allow_synthetic_fixture=args.allow_synthetic_fixture)
    print(json.dumps({"status":result["status"],"asset_id":result["asset_id"],"layer_files":len(result["files"]),
                     "manifest":str(args.output_dir/"MANIFEST.json"),"eligible_for_model_runtime":result["eligible_for_model_runtime"]},ensure_ascii=False))


if __name__=="__main__":
    main()
