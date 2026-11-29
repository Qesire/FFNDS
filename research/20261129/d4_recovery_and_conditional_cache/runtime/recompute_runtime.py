"""Recompute the D4 evidence identities and shape-based resource ledger on CPU.

No model tensors are synthesized; no GPU is imported or used. This calculation
does not measure latency, physical allocation, or quality metrics.
"""
from pathlib import Path
from hashlib import sha1, sha256
import json

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"


def load(path):
    return json.loads(path.read_bytes())


def gib(n):
    return n / 2**30


def main():
    binding = load(ROOT / "SOURCE_BINDING.json")
    for item in binding["records"]:
        blob = (SOURCE / item["file"]).read_bytes()
        assert sha256(blob).hexdigest() == item["sha256"]
        assert sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest() == item["git_blob_sha1"]

    evidence = load(SOURCE / "D4_GENERATION_VERIFIED.json")
    sources = ("vbi_0632", "vbi_0016", "vbi_1095", "vbi_0440", "vbi_0616")
    codecs = ("c64", "c128i8")
    pairs = []
    for codec in codecs:
        side = evidence[f"d4_{codec}_sidecar"]["clips"]
        decoded = evidence[f"d4_{codec}_decoded"]["clips"]
        assert tuple(side) == tuple(decoded) == sources
        for source in sources:
            a, b = side[source]["code_sha256"], decoded[source]["code_sha256"]
            assert len(a) == len(b) == 40
            assert all(len(x) == 64 for x in a + b)
            assert a == b
            pairs.append(dict(codec=codec, source=source, layers=40, matched=40))

    n, heads, channels, layers, rank, design, probes, group = 31668, 40, 128, 40, 64, 31, 64, 128
    fields = {
        "C128_bf16": layers * heads * n * channels * 2,
        "C64_bf16_code": layers * heads * n * rank * 2,
        "C128_int8_code": layers * heads * n * channels,
        "A31_bf16": layers * heads * n * design * 2,
        "rho_fp32": layers * heads * n * 4,
        "C64_static_basis_bf16": layers * heads * channels * rank * 2,
        "C128_int8_dynamic_scales_fp32": layers * heads * ((n + group - 1) // group) * channels * 4,
        "exact_CP_sidecar_bf16": layers * heads * probes * channels * 2,
    }
    common = fields["A31_bf16"] + fields["rho_fp32"]
    families = {}
    for codec in codecs:
        for sidecar in (False, True):
            family = f"d4_{codec}_" + ("sidecar" if sidecar else "decoded")
            code = fields["C64_bf16_code"] if codec == "c64" else fields["C128_int8_code"]
            static = fields["C64_static_basis_bf16"] if codec == "c64" else 0
            scale = fields["C128_int8_dynamic_scales_fp32"] if codec == "c128i8" else 0
            cp = fields["exact_CP_sidecar_bf16"] if sidecar else 0
            dynamic = code + common + scale + cp
            families[family] = dict(
                code_bytes=code, scale_bytes=scale, static_basis_bytes=static,
                exact_P_sidecar_bytes=cp, dynamic_low_C_A_rho_scale_sidecar_bytes=dynamic,
                dynamic_low_C_A_rho_scale_sidecar_GiB=gib(dynamic),
                listed_GPU_resident_bytes=dynamic + static,
                listed_GPU_resident_GiB=gib(dynamic + static),
                instrumentation_code_fingerprint_D2H_bytes_per_request=code + scale + static,
                school_generation_job=evidence[family]["job"],
                result_receipt_sha256=evidence[family]["receipt_sha256"],
            )

    result = dict(
        evidence_kind="CPU_RECOMPUTATION_OF_PUBLISHED_IDENTITIES_AND_TYPED_SHAPE_ACCOUNTING",
        source_binding="SOURCE_BINDING.json",
        source_files_verified=len(binding["records"]),
        committed_head=binding["head"],
        number_of_candidate_videos=sum(len(v["clips"]) for v in evidence.values()),
        number_of_archived_reference_videos=len(load(SOURCE / "D0_ARCHIVE_VERIFIED.json")["videos"]),
        same_codec_anchor_pairs=pairs,
        same_codec_layer_pairs_verified=sum(x["matched"] for x in pairs),
        code_sha256_entries_total=sum(len(s["code_sha256"]) for v in evidence.values() for s in v["clips"].values()),
        geometry=dict(tokens=n, heads=heads, channels=channels, layers=layers, rank=rank, A_channels=design, P_rows=probes),
        int8_groups=dict(group_rows=group, full_groups=n // group, tail_rows=n % group, total_groups=(n + group - 1) // group),
        shape_derived_fields={k: dict(bytes=v, GiB=gib(v)) for k, v in fields.items()},
        shape_derived_reference_low_C_A_rho_bytes=fields["C128_bf16"] + common,
        shape_derived_reference_low_C_A_rho_GiB=gib(fields["C128_bf16"] + common),
        families=families,
        decoded_INT8_minus_C64_listed_GPU_resident_GiB=families["d4_c128i8_decoded"]["listed_GPU_resident_GiB"] - families["d4_c64_decoded"]["listed_GPU_resident_GiB"],
        INT8_scale_to_code_byte_ratio=fields["C128_int8_dynamic_scales_fp32"] / fields["C128_int8_code"],
        C64_FP32_matmul_FLOPs_per_encode_or_decode=2 * layers * heads * n * channels * rank,
        C64_FP32_matmul_FLOPs_encode_plus_decode=4 * layers * heads * n * channels * rank,
        materialized_BF16_C_per_hit_bytes=heads * n * channels * 2,
        materialized_BF16_C_per_hit_MiB=heads * n * channels * 2 / 2**20,
        native_counters_per_request=dict(
            evidence="enforced by executable assertions before a source is recorded complete; not expanded in public generation summary",
            attention_sites=160, attention_anchors=80, attention_hits=80,
            native_probe_query_rows=5120, FFN_anchors=80, FFN_hits=80, FFN_tile_rows=8192,
            low_codec_encodes=40, low_codec_hits=40, low_probe_overwrite_checks=40),
        published_summary_clip_fields=sorted(next(iter(next(iter(evidence.values()))["clips"].values())).keys()),
        has_published_D4_wall_or_peak_or_owned_byte_values=False,
        has_new_D4_fixed_input_P_H_mechanism_certificate=False,
        resource_exclusions=["route BlockMask state", "FFN history", "model weights", "current activations", "allocator effects", "decode workspaces", "host buffers", "source/inference setup"],
        accounting_notes=[
            "All capacity/FLOP/transfer values are shape-derived, not measured allocations or hardware timings.",
            "basis tensors are preloaded once for 40 layers; history references do not create a second basis allocation.",
            "P sidecar is 26,214,400 bytes = 25 MiB = 0.0244140625 GiB.",
            "No prefix fork is used; all 20 candidate clips execute a complete four-step request.",
            "Quality fingerprinting reads all code/scale/basis bytes back to CPU inside low-anchor inference.",
        ],
    )
    (ROOT / "RUNTIME_RECOMPUTED.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("source_files_verified", "number_of_candidate_videos", "same_codec_layer_pairs_verified", "shape_derived_reference_low_C_A_rho_GiB", "decoded_INT8_minus_C64_listed_GPU_resident_GiB")}, indent=2))


if __name__ == "__main__":
    main()
