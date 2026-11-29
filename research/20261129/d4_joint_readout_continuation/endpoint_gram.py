"""Read existing D4 final latents and separate scalar from vector interaction.

This performs no model inference and changes no experiment state. Manifest:
{
  "sources": [{"source": "vbi_0632", "artifacts": {
    "reference": {"path": "...final.safetensors", "key": "latent"},
    "c64_sidecar": {"path": "..."}, "c64_decoded": {"path": "..."},
    "int8_sidecar": {"path": "..."}, "int8_decoded": {"path": "..."}
  }}]
}
Paths are relative to the manifest, or absolute. Optional sha256 authenticates
file bytes. No tensor checksum is silently treated as a file checksum.
The 4x4 Gram is for errors relative to the SAME reference, normalized by its
squared norm. Quantities describe closed-loop endpoint interventions, not
same-input per-layer recovery defects. A source stays one statistical unit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ARMS = ("c64_sidecar", "c64_decoded", "int8_sidecar", "int8_decoded")
FAMILIES = dict(zip(ARMS, ("d4_c64_sidecar", "d4_c64_decoded",
                           "d4_c128i8_sidecar", "d4_c128i8_decoded")))


def summarize(reference, candidates):
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    denom = float(reference @ reference)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("Reference squared norm must be finite and positive")
    errors = []
    for arm in ARMS:
        x = np.asarray(candidates[arm], dtype=np.float64).reshape(-1)
        if x.shape != reference.shape or not np.isfinite(x).all():
            raise ValueError(f"Shape/nonfinite mismatch: {arm}")
        errors.append(x - reference)
    e = np.stack(errors)
    gram = e @ e.T / denom
    squared = np.diag(gram)
    norms = np.sqrt(np.maximum(squared, 0))
    interaction = np.array([1., -1., -1., 1.])
    c64_correction = np.array([-1., 1., 0., 0.])
    int8_correction = np.array([0., 0., -1., 1.])

    def metric(a, b):
        return float(a @ gram @ b)

    def pair(i, j):
        cn2 = max(float(gram[i, i] + gram[j, j] - 2 * gram[i, j]), 0.)
        alignment = float(gram[i, i] - gram[i, j])
        gain = float(gram[i, i] - gram[j, j])
        return {
            "baseline": ARMS[i], "candidate": ARMS[j],
            "correction_relative_l2": cn2 ** .5,
            "negative_error_dot_correction": alignment,
            "squared_error_reduction": gain,
            "squared_error_reduction_reconstructed": 2 * alignment - cn2,
            "cosine_with_negative_baseline_error": (
                alignment / (float(gram[i, i]) * cn2) ** .5
                if float(gram[i, i]) * cn2 > 0 else None),
        }

    c_norm2 = max(metric(c64_correction, c64_correction), 0.)
    i_norm2 = max(metric(int8_correction, int8_correction), 0.)
    ci_dot = metric(c64_correction, int8_correction)
    return {
        "reference_norm_squared": denom,
        "candidate_order": list(ARMS),
        "normalized_error_gram": gram.tolist(),
        "relative_l2": dict(zip(ARMS, norms.tolist())),
        "scalar_norm_did": float(norms @ interaction),
        "vector_interaction_relative_l2": max(metric(interaction, interaction), 0.) ** .5,
        "interface_correction_cosine_between_codecs": (
            ci_dot / (c_norm2 * i_norm2) ** .5 if c_norm2 * i_norm2 > 0 else None),
        "pairs": {"interface_c64": pair(0, 1), "interface_int8": pair(2, 3),
                  "codec_sidecar": pair(0, 2), "codec_decoded": pair(1, 3)},
    }


def read_artifact(record, root):
    path = Path(record["path"])
    if not path.is_absolute():
        path = root / path
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if "sha256" in record and digest != record["sha256"]:
        raise ValueError(f"Artifact file SHA256 mismatch: {path}")
    if path.suffix == ".npy":
        value = np.load(path, mmap_mode="r", allow_pickle=False)
    elif path.suffix == ".safetensors":
        from safetensors.torch import load_file
        value = load_file(str(path), device="cpu")[record.get("key", "latent")]
        if "index" in record:
            value = value[record["index"]]
        value = value.double().numpy()
    else:
        raise ValueError("Only .npy and .safetensors inputs are accepted")
    return value, {"path": str(path.resolve()), "sha256": digest,
                   "shape": list(value.shape), "key": record.get("key")}


def aggregate(rows):
    """Each source has weight 1/n; no pseudo-replication of tensor entries."""
    if not rows or len({r["source"] for r in rows}) != len(rows):
        raise ValueError("At least one unique source is required")
    result = {
        "statistical_unit": "source",
        "n_sources": len(rows),
        "mean_source_normalized_error_gram": np.mean(
            [r["normalized_error_gram"] for r in rows], axis=0).tolist(),
        "mean_relative_l2": {a: float(np.mean([r["relative_l2"][a] for r in rows]))
                             for a in ARMS},
        "mean_scalar_norm_did": float(np.mean([r["scalar_norm_did"] for r in rows])),
        "mean_vector_interaction_relative_l2": float(np.mean(
            [r["vector_interaction_relative_l2"] for r in rows])),
    }
    cosines = [r["interface_correction_cosine_between_codecs"] for r in rows
               if r["interface_correction_cosine_between_codecs"] is not None]
    result["mean_defined_interface_correction_cosine"] = (
        float(np.mean(cosines)) if cosines else None)
    result["defined_interface_correction_cosine_sources"] = len(cosines)
    result["mean_pair_metrics"] = {}
    for name in rows[0]["pairs"]:
        result["mean_pair_metrics"][name] = {}
        for key in ("correction_relative_l2", "negative_error_dot_correction",
                    "squared_error_reduction", "squared_error_reduction_reconstructed"):
            result["mean_pair_metrics"][name][key] = float(np.mean(
                [r["pairs"][name][key] for r in rows]))
    return result


def manifest_from_generation(stage, reference_latents, generation_receipt):
    """Use actual run_d4 output layout and published candidate file hashes.

    Caller supplies the two local cluster roots; the public receipt contains
    no absolute roots and no reference-latent hash. The resulting report hashes
    the actual reference bytes and does not call this archive authentication.
    """
    source_ids = list(generation_receipt[FAMILIES[ARMS[0]]]["clips"])
    sources = []
    for source in source_ids:
        artifacts = {"reference": {"path": str(reference_latents.resolve() /
                        (source + ".final.safetensors")), "key": "latent"}}
        for arm, family in FAMILIES.items():
            record = generation_receipt[family]["clips"][source]
            artifacts[arm] = {"path": str(stage.resolve() / family /
                               (source + ".final.safetensors")), "key": "latent",
                              "sha256": record["final_latent_sha256"]}
        sources.append({"source": source, "artifacts": artifacts})
    return {"sources": sources, "reference_identity":
            "Actual reference bytes hashed on read; public receipt has no expected reference file hash"}


def selftest():
    # Exactly the same decoded correction in both codecs, but norm DID > 0.
    reference = np.array([3., 4.])
    errors = {"c64_sidecar": [1., 0.], "c64_decoded": [0., 0.],
              "int8_sidecar": [1., 1.], "int8_decoded": [0., 1.]}
    result = summarize(reference, {k: reference + np.array(v) for k, v in errors.items()})
    assert result["vector_interaction_relative_l2"] < 1e-8
    assert np.isclose(result["scalar_norm_did"], (2 - np.sqrt(2)) / 5)
    assert np.isclose(result["interface_correction_cosine_between_codecs"], 1)
    for row in result["pairs"].values():
        assert np.isclose(row["squared_error_reduction"],
                          row["squared_error_reduction_reconstructed"], atol=1e-14)
    equal = aggregate([{"source": "s1", **result}, {"source": "s2", **result}])
    assert np.isclose(equal["mean_scalar_norm_did"], result["scalar_norm_did"])
    generator = np.random.default_rng(23)
    random_reference = generator.normal(size=(8, 7))
    random_candidates = {a: random_reference + generator.normal(size=(8, 7)) * .1
                         for a in ARMS}
    random_result = summarize(random_reference, random_candidates)
    vector = (random_candidates["int8_decoded"] - random_candidates["int8_sidecar"]
              - random_candidates["c64_decoded"] + random_candidates["c64_sidecar"])
    assert np.isclose(random_result["vector_interaction_relative_l2"],
                      np.linalg.norm(vector) / np.linalg.norm(random_reference))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--reference-latents", type=Path)
    parser.add_argument("--generation-receipt", type=Path)
    args = parser.parse_args()
    if args.selftest:
        print(json.dumps({"selftest": "PASS", "norm_did_counterexample": selftest()}, indent=2))
    else:
        if args.out is None:
            parser.error("Provide --out, or --selftest")
        if args.manifest is not None:
            manifest = json.loads(args.manifest.read_text())
            root = args.manifest.parent
        elif args.stage and args.reference_latents and args.generation_receipt:
            manifest = manifest_from_generation(args.stage, args.reference_latents,
                                                json.loads(args.generation_receipt.read_text()))
            root = Path.cwd()
        else:
            parser.error("Provide manifest or all three of --stage, --reference-latents, --generation-receipt")
        rows = []
        for row in manifest["sources"]:
            arrays, receipts = {}, {}
            for name in ("reference", *ARMS):
                arrays[name], receipts[name] = read_artifact(row["artifacts"][name], root)
            shapes = {tuple(receipt["shape"]) for receipt in receipts.values()}
            if len(shapes) != 1:
                raise ValueError(f"Latent axes/shape mismatch for {row['source']}")
            rows.append({"source": row["source"], "artifacts": receipts,
                         **summarize(arrays["reference"], arrays)})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "evidence_kind": "REPLAY_OF_EXISTING_FINAL_LATENTS_NO_NEW_INFERENCE",
            "scope": "Closed-loop endpoint vectors; per-layer mechanism requires same-input replay",
            "manifest": manifest, "source_equal": aggregate(rows), "sources": rows}, indent=2) + "\n")
