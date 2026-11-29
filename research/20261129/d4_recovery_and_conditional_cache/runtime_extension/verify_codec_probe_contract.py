"""Reproduce the sidecar-defect trap and verify the explicit raw-probe API."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from codec_probe_contract import bf16_rne, encode


def main():
    rng = np.random.default_rng(20261129)
    history = bf16_rne(rng.standard_normal((3, 180, 128)).astype(np.float32))
    history[:, :128, 0] = 0  # Frozen zero-group scale rule.
    probes = np.array([177, 127, 128, 3], dtype=np.int64)  # Nonmonotonic; crosses tail.
    kept = encode(history, probes, retain_exact_probes=True)
    absent = encode(history, probes, retain_exact_probes=False)
    decoded_p, exact_p = kept.raw_probe_pair()
    legacy_p = kept.decode_legacy()[:, probes]
    current_sigma = np.linspace(0, 2, 128, dtype=np.float32)[None, None]
    raw_defect = (exact_p - decoded_p) * current_sigma / np.float32(1.7)
    legacy_defect = (exact_p - legacy_p) * current_sigma / np.float32(1.7)
    assert np.count_nonzero(legacy_defect) == 0
    assert np.count_nonzero(raw_defect) > 0
    assert kept.fingerprint() == absent.fingerprint()
    assert np.array_equal(kept.decode_raw(), absent.decode_raw())
    assert np.array_equal(kept.decode_rows(probes), kept.decode_raw()[:, probes])
    assert np.array_equal(exact_p, history[:, probes])
    assert np.array_equal(kept.scales[:, 0, 0], np.ones(3, dtype=np.float32))
    outside = np.setdiff1d(np.arange(180), probes)
    assert np.array_equal(kept.decode_legacy()[:, outside], kept.decode_raw()[:, outside])
    # Probe final overwrite occurs after recovery, independent of the cache pair.
    teacher = bf16_rne(rng.standard_normal(exact_p.shape).astype(np.float32))
    output = kept.decode_raw()
    output[:, probes] = teacher
    assert np.array_equal(output[:, probes], teacher)
    # A gathered tile must not be re-grouped from row zero.
    wrongly_regrouped = bf16_rne(kept.code[:, probes].astype(np.float32)
                                * kept.scales[:, :1])
    assert not np.array_equal(wrongly_regrouped, decoded_p)
    root = Path(__file__).resolve().parent
    snapshot = root.parent / "runtime/source/d4_codec.py"
    report = {
        "evidence_kind": "CPU_NUMPY_SEMANTIC_REFERENCE",
        "model_forward": False,
        "gpu_runtime_integrated": False,
        "source_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        "seed": 20261129,
        "shape": list(history.shape),
        "production_probe_order": probes.tolist(),
        "all_assertions_pass": True,
        "same_code_with_and_without_exact_sidecar": True,
        "raw_probe_gather_equals_full_raw_decode": True,
        "native_probe_final_overwrite_exact": True,
        "legacy_restored_defect_nonzero_elements": int(np.count_nonzero(legacy_defect)),
        "raw_decoder_defect_nonzero_elements": int(np.count_nonzero(raw_defect)),
        "raw_decoder_defect_l2": float(np.linalg.norm(raw_defect.astype(np.float64))),
        "wrong_gather_grouping_changed_elements": int(np.count_nonzero(wrongly_regrouped != decoded_p)),
        "notes": "BF16 RNE is emulated in NumPy; no PyTorch/CUDA code was executed."
    }
    path = root / "CODEC_PROBE_CONTRACT_CERTIFICATE.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
