"""NumPy CPU reference for separating a decoded P value from its exact sidecar.

The arrays use H x N x D, as in d4_codec.py. BF16 values are represented as
FP32 arrays containing exactly BF16-representable finite numbers. This is a
semantic reference for the INT8 storage/probe interface, not a PyTorch/CUDA
implementation or a throughput measurement.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np


def bf16_rne(values):
    """Finite FP32 -> BF16 round-to-nearest-even, returned in FP32 storage."""
    values = np.ascontiguousarray(values, dtype=np.float32)
    if not np.all(np.isfinite(values)):
        raise ValueError("This reference accepts finite values only")
    bits = values.view(np.uint32)
    rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view(np.float32)


@dataclass
class Int8History:
    code: np.ndarray
    scales: np.ndarray
    probe_ids: np.ndarray
    exact_probe_history: np.ndarray | None
    group_size: int = 128

    def decode_rows(self, rows):
        """Decode original row IDs; preserve each row's original INT8 group."""
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= self.code.shape[1]):
            raise ValueError("Invalid original token row IDs")
        scale = self.scales[:, rows // self.group_size, :]
        return bf16_rne(self.code[:, rows, :].astype(np.float32) * scale)

    def decode_raw(self):
        """Every row follows the deployed decoder, including P."""
        return self.decode_rows(np.arange(self.code.shape[1]))

    def raw_probe_pair(self):
        """Keep decoded C_P and exact C_P separate; neither overwrites the other."""
        if self.exact_probe_history is None:
            raise ValueError("Exact C_P sidecar was not retained at the anchor")
        return self.decode_rows(self.probe_ids), self.exact_probe_history.copy()

    def decode_legacy(self):
        """Reproduce the old sidecar policy only for the contract comparison."""
        result = self.decode_raw()
        if self.exact_probe_history is not None:
            result[:, self.probe_ids, :] = self.exact_probe_history
        return result

    def fingerprint(self):
        h = hashlib.sha256()
        for value in (self.code, self.scales):
            h.update(np.ascontiguousarray(value).tobytes())
        return h.hexdigest()


def encode(history, probes, *, retain_exact_probes):
    """Mirror the frozen INT8 groups, scales and RNE code rules on the CPU."""
    history = np.asarray(history, dtype=np.float32)
    if history.ndim != 3 or not np.array_equal(history, bf16_rne(history)):
        raise ValueError("history must be H x N x D with exact BF16 values")
    probes = np.asarray(probes, dtype=np.int64)
    if (probes.ndim != 1 or len(np.unique(probes)) != len(probes)
            or np.any(probes < 0) or np.any(probes >= history.shape[1])):
        raise ValueError("Invalid production probe row order")
    h, n, d = history.shape
    code = np.empty_like(history, dtype=np.int8)
    scales = np.empty((h, (n + 127) // 128, d), dtype=np.float32)
    for group, start in enumerate(range(0, n, 128)):
        values = history[:, start:start + 128]
        maximum = np.max(np.abs(values), axis=1)
        scale = np.where(maximum == 0, np.float32(1), maximum / np.float32(127))
        scales[:, group] = scale
        code[:, start:start + 128] = np.clip(
            np.rint(values / scale[:, None]), -127, 127
        ).astype(np.int8)
    exact = history[:, probes, :].copy() if retain_exact_probes else None
    return Int8History(code, scales, probes.copy(), exact)
