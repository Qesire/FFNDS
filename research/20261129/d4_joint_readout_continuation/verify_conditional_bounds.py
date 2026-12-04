#!/usr/bin/env python3
"""Constructive bounds for a conditional cache, with no model claims."""
import json
from pathlib import Path

import numpy as np


def quant(x, maximum_integer):
    scale = np.max(np.abs(x), axis=0, keepdims=True) / maximum_integer
    scale = np.where(scale > 0, scale, 1)
    return np.round(x/scale).clip(-maximum_integer, maximum_integer)*scale


def main():
    c = np.ones((3, 1))
    a = np.array([[1.], [-2.], [-2.]])
    m = np.linalg.lstsq(a, c, rcond=None)[0]
    r = c-a@m
    ordinary = quant(c, 7)
    conditional = a@m+quant(r, 7)
    assert np.sum(r*r) < np.sum(c*c)
    assert np.max(np.abs(r)) > np.max(np.abs(c))
    assert np.sum((c-ordinary)**2) == 0
    assert abs(np.sum((c-conditional)**2)-2/441) < 1e-14
    rng = np.random.default_rng(294)
    n, f, rank, d = 200, 31, 32, 128
    aa = rng.normal(size=(n, f))
    z = rng.normal(size=(n, rank))
    u = rng.normal(size=(d, rank))
    mm = rng.normal(size=(f, d))
    cc = z@u.T+aa@mm
    represented_rank = np.linalg.matrix_rank(cc)
    assert represented_rank == f+rank
    N, H, L, D, F, R = 31668, 40, 40, 128, 31, 32
    gh = H*L
    common = N*gh*F*2+N*gh*4+gh*F*D*4
    int4_code = N*gh*D//2
    scales = gh*((N+127)//128)*D*4
    basis = gh*D*R*2
    out = {
        "status": "PASS_CONSTRUCTIVE_CPU_WITNESSES",
        "evidence_kind": "SYNTHETIC_ALGEBRA_AND_STATIC_BYTES_NO_WAN_RUN",
        "lower_energy_can_raise_block_max_and_quant_error": {
            "C": c.ravel().tolist(), "A": a.ravel().tolist(), "residual": r.ravel().tolist(),
            "C_squared_energy": float(np.sum(c*c)), "residual_squared_energy": float(np.sum(r*r)),
            "C_max": float(np.max(np.abs(c))), "residual_max": float(np.max(np.abs(r))),
            "direct_INT4_squared_error": float(np.sum((c-ordinary)**2)),
            "conditional_INT4_squared_error": float(np.sum((c-conditional)**2)),
            "quantizer": "symmetric [-7,7], one group, round to nearest"},
        "precast_conditional_rank": {"rank_A": f, "rank_code": rank,
                                      "rank_sum_decode": int(represented_rank), "bound": f+rank},
        "production_field_bytes": {
            "shape": {"tokens": N, "heads": H, "low_layers": L, "channels": D, "A_features": F},
            "conditional_INT4_GiB": (common+int4_code+scales)/2**30,
            "conditional_rank32_GiB": (common+N*gh*R*2+basis)/2**30,
            "INT4_FP32_scale_MiB": scales/2**20,
            "rank32_BF16_basis_MiB": basis/2**20,
            "difference_MiB": (scales-basis)/2**20,
            "exact_P64_sidecar_MiB_if_combined": gh*64*D*2/2**20,
            "scope": "logical low-history fields; no weights, routes, activations, packing workspace or allocator"},
        "INT4_vs_INT8_step_bound_max_ratio": 7/127,
        "bound_scope": "compares quantizer worst-case steps, not actual errors, recovered outputs or video"}
    path = Path(__file__).with_name("CONDITIONAL_BOUND_CERTIFICATES.json")
    path.write_text(json.dumps(out, indent=2, allow_nan=False)+"\n")
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
