"""Small synthetic FP64 checks of the three identities in MECHANISM.md.

No model, real cache, codec, BF16/FP32 cast, GPU, video, fitting search or
parameter grid is used. Fixed synthetic native-P observations are used to
recompute the already specified GLS/ridge readouts, then differences are
compared with the separately evaluated closed-form perturbation operators.

Run: python verify_mechanism.py --output MECHANISM_CERTIFICATES.json
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np


SEED = 20261130


def selector(n, indices):
    return np.eye(n, dtype=np.float64)[indices]


def certify(actual, expected):
    error = np.asarray(actual) - np.asarray(expected)
    max_error = float(np.max(np.abs(error)))
    max_expected = float(np.max(np.abs(expected)))
    tolerance = 1e-10 + 1e-12 * max_expected
    if not np.isfinite(max_error) or max_error > tolerance:
        raise AssertionError((max_error, tolerance))
    return {
        "max_abs_residual": max_error,
        "expected_frobenius_norm": float(np.linalg.norm(expected)),
        "tolerance": tolerance,
        "pass": True,
    }


def gelu(x):
    # An arbitrary fixed native nonlinearity; no model/LUT fidelity is claimed.
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def check_ffn(rng):
    n, d, hidden, selected, rank, p = 19, 7, 11, 5, 3, 4
    indices = np.array([0, 5, 11, 18])
    P = selector(n, indices)
    H = np.eye(n) - P.T @ P
    current = rng.normal(size=(n, d))
    anchor = rng.normal(size=(n, d))
    defect = rng.normal(scale=0.03, size=(n, d))
    w1 = rng.normal(scale=0.3, size=(d, hidden))
    b1 = rng.normal(scale=0.1, size=hidden)
    w2 = rng.normal(scale=0.3, size=(hidden, d))
    A0 = rng.normal(scale=0.2, size=(d, d))
    J = rng.normal(scale=0.2, size=(d, rank))
    Zmap = rng.normal(scale=0.2, size=(selected, rank))
    V = rng.normal(scale=0.3, size=(rank, d))
    y0 = gelu(anchor @ w1 + b1) @ w2
    teacher = gelu(current @ w1 + b1) @ w2
    # z0k and selected features stay tied to the ORIGINAL anchor.
    za = anchor @ w1[:, :selected] + b1[:selected]
    zs = current @ w1[:, :selected] + b1[:selected]
    dh = gelu(zs) - gelu(za)
    beta = rng.normal(scale=0.2, size=selected)
    scale = 0.5 + rng.random(selected)
    x = (dh - (zs - za) * beta) / scale
    xp = x[indices]
    inv_metric = np.diag(1.0 + rng.random(p))

    def operands(old_rows, rows):
        du = current[rows] - old_rows
        base = y0[rows] + du @ A0 + dh[rows] @ w2[:selected]
        q = dh[rows] @ Zmap - du @ J
        return base, q

    def readout(stored_anchor):
        base, q = operands(stored_anchor, slice(None))
        # The exact-P sidecar is deliberately independent of stored_anchor.
        bp, qp = operands(anchor[indices], indices)
        target = teacher[indices] - bp
        system = xp @ xp.T / selected + inv_metric
        iq = np.linalg.solve(system, qp)
        gain_system = (qp.T @ iq) * (V @ V.T)
        gain_rhs = np.sum(iq * (target @ V.T), axis=0)
        gain = np.linalg.solve(gain_system, gain_rhs)
        coeff = np.linalg.solve(system, target - (qp * gain) @ V)
        output = base + (q * gain) @ V + 0.5 * (x @ xp.T / selected) @ coeff
        output[indices] = teacher[indices]
        return output, dict(base=bp, q=qp, x=xp, target=target, gain=gain, coeff=coeff)

    original, fit0 = readout(anchor)
    compressed, fit1 = readout(anchor + defect)
    unchanged = {k: bool(np.array_equal(fit0[k], fit1[k])) for k in fit0}
    if not all(unchanged.values()):
        raise AssertionError("Protected-P fit changed at fixed current input")
    L = -A0 + J @ np.diag(fit0["gain"]) @ V
    predicted_difference = H @ defect @ L
    result = certify(compressed - original, predicted_difference)
    return {
        "formula": "deltaY = H E (-A0 + J diag(g) V)",
        "shapes": dict(tokens=n, channels=d, selected=selected, rank=rank, probes=p),
        "exact_P_fit_fields_bitwise_unchanged": unchanged,
        "probe_output_difference_max_abs": float(np.max(np.abs((compressed-original)[indices]))),
        "identity": result,
        "conditions": "fixed U, original z0k/y0/features/pack, original u0 P sidecar; real-arithmetic readout approximated in FP64",
    }


def ridge_readout(base, features, indices, teacher_P, alpha):
    xp = features[indices]
    coeff = np.linalg.solve(xp.T @ xp + alpha * np.eye(features.shape[1]),
                            xp.T @ (teacher_P - base[indices]))
    output = base + features @ coeff
    output[indices] = teacher_P
    return output


def check_attention(rng):
    n, d, width, p = 23, 6, 4, 5
    indices = np.array([0, 4, 9, 16, 22])
    P = selector(n, indices)
    H = np.eye(n) - P.T @ P
    X = np.column_stack((np.ones(n), rng.normal(size=(n, width-1))))
    C = rng.normal(size=(n, d))
    E = rng.normal(scale=0.05, size=(n, d))
    D = np.diag(0.3 + rng.random(d))
    sparse = rng.normal(size=(n, d))
    rho = rng.random((n, 1))
    mean = rng.normal(size=(1, d))
    teacher_P = rng.normal(size=(p, d))
    alpha = 6.4
    # Independently construct the two bases, then separately refit ridge.
    base0 = (1.0-rho) * sparse + rho * mean + C @ D
    base1 = (1.0-rho) * sparse + rho * mean + (C+E) @ D
    out0 = ridge_readout(base0, X, indices, teacher_P, alpha)
    out1 = ridge_readout(base1, X, indices, teacher_P, alpha)
    xp = X[indices]
    K = X @ np.linalg.solve(xp.T @ xp + alpha * np.eye(width), xp.T)
    predicted_difference = H @ (np.eye(n) - K @ P) @ E @ D
    return {
        "formula": "deltaY = H (I-KP) E_C D",
        "shapes": dict(tokens=n, channels=d, features=width, probes=p),
        "alpha": alpha,
        "intercept_regularized": True,
        "probe_output_difference_max_abs": float(np.max(np.abs((out1-out0)[indices]))),
        "identity": certify(out1-out0, predicted_difference),
        "conditions": "fixed current input/features/routing/D; both P fits read their actual deployed bases",
    }


def check_noncontraction():
    n, alpha = 100, 6.4
    indices = np.array([0])
    X = np.ones((n, 1))
    base0 = np.zeros((n, 1))
    E = np.zeros_like(base0)
    E[0, 0] = 1.0
    teacher_P = np.zeros((1, 1))
    out0 = ridge_readout(base0, X, indices, teacher_P, alpha)
    out1 = ridge_readout(E, X, indices, teacher_P, alpha)
    expected = np.full((n, 1), -1.0/(1.0+alpha))
    expected[0] = 0.0
    identity = certify(out1-out0, expected)
    output_norm = float(np.linalg.norm(out1-out0))
    input_norm = float(np.linalg.norm(E))
    if output_norm <= input_norm:
        raise AssertionError("Counterexample did not amplify the full defect norm")
    return {
        "construction": "constant feature, one P row, defect only at P, alpha=6.4; no feature extrapolation needed",
        "tokens": n,
        "probes": 1,
        "alpha": alpha,
        "input_defect_norm": input_norm,
        "input_defect_norm_outside_P": 0.0,
        "output_difference_norm": output_norm,
        "closed_form_norm": float(np.sqrt(n-1)/(1.0+alpha)),
        "amplifies_full_defect_norm": True,
        "identity": identity,
        "interpretation": "refutes unconditional contraction of the general ridge observer; does not establish this defect geometry in real FFNDS",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(SEED)
    report = {
        "schema_version": 1,
        "scope": "SYNTHETIC_FP64_IDENTITY_CHECKS_ONLY",
        "seed": SEED,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "real_model_tensors_used": False,
        "quantization_codec_executed": False,
        "intermediate_or_final_casts_simulated": False,
        "GPU_or_video_executed": False,
        "fit_search_or_grid": False,
        "ffn": check_ffn(rng),
        "attention": check_attention(rng),
        "noncontraction": check_noncontraction(),
        "all_checks_passed": True,
        "limitations": [
            "FP64 numerical certificates illustrate algebraic identities; their proofs and conditions are in MECHANISM.md.",
            "No BF16 dub, FP32 roundoff, code/scales, solver, VAE or closed-loop quality are validated.",
            "The examples do not establish a mechanism or performance advantage on real Wan tensors.",
        ],
    }
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
