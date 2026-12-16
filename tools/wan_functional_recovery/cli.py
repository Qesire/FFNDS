"""Replay explicit Wan FFN captures; this CLI does not load a model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .reference import (
    TERMINAL_ALPHAS, fit_profile_gain, gain_line_delta, gate_center,
    history_delta, history_delta_from_operands, select_terminal_alpha,
    terminal_line_gram,
)


SCHEMA = "wan_functional_capture_v1"


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _fit_report(fit):
    return {
        "gain": fit.gain.tolist(), "metric": fit.metric,
        "numerical_rank": fit.numerical_rank,
        "singular_values": fit.singular_values.tolist(),
        "loss_before": fit.loss_before, "loss_after": fit.loss_after,
        "normal_residual_norm": fit.normal_residual_norm,
    }


def _profile(a):
    args = (a["qp"], a["target"], a["basis_fit"], a["h"], a["gain0"])
    fit = fit_profile_gain(*args, metric="gate_center", gate=a["gate"])
    raw = fit_profile_gain(*args, metric="raw")
    out = {"gate_center": _fit_report(fit), "raw_real_reference": _fit_report(raw)}
    if "basis_gram" in a:
        basis = np.asarray(a["basis_fit"], dtype=np.float64)
        expected = basis @ basis.T
        out["recorded_vv_vs_vd_gram_max_abs"] = float(
            np.max(np.abs(a["basis_gram"] - expected))
        )
    if "basis_emit" in a:
        out["fit_vs_emit_basis_max_abs"] = float(
            np.max(np.abs(a["basis_fit"] - a["basis_emit"]))
        )
    return out


def _indices(values, n, name):
    values = np.asarray(values)
    if (values.ndim != 1 or values.dtype.kind not in "iu" or not len(values)
            or np.any(values < 0) or np.any(values >= n)
            or len(np.unique(values)) != len(values)):
        raise ValueError(f"{name} must contain distinct valid integer rows")
    return values


def _row_affine(value, rows):
    return value if value.ndim == 1 else value[rows]


def _terminal(a, meta):
    state = a["state0"]
    n = len(state)
    train = _indices(a["train_rows"], n, "train_rows")
    held = _indices(a["heldout_rows"], n, "heldout_rows")
    logical = a["logical_token_ids"]
    probes = a["probe_ids"]
    if (logical.shape != (n,) or logical.dtype.kind not in "iu"
            or len(np.unique(logical)) != n):
        raise ValueError("logical_token_ids must identify every observer uniquely")
    if np.intersect1d(train, held).size:
        raise ValueError("train and heldout rows must be disjoint")
    if np.intersect1d(logical, probes).size:
        raise ValueError("terminal observers must be disjoint from original P")
    gain0 = np.asarray(a["gain0"], dtype=np.float64)
    gain_gate = np.asarray(a["gain_gate"], dtype=np.float64)
    dg = gain_gate - gain0
    raw_direction = gain_line_delta(
        a["q_rows"], a["k_rows"], a["qp"], a["h"], dg,
        a["basis_fit"], a["basis_emit"], eta=float(meta["eta"]),
    )
    direction = raw_direction * a["outer_gate"]

    def gram(rows):
        return terminal_line_gram(
            state[rows], direction[rows],
            _row_affine(a["head_scale"], rows),
            _row_affine(a["head_shift"], rows),
            a["head_weight"], a["head_bias"], a["truth"][rows],
            float(meta["ln_epsilon"]),
        )

    choice = select_terminal_alpha(gram(train))
    held_loss = gram(held).loss(TERMINAL_ALPHAS).mean(axis=1)
    return {
        "candidate_alphas": list(TERMINAL_ALPHAS),
        "selected_alpha": choice.alpha,
        "selected_gain": (gain0 + choice.alpha * dg).tolist(),
        "train_mean_velocity_sse": choice.train_mean_losses.tolist(),
        "heldout_mean_velocity_sse": held_loss.tolist(),
        "selected_heldout_velocity_sse": float(held_loss[choice.index]),
        "train_logical_token_ids": logical[train].tolist(),
        "heldout_logical_token_ids": logical[held].tolist(),
        "selection_uses_heldout": False,
        "native_candidate_recheck": "NOT_PERFORMED_BY_REFERENCE_REPLAY",
        "alpha_zero_native_policy": "reuse original W0 output and coefficients",
    }


def _history(a):
    protected = a.get("protected_rows", ())
    args = (a["a0"], a["jmap"], a["gain"], a["basis_emit"])
    predicted = history_delta(a["epsilon"], *args, protected_rows=protected)
    out = {"predicted_raw_delta_squared_norm": float(np.sum(predicted**2)),
           "assumption": "same input, fixed gain and coefficients, exact P history"}
    if "gate" in a:
        out["predicted_gate_center_delta_squared_norm"] = float(
            np.sum(gate_center(predicted, a["gate"])**2)
        )
    if "actual_output_delta" in a:
        residual = a["actual_output_delta"] - predicted
        out["actual_minus_real_prediction_max_abs"] = float(np.max(np.abs(residual)))
        out["actual_minus_real_prediction_squared_norm"] = float(np.sum(residual**2))
    if "delta_du_fp32" in a and "delta_dub" in a:
        operand_prediction = history_delta_from_operands(
            a["delta_du_fp32"], a["delta_dub"], *args, protected_rows=protected,
        )
        out["operand_vs_real_prediction_squared_norm"] = float(
            np.sum((operand_prediction - predicted)**2)
        )
        if "actual_output_delta" in a:
            out["actual_minus_operand_prediction_squared_norm"] = float(
                np.sum((a["actual_output_delta"] - operand_prediction)**2)
            )
    return out


def replay(bundle):
    """Return a reference result, keeping declared capture identity explicit."""
    bundle = Path(bundle)
    metadata_path, array_path = bundle / "metadata.json", bundle / "arrays.npz"
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"metadata schema must be {SCHEMA}")
    if meta.get("origin") not in ("synthetic", "native_capture"):
        raise ValueError("origin must be synthetic or native_capture")
    for field in ("capture_id", "source_id", "model_input_id", "teacher_scope"):
        if not meta.get(field):
            raise ValueError(f"metadata requires {field}")
    with np.load(array_path, allow_pickle=False) as data:
        a = {key: data[key] for key in data.files}
    kind = meta["kind"]
    if kind == "profile":
        result = _profile(a)
    elif kind == "terminal":
        result = _terminal(a, meta)
    elif kind == "history":
        result = _history(a)
    else:
        raise ValueError("kind must be profile, terminal or history")
    return {
        "schema": "wan_functional_replay_result_v1",
        "evidence_level": "float64_reference_replay",
        "native_runtime_verified": False,
        "input_declared_origin": meta["origin"],
        "capture_metadata": meta,
        "input_sha256": {"metadata.json": _sha256(metadata_path),
                         "arrays.npz": _sha256(array_path)},
        "numpy_version": np.__version__, "result": result,
    }


def demo(output):
    """Write three explicitly synthetic captures and run the real replay path."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(77)
    p, r, d, n, out = 5, 3, 12, 8, 6
    qp, vf = rng.normal(size=(p, r)), rng.normal(size=(r, d))
    h0 = rng.normal(size=(p, p))
    h = h0 @ h0.T + np.eye(p)
    gain0 = rng.normal(size=r)
    target, gate = rng.normal(size=(p, d)), rng.normal(size=(p, d))
    fit = fit_profile_gain(qp, target, vf, h, gain0, metric="gate_center", gate=gate)
    profile = dict(qp=qp, target=target, basis_fit=vf, basis_emit=vf.copy(),
                   basis_gram=vf @ vf.T, h=h, gain0=gain0, gate=gate)
    q, k = rng.normal(size=(n, r)), rng.normal(size=(n, p))
    state, outer_gate = rng.normal(size=(n, d)), rng.normal(size=d)
    scale, shift = rng.normal(size=(n, d)), rng.normal(size=(n, d))
    weight, bias = rng.normal(size=(out, d)), rng.normal(size=out)
    direction = gain_line_delta(q, k, qp, h, fit.gain - gain0, vf) * outer_gate
    z = state + 0.5 * direction
    centered = z - z.mean(axis=-1, keepdims=True)
    normed = centered / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + 1e-6)
    truth = (normed * scale + shift) @ weight.T + bias
    terminal = dict(
        state0=state, q_rows=q, k_rows=k, qp=qp, h=h, basis_fit=vf,
        basis_emit=vf.copy(), gain0=gain0, gain_gate=fit.gain,
        outer_gate=outer_gate, head_scale=scale, head_shift=shift,
        head_weight=weight, head_bias=bias, truth=truth,
        logical_token_ids=np.arange(p, p + n), probe_ids=np.arange(p),
        train_rows=np.arange(n//2), heldout_rows=np.arange(n//2, n),
    )
    epsilon, a0, jmap = rng.normal(size=(n, d)), rng.normal(size=(d, d)), rng.normal(size=(d, r))
    history = dict(epsilon=epsilon, a0=a0, jmap=jmap, gain=gain0,
                   basis_emit=vf, gate=outer_gate,
                   actual_output_delta=history_delta(epsilon, a0, jmap, gain0, vf))
    for kind, arrays in (("profile", profile), ("terminal", terminal), ("history", history)):
        folder = root / f"capture_{kind}"
        folder.mkdir()
        meta = {
            "schema": SCHEMA, "origin": "synthetic", "kind": kind,
            "capture_id": f"synthetic77-{kind}", "source_id": "synthetic77",
            "model_input_id": "synthetic-array-fixture", "teacher_scope": "synthetic",
            "eta": 0.5, "ln_epsilon": 1e-6,
            "note": "Small synthetic geometry; no Wan weights, GPU or model results.",
        }
        _write_json(folder / "metadata.json", meta)
        np.savez(folder / "arrays.npz", **arrays)
        _write_json(root / f"result_{kind}.json", replay(folder))
    return {"output": str(root), "captures": 3, "origin": "synthetic"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay", help="replay metadata.json + arrays.npz")
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True, help="new result JSON path")
    synth = commands.add_parser("demo", help="create and replay small synthetic captures")
    synth.add_argument("--output", type=Path, required=True, help="new directory")
    args = parser.parse_args(argv)
    if args.command == "demo":
        result = demo(args.output)
    else:
        result = replay(args.bundle)
        _write_json(args.output, result)
        result = {"output": str(args.output), "evidence_level": result["evidence_level"],
                  "input_declared_origin": result["input_declared_origin"]}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
