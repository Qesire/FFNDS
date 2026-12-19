"""Offline readout coverage and return-path diagnostics on signed preserve panels.

Reader rows are serialized by joint_runtime._readers as [split,role,8].
Each prefix of splits gives one nested coverage, with no response-dependent
reader or action choice. The saved reader state is the complete successor
block exit. The terminal comparisons never enter the reader selection.
"""

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import median

import torch

from .joint_analysis import _spearman
from .terminal_fit import _blocks, _panel
from .terminal_protocol import plan


ROLES = ("audio", "video")
ACTIONS, FIT, HOLD = plan("preserve")


def _objectives(audio, video):
    if any(t.shape != (16,) or not t.isfinite().all() or (t < 0).any() for t in (audio, video)):
        raise ValueError("need 16 finite nonnegative losses per role")
    return dict(audio=audio, video=video, mean=(audio + video) / 2, max=torch.maximum(audio, video))


def readouts(reader, local):
    """SSE normalized by the energy of the same role and sampled positions."""
    if reader.ndim != 3 or reader.shape[:2] != (37, 48) or not reader.is_floating_point():
        raise ValueError("need a 37 x 48 x D reader panel")
    # Accumulate by split first. Never reshape into [2,24,D] directly.
    x = reader[[0, *HOLD]].reshape(17, 3, 2, -1).double()
    den = x[0].square().sum(-1).cumsum(0)
    if (den <= 0).any() or not den.isfinite().all():
        raise ValueError("invalid reader reference")
    err = (x[1:] - x[:1]).square().sum(-1).cumsum(1) / den
    scores = {f"r{8*(i+1)}": _objectives(*err[:, i].T) for i in range(3)}
    if any(local[r].shape != (37,) or local[r][0] != 0 for r in ROLES):
        raise ValueError("invalid full-target local panel")
    scores["full"] = _objectives(*(local[r][HOLD].double() for r in ROLES))
    return scores


def _alignment(true_sq, add_sq, diff_sq, dot):
    # alpha is the least-squares coefficient for approximating the joint
    # response by a scaled sum of singles. It is diagnostic only.
    return dict(
        cos=dot / sqrt(true_sq * add_sq) if true_sq and add_sq else None,
        relative_l2=sqrt(diff_sq / true_sq) if true_sq else None,
        amplitude_ratio=sqrt(add_sq / true_sq) if true_sq else None,
        alpha=dot / add_sq if add_sq else None,
    )


def composition(base, delta):
    """Stream FP64 squared norms, signed product and residual for 16 joint tests."""
    if (
        delta.shape != (len(ACTIONS), *base.shape)
        or not base.numel()
        or not base.is_floating_point()
        or not delta.is_floating_point()
        or delta[0].count_nonzero()
    ):
        raise ValueError("invalid signed response panel")
    energy = base.double().square().sum()
    if not energy.isfinite() or energy <= 0:
        raise ValueError("invalid velocity reference")
    singles, matrix, _, _ = _panel(ACTIONS, FIT, HOLD, "cpu")
    weights = matrix[HOLD]
    stats = torch.zeros((len(HOLD), 4), dtype=torch.float64)
    for b in _blocks(delta):
        true = b[HOLD]
        add = weights @ b[singles]
        stats[:, 0] += true.square().sum(1)
        stats[:, 1] += add.square().sum(1)
        stats[:, 2] += (true - add).square().sum(1)
        stats[:, 3] += (true * add).sum(1)
    if not stats.isfinite().all():
        raise ValueError("nonfinite single or joint response")
    pooled = _alignment(*stats.sum(0).tolist())
    items = [_alignment(*row) for row in stats.tolist()]
    med = {}
    for key in pooled:
        vals = [x[key] for x in items if x[key] is not None]
        med[key] = median(vals) if vals else None
    pooled.update(
        median=med,
        nonzero=int((stats[:, 0] > 0).sum()),
        nonzero_add=int((stats[:, 1] > 0).sum()),
        beats_zero=int((stats[:, 2] < stats[:, 0]).sum()),
    )
    return stats[:, 0] / energy, pooled


def decision(scores, actual, objective):
    """One shared decision, ties in protocol order. Artifacts use global indices."""
    def rank(key):
        if scores is None:
            return None
        return _spearman(scores[key].tolist(), actual[key].tolist())

    i = 0 if scores is None else int(scores[objective].argmin())
    values = {r: float(t[i]) for r, t in actual.items()}
    return dict(
        index=HOLD[i],
        loss=values,
        both=all(values[r] < actual[r][0].item() for r in ROLES),
        rho=rank(objective),
        rho_role={r: rank(r) for r in ROLES},
        rank=1 + int((actual[objective] < values[objective]).sum()),
        within_4_2=values["audio"] <= 0.04**2 and values["video"] <= 0.02**2,
    )


@torch.inference_mode()
def evaluate(data):
    p = data["preserve"]
    if (
        (p["actions"], p["fit"], p["test"]) != (ACTIONS, FIT, HOLD)
        or p["reader"].shape != (37, 48, 5376)
        or data["step"] != 5
    ):
        raise ValueError("wrong protocol, shape, or timestep")
    budget = data["budget"]
    if len(budget["groups"]) != 4 or any(
        not 0 < budget["saved"][k] == budget["base"][k] - budget["remaining"][k]
        for k in ("tiles", "pairs")
    ):
        raise ValueError("invalid matched budget")
    result = {k: data[k] for k in ("case", "seed", "layer", "step")}
    pred = readouts(p["reader"], p["local"])
    for suffix in ("m5", "dense"):
        losses, diagnostics = {}, {}
        for r in ROLES:
            block = p[suffix][r]
            losses[r], diagnostics[r] = composition(block["base"], block["delta"])
        actual = _objectives(**losses)
        methods = {"mass": decision(None, actual, "mean")}
        for name, scores in {**pred, "oracle": actual}.items():
            for obj in ("mean", "max"):
                methods[f"{name}_{obj}"] = decision(scores, actual, obj)
        result[suffix] = dict(methods=methods, composition=diagnostics)
    return result


def collect(folders):
    rows, seen = [], set()
    for folder in folders:
        files = sorted(folder.glob("*-[01]-[23][46].pt"))
        if not files:
            raise FileNotFoundError(f"no terminal response panels in {folder}")
        for path in files:
            row = evaluate(torch.load(path, map_location="cpu", weights_only=True, mmap=True))
            name = f"{row['case']}-{row['seed']}-{row['layer']}"
            if name != path.stem or name in seen or row["layer"] not in (24, 36):
                raise ValueError("mismatched or repeated window")
            seen.add(name)
            rows.append(row)
    return dict(schema=1, windows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, action="extend", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    payload = collect(args.folder)
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(text + "\n")
    print("scored windows", len(payload["windows"]))
