"""Score signed response artifacts privately. Keep only downstream aggregates for export."""

from itertools import product
from pathlib import Path
import torch

from . import cli, terminal_adjoint
from .teacher_replay import targets_of
from .terminal_fit import fit_terminal
from .terminal_metrics import analyze
from .terminal_protocol import plan
from .terminal_run import filename, input_path, load_inputs, parser


def signed(panel, suffix):
    x = panel[suffix]
    return {r: v["base"].double() + v["delta"].double() for r, v in x.items()}


def validate_panel(panel, mode):
    actions, fit, test = plan(mode)
    if (panel["actions"], panel["fit"], panel["test"]) != (actions, fit, test):
        raise ValueError("undeclared action split")
    if panel["reader"].shape != (37, 48, 5376):
        raise ValueError("reader shape mismatch")
    for suffix in ("dense", "m5"):
        for x in panel[suffix].values():
            if len(x["delta"]) != 37 or x["delta"][0].count_nonzero():
                raise ValueError("bad identity")


def full_control(panel, velocity, teacher):
    """No additional labels. Re-index into all 256 choices and verify held predictions."""
    options = list(product(range(4), repeat=4))
    ids = [options.index(a) for a in panel["actions"]]
    if not torch.equal(panel["all_readers"][ids], panel["reader"]):
        raise ValueError("full reader discrepancy")
    result = {}
    for role, v in velocity.items():
        diff = v - v[0]
        # Keep unlabelled rows explicitly unknown; only the 12 + 8 supplied
        # labels are used for the readout-corrected terminal model.
        x = torch.full((256, *v.shape[1:]), float("nan"), dtype=torch.float32)
        x[ids] = diff.float()
        fit = fit_terminal(
            options,
            [ids[j] for j in panel["fit"]],
            [ids[j] for j in panel["test"]],
            panel["all_readers"],
            x,
            v[0] - teacher[role],
            return_delta=False,
        )
        if not all(torch.isfinite(t["sse"]).all() for name, t in fit.items() if name != "actual"):
            raise RuntimeError("incomplete menu prediction")
        result[role] = {
            k: t["sse"] / teacher[role].double().square().sum() for k, t in fit.items() if k != "actual"
        }
    return {k: int((result["audio"][k] + result["video"][k]).argmin()) for k in result["audio"]}


def evaluate(data, adjoint):
    scores = {}
    for mode in ("repair", "preserve"):
        panel = data[mode]
        validate_panel(panel, mode)
        scores[mode] = {}
        for suffix in ("dense", "m5"):
            v = signed(panel, suffix)
            teacher = data["dense_teacher"] if mode == "repair" else {r: x[0] for r, x in v.items()}
            use_adj = adjoint if mode == "repair" and suffix == "dense" else None
            stats = analyze(
                panel["actions"],
                panel["fit"],
                panel["test"],
                panel["reader"],
                v,
                teacher,
                panel["local"],
                mode=mode,
                adjoint=use_adj,
            )
            if mode == "repair":
                stats["predicted_menu_indices"] = full_control(panel, v, teacher)
            else:
                for method in stats["methods"].values():
                    code = "".join(map(str, panel["actions"][method["index"]]))
                    method["saved_ms"] = data["timing"]["paired"][code]["saved_ms"]
            scores[mode][suffix] = stats
    return scores


def verify(args, layer):
    label = filename(args, layer)
    source = args.records / (label + ".pt")
    result = torch.load(source, map_location="cpu", weights_only=True)
    if result["source_sha"] != cli.digest_file(input_path(args, layer)):
        raise ValueError("changed layer input")
    if (result["case"], result["seed"], result["layer"]) != (args.case, args.seed, layer):
        raise ValueError("unmatched run")
    dest = args.output / (label + ".json")
    keys = (
        "case",
        "seed",
        "step",
        "layer",
        "route_sha",
        "source_sha",
        "gpu",
        "torch",
        "budget",
        "timing",
        "peak_gb",
        "m5_suffix_s",
        "dense_suffix_s",
    )
    summary = {k: result[k] for k in keys}
    summary["digest"] = cli.digest_file(source)
    summary["local_s"] = {k: result[k]["local_s"] for k in ("repair", "preserve")}
    panel = result["repair"]
    validate_panel(panel, "repair")
    adjoint = None
    if not args.forward_only:
        with torch.inference_mode():
            w, _, root, _, route_sha = load_inputs(args, layer)
            if route_sha != result["route_sha"] or not torch.equal(w.identity.cpu(), panel["reader"][0]):
                raise ValueError("input or route drift between jobs")
            targets, _ = targets_of(w)
            expected = {r: x["base"].cuda() for r, x in panel["dense"].items()}
            error = {r: v - result["dense_teacher"][r].cuda() for r, v in expected.items()}
            adjoint = terminal_adjoint.evaluate(
                root, layer, w, targets, panel["actor_deltas"], error, expected=expected
            )
        cli.write_json(args.output / (label + ".adj.json"), adjoint)
        print(label, "VJP", adjoint["elapsed_s"], flush=True)
    summary["scores"] = evaluate(result, adjoint)
    summary["adjoint"] = adjoint
    cli.write_json(dest, summary)
    print(label, "checks completed", flush=True)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--forward-only", action="store_true")
    args = p.parse_args()
    for layer in args.layers:
        verify(args, layer)
