"""Validate private H3 terminal checks and aggregate over sources only."""

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import median

from .terminal_protocol import plan

ROLES = ("audio", "video")
MODES = ("repair", "preserve")
SUFFIXES = ("dense", "m5")
LIMITS = {"tight": [0.02, 0.01], "middle": [0.04, 0.02], "wide": [0.06, 0.03]}


def require(test, message):
    if not test:
        raise ValueError(message)


def span(values):
    x = list(values)
    return [min(x), max(x)]


def mid(values):
    vals = [x for x in values if x is not None]
    return median(vals) if vals else None


def read(folder, case, seed, layer):
    row = json.loads((folder / f"{case}-{seed}-{layer}.json").read_bytes())
    json.dumps(row, allow_nan=False)
    require(
        (row["seed"], row["layer"], row["case"], row["step"]) == (seed, layer, case, 5),
        "bad window",
    )
    require(
        row["adjoint"]["expected_exact"]
        and row["adjoint"]["dense_blocks"] == 48 - layer,
        "invalid VJP basis",
    )
    require(len(row["budget"]["groups"]) == 4, "wrong budget groups")
    b = row["budget"]
    require(
        sum(g["saved_tiles"] for g in b["groups"]) == b["saved"]["tiles"],
        "group budget",
    )
    for key in ("tiles", "pairs"):
        require(
            0 < b["saved"][key] == b["base"][key] - b["remaining"][key],
            "budget mismatch",
        )
        require(
            b["fraction"][key] == b["saved"][key] / b["base"][key], "fraction mismatch"
        )
    t = row["timing"]
    require(len(t["ms"]["m5"]) == 12, "missing M5 timing")
    actions, _, tests = plan("preserve")
    for i in tests:
        label = "".join(map(str, actions[i]))
        paired_ms = median(
            x - y for x, y in zip(t["ms"]["m5"], t["ms"][label], strict=True)
        )
        item = t["paired"][label]
        require(item["saved_ms"] == paired_ms, "incorrect paired median")
        require(
            item["after_menu_ms"]["22"] == 22 * paired_ms - b["menu_ms"],
            "incorrect amortization",
        )
    for mode in MODES:
        actions, fit, test = plan(mode)
        for suffix in SUFFIXES:
            stats = row["scores"][mode][suffix]
            require(
                (stats["n_single"], stats["n_fit"], stats["n_test"])
                == (12, len(fit), len(test)),
                "incorrect action counts",
            )
            for k, m in stats["methods"].items():
                require(
                    m["index"] in test and 0 <= m["range_regret"] <= 1,
                    "illegal selection",
                )
                if mode == "preserve":
                    label = "".join(map(str, actions[m["index"]]))
                    require(
                        len(row["timing"]["ms"][label]) == 12
                        and row["timing"]["paired"][label]["saved_ms"] == m["saved_ms"],
                        "unpaired deletion cost",
                    )
                else:
                    require(m["role_guarded"]["index"] in [0, *test], "bad fallback")
            require(stats["methods"]["oracle"]["optimal"], "bad optimum")
            if mode == "preserve":
                require(
                    stats["methods"]["mass"]["index"] == test[0]
                    and actions[test[0]] == (1, 1, 1, 1),
                    "unmatched cost control",
                )
                require(
                    set(stats["budgets"]) == {"tight", "middle", "wide"},
                    "missing tolerance checks",
                )
            elif suffix == "dense":
                require(stats["adjoint_singles"] is not None, "missing adjoint")
                for result in stats["adjoint_singles"].values():
                    counts = [result["sign_" + k] for k in ("agree", "opposed", "ties")]
                    require(sum(counts) == 12, "missing finite difference")
    return row


def method_summary(results, mode):
    out = dict(
        rho=mid(x["rho"] for x in results),
        regret=mid(x["range_regret"] for x in results),
        rank=mid(x["rank"] for x in results),
        optimal=sum(x["optimal"] for x in results),
        both=sum(x["both"] for x in results),
        role_gain={r: mid(x["gain_rel"][r] for x in results) for r in (*ROLES, "mean")},
        role_wins={r: sum(x["gain"][r] > 0 for x in results) for r in ROLES},
        role_l2={r: mid(sqrt(x["loss"][r]) for x in results) for r in ROLES},
    )
    if results[0]["vector_rel_l2"]:
        out["relative_vector_error"] = {
            r: mid(x["vector_rel_l2"][r] for x in results) for r in ROLES
        }
    if mode == "repair":
        for gate in ("guarded", "role_guarded"):
            out[gate] = dict(
                chosen=sum(x[gate]["index"] != 0 for x in results),
                both=sum(x[gate]["both"] for x in results),
                regret=mid(x[gate]["range_regret"] for x in results),
            )
    else:
        out["saved_ms"] = span(x["saved_ms"] for x in results)
        out["faster"] = sum(x["saved_ms"] > 0 for x in results)
    return out


def paired(rows, method, baseline):
    differences = [
        x["methods"][baseline]["range_regret"] - x["methods"][method]["range_regret"]
        for x in rows
    ]
    return dict(
        better=sum(x > 0 for x in differences),
        worse=sum(x < 0 for x in differences),
        ties=sum(x == 0 for x in differences),
        median_regret_reduction=mid(differences),
        median_loss_reduction={
            r: mid(_loss_reduction(row["methods"], method, baseline, r) for row in rows)
            for r in (*ROLES, "mean")
        },
    )


def _loss_reduction(methods, method, baseline, role):
    ref = methods[baseline]["loss"][role]
    return 1 - methods[method]["loss"][role] / ref if ref else None


def vector_diagnostic(panels, role):
    # With any nonzero held response, always predicting zero displacement
    # gives relative error exactly one. This control has no ranking.
    errors = [
        {k: p["methods"][k]["vector_rel_l2"][role] for k in ("add", "action", "reader")}
        for p in panels
    ]
    valid = [x for x in errors if all(v is not None for v in x.values())]
    return dict(
        measured=len(valid),
        reader_span=span(x["reader"] for x in valid) if valid else None,
        below_zero_prediction=sum(x["reader"] < 1 for x in valid),
        below_both_models=sum(x["reader"] < min(x["add"], x["action"]) for x in valid),
    )


def panel_summary(records, mode, suffix):
    panels = [r["scores"][mode][suffix] for r in records]
    names = panels[0]["methods"]
    out = dict(
        joint_tests=16 * len(panels),
        true_both=sum(x["true_both_count"] for x in panels),
        vector_diagnostic={r: vector_diagnostic(panels, r) for r in ROLES},
        methods={
            k: method_summary([x["methods"][k] for x in panels], mode) for k in names
        },
        paired={
            k + "_vs_" + base: paired(panels, k, base)
            for k, base in (
                ("reader", "add"),
                ("reader", "action"),
                ("reader", "local"),
                ("net_reader", "net_add"),
                ("net_reader", "net_action"),
                ("net_reader", "reader"),
            )
        },
    )
    for model, controls in (
        ("reader", ("add", "action")),
        ("net_reader", ("net_add", "net_action")),
    ):
        out[model + "_vs_both"] = {
            side: sum(
                all(
                    sign
                    * (
                        p["methods"][k]["range_regret"]
                        - p["methods"][model]["range_regret"]
                    )
                    > 0
                    for k in controls
                )
                for p in panels
            )
            for side, sign in (("better", 1), ("worse", -1))
        }
    if mode == "preserve":
        for k in (
            "reader",
            "add",
            "action",
            "local",
            "net_reader",
            "net_add",
            "net_action",
        ):
            out["paired"][k + "_vs_mass"] = paired(panels, k, "mass")
            out["methods"][k]["net_22_ms"] = span(
                22 * x["scores"][mode][suffix]["methods"][k]["saved_ms"]
                - x["budget"]["menu_ms"]
                for x in records
            )
        out["constraints"] = {}
        out["mass_within"] = {}
        for name in panels[0]["budgets"]:
            out["mass_within"][name] = sum(
                all(
                    p["methods"]["mass"]["loss"][r] <= eps**2
                    for r, eps in zip(ROLES, LIMITS[name], strict=True)
                )
                for p in panels
            )
            gates = [x["budgets"][name] for x in panels]
            out["constraints"][name] = {}
            for k in gates[0]:
                out["constraints"][name][k] = dict(
                    chosen=sum(x[k]["selected"] for x in gates),
                    within=sum(x[k]["selected"] and x[k]["valid"] for x in gates),
                    violations=sum(not x[k]["valid"] for x in gates),
                )
    if mode == "repair" and suffix == "dense":
        adj = [x["adjoint_singles"] for x in panels]
        out["single_adjoint"] = {
            r: dict(
                rho=mid(x[r]["rho"] for x in adj),
                relative_error=mid(x[r]["rel_l2"] for x in adj),
                agree=sum(x[r]["sign_agree"] for x in adj),
                opposed=sum(x[r]["sign_opposed"] for x in adj),
                ties=sum(x[r]["sign_ties"] for x in adj),
            )
            for r in (*ROLES, "mean")
        }
    return out


def group(records):
    b = [x["budget"] for x in records]
    directions = [x["adjoint"] for x in records]
    timing = [x["timing"] for x in records]
    out = dict(
        windows=len(records),
        layers=sorted(set(r["layer"] for r in records)),
        saved_tiles=span(x["saved"]["tiles"] for x in b),
        fraction={k: span(x["fraction"][k] for x in b) for k in ("tiles", "pairs")},
        construct_ms=span(x["menu_ms"] for x in b),
        m5_attention_ms=span(x["median_ms"]["m5"] for x in timing),
        mass_22_net_of_menu_ms=span(
            x["paired"]["1111"]["after_menu_ms"]["22"] for x in timing
        ),
        peak_gb=span(x["peak_gb"] for x in records),
        local_panel_s={k: span(x["local_s"][k] for x in records) for k in MODES},
        suffix_s={k: span(x[k + "_suffix_s"] for x in records) for k in SUFFIXES},
        adjoint_s=span(x["elapsed_s"] for x in directions),
        adjoint_peak_gb=span(x["peak_allocated_bytes"] / 1e9 for x in directions),
        adjoint_extra_gb=span(x["peak_extra_bytes"] / 1e9 for x in directions),
        recompute_max_l2=max(x["dense_recompute_max_rel_l2"] for x in directions),
        recompute_changed=sum(x["dense_recompute_changed"] for x in directions),
    )
    for mode in MODES:
        out[mode] = {s: panel_summary(records, mode, s) for s in SUFFIXES}
        out[mode]["same_decision"] = {
            k: sum(
                x["scores"][mode]["dense"]["methods"][k]["index"]
                == x["scores"][mode]["m5"]["methods"][k]["index"]
                for x in records
            )
            for k in out[mode]["m5"]["methods"]
        }
    return out


def effect_sizes(rows, mode):
    """Descriptive pooling only. The two sources contribute three windows each."""
    panels = [x["scores"][mode]["m5"] for x in rows]
    out = dict(
        windows=len(rows),
        windows_with_both=sum(p["true_both_count"] > 0 for p in panels),
        joint_tests=sum(p["n_test"] for p in panels),
        joint_both=sum(p["true_both_count"] for p in panels),
        reference="zero" if mode == "repair" else "mass",
        methods={},
    )
    for key in panels[0]["methods"]:
        results = [p["methods"][key] for p in panels]
        summary = method_summary(results, mode)
        summary["pooled_loss_reduction"] = {
            r: 1 - sum(x["loss"][r] for x in results) / denom if denom else None
            for r in (*ROLES, "mean")
            for denom in [sum(p["reference_loss"][r] for p in panels)]
        }
        if mode == "preserve":
            summary["median_saved_ms"] = mid(x["saved_ms"] for x in results)
            after = [
                22 * x["saved_ms"] - row["budget"]["menu_ms"]
                for x, row in zip(results, rows, strict=True)
            ]
            summary["after_menu_22_ms"] = dict(median=mid(after), span=span(after))
        out["methods"][key] = summary
    out["reference_l2"] = {
        r: mid(sqrt(p["reference_loss"][r]) for p in panels) for r in ROLES
    }
    if mode == "preserve":
        out["gate"] = {}
        for name in LIMITS:
            decisions = [p["budgets"][name]["reader"] for p in panels]
            out["gate"][name] = dict(
                chosen=sum(x["selected"] for x in decisions),
                violations=sum(not x["valid"] for x in decisions),
                # Ex-post accounting. No knowledge of actual violations at decision time.
                valid_tiles_saved=sum(
                    row["budget"]["saved"]["tiles"]
                    for row, x in zip(rows, decisions, strict=True)
                    if x["selected"] and x["valid"]
                ),
                total_tiles=sum(row["budget"]["base"]["tiles"] for row in rows),
            )
    return out


def aggregate(first, second):
    sets = [[], []]
    for case, folder in (("image_audio", first), ("dancer_audio", second)):
        a, b, c = [
            read(folder, case, seed, layer)
            for seed, layer in ((0, 24), (0, 36), (1, 36))
        ]
        require(
            a["route_sha"] == b["route_sha"] != c["route_sha"],
            "route identity mismatch",
        )
        require(
            len({r["source_sha"] for r in (a, b, c)}) == 3,
            "missing independent layer input",
        )
        sets[0].extend((a, b))
        sets[1].append(c)
    rows = sets[0] + sets[1]
    require(len({r["digest"] for r in rows}) == 6, "duplicate signed panel")
    require(len({(r["gpu"], r["torch"]) for r in rows}) == 1, "mixed runtime")
    return dict(
        schema=1,
        model="MiniMax-H3 Ref2VA",
        gpu=rows[0]["gpu"],
        torch=rows[0]["torch"],
        step=5,
        sources=2,
        per_menu=dict(singles=12, fit=8, test=16),
        limits_relative_l2_audio_video=LIMITS,
        contract="Original CSR for the first two layers. Native dense or frozen M5 afterward. Seed 0 uses archived M5 at 24/25/36/37, recaptured elsewhere.",
        scope="Seed 0 exploration at layers 24 and 36. New seed 1 on the same sources at layer 36. No rollout.",
        aggregation="Median over windows for ranks, losses and correlations. Ranges are min and max. Lower regret is better. Positive gains reduce loss.",
        original=group(sets[0]),
        fresh=group(sets[1]),
        descriptive_m5={mode: effect_sizes(rows, mode) for mode in MODES},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    print(json.dumps(aggregate(**vars(parser.parse_args())), indent=2, allow_nan=False))
