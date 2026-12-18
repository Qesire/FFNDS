"""Check private experiments and emit only summary statistics."""

import argparse
from itertools import product
import json
from math import sqrt
from pathlib import Path
from statistics import median, pstdev

from .response_analysis import (
    ROLES,
    READERS,
    TEACHERS,
    TERMS,
    mean_loss,
    pilots,
    summarize,
    suffix_diagnostics,
)


def span(seq):
    values = list(seq)
    return [min(values), max(values)]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(folder):
    records = []
    for case, layer in product(("image_audio", "dancer_audio"), (24, 36)):
        item = json.loads((folder / f"{case}-s5-l{layer}.json").read_bytes())
        require((item["case"], item["layer"], item["step"]) == (case, layer, 5), "window mismatch")
        json.dumps(item, allow_nan=False)
        records.append(item)
    return records


def measure(seq):
    xs = list(seq)
    return dict(span=span(xs), median=median(xs))


def panel(records):
    out = {}
    for name in (*TEACHERS, "motion", *TERMS):
        views = [x["panel"]["readers"][name] for x in records]
        by = {}
        for s in READERS:
            test = [v[s]["unseen"] for v in views]
            by[s] = dict(
                held_joint_rho=measure(x["rho_joint"] for x in test),
                improves_both=sum(all(v[s]["unseen_" + r]["gain"] > 0 for r in ROLES) for v in views),
                audit_rho=span(v[s]["audit"]["rho_joint"] for v in views),
                full_rho=span(v[s]["full"]["rho_joint"] for v in views),
                held_rank=span(x["rank"] for x in test),
                held_range_regret=measure(x["range_regret"] for x in test),
            )
        by["design_beats_uniform"] = sum(
            v["design"]["unseen"]["rho_joint"] > v["uniform"]["unseen"]["rho_joint"] for v in views
        )
        out[name] = by
    return out


def cancellation(records, teacher):
    """Post-hoc spread of the signed sum relative to its two component spreads."""
    ratios, potential = [], []
    for x in records:
        held = [i for i in range(1, 256) if i not in x["pilot"]]
        loss = mean_loss(x["scores"][teacher]["full"])
        linear = mean_loss(x["scores"][teacher + "_alignment"]["full"])
        # The constant L(0) drops out of all three standard deviations.
        den = pstdev(linear[i] for i in held) + pstdev(loss[i] - linear[i] for i in held)
        ratios.append(pstdev(loss[i] for i in held) / den)
        potential.append((loss[0] - min(loss)) / loss[0])
    return dict(relative_spread=span(ratios), optimal_gain_rel=span(potential))


def direction_counts(records):
    counts = dict(nonzero=0, hidden_both=0, velocity_both=0, all_four=0, windows_with_velocity_both=0)
    for x in records:
        unique = {
            i: x["diagnostics"]["selected"][name]
            for name, i in x["panel"]["selections"].items()
            if i != 0
        }
        wins = 0
        for row in unique.values():
            hidden = all(row[r]["dense_gain"] > 0 for r in ROLES)
            velocity = all(row[r]["velocity_gain"] > 0 for r in ROLES)
            counts["nonzero"] += 1
            counts["hidden_both"] += hidden
            counts["velocity_both"] += velocity
            counts["all_four"] += hidden and velocity
            wins += velocity
        counts["windows_with_velocity_both"] += wins > 0
    return counts


def teacher_summary(records):
    comparison = {}
    for s in (*READERS, "full"):
        views = [x["panel"]["teachers"][s] for x in records]
        comparison[s] = dict(
            all_ctrl_rho=span(v["all_vs_ctrl"]["rho"] for v in views),
            opposite_sign=sum(v["opposite_gain"] for v in views),
            same_choice=sum(v["same_winner"] for v in views),
            rho_dense={k: span(v["vs_dense"][k]["rho"] for v in views) for k in ("all", "ctrl", "m5")},
        )
    diagnostics = [x["diagnostics"] for x in records]
    decisions = {}
    for key in (t + "_" + s for t in ("all", "ctrl", "dense") for s in (*READERS, "full")):
        rows = [x["selected"][key] for x in diagnostics]
        decisions[key] = dict(
            velocity_both=sum(all(row[r]["velocity_gain"] > 0 for r in ROLES) for row in rows),
            dense_hidden_both=sum(all(row[r]["dense_gain"] > 0 for r in ROLES) for row in rows),
            velocity_wins={r: sum(row[r]["velocity_gain"] > 0 for row in rows) for r in ROLES},
            velocity_gain_rel={r: span(row[r]["velocity_gain_rel"] for row in rows) for r in ROLES},
        )
    rank = {}
    for name in TEACHERS:
        rank[name] = {}
        for role in ROLES:
            xs = [d["ranking"][role][name] for d in diagnostics]
            rank[name][role] = dict(
                rho=span(x["rho"] for x in xs),
                same_direction=sum(x["agreement"] for x in xs),
                opposed=sum(x["opposed"] for x in xs),
            )
    return dict(
        historical_scores=sum(x["historical_exact"] for x in records),
        decomposition={k: cancellation(records, k) for k in ("all", "ctrl", "dense")},
        suffix_counts=direction_counts(records),
        cases=sum(d["unique_including_base"] for d in diagnostics),
        pilots=14,
        joint_holdout=241,
        actions=256,
        repeat_relative_sse=0,
        max_gain_residual=max(max(row[2:]) for x in records for row in x["teacher_residuals"]),
        teacher=comparison,
        readers=panel(records),
        design={
            r: {
                key: span(x["design"][r][key] for x in records)
                for key in (
                    "pool_size",
                    "unseen",
                    "total",
                    "relative_gram_error",
                    "uniform_relative_gram_error",
                    "effective_readers",
                    "visibility_rmse",
                    "uniform_visibility_rmse",
                )
            }
            for r in ROLES
        },
        selected=decisions,
        suffix_rank=rank,
    )


def background(records):
    out = {}
    for arm in ("original", "background"):
        results = [x[arm] for x in records]
        out[arm] = dict(
            optimal=sum(x["optimal"] for x in results),
            evaluated=sum(x["exact"]["visited"] for x in results),
            checked_scores=sum(x["exact"]["all_losses"] for x in results),
            checked_heads=sum(x["exact"]["all_heads"] for x in results),
            replay_fraction=span(
                x["panel_edges"]["resumed"] / x["panel_edges"]["full"] for x in results
            ),
            audit_both=sum(
                all(x["final"]["audit_" + r] < x["identity_scores"]["audit_" + r] for r in ROLES)
                for x in results
            ),
            search_regret=span(
                (x["final"]["train"] - x["exhaustive_min"]) / x["identity_scores"]["train"]
                for x in results
            ),
        )
    times = [x["median_ms"] for x in records]
    out["median_ms"] = {a: {k: span(t[a][k] for t in times) for k in times[0][a]} for a in times[0]}
    out["speedup"] = {
        k: span(t["original"][k] / t["background"][k] for t in times)
        for k in ("panel_attention_ms", "incremental_ms")
    }
    out["changed_choice"] = sum(
        x["original"]["pair"]["index"] != x["background"]["pair"]["index"] for x in records
    )
    for which in ("new_vs_original", "fixed_teacher_vs_original"):
        out[which] = dict(
            spearman=span(x[which]["spearman"] for x in records),
            inversion_fraction=span(x[which]["all_pairs"]["inversion_fraction"] for x in records),
            regret_under_old_contract=span(x[which]["regret_rel"] for x in records),
        )
    out["readout_rel_l2"] = span(x["drift"]["readout"]["rel_l2"] for x in records)
    return out


def support(records):
    out = dict(
        old_max_tiles=span(x["old_drop_max_saved"]["tiles"] for x in records),
        warm_menu_ms=span(median(x["menu_warm_ms"]) for x in records),
        base_ms=span(x["attention"]["median_ms"]["m5"] for x in records),
    )
    for q in ("q1", "q2", "q4"):
        arms = [x["actions"][q] for x in records]
        paired = [x["attention"]["paired"][q] for x in records]
        out[q] = dict(
            tiles=span(x["saved"]["tiles"] for x in arms),
            tile_fraction=span(x["fraction"]["tiles"] for x in arms),
            pair_fraction=span(x["fraction"]["pairs"] for x in arms),
            faster_pairs=sum(x["faster_pairs"] for x in paired),
            saved_ms=span(x["saved_ms"] for x in paired),
            mad_ms=span(x["mad_ms"] for x in paired),
            break_even_ms={n: span(p["break_even_ms"][n] for p in paired) for n in ("22", "23")},
            after_menu_22_ms=span(p["after_menu_ms"]["22"] for p in paired),
            role_l2={r: span(x["vs_m5"][r]["relative_l2"] for x in arms) for r in ROLES},
            improved_condition={
                r: sum(
                    x["actions"][q]["vs_dense_condition"][r]["relative_sse"]
                    < x["m5_vs_dense_condition"][r]["relative_sse"]
                    for x in records
                )
                for r in ROLES
            },
        )
    return out


def transfer(records):
    refs = [x["suffix"]["relative_sse"] for x in records]
    out = {}
    for key, ref in (
        ("dense_csr", "dense"),
        ("base", "dense"),
        ("bg_base", "base"),
        ("old", "base"),
        ("bg_old", "base"),
        ("new", "base"),
        ("bg_new", "base"),
        ("m5", "dense"),
        ("q1", "m5"),
        ("q2", "m5"),
        ("q4", "m5"),
    ):
        out[key] = dict(
            relative_to=ref,
            velocity_l2={r: span(sqrt(x[ref][key][r]) for x in refs) for r in ROLES},
        )
        if ref != "dense":
            out[key]["dense_gain_rel"] = {
                r: span(1 - x["dense"][key][r] / x["dense"][ref][r] for x in refs) for r in ROLES
            }
            out[key]["wins_both"] = sum(
                all(x["dense"][key][r] < x["dense"][ref][r] for r in ROLES) for x in refs
            )
    out["bg_new_vs_bg_base"] = dict(
        both=sum(all(x["dense"]["bg_new"][r] < x["dense"]["bg_base"][r] for r in ROLES) for x in refs),
        relative_gain={
            r: span(1 - x["dense"]["bg_new"][r] / x["dense"]["bg_base"][r] for x in refs) for r in ROLES
        },
    )
    return out


def validate(a, b, c, d):
    for key in ("device", "torch", "cuda", "oracle_sha256", "layer", "case", "step"):
        require(len({x[key] for x in (a, b, c, d)}) == 1, "unpaired " + key)
    require(a["receipt_sha256"] == c["receipt_sha256"] == d["receipt_sha256"], "receipt mismatch")
    require(a["pilot"] == pilots(list(product(range(4), repeat=4))), "pilot drift")
    require(a["historical_exact"] == 2304 and b["original_oracle_equal"], "legacy control failed")
    for scopes in a["scores"].values():
        for roles in scopes.values():
            require(len(mean_loss(roles)) == 256, "incomplete panel")
    require(summarize(a["scores"], a["pilot"]) == a["panel"], "panel metrics differ")
    require(
        suffix_diagnostics(a["scores"], a["panel"]["selections"], a["suffix"]) == a["diagnostics"],
        "suffix summary differs",
    )
    require(not any(a["suffix"]["relative_sse"]["base"]["repeat"].values()), "repeat differs")
    for x in (a, d):
        require(x["suffix"]["blocks"] == 48 - a["layer"], "incomplete suffix")
        for role, width in zip(ROLES, (32, 96), strict=True):
            require(
                x["suffix"]["dimensions"][role] == [c["role_tokens"][role], width], "missing target rows"
            )
    for ref in ("dense", "base", "m5"):
        for key in ("base", "m5", "dense"):
            require(
                a["suffix"]["relative_sse"][ref][key] == d["suffix"]["relative_sse"][ref][key],
                "unmatched reference velocity",
            )
        old = d["controls"]["old"]["index"]
        label = "base" if not old else str(old)
        require(
            old == a["panel"]["selections"]["all_original"]
            and d["suffix"]["relative_sse"][ref]["old"] == a["suffix"]["relative_sse"][ref][label],
            "original selection or its velocity changed across replays",
        )
    for k, arm in (("old", "original"), ("new", "background")):
        exact = b[arm]["exact"]
        require(
            exact["all_losses"] == 2304
            and exact["full_winner"]
            and exact["native_actors"]
            and exact["native_teacher"],
            "reader contract mismatch",
        )
        require(
            b[arm]["pair"]["index"] == d["controls"][k]["index"]
            and b[arm]["final"] == d["controls"][k]["final"],
            "route changed in suffix replay",
        )
    require(c["target_and_protected_queries_equal"] and c["q2_composed_exactly"], "composition failed")
    for q in ("q1", "q2", "q4"):
        require(c["actions"][q]["remaining"] == d["budgets"][q], "group budget changed")
        require(len(c["attention"]["ms"][q]) == 12, "missing timing pairs")


def full_panel(records, prior):
    for y, b in zip(records, prior, strict=True):
        exact, lazy = y["exhaustive"], y["lazy"]
        require(
            y["oracle_sha256"] == b["oracle_sha256"]
            and y["device"] == b["device"]
            and y["torch"] == b["torch"]
            and y["cuda"] == b["cuda"]
            and y["native_all_columns_equal"]
            and y["both_winners_rechecked"]
            and exact["native_equal_values"] == 2304
            and exact["optimal"]
            and exact["gpu_batches"] == [255]
            and exact["tail_buckets"] == [12288]
            and lazy["final"] == b["background"]["final"]
            and lazy["visited"] == b["background"]["visited"]
            and y["native_min"] == b["background"]["exhaustive_min"],
            "mismatched exhaustive control",
        )
    times = [y["median_ms"] for y in records]
    arms = ("lazy", "exhaustive")
    return dict(
        optimal={arm: sum(y[arm]["optimal"] for y in records) for arm in arms},
        checked_scores=sum(y["exhaustive"]["native_equal_values"] for y in records),
        strictly_better_time_pairs=sum(
            j["incremental_ms"] < i["incremental_ms"]
            for y in records
            for i, j in zip(y["samples"]["lazy"], y["samples"]["exhaustive"], strict=True)
        ),
        audit_both={
            arm: sum(
                all(y[arm]["final"]["audit_" + r] < y["identity_scores"]["audit_" + r] for r in ROLES)
                for y in records
            )
            for arm in arms
        },
        median_ms={
            arm: {k: span(t[arm][k] for t in times) for k in ("incremental_ms", "search_ms")}
            for arm in arms
        },
        speedup={
            k: span(t["lazy"][k] / t["exhaustive"][k] for t in times)
            for k in ("incremental_ms", "search_ms")
        },
    )


def aggregate(teacher, order, groups, suffix, full):
    a, b, c, d = map(load, (teacher, order, groups, suffix))
    for window in zip(a, b, c, d, strict=True):
        validate(*window)
    return dict(
        schema=1,
        windows=4,
        sources=2,
        seed=0,
        step=5,
        layers=[24, 36],
        device=a[0]["device"],
        torch=a[0]["torch"],
        cuda=a[0]["cuda"],
        scope="Frozen step-5 inputs. Two sources, two nested layers. No generation or deployment.",
        ranges="Min and max across windows. Compute paired ratios within each window first.",
        p1a=teacher_summary(a),
        p1b=background(b),
        p1b_exhaustive=full_panel(load(full), b),
        p1c=support(c),
        transfer=transfer(d),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("teacher", "order", "groups", "suffix", "full"):
        ap.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(aggregate(**vars(ap.parse_args())), allow_nan=False, indent=2))
