"""Check four paired replay outputs and export only aggregate measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def _span(items):
    xs = list(items)
    return [min(xs), max(xs)]


def _rank(stats):
    return dict(
        winners=sum(x["optimal"] for x in stats),
        identity_ratio=_span(x["identity_ratio"] for x in stats),
        spearman=_span(x["spearman"] for x in stats),
        inversion_fraction=_span(x["all_pairs"]["inversion_fraction"] for x in stats),
        median_noise_to_gap=_span(x["all_pairs"]["median_noise_to_gap"] for x in stats),
        regret_fraction=_span(x["regret_rel"] for x in stats),
        max_abs=max(x["max_abs"] for x in stats),
    )


def _search(records, key):
    ms = [r[key]["median_ms"] for r in records]
    return dict(
        median_ms={k: _span(d[k] for d in ms) for k in ms[0]},
        enumerated_over_lazy=_span(x["exhaustive"] / x["lazy"] for x in ms),
        plain_over_prefix=_span(x["lazy_plain"] / x["lazy"] for x in ms),
    )


def _guard(records, arm):
    arms = [r["arms"][arm] for r in records]
    committed = [x for x in arms if x["commit"]]
    if any(
        x["legacy_search"]
        or not x["same_reader_rows"]
        or x["result"]["readers_per_action"] != 16
        or len(x["warm_fit_s"]) != 4
        for x in arms
    ):
        raise ValueError("unexpected replacement configuration")
    if any(
        x["failed"]
        or any(
            x["verified"][k] > x["baseline"][k]
            for k in ("train_audio", "train_video", "confirm_audio", "confirm_video")
        )
        for x in committed
    ):
        raise ValueError("role gate violation")
    coverage = arms[0]["offline"]
    return dict(
        commits=len(committed),
        simultaneous_audit_pass=sum(
            all(x["verified"][k] <= x["baseline"][k] for k in ("audit_audio", "audit_video"))
            for x in committed
        ),
        accepted_swaps=sum(x["accepted_swaps"] for x in arms),
        accepted_drops=sum(x["accepted_drops"] for x in arms),
        pairs_saved=sum(x["budget"]["pairs"] - x["final_budget"]["pairs"] for x in arms),
        median_warm_fit_s=_span(median(x["warm_fit_s"]) for x in arms),
        visits=_span(x["result"]["pair"]["evaluations"] for x in arms),
        diagnostic_totals={k: sum(x["offline"][k] for x in arms) for k in coverage},
        windows_with_joint_audit_feasible=sum(x["offline"]["feasible_audit"] > 0 for x in arms),
        windows_with_cheaper_audit_feasible=sum(x["offline"]["cheaper_audit"] > 0 for x in arms),
    )


def summarize(isolation, exact, profile, replacement):
    folders = (isolation, exact, profile, replacement)
    names = sorted(p.name for p in folders[0].glob("*.json"))
    if len(names) != 4 or any(sorted(p.name for p in folder.glob("*.json")) != names for folder in folders):
        raise ValueError("expected four matching replay records in each directory")
    p0, p1, fast, m5 = data = [
        [json.loads((folder / name).read_bytes()) for name in names] for folder in folders
    ]
    if (
        len({x["case"] for x in p0}) != 2
        or len({(x["case"], x["layer"]) for x in p0}) != 4
        or {x["layer"] for x in p0} != {24, 36}
        or any(x["step"] != 5 for x in p0)
    ):
        raise ValueError("unexpected study windows")
    for index, rows in enumerate(zip(*data)):
        for field in ("case", "step", "layer", "device", "torch", "cuda", "oracle_sha256"):
            if len({r[field] for r in rows}) != 1:
                raise ValueError(f"unpaired {field} in window {index}")
        a, b, c, d = rows
        if (
            not all(a[k] for k in ("matched_reference", "matched_fp32", "matched_online", "matched_p2"))
            or not a["comparisons"]["deploy_csr_full"]["all_columns_equal"]
            or any(b["reader_diff"].values())
            or b["kv_diff"]
            or b["head_diff"]
            or not b["full_exact"]
            or any(c["shape_check"]["differences"].values())
            or any(c["kv_diff"].values())
            or not c["exact_all_columns"]
            or not d["legacy_reproduced"]
            or not d["next_mask_frozen"]
            or not b["full_for_bench"]
            or c["lazy_train"]["readers_per_action"] != 16
            or c["lazy"]["readers_per_action"] != 48
        ):
            raise ValueError("missing numerical bridge or M5 round trip")
        for trial in (b, c):
            if (
                not trial["all_visited_equal"]
                or not trial["direct_final_equal"]
                or not trial["optimal"]
                or trial["actions"] != 256
            ):
                raise ValueError("oracle or direct finalist check failed")
        for res in (b["lazy_full"], c["lazy"], c["lazy_train"]):
            if (
                res["pair"] != b["lazy_full"]["pair"]
                or res["pair"]["evaluations"] != sum(res["gpu_batches"])
                or len(set(res["visited"])) != len(res["visited"])
                or res["visited"] != b["lazy_full"]["visited"]
            ):
                raise ValueError("real batch count or trajectory mismatch")
    times = [r["bench"]["median_ms"] for r in p0]
    visits = [c["lazy_train"]["pair"]["evaluations"] for c in fast]
    result = dict(
        schema=1,
        windows=len(names),
        sources=2,
        steps=[5],
        layers=[24, 36],
        device=p0[0]["device"],
        torch=p0[0]["torch"],
        cuda=p0[0]["cuda"],
        ranges="minimum and maximum across paired windows. Timing ratios are within-window.",
        p0={k: _rank([r["comparisons"][k] for r in p0]) for k in p0[0]["comparisons"]},
        p1=dict(
            menu_total=sum(c["actions"] for c in fast),
            lazy_evaluations=sum(visits),
            evaluations_per_window=sorted(visits),
            winners=sum(c["optimal"] for c in fast),
            head_elements=sum(b["head_elements"] for b in p1),
            head_mismatches=0,
            full_shape_control=dict(
                median_ms={
                    k: _span(x["bench"]["median_ms"][k] for x in p1)
                    for k in ("lazy", "exhaustive", "no_prefix")
                }
            ),
            all_readers=_search(fast, "bench"),
            training_readers=_search(fast, "train_bench"),
            training_prefix_bytes=_span(c["train_checkpoint_bytes"] for c in fast),
            reader_tail_elements_per_width=sum(c["shape_check"]["elements"] for c in fast),
            verified_widths=sorted(map(int, fast[0]["shape_check"]["differences"])),
        ),
        p2=dict(
            median_ms={k: _span(r[k] for r in times) for k in times[0]},
            shared_over_batched=_span(r["shared"] / r["batched"] for r in times),
            native_kv_projection={
                k: _rank([r["actor_only"][k] for r in fast]) for k in fast[0]["actor_only"]
            },
        ),
        p3=dict(
            legacy_route_matches=sum(r["legacy_reproduced"] for r in m5),
            legacy_single_fit_s=_span(r["legacy_fit_s"] for r in m5),
            m5_attention_ms=_span(r["attention"]["median_ms"]["m5"] for r in m5),
            equal=_guard(m5, "equal"),
            drop=_guard(m5, "drop"),
        ),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("isolation", "exact", "profile", "replacement"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
