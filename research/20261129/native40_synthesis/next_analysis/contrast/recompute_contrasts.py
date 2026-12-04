"""Separate smaller increments from better residual alignment on fixed windows.

This is an exact accounting identity for teacher-normalized SQUARED errors.
It is not a causal ablation or the original gate, which averages relative L2.
The skip inputs use FP32-cast predictor diagnostics; native inputs use the
published precast FP64 reference. No new model or scheduler calls are made.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SUITE = HERE.parents[1]
INPUTS = {
    "skip": ("PREREGISTERED_SKIP_SHADOW.json", "239e3527a6fcafad3418a9222bceb49123c7579c"),
    "native": ("NATIVE_CHECKPOINT_REPLAY.json", "9f4c80e34028f33b0c542dc24d96640efe5236bd"),
}
METHODS = ("hold", "vgen", "scalar", "ms_r2")


def source_mean(rows, key):
    """Equal owners within each source, then equal source clusters."""
    sources = sorted({r["source"] for r in rows})
    values = []
    for source in sources:
        source_rows = [r for r in rows if r["source"] == source]
        owners = sorted({r["history_owner"] for r in source_rows})
        values.append(mean(mean(r[key] for r in source_rows if r["history_owner"] == owner)
                           for owner in owners))
    return mean(values)


def summarize(rows):
    norm = source_mean(rows, "increment_energy_reduction")
    alignment = source_mean(rows, "alignment_improvement")
    benefit = source_mean(rows, "squared_error_reduction")
    return {
        "windows": len(rows),
        "increment_energy_reduction": norm,
        "alignment_improvement": alignment,
        "squared_error_reduction": benefit,
        "energy_term_fraction_of_net_reduction": norm / benefit if benefit != 0 else None,
        "ms_has_smaller_increment_windows": sum(r["increment_energy_reduction"] > 1e-12 for r in rows),
        "ms_has_better_alignment_windows": sum(r["alignment_improvement"] > 1e-12 for r in rows),
        "ms_has_lower_error_windows": sum(r["squared_error_reduction"] > 1e-12 for r in rows),
        "max_abs_identity_residual": max(abs(r["identity_residual"]) for r in rows),
    }


def main():
    output = {
        "status": "RECOMPUTED_FROM_FIXED_WINDOW_SMALL_STATISTICS",
        "source_commit": "47ca3100edda7ca9a3636771e26618e20d94a113",
        "new_model_calls": 0,
        "statistical_unit": "source_cluster",
        "independent_source_clusters": 5,
        "formula": "E_control^2-E_ms^2 = (||d_control||^2-||d_ms||^2)/||teacher||^2 + 2<r,d_ms-d_control>/||teacher||^2",
        "notes": [
            "All terms use the same teacher denominator within each window.",
            "Each source averages its four history owners before averaging the five sources.",
            "The preregistered direction gate uses mean relative L2, not this squared-error identity.",
            "A positive alignment difference can mean less anti-alignment; it does not imply <r,d_ms> > 0.",
            "An energy fraction above one means the alignment term offsets part of the norm benefit.",
            "This decomposition accounts for observed vectors; it does not isolate the causal effect of an implementation component.",
        ],
        "datasets": {},
    }
    all_rows = []
    for dataset, (filename, expected) in INPUTS.items():
        data = (SUITE / "school_execution" / filename).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != expected:
            raise ValueError("Source Git blob changed: " + filename)
        windows = json.loads(data)["rows"]
        assert len(windows) == (60 if dataset == "skip" else 200)
        assert len({r["source"] for r in windows}) == 5
        assert len({r["history_owner"] for r in windows}) == 4
        results = {}
        for comparator in ("vgen", "scalar"):
            derived = []
            for r in windows:
                hold = r["predictors"]["hold"]
                norm_sq = r.get("teacher_norm_sq")
                if norm_sq is None:
                    norm_sq = hold["gain_diagnostic"]["hold_error_sq"] / hold["relative_l2"] ** 2
                assert norm_sq > 0
                ms = r["predictors"]["ms_r2"]
                control = r["predictors"][comparator]
                m, c = ms["gain_diagnostic"], control["gain_diagnostic"]
                assert m["decomposition_valid"] and c["decomposition_valid"]
                norm = (c["increment_sq"] - m["increment_sq"]) / norm_sq
                align = 2 * (m["residual_increment_inner_product"] - c["residual_increment_inner_product"]) / norm_sq
                direct = control["relative_l2"] ** 2 - ms["relative_l2"] ** 2
                residual = direct - (norm + align)
                assert abs(residual) < 1e-12, (dataset, r["source"], r["step"], residual)
                derived.append({
                    "dataset": dataset, "comparator": comparator,
                    **{k: r[k] for k in ("source", "history_owner", "step", "expert")},
                    "increment_energy_reduction": norm,
                    "alignment_improvement": align,
                    "squared_error_reduction": direct,
                    "identity_residual": residual,
                })
            results[comparator] = {"all": summarize(derived)}
            for group in ("source", "expert", "step"):
                results[comparator]["by_" + group] = {
                    str(value): summarize([r for r in derived if r[group] == value])
                    for value in sorted({r[group] for r in derived})
                }
            all_rows.extend(derived)
        output["datasets"][dataset] = {
            "input": filename, "git_blob_sha1": blob,
            "precision": "FP32 cast predictions" if dataset == "skip" else "precast FP64 predictions",
            "contrasts": results,
        }
    (HERE / "CONTRASTS.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    with (HERE / "window_contrasts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    print("PASS: 520 matched contrast identities; 5 source clusters; no model calls")


if __name__ == "__main__":
    main()
