"""Recompute the two retained methods and their matched controls from the private table."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean


def summarize(path):
    raw = path.read_bytes()
    # Archive label -> public name. Only the BF16 joint control enters the interaction.
    arms = {"wide8192": "wide8192", "J11": "J11", "attention_only": "attention_only", "centered": "M00"}
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        arm = row["arm"]
        if arm != "dense" and arm not in arms:
            continue
        key = row["source"], arm
        if key in rows:
            raise ValueError("Repeated source/arm")
        rows[key] = row
    sources = sorted(s for s, a in rows if a == "dense")
    expected = {(s, a) for s in sources for a in ("dense", *arms)}
    if len(sources) != 50 or "" in sources or set(rows) != expected:
        raise ValueError("Expected the same 50 sources for all five arms")
    result = dict(table="v2/compact22/all_cells.csv", sha256=sha256(raw).hexdigest(),
                  model="Wan2.2-I2V-A14B", seed=42, sources=len(sources))
    for arm, name in arms.items():
        metrics = []
        for s in sources:
            r, d = rows[s, arm], rows[s, "dense"]
            curve, cos = float(r["profile_L1_pct"]), float(r["flow_cos"])
            da, di = (float(r[k]) - float(d[k]) for k in ("aesthetic_quality", "imaging_quality"))
            motion = float(r["motion_pct_dense"])
            if not all(map(math.isfinite, (curve, cos, motion, da, di))):
                raise ValueError("Nonfinite metric")
            passed = curve <= 20 and cos >= 0.8 and min(da, di) >= -0.5
            metrics.append((motion, curve, cos, da, di, passed))
        keys = ("motion_pct_dense", "curve_error_pct", "flow_cos", "aesthetic_delta", "imaging_delta")
        result[name] = {k: round(mean(column), 6) for k, column in zip(keys, zip(*metrics))}
        result[name]["joint_pass"] = sum(row[-1] for row in metrics)

    # Subtract on the same source before averaging or rounding.
    interaction = {"formula": "M00 - attention_only - wide8192 + dense"}
    for key in ("aesthetic", "imaging"):
        metric = key + "_quality"
        differences = (float(rows[s, "centered"][metric]) - float(rows[s, "attention_only"][metric])
                       - float(rows[s, "wide8192"][metric]) + float(rows[s, "dense"][metric])
                       for s in sources)
        interaction[key + "_delta"] = round(mean(differences), 6)
    result["interaction"] = interaction
    pairs = [(rows[s, "centered"], rows[s, "attention_only"]) for s in sources]
    result["M00_minus_attention_only"] = {
        "motion_lower": sum(float(m["motion_pct_dense"]) < float(a["motion_pct_dense"]) for m, a in pairs),
        "curve_error_higher": sum(float(m["profile_L1_pct"]) > float(a["profile_L1_pct"]) for m, a in pairs),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    actual = summarize(args.table)
    if actual != json.loads(Path(__file__).with_suffix(".json").read_bytes()):
        raise SystemExit("The source hash or aggregate statistics differ from the recorded results")
    print(json.dumps(actual, indent=2))
