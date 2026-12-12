"""Recompute the two retained FFNDS rows from the private paired video table."""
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
    rows = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        arm = row["arm"]
        if arm not in ("dense", "wide8192", "J11"):
            continue
        key = row["source"], arm
        if key in rows:
            raise ValueError("Repeated source/arm")
        rows[key] = row
    sources = sorted(s for s, a in rows if a == "dense")
    if len(sources) != 50 or len(rows) != 150:
        raise ValueError("Expected 50 matched sources for all three arms")
    result = dict(table="v2/compact22/all_cells.csv", sha256=sha256(raw).hexdigest(),
                  model="Wan2.2-I2V-A14B", seed=42, sources=len(sources))
    for arm in ("wide8192", "J11"):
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
        result[arm] = {k: round(mean(column), 6) for k, column in zip(keys, zip(*metrics))}
        result[arm]["joint_pass"] = sum(row[-1] for row in metrics)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    actual = summarize(args.table)
    if actual != json.loads(Path(__file__).with_suffix(".json").read_bytes()):
        raise SystemExit("The source hash or aggregate statistics differ from the recorded results")
    print(json.dumps(actual, indent=2))
