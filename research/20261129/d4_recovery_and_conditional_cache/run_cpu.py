#!/usr/bin/env python3
"""Reproduce reported CPU calculations; never runs a model or GPU."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent


def run(relative, *args):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, str(ROOT / relative), *map(str, args)],
                            cwd=ROOT, env=env, text=True, capture_output=True)
    if result.returncode:
        print(result.stdout)
        print(result.stderr)
        raise SystemExit(result.returncode)
    print(f"PASS {relative}")


def main():
    run("statistics/recompute.py")
    run("runtime/recompute_runtime.py")
    run("methods/verify_two_source_recovery.py")
    run("statistics/review_two_source.py")
    run("recovery_strength/verify_joint_strength.py")
    run("runtime_extension/verify_codec_probe_contract.py")
    run("conditional_gauge/verify_gauge.py")
    with tempfile.TemporaryDirectory(prefix="ffnds_d4_cal_") as directory:
        root = Path(directory)
        for item in json.loads((ROOT / "CAL_READER_BUNDLE.json").read_text())["files"]:
            raw = base64.b64decode(item["base64"])
            assert hashlib.sha256(raw).hexdigest() == item["sha256"]
            target = root / item["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        run("construction/verify_conditional_innovation.py", "--cal-root", root)
    print("All checks are CPU calculations; no new model execution is represented.")


if __name__ == "__main__":
    main()
