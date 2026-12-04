"""Recompute old real D4 scores and verify new synthetic algebra separately."""
from pathlib import Path
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    commands = [
        ["verify_continuous_joint_recovery.py"],
        ["verify_conditional_bounds.py"],
        ["independent_recompute.py", "../d4_recovery_and_conditional_cache/statistics/source",
         "--out", "REPRODUCIBLE_RECOMPUTATION.json"],
        ["endpoint_gram.py", "--selftest"],
        ["-m", "py_compile", "codec_gain_runtime.py"],
    ]
    records = []
    for args in commands:
        result = subprocess.run([sys.executable, *args], cwd=ROOT, env=env,
                                text=True, capture_output=True, check=True)
        records.append({"command": [sys.executable, *args], "status": "PASS"})
        if args[0] == "endpoint_gram.py":
            (ROOT / "GRAM_SELFTEST.json").write_text(result.stdout)
    record = {"status": "PASS", "checks": records,
              "new_wan_runs": 0, "new_gpu_runs": 0,
              "real_endpoint_gram": "NOT_COMPUTED_FINAL_LATENTS_NOT_IN_WORKSPACE",
              "torch_adapter": "SYNTAX_CHECK_ONLY_PYTORCH_UNAVAILABLE"}
    (ROOT / "CPU_ACCEPTANCE.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
