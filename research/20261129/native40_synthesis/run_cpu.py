"""Recompute the published tables and synthetic mathematical certificates."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    scripts = ("evidence/recompute.py", "runtime/recompute_runtime.py",
               "math/verify_unified.py", "replay/verify_checkpoint_replay.py")
    for script in scripts:
        subprocess.run([sys.executable, str(root / script)], check=True, cwd=root)
    print("PASS: four CPU suites; no model calls; no real Wan trace replay")


if __name__ == "__main__":
    main()
