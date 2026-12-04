"""Recompute uploaded Native40 evidence and the new mathematical certificates."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Also regenerate the SVG/PNG using matplotlib")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    scripts = ["evidence/recompute.py", "runtime/recompute_checks.py",
               "contrast/recompute_contrasts.py", "math/recompute_mechanism.py",
               "math/verify_solver_coordinate.py"]
    if args.plot:
        scripts.append("plot_windows.py")
    env = dict(os.environ)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    for script in scripts:
        result = subprocess.run([sys.executable, str(root / script)], cwd=root,
                                text=True, capture_output=True, env=env)
        if result.returncode:
            print(result.stdout)
            print(result.stderr, file=sys.stderr)
            raise SystemExit(result.returncode)
        print("PASS:", script, flush=True)
    print("PASS: uploaded real-window statistics and synthetic coordinate certificates; no new model calls")
    print("New solver-coordinate replay on school raw tensors remains unexecuted by this local command.")


if __name__ == "__main__":
    main()
