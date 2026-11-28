#!/usr/bin/env python3
"""Source-bound CFG readout algebra and CPU-only counterexamples.

The dimensions and guidance are the original40 contract. Small arrays below
are synthetic; nothing here measures Wan activations, quality or GPU latency.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("TASK_GEOMETRY_CERTIFICATES.json"))
    args = parser.parse_args()
    rng = np.random.default_rng(20261128)
    n = 12
    w = 3.5
    eye = np.eye(n)
    readout = np.concatenate([(1-w)*eye, w*eye], axis=1)
    metric = readout.T @ readout
    eigenvalues = np.linalg.eigvalsh(metric)
    eu, ec = rng.normal(size=(2,n))
    mean = (eu+ec)/2
    difference = ec-eu
    guided = (1-w)*eu+w*ec
    mean_difference_error = float(np.max(np.abs(guided-mean-(w-.5)*difference)))
    energy_direct = float(guided@guided)
    energy_expanded = float(mean@mean+(w-.5)**2*(difference@difference)+2*(w-.5)*(mean@difference))
    energy_error = abs(energy_direct-energy_expanded)
    terminal_null = np.concatenate([eu, (w-1)/w*eu])
    terminal_null_error = float(np.linalg.norm(readout@terminal_null))
    same_norm = float(np.linalg.norm(eu))
    common_gain = float(np.linalg.norm(readout@np.concatenate([eu,eu]))/same_norm)
    opposing_gain = float(np.linalg.norm(readout@np.concatenate([-eu,eu]))/same_norm)
    # Independent downstream branch Jacobians break the terminal shortcut.
    ju, jc = rng.normal(size=(2,n,n))
    hidden_readout = np.concatenate([(1-w)*ju,w*jc],axis=1)
    hidden_null_leak = float(np.linalg.norm(hidden_readout@terminal_null))
    # Two different requested guidance readouts require both branch directions.
    w2 = 2.0
    readout2 = np.concatenate([(1-w2)*eye,w2*eye],axis=1)
    fixed_w_rank = int(np.linalg.matrix_rank(readout))
    two_w_rank = int(np.linalg.matrix_rank(np.concatenate([readout,readout2],axis=0)))
    assert mean_difference_error < 1e-12
    assert energy_error < 1e-10
    assert terminal_null_error < 1e-12
    assert abs(common_gain-1)<1e-12 and abs(opposing_gain-6)<1e-12
    assert hidden_null_leak > 1
    assert fixed_w_rank == n and two_w_rank == 2*n
    result = {
        "status":"PASS_CPU_MATHEMATICAL_CERTIFICATES",
        "new_GPU_jobs":0,
        "native40_source":"forty/CONTRACT_AND_COST.md",
        "guidance_scale":w,
        "axes":{"synthetic_output_dimension":n,"branch_order":["unconditional","conditional"]},
        "identities":{
            "mean_difference_maxabs":mean_difference_error,
            "energy_identity_abs_error":energy_error,
            "terminal_null_maxnorm":terminal_null_error,
            "common_error_gain":common_gain,
            "opposite_error_gain":opposing_gain,
            "metric_zero_eigenvalue_count":int(np.sum(np.abs(eigenvalues)<1e-10)),
            "metric_positive_eigenvalues":eigenvalues[n:].tolist(),
            "fixed_guidance_task_rank":fixed_w_rank,
            "two_distinct_guidance_task_rank":two_w_rank
        },
        "hidden_layer_counterexample":{
            "terminal_null_direction_leak_with_distinct_branch_Jacobians":hidden_null_leak,
            "scope":"Synthetic first-order example: final CFG nullspace cannot be assumed at an intermediate hidden-state cut."
        },
        "scope":"Exact real CFG algebra; CPU float64 numerical checks. No real-model quality, rank or timing evidence."
    }
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"output":str(args.out),"max_identity_error":max(mean_difference_error,energy_error,terminal_null_error)},ensure_ascii=False))


if __name__ == "__main__":
    main()
