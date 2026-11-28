#!/usr/bin/env python3
"""Recompute the four CPU certificates; preserve published result JSONs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--cal-assets',type=Path,default=root/'geometry'/'CAL_ASSETS.json')
    parser.add_argument('--receipt',type=Path)
    args=parser.parse_args()
    temporary=None
    if args.output_dir is None:
        temporary=tempfile.TemporaryDirectory(prefix='ffnds_topology_cpu_')
        output=Path(temporary.name)
    else:
        output=args.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env['OPENBLAS_NUM_THREADS']='1'
    env['OMP_NUM_THREADS']='1'
    tasks=[
        ('geometry','geometry/verify_geometry.py',['--cal-assets',str(args.cal_assets.resolve()),'--out',str(output/'geometry.json')]),
        ('forty','forty/compute_costs.py',['--output',str(output/'forty.json')]),
        ('temporal','temporal/verify_temporal_redesign.py',['--out',str(output/'temporal.json')]),
        ('task_geometry','verify_task_geometry.py',['--out',str(output/'task_geometry.json')]),
    ]
    rows=[]
    for name,script,params in tasks:
        completed=subprocess.run([sys.executable,str(root/script),*params],cwd=root,env=env,text=True,capture_output=True)
        if completed.returncode:
            raise RuntimeError(name+' failed:\n'+completed.stdout+completed.stderr)
        raw=(output/(name+'.json')).read_bytes()
        report=json.loads(raw)
        rows.append({'name':name,'script':script,'exit_code':0,'status':report['status'],'result_sha256':hashlib.sha256(raw).hexdigest()})
    g=json.loads((output/'geometry.json').read_text())
    f=json.loads((output/'forty.json').read_text())
    t=json.loads((output/'temporal.json').read_text())
    assert f['native40_schedule']['experts'].count('high')==15
    assert f['native40_schedule']['experts'].count('low')==25
    assert g['calibration']['rank']==31
    assert not t['real_model_execution']
    receipt={
        'status':'PASS_ALL_FOUR_CPU_CERTIFICATE_PROGRAMS',
        'new_model_forwards':0,'new_GPU_jobs':0,'latency_measurements':0,
        'cal_asset_bundle_sha256':hashlib.sha256(args.cal_assets.read_bytes()).hexdigest(),
        'programs':rows,
        'scope':'Source-bound dimensions and schedule, actual frozen CAL bytes, and explicitly synthetic mathematical identities. No quality or latency conclusions.',
    }
    if args.receipt:
        args.receipt.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))
    if temporary:
        temporary.cleanup()


if __name__=='__main__':
    main()
