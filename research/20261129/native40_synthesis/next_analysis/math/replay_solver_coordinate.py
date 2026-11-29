#!/usr/bin/env python3
"""Add m-hold and full-history-space diagnostics to already saved windows.

Read-only CPU replay. This never invokes Wan or updates a scheduler/history.
It requires the authenticated school traces and, for skipped windows, the
already acquired teacher safetensors. New generation is not performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'replay'))
sys.path.insert(0,str(ROOT/'math'))
import native_checkpoint_replay as replay
from response_geometry import multisecant_components
from solver_coordinate import score_coordinate_window

SKIP_RECEIPT_SHA256='374df266a9f5dad3b50b6233592d1332817d46f99ddbb293d52daaa927576bea'


def summarize(rows):
    sources=sorted({r['source'] for r in rows})
    per_source={}
    keys=('hold_relative_l2','m_hold_FP32_relative_l2','m_hold_FP64_relative_l2')
    for source in sources:
        own={owner:[r for r in rows if r['source']==source and r['history_owner']==owner]
             for owner in replay.FAMILIES}
        assert all(own.values()) and len({len(v) for v in own.values()})==1
        per_source[source]={k:float(np.mean([np.mean([r[k] for r in v]) for v in own.values()])) for k in keys}
    return {'sources':per_source,'mean_source_relative_l2':{
        k:float(np.mean([v[k] for v in per_source.values()])) for k in keys}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    locator=parser.add_mutually_exclusive_group(required=True)
    locator.add_argument('--stage',type=Path)
    locator.add_argument('--manifest',type=Path)
    parser.add_argument('--shadow',type=Path,help='Existing teacher root with family/source.safetensors')
    parser.add_argument('--windows',choices=('checkpoint','skip','both'),default='both')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.windows in ('skip','both') and args.shadow is None:
        parser.error('--shadow is required for existing skipped-step teachers')
    replay.verify_source_snapshot()
    frozen=ROOT/'evidence/source'
    generation=replay.read_json(frozen/'N40_GENERATION_VERIFIED.json')
    contract=replay.read_json(frozen/'NATIVE40_CONTRACT.json')
    schedule=replay.read_json(frozen/'SCHEDULES.json')['S18']
    sigmas=np.asarray(contract['solver_sigmas_FP32'],dtype=np.float32).astype(np.float64)
    times=np.asarray(contract['model_timesteps'],dtype=np.float64)/1000
    assert len(sigmas)==41 and np.all(sigmas[:40]>0) and sigmas[40]==0
    manifest=replay.read_json(args.manifest) if args.manifest else replay.make_manifest(args.stage,generation)
    root=args.manifest.resolve().parent if args.manifest else Path.cwd()
    records=replay.validate_manifest(manifest,generation,root)
    windows={}
    if args.windows in ('checkpoint','both'):
        windows['checkpoint']=replay.eligible_windows(schedule['native_steps'],contract['expert_schedule'])
    if args.windows in ('skip','both'):
        windows['skip']=[dict(step=s,expert=contract['expert_schedule'][s],history_steps=[
            h for h in schedule['native_steps'] if h<s and contract['expert_schedule'][h]==contract['expert_schedule'][s]][-4:])
            for s in (6,21,32)]
    skip_receipt=None
    if 'skip' in windows:
        receipt_path=ROOT/'school_execution/PREREGISTERED_SKIP_SHADOW.json'
        if replay.digest(receipt_path)!=SKIP_RECEIPT_SHA256:
            raise ValueError('Published skip teacher receipt SHA256 mismatch')
        skip_receipt=replay.read_json(receipt_path)
    rows=[]
    for record in records:
        teacher_data=None
        if 'skip' in windows:
            from safetensors.numpy import load_file
            identity=skip_receipt['teacher_evidence'][record['family']]['records'][record['source']]
            assert identity['trace_sha256']==record['sha256']
            path=args.shadow/record['family']/(record['source']+'.safetensors')
            if replay.digest(path)!=identity['teacher_sha256']: raise ValueError('Teacher SHA256 mismatch')
            teacher_data=load_file(str(path))
            assert set(teacher_data)=={'step_6','step_21','step_32'}
        with replay.trace_arrays(record['path'],record['sha256'],tuple(contract['latent_shape'])) as (latent,flow):
            for kind,cases in windows.items():
                for window in cases:
                    step,history=window['step'],window['history_steps']
                    assert len(history)==4 and max(history)<step
                    states=np.stack([latent(h).reshape(-1) for h in history]).astype(np.float64)
                    values=np.stack([flow(h).reshape(-1) for h in history]).astype(np.float64)
                    current=latent(step).reshape(-1).astype(np.float64)
                    truth=(flow(step) if kind=='checkpoint' else teacher_data['step_'+str(step)]).reshape(-1).astype(np.float64)
                    dimension=len(current)
                    xi=np.c_[states/np.sqrt(dimension),times[history]]
                    displacement=np.r_[current/np.sqrt(dimension),times[step]]-xi[-1]
                    s=(xi[:3]-xi[-1]).T
                    y=(values[:3]-values[-1]).T
                    part=multisecant_components(s,y,displacement)
                    result=score_coordinate_window(states[-1],values[-1],sigmas[history[-1]],
                        current,sigmas[step],truth,response=part['response'],historical_y=y)
                    rows.append(dict(sample=kind,source=record['source'],history_owner=record['family'],
                        **window,anchor_sigma=float(sigmas[history[-1]]),current_sigma=float(sigmas[step]),
                        model_time=float(times[step]),input_delta_norm=float(np.linalg.norm(displacement)),
                        input_perpendicular_relative=float(part['input_perpendicular_norm']/max(np.linalg.norm(displacement),1e-30)),
                        input_singular_values=part['input_singular_values'],**result))
    for kind in windows:
        assert sum(r['sample']==kind for r in rows)==(200 if kind=='checkpoint' else 60)
    result={
        'status':'COMPLETE_READ_ONLY_SOLVER_COORDINATE_REPLAY','new_model_calls':0,
        'new_generated_videos':0,'rows':rows,
        'aggregate':{kind:summarize([r for r in rows if r['sample']==kind]) for kind in windows},
        'identity':{'source_evidence_commit':'47ca3100edda7ca9a3636771e26618e20d94a113',
                    'contract_sha256':replay.digest(frozen/'NATIVE40_CONTRACT.json'),
                    'skip_teacher_receipt_sha256':SKIP_RECEIPT_SHA256 if 'skip' in windows else None,
                    'script_sha256':replay.digest(Path(__file__)),
                    'predictor_sha256':replay.digest(Path(__file__).with_name('solver_coordinate.py'))},
        'scope':'Existing owner inputs/histories; no teacher enters the predictor; NumPy FP32 prototype plus FP64 identities, not CUDA equivalence or a new closed-loop result',
        'history_definition':'Latest same-expert native pre-UniC z/v, with exact solver sigma; no predictions as observations; no last_sample substitution',
        'oracle_scope':'rank2, full historical Y and augmented-space oracles are diagnosis only',
        'sigma_policy':'Only model steps 0..39 with sigma>0; sigma40=0 is not inverted; frozen S18 native schedule is not altered'}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'windows':len(rows),'aggregate':result['aggregate']},indent=2))


if __name__=='__main__': main()
