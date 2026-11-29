#!/usr/bin/env python3
"""Synthetic coordinate-change and four-way error certificates.

No Wan prediction is performed. Real checkpoint/skip conclusions are in
REAL_MECHANISM.json; this file certifies only the proposed representation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'math'))
from response_geometry import diagnose_response
from solver_coordinate import encode_model_output,predict_m_hold,transport_increment,score_coordinate_window


def maxabs(x): return float(np.max(np.abs(x)))


def main():
    rng=np.random.default_rng(20261129)
    d=17
    clean=rng.normal(size=d)
    flow=rng.normal(size=d)
    sigmas=np.asarray([.9,.85,.8,.75],dtype=np.float32).astype(np.float64)
    states=clean[None]+sigmas[:,None]*flow[None]
    values=np.broadcast_to(flow,(4,d)).copy()
    current_sigma=float(np.float32(.5))
    displacement=.03*rng.normal(size=d)
    current=clean+current_sigma*flow+displacement
    # Two operators agree on every one of the four past native pairs:
    # F1(z,sigma)=(z-clean)/sigma, while F2(z,sigma)=flow. They disagree on
    # the same current input displaced from the observed straight path.
    f1=(current-clean)/current_sigma
    f2=flow.copy()
    predictions,anchor_m=predict_m_hold(states[-1],values[-1],sigmas[-1],current,current_sigma,dtype=np.float64)
    errors={
        'same_four_past_native_pairs_maxabs':maxabs((states-clean)/sigmas[:,None]-values),
        'favorable_constant_m_prediction_maxabs':maxabs(predictions-f1),
        'real_transport_identity_maxabs':maxabs(predictions-flow-transport_increment(
            states[-1],values[-1],sigmas[-1],current,current_sigma)),
    }
    favorable={'flow_hold_error':float(np.linalg.norm(flow-f1)),
               'm_hold_error':float(np.linalg.norm(predictions-f1))}
    adverse={'flow_hold_error':float(np.linalg.norm(flow-f2)),
             'm_hold_error':float(np.linalg.norm(predictions-f2))}
    assert favorable['flow_hold_error']>.01 and adverse['m_hold_error']>.01
    assert adverse['flow_hold_error']==0

    # A nonzero arbitrary true m variation gives exactly the inverse-sigma
    # absolute error relation; relative-to-m and relative-to-v are distinct.
    native_flow=rng.normal(size=d)
    native_m=current-current_sigma*native_flow
    errors['flow_vs_m_absolute_error_relation']=abs(float(np.linalg.norm(predictions-native_flow))-
        float(np.linalg.norm(anchor_m-native_m))/current_sigma)
    errors['flow_vs_m_vector_error_relation']=maxabs((predictions-native_flow)+(anchor_m-native_m)/current_sigma)
    score=score_coordinate_window(states[-1],values[-1],sigmas[-1],current,current_sigma,f1,
                                  response=np.empty((d,0)),historical_y=np.zeros((d,3)))
    assert score['rank2_space_oracle']['oracle_span_error_sq']>.0001
    assert score['rank2_plus_FP32_derived_transport_oracle']['oracle_span_error_sq']<1e-10
    assert score['rank2_plus_precast_transport_oracle']['oracle_span_error_sq']<1e-10
    prediction32,m32=predict_m_hold(states[-1],values[-1],sigmas[-1],current,current_sigma)
    assert prediction32.dtype==np.float32 and m32.dtype==np.float32

    # Signed projection coefficient splits exactly into magnitude and sign.
    fourway=[]
    for _ in range(20):
        r=rng.normal(size=9); response=rng.normal(size=(9,2));c=rng.normal(size=2)
        g=diagnose_response(r,response,c)
        dd,rd=g['increment_sq'],g['residual_increment_inner_product']
        magnitude=dd-2*abs(rd)+rd*rd/dd
        sign=4*max(-rd,0.)
        residual=g['candidate_error_sq']-g['span_miss_sq']-g['orientation_miss_sq']-magnitude-sign
        fourway.append(abs(residual))
        assert min(g['span_miss_sq'],g['orientation_miss_sq'],magnitude,sign)>-1e-10
    errors['fourway_maxabs']=max(fourway)

    blocked_zero=blocked_floor=False
    try: predict_m_hold(states[-1],flow,sigmas[-1],current,0.)
    except ValueError: blocked_zero=True
    try: predict_m_hold(states[-1],flow,sigmas[-1],current,.01,minimum_sigma=.1)
    except ValueError: blocked_floor=True
    assert blocked_zero and blocked_floor
    contract=json.loads((ROOT/'evidence/source/NATIVE40_CONTRACT.json').read_text())
    schedule=json.loads((ROOT/'evidence/source/SCHEDULES.json').read_text())['S18']['native_steps']
    actual_sigma=np.asarray(contract['solver_sigmas_FP32'],dtype=np.float32).astype(np.float64)
    prediction_steps=[s for s in range(40) if s not in schedule]
    assert np.all(actual_sigma[prediction_steps]>0) and actual_sigma[40]==0
    assert max(errors.values())<1e-10,errors
    result={
        'status':'PASS_SOLVER_COORDINATE_AND_SIGN_SPLIT_CPU',
        'evidence_kind':'SYNTHETIC_MATHEMATICAL_CERTIFICATE_NOT_REAL_WAN_GAIN',
        'identity_errors':errors,
        'shared_history_two_models':{
            'history_times':sigmas.tolist(),'constant_m_model':favorable,'constant_flow_model':adverse,
            'meaning':'Same past native information supports different current responses. The representation chooses a hypothesis, not new information.'},
        'float32_score_example':score,
        'sigma_contract':{'terminal_zero_rejected':blocked_zero,'explicit_minimum_enforced':blocked_floor,
                          'minimum_actual_s18_prediction_sigma':float(actual_sigma[prediction_steps].min()),
                          'maximum_inverse_sigma_on_s18_prediction_steps':float(1/actual_sigma[prediction_steps].min()),
                          'last_prediction_step':max(prediction_steps),
                          'end_sigma_zero_has_no_model_prediction':True},
        'real_execution_status':'Prototype and reader ready; school raw trajectory and teacher tensors are not available in this workspace, so no real m-hold replay or video was performed.',
        'source_sha256':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in
                          ('solver_coordinate.py','replay_solver_coordinate.py','verify_solver_coordinate.py')},
    }
    (HERE/'CERTIFICATES.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'max_identity_error':max(errors.values()),
                      'two_models':result['shared_history_two_models'],'sigma':result['sigma_contract']},indent=2))


if __name__=='__main__':main()
