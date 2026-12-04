#!/usr/bin/env python3
"""CPU certificates for global rollout reasoning, not a new video predictor.

The nonlinear quantized simulator below is deliberately not Wan or UniPC.
It certifies exact finite suffix accounting, task dependence, and the limits
of ordering methods by local error. Real result arithmetic reads the bound
coordinate summary; it is not an independent tensor replay.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
SYNTHESIS=RESEARCH/'native40_synthesis'


def bf16_round(x):
    """Round finite FP32 values to BF16, retaining them in an FP32 ndarray."""
    a=np.asarray(x,dtype=np.float32)
    if not np.isfinite(a).all(): raise ValueError('finite synthetic values only')
    bits=a.view(np.uint32)
    return ((bits+np.uint32(0x7fff)+((bits>>16)&1))&np.uint32(0xffff0000)).view(np.float32).astype(np.float64)


def finite_suffix_contributions(initial,reference_steps,candidate_steps,readout):
    """Exact finite telescope for arbitrary pure deterministic state maps.

    State arrays must include every history/cache entry read by either map.
    No differentiability or linearization is required. Computing every suffix
    costs quadratically many steps; this is an accounting certificate, not a
    proposal to require these replays before a complete video.
    """
    if len(reference_steps)!=len(candidate_steps): raise ValueError('step mismatch')
    n=len(reference_steps)
    def suffix(start,state):
        x=np.array(state,copy=True)
        for k in range(start,n): x=reference_steps[k](x)
        return np.asarray(readout(x),dtype=np.float64)
    reference=suffix(0,initial)
    x=np.array(initial,copy=True)
    effects=[]
    for s in range(n):
        next_reference=reference_steps[s](x)
        next_candidate=candidate_steps[s](x)
        effects.append(suffix(s+1,next_candidate)-suffix(s+1,next_reference))
        x=next_candidate
    candidate=np.asarray(readout(x),dtype=np.float64)
    effects=np.asarray(effects)
    total=candidate-reference
    flat=effects.reshape(n,-1)
    gram=flat@flat.T
    return {
        'reference_readout':reference,'candidate_readout':candidate,
        'finite_effects':effects,'effect_gram':gram,
        'identity_maxabs':float(np.max(np.abs(total-effects.sum(axis=0)))),
        'total_task_error_sq':float(total@total),
        'sum_individual_effect_sq':float(np.trace(gram)),
        'all_cross_terms':float(gram.sum()-np.trace(gram)),
        'energy_identity_abs':float(abs(total@total-gram.sum())),
    }


def linear_task_risk(covariance,task,observation,noise=None):
    """Minimum linear MSE for a specified covariance/observation/task model.

    For jointly Gaussian variables this is the conditional Bayes MSE. Without
    that assumption it certifies only the best linear estimator with these
    moments. It is not an estimated covariance model for Wan.
    """
    c,l,o=map(lambda a:np.asarray(a,dtype=np.float64),(covariance,task,observation))
    r=np.zeros((len(o),len(o))) if noise is None else np.asarray(noise,dtype=np.float64)
    gain=c@o.T@np.linalg.pinv(o@c@o.T+r,rcond=1e-12)@o@c
    prior=float(np.trace(l@c@l.T))
    posterior=float(np.trace(l@(c-gain)@l.T))
    return {'prior_task_risk':prior,'remaining_task_risk':posterior,
            'reduction':prior-posterior}


def synthetic_rollout():
    # Full synthetic state: z[2], converted-output history[2], previous
    # corrected sample[2], last native guided-flow anchor[2].
    def teacher(z,s):
        base=np.tanh(np.array([[.4,-.2],[.1,.5]])@z+np.array([.03*s,-.02*s]))
        cond=base+.03*np.sin(z+np.array([.2,.3]))
        return base+3.5*(cond-base)
    def step(s,native):
        sigma=1.-.09*s
        def apply(state):
            z,history,last,anchor=state.reshape(4,2)
            v=teacher(z,s) if native else anchor
            converted=z-sigma*v
            corrected=z+.04*(converted-history)+.02*(z-last)
            new_z=bf16_round(corrected-.07*v+.01*history)
            return np.concatenate((new_z,converted,corrected,v if native else anchor))
        return apply
    initial=np.array([.4,-.7,0.,0.,.4,-.7,0.,0.])
    n=8
    reference=[step(s,True) for s in range(n)]
    native={0,1,4,7}
    candidate=[step(s,s in native) for s in range(n)]
    def readout(state):
        z=state[:2]
        # Synthetic decoder with three frame rows, then a temporal metric.
        video=np.tanh(np.array([[1.,.2],[-.3,.8],[.7,-.6]])@z)
        return np.r_[video/np.sqrt(3),.5*np.diff(video)/np.sqrt(2)]
    result=finite_suffix_contributions(initial,reference,candidate,readout)
    assert result['identity_maxabs']<1e-12 and result['energy_identity_abs']<1e-12
    # Exact native refresh makes its local map replacement zero, while prior
    # finite effects and the terminal discrepancy need not disappear.
    assert np.max(np.abs(result['finite_effects'][sorted(native)]))==0
    assert result['total_task_error_sq']>1e-10
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in result.items()}


def main():
    rollout=synthetic_rollout()
    # Every local Euclidean error can be smaller, yet cancellation changes.
    small=np.array([.6,.6]);large=np.array([1.,-1.])
    cancellation={
        'smaller_each_local_error':bool(np.all(abs(small)<abs(large))),
        'smaller_local_method_terminal_sq':float(small.sum()**2),
        'larger_local_method_terminal_sq':float(large.sum()**2)}
    assert cancellation['smaller_each_local_error'] and cancellation['smaller_local_method_terminal_sq']>cancellation['larger_local_method_terminal_sq']
    l=np.diag([10.,1.]);a=np.array([.2,0.]);b=np.array([0.,.3])
    anisotropy={'local_a':float(np.linalg.norm(a)),'local_b':float(np.linalg.norm(b)),
                'task_a':float(np.linalg.norm(l@a)),'task_b':float(np.linalg.norm(l@b))}
    assert anisotropy['local_a']<anisotropy['local_b'] and anisotropy['task_a']>anisotropy['task_b']
    c=np.diag([100.,1.]);task=np.array([[0.,10.]])
    observations={
        'observe_high_state_variance':linear_task_risk(c,task,np.array([[1.,0.]])),
        'observe_low_state_variance_but_task_relevant':linear_task_risk(c,task,np.array([[0.,1.]])),
    }
    assert observations['observe_high_state_variance']['reduction']==0.
    assert observations['observe_low_state_variance_but_task_relevant']['reduction']==100.

    summary_path=SYNTHESIS/'next_analysis/coordinate_execution/COORDINATE_SUMMARY.json'
    summary=json.loads(summary_path.read_text())
    skip=summary['skip'];checkpoint=summary['checkpoint']
    real_arithmetic={
        'evidence_commit':'a6906e8f69aaf3e2e3e80a9fc68bce0dd4942f90',
        'scope':'Derived arithmetic on the fixed source-weighted summary, not a new raw-tensor replay',
        'skip_m_hold_relative_l2_improvement_percentage_points':100*(skip['hold']-skip['m_hold_fp32']),
        'skip_m_hold_relative_improvement_of_mean_hold_error':1-skip['m_hold_fp32']/skip['hold'],
        'checkpoint_m_hold_relative_l2_regression_percentage_points':100*(checkpoint['m_hold_fp32']-checkpoint['hold']),
        'skip_full_history_unexplained_hold_energy_mean':1-skip['oracles']['full_y']['explained_hold_error_energy'],
        'skip_rank3_over_rank2_capture_percentage_points':100*(skip['oracles']['full_y']['explained_hold_error_energy']-skip['oracles']['rank2']['explained_hold_error_energy']),
        'skip_rank3_over_rank2_oracle_relative_l2_improvement_percentage_points':100*(skip['oracles']['rank2']['relative_l2']-skip['oracles']['full_y']['relative_l2']),
        'skip_transport_over_rank2_oracle_relative_l2_improvement_percentage_points':100*(skip['oracles']['rank2']['relative_l2']-skip['oracles']['rank2_transport']['relative_l2']),
        'skip_improved_windows':skip['improved_windows'],'skip_improved_sources':skip['improved_sources'],
        'full_y_rank3_windows':skip['rank_histogram_full_y']['3']+checkpoint['rank_histogram_full_y']['3'],
    }
    assert real_arithmetic['full_y_rank3_windows']==260
    assert summary['skip']['max_hold_baseline_relative_l2_abs_difference']==0.
    n,d,layers,heads,k=31668,5120,40,40,2560
    ffn_bytes=layers*n*(2*d+k)*2
    low_attention_bytes=layers*heads*n*(128*2+31*2+4)
    capacity={
        'direct_ffn_single_branch_gib':ffn_bytes/2**30,
        'direct_low_attention_single_branch_gib':low_attention_bytes/2**30,
        'direct_dual_cfg_combined_gib':2*(ffn_bytes+low_attention_bytes)/2**30,
        'scope':'Specified uncompressed logical cache payload only; no weights, workspace, allocator, offload or measured peak',
    }
    result={
        'status':'PASS_GLOBAL_FINITE_ROLLOUT_AND_OBSERVATION_CERTIFICATES',
        'new_model_calls':0,'new_videos':0,
        'synthetic_not_wan':{'finite_suffix_rollout':rollout,
                             'local_error_order_counterexample':cancellation,
                             'task_metric_order_counterexample':anisotropy,
                             'observation_value_example':observations},
        'bound_real_summary_arithmetic':real_arithmetic,
        'shape_derived_cache_capacity':capacity,
        'sources_sha256':{'COORDINATE_SUMMARY.json':hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                          'verify_global.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        'scope':'Mathematical accounting and finite counterexamples; not a new method, Wan sensitivity estimate, quality guarantee, or prerequisite for the requested complete-video comparison',
    }
    (HERE/'CERTIFICATES.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'suffix_identity_maxabs':rollout['identity_maxabs'],
                      'real_arithmetic':real_arithmetic,'cache':capacity},indent=2))


if __name__=='__main__':main()
