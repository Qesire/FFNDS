#!/usr/bin/env python3
"""Synthetic finite-error, response-space and past-only selector certificates.

The affine solver below is an abstract example, not an implementation of
UniPC. Actual UniPC state and casts are audited in the sibling runtime pack.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from response_geometry import (PastStrength, diagnose_gram, diagnose_increment,
                               diagnose_response, multisecant_components)


def bf16(value):
    value = np.asarray(value, dtype=np.float32)
    bits = value.view(np.uint32)
    result = (bits+np.uint32(0x7fff)+((bits >> 16) & 1)) & np.uint32(0xffff0000)
    return result.view(np.float32).astype(np.float64)


def maxabs(value):
    return float(np.max(np.abs(value)))


def main():
    rng = np.random.default_rng(20261129)
    identities, examples = {}, {}
    response = np.array([[1.,0.],[0.,1.],[0.,0.]])
    cases = {
        'missing_response_direction': (np.array([1.,1.,2.]), np.array([1.,1.])),
        'wrong_orientation': (np.array([1.,0.,0.]), np.array([0.,1.])),
        'excess_gain': (np.array([1.,0.,0.]), np.array([2.,0.])),
        'opposite_direction': (np.array([1.,0.,0.]), np.array([-1.,0.])),
        'insufficient_gain': (np.array([1.,0.,0.]), np.array([.4,0.])),
    }
    for name, (residual, coefficients) in cases.items():
        out = diagnose_response(residual, response, coefficients)
        assert out['decomposition_valid'], out
        actual = float(np.linalg.norm(residual-response@coefficients)**2)
        identities[name+'_primal'] = abs(actual-out['candidate_error_sq'])
        identities[name+'_three_terms'] = abs(out['decomposition_residual'])
        assert out['eta_clipped_error_sq'] <= min(out['hold_error_sq'], actual)+1e-14
        examples[name] = out
    assert examples['missing_response_direction']['span_miss_sq'] == 4
    assert examples['excess_gain']['eta_clipped'] == .5
    assert examples['opposite_direction']['eta_clipped'] == 0
    assert examples['insufficient_gain']['eta_clipped'] == 1

    # Actual input rank2 truncation versus the different full-Y oracle.
    components = multisecant_components(np.diag([3.,2.,1.]), np.eye(3),
                                        np.array([0.,0.,1.]), rank_limit=2)
    truncated = diagnose_response(np.array([0.,0.,1.]), components['response'], components['coefficients'])
    full_y = diagnose_response(np.array([0.,0.,1.]), np.eye(3), np.zeros(3))
    assert components['rank'] == 2
    assert truncated['oracle_span_error_sq'] == 1 and full_y['oracle_span_error_sq'] == 0

    # Small Gram statistics agree with direct SVD in a well-conditioned case,
    # including after a shared linear task readout.
    s, y, delta = rng.normal(size=(13,3)), rng.normal(size=(9,3)), rng.normal(size=13)
    comp = multisecant_components(s, y, delta)
    r = rng.normal(size=9)
    task = rng.normal(size=(6,9))
    rr, matrix = task@r, task@comp['response']
    direct = diagnose_response(rr, matrix, comp['coefficients'])
    gram = diagnose_gram(matrix.T@matrix, matrix.T@rr, rr@rr, comp['coefficients'])
    assert direct['decomposition_valid'] and gram['decomposition_valid']
    for key in ('span_miss_sq','orientation_miss_sq','gain_error_sq','candidate_error_sq'):
        identities['gram_vs_direct_'+key] = abs(direct[key]-gram[key])
    inverse = np.linalg.pinv(comp['response'])
    oracle_residual = r-comp['response']@(inverse@r)
    raw = diagnose_response(r, comp['response'], comp['coefficients'])
    identities['oracle_direct_least_squares'] = abs(float(oracle_residual@oracle_residual)-raw['span_miss_sq'])

    # Numerical rank boundary: a Gram machine threshold can omit a direction
    # that the actual large coefficient still uses. Do not silently clamp it.
    ill = np.diag([1.,1e-9])
    ill_r, ill_c = np.array([0.,1.]), np.array([0.,1e9])
    ill_direct = diagnose_response(ill_r, ill, ill_c)
    ill_gram = diagnose_gram(ill.T@ill, ill.T@ill_r, 1., ill_c)
    assert ill_direct['decomposition_valid'] and ill_direct['response_rank'] == 2
    assert not ill_gram['decomposition_valid'] and ill_gram['orientation_miss_sq'] < -.9
    assert ill_gram['dropped_increment_sq'] > .9
    identities['ill_conditioned_direct_candidate'] = ill_direct['candidate_error_sq']

    # Native checkpoint selectors use strictly preceding labels. Alter future
    # labels and verify the earlier selected strengths remain unchanged.
    increments = rng.normal(size=(10,7))
    labels = .4*increments+.03*rng.normal(size=(10,7))
    def prequential(targets):
        selector, selected = PastStrength(), []
        for increment, target in zip(increments, targets):
            selected.append(selector.strength())
            selector.observe(increment, target)
        return np.array(selected), selector.strength()
    before, final_eta = prequential(labels)
    changed = labels.copy()
    changed[5:] += 100
    after, _ = prequential(changed)
    identities['past_only_no_future_label_influence'] = maxabs(before[:6]-after[:6])
    assert before[0] == 0 and PastStrength().strength() == 0
    past_scores = {str(e): float(np.sum((labels-e*increments)**2)) for e in (0.,1.,final_eta)}
    assert past_scores[str(final_eta)] <= min(past_scores['0.0'],past_scores['1.0'])+1e-12

    # Exact finite add/subtract identity with FP32 arithmetic and BF16 latent
    # handoff. A/B are abstract affine state-transition coefficients.
    latent_d, state_d, steps = 3, 9, 8
    state = rng.normal(size=state_d)*.2
    candidate = state.copy()
    contributions, finite_records = [], []
    for step in range(steps):
        a = .85*np.eye(state_d)+.015*rng.normal(size=(state_d,state_d))
        b = .1*rng.normal(size=(state_d,latent_d))
        offset = .01*rng.normal(size=state_d)
        def model(x):
            z = x[:latent_d]
            return np.sin(z)+.1*z*z+.02*step
        ref_flow, candidate_native = model(state), model(candidate)
        epsilon = np.zeros(latent_d) if step in (0,3,6,7) else .03*rng.normal(size=latent_d)
        predicted_flow = candidate_native+epsilon
        ideal_ref = a@state+b@ref_flow+offset
        ideal_candidate = a@candidate+b@predicted_flow+offset
        def actual(value):
            output = value.astype(np.float32).astype(np.float64)
            output[:latent_d] = bf16(output[:latent_d])
            return output
        next_ref, next_candidate = actual(ideal_ref), actual(ideal_candidate)
        rounding_difference = (next_candidate-ideal_candidate)-(next_ref-ideal_ref)
        drift = candidate_native-ref_flow
        predicted_difference = a@(candidate-state)+b@drift+b@epsilon+rounding_difference
        identities['finite_recurrence_step_'+str(step)] = maxabs(next_candidate-next_ref-predicted_difference)
        contributions = [a@term for term in contributions]+[b@drift,b@epsilon,rounding_difference]
        finite_records.append({'step': step, 'native_refresh': bool(np.all(epsilon==0)),
                               'state_error_norm': float(np.linalg.norm(next_candidate-next_ref)),
                               'rounding_difference_norm': float(np.linalg.norm(rounding_difference))})
        state, candidate = next_ref, next_candidate
    identities['finite_unrolled_contributions'] = maxabs(candidate-state-np.sum(contributions,axis=0))
    assert finite_records[3]['native_refresh'] and finite_records[3]['state_error_norm'] > 0
    assert max(v['rounding_difference_norm'] for v in finite_records) > 0
    term_energy = float(sum(v@v for v in contributions))
    final_energy = float((candidate-state)@(candidate-state))

    # CFG common/difference energy retains its cross term.
    ec, eu = rng.normal(size=11), rng.normal(size=11)
    em, ed, w = (ec+eu)/2, ec-eu, 3.5
    eg = eu+w*(ec-eu)
    identities['cfg_common_difference_vector'] = maxabs(eg-(em+3*ed))
    identities['cfg_common_difference_energy'] = abs(float(eg@eg)-float(em@em+9*(ed@ed)+6*(em@ed)))

    # Observability needed for a task: ker(O) subset ker(L), even when the
    # complete state is not identifiable from O.
    observation = np.array([[1.,0.,0.],[0.,1.,0.]])
    sufficient_task = np.array([[1.,1.,0.]])
    missing_task = np.array([[0.,0.,1.]])
    null = np.eye(3)-np.linalg.pinv(observation)@observation
    identities['task_observable_even_if_state_not'] = maxabs(sufficient_task@null)
    assert np.linalg.norm(missing_task@null) == 1
    theta_a, theta_b = np.array([1.,2.,0.]), np.array([1.,2.,5.])
    assert np.array_equal(observation@theta_a,observation@theta_b)

    assert max(identities.values()) < 1e-10, identities
    here = Path(__file__).resolve().parent
    result = {
        'status':'PASS_UNIFIED_RESPONSE_GEOMETRY_CPU',
        'evidence_kind':'SYNTHETIC_IDENTITIES_AND_COUNTEREXAMPLES_NOT_WAN_MECHANISM_EVIDENCE',
        'identity_errors': identities,
        'mechanism_examples': examples,
        'retained_response_vs_full_Y_oracle':{
            'rank2_retained_oracle_error_sq':truncated['oracle_span_error_sq'],
            'full_Y_oracle_error_sq':full_y['oracle_span_error_sq']},
        'numerical_rank_boundary': {'direct':ill_direct,'gram':ill_gram},
        'past_only_selector': {'eta_before_each_teacher':before.tolist(), 'last_past_fit_eta':final_eta,
                               'recorded_past_error_sq':past_scores,
                               'scope':'No future-risk, noncheckpoint-risk or counterfactual-trajectory guarantee'},
        'finite_state_example': {'steps':finite_records,'sum_contribution_energy':term_energy,
                                'final_state_error_energy':final_energy,
                                'cross_term_energy':final_energy-term_energy,
                                'scope':'Abstract affine solver with nonlinear model and explicit rounding; not UniPC coefficients'},
        'task_observability':{'observation_rank':2,'state_dimension':3,
                             'sufficient_task_null_action':0.,'missing_task_null_action':1.,
                             'same_observation_different_missing_task':[float((missing_task@theta_a)[0]),float((missing_task@theta_b)[0])]},
        'source_sha256': {name:hashlib.sha256((here/name).read_bytes()).hexdigest()
                          for name in ['response_geometry.py','verify_unified.py']},
    }
    (here/'CERTIFICATES.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':result['status'],'max_identity_error':max(identities.values()),
                      'rank_boundary_handled':not ill_gram['decomposition_valid'],
                      'last_past_eta':final_eta},indent=2))


if __name__=='__main__':
    main()
