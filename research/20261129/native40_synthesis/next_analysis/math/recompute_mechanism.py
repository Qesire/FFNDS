#!/usr/bin/env python3
"""Recompute the real 200/60-window geometry with explicit denominators.

Historical fields are read only. Four-way terms are derived from existing
small statistics, with direction sign separated from magnitude mismatch.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def weighted(rows):
    sources = sorted({r['source'] for r in rows})
    weights = []
    for r in rows:
        sr = [x for x in rows if x['source']==r['source']]
        owners = {x['history_owner'] for x in sr}
        count = sum(x['history_owner']==r['history_owner'] for x in sr)
        weights.append(1/(len(sources)*len(owners)*count))
    return np.asarray(weights)


def derive(row, kind):
    g = row['ms_response_geometry']
    assert g['decomposition_valid']
    hold, error = g['hold_error_sq'], g['candidate_error_sq']
    dd, rd = g['increment_sq'], g['residual_increment_inner_product']
    span, direction = g['span_miss_sq'], g['orientation_miss_sq']
    magnitude = dd-2*abs(rd)+rd*rd/dd if dd else 0.
    sign = 4*max(-rd,0.)
    teacher_sq = row.get('teacher_norm_sq', hold/row['predictors']['hold']['relative_l2']**2)
    native_singular = row.get('ms_input_singular_values')
    return {
        'sample': kind, 'source':row['source'], 'history_owner':row['history_owner'],
        'step':row['step'], 'expert':row['expert'],
        'teacher_sq':teacher_sq, 'hold_sq':hold, 'candidate_sq':error,
        'span_sq':span, 'unoriented_line_miss_sq':direction,
        'magnitude_mismatch_sq':magnitude, 'sign_penalty_sq':sign,
        'old_coefficient_sq':g['gain_error_sq'],
        'increment_sq':dd, 'rd':rd,
        'cosine':g['increment_residual_cosine'], 'eta':g['eta_unconstrained'],
        'eta_clipped_error_sq':g['eta_clipped_error_sq'],
        'signed_line_oracle_sq':hold-rd*rd/dd if dd else hold,
        'capture_fraction_of_hold_residual':1-span/hold,
        'response_rank':g['response_rank'], 'input_rank':row['ms_input_rank'],
        'input_perp_absolute':row['ms_input_perpendicular_norm'],
        'input_third_second_sv_ratio':native_singular[2]/native_singular[1] if native_singular else None,
        'fourway_relative_identity_error':abs(error-span-direction-magnitude-sign)/max(error,1e-30),
        'old_gain_split_relative_error':abs(g['gain_error_sq']-magnitude-sign)/max(error,1e-30),
        'relative_l2':{k:v['relative_l2'] for k,v in row['predictors'].items()},
    }


def summarize(rows):
    w = weighted(rows)
    assert abs(w.sum()-1)<1e-12
    get = lambda key: np.asarray([r[key] for r in rows], dtype=np.float64)
    avg = lambda value: float(w@np.asarray(value))
    hold, candidate, teacher = get('hold_sq'),get('candidate_sq'),get('teacher_sq')
    span, direction, magnitude, sign = (get(k) for k in ('span_sq','unoriented_line_miss_sq','magnitude_mismatch_sq','sign_penalty_sq'))
    eta, cosine = get('eta'),get('cosine')
    four = np.stack([span,direction,magnitude,sign])
    names = ['response_span_miss','unoriented_line_miss','magnitude_mismatch','direction_sign_penalty']
    checkpoint_singular = [r['input_third_second_sv_ratio'] for r in rows if r['input_third_second_sv_ratio'] is not None]
    return {
        'windows':len(rows),'sources':len({r['source'] for r in rows}),
        'weighting':'source equal; owner equal within source; windows equal within source/owner',
        'mean_relative_l2':{k:avg([r['relative_l2'][k] for r in rows]) for k in ('hold','vgen','scalar','ms_r2')},
        'mean_oracle_relative_l2':{
            'actual_rank2_span':avg(np.sqrt(np.maximum(span,0)/teacher)),
            'unbounded_signed_scalar':avg(np.sqrt(np.maximum(get('signed_line_oracle_sq'),0)/teacher)),
            'bounded_eta_0_1':avg(np.sqrt(np.maximum(get('eta_clipped_error_sq'),0)/teacher))},
        'ms_worse_than_hold_windows':int(np.sum(candidate>hold)),
        'negative_eta_windows':int(np.sum(eta<0)),
        'eta_above_half_windows':int(np.sum(eta>.5)),
        'eta_min_median_max':np.quantile(eta,[0,.5,1]).tolist(),
        'cosine_min_median_max':np.quantile(cosine,[0,.5,1]).tolist(),
        'mean_response_capture_fraction_of_hold_residual':avg(1-span/hold),
        'raw_energy_pooled_capture':float(1-avg(span)/avg(hold)),
        'teacher_normalized_energy_pooled_capture':float(1-avg(span/teacher)/avg(hold/teacher)),
        'mean_signed_line_capture_fraction':avg(cosine*cosine),
        'mean_bounded_eta_reduction_of_hold_residual_sq':avg(1-get('eta_clipped_error_sq')/hold),
        'fourway_mean_of_window_shares':dict(zip(names,(four/candidate@w).tolist())),
        'fourway_raw_energy_pooled_shares':dict(zip(names,(four@w/(candidate@w)).tolist())),
        'fourway_teacher_normalized_energy_pooled_shares':dict(zip(names,((four/teacher)@w/((candidate/teacher)@w)).tolist())),
        'input_ranks':sorted({r['input_rank'] for r in rows}),
        'response_ranks':sorted({r['response_rank'] for r in rows}),
        'input_perp_absolute_min_median_max':np.quantile(get('input_perp_absolute'),[0,.5,1]).tolist(),
        'checkpoint_third_to_second_input_sv_min_median_max':np.quantile(checkpoint_singular,[0,.5,1]).tolist() if checkpoint_singular else None,
    }


def main():
    data, all_rows, checks = {},[],{}
    inputs = {'checkpoint':('NATIVE_CHECKPOINT_REPLAY.json',200),
              'skip':('PREREGISTERED_SKIP_SHADOW.json',60)}
    for kind,(name,count) in inputs.items():
        path=ROOT/'school_execution'/name
        raw=json.loads(path.read_text())
        assert len(raw['rows'])==count
        rows=[derive(r,kind) for r in raw['rows']]
        all_rows.extend(rows)
        groups={'all':summarize(rows)}
        for field in ('source','step','expert','history_owner'):
            groups[field]={str(v):summarize([r for r in rows if r[field]==v]) for v in sorted({r[field] for r in rows})}
        data[kind]=groups
        checks[kind]={
            'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'max_fourway_relative_identity_error':max(r['fourway_relative_identity_error'] for r in rows),
            'max_old_gain_split_relative_error':max(r['old_gain_split_relative_error'] for r in rows),
            'balanced_weights_sum':float(weighted(rows).sum()),
            'max_geometry_relL2_vs_reported_FP32_difference':max(abs(np.sqrt(r['candidate_sq']/r['teacher_sq'])-r['relative_l2']['ms_r2']) for r in rows),
            'max_relL2_recomputed_aggregate_error':max(abs(groups['all']['mean_relative_l2'][k]-raw['aggregate']['mean_source_relative_l2'][k]) for k in ('hold','vgen','scalar','ms_r2')),
        }
    assert max(c['max_fourway_relative_identity_error'] for c in checks.values())<1e-12
    assert max(c['max_old_gain_split_relative_error'] for c in checks.values())<1e-12
    result={'status':'PASS_REAL_WINDOW_MECHANISM_RECOMPUTATION',
            'evidence_commit':'47ca3100edda7ca9a3636771e26618e20d94a113',
            'statistical_unit':'five source clusters; windows are repeated matched measurements',
            'new_model_calls':0, 'checks':checks,'groups':data,
            'interpretation':{
                'old_gain':'Magnitude and sign relative to an unoriented response line; not pure positive-direction overshoot.',
                'fourway':'Derived quantities only; original JSON fields remain unchanged.',
                'capacity_denominator':'Hold residual energy measures new information provided by R; candidate error shares measure damage under the candidate.',
                'normalization':'Mean relative L2, mean per-window energy share, pooled raw energy share and pooled teacher-normalized energy share are different estimands.',
                'input_geometry':'Absolute perpendicular norm alone has no current-delta denominator; do not call it a relative off-span distance.',
                'causality':'Same-input history-matched replay identifies local prediction-rule effects; component shares are geometric, not pathwise causal interventions.'}}
    native_steps=json.loads((ROOT/'evidence/source/SCHEDULES.json').read_text())['S18']['native_steps']
    last_skipped=max(s for s in range(40) if s not in native_steps)
    better=[r for r in all_rows if r['sample']=='checkpoint' and r['candidate_sq']<r['hold_sq']]
    result['checkpoint_benefit_timing']={
        'last_s18_prediction_step':last_skipped,
        'improved_checkpoint_windows':len(better),
        'improvements_by_step':{str(s):sum(r['step']==s for r in better) for s in sorted({r['step'] for r in better})},
        'improvements_before_last_prediction_step':sum(r['step']<last_skipped for r in better),
        'meaning':'All observed better checkpoint predictions occur after S18 has stopped skipping model calls.'}
    (HERE/'REAL_MECHANISM.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    flat=[]
    for r in all_rows:
        out={k:v for k,v in r.items() if k!='relative_l2'}
        out.update({k+'_relative_l2':v for k,v in r['relative_l2'].items()})
        flat.append(out)
    with (HERE/'window_geometry_260.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    print(json.dumps({'status':result['status'], 'checks':checks,
                      'checkpoint':data['checkpoint']['all'],'skip':data['skip']['all']},indent=2))


if __name__=='__main__': main()
