#!/usr/bin/env python3
"""Small, source-bound audit for the decision to run one complete mHold video.

Recomputes only aggregate/source/owner effects and response coverage. It does
not re-run models, expand local sweeps, or equate flow error with video quality.
"""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def key(row):
    return row['source'], row['history_owner'], row['step']


def source_owner_mean(rows, value):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row['source']][row['history_owner']].append(value(row))
    return mean(mean(mean(v) for v in owners.values()) for owners in grouped.values())


def summarize(rows):
    hold = source_owner_mean(rows, lambda r: r['hold_relative_l2'])
    mhold = source_owner_mean(rows, lambda r: r['m_hold_FP32_relative_l2'])
    coverage = {}
    oracle_error = {}
    for label, field in [('rank2', 'rank2_space_oracle'), ('full_Y', 'full_historical_Y_space_oracle')]:
        coverage[label] = source_owner_mean(
            rows, lambda r: 1-r[field]['span_miss_sq']/r[field]['hold_error_sq'])
        oracle_error[label] = source_owner_mean(
            rows, lambda r: math.sqrt(max(0, r[field]['span_miss_sq'])/r['teacher_norm_sq']))
    gaps = [r['m_hold_FP32_relative_l2']-r['hold_relative_l2'] for r in rows]
    return {
        'windows': len(rows), 'hold_relative_l2': hold, 'mhold_FP32_relative_l2': mhold,
        'mhold_minus_hold_relative_l2': mhold-hold,
        'mhold_minus_hold_relative_l2_percentage_points': 100*(mhold-hold),
        'relative_reduction_ratio_of_source_equal_means': 1-mhold/hold,
        'windows_improved_beyond_1e_12': sum(d < -1e-12 for d in gaps),
        'windows_worsened_beyond_1e_12': sum(d > 1e-12 for d in gaps),
        'windows_tied_within_1e_12': sum(abs(d) <= 1e-12 for d in gaps),
        'hold_residual_energy_coverage_mean_of_window_ratios': coverage,
        'teacher_oracle_relative_l2': oracle_error,
    }


def main():
    binding = json.loads((HERE/'SOURCE_BINDING.json').read_text())
    data, checked = {}, []
    for entry in binding['files']:
        blob = (HERE/entry['local_path']).read_bytes()
        digest = hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()
        assert digest == entry['git_blob_sha1'] and len(blob) == entry['bytes'], entry['name']
        sha = hashlib.sha256(blob).hexdigest()
        if 'sha256' in entry:
            assert sha == entry['sha256'], entry['name']
        checked.append({'name': entry['name'], 'git_blob_sha1': digest, 'sha256': sha})
        if entry['name'].endswith('.json'):
            data[entry['name']] = json.loads(blob)
    sources = sorted(r['source_id'] for r in data['COHORT.json']['sources'])
    assert len(sources) == 5
    assert {r['seed'] for r in data['COHORT.json']['sources']} == {42}
    results = {}
    for sample, name, baseline, expected_count in [
        ('skip', 'SKIP_REPLAY.json', 'PREREGISTERED_SKIP_SHADOW.json', 60),
        ('checkpoint', 'CHECKPOINT_REPLAY.json', 'NATIVE_CHECKPOINT_REPLAY.json', 200),
    ]:
        current = data[name]
        rows = current['rows']
        assert len(rows) == expected_count
        assert current['new_model_calls'] == current['new_generated_videos'] == 0
        original = {key(r): r for r in data[baseline]['rows']}
        assert len({key(r) for r in rows}) == len(rows)
        assert {key(r) for r in rows} == set(original)
        for r in rows:
            old = original[key(r)]
            assert r['history_steps'] == old['history_steps']
            assert max(r['history_steps']) < r['step']
            assert r['expert'] == old['expert']
            assert math.isclose(r['hold_relative_l2'], old['predictors']['hold']['relative_l2'], abs_tol=1e-12, rel_tol=1e-12)
            assert r['full_historical_Y_space_oracle']['response_rank'] == 3
            assert r['full_historical_Y_space_oracle']['decomposition_valid']
        result = {
            'all': summarize(rows),
            'by_source': {source: summarize([r for r in rows if r['source'] == source]) for source in sources},
            'by_owner': {owner: summarize([r for r in rows if r['history_owner'] == owner]) for owner in sorted({r['history_owner'] for r in rows})},
            'flow_hold_owner_by_source': {source: summarize([r for r in rows if r['source'] == source and r['history_owner'] == 'n40_flow_hold_s18']) for source in sources},
            'fixed_previous_window_and_history_identity': True,
            'max_hold_error_difference_from_previous_replay': max(abs(r['hold_relative_l2']-original[key(r)]['predictors']['hold']['relative_l2']) for r in rows),
            'full_historical_Y_rank_in_all_windows': 3,
            'new_model_calls': current['new_model_calls'],
            'new_generated_videos': current['new_generated_videos'],
            'maximum_FP32_FP64_relative_l2_gap': max(abs(r['m_hold_FP32_relative_l2']-r['m_hold_FP64_relative_l2']) for r in rows),
        }
        result['sources_improved'] = sum(r['mhold_minus_hold_relative_l2'] < 0 for r in result['by_source'].values())
        aggregate = current['aggregate'][sample]['mean_source_relative_l2']
        assert math.isclose(result['all']['hold_relative_l2'], aggregate['hold_relative_l2'], abs_tol=1e-12)
        assert math.isclose(result['all']['mhold_FP32_relative_l2'], aggregate['m_hold_FP32_relative_l2'], abs_tol=1e-12)
        published = data['COORDINATE_SUMMARY.json'][sample]
        assert math.isclose(result['all']['mhold_FP32_relative_l2'], published['m_hold_fp32'], abs_tol=1e-12)
        assert result['sources_improved'] == published['improved_sources']
        for source, values in result['by_source'].items():
            assert math.isclose(values['mhold_minus_hold_relative_l2'], published['m_hold_minus_hold_by_source'][source], abs_tol=1e-12)
        for own_name, published_name in [('rank2', 'rank2'), ('full_Y', 'full_y')]:
            assert math.isclose(result['all']['hold_residual_energy_coverage_mean_of_window_ratios'][own_name], published['oracles'][published_name]['explained_hold_error_energy'], abs_tol=1e-12)
        results[sample] = result
    quality = data['N40_QUALITY_SCREEN.json']
    plan_bytes = (HERE.parent/'runtime/RUN_PLAN.json').read_bytes()
    plan = json.loads(plan_bytes)
    selected_source = plan['source']
    assert selected_source in sources and plan['seed'] == 42
    output = {
        'status': 'COMPLETE_LIGHTWEIGHT_COORDINATE_AUDIT',
        'new_evidence_commit': binding['new_evidence_commit'],
        'input_checks': checked,
        'statistical_unit': 'five reused development sources, fixed seed42; owners/windows are repeated measures',
        'aggregation': 'mean windows in owner, mean owners in source, mean sources; all balanced old windows preserved',
        'results': results,
        'prior_complete_video_results': {
            arm: {'status': values['status'],
                  'mean_imaging_quality_loss_pp': values['mean_loss_pp']['imaging_quality'],
                  'mean_final_latent_relative_l2': values['mean_diagnostics']['final_latent_relative_l2']}
            for arm, values in quality.items()
        },
        'first_complete_video_decision': {
            'source': selected_source,
            'seed': 42,
            'selection_reason': plan['selection'],
            'execution_plan_sha256': hashlib.sha256(plan_bytes).hexdigest(),
            'new_candidate_video_budget': 1,
            'existing_complete_controls': ['n40_dense', 'n40_flow_hold_s18', 'n40_flow_vgen_s18'],
            'coordinate_receipts_include_this_new_closed_loop_video': False,
        },
        'decision_boundary': [
            'mHold has zero complete generated videos in these receipts; local replay does not close its quality, recurrence or runtime question.',
            'Different owners supply different visited states. A mean advantage over four fixed owner trajectories is not performance on the mHold-generated state distribution.',
            'The flow-Hold owner is the nearest existing baseline. The first complete video follows the current user-selected source '+selected_source+' recorded in runtime/RUN_PLAN.json; all historical source statistics retain their original identities.',
            'Full historical-Y teacher oracle assesses this history pool at frozen windows, not new histories or all possible representations.',
            'A complete matched dense/flowHold/vgen/mHold video can resolve pipeline behavior for one selected source, but cannot pass a five-source quality or generalization gate.',
        ],
    }
    (HERE/'RECOMPUTED.json').write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps({
        'status': output['status'],
        'skip': results['skip']['all'],
        'skip_sources_improved': results['skip']['sources_improved'],
        'flow_hold_owner_skip': results['skip']['by_owner']['n40_flow_hold_s18'],
        'new_mhold_videos': 0,
    }, indent=2))


if __name__ == '__main__':
    main()
