#!/usr/bin/env python3
"""Bind archived D/M seven-dimensional scores to exact video/input identities.

This does not score or decode videos. School-side physical files and the full
original metric binding must still pass the required checks recorded below.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIMS = ('subject_consistency', 'background_consistency', 'aesthetic_quality',
        'motion_smoothness', 'imaging_quality', 'i2v_subject', 'i2v_background')
ARM_MAP = {'D4': 'dense', 'M00': 'centered'}


def read(name):
    return json.loads((ROOT/'reference_source'/name).read_bytes())


def main():
    provenance = json.loads((ROOT/'REFERENCE_REUSE_SOURCE_BINDING.json').read_bytes())
    for record in provenance['files']:
        data = (ROOT/record['local']).read_bytes()
        assert len(data) == record['bytes']
        assert hashlib.sha256(data).hexdigest() == record['sha256']
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest() == record['git_blob_sha1']
    summary, video, school, cohort, audit = map(read, (
        'QUALITY_50_SUMMARY.json', 'QUALITY_50_VIDEO_INDEX.json',
        'SCHOOL_EXECUTION_50.json', 'COHORT_50_PUBLIC.json', 'METRIC_DATA_AUDIT.json'))
    assert summary['generation_run_sha256'] == video['generation_run_sha256'] == school['quality_result']['generation_run_sha256']
    assert summary['binding_sha256'] == school['quality_result']['metric_binding_sha256']
    assert summary['mode'] == 'CUSTOM_PAIRED' and summary['source_count'] == 50 and summary['seed'] == 42
    assert school['quality_result']['vbench_scores_verified'] == 1050
    assert school['metric_scope_sha256'] == audit['historical_scope']['scope_sha256']
    assert tuple(audit['scoring_contract']['dimensions']) == DIMS
    with (ROOT/'reference_source/PER_SOURCE_METRICS_50.csv').open(newline='') as handle:
        csv_rows = list(csv.DictReader(handle))
    csv_by_id = {r['source_id']: r for r in csv_rows}
    sources = cohort['sources']
    ids = [r['source_id'] for r in sources]
    assert len(csv_rows) == len(csv_by_id) == len(set(ids)) == 50
    assert set(csv_by_id) == set(ids)
    assert len({r['image_sha256'] for r in sources}) == len({r['source_cluster_id'] for r in sources}) == 50
    clips = {(r['source_id'], r['arm']): r for r in video['records']}
    assert len(clips) == len(video['records']) == 150
    assert set(clips) == {(sid, arm) for sid in ids for arm in ('dense', 'wide8192', 'centered')}
    checked_score_cells = 0
    for dim in DIMS:
        result = summary['dimensions'][dim]
        assert result['status'] == 'COMPLETE' and result['sources'] == ids
        for arm in ('dense', 'wide8192', 'centered'):
            assert len(result['source_scores'][arm]) == 50
            for sid, value in zip(ids, result['source_scores'][arm]):
                assert math.isfinite(value) and -1e-6 <= value <= 1+1e-6
                assert float(csv_by_id[sid][dim+'_'+arm]) == value
                checked_score_cells += 1
    rows = []
    for source in sources:
        sid = source['source_id']
        row = {k: source[k] for k in ('source_id', 'source_cluster_id', 'image_name',
                                     'image_sha256', 'prompt_sha256', 'stratum', 'category',
                                     'original_dimension_tags', 'seed')}
        assert csv_by_id[sid]['stratum'] == row['stratum']
        assert csv_by_id[sid]['category'] == row['category']
        row['videos'] = {}
        for arm, original_arm in ARM_MAP.items():
            clip = clips[sid, original_arm]
            row['videos'][arm] = {
                'original_arm': original_arm,
                'file': clip['file'],
                'mp4_sha256': clip['mp4_sha256'],
                'decoded_rgb24_sha256': clip['decoded_rgb24_sha256'],
                'scores': {dim: float(csv_by_id[sid][dim+'_'+original_arm]) for dim in DIMS},
            }
        rows.append(row)
    current = ROOT.parent/'COHORT_BINDING.json'
    if current.exists():
        bound = json.loads(current.read_bytes())
        compare = {r['source_id']: r for r in bound['sources']}
        assert set(compare) == set(ids)
        for row in rows:
            assert all(compare[row['source_id']][key] == row[key] for key in
                       ('source_cluster_id', 'image_sha256', 'prompt_sha256', 'stratum', 'seed'))
    output = {
        'schema': 'FFNDS_PARTIAL_JOINT_REFERENCE_REUSE_INDEX_V1',
        'status': 'PUBLIC_IDENTITY_CHAIN_VERIFIED_SCHOOL_FILES_PENDING',
        'source_commit': provenance['commit'],
        'arm_aliases': {'protocol_D': 'D4', **ARM_MAP},
        'source_count': 50, 'reused_videos': 100, 'reused_score_cells': 700,
        'archived_CSV_summary_cells_cross_checked': checked_score_cells,
        'seed': 42, 'geometry': [832, 464, 81, 16], 'evaluation_mode': 'CUSTOM_PAIRED',
        'generation_run_sha256': summary['generation_run_sha256'],
        'original_metric_binding_sha256': summary['binding_sha256'],
        'original_private_cohort_sha256': school['cohort_sha256'],
        'original_method_binding_sha256': cohort['method_binding_sha256'],
        'metric_scope_sha256': school['metric_scope_sha256'],
        'evaluator_sha256': audit['scoring_contract']['scorer_sha256'],
        'evaluator_identity_evidence': 'METRIC_DATA_AUDIT.scoring_contract; must confirm in the exact original school metric_binding',
        'summarizer_sha256': summary['scorer_sha256'],
        'raw_score_sha256': {dim: summary['dimensions'][dim]['raw_score_sha256'] for dim in DIMS},
        'source_binding': 'REFERENCE_REUSE_SOURCE_BINDING.json',
        'required_school_validation': [
            'Verify physical original metric_binding bytes against original_metric_binding_sha256; require its evaluator and metric scope identities to equal this index.',
            'Verify current evaluator bytes and metric-scope bytes against the same hashes; the pinned evaluator must verify actual assets, module bytes, package versions and preprocessing.',
            'Verify each reused MP4 hash and decoded RGB24 hash with 832x464x81@16 geometry, and pair the exact input image/prompt/seed/cluster identities.',
            'Verify original per-dimension raw scores against raw_score_sha256 when available; the public CSV and summary were cross-checked for all 1050 old cells.',
            'Use source_id and explicit arm aliasing, never row position alone; D/M old scalar scores are attached only to those same video bytes.',
            'On any scope/evaluator identity mismatch, score all five arms using one matched current binding; do not silently combine evaluator contexts.',
        ],
        'not_claimed': ['Physical MP4s decoded in this local review', 'Current school metric environment verified',
                        'New joint videos or scores available', 'New five-arm noninferiority already established'],
        'sources': rows,
    }
    path = ROOT/'REFERENCE_REUSE_INDEX.json'
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print(json.dumps({key: output[key] for key in ('status', 'source_count', 'reused_videos',
          'reused_score_cells', 'archived_CSV_summary_cells_cross_checked')}, indent=2))


if __name__ == '__main__':
    main()
