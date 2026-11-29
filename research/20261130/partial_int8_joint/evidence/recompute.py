#!/usr/bin/env python3
"""Audit the archived partial-INT8 FFN evidence without models or new sweeps."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
GIB = 2**30
LAYERS, ROWS, PROBES, GROUP = 40, 31668, 64, 128
WIDTHS = {'u0': 5120, 'y0': 5120, 'z0k': 2560}
FORMATS = {
    'wide8192': {},
    'wide8192_u0_int8': {'u0': 8},
    'wide8192_y0_int8': {'y0': 8},
    'wide8192_u0_z0k_int8': {'u0': 8, 'z0k': 8},
    'wide8192_all_int8': dict.fromkeys(WIDTHS, 8),
    'wide8192_all_int4': dict.fromkeys(WIDTHS, 4),
}


def table(name):
    with (ROOT/'source'/name).open(newline='') as handle:
        return list(csv.DictReader(handle))


def fields(formats):
    result = {}
    for name, width in WIDTHS.items():
        if name in formats:
            result[name+'_codes'] = LAYERS*ROWS*width*formats[name]//8
            result[name+'_BF16_scales'] = LAYERS*ROWS*(width//GROUP)*2
            result[name+'_exact_BF16_P64'] = LAYERS*PROBES*width*2
        else:
            result[name+'_BF16'] = LAYERS*ROWS*width*2
    return result


def main():
    binding = json.loads((ROOT/'SOURCE_BINDING.json').read_text())
    checks = []
    for entry in binding['files']:
        data = (ROOT/entry['local']).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        git = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        assert (len(data), sha, git) == (entry['bytes'], entry['sha256'], entry['git_blob_sha1'])
        checks.append({'path': entry['path'], 'sha256': sha, 'git_blob_sha1': git})
    rows = table('cache-quality-by-source.csv')
    summaries = {r['mode']: r for r in table('cache-quality-summary.csv')}
    native = table('vbench-by-dimension.csv')
    modes = {mode: [r for r in rows if r['mode'] == mode] for mode in FORMATS}
    assert Counter(r['mode'] for r in rows) == Counter({mode: 10 for mode in FORMATS})
    source_sets = {tuple(sorted(r['source'] for r in rr)) for rr in modes.values()}
    assert len(source_sets) == 1
    quality = {
        mode: {r['dimension']: {'eligible_sources': int(r['n_eligible']), 'mean_0to100': float(r['eligible_mean_100'])}
               for r in native if r['mode'] == mode}
        for mode in ('dense', *FORMATS)
    }
    audited = {}
    for mode, rr in modes.items():
        field_bytes = fields(FORMATS[mode])
        capacity = sum(field_bytes.values())
        assert capacity/GIB == float(summaries[mode]['cache_gib'])
        metrics = {}
        for name in ['wall_s', 'denoise_s', 'ffn_post_s', 'wide8192_rgb_mae',
                     'wide8192_temporal_delta_mae', 'dense_rgb_mae', 'dense_temporal_delta_mae']:
            value = mean(float(r[name]) for r in rr)
            summary_name = {'wall_s': 'mean_wall_s'}.get(name, name)
            assert abs(value-float(summaries[mode][summary_name])) < 1e-10
            metrics[name] = value
        metrics['max_peak_allocated_gib'] = max(float(r['peak_gib']) for r in rr)
        assert abs(metrics['max_peak_allocated_gib']-float(summaries[mode]['peak_gib'])) < 1e-12
        for dim, values in quality[mode].items():
            eligible = [float(r[dim]) for r in rr if r[dim] != '']
            assert len(eligible) == values['eligible_sources']
            assert abs(mean(eligible)-values['mean_0to100']) < 1e-10
        audited[mode] = {
            'quantized_fields': FORMATS[mode],
            'BF16_fields': [f for f in WIDTHS if f not in FORMATS[mode]],
            'whole_videos': len(rr),
            'field_bytes': field_bytes,
            'logical_cache_bytes': capacity,
            'logical_cache_gib': capacity/GIB,
            'capacity_saved_from_BF16_gib': (sum(fields({}).values())-capacity)/GIB,
            'reported_generation_metrics': metrics,
            'quality_mean_delta_pp_from_BF16': {dim: v['mean_0to100']-quality['wide8192'][dim]['mean_0to100'] for dim, v in quality[mode].items()},
            'quality_mean_delta_pp_from_accepted_u0_only': {dim: v['mean_0to100']-quality['wide8192_u0_int8'][dim]['mean_0to100'] for dim, v in quality[mode].items()},
            'reported_u0_control_screen': {
                'ratio_of_means_rgb_MAE': float(summaries[mode]['ratio_rgb_mae']),
                'ratio_of_means_temporal_MAE': float(summaries[mode]['ratio_temporal_delta_mae']),
                'sources_with_both_ratios_within_1p5': int(summaries[mode]['within_source_count']),
                'pass_at_mean_ratio_1p10': summaries[mode]['pass_1.10'] == 'True',
            },
        }
    old = json.loads((ROOT/'source/evidence.json').read_text())
    for filename, expected in old['outputs_sha256'].items():
        p = ROOT/'source'/filename
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == expected
    # Attention accounting is separate from the FFN's channel-wise u0 codec:
    # 128 token rows share each FP32 head/channel scale, including the tail group.
    heads, channels = 40, 128
    attn = {
        'C128_INT8_codes': LAYERS*heads*ROWS*channels,
        'FP32_scales_by_token_group_head_channel': LAYERS*heads*((ROWS+127)//128)*channels*4,
        'A31_BF16': LAYERS*heads*ROWS*31*2,
        'rho_FP32': LAYERS*heads*ROWS*4,
    }
    attn_bf16 = LAYERS*heads*ROWS*channels*2+attn['A31_BF16']+attn['rho_FP32']
    combo = sum(fields(FORMATS['wide8192_u0_int8']).values())+sum(attn.values())
    original = sum(fields({}).values())+attn_bf16
    output = {
        'status': 'COMPLETE_READ_ONLY_ARCHIVED_EVIDENCE_RECOMPUTATION',
        'source_commit': binding['commit'], 'input_checks': checks,
        'recommended_partial_FFN': 'wide8192_u0_int8',
        'recommendation_basis': 'Archived accepted u0-only INT8 control, exact existing implementation, and user intent for a partial FFN representation; not a claim of uniformly best quality or minimum capacity.',
        'sources': list(next(iter(source_sets))), 'seed': 42,
        'generation_job': '188703', 'evaluation_job': '188786',
        'native_quality_eligibility_counts': {dim: v['eligible_sources'] for dim, v in quality['wide8192'].items()},
        'variants': audited,
        'main_public_backend_primary_variants': ['wide8192', 'wide8192_all_int8_joined'],
        'partial_entry': 'tools/ffnds_fourstep/u0_int8.py:make_port(scope); anchor_variants.make_port(scope,"wide8192_u0_int8") delegates to the same entry',
        'partial_FFN_scope': {
            'both_experts': True, 'layers_each': 40, 'anchor_steps': [0, 2], 'hit_steps': [1, 3],
            'anchors_per_video': 80, 'hits_per_video': 80,
            'quantization_axis': 'per token, groups of 128 u0 channels; 40 groups per 5120-channel token',
            'scale_dtype': 'BF16', 'code': 'RNE after dividing by the BF16-rounded scale; clip [-127,127]; zero-group scale=1',
            'exact_P64': 'BF16 u0 sidecar read for the probe fit; current native FFN P64 output still overwrites final P rows',
            'other_arithmetic': 'W1/W2 and full y0/z0k storage remain BF16; decoded difference produces BF16 dub and FP32 du directly; frozen GLS/readout/gate behavior retained',
        },
        'joint_with_attention_C128_INT8_decoded_P': {
            'attention_logical_field_bytes': attn,
            'attention_logical_gib': sum(attn.values())/GIB,
            'FFN_logical_gib': sum(fields(FORMATS['wide8192_u0_int8']).values())/GIB,
            'combined_logical_gib': combo/GIB,
            'original_BF16_FFN_and_attention_logical_gib': original/GIB,
            'logical_gib_saved': (original-combo)/GIB,
            'logical_capacity_reduction_fraction': 1-combo/original,
            'scope': 'Shape-derived FFN plus low-attention fields only; not a measured joint peak, speedup, or video-quality result',
        },
        'limits': [
            'Partial variants have ten complete archived FFN-only videos; they do not yet have the requested 50-source joint-attention evaluation.',
            'Old seven native VBench dimensions use 10/6/4 eligible sources, unlike the later 50-source CUSTOM_PAIRED all-source protocol.',
            'The old compression screen compares against accepted u0-only INT8; passing it is not a noninferiority proof against Dense or BF16.',
            '188703 wall means describe the six-format generation batch; do not substitute 190253 balanced BF16-vs-all8_joined timing for partial-u0 timing.',
            'Quantizing fewer fields is not a demonstrated quality ordering: all8 has slightly smaller mean BF16-reference pixel errors and better average imaging/aesthetics than u0-only on this batch, with different tradeoffs.',
            'No high-only/low-only partial variant appears among these six registered field formats.',
            'The existing FFN exact-P sidecar and the selected attention decoded-P policy are separate interfaces.',
        ],
    }
    (ROOT/'PARTIAL_INT8_EVIDENCE.json').write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps({k: output[k] for k in ['status', 'recommended_partial_FFN', 'native_quality_eligibility_counts', 'joint_with_attention_C128_INT8_decoded_P']}, indent=2))


if __name__ == '__main__':
    main()
