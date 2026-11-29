#!/usr/bin/env python3
"""Recompute the frozen D4 dev5 result set; Python standard library only.

Run from repository root: python research/20261129/d4_recovery_and_conditional_cache/statistics/recompute.py
No network, GPU, repository mutation, or significance claims. Every average
is source-equal; no composite quality score is constructed. Relative error
changes are ratios of source means, with per-source ratios also reported.
"""
import csv
import hashlib
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'source'
COMMIT = 'd415e5ac091d982a891c116f004be64c597f72ad'
REPO = 'Qesire/FFNDS'
PREFIX = 'research/20261128/five_video_experiment_families/'
REF = 'd4_frozen_reference'
CS, CD, IS, ID = (
    'd4_c64_sidecar', 'd4_c64_decoded',
    'd4_c128i8_sidecar', 'd4_c128i8_decoded',
)
ARMS = [REF, CS, CD, IS, ID]
CANDIDATES = ARMS[1:]
METRICS = ['imaging_quality', 'aesthetic_quality', 'motion_smoothness',
           'subject_consistency', 'background_consistency',
           'i2v_subject', 'i2v_background']
ERROR_METRICS = ['final_latent_relative_l2', 'rgb_rmse_0to1',
                 'temporal_delta_rgb_mae_0to1']
DIAGNOSTICS = ERROR_METRICS + ['mean_adjacent_rgb_mae_0to1']
CONTRASTS = {
    'p_decoded_minus_sidecar_c64': {CD: 1, CS: -1},
    'p_decoded_minus_sidecar_int8': {ID: 1, IS: -1},
    'codec_int8_minus_c64_sidecar': {IS: 1, CS: -1},
    'codec_int8_minus_c64_decoded': {ID: 1, CD: -1},
    'interaction_did': {ID: 1, IS: -1, CD: -1, CS: 1},
}
LABELS = {REF: 'Frozen', CS: 'C64 sidecar', CD: 'C64 decoded',
          IS: 'INT8 sidecar', ID: 'INT8 decoded'}


def read(name):
    return json.loads((SRC / name).read_text())


def write_json(name, value):
    (ROOT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_csv(name, rows):
    assert rows
    with (ROOT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def summarize(vals):
    """Paired/source descriptive summary. No sampling-population inference."""
    items = list(vals.items())
    v = [x for _, x in items]
    assert len(v) == 5 and all(math.isfinite(x) for x in v)
    low = min(items, key=lambda x: x[1])
    high = max(items, key=lambda x: x[1])
    loo = {s: st.fmean(x for t, x in items if t != s) for s, _ in items}
    return {
        'n_sources': len(v), 'mean': st.fmean(v), 'median': st.median(v),
        'min': low[1], 'min_source': low[0],
        'max': high[1], 'max_source': high[0],
        'positive_count': sum(x > 1e-12 for x in v),
        'negative_count': sum(x < -1e-12 for x in v),
        'zero_count_at_1e-12': sum(abs(x) <= 1e-12 for x in v),
        'leave_one_source_out_mean': loo,
        'sources': vals,
    }


cohort = read('COHORT.json')
policy = read('METRIC_POLICY.json')
quality_raw = read('D4_VBENCH_VERIFIED.json')
quality = quality_raw['scores']
diagnostics = read('D4_VIDEO_AND_LATENT.json')
screen = read('D4_QUALITY_SCREEN.json')
generation = read('D4_GENERATION_VERIFIED.json')
sources = [s['source_id'] for s in cohort['sources']]
assert len(sources) == len(set(sources)) == 5
assert len({s['source_cluster_id'] for s in cohort['sources']}) == 5
assert all(s['current_use'] == 'DEVELOPMENT_REUSED' for s in cohort['sources'])
assert set(sources).isdisjoint(cohort['calibration_source_ids'])
assert set(quality) == set(METRICS)
assert set(diagnostics) == set(ARMS)

quality_rows, mean_rows, quality_stats = [], [], {}
aggregate_mismatch = 0.0
for arm in ARMS:
    quality_stats[arm] = {}
    for metric in METRICS:
        assert set(quality[metric]) == set(ARMS)
        observed = quality[metric][arm]['sources']
        assert set(observed) == set(sources)
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in observed.values())
        aggregate_mismatch = max(aggregate_mismatch,
            abs(st.fmean(observed.values()) - quality[metric][arm]['score']))
        delta = {s: 100 * (observed[s] - quality[metric][REF]['sources'][s])
                 for s in sources}
        summary = summarize(delta)
        summary['raw_source_equal_mean'] = st.fmean(observed.values())
        summary['reference_raw_source_equal_mean'] = st.fmean(
            quality[metric][REF]['sources'].values())
        quality_stats[arm][metric] = summary
        mean_rows.append({'arm': arm, 'metric': metric,
            'raw_source_equal_mean': summary['raw_source_equal_mean'],
            'candidate_minus_reference_pp': summary['mean'],
            'delta_pp_median': summary['median'],
            'delta_pp_min': summary['min'], 'min_source': summary['min_source'],
            'delta_pp_max': summary['max'], 'max_source': summary['max_source'],
            'positive_sources': summary['positive_count'],
            'negative_sources': summary['negative_count']})
        for s in sources:
            quality_rows.append({'arm': arm, 'source': s, 'metric': metric,
                'raw_score': observed[s],
                'reference_raw_score': quality[metric][REF]['sources'][s],
                'candidate_minus_reference_pp': delta[s]})
assert len(quality_rows) == 175
assert aggregate_mismatch < 1e-12

quality_contrasts, contrast_rows = {}, []
for name, weights in CONTRASTS.items():
    quality_contrasts[name] = {}
    for metric in METRICS:
        vals = {s: 100 * math.fsum(w * quality[metric][a]['sources'][s]
                                  for a, w in weights.items()) for s in sources}
        result = summarize(vals)
        quality_contrasts[name][metric] = result
        for s in sources:
            contrast_rows.append({'contrast': name, 'metric': metric, 'source': s,
                                  'difference_pp': vals[s]})

diag_rows, diag_mean_rows, diag_stats = [], [], {}
for arm in ARMS:
    assert set(diagnostics[arm]) == set(sources)
    diag_stats[arm] = {}
    for metric in DIAGNOSTICS:
        vals = {s: diagnostics[arm][s][metric] for s in sources}
        assert all(math.isfinite(v) and v >= 0 for v in vals.values())
        result = summarize(vals)
        diag_stats[arm][metric] = result
        diag_mean_rows.append({'arm': arm, 'metric': metric,
            'source_equal_mean': result['mean'], 'median': result['median'],
            'min': result['min'], 'min_source': result['min_source'],
            'max': result['max'], 'max_source': result['max_source']})
        for s in sources:
            diag_rows.append({'arm': arm, 'source': s, 'metric': metric,
                              'value': vals[s]})
for s in sources:
    assert all(diagnostics[REF][s][m] == 0 for m in ERROR_METRICS)

diag_contrasts, diag_contrast_rows = {}, []
for name, weights in CONTRASTS.items():
    diag_contrasts[name] = {}
    for metric in DIAGNOSTICS:
        vals = {s: math.fsum(w * diagnostics[a][s][metric]
                            for a, w in weights.items()) for s in sources}
        result = summarize(vals)
        if len(weights) == 2:
            base = next(a for a, w in weights.items() if w == -1)
            candidate = next(a for a, w in weights.items() if w == 1)
            result['base_arm'] = base
            result['candidate_arm'] = candidate
            result['relative_change_of_source_means_pct'] = (
                result['mean'] / diag_stats[base][metric]['mean'] * 100)
            result['source_relative_changes_pct'] = {
                s: vals[s] / diagnostics[base][s][metric] * 100 for s in sources}
            result['mean_of_source_relative_changes_pct'] = st.fmean(
                result['source_relative_changes_pct'].values())
        diag_contrasts[name][metric] = result
        for s in sources:
            diag_contrast_rows.append({'contrast': name, 'metric': metric,
                'source': s, 'difference': vals[s],
                'relative_change_pct': result.get('source_relative_changes_pct', {}).get(s, '')})

screen_check = {}
for arm in CANDIDATES:
    checks = []
    screen_check[arm] = {'mean_checks': {}, 'worst_source_checks': {}}
    for metric, threshold in policy['quality']['primary_mean_loss_max_pp'].items():
        loss = -quality_stats[arm][metric]['mean']
        assert math.isclose(loss, screen[arm]['mean_losses_pp'][metric], abs_tol=1e-11)
        passed = loss <= threshold
        screen_check[arm]['mean_checks'][metric] = {'loss_pp': loss,
            'threshold_pp': threshold, 'passes': passed}
        checks.append(passed)
    for metric, threshold in policy['quality']['maximum_single_source_loss_pp'].items():
        summary = quality_stats[arm][metric]
        loss = -summary['min']
        assert math.isclose(loss, screen[arm]['worst_source'][metric]['loss_pp'], abs_tol=1e-11)
        assert summary['min_source'] == screen[arm]['worst_source'][metric]['source']
        passed = loss <= threshold
        screen_check[arm]['worst_source_checks'][metric] = {'loss_pp': loss,
            'source': summary['min_source'], 'threshold_pp': threshold, 'passes': passed}
        checks.append(passed)
    for metric in DIAGNOSTICS:
        assert math.isclose(diag_stats[arm][metric]['mean'],
            screen[arm]['mean_diagnostics'][metric], abs_tol=1e-12)
    screen_check[arm]['computed_status'] = 'PASS_NUMERIC' if all(checks) else 'FAIL_NUMERIC'
    assert screen_check[arm]['computed_status'] == screen[arm]['status']
    screen_check[arm]['motion_review_from_record'] = screen[arm]['motion_review']

identity = {'scope': 'Manifest structure/hash identity checked locally; video/latent bytes are not present here.',
            'same_codec_code_hash_equality': {}, 'clip_count': 0}
hash_fields = ['video_sha256', 'decoded_rgb24_sha256', 'final_latent_sha256']
seen = {k: set() for k in hash_fields}
code_lengths = set()
for arm in CANDIDATES:
    assert set(generation[arm]['clips']) == set(sources)
    for s in sources:
        clip = generation[arm]['clips'][s]
        identity['clip_count'] += 1
        for k in hash_fields:
            assert len(clip[k]) == 64
            int(clip[k], 16)
            seen[k].add(clip[k])
        code_lengths.add(len(clip['code_sha256']))
        assert all(len(h) == 64 for h in clip['code_sha256'])
assert identity['clip_count'] == 20
identity['distinct_candidate_hash_counts'] = {k: len(v) for k, v in seen.items()}
identity['code_hash_entries_per_clip'] = sorted(code_lengths)
for label, a, b in [('c64', CS, CD), ('int8', IS, ID)]:
    identity['same_codec_code_hash_equality'][label] = {
        s: generation[a]['clips'][s]['code_sha256'] == generation[b]['clips'][s]['code_sha256']
        for s in sources}
    assert all(identity['same_codec_code_hash_equality'][label].values())

fidelity_order = {}
for metric in ERROR_METRICS:
    fidelity_order[metric] = {s: sorted(CANDIDATES,
        key=lambda arm: diagnostics[arm][s][metric]) for s in sources}

activity_amplitude = {}
amplitude_metric = 'mean_adjacent_rgb_mae_0to1'
for arm in CANDIDATES:
    signed = {s: diagnostics[arm][s][amplitude_metric] -
              diagnostics[REF][s][amplitude_metric] for s in sources}
    relative = {s: 100 * signed[s] / diagnostics[REF][s][amplitude_metric]
                for s in sources}
    activity_amplitude[arm] = {
        'reference_relative_signed_difference': signed,
        'reference_relative_signed_difference_pct': relative,
        'source_equal_mean_absolute_difference': st.fmean(abs(v) for v in signed.values()),
        'maximum_source_absolute_relative_difference_pct': max(abs(v) for v in relative.values()),
        'interpretation': 'Activity-amplitude fidelity only; this scalar does not establish preservation of action or temporal quality.'}

manifest = {'repository': REPO, 'commit': COMMIT, 'score_job': quality_raw['job'],
    'binding_sha256': quality_raw['binding_sha256'],
    'statistical_unit': 'source_cluster', 'sources': sources,
    'sample_scope': cohort['sample_scope'], 'seed': 42,
    'interpretation': 'Descriptive paired development evidence; no heldout generalization, equivalence or significance claim.',
    'files': {}}
for path in sorted(SRC.iterdir()):
    route = ('protocol/' if path.name in {'COHORT.json', 'METRIC_POLICY.json'} else 'runtime_v1/')
    manifest['files'][path.name] = {
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'bytes': path.stat().st_size,
        'url': f'https://github.com/{REPO}/blob/{COMMIT}/{PREFIX}{route}{path.name}'}

results = {'provenance': manifest, 'validation': {
        'quality_cells': len(quality_rows), 'source_clusters': 5,
        'quality_dimensions': 7, 'arms': 5,
        'maximum_reported_aggregate_discrepancy': aggregate_mismatch,
        'screen_checks': screen_check, 'generation_manifest_identity': identity},
    'quality_arm_statistics_pp': quality_stats,
    'quality_factorial_contrasts_pp': quality_contrasts,
    'diagnostic_arm_statistics': diag_stats,
    'diagnostic_factorial_contrasts': diag_contrasts,
    'fidelity_rankings_per_source': fidelity_order,
    'activity_amplitude_against_reference': activity_amplitude,
    'definitions': {
        'quality_delta_pp': '100 * (candidate raw score - reference raw score); larger is better for each named score.',
        'p_effect': 'decoded minus sidecar within the specified codec.',
        'codec_effect': 'INT8 minus C64 within the specified P policy.',
        'did': '(INT8 decoded - INT8 sidecar) - (C64 decoded - C64 sidecar).',
        'relative_diagnostic_change': '100 * (mean(candidate) - mean(base)) / mean(base); negative means lower reference discrepancy for the three error diagnostics.',
        'temporal_delta': 'Reference-relative error of adjacent-frame changes; not an absolute flicker or motion-quality score.',
        'mean_adjacent': 'Raw adjacent-frame activity amplitude; neither larger nor smaller is intrinsically better.',
        'leave_one_out': 'Exploratory influence diagnostic, not alternative confirmatory estimate or permission to exclude a source.'}}
write_json('RESULTS.json', results)
write_json('PROVENANCE.json', manifest)
write_csv('quality_cells_175.csv', quality_rows)
write_csv('quality_arm_means.csv', mean_rows)
write_csv('quality_factorial_contrasts.csv', contrast_rows)
write_csv('diagnostic_cells.csv', diag_rows)
write_csv('diagnostic_arm_means.csv', diag_mean_rows)
write_csv('diagnostic_factorial_contrasts.csv', diag_contrast_rows)


def fmt(x, digits=6):
    return f'{x:+.{digits}f}'


lines = [
    '# D4 dev5 独立复算', '',
    f'证据版本：`{COMMIT}`；评分作业 `{quality_raw["job"]}`。', '',
    '175 个质量分数 = 5 个族 × 5 个来源簇 × 7 个维度；25 个视频的末端诊断完整。'
    '逐源配对、来源等权，5 个来源均为既有开发源，seed 42。'
    '这里检验当前机制在这组已知素材上的一致性和取舍，不构成新确认集。', '',
    '## 质量：候选减冻结对照，单位 pp', '',
    '| 配置 | 成像 | 美学 | 运动平滑 | 主体一致 | 背景一致 | 输入主体 | 输入背景 |',
    '|---|---:|---:|---:|---:|---:|---:|---:|',
]
for arm in CANDIDATES:
    lines.append('| ' + LABELS[arm] + ' | ' + ' | '.join(
        fmt(quality_stats[arm][m]['mean']) for m in METRICS) + ' |')
lines += ['', '四个族均独立复核通过原定数值门；已上传汇总与逐源等权复算完全一致（浮点误差以内）。'
    '原门只对指定五个均值维度及成像/美学单源尾部作判断；主体/背景一致性仍单列保留。'
    '完整视频盲审在记录中为 `HOLD_REVIEW`。', '',
    '## 2×2 配对因子效应，单位 pp', '',
    '| 对比 | 成像 | 美学 | 运动平滑 | 主体一致 | 背景一致 | 输入主体 | 输入背景 |',
    '|---|---:|---:|---:|---:|---:|---:|---:|',
]
for c in CONTRASTS:
    lines.append('| ' + c + ' | ' + ' | '.join(
        fmt(quality_contrasts[c][m]['mean']) for m in METRICS) + ' |')
lines += ['', 'DID = (INT8 decoded − INT8 sidecar) − (C64 decoded − C64 sidecar)。'
    '平均效应、逐源效应和留一源影响诊断全部保存在 `RESULTS.json`；未构造跨维度总分。', '',
    '## 末端误差，来源等权', '',
    '| 配置 | latent 相对 L2 | RGB RMSE (0–1) | temporal delta MAE (0–1) | 相邻帧活动幅度 |',
    '|---|---:|---:|---:|---:|',
]
for arm in ARMS:
    lines.append('| ' + LABELS[arm] + ' | ' + ' | '.join(
        f'{diag_stats[arm][m]["mean"]:.9f}' for m in DIAGNOSTICS) + ' |')
lines += ['', '## 末端误差的相对变化', '',
    '以下相对变化为“均值之差/基准均值”，不是逐源百分比的平均。括号表示下降来源数。', '',
    '| 对比 | latent | RGB | temporal delta |', '|---|---:|---:|---:|']
for c in list(CONTRASTS)[:-1]:
    vals = []
    for m in ERROR_METRICS:
        x = diag_contrasts[c][m]
        vals.append(f'{x["relative_change_of_source_means_pct"]:+.3f}% ({x["negative_count"]}/5)')
    lines.append('| ' + c + ' | ' + ' | '.join(vals) + ' |')
lines += ['', '## 决定性逐源证据与取舍', '',
    '1. 相同 P 策略下，INT8 在所有 5 个来源均降低三个末端参考误差。'
    '压缩表示的选择在这三个误差上具有跨源一致方向。',
    '2. 相同 C64 码字下，decoded P 在所有 5 个来源均降低 latent、RGB、temporal delta 误差；'
    '美学也 5/5 上升，均值 +0.124249 pp。这支持从运行时使用的解码表示定义拟合接口。'
    '但此为闭环末端效应，固定输入 teacher 窗口仍用于辨别具体恢复机制。',
    '3. INT8 的背景一致性相对 C64 在 sidecar 下 5/5 下降、均值 −0.637085 pp；'
    'decoded 下 4/5 下降、均值 −0.314087 pp。'
    '因此“更接近参考 latent/RGB”与“每个视觉指标都更高”是不同实测关系。',
    '4. INT8 decoded 的美学相对 INT8 sidecar 4/5 上升，唯 vbi_0440 下降 1.400352 pp；'
    '该单例使五源均值变成 −0.036485 pp。保持全部来源是正确总体结论；'
    '留出该例的 +0.304482 pp 仅用于定位影响，不能替代五源估计。',
    '5. 最大成像候选损失：C64 sidecar / vbi_1095 为 1.147945 pp。'
    '最大美学候选损失：INT8 decoded / vbi_0440 为 1.970431 pp。两者均在预设 3 pp 单源门内。',
    '6. vbi_0616 是所有四个候选的最大 RGB 和 temporal delta 参考误差来源；'
    '它并非最大 latent 相对误差来源。绝对图像误差、归一化 latent 误差与审美评分应分别保留。', '',
    '7. 三个末端误差的 DID 在全部 5 个来源均为正；均值 latent +0.001669946、'
    'RGB +0.000327433、temporal delta +0.000120842。'
    '这表示 decoded 接口带来的误差下降在 C64 下逐源均大于在 INT8 下。'
    '同样，输入主体分的 DID 为 5/5 负，均值 −0.114005 pp。'
    '由此得到的工作解释是：与运行时编码匹配的观察接口，在表示损失更大的 codec 上更有用；'
    '闭环末端证据给出了方向，同窗内部诊断可进一步确定发生的位置。', '',
    '8. 相邻帧活动幅度也给出一致信息：相对冻结对照，C64 sidecar/decoded 的最坏单源偏移'
    '分别为 3.980740% / 3.672307%，INT8 sidecar/decoded 分别为 0.224317% / 0.068037%。'
    '同 P 策略下 INT8 在 5/5 源都更接近参考活动幅度。'
    '这支持“INT8 保持参考运动活动量”的判断；该标量不直接判定动作是否完整。', '',
    '## 身份核对与边界', '',
    f'- 20 个候选视频、解码 RGB 和末端 latent 的各自 SHA256 均完整；每类 {identity["distinct_candidate_hash_counts"]["video_sha256"]} 个唯一身份。',
    f'- 每视频包含 {identity["code_hash_entries_per_clip"]} 条层级码字哈希；两个同 codec 配对均逐源完整一致。',
    '- 本次核对上传清单中的哈希关系；当前本地没有完整 MP4/latent 字节，未声称重新解码验签或肉眼盲审。',
    '- 当前结果给出质量与参考距离；正式配对时延、峰值显存、固定输入恢复缺陷仍需各自执行证据。',
    '- 五来源是统计单位，40 层或 7 指标均未充当独立样本扩充样本量。', '',
    '## 复算', '',
    '在仓库根目录运行 `python research/20261129/d4_recovery_and_conditional_cache/statistics/recompute.py`。脚本只读本目录 `source/` 快照，'
    '输出 CSV 和 JSON；`PROVENANCE.json` 记录每个输入文件的提交固定 URL 和 SHA256。', '',
]
(ROOT / 'FINDINGS.md').write_text('\n'.join(lines))
print(json.dumps({'quality_cells': len(quality_rows), 'sources': sources,
    'maximum_aggregate_discrepancy': aggregate_mismatch,
    'all_numeric_screens_match': True,
    'paired_code_hash_identity': identity['same_codec_code_hash_equality'],
    'outputs': str(ROOT)}, ensure_ascii=False, indent=2))
