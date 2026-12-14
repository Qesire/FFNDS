"""Independent Float64 toy witnesses for structural claims; never executes H3.

The deliberately small dimensions exercise the mathematical operations, not
checkpoint-dependent behavior or production kernel equivalence.
"""

import json
from pathlib import Path

import numpy as np


RNG = np.random.default_rng(20261215)
N, D, H, DH, F = 7, 6, 2, 4, 10
EPS = 1e-5
I = np.array([3, 4, 5, 6])
X = RNG.normal(size=(N, D))
WQ, WK, WV = [RNG.normal(size=(D, H * DH)) / D**0.5 for _ in range(3)]
WO = RNG.normal(size=(H * DH, D)) / (H * DH)**0.5
WG, WU = [RNG.normal(size=(D, F)) / D**0.5 for _ in range(2)]
WD = RNG.normal(size=(F, D)) / F**0.5
GAMMA = RNG.normal(size=D)
GAMMA2 = RNG.normal(size=D)
GAMMAQ, GAMMAK = [RNG.normal(size=DH) for _ in range(2)]
SH, SC, GA, FH, FC, FG = [RNG.normal(size=(N, D)) for _ in range(6)]
ANGLES = RNG.normal(size=(N, H, DH // 2))


def rms(x, gamma):
    return x * gamma / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


def rotate(x, angles):
    # Two planes in this toy, same principle as source rotate_half pairing.
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a*np.cos(angles)-b*np.sin(angles),
                           b*np.cos(angles)+a*np.sin(angles)), axis=-1)


def qkv(x, shift=SH, scale=SC):
    u = (1 + scale) * rms(x, GAMMA) + shift
    q = rotate(rms((u @ WQ).reshape(N, H, DH), GAMMAQ), ANGLES)
    k = rotate(rms((u @ WK).reshape(N, H, DH), GAMMAK), ANGLES)
    v = (u @ WV).reshape(N, H, DH)
    return q, k, v


def full_block(x):
    q, k, v = qkv(x)
    logits = np.einsum('ihd,jhd->hij', q, k) / DH**0.5
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    o = np.einsum('hij,jhd->ihd', weights, v).reshape(N, H * DH)
    y = x + GA * (o @ WO)
    z = (1 + FC) * rms(y, GAMMA2) + FH
    g, u = z @ WG, z @ WU
    out = y + FG * (((g / (1 + np.exp(-g))) * u) @ WD)
    return out, (q, k, v), o


def selective_last(x, query_rows, keep_keys=None):
    # Explicit per-row/per-head sums independently evaluate selected queries.
    q, k, v = qkv(x)
    keys = range(N) if keep_keys is None else list(keep_keys)
    out = []
    for i in query_rows:
        head_outputs = []
        for h in range(H):
            logits = np.array([float(np.dot(q[i, h], k[j, h])) / DH**0.5 for j in keys])
            w = np.exp(logits - max(logits))
            total = sum(float(a) for a in w)
            head_outputs.append(sum(float(a)/total*v[j, h] for a, j in zip(w, keys)))
        o = np.concatenate(head_outputs)
        y = x[i] + GA[i] * (o @ WO)
        s = np.sqrt(sum(float(a*a) for a in y) / D + EPS)
        z = (1 + FC[i]) * (GAMMA2 * y/s) + FH[i]
        g, u = z @ WG, z @ WU
        ff = (g / (1 + np.exp(-g))) * u
        out.append(y + FG[i] * (ff @ WD))
    return np.stack(out)


def maxerr(a, b):
    return float(np.max(np.abs(a-b)))


full, before, raw_attn = full_block(X)
selected = selective_last(X, I)
bad_removed_sources = selective_last(X, I, I)
head_w = RNG.normal(size=(D, 3))
head_b = RNG.normal(size=3)
head_shift, head_scale = [RNG.normal(size=(N, D)) for _ in range(2)]
head_norm = (1 + head_scale) * rms(full, np.ones(D)) + head_shift
head_full = (head_norm @ head_w + head_b)[I]
head_first_gather = ((1+head_scale[I])*rms(selected, np.ones(D))+head_shift[I]) @ head_w+head_b

# Nullspace witness: nonzero error before output projection, zero writeback.
u, singular, vh = np.linalg.svd(WO.T, full_matrices=True)
null_direction = vh[-1]
projected_error = GA[3] * (null_direction @ WO)
_, _, ff_vh = np.linalg.svd(WD.T, full_matrices=True)
ff_null_direction = ff_vh[-1]

# Same content with a new time-dependent modulation produces different KV.
q0, k0, v0 = qkv(X)
q1, k1, v1 = qkv(X, shift=SH+0.17, scale=SC+RNG.normal(size=(N, D))*0.15)
q_ref, k_ref, v_ref = qkv(X, shift=SH.copy(), scale=SC.copy())

# Earliest source-derived effect: perturb audio row at block21 entry only.
Xp = X.copy()
Xp[1] += np.linspace(0.11, 0.61, D)
after, perturbed_before, _ = full_block(Xp)
vrows = np.array([3, 4, 5])
old_qnext = qkv(full)[0]
new_qnext = qkv(after)[0]

# Eliminate a dynamic context state over depth with a literal block recurrence.
L, DU, DC = 5, 3, 2
As = [np.eye(DU)+RNG.normal(size=(DU, DU))*0.12 for _ in range(L)]
Bs = [RNG.normal(size=(DU, DC))*0.2 for _ in range(L)]
Cs = [RNG.normal(size=(DC, DU))*0.2 for _ in range(L)]
Ds = [np.eye(DC)+RNG.normal(size=(DC, DC))*0.1 for _ in range(L)]
us, cs = [RNG.normal(size=DU)], [RNG.normal(size=DC)]
for l in range(L):
    us.append(As[l]@us[-1]+Bs[l]@cs[-1])
    cs.append(Cs[l]@us[-2]+Ds[l]@cs[-1])

def phi(l, j):
    product = np.eye(DC)
    for k in range(j, l):
        product = Ds[k] @ product
    return product

unrolled_errors = []
for l in range(L):
    u_next = As[l] @ us[l] + Bs[l] @ phi(l, 0) @ cs[0]
    for j in range(l):
        u_next += Bs[l] @ phi(l, j+1) @ Cs[j] @ us[j]
    unrolled_errors.append(maxerr(u_next, us[l+1]))

# Modulation output groups are selectable before materializing unused pairs.
NT, TE, HDIM = 4, 5, 6
temb = RNG.normal(size=(NT, TE))
activated = temb/(1+np.exp(-temb))
mw = RNG.normal(size=(3*6*HDIM, TE))
mb = RNG.normal(size=3*6*HDIM)
full_modulation = (activated @ mw.T + mb).reshape(NT, 3, 6*HDIM)
pairs = [(0, 0), (1, 2), (2, 1), (3, 0)]
select_errors = []
for t, m in pairs:
    sl = slice(m*6*HDIM, (m+1)*6*HDIM)
    direct = activated[t] @ mw[sl].T + mb[sl]
    select_errors.append(maxerr(direct, full_modulation[t, m]))

# Paired old-state Euler differs from updating A before evaluating V.
v_old, a_old, dtv, dta = 0.7, -0.4, 0.1, 0.2
fv = lambda v, a: 0.3*v+2*a
fa = lambda v, a: v-0.4*a
v_pair = v_old+dtv*fv(v_old, a_old)
a_pair = a_old+dta*fa(v_old, a_old)
v_gauss_seidel = v_old+dtv*fv(v_old, a_pair)

result = {
    'scope': 'independent Float64 toy equations; no H3 checkpoint, GPU, or production kernel execution',
    'dimensions': {'tokens': N, 'residual': D, 'heads': H, 'head_dim': DH, 'ffn_product': F},
    'positive_witnesses': {
        'last_layer_query_selection_max_abs_error': maxerr(selected, full[I]),
        'head_gather_commutation_max_abs_error': maxerr(head_full, head_first_gather),
        'attention_null_error_norm': float(np.linalg.norm(null_direction)),
        'attention_null_projected_writeback_norm': float(np.linalg.norm(projected_error)),
        'ffn_null_error_norm': float(np.linalg.norm(ff_null_direction)),
        'ffn_null_projected_writeback_norm': float(np.linalg.norm(ff_null_direction @ WD)),
        'fixed_content_and_modulation_key_error': maxerr(k0, k_ref),
        'video_qkv21_max_abs_error_after_audio_only_intervention': max(maxerr(a[vrows], b[vrows]) for a,b in zip(before,perturbed_before)),
        'context_elimination_max_abs_error': max(unrolled_errors),
        'modulation_pair_selection_max_abs_error': max(select_errors),
    },
    'adversarial_witnesses': {
        'removing_condition_KV_max_abs_error': maxerr(bad_removed_sources, full[I]),
        'fixed_content_new_modulation_key_difference': maxerr(k1, k0),
        'audio_KV21_change': max(maxerr(before[1][1], perturbed_before[1][1]), maxerr(before[2][1], perturbed_before[2][1])),
        'video_state_after_block21_change': maxerr(after[vrows], full[vrows]),
        'video_Q_block22_change': maxerr(old_qnext[vrows], new_qnext[vrows]),
        'new_audio_before_video_evaluation_difference': abs(v_gauss_seidel-v_pair),
    },
    'h3_dimension_arithmetic': {
        'adaln_weights_each_layer': 2688*96768,
        'adaln_weights_fifty_layers': 50*2688*96768,
        'bf16_bytes_per_time_modality_fifty_layers': 50*6*5376*2,
        'attention_nullity_lower_bound': 7168-5376,
        'ffn_nullity_lower_bound': 14336-5376,
    },
}
positive = result['positive_witnesses']
assert positive['last_layer_query_selection_max_abs_error'] < 1e-12
assert positive['head_gather_commutation_max_abs_error'] < 1e-12
assert positive['attention_null_projected_writeback_norm'] < 1e-12
assert positive['ffn_null_projected_writeback_norm'] < 1e-12
assert positive['fixed_content_and_modulation_key_error'] == 0
assert positive['video_qkv21_max_abs_error_after_audio_only_intervention'] == 0
assert positive['context_elimination_max_abs_error'] < 1e-12
assert positive['modulation_pair_selection_max_abs_error'] < 1e-12
assert all(v > 1e-6 for v in result['adversarial_witnesses'].values())
result['status'] = 'passed'
path = Path(__file__).with_name('causal-oracle-results.json')
path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
print(json.dumps(result, indent=2, ensure_ascii=False))
