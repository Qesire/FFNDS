"""Finite-dimensional checks of the identities in UNIFIED_RECOVERY and WAN21_COMPACT."""
import numpy as np


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=2e-12)


def ffn_and_probes(rng):
    u0, u1 = rng.normal(size=(2, 32, 5))
    w1 = rng.normal(size=(5, 12))
    w2 = rng.normal(size=(12, 7))
    b = rng.normal(size=12)
    z0, z1 = u0 @ w1 + b, u1 @ w1 + b

    def gelu(z):
        return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))

    h0, h1 = gelu(z0), gelu(z1)
    beta = rng.normal(size=12)
    selected = np.arange(12) % 3 == 0
    other = ~selected
    folded = (w1[:, other] * beta[other]) @ w2[other]
    base = h0 @ w2 + (u1 - u0) @ folded + (h1 - h0)[:, selected] @ w2[selected]
    y = h1 @ w2
    e = h1 - h0 - (z1 - z0) * beta
    check(y - base, e[:, other] @ w2[other])

    # A fixed cross-position readout need not reconstruct every change of base.
    probe = np.arange(0, len(base), 4)
    held = np.setdiff1d(np.arange(len(base)), probe)
    readout = rng.normal(size=(len(held), len(probe)))
    delta = rng.normal(size=base.shape)
    original = base[held] + readout @ (y - base)[probe]
    corrected = (base + delta)[held] + readout @ (y - base - delta)[probe]
    effect = delta[held] - readout @ delta[probe]
    check(corrected - original, effect)
    j = rng.normal(size=(7, 4))
    error = (original - y[held]) @ j
    d = effect @ j
    check(np.sum(error**2) - np.sum((error + d)**2), -2 * np.sum(error * d) - np.sum(d**2))

    # Reduced-rank fit of the measured downstream target with a fixed metric.
    x = rng.normal(size=(24, 7))
    target = rng.normal(size=(24, 5))
    gram = x.T @ x + .2 * np.eye(7)
    eig, vec = np.linalg.eigh(gram)
    root = (vec * np.sqrt(eig)) @ vec.T
    invroot = (vec / np.sqrt(eig)) @ vec.T
    u, s, vh = np.linalg.svd(invroot @ x.T @ target, full_matrices=False)
    w = invroot @ (u[:, :3] * s[:3]) @ vh[:3]
    check(np.linalg.norm(root @ w - invroot @ x.T @ target)**2, np.sum(s[3:]**2))


def attention_history(rng):
    full = rng.uniform(0.1, 1, size=(9, 15))
    full /= full.sum(axis=1, keepdims=True)
    v = rng.normal(size=(15, 6))
    kept = np.arange(15) % 3 != 0
    mass = full[:, ~kept].sum(1, keepdims=True)
    selected = full[:, kept] @ v[kept] / (1 - mass)
    mu, sigma = v.mean(0), v.std(0)
    centered = full[:, ~kept] @ ((v[~kept] - mu) / sigma)
    check(full @ v, (1 - mass) * selected + mass * mu + centered * sigma)
    scale = rng.uniform(0.1, 2, 6)
    shift = rng.normal(size=6)
    v3 = v * scale + shift
    w3 = full.copy()
    w3[:, kept] = w3[:, kept][:, ::-1]
    z3 = w3[:, kept] @ v3[kept] / (1 - mass)
    check(w3 @ v3, (1 - mass) * z3 + mass * v3.mean(0) + centered * v3.std(0))
    check((w3 @ v3 - z3) - (full @ v - selected) * scale,
          -mass * (z3 - (selected * scale + shift)))
    for w, z, residual in [([.6, .2, .2], .5, .7), ([.2, .6, .2], 1.5, .5)]:
        values = np.array([0., 2., 4.])
        check(np.dot(w[:2], values[:2]) / .8, z)
        check(np.dot(w, values) - z, residual)


def compact_readout(rng):
    probes, features, channels = 64, 31, 8
    x = rng.normal(size=(probes, features))
    prior = rng.normal(size=(features, channels))
    history = x @ prior + rng.normal(size=channels)
    y = rng.normal(size=(probes, channels))
    mc, yc = history - history.mean(0), y - y.mean(0)
    energy = np.sum(mc**2)
    a = (np.sum(mc * yc) + .1 * energy) / (1.1 * energy)
    bias = y.mean(0) - a * history.mean(0)
    error = bias + a * history - y
    check(error.sum(0), np.zeros(channels))
    check(np.sum(history * error) + .1 * energy * (a - 1), 0)
    innovation = y - history
    check(a, 1 + np.sum(mc * (innovation - innovation.mean(0))) / (1.1 * energy))
    # If P sees a constant, the production tie break is a=0 even if H varies.
    history_constant = np.ones_like(history)
    check(np.sum((history_constant - history_constant.mean(0))**2), 0)
    check((y - y.mean(0)).sum(0), np.zeros(channels))
    xc = x - x.mean(0)
    gram = xc.T @ xc
    eta = max(1e-8, .1 * np.trace(gram) / features)
    w = prior + np.linalg.solve(gram + eta * np.eye(features), xc.T @ (yc - xc @ prior))
    check(xc.T @ (xc @ w - yc) + eta * (w - prior), np.zeros_like(w))


def probe_coverage_and_nested_history(rng):
    """Test held-row identifiability and the value of history after current observations."""
    features = rng.normal(size=(23, 4))
    probes = np.arange(0, 23, 3)
    held = np.setdiff1d(np.arange(23), probes)
    transfer = features[held] @ np.linalg.pinv(features[probes])
    coefficients = rng.normal(size=(4, 5))
    noise = rng.normal(size=(23, 5))
    residual = features @ coefficients + noise
    check(transfer @ residual[probes] - residual[held],
          transfer @ noise[probes] - noise[held])

    # Two possible worlds agree on every measured row and differ on a held row.
    hidden = np.zeros_like(residual)
    hidden[held[0], 0] = 1
    check((residual + hidden)[probes], residual[probes])
    assert not np.allclose((residual + hidden)[held], residual[held])

    # Axes are current observation, extra history, repeated outcomes and output channel.
    weights = rng.uniform(.1, 2., size=(4, 3, 5, 1))
    weights /= weights.sum()
    target = rng.normal(size=(4, 3, 5, 7))
    target += rng.normal(size=(4, 3, 1, 7))
    mean_current = (weights * target).sum((1, 2), keepdims=True) / weights.sum((1, 2), keepdims=True)
    mean_full = (weights * target).sum(2, keepdims=True) / weights.sum(2, keepdims=True)
    error_current = np.sum(weights * (target - mean_current) ** 2)
    error_full = np.sum(weights * (target - mean_full) ** 2)
    value = np.sum(weights * (mean_full - mean_current) ** 2)
    check(error_current - error_full, value)
    assert value > 0
    # Even when the true extra information is useful, a fitted increment can point the wrong way.
    wrong_direction = 2 * mean_current - mean_full
    check(np.sum(weights * (target - wrong_direction) ** 2) - error_current, 3 * value)


def folded_slopes_after_probes(rng):
    """Build design columns in output space, then check the normal equations after refitting probes."""
    n, hidden, outputs = 24, 6, 4
    x_old, x_new = rng.normal(size=(2, n, hidden))

    def even_part(x):
        return .5 * x * np.tanh(np.sqrt(2 / np.pi) * (x + .044715 * x ** 3))

    check(even_part(x_new), even_part(-x_new))
    dx = x_new - x_old
    dh = .5 * dx + even_part(x_new) - even_part(x_old)
    beta_independent = np.sum(dx * dh, axis=0) / np.sum(dx ** 2, axis=0)
    check(beta_independent, .5 + np.sum(dx * (even_part(x_new) - even_part(x_old)), axis=0) /
          np.sum(dx ** 2, axis=0))
    directions = rng.normal(size=(hidden, outputs))
    contributions = np.einsum("nj,jd->ndj", dx, directions)
    design = contributions.reshape(n * outputs, hidden)
    check(design.T @ design, (dx.T @ dx) * (directions @ directions.T))

    probe = np.arange(0, n, 4)
    hold = np.setdiff1d(np.arange(n), probe)
    readout = rng.normal(size=(len(hold), len(probe))) / np.sqrt(len(probe))
    gate = rng.normal(size=(len(hold), outputs))

    def measured(value):
        acted = gate * (value[hold] - readout @ value[probe])
        return np.concatenate((acted.ravel(), np.diff(acted, axis=0).ravel()))

    native_change = dh @ directions
    target = measured(native_change)
    columns = np.column_stack([measured(contributions[:, :, j]) for j in range(hidden)])
    beta, *_ = np.linalg.lstsq(columns, target, rcond=None)
    check(columns.T @ (columns @ beta - target), np.zeros(hidden))
    check(target - columns @ beta, measured(native_change - (dx * beta) @ directions))
    assert np.linalg.norm(target - columns @ beta) < np.linalg.norm(target - columns @ beta_independent)
    remaining = target - columns @ beta_independent
    increment = columns[:, 0] * .25
    check(remaining @ remaining - (remaining - increment) @ (remaining - increment),
          2 * (remaining @ increment) - increment @ increment)


if __name__ == "__main__":
    rng = np.random.default_rng(20261201)
    ffn_and_probes(rng)
    attention_history(rng)
    compact_readout(rng)
    probe_coverage_and_nested_history(rng)
    folded_slopes_after_probes(rng)
    print("Verified FFN and attention identities, Compact fits, probe coverage, history value and folded slopes.")
