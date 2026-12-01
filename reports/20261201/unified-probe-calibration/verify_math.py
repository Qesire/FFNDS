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


if __name__ == "__main__":
    rng = np.random.default_rng(20261201)
    ffn_and_probes(rng)
    attention_history(rng)
    compact_readout(rng)
    print("Verified the FFN omission, residualized base change, attention transport and compact fits.")
