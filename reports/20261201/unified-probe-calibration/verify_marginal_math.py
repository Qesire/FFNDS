"""Finite-dimensional checks of incremental information, shrinkage, and value-moment transport."""
import numpy as np


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=2e-11)


def test_probe_gain(rng):
    # Weighted finite population, centered after conditioning on inexpensive fixed design.
    size = 36
    w = rng.uniform(.2, 1, size=size)
    w /= w.sum()
    material = rng.standard_normal((size, 9))
    material -= w @ material
    y = material[:, :3]
    q = np.c_[material[:, 3:5], material[:, 3] + material[:, 4]]  # redundant candidate channels
    target = material[:, :6] @ rng.standard_normal((6, 4)) + material[:, 6:] @ rng.standard_normal((3, 4))

    def covariance(x, z):
        return x.T @ (w[:, None] * z)

    def residual(x, observed):
        return x - observed @ (np.linalg.pinv(covariance(observed, observed)) @ covariance(observed, x))

    t, u = residual(target, y), residual(q, y)
    schur = covariance(t, u) @ np.linalg.pinv(covariance(u, u)) @ covariance(u, t)
    target_after = residual(target, np.c_[y, q])
    equal(covariance(t, t) - covariance(target_after, target_after), schur)
    assert np.linalg.eigvalsh(schur).min() > -1e-10


def test_profile(rng):
    x = rng.normal(size=(64, 32))
    x[:, 0] = 1.
    x[:, 2] = 1.2*x[:, 1]
    lam = 6.4
    gram = x.T @ x + lam*np.eye(32)
    a = np.eye(64) - x @ np.linalg.solve(gram, x.T)
    equal(a, lam*np.linalg.inv(x@x.T + lam*np.eye(64)))
    m = rng.normal(size=(64, 8))
    m += x @ rng.normal(size=(32, 8))
    assert np.linalg.norm(a @ a - a) > .1  # the ridge residual operator is not an orthogonal projection
    y = .4*m + .1*rng.normal(size=m.shape)
    mm, my = np.vdot(m, a @ m), np.vdot(m, a @ y)
    gain = np.clip(my/mm, 0., 1.)

    def loss(g):
        v = y - g*m
        coeff = np.linalg.solve(gram, x.T @ v)
        objective = np.linalg.norm(v - x @ coeff)**2 + lam*np.linalg.norm(coeff)**2
        equal(objective, np.vdot(v, a @ v))
        return objective

    assert 0 < gain < 1
    for g in (0, .25, .5, .75, 1):
        equal(loss(g) - loss(gain), mm*(g-gain)**2)
    for target, expected in ((-m, 0.), (2*m, 1.)):
        equal(np.clip(np.vdot(m, a @ target)/mm, 0., 1.), expected)
    target = rng.normal(size=(64, 8))
    projection = rng.normal(size=(8, 5))
    readout = rng.normal(size=(13, 64))
    equal(readout @ (target @ projection), (readout @ target) @ projection)


def test_transport_and_scramble(rng):
    p, channels = 64, 8
    rho = rng.uniform(.1, .7, size=(p, 1))
    old, current = rng.normal(size=(2, p, channels))  # standardized selected outputs
    c = rng.normal(size=(p, channels))
    mu_a, mu_s = rng.normal(size=(2, channels))
    sig_a, sig_s = rng.uniform(.3, 2, size=(2, channels))
    z_s = current*sig_s + mu_s
    # A fixed retained probability and a fixed uncentered tail are the frozen-coordinate comparator.
    tail_a = rho*mu_a + c*sig_a
    b_frozen = (1-rho)*z_s + tail_a
    b_current = (1-rho)*z_s + rho*mu_s + c*sig_s
    equal(b_current-b_frozen, rho*(mu_s-mu_a) + c*(sig_s-sig_a))
    r = c-rho*old
    fake_mass = rho[np.roll(np.arange(p), 1)]
    fake_c = r + fake_mass*old
    equal(fake_c - fake_mass*old, r)
    equal(((c-rho*current) - (fake_c-fake_mass*current))*sig_s,
          (rho-fake_mass)*(old-current)*sig_s)


def test_conditional_ffn(rng):
    p, h, d, m = 14, 19, 7, 5
    z = rng.normal(size=(p+h, 6))
    kernel = z @ z[:p].T/6
    A = kernel[:p]+np.eye(p)
    modes = rng.normal(size=(m, p+h, d))
    obs = rng.normal(size=(p, d))

    def fit(field):
        probes = field[:, :p]
        weighted = np.stack([np.linalg.solve(A, s) for s in probes])
        G = np.einsum("mpd,ipd->mi", weighted, probes)
        b = np.einsum("mpd,pd->m", weighted, obs)
        g = np.linalg.solve(G, b)
        leftover = obs - np.einsum("m,mpd->pd", g, probes)
        obj = np.vdot(leftover, np.linalg.solve(A, leftover))
        pred = np.einsum("m,mhd->hd", g, field[:, p:]) + .5*kernel[p:] @ np.linalg.solve(A, leftover)
        return pred, obj, g, G, weighted

    full, loss, g, G, _ = fit(modes)
    for j in range(m):
        base = np.delete(modes, j, axis=0)
        held, other_loss, _, gram, basis_weighted = fit(base)
        weights = np.linalg.solve(gram, np.einsum("mpd,pd->m", basis_weighted, modes[j, :p]))
        u = modes[j] - np.einsum("m,mnd->nd", weights, base)
        equal(other_loss-loss, g[j]**2/np.linalg.inv(G)[j, j])
        equal(full-held, g[j]*(u[p:] - .5*kernel[p:] @ np.linalg.solve(A, u[:p])))


if __name__ == "__main__":
    rng = np.random.default_rng(20261201)
    test_probe_gain(rng)
    test_profile(rng)
    test_transport_and_scramble(rng)
    test_conditional_ffn(rng)
    print("Verified probe marginal risk, profiled gains, FFN mode deletion and value-moment transport.")
