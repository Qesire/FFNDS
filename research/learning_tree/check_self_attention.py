"""Synthetic float64 checks for 04_SELF_ATTENTION.md. Requires NumPy only."""
import numpy as np


def probabilities(scores):
    a = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return a / a.sum(axis=-1, keepdims=True)


def check():
    rng = np.random.default_rng(42)
    n, width, heads, compact = 8, 24, 2, 5
    dim = width // heads
    coords = np.indices((2, 2, 2)).reshape(3, n).T
    # The columns of B mix dynamic, static and constant coordinates.
    B = rng.normal(size=(width, compact))
    xi = rng.normal(size=(n, compact))
    xi[:, -1] = 1
    eps = 1e-6
    center = B - B.mean(axis=0)
    G = center.T @ center / width
    s, b, gate = rng.normal(size=(3, width))
    W = rng.normal(size=(3, width, width)) / np.sqrt(width)
    bias = rng.normal(size=(3, width))
    gamma = rng.normal(size=(2, width))
    Wo = rng.normal(size=(width, width)) / np.sqrt(width)
    bo = rng.normal(size=width)
    # Each axis occupies two complex pairs for D=12.
    angles = (coords[:, :, None] * np.array([1., .01])).reshape(n, dim // 2)
    rotation = np.exp(1j * angles)[:, None, :]

    def rotate(x):
        z = x.reshape(n, heads, dim)
        y = (z[..., ::2] + 1j * z[..., 1::2]) * rotation
        return np.stack((y.real, y.imag), axis=-1).reshape(z.shape)

    def run(z):
        residual = z @ B.T
        centered = residual - residual.mean(axis=1, keepdims=True)
        u = centered / np.sqrt((centered**2).mean(axis=1, keepdims=True) + eps) * (1+s) + b
        qkv = u @ W.transpose(0, 2, 1) + bias[:, None, :]
        normalized = qkv[:2] * gamma[:, None] / np.sqrt((qkv[:2]**2).mean(-1, keepdims=True) + eps)

        # Fold Q/K projection, bias and full-width squared norm into compact coordinates.
        denom = np.sqrt(np.einsum('ni,ij,nj->n', z, G, z) + eps)
        eta = np.column_stack([z / denom[:, None], np.ones(n)])
        A = W @ ((1+s)[:, None] * center)
        M = np.concatenate([A, (W @ b + bias)[..., None]], axis=-1)
        np.testing.assert_allclose(eta @ M.transpose(0, 2, 1), qkv, atol=1e-12, rtol=0)
        grams = M[:2].transpose(0, 2, 1) @ M[:2] / width
        norm = np.sqrt(np.einsum('ni,hij,nj->hn', eta, grams, eta) + eps)
        folded = (eta @ (gamma[..., None] * M[:2]).transpose(0, 2, 1)) / norm[..., None]
        np.testing.assert_allclose(folded, normalized, atol=1e-12, rtol=0)
        q, k = map(rotate, normalized)
        v = qkv[2].reshape(n, heads, dim)
        scores = np.einsum('ihd,jhd->hij', q, k) / np.sqrt(dim)
        p = probabilities(scores)
        context = np.einsum('hij,jhd->ihd', p, v)
        y = residual + gate * (context.reshape(n, width) @ Wo.T + bo)
        return q, k, v, scores, p, context, y

    changed = xi.copy()
    j = 2
    changed[j, 0] += 2
    q, k, v, scores, p, out, y = run(xi)
    q1, k1, v1, scores1, p1, out1, y1 = run(changed)
    ds = (np.einsum('ihd,jhd->hij', q1-q, k) +
          np.einsum('ihd,jhd->hij', q, k1-k) +
          np.einsum('ihd,jhd->hij', q1-q, k1-k)) / np.sqrt(dim)
    np.testing.assert_allclose(ds, scores1-scores, atol=1e-12, rtol=0)
    # Isolate the effect of reweighting and the effect of changing values.
    path = np.einsum('hij,jhd->ihd', p1-p, v)
    value = np.einsum('hij,jhd->ihd', p1, v1-v)
    delta = path + value
    np.testing.assert_allclose(delta, out1-out, atol=1e-12, rtol=0)
    dy = (changed-xi) @ B.T + gate * (delta.reshape(n, width) @ Wo.T)
    np.testing.assert_allclose(dy, y1-y, atol=1e-12, rtol=0)
    other = np.arange(n) != j
    np.testing.assert_allclose(ds[:, other][:, :, other], 0, atol=1e-12)
    ratio = p1[:, other][:, :, other] / p[:, other][:, :, other]
    assert np.ptp(ratio, axis=-1).max() < 1e-12
    assert np.max(abs(ds[:, j, other])) > 1e-3  # the edited query is an exception
    assert np.max(abs(dy[other])) > 1e-3
    np.testing.assert_allclose(probabilities(scores + 3), p, atol=1e-12, rtol=0)

    # Equal grouped scores require the log-count correction to preserve mass.
    group_v = np.array([[0.], [2.], [4.]])
    pooled = np.array([[1.], [4.]])
    exact = probabilities(np.array([[0., 0., 0.]])) @ group_v
    merged = probabilities(np.array([[np.log(2.), 0.]])) @ pooled
    np.testing.assert_allclose(exact, merged, atol=1e-12, rtol=0)
    assert abs((probabilities(np.zeros((1, 2))) @ pooled - exact).item()) > .4
    # Same mass, different internal weighting. A single mean V now fails.
    unequal = probabilities(np.log([[1.5, .5, 1.]])) @ group_v
    assert abs((unequal - merged).item()) > .3

    # A single score direction suffices to create a full-rank mixing matrix.
    rank_one = np.outer([0., 1., 2.], [0., 1., 2.])
    ranks = (int(np.linalg.matrix_rank(rank_one)), int(np.linalg.matrix_rank(probabilities(rank_one))))
    assert ranks == (1, 3)
    print("score/probability ranks", ranks)
    print("max context reconstruction error", np.abs(delta - (out1-out)).max())
    print("max residual reconstruction error", np.abs(dy - (y1-y)).max())
    print("max remaining weight ratio spread", np.ptp(ratio, axis=-1).max())


if __name__ == "__main__":
    check()
