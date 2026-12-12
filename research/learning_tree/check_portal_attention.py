"""Independent NumPy replay of lesson 04's 8-token, 6-channel example.

Seed rule and parameters: Qesire/SeetheTruth@eb94997, nd_tensor.js seedTensor
and learning_lab.js nd_wan_adaln_self_gated + nd_wan_qkv_fullwidth_attention.
Consumes no precomputed portal outputs as inputs. All arithmetic is float64.
"""
from itertools import product

import numpy as np


def seed(rows, key):
    # Drop the two leading singleton axes only after accounting for their phases.
    row, col = np.indices((rows, 6)) + 1
    phase = key * .37 + 2 * .43 + 3 * .43 + row * 4 * .43 + col * 5 * .43
    return .8 * np.sin(phase)


def run(residual, rotate=True, gate_factor=1):
    eps = 1e-6
    mean = residual.mean(-1, keepdims=True)
    n = (residual - mean) / np.sqrt(residual.var(-1, keepdims=True) + eps)
    shift, scale, gate = (seed(8, 31 + k) + z * seed(1, 40 + k)
                          for k, z in enumerate((.11, .08, .16)))
    u = n * (1 + scale) + shift
    q, k, v = (u @ (.25 * seed(6, 5 + 2*l)) + seed(1, 10 + l) for l in range(3))
    angles = np.array(list(product(range(2), repeat=3))) * int(rotate)

    def prepare(z, key):
        y = z * (1 + .18 * seed(1, key)) / np.sqrt((z*z).mean(-1, keepdims=True) + eps)
        return (y[:, ::2] + 1j * y[:, 1::2]) * np.exp(1j * angles)

    scores = (prepare(q, 13).conj() @ prepare(k, 14).T).real / np.sqrt(6)
    mass = np.exp(scores)
    p = mass / mass.sum(-1, keepdims=True)
    out = p @ v
    w = .25 * seed(6, 15)
    y = out @ w + seed(1, 16)
    g = gate * gate_factor
    return dict(n=n, u=u, s=scores, p=p, v=v, out=out, w=w, y=y, g=g, r=residual + g*y)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


def check():
    src = seed(8, 4)
    edited = src.copy()
    edited[2, 0] += 2
    a, b = run(src), run(edited)
    i, j, d = 0, 2, 2
    dp, dv = b["p"] - a["p"], b["v"] - a["v"]
    w_first, v_second = dp @ a["v"], b["p"] @ dv
    v_first, w_second = a["p"] @ dv, dp @ b["v"]
    delta = b["out"] - a["out"]
    close(w_first + v_second, delta)
    close(v_first + w_second, delta)
    close(w_second - w_first, dp @ dv)
    close(v_second - v_first, dp @ dv)
    rows = np.arange(8) != j
    local = dp[rows, j, None] * (a["v"][j] - a["out"][rows]) / (1 - a["p"][rows, j, None])
    close(local, w_first[rows])
    contributions = delta[:, :, None] * a["w"][None, :, :]
    projection = contributions.sum(1)
    close(projection, b["y"] - a["y"])
    bypass = edited - src
    dr = b["r"] - a["r"]
    close(dr, bypass + projection * a["g"])
    close([a["p"][i,j], b["p"][i,j], w_first[i,d], v_second[i,d], projection[i,d], dr[i,d]],
          [.03212997550433, .14364896582740, -.07471349637774, .14227528123300,
           .00363678377225, -.00118349264827])
    # An identical edit to all channels passes only through the residual.
    shifted = src.copy()
    shifted[j] += 2
    close(run(shifted)["r"] - a["r"], shifted - src)
    for rotate, factor in product((True, False), (1, 0, -1)):
        ref, alt = run(src, rotate, factor), run(edited, rotate, factor)
        without_gate = run(edited, rotate, 1)["r"] - run(src, rotate, 1)["r"] - bypass
        close(alt["r"] - ref["r"], bypass + factor * without_gate)
        if not rotate:
            close(alt["s"][i,j], 2.59752461823684)
    # Horizontal pair 2,3. Exact pooled values depend on the query.
    m = np.exp(b["s"])
    mass = m[:, 2:4].sum(1, keepdims=True)
    representative = (m[:, 2:4] @ b["v"][2:4]) / mass
    remaining = [0,1,4,5,6,7]
    close((mass * representative + m[:, remaining] @ b["v"][remaining]) /
          m.sum(1, keepdims=True), b["out"])
    assert np.ptp(representative[:,d]) > .01
    print("p[0,2]", a["p"][i,j], b["p"][i,j])
    print("weights then values", w_first[i,d], v_second[i,d])
    print("values then weights", v_first[i,d], w_second[i,d])
    print("source contributions", contributions[i,:,d])
    print("projected, gate, residual", projection[i,d], a["g"][i,d], dr[i,d])


if __name__ == "__main__":
    check()
