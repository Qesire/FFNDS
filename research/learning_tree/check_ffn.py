"""Lesson 06. Synthetic FP64 continuations of lesson 05's G17, with no model weights.

Run from this directory with Python and NumPy. Weight shapes follow nn.Linear.
The paired channels are constructed witnesses, not a model of their prevalence.
"""
import numpy as np

from check_cross_attention import cross
from check_portal_attention import close, seed


def gelu(z):
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))


def modulate(g):
    n = (g - g.mean(-1, keepdims=True)) / np.sqrt(g.var(-1, keepdims=True) + 1e-6)
    return n * (1 + 0.2 * seed(1, 81)) + 0.1 * seed(1, 82)


def witness(g):
    """Set up one fixed FFN using horizontal neighbours A, B only at construction."""
    a, b = modulate(g)[:2]
    # First four units at A: two with opposite writes, a small and a large unit.
    w1 = 0.25 * seed(8, 83)
    bias1 = np.empty(8)
    bias1[:4] = [4, 4, 1, 6] - w1[:4] @ a
    # Two more pairs read t,-t. Set t(A)=1 and t(B)=+1 or -1 with a linear map.
    d = b - a
    for j, target_b in ((4, 1), (6, -1)):
        w1[j] += (target_b - 1 - w1[j] @ d) * d / (d @ d)
        bias1[j] = 1 - w1[j] @ a
        w1[j+1], bias1[j+1] = -w1[j], -bias1[j]
    e = np.eye(6)
    w2 = np.stack([e[1], -e[1], e[2], e[0], e[3], -e[3], e[3], -e[3]], axis=1)
    bias2 = 0.1 * seed(1, 84)
    return w1, bias1, w2, bias2


def forward(g, weights, gate, remove=()):
    w1, b1, w2, b2 = weights
    u = modulate(g)
    z = u @ w1.T + b1
    h = gelu(z)
    h[:, list(remove)] = 0
    y = h @ w2.T + b2
    return dict(u=u, z=z, h=h, y=y, out=g + gate * y)


def shared_scale(x):
    """Toy signed quantizer for one group, deliberately not the HiF4 format."""
    scale = np.max(np.abs(x)) / 3
    return scale * np.rint(x / scale) if scale else np.zeros_like(x)


def check():
    fifth = cross(seed(8, 4), seed(4, 60))
    g = fifth['g']
    weights = witness(g)
    w1, _, w2, _ = weights
    gate = np.array([0.05, 1, 1, 1, -0.25, 0.6])
    ref = forward(g, weights, gate)
    norm = np.linalg.norm

    # Put A's projected text update on both residuals, then copy *all* of G17.
    r = fifth['r'][:2]
    same_text = r + fifth['y'][0]
    response = forward(same_text, weights, gate)['y'] - forward(r, weights, gate)['y']
    close(same_text[1] - same_text[0], r[1] - r[0])
    assert norm(response[0] - response[1]) > 1e-6
    copied = forward(g[[0, 0]], weights, gate)
    for value in copied.values():
        close(value[0], value[1])
    print('G17 | Copying the text update and copying the whole state differ.')

    # Equal-size edits of G17 at position A, holding everything else fixed.
    c = g[0] - g[0].mean()
    tangent = np.roll(c, 1)
    tangent -= (tangent @ c) * c / (c @ c)
    tangent /= norm(tangent)
    shift = np.ones_like(c) / np.sqrt(c.size)
    close([norm(shift), norm(tangent), tangent.mean(), tangent @ c], [1, 1, 0, 0])
    edited = g.copy()
    edited[0] += shift
    flat = forward(edited, weights, gate)
    for stage in ('u', 'z', 'h', 'y'):
        close(flat[stage], ref[stage])
    close(flat['out'] - ref['out'], edited - g)
    edited[0] = g[0] + tangent
    turned = forward(edited, weights, gate)
    for stage in ref:
        close(turned[stage][1:], ref[stage][1:])
        assert norm(turned[stage][0] - ref[stage][0]) > 1e-6
    print('G18 | Constant shift survives only in the residual. A tangent edit reaches W1.')

    def removed(*indices, gamma=gate):
        # Re-run the whole FFN, then independently reconstruct the missing write.
        reference = forward(g, weights, gamma)
        alternate = forward(g, weights, gamma, indices)
        delta = reference['out'] - alternate['out']
        close(delta, (ref['h'][:, indices] @ w2[:, indices].T) * gamma)
        return delta

    close(ref['z'][0, :4], [4, 4, 1, 6])
    assert ref['h'][0, 3] > ref['h'][0, 2] > 0
    assert norm(removed(3)[0]) < norm(removed(2)[0])
    opened = gate.copy()
    opened[0] = 1
    assert norm(removed(3, gamma=opened)[0]) > norm(removed(2, gamma=opened)[0])
    close(removed(0, 1), removed(0) + removed(1))
    close(removed(0, 1)[0], 0)
    assert norm(removed(0)[0]) > 1 and norm(removed(1)[0]) > 1
    assert norm(removed(0, 1)[1]) > 1e-6
    print('G19 | Larger activation, smaller write. Two deletions cancel at A but not B.')

    together = removed(4, 5)[:2]
    apart = removed(6, 7)[:2]
    close(ref['z'][:2, 4:], [[1, -1, 1, -1], [1, -1, -1, 1]])
    close(ref['h'][:, 4::2] - ref['h'][:, 5::2], ref['z'][:, 4::2])
    close(norm(together, axis=1), [1, 1])
    close(norm(apart, axis=1), [1, 1])
    close(norm(together[1] - together[0]), 0)
    close(norm(apart[1] - apart[0]), 2)
    print('G20 | Equal position errors. Neighbour difference error is 0 or 2.')

    # Reconstruct a finite change with known endpoints. Reuse the new gate.
    now = gate[::-1]
    du = turned['u'] - ref['u']
    dz = du @ w1.T
    close(dz, turned['z'] - ref['z'])
    dh = turned['h'] - ref['h']
    slope = np.divide(dh, dz, out=np.zeros_like(dh), where=dz != 0)
    dy = (dz * slope) @ w2.T
    close(ref['y'] + dy, turned['y'])
    replay = forward(edited, weights, now)
    close(replay['out'] - ref['out'],
          edited - g + now * dy + (now - gate) * ref['y'])
    assert norm((now - gate) * ref['y']) > 0
    print('Cache | The reconstructed FFN output uses the current gate.')

    # A deletion before the scale reduction can change surviving channels.
    block = ref['h'][0, :4]
    keep = np.array([1, 1, 1, 0])
    before = shared_scale(block * keep)
    after = shared_scale(block) * keep
    assert np.any(before[:3] != after[:3])
    assert norm(((before - after) @ w2[:, :4].T) * gate) > 0
    print('Q2 toy | Removing the same channel before and after quantization differs.')


if __name__ == '__main__':
    check()
