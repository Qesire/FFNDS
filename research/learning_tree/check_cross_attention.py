"""FP64 replay of SeetheTruth's nd_wan_i2v_self_cross and its cache controls.

Run alongside check_portal_attention.py. No JavaScript result is read.
"""
import numpy as np
from check_portal_attention import seed, run, close


def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def cross(residual, text):
    return read_text(run(residual)['r'], text)


def read_text(r, text):
    n = (r - r.mean(1, keepdims=True)) / np.sqrt(r.var(1, keepdims=True) + 1e-6)
    u = n * (1 + .17 * seed(1, 51)) + .08 * seed(1, 52)
    def linear(x, j):
        return x @ (.23 * seed(6, 61 + j)) + seed(1, 71 + j)
    def rms(x, j):
        return (1 + .12 * seed(1, 53 + j)) * x / np.sqrt((x*x).mean(1, keepdims=True) + 1e-6)
    q, k, v = rms(linear(u, 0), 0), rms(linear(text, 1), 1), linear(text, 2)
    s = q @ k.T / np.sqrt(6)
    p = softmax(s)
    z = p @ v
    y = linear(z, 3)
    return dict(r=r, u=u, q=q, k=k, v=v, s=s, p=p, z=z, y=y, g=r+y)


def check_scope(x, c, original):
    """Cut the video path on either side of self-attention."""
    def changed(d):
        return np.max(abs(d), axis=1) > 1e-10

    for j in range(len(x)):
        before = x.copy()
        before[j, 0] += 2
        spread = cross(before, c)
        # Exact scope in this seeded example, not an assumption about trained weights.
        assert changed(spread['q'] - original['q']).all()
        assert changed(spread['g'] - original['g']).all()
        entering = original['r'].copy()
        entering[j, 0] += 2
        local = read_text(entering, c)
        only_j = np.arange(len(x)) == j
        for key in ('q', 'p', 'z', 'y', 'g'):
            assert np.array_equal(changed(local[key] - original[key]), only_j)
        for key in ('k', 'v'):
            close(local[key], original[key])
            close(spread[key], original[key])
    updated = c.copy()
    updated[1, 0] += 2
    other = read_text(original['r'], updated)
    close(other['q'], original['q'])
    assert changed(other['g'] - original['g']).all()
    print('Passed video edits before/after self-attention and shared text edit')


def check():
    x, c = seed(8, 4), seed(4, 60)
    a = cross(x, c)
    check_scope(x, c, a)
    w = .23 * seed(6, 64)
    count = 0
    for j in range(8):
        for t in range(4):
            for mode in ('video', 'row', 'text', 'both'):
                u, v = x.copy(), c.copy()
                if mode in ('video', 'both'):
                    u[j, 0] += 2
                if mode == 'row':
                    u[j] += 2
                if mode in ('text', 'both'):
                    v[t, 0] += 2
                b = cross(u, v)
                if mode in ('video', 'row'):
                    close(a['k'], b['k'])
                    close(a['v'], b['v'])
                if mode == 'text':
                    close(a['r'], b['r'])
                    close(a['q'], b['q'])
                if mode == 'row':
                    close(a['p'], b['p'])
                    close(b['g'] - a['g'], u - x)
                # Intermediate branch uses the new query and old text table.
                h = softmax(b['q'] @ a['k'].T / np.sqrt(6))
                query = (h - a['p']) @ a['v']
                key = (b['p'] - h) @ a['v']
                value = b['p'] @ (b['v'] - a['v'])
                close(query + key + value, b['z'] - a['z'])
                close((query + key + value) @ w, b['y'] - a['y'])
                close((b['r'] - a['r']) + (b['y'] - a['y']), b['g'] - a['g'])
                ds = b['s'] - a['s']
                shift = np.log((a['p'] * np.exp(ds)).sum(1, keepdims=True))
                close(np.log(b['p'] / a['p']), ds - shift)
                dr, dy, dg = (b[k] - a[k] for k in ('r', 'y', 'g'))
                close((dg**2 - dr**2).sum(1), (2*dr*dy + dy**2).sum(1))
                if mode in ('video', 'row'):
                    tv = np.abs(b['p'] - a['p']).sum(1) / 2
                    assert np.all(tv <= np.tanh(np.ptp(ds, axis=1)/4) + 1e-12)
                    err = abs(b['y'] - a['y'])
                    assert np.all(err <= tv[:, None] * np.ptp(a['v'] @ w, axis=0) + 1e-12)
                count += 1

    # The last entry is a representative of m *identical visible* entries.
    # Also check the uneven case, where averaging projected rows can fail.
    for m in (1, 2, 16, 448, 511):
        s = np.repeat(a['s'], [1, 1, 1, m], axis=1)
        v = np.repeat(a['v'], [1, 1, 1, m], axis=0)
        compact = a['s'].copy()
        compact[:, -1] += np.log(m)
        close(softmax(s) @ v, softmax(compact) @ a['v'])
        if m > 1:
            assert np.max(abs(softmax(s) @ v - a['z'])) > 1e-4
    skew = s.copy()
    skew[:, -1] += 2
    assert np.max(abs(softmax(skew) @ v - softmax(compact) @ a['v'])) > 1e-7
    print(count, 'paired interventions and 5 multiplicities passed')
    for mode in ('video', 'text', 'both'):
        u, v = x.copy(), c.copy()
        if mode != 'text':
            u[2, 0] += 2
        if mode != 'video':
            v[1, 0] += 2
        b = cross(u, v)
        h = softmax(b['q'] @ a['k'].T / np.sqrt(6))
        print(mode, 'delta G15, readout, projected, G17',
              *[round((b[k]-a[k])[0, 2], 10) for k in ['r','z','y','g']])
        print('cache error KV, old output', ((h @ a['v'] - b['z']) @ w)[0,2], (a['y']-b['y'])[0,2])
        if mode == 'video':
            dr, dy, dg = ((b[k] - a[k])[0] for k in ('r', 'y', 'g'))
            tau = np.log(a['p'][0] @ np.exp((b['s'] - a['s'])[0]))
            assert (abs(dg) < abs(dr)).sum() == 4 and dg @ dg > dr @ dr
            print('log denominator change, row norms and squared terms', tau,
                  np.linalg.norm(dr), np.linalg.norm(dg), 2*dr @ dy, dy @ dy)
            for k in ('r','u','q','s','p','z','y','g'):
                print(k, a[k][0].round(7), b[k][0].round(7))
            print('v2',a['v'][:,2], 'delta by text', (b['p']-a['p'])[0]*a['v'][:,2])
            print('by channel', (b['z']-a['z'])[0]*w[:,2])
            print('bounds', np.ptp((b['s']-a['s'])[0]), np.ptp((a['v'] @ w)[:,2]), .5*abs(b['p']-a['p'])[0].sum())

if __name__ == '__main__':
    check()
