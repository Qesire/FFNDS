"""Check the exact held-row joint loss with coupled heads and fixed current-ridge readers."""
import numpy as np


def check():
    rng = np.random.default_rng(1279)
    heads, p, rows, channels, out, columns = 4, 9, 11, 3, 12, 5
    penalty = .9
    selected, truth, history, readers, writers = [], [], [], [], []
    # Split a single shared output projection into the four row blocks used by real heads.
    projection = rng.normal(size=(heads*channels, out))
    output_gate = rng.uniform(.05,1,size=(out,))
    for h in range(heads):
        xp, xh = rng.normal(size=(p,columns)), rng.normal(size=(rows,columns))
        l = xh @ np.linalg.solve(xp.T@xp + penalty*np.eye(columns),xp.T)
        selected.append(rng.normal(size=(p+rows,channels)))
        history.append(rng.normal(size=(p+rows,channels)))
        truth.append(rng.normal(size=(p+rows,channels)))
        readers.append(l)
        writers.append(projection[h*channels:(h+1)*channels]*output_gate)

    def predictions(gamma):
        local = []
        for z,m,y,l,g in zip(selected,history,truth,readers,gamma):
            h = z[p:] + g*m[p:] + l @ (y[:p]-z[:p]-g*m[:p])
            local.append(np.concatenate((y[:p], h)))
        return sum((v-y)@j for v,y,j in zip(local,truth,writers))

    e0 = predictions(np.zeros(heads))
    np.testing.assert_array_equal(e0[:p],0)
    d = np.stack([((m[p:]-l@m[:p])@j).ravel() for m,l,j in zip(history,readers,writers)],axis=1)
    b = d.T @ e0[p:].ravel()
    gram = d.T @ d
    assert np.linalg.eigvalsh(gram).min() > 0
    total = np.vdot(e0,e0)
    for g in (np.ones(heads),rng.uniform(size=heads),np.zeros(heads)):
        error = predictions(g)
        np.testing.assert_array_equal(error[:p],0)
        np.testing.assert_allclose(error[p:].ravel(),e0[p:].ravel()+d@g,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(np.vdot(error,error),total + 2*b@g + g@gram@g)
    shared = np.clip(-b.sum()/gram.sum(),0,1)
    assert np.vdot(predictions(np.full(heads,shared)),predictions(np.full(heads,shared))) <= total+1e-9
    # Two independent output directions can each lower the loss in isolation and raise it together.
    z = np.array([1.,0.])
    a,b = np.array([-1.5,.1]),np.array([-1.5,-.1])
    np.testing.assert_allclose([np.vdot(v,v) for v in (z,z+a,z+b,z+a+b)],[1.,.26,.26,4.])
    assert np.linalg.det(np.stack((a,b)))!=0


if __name__ == "__main__":
    check()
    print("Verified the coupled held-row quadratic, the exact P overwrite, and the full-rank two-head counterexample.")
