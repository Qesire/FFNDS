"""Numerically check normalized transport, its identifiability counterexample and refitted gain."""
import numpy as np


def same(lhs, rhs):
    np.testing.assert_allclose(lhs,rhs,atol=8e-12,rtol=2e-12)


def decompose(weights, values, kept):
    mu, sigma = values.mean(0), values.std(0)
    inv = np.divide(1.,sigma,out=np.zeros_like(sigma),where=sigma>1e-12)
    rho = weights[:,~kept].sum(1,keepdims=True)
    z_out = weights[:,kept] @ values[kept] / (1-rho)
    z = (z_out-mu)*inv
    c = weights[:,~kept] @ ((values[~kept]-mu)*inv)
    full = weights @ values
    same(full, (1-rho)*z_out + rho*mu + c*sigma)
    same((full-z_out)*inv, c-rho*z)
    return full,z_out,rho,z,c,sigma


def soft_weights(rng, shape):
    w=rng.uniform(.01,1,shape)
    return w/w.sum(1,keepdims=True)


def test_identifiability():
    v=np.array([[0.],[2.],[1.]])
    kept=np.array([True,True,False])
    for rho, goal in ((.2,-.1),(.6,-.3)):
        old=np.array([[(1-rho)*.5,(1-rho)*.5,rho]])
        new=np.array([[(1-rho)*.25,(1-rho)*.75,rho]])
        f2,z2,p2,_,c2,_=decompose(old,v,kept)
        f3,z3,_,_,_,sig=decompose(new,v,kept)
        same(f2-z2,0.)
        same(f3-z3,goal)
        same(f3,(1-p2)*z3+p2*v.mean(0)+c2*sig)


def test_drift_and_compression(rng):
    n,k,d=90,23,7
    kept=np.arange(k)%3==1
    val2=rng.normal(size=(k,d));val3=rng.normal(size=(k,d))
    val2[:,-1]=1.;val3[:,-1]=5.
    _,_,p2,z2,c2,_=decompose(soft_weights(rng,(n,k)),val2,kept)
    o3,out3,p3,z3,c3,sig=decompose(soft_weights(rng,(n,k)),val3,kept)
    same((c3-p3*z3)-(c2-p2*z2), (c3-c2)-(p3-p2)*z3-p2*(z3-z2))
    x=np.column_stack((np.ones(n),rng.normal(size=(n,31))))
    probe=np.arange(64);hold=np.arange(64,n)
    x_p=x[probe]
    gram=x_p.T@x_p+len(probe)*.1*np.eye(32)
    # Shared basis/ridge makes solving all 129 output columns a single linear readout.
    pred=x@np.linalg.solve(gram,x_p.T@np.column_stack((c2[probe],p2[probe])))
    chat,phat=pred[:,:-1],np.clip(pred[:,-1:],0,1)
    base=(1-phat)*out3+phat*val3.mean(0)+chat*sig
    same(o3-base,(c3-chat)*sig-(p3-phat)*(out3-val3.mean(0)))
    raw=out3+(x@np.linalg.solve(gram,x_p.T@(c2-p2*z2)[probe]))*sig
    ell=x[hold]@np.linalg.solve(gram,x_p.T)
    inc=base-raw
    delta=inc[hold]-ell@inc[probe]
    recovered_raw=raw[hold]+ell@(o3-raw)[probe]
    recovered=base[hold]+ell@(o3-base)[probe]
    same(recovered-recovered_raw,delta)
    j=rng.normal(size=(d,4))
    err=(recovered_raw-o3[hold])@j;dv=delta@j
    same(np.sum(err**2)-np.sum((err+dv)**2),-2*np.sum(err*dv)-np.sum(dv**2))
    best=-np.sum(err*dv)/np.sum(dv**2)
    same(np.sum((err+best*dv)*dv),0.)
    for r in (.3,7.1):
        target=rng.normal(size=(64,d))
        same(r*np.linalg.solve(gram,x_p.T@(target/r)),np.linalg.solve(gram,x_p.T@target))


if __name__=="__main__":
    test_identifiability()
    test_drift_and_compression(np.random.default_rng(20261201))
    print("Verified drift identity, indistinguishable old residuals, structured compression and refitted gain.")
