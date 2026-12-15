"""CPU float64 witnesses for phase-aware block measure constructions.

No model checkpoint, GPU kernel, or performance measurement is involved.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

rng = np.random.default_rng(20261215)


def rotate(x, phase):
    p = np.asarray(phase)
    z = np.asarray(x).reshape(*np.asarray(x).shape[:-1], -1, 2)
    c, s = np.cos(p), np.sin(p)
    return np.stack([c*z[..., 0]-s*z[..., 1], s*z[..., 0]+c*z[..., 1]], -1).reshape(np.asarray(x).shape)


def positive_reduce(features):
    """Finite-support Caratheodory elimination; features are M by N.

    Row zero is the constant one, so every nonzero null direction has both
    signs. Each iteration removes at least one positive weight.
    """
    f = np.asarray(features, dtype=np.float64)
    n = f.shape[1]
    rank = int(np.linalg.matrix_rank(f, tol=1e-11))
    weights = np.ones(n)
    active = list(range(n))
    while len(active) > rank:
        ix = active[:rank+1]
        _, _, vh = np.linalg.svd(f[:, ix], full_matrices=True)
        direction = vh[-1]
        if np.max(direction) <= 1e-14:
            direction = -direction
        positive = direction > 1e-14
        step = np.min(weights[ix][positive]/direction[positive])
        weights[ix] -= step*direction
        weights[np.abs(weights) < 2e-12] = 0.0
        assert np.min(weights) > -1e-10
        active = [j for j in active if weights[j] > 1e-12]
    assert np.max(np.abs(f@weights-f@np.ones(n))) < 5e-10
    return weights, rank


def read(x, v, q, weights=None):
    weights = np.ones(len(x)) if weights is None else weights
    mass = weights*np.exp(q*x)
    z = mass.sum()
    u = mass@v
    dz = mass@x
    du = (mass*x)@v
    return z, u, u/z, (du*z-u*dz)/(z*z)


checks = {}

# A passive common-frame change preserves every dot product.
k = rng.normal(size=(11, 8))
q = rng.normal(size=(5, 8))
pk = rng.normal(size=(11, 4))
pq = rng.normal(size=(5, 4))
anchor = rng.normal(size=(4,))
kr, qr = rotate(k, pk), rotate(q, pq)
x, y = rotate(kr, -anchor), rotate(qr, -anchor)
frame_error = float(np.max(np.abs(qr@kr.T-y@x.T)))
joint_complex = np.mean(np.exp(1j*(pk-anchor))*(k[:, ::2]+1j*k[:, 1::2]), axis=0)
mean_error = float(np.max(np.abs(np.mean(x,axis=0)[::2]+1j*np.mean(x,axis=0)[1::2]-joint_complex)))
checks['common_frame_and_joint_phase_moment'] = {'max_dot_error':frame_error,'mean_error':mean_error}
assert frame_error < 1e-12 and mean_error < 1e-12

# Two separated means cannot recover phase-content correlation.
phase = np.array([0.0, math.pi])
content = np.array([1.0, -1.0], dtype=np.complex128)
joint = np.mean(np.exp(1j*phase)*content)
factorized = np.mean(np.exp(1j*phase))*np.mean(content)
checks['phase_content_correlation_counterexample'] = {'joint_real':float(joint.real),'factorized_real':float(factorized.real),'absolute_error':float(abs(joint-factorized))}
assert abs(joint-factorized) > 0.99

# Zero key mean can coexist with nonzero softmax readout.
ak = np.array([1.0,-1.0]); av=np.array([[1.0],[-1.0]])
amplitude=2.0
z,u,o,_=read(ak,av,amplitude)
p2=np.array([1+amplitude+amplitude**2/2,1-amplitude+amplitude**2/2])
checks['cancellation_is_not_zero_attention']={'amplitude':amplitude,'key_mean':float(ak.mean()),'exact_Z':float(z),'exact_output':float(o[0]),'mean_pool_output':0.0,'positive_second_order_output':float((p2@av/p2.sum())[0]),'positive_two_atom_output':float(o[0]),'exact_response_derivative':1.0-math.tanh(amplitude)**2,'positive_second_order_derivative':(1-amplitude**2/2)/(1+amplitude**2/2)**2}
assert abs(o[0]-math.tanh(amplitude)) < 1e-13
assert checks['cancellation_is_not_zero_attention']['exact_response_derivative'] > 0
assert checks['cancellation_is_not_zero_attention']['positive_second_order_derivative'] < 0

# Multi-axis geometric form factor for a true 4 x 4 x 4 native coordinate set.
coords=np.array([(t,h,w) for t in range(4) for h in range(4) for w in range(4)],dtype=float)-1.5
omega=np.array([0.7,1.9,0.4])
f_direct=np.exp(1j*(coords@omega)).mean()
f_formula=np.prod(np.sin(4*omega/2)/(4*np.sin(omega/2)))
checks['rectangular_grid_form_factor']={'absolute_error':float(abs(f_direct-f_formula)),'direct_real':float(f_direct.real),'formula':float(f_formula)}
assert abs(f_direct-f_formula) < 1e-13

# Both complex covariance and pseudocovariance are required for real logits.
xc=x[:, ::2]+1j*x[:,1::2]
uc=y[0,::2]+1j*y[0,1::2]
cm=xc.T@xc.conj()/len(x)
cp=xc.T@xc/len(x)
second_formula=0.5*np.real(np.einsum('r,s,rs->',uc.conj(),uc,cm)+np.einsum('r,s,rs->',uc.conj(),uc.conj(),cp))
second_direct=float(np.mean((x@y[0])**2))
checks['sum_and_difference_phase_second_moments']={'absolute_error':float(abs(second_formula-second_direct))}
assert abs(second_formula-second_direct) < 1e-12

# Positive original-support cubature matching query jets and source directions.
n=64
theta=np.linspace(0,2*math.pi,n,endpoint=False)
x1=np.cos(theta)
v=np.stack([np.sin(2*theta)+0.1*rng.normal(size=n),np.cos(3*theta)+0.1*rng.normal(size=n)],axis=1)
q0=0.7
e=np.exp(q0*x1)
mono=np.stack([np.ones(n),x1,x1*x1],axis=0)
features=[np.ones((1,n)),e[None,:]*mono]
for d in range(v.shape[1]):
    features.append(e[None,:]*mono*v[:,d][None,:])
core=np.concatenate(features,axis=0)
w_base,rank_base=positive_reduce(core)
dx=0.1*(np.arange(n)<n//2)*(1+np.sin(theta))
dv=np.stack([0.2*(np.arange(n)%7==0),0.1*np.cos(theta)],axis=1)
dir_z=e*q0*dx
dir_u=e[:,None]*(dv+v*(q0*dx)[:,None])
f=np.concatenate([core,dir_z[None,:],dir_u.T],axis=0)
w,rank=positive_reduce(f)
exact=read(x1,v,q0)
approx=read(x1,v,q0,w)
anchor_error=float(np.max(np.abs(approx[2]-exact[2])))
query_jet_error=float(np.max(np.abs(approx[3]-exact[3])))
dz=dir_z.sum();du=dir_u.sum(axis=0)
modal_derivative=(du-exact[2]*dz)/exact[0]
modal_base=(w_base@dir_u-exact[2]*(w_base@dir_z))/exact[0]
modal_preserved=(w@dir_u-exact[2]*(w@dir_z))/exact[0]
close_q=q0+0.1
close_exact=read(x1,v,close_q)
close_approx=read(x1,v,close_q,w)
checks['positive_native_token_cubature']={
 'tokens':n,'feature_rank':rank,'retained_original_tokens':int(np.count_nonzero(w)),
 'minimum_retained_weight':float(w[w>0].min()),'sum_weights':float(w.sum()),
 'anchor_output_max_abs_error':anchor_error,'query_derivative_max_abs_error':query_jet_error,
 'native_direction_max_abs_error':float(np.max(np.abs(modal_preserved-modal_derivative))),
 'direction_error_when_only_query_jets_matched':float(np.max(np.abs(modal_base-modal_derivative))),
 'close_query':close_q,'close_query_output_max_abs_error':float(np.max(np.abs(close_approx[2]-close_exact[2]))),
 'scope':'Constructive existence and local functional matching; build cost is not a speedup claim.'
}
assert anchor_error < 1e-10 and query_jet_error < 1e-10
assert np.max(np.abs(modal_preserved-modal_derivative)) < 1e-10
assert np.max(np.abs(modal_base-modal_derivative)) > 1e-5


def besseli_integer(m,rho):
    term=(rho/2)**m/math.factorial(m)
    total=term
    for k in range(1,120):
        term *= (rho/2)**2/(k*(k+m))
        total += term
        if term < 1e-19: break
    return total

# One active rotation plane: Fourier/Bessel reconstruction uses actual phases.
rho=2.0;psi=0.37
positions=np.arange(64)
phases=2.37*positions
val=np.sin(0.11*positions)+0.2*np.cos(0.7*positions)
exact_z=float(np.exp(rho*np.cos(phases-psi)).sum())
exact_u=float(np.exp(rho*np.cos(phases-psi))@val)
h=12
z_hat=0j;u_hat=0j
for m in range(-h,h+1):
    coeff=besseli_integer(abs(m),rho)*np.exp(-1j*m*psi)
    waves=np.exp(1j*m*phases)
    z_hat += coeff*waves.sum()
    u_hat += coeff*(waves@val)
tail_bound=2*len(positions)*sum(besseli_integer(m,rho) for m in range(h+1,80))
checks['one_plane_harmonic_reconstruction']={'harmonic_order':h,'Z_abs_error':float(abs(z_hat.real-exact_z)),'Z_tail_bound':float(tail_bound),'U_abs_error':float(abs(u_hat.real-exact_u)),'U_tail_bound':float(np.max(np.abs(val))*tail_bound),'phase_increment':2.37,'scope':'One constant-content active RoPE plane only.'}
assert abs(z_hat.real-exact_z) <= tail_bound+1e-11
assert abs(u_hat.real-exact_u) <= np.max(np.abs(val))*tail_bound+1e-11

result={'scope':'Independent CPU Float64 synthetic algebra witnesses; no H3/Wan checkpoint, native kernel, decoder, or GPU timing.','seed':20261215,'all_passed':True,'checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
out=Path(__file__).with_name('math_checks.json')
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
