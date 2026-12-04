#!/usr/bin/env python3
"""Real CAL readers + explicitly synthetic topology/codec identities, CPU only."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

import numpy as np


def softmax(x):
    a = np.exp(x-x.max(axis=-1, keepdims=True))
    return a/a.sum(axis=-1, keepdims=True)


def ln(x, eps=1e-6):
    c = x-x.mean(axis=-1, keepdims=True)
    return c/np.sqrt((c*c).mean(axis=-1, keepdims=True)+eps)


def rms(x):
    return x/np.sqrt((x*x).mean(axis=-1, keepdims=True)+1e-6)


def gelu(x):
    return .5*x*(1+np.tanh(np.sqrt(2/np.pi)*(x+.044715*x**3)))


def magnitude(x):
    return float(np.linalg.norm(x))


def maxabs(x):
    return float(np.max(np.abs(x)))


def fit(x, p, truth, base, penalty):
    xp=x[p]
    gram=xp.T@xp+penalty
    coefficient=np.linalg.solve(gram,xp.T@(truth-base[p]))
    value=base+x@coefficient
    value[p]=truth
    lift=x@np.linalg.solve(gram,xp.T)
    return value,coefficient,lift,gram


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cal-assets',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('GEOMETRY_CERTIFICATES.json'))
    args=parser.parse_args()
    rng=np.random.default_rng(20261128)
    bundle=json.loads(args.cal_assets.read_text())
    arrays={}
    ids=[]
    for item in bundle['files']:
        raw=base64.b64decode(item['base64'])
        assert hashlib.sha256(raw).hexdigest()==item['sha256']
        loaded=np.load(io.BytesIO(raw),allow_pickle=False)
        arrays[item['path']]=({k:loaded[k] for k in loaded.files}
                             if isinstance(loaded,np.lib.npyio.NpzFile) else loaded)
        ids.append({'path':item['path'],'sha256':item['sha256'],'bytes':len(raw)})
    pv=arrays['plan_assets/bases/P_v.npy'][:,:64]
    reader=pv@arrays['calibration/self_low_transform.npz']['out_delta_basis']
    svals=np.linalg.svd(reader,compute_uv=False)

    # Complete residual stack with native topology and synthetic small weights.
    n,d,hidden,ct=11,16,27,5
    context=rng.normal(size=(ct,d))
    layers=[]
    for _ in range(3):
        matrices=[rng.normal(size=(d,d))/np.sqrt(d) for _ in range(8)]
        w1=rng.normal(size=(d,hidden))/np.sqrt(d)
        w2=rng.normal(size=(hidden,d))/np.sqrt(hidden)
        fields=[rng.normal(size=d)*.2 for _ in range(6)]
        layers.append((matrices,w1,w2,fields))
    head=rng.normal(size=(d,6))/np.sqrt(d)
    def block(x,data):
        mat,w1,w2,f=data
        wq,wk,wv,wo,cq,ck,cv,co=mat
        u=ln(x)*(1+f[1])+f[0]
        q,k,v=rms(u@wq),rms(u@wk),u@wv
        o=softmax(q@k.T/np.sqrt(d))@v
        r=x+f[2]*(o@wo)
        qc=rms(ln(r)@cq)
        kc,vc=rms(context@ck),context@cv
        t=r+(softmax(qc@kc.T/np.sqrt(d))@vc)@co
        uf=ln(t)*(1+f[4])+f[3]
        return t+f[5]*(gelu(uf@w1)@w2)
    def suffix(x):
        for data in layers:
            x=block(x,data)
        return ln(x)@head
    x=rng.normal(size=(n,d))
    shift=rng.normal(size=(n,1))*2
    shift_err=maxabs(suffix(x+shift)-suffix(x))
    block_shift_err=maxabs(block(x+shift,layers[0])-block(x,layers[0])-shift)
    scale_counter=magnitude(suffix(1.5*x)-suffix(x))
    assert shift_err<1e-12 and block_shift_err<1e-12 and scale_counter>1e-4
    row=x[0]
    cen=row-row.mean()
    eps=1e-6
    sigma=np.sqrt(np.mean(cen**2)+eps)
    proj=np.eye(d)-np.ones((d,d))/d
    jln=proj/sigma-np.outer(cen,cen)/(d*sigma**3)
    radial_err=maxabs(jln@cen-eps/sigma**3*cen)
    tangent_shift=maxabs(jln@np.ones(d))
    logits=rng.normal(size=(7,13))
    softmax_shift=maxabs(softmax(logits+rng.normal(size=(7,1)))-softmax(logits))

    # Exact finite next-attention logit difference modulo row-wise constants,
    # reduced to head-width Gram contractions; no large N*N field required.
    nq,dh=71,13
    q0,k0=(rng.normal(size=(nq,dh)) for _ in range(2))
    q1=q0+rng.normal(size=q0.shape)*.1
    k1=k0+rng.normal(size=k0.shape)*.1
    dq,dk=q1-q0,k1-k0
    kc1=k1-k1.mean(axis=0,keepdims=True)
    dkc=dk-dk.mean(axis=0,keepdims=True)
    explicit=(q1@k1.T-q0@k0.T)/np.sqrt(dh)
    explicit-=explicit.mean(axis=1,keepdims=True)
    gram_energy=(np.trace((dq.T@dq)@(kc1.T@kc1))
       +np.trace((q0.T@q0)@(dkc.T@dkc))
       +2*np.trace((dq.T@q0)@(dkc.T@kc1)))/dh
    interaction_energy_error=abs(float((explicit*explicit).sum())-float(gram_energy))
    assert interaction_energy_error<1e-10

    # X uses a genuine frozen low CAL projection; activations and labels below
    # are synthetic, so these are algebra witnesses rather than Wan effects.
    n,pn,dv,r=193,64,128,31
    p=np.sort(rng.choice(n,pn,replace=False))
    mask=np.ones(n,dtype=bool);mask[p]=False
    selected=rng.normal(size=(n,dv))
    anchor_features=rng.normal(size=(n,r))*.1
    features=selected@reader-anchor_features
    x=np.c_[np.ones(n),features]
    base=rng.normal(size=(n,dv))
    truth=rng.normal(size=(pn,dv))
    alpha=6.4
    penalty=alpha*np.eye(r+1)
    original,gamma,lift,gram=fit(x,p,truth,base,penalty)
    # Generic decoded C defect, with current diagonal value scale.
    c=rng.normal(size=(n,dv))
    u,s,vh=np.linalg.svd(c,full_matrices=False)
    chat=(u[:,:64]*s[:64])@vh[:64]
    current_scale=np.exp(rng.normal(size=dv)*.2)
    db=(chat-c)*current_scale
    consistent,gamma_new,_,_=fit(x,p,truth,base+db,penalty)
    predicted=db-lift@db[p]
    predicted[p]=0
    c_only_identity=maxabs((consistent-original)-predicted)
    exact_p_db=db.copy();exact_p_db[p]=0
    protected,gamma_protected,_,_=fit(x,p,truth,base+exact_p_db,penalty)
    sidecar_coefficient=maxabs(gamma_protected-gamma)
    sidecar_identity=maxabs(protected-original-exact_p_db)
    assert c_only_identity<1e-10 and sidecar_coefficient<1e-12 and sidecar_identity<1e-10
    # A recoverable defect and an explicit amplification counterexample.
    recoverable_db=x@rng.normal(size=(r+1,dv))*.1
    restored= recoverable_db-lift@recoverable_db[p]
    recoverable_ratio=magnitude(restored[mask])/magnitude(recoverable_db[mask])
    probe_only=np.zeros_like(base);probe_only[p]=rng.normal(size=(pn,dv))*.1
    induced=probe_only-lift@probe_only[p]
    amplification_nonP=magnitude(induced[mask])
    assert recoverable_ratio<1 and amplification_nonP>0
    # Full joint-state identity when design itself also changes.
    dx=np.c_[np.zeros(n),rng.normal(size=(n,r))*.02]
    db_joint=rng.normal(size=(n,dv))*.03
    xp=x+dx
    modified,gamma_prime,lift_prime,gram_prime=fit(xp,p,truth,base+db_joint,penalty)
    ep=truth-base[p]-x[p]@gamma
    z=db_joint+dx@gamma
    delta=z-lift_prime@z[p]+xp@np.linalg.solve(gram_prime,dx[p].T@ep)
    delta[p]=0
    joint_identity=maxabs(modified-original-delta)
    assert joint_identity<1e-10

    # Known unpenalized intercept ingredient, recorded as such.
    bias_penalty=penalty.copy();bias_penalty[0,0]=0
    bias_reference,_,_,_=fit(x,p,truth,base,bias_penalty)
    constant=rng.normal(size=(1,dv))
    bias_changed,_,_,_=fit(x,p,truth,base+constant,bias_penalty)
    free_intercept_error=maxabs(bias_changed-bias_reference)
    assert free_intercept_error<1e-10
    penalized_changed,_,_,_=fit(x,p,truth,base+constant,penalty)

    # All-coordinate INT8 C codec with group-by-token FP32 scales.
    quantized=np.empty_like(c)
    bounds=np.empty_like(c)
    for begin in range(0,n,128):
        end=min(begin+128,n)
        step=np.max(np.abs(c[begin:end]),axis=0)/127
        step=np.where(step>0,step,1)
        q=np.rint(c[begin:end]/step).clip(-127,127)
        quantized[begin:end]=q*step
        bounds[begin:end]=step/2
    quant_bound_ratio=float(np.max(np.abs(quantized-c)/bounds))
    assert quant_bound_ratio<=1+1e-10
    q_db=(quantized-c)*current_scale
    q_pred=q_db-lift@q_db[p];q_pred[p]=0
    q_output,_,_,_=fit(x,p,truth,base+q_db,penalty)
    quant_identity=maxabs(q_output-original-q_pred)
    assert quant_identity<1e-10

    # Production-shape static payload and extra compression arithmetic only.
    N,H,L,D,R=31668,40,40,128,31
    rho=H*N*4
    feature=H*N*R*2
    original_bytes=(rho+feature+H*N*D*2)*L
    c64_codes=H*N*64*2
    c64_basis=H*D*64*2
    c64_total=(rho+feature+c64_codes+c64_basis)*L
    int8_codes=H*N*D
    int8_scales=H*((N+127)//128)*D*4
    int8_total=(rho+feature+int8_codes+int8_scales)*L
    encode_flop=2*N*H*D*64*L
    decode_flop=2*N*H*64*D*L
    report={
      'status':'PASS',
      'scope':'Real frozen CAL bytes and source-bound topology; all activation/label/weight operands in certificates synthetic',
      'new_model_forwards':0,'new_gpu_jobs':0,
      'calibration':{'files':ids,'reader_shape':list(reader.shape),'rank':int(np.linalg.matrix_rank(reader)),
        'condition_number':float(svals[0]/svals[-1])},
      'topology_geometry':{'suffix_channel_translation_max_abs':shift_err,'block_equivariance_max_abs':block_shift_err,
        'positive_rescaling_suffix_counterexample_norm':scale_counter,'LN_shift_JVP_max_abs':tangent_shift,
        'LN_radial_epsilon_eigen_identity_max_abs':radial_err,'softmax_row_shift_max_abs':softmax_shift,
        'finite_next_attention_logit_quotient_Gram_energy_error':interaction_energy_error,
        'meaning':'Real-arithmetic identities under pre-LN residual/final-LN topology, not BF16 numerical equivalence'},
      'observer_consistent_codec':{'C_only_output_difference_identity_max_abs':c_only_identity,
        'exact_sidecar_gamma_difference_max_abs':sidecar_coefficient,'exact_sidecar_identity_max_abs':sidecar_identity,
        'full_joint_design_change_identity_max_abs':joint_identity,
        'synthetic_SVD64_consistent_error_norm':magnitude((consistent-original)[mask]),
        'synthetic_SVD64_protected_error_norm':magnitude((protected-original)[mask]),
        'recoverable_defect_nonP_norm_ratio':recoverable_ratio,
        'probe_only_defect_induces_nonP_error_norm':amplification_nonP,
        'unpenalized_intercept_constant_field_identity_max_abs':free_intercept_error,
        'penalized_intercept_constant_field_nonP_error_norm':magnitude((penalized_changed-original)[mask]),
        'known_ingredient_note':'Unpenalized bias/centering already appear in SparsePR v1/v2; not claimed novel',
        'meaning':'Refitting can remove feature-predictable storage defects but can amplify unrepresentative probe defects'},
      'full_coordinate_INT8':{'group_token_rows':128,'scale_semantics_for_bound':'exact real-valued group max/127; actual FP32 scale rounding requires additive bound',
        'max_abs_error_over_half_step':quant_bound_ratio,'observer_refit_identity_max_abs':quant_identity,
        'synthetic_nonP_output_error_norm':magnitude(q_pred[mask]),'comparison_scope':'synthetic codec witness, not real Wan quality'},
      'static_payload':{'N':N,'H':H,'layers':L,'base_rho_C_A_GiB':original_bytes/2**30,
        'C64_BF16_A31_BF16_GiB_including_basis':c64_total/2**30,
        'C128_INT8_A31_BF16_GiB_including_FP32_group_scales':int8_total/2**30,
        'C64_main_bytes_per_token_head_including_rho_A':194,
        'C128_INT8_main_bytes_per_token_head_including_rho_A':194,
        'C64_anchor_encoding_TFLOP_40_layers':encode_flop/1e12,
        'C64_hit_decoding_TFLOP_40_layers':decode_flop/1e12,
        'INT8_codec_arithmetic':'pointwise quantize/dequantize plus token-group max; no extra N*64*128 GEMM',
        'excludes':'routes, original model, current QKV, allocator, scratch, optional diagnostic sidecars and all execution latency'},
    }
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'PASS','output':str(args.out),'max_codec_identity_error':max(c_only_identity,joint_identity,quant_identity),
      'payload_GiB':report['static_payload']}))


if __name__=='__main__': main()
