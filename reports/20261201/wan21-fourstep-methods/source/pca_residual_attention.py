"""Retain the true third-step native output and store 31 normalized residual coordinates."""
import argparse
from pathlib import Path

import evaluate_recal as evaluator
from compact_attention import extra_trace


ARM = "pca31"
RANK = 31
CHUNK = 4096


def install(audit=None):
    import torch
    import run_wan21_j11 as native
    from lightx2v.common.ops.attn.flash_attn import flash_attn_func_v2

    class PCAAttention(native.RecoveredAttention):
        def apply(self,step,layer,q,k,v,native_call):
            if step < 2:
                return super().apply(step,layer,q,k,v,native_call)
            p = self.base.probes
            if step==2:
                self.counts["anchors"]+=1
                route,_ = self.base.route(q,k)
                full,lse,unused = flash_attn_func_v2(q[None],k[None],v[None],return_attn_probs=True)
                assert unused is None or not unused.numel()
                native_heads = full[0].transpose(0,1)
                selected = self.base.selected(q,k,v,route,False)[0]
                _,_,inv = self.base.get_moments(v)
                if not hasattr(self,"pca_ids"):
                    self.pca_ids = torch.linspace(0,len(q)-1,512,device=q.device).round().long()
                panel = (native_heads.index_select(1,self.pca_ids).float() -
                         selected.index_select(1,self.pca_ids).float()) * inv
                center = panel.mean(1,keepdim=True)
                panel.sub_(center)
                covariance = (panel.transpose(1,2) @ panel) / panel.shape[1]
                eigenvalues, vectors = torch.linalg.eigh(covariance)
                basis = vectors[:,:,-RANK:].contiguous()
                if audit is not None:
                    eig=eigenvalues.clamp_min(0)
                    total=eig.sum(1)
                    retained=torch.where(total>0,eig[:,-RANK:].sum(1)/total.clamp_min(1e-30),0.)
                    audit.append(dict(layer=layer,retained_fraction_per_head=retained.tolist(),
                                      zero_sigma_count=int((inv==0).sum()),zero_energy_heads=int((total==0).sum())))
                codes = torch.empty((q.size(1),len(q),RANK),device=q.device,dtype=torch.bfloat16)
                for start in range(0,len(q),CHUNK):
                    i=slice(start,min(len(q),start+CHUNK))
                    r = (native_heads[:,i].float()-selected[:,i].float())*inv
                    codes[:,i] = (r-center) @ basis
                self.slots[layer] = route, codes, basis.transpose(1,2).contiguous()
                return full.reshape(len(q),-1)
            self.counts["hits"]+=1
            self.counts["native_probe_queries"]+=len(p)
            route,codes,bt=self.slots.pop(layer)
            selected=self.base.selected(q,k,v,route,False)[0]
            observed=self.base.teacher(q.index_select(0,p),k,v)
            _,scale,_=self.base.get_moments(v)
            prior=bt*scale
            xp=codes.index_select(1,p).float()
            mean_x=xp.mean(1,keepdim=True)
            x=xp-mean_x
            yp=observed.float()-selected.index_select(1,p).float()
            mean_y=yp.mean(1,keepdim=True)
            y=yp-mean_y
            xt=x.transpose(1,2)
            gram=xt@x
            ridge=(0.1*gram.diagonal(dim1=-2,dim2=-1).mean(1)).clamp_min(1e-8)
            system=gram + ridge[:,None,None]*torch.eye(RANK,device=q.device)
            delta,info=torch.linalg.solve_ex(system,xt@(y-x@prior))
            torch._assert_async((info==0).all(),"PCA31 ridge solve failed")
            w=prior+delta
            offset=mean_y-mean_x@w
            out=torch.empty((len(q),q.size(1),q.size(2)),device=q.device,dtype=q.dtype)
            for start in range(0,len(q),CHUNK):
                i=slice(start,min(len(q),start+CHUNK))
                out[i]=(selected[:,i].float()+offset+codes[:,i].float()@w).transpose(0,1)
            out.index_copy_(0,p,observed.transpose(0,1))
            return out.reshape(len(q),-1)

    def validate(calls,attention,ffn):
        assert len(calls)==160 and not attention.slots
        assert tuple(attention.counts.values())==(160,80,80,5120,0,0),attention.counts
        counters=ffn.counters
        keys=("sites","anchors","hits","anchor_direct","anchor_fallback","encoded_anchors","exact_probe_hits","tile_rows")
        assert tuple(counters[k] for k in keys)==(160,80,80,80,0,80,80,8192)

    native.RecoveredAttention=PCAAttention
    native.validate_trajectory=validate


def compare(out,reference):
    import torch
    from run_wan21_j11 import tensor_sha
    records={}
    for i in evaluator.PROMPTS:
        tested=out/str(i)/ARM
        def checked(path):
            rec=evaluator.read(path/"receipt.json")
            assert evaluator.file_sha(path/"video.mp4")==rec["mp4_sha256"]
            assert evaluator.file_sha(path/"trajectory.pt")==rec["trajectory_sha256"]
            tr=torch.load(path/"trajectory.pt",map_location="cpu",weights_only=True)
            assert all(tensor_sha(v)==rec["tensor_sha256"][k] for k,v in tr.items())
            return rec,tr
        rec,model=checked(tested)
        steps=torch.load(tested/"all_steps.pt",map_location="cpu",weights_only=True)
        assert len(steps)==4 and tensor_sha(steps[-1]["output"])==rec["tensor_sha256"]["final"]
        record={}
        for arm in ("dense","recal"):
            prior=reference/str(i)/arm
            rr,tr=checked(prior)
            for k in ("model_sha256","prompt_sha256","geometry","seed","actual_steps","source_sha256"):
                assert rec[k]==rr[k]
            for k in ("initial","second_input")+(("second_flow","second_output") if arm=="recal" else ()):
                assert rr["tensor_sha256"][k]==rec["tensor_sha256"][k]
            if arm=="recal":
                assert rr["attention_sha256"]==rec["attention_sha256"]
                assert rr["ffn_manifest_sha256"]==rec["ffn_manifest_sha256"]
            errors={k+"_relative_l2":float((model[k].double()-v.double()).norm()/v.double().norm()) for k,v in tr.items()}
            record[arm]=dict(**errors,**evaluator.pixel_metrics(prior/"video.mp4",tested/"video.mp4"))
            if (prior/"all_steps.pt").exists() and arm=="recal":
                old=torch.load(prior/"all_steps.pt",map_location="cpu",weights_only=True)
                assert all(torch.equal(old[2][k],steps[2][k]) for k in ("flow","output"))
                record["third_step_recal"]="bitwise matched"
        record.setdefault("third_step_recal","full third-step arrays absent in archived comparison")
        records[i]=dict(against=record,mp4_sha256=rec["mp4_sha256"],all_steps_sha256=evaluator.file_sha(tested/"all_steps.pt"))
    evaluator.publish(out/"comparison.json",dict(status="complete",metrics=records))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("generate","steady","score","compare","summary"))
    parser.add_argument("--arm",default=ARM,choices=(ARM,"recal","dense"))
    for opt in ("out","base","checkpoint","official","prompts","cal","reference","frozen","scope","videos"):
        parser.add_argument("--"+opt,type=Path)
    args=parser.parse_args()
    if args.command=="score":
        evaluator.ARMS=(ARM,)
        evaluator.score(args)
    elif args.command=="compare":
        compare(args.out,args.reference)
    elif args.command=="summary":
        evaluator.ARMS=("dense","recal",ARM)
        evaluator.summarize_steady(args.out)
    else:
        audit=[] if args.command=="generate" and args.arm==ARM else None
        if args.arm==ARM:
            install(audit)
            if args.command=="generate":
                extra_trace(args)
        evaluator.run_arm(args)
        if audit is not None:
            assert len(audit)==80 and all(d["layer"]==j%40 for j,d in enumerate(audit))
            evaluator.publish(args.out/"pca_energy.json",dict(
                panels={i:audit[j*40:(j+1)*40] for j,i in enumerate(evaluator.PROMPTS)},
                panel="round(linspace(0,32759,512)); per-head normalized centered residual at the third step"))


if __name__=="__main__":
    main()
