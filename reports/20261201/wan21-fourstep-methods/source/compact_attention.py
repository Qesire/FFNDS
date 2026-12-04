"""Single attention anchor with a 31-feature route refresh, paired with the frozen two-anchor FFN."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import evaluate_recal as evaluator


def install():
    import torch
    import run_wan21_j11 as native
    from attention_panel_fit import schur_fit

    class CompactAttention(native.RecoveredAttention):
        def apply(self, step, layer, q, k, v, native_call):
            if step < 2:
                return super().apply(step, layer, q, k, v, native_call)
            self.counts["hits"] += 1
            self.counts["native_probe_queries"] += len(self.base.probes)
            p = self.base.probes
            if step == 2:
                route, _ = self.base.route(q,k)
            else:
                route, features, normalized_coef = self.slots.pop(layer)
            selected = self.base.selected(q,k,v,route,False)[0].float()
            truth = self.base.teacher(q.index_select(0,p),k,v)
            residual = truth.float()-selected.index_select(1,p)
            _, scale_v, inv_v = self.base.get_moments(v)
            if step == 2:
                matrices,lambdas,scale,_ = self.base.fits["high"]
                features = ((selected@self.base.pv)@matrices["out_current"]["basis"]).bfloat16()
                design = torch.cat((torch.ones_like(features[..., :1]), features),dim=-1).float()
                coef = schur_fit(design.index_select(1,p),residual/scale,None,None,
                                 len(p)*lambdas["OUT-ABS"])[0]
                estimate = (selected+(design@coef)*scale).bfloat16()
                self.slots[layer] = route, features, (coef*scale)*inv_v
            else:
                coef = normalized_coef*scale_v
                hist_p = features.index_select(1,p).float()@coef[:,1:]+coef[:,:1]
                mean_r = residual.mean(1,keepdim=True)
                mean_m = hist_p.mean(1,keepdim=True)
                centered = hist_p-mean_m
                energy = centered.square().sum((1,2),keepdim=True)
                dot = (centered*(residual-mean_r)).sum((1,2),keepdim=True)
                alpha = torch.where(energy>0,(dot+0.1*energy)/(1.1*energy).clamp_min(1e-30),0.)
                intercept = mean_r + alpha*(coef[:,:1]-mean_m)
                selected.add_(intercept)
                estimate = selected.baddbmm_(features.float(),coef[:,1:]*alpha).bfloat16()
            estimate.index_copy_(1,p,truth)
            return estimate.transpose(0,1).contiguous().reshape(len(q),-1)

    def verify(calls, attention, ffn):
        assert len(calls)==160 and not attention.slots
        assert tuple(attention.counts.values())==(160,40,120,7680,0,0), attention.counts
        counts=ffn.counters
        keys=("sites","anchors","hits","anchor_direct","anchor_fallback","encoded_anchors","exact_probe_hits","tile_rows")
        assert tuple(counts[k] for k in keys)==(160,80,80,80,0,80,80,8192)

    native.RecoveredAttention = CompactAttention
    native.validate_trajectory = verify


def extra_trace(args):
    import torch
    original=evaluator.record_steps
    rows=iter(evaluator.PROMPTS)

    @contextmanager
    def traced(scheduler):
        index=next(rows)
        with original(scheduler) as saved:
            parent=scheduler.step_post
            steps=[]
            def record():
                step=int(scheduler.step_index)
                assert step==len(steps)
                flow=scheduler.noise_pred.detach().cpu().clone()
                result=parent()
                steps.append(dict(flow=flow,output=scheduler.latents.detach().cpu().clone()))
                return result
            scheduler.step_post=record
            try:
                yield saved
            finally:
                scheduler.step_post=parent
        assert len(steps)==4
        torch.save(steps,args.out/str(index)/args.arm/"all_steps.pt")
    evaluator.record_steps=traced


def compare(out, reference):
    import torch
    from run_wan21_j11 import tensor_sha
    results={}
    for index in evaluator.PROMPTS:
        path=out/str(index)/"compact"
        rec=evaluator.read(path/"receipt.json")
        def checked(folder):
            r=evaluator.read(folder/"receipt.json")
            assert evaluator.file_sha(folder/"video.mp4")==r["mp4_sha256"]
            assert evaluator.file_sha(folder/"trajectory.pt")==r["trajectory_sha256"]
            tr=torch.load(folder/"trajectory.pt",map_location="cpu",weights_only=True)
            assert all(tensor_sha(v)==r["tensor_sha256"][k] for k,v in tr.items())
            return r,tr
        _,model=checked(path)
        record={}
        for arm in ("dense","recal"):
            parent=reference/str(index)/arm
            r,tr=checked(parent)
            for k in ("model_sha256","prompt_sha256","geometry","seed","actual_steps","source_sha256"):
                assert r[k]==rec[k]
            for k in ("initial","second_input")+(("second_flow","second_output") if arm=="recal" else ()):
                assert r["tensor_sha256"][k]==rec["tensor_sha256"][k],(index,arm,k)
            if arm=="recal":
                assert rec["ffn_manifest_sha256"]==r["ffn_manifest_sha256"] and rec["attention_sha256"]==r["attention_sha256"]
            errors={k+"_relative_l2":float((model[k].double()-v.double()).norm()/v.double().norm()) for k,v in tr.items()}
            record[arm]=dict(**errors,**evaluator.pixel_metrics(parent/"video.mp4",path/"video.mp4"))
        results[index]=dict(against=record,mp4_sha256=rec["mp4_sha256"],
                            all_steps_sha256=evaluator.file_sha(path/"all_steps.pt"))
    evaluator.publish(out/"comparison.json",dict(status="complete",metrics=results))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("generate","steady","score","compare","summary"))
    parser.add_argument("--arm",default="compact",choices=("compact","recal","dense"))
    for opt in ("out","base","checkpoint","official","prompts","cal","reference","frozen","scope","videos"):
        parser.add_argument("--"+opt,type=Path)
    args=parser.parse_args()
    if args.command=="score":
        evaluator.ARMS=("compact",)
        evaluator.score(args)
    elif args.command=="compare":
        compare(args.out,args.reference)
    elif args.command=="summary":
        evaluator.ARMS=("dense","recal","compact")
        evaluator.summarize_steady(args.out)
    else:
        if args.arm=="compact":
            install()
            if args.command=="generate":
                extra_trace(args)
        evaluator.run_arm(args)


if __name__=="__main__":
    main()
