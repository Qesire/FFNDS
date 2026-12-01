"""Run the four frozen attention arms on the preregistered next prompt."""
import argparse
from pathlib import Path
import evaluate_recal as ev


def compare(out,lock):
    import torch
    from run_wan21_j11 import tensor_sha
    records={}
    traces={}
    for arm in lock["arms"]:
        folder=out/"260"/arm
        rec=records[arm]=ev.read(folder/"receipt.json")
        assert rec["prompt_index"]==260 and rec["seed"]==0 and rec["arm"]==arm
        assert rec["mp4_sha256"]==ev.file_sha(folder/"video.mp4")
        trace=traces[arm]=torch.load(folder/"all_steps.pt",map_location="cpu",weights_only=True)
        assert len(trace)==4
        assert tensor_sha(trace[3]["output"])==rec["tensor_sha256"]["final"]
    result={}
    for arm,table in traces.items():
        for k in ("initial","second_input"):
            assert records[arm]["tensor_sha256"][k]==records["dense"]["tensor_sha256"][k]
        if arm!="dense":
            for field in ("ffn_manifest_sha256","attention_sha256","actual_steps","model_sha256","source_sha256","geometry","prompt_sha256"):
                assert records[arm][field]==records["recal"][field]
            assert all(torch.equal(traces["recal"][s][k],table[s][k]) for s in (0,1) for k in ("flow","output"))
        if arm=="pca31":
            assert all(torch.equal(traces["recal"][2][k],table[2][k]) for k in ("flow","output"))
        byref={}
        for ref in {"dense","recal"}:
            if arm==ref:
                continue
            rows=[]
            for s,t in enumerate(table):
                row={}
                for k in ("flow","output"):
                    truth=traces[ref][s][k].double()
                    row[k+"_relative_l2"]=float((t[k].double()-truth).norm()/truth.norm())
                rows.append(row)
            byref[ref]=dict(steps=rows,**ev.pixel_metrics(out/"260"/ref/"video.mp4",out/"260"/arm/"video.mp4"))
        result[arm]=dict(mp4_sha256=records[arm]["mp4_sha256"],against=byref)
    ev.publish(out/"comparison.json",dict(lock=lock,arms=result))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("generate","compare","score"))
    parser.add_argument("--arm")
    for opt in ("out","base","checkpoint","official","prompts","cal","frozen","scope","videos"):
        parser.add_argument("--"+opt,type=Path)
    args=parser.parse_args()
    lock=ev.read(Path("LOCK_PROMPT_260.json"))
    ev.PROMPTS={260:lock["underlying_prompt"]}
    ev.ARMS=tuple(lock["arms"])
    if args.command=="score":
        ev.score(args)
    elif args.command=="compare":
        compare(args.out,lock)
    else:
        import compact_attention, pca_residual_attention
        assert args.arm in ev.ARMS
        if args.arm=="compact":
            compact_attention.install()
        if args.arm=="pca31":
            pca_residual_attention.install()
        compact_attention.extra_trace(args)
        ev.run_arm(args)


if __name__=="__main__":
    main()
