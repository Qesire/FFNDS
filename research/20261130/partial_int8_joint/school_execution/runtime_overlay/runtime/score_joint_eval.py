"""Run the unchanged seven official evaluator commands with per-dimension attempt receipts.

The frozen evaluator resumes exact-bound per-arm parts. This wrapper does not
alter official score functions, preprocessing, normalization, seeds, or models.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys

from combo_runtime import HERE,digest,load_snapshot,verify_bundle
from eval_common import DIMS,read,require,save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binding",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dim",action="append",choices=DIMS)
    p.add_argument("--vbench-env",type=Path,
                   help="Run the evaluator in its frozen Python 3.10 environment")
    args=p.parse_args()
    evaluator_python=sys.executable
    evaluator_env=None
    if args.vbench_env:
        env_root=args.vbench_env.resolve()
        evaluator_python=str(env_root/"bin/python3.10")
        require(Path(evaluator_python).is_file(),"VBench Python 3.10 is missing")
        evaluator_env=dict(os.environ, PATH=str(env_root/"bin")+os.pathsep+os.environ["PATH"],
                           LD_LIBRARY_PATH=str(env_root/"lib"))
    args.binding,args.out=args.binding.resolve(),args.out.resolve()
    verify_bundle()
    binding=load_snapshot("eval_anchor10").load_binding(args.binding)
    binding_sha=digest(args.binding)
    args.out.mkdir(parents=True,exist_ok=True)
    receipts=args.out/"attempts"
    receipts.mkdir(exist_ok=True)
    failures=[]
    for dim in args.dim or DIMS:
        path=receipts/(dim+".json")
        previous=read(path) if path.exists() else None
        if previous:
            require(previous["binding_sha256"]==binding_sha,"Existing score attempt belongs to another binding")
        command=[evaluator_python,str(HERE/"source/eval_anchor10.py"),"vbench","--binding",str(args.binding),
                 "--dim",dim,"--out",str(args.out)]
        attempt=(previous["attempt"]+1) if previous else 1
        logfile=receipts/(dim+f".attempt{attempt:03d}.log")
        state=dict(dimension=dim,status="RUNNING",attempt=attempt,binding_sha256=binding_sha,
                   evaluator_sha256=binding["evaluator_sha256"],scope_sha256=binding["metric_scope_sha256"],
                   command=command,started_utc=datetime.now(timezone.utc).isoformat(),log=str(logfile))
        save(path,state)
        print("SCORING",dim,"attempt",attempt,flush=True)
        try:
            with logfile.open("w") as stream:
                completed=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=evaluator_env,check=False)
            state["returncode"]=completed.returncode
            score=args.out/(dim+".json")
            state["status"]="COMPLETE" if completed.returncode==0 and score.exists() else "ERROR"
            if state["status"]=="COMPLETE":
                require(read(score)["binding_sha256"]==binding_sha,"Scorer output binding differs")
                state["score_sha256"]=digest(score)
        except BaseException as error:
            state.update(status="ERROR",error=dict(type=type(error).__name__,message=str(error)))
            state["finished_utc"]=datetime.now(timezone.utc).isoformat()
            save(path,state)
            raise
        state["finished_utc"]=datetime.now(timezone.utc).isoformat()
        save(path,state)
        if state["status"]=="ERROR":
            failures.append(dim)
    if failures:
        raise SystemExit("Official scoring failed for "+", ".join(failures)+"; see preserved attempt logs")


if __name__=="__main__":
    main()
