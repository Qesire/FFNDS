"""Package complete originals and a synchronized player, before scoring finishes.

Default: the available vbi_1095 J/M/D originals, adding F/A when available.
--all requires all 250 originals. --blind adds the frozen 48 A/B review pairs.
No frames are trimmed, resized, interpolated, or re-encoded.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import shutil

from combo_runtime import HERE, digest, load_snapshot, verify_bundle
from eval_common import ARMS
from eval_common import ROOT, GEOMETRY, check_pair, read, require, save

LABELS={"D4":"Dense4", "M00":"BF16 FFN + BF16 attention", "F10":"u0 INT8 FFN + BF16 attention",
        "A01":"BF16 FFN + C128 INT8 decoded-P", "J11":"u0 INT8 FFN + C128 INT8 decoded-P"}


def install_original(source,destination,expected):
    source,destination=Path(source),Path(destination)
    require(digest(source)==expected,"Source original changed: "+str(source))
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        require(digest(destination)==expected,"Existing package original differs")
        return "existing_verified"
    try:
        os.link(source,destination)
        return "hard_link_original_bytes"
    except OSError:
        shutil.copy2(source,destination)
        return "copied_original_bytes"


def player(title,clips,prompt="",blind=False):
    cards="\n".join('<section><h2>'+html.escape(label)+'</h2><video preload="metadata" playsinline src="'+
                    html.escape(path,quote=True)+'"></video><p><a download href="'+html.escape(path,quote=True)+'">下载完整原片</a></p></section>'
                    for label,path in clips)
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>'''+html.escape(title)+'''</title><style>
body{margin:24px auto;max-width:1800px;padding:0 20px;font:16px/1.5 system-ui;background:#111720;color:#ecf1f8}
h1{font-size:25px}h2{font-size:17px;font-weight:600}a{color:#9dcaff}button{padding:9px 18px;font:inherit;border-radius:6px;border:0;margin-right:8px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(600px,100%),1fr));gap:18px}section{background:#1a2432;padding:14px;border-radius:8px}
video{display:block;width:100%;aspect-ratio:832/464;background:#000}input{width:min(850px,80%)}.controls{position:sticky;top:0;padding:16px 0;background:#111720;z-index:2}.note{color:#b9c6d7}
</style><h1>'''+html.escape(title)+'''</h1><p>'''+html.escape(prompt)+'''</p>
<p class="note">每条原片均为 832×464、81 帧、16 fps。播放器只联动播放位置；文件保留全部原始帧。'''+(
"方法身份在独立的评审密钥文件中。请在评审表记录动作、连续性、幅度、细节、遮挡与偏好。" if blind else
"可暂停、拖动进度和下载各条完整原片。画面排版随窗口改变，下载文件保持原始分辨率。")+'''</p>
<div class="controls"><button id="play">同步播放</button><button id="pause">暂停</button><button id="reset">回到首帧</button>
<input id="seek" type="range" min="0" max="5.0625" step="0.0625" value="0"><output id="time">0.000 s</output><span id="error"></span></div>
<div class="grid">'''+cards+'''</div><script>
const vs=[...document.querySelectorAll('video')], master=vs[0], seek=document.querySelector('#seek'), time=document.querySelector('#time');
let playing=false;
const setTime=t=>{for(const v of vs){v.currentTime=t;} seek.value=t; time.value=t.toFixed(3)+' s';};
document.querySelector('#play').onclick=async()=>{try{for(const v of vs)v.currentTime=master.currentTime;await Promise.all(vs.map(v=>v.play()));playing=true;}catch(e){document.querySelector('#error').textContent=e.message;}};
document.querySelector('#pause').onclick=()=>{playing=false;vs.forEach(v=>v.pause());};
document.querySelector('#reset').onclick=()=>{playing=false;vs.forEach(v=>v.pause());setTime(0);};
seek.oninput=()=>setTime(Number(seek.value));
master.onloadedmetadata=()=>seek.max=String(master.duration);
master.onended=()=>{playing=false;vs.forEach(v=>v.pause());};
function tick(){if(playing){const t=master.currentTime;seek.value=t;time.value=t.toFixed(3)+' s';for(const v of vs.slice(1)){if(Math.abs(v.currentTime-t)>1/16)v.currentTime=t;}}requestAnimationFrame(tick);}tick();
</script></html>'''


def package(args):
    verify_bundle()
    run_bytes=args.run.read_bytes()
    run=json.loads(run_bytes)
    run_sha=hashlib.sha256(run_bytes).hexdigest()
    require(run["phase"]=="quality","Expected a quality run (may still be generating)")
    cohort=read(ROOT/"COHORT_BINDING.json")
    rows={r["source_id"]:r for r in run["quality"]}
    people={r["source_id"]:r for r in cohort["sources"]}
    private=read(run["cohort"])
    require(digest(run["cohort"])==run["cohort_sha256"],"Private source manifest changed")
    prompts={r["source_id"]:r["prompt"] for r in private["sources"]}
    ids=[r["source_id"] for r in cohort["sources"]] if args.all else [args.source]
    require(set(ids)<=set(rows),"Requested originals have not all been generated")
    output=args.out.resolve()
    output.mkdir(parents=True,exist_ok=True)
    evaluator=load_snapshot("eval_anchor10")
    manifest=dict(schema="FFNDS_PARTIAL_JOINT_PLAYABLE_ORIGINALS_V1",status="AVAILABLE_ORIGINALS_PACKAGED",
        generation_run=str(args.run.resolve()),generation_run_sha256=run_sha,geometry=GEOMETRY,
        source_ids=ids,package_script_sha256=digest(__file__),reencoded=False,frames_trimmed=False,
        image_identity="frozen 50-source cohort; user-selected first source vbi_1095",records=[],
        human_review_status="SEE_EXISTING_REVIEW_FORM" if (output/"blind/REVIEW_FORM.csv").exists() else "NOT_REVIEWED",
        scoring_required_for_package=False)
    verified=set()
    links=[]
    for sid in ids:
        row=rows[sid]
        require(sid in people,"Unexpected source")
        check_pair(row["arms"])
        available=[a for a in ("J11","M00","D4","F10","A01") if a in ARMS and a in row["artifacts"]]
        require(set(("J11","M00","D4"))<=set(available),"First delivery requires J11, M00, and D4 originals")
        if args.all:
            require(set(available)==set(ARMS),"Full delivery requires all selected originals per source")
        clips=[]
        for arm in available:
            item=row["artifacts"][arm]
            evaluator.decode(item,GEOMETRY)
            verified.add((sid,arm))
            relative=Path("originals")/sid/(arm+".mp4")
            operation=install_original(item["path"],output/relative,item["sha256"])
            manifest["records"].append(dict(source_id=sid,source_cluster_id=people[sid]["source_cluster_id"],
                arm=arm,file=relative.as_posix(),sha256=item["sha256"],rgb_sha256=item["rgb_sha256"],
                original_path=item["path"],receipt=item["receipt"],receipt_sha256=item["receipt_sha256"],
                final_latent=item["final_latent"],transport=operation,decoded_full_video_verified=True))
            clips.append((LABELS[arm],relative.as_posix()))
        page=sid+".html"
        (output/page).write_text(player(sid+" · 四步完整视频对照",clips,prompts[sid]))
        links.append((sid,page))
    manifest["original_count"]=len(manifest["records"])
    if args.all:
        require(manifest["original_count"]==len(ids)*len(ARMS),"Incomplete originals for the selected arms")
    if args.blind:
        review_ids=cohort["blind_review_source_ids"]
        require(set(review_ids)<=set(rows),"The fixed 24 blind-review sources are not yet available")
        blind=output/"blind"
        blind.mkdir(exist_ok=True)
        key=[]
        checklist=[]
        pages=[]
        ordinals={}
        for stratum in ("natural","structured","subject"):
            selected=[s for s in review_ids if people[s]["stratum"]==stratum]
            require(len(selected)==8,"Frozen blind review requires eight sources per stratum")
            ordinals.update({sid:i for i,sid in enumerate(selected)})
        for i,sid in enumerate(review_ids):
            for j,reference in enumerate(("M00","D4")):
                pair=f"pair_{2*i+j+1:03d}"
                methods=("J11",reference) if (ordinals[sid]+j)%2==0 else (reference,"J11")
                clips=[]
                assignments={}
                for label,arm in zip(("A","B"),methods):
                    require(arm in rows[sid]["artifacts"],"Incomplete blind pair")
                    item=rows[sid]["artifacts"][arm]
                    if (sid,arm) not in verified:
                        evaluator.decode(item,GEOMETRY)
                        verified.add((sid,arm))
                    relative=Path(pair)/(label+".mp4")
                    install_original(item["path"],blind/relative,item["sha256"])
                    clips.append((label,relative.as_posix()))
                    assignments[label]=dict(arm=arm,sha256=item["sha256"],rgb_sha256=item["rgb_sha256"])
                (blind/(pair+".html")).write_text(player(pair+" · "+sid,clips,prompts[sid],blind=True))
                pages.append((pair+" · "+sid,pair+".html"))
                key.append(dict(pair_id=pair,source_id=sid,stratum=people[sid]["stratum"],comparison="J11/"+reference,assignments=assignments))
                checklist.append(dict(pair_id=pair,source_id=sid,status="NOT_REVIEWED",reviewer="",prompt_action="",
                    continuity="",motion_amplitude="",layout_detail="",occlusion="",preference_A_B_tie="",reason=""))
        key_value=dict(blind_pairs=48,source_ids=review_ids,balanced_A_B_within_each_stratum_and_comparison=True,pairs=key)
        key_path=output/"REVIEW_KEY.json"
        if key_path.exists():
            require(read(key_path)==key_value,"Existing blind assignment key differs; preserve the existing review package")
        else:
            save(key_path,key_value)
        form=blind/"REVIEW_FORM.csv"
        fieldnames=list(checklist[0])
        if form.exists():
            with form.open(newline="",encoding="utf-8-sig") as stream:
                reader=csv.DictReader(stream)
                previous=list(reader)
                fieldnames+= [k for k in (reader.fieldnames or []) if k not in fieldnames]
            known={r["pair_id"]:r for r in checklist}
            require(len({r["pair_id"] for r in previous})==len(previous),"Duplicate existing review pair")
            for row in previous:
                require(row["pair_id"] in known and row["source_id"]==known[row["pair_id"]]["source_id"],
                        "Existing review source/pair identity differs")
            preserved={r["pair_id"]:r for r in previous}
            checklist=[dict(r,**preserved.get(r["pair_id"],{})) for r in checklist]
        temporary=form.with_suffix(".csv.pending")
        with temporary.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fieldnames);writer.writeheader();writer.writerows(checklist)
        temporary.replace(form)
        edited=sum(any(str(v).strip() for k,v in row.items() if k not in ("pair_id","source_id","status")) or
                   row.get("status","NOT_REVIEWED") not in ("","NOT_REVIEWED") for row in checklist)
        review_status="NOT_REVIEWED" if edited==0 else "PARTIAL" if edited<48 else "REVIEW_ENTRIES_PRESENT"
        write_index(blind/"index.html","48 组完整原片盲审",pages)
        manifest["human_review_status"]=review_status
        manifest["blind_review"]=dict(pairs=48,status=review_status,pairs_with_entries=edited,
            index="blind/index.html",form="blind/REVIEW_FORM.csv",key="REVIEW_KEY.json")
    write_index(output/"index.html","四步缓存组合 · 完整视频对照",links)
    save(output/"ORIGINALS_MANIFEST.json",manifest)
    return manifest


def write_index(path,title,links):
    body="".join('<li><a href="'+html.escape(file,quote=True)+'">'+html.escape(label)+'</a></li>' for label,file in links)
    Path(path).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(title)+
        '</title><style>body{max-width:900px;margin:40px auto;font:18px/1.7 system-ui;padding:0 20px}a{color:#165ca4}</style><h1>'+html.escape(title)+
        '</h1><p>完整 81 帧原片；同步播放、暂停和进度联动。人工评审状态见独立评审表。</p><ul>'+body+'</ul></html>')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--source",default="vbi_1095")
    p.add_argument("--all",action="store_true")
    p.add_argument("--blind",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    result=package(args)
    print("PACKAGED",result["original_count"],"complete originals",args.out/"index.html")


if __name__=="__main__":
    main()
