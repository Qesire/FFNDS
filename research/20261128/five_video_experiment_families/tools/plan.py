#!/usr/bin/env python3
"""Freeze five-video requests, asset dependencies and resumable work directories.

This program plans and validates. It neither starts a GPU job nor silently
substitutes the frozen runtime for a proposed method.
"""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    raw=json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def require(condition,message):
    if not condition:raise ValueError(message)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists() and path.read_text()!=data:
        raise ValueError('Refusing to overwrite a different frozen artifact: '+str(path))
    path.write_text(data)


def topological(nodes):
    by_id={n['id']:n for n in nodes}
    if len(by_id)!=len(nodes):raise ValueError('Duplicate asset/task ID')
    incoming={n['id']:set(n.get('requires',[])) for n in nodes}
    unknown=sorted(set().union(*incoming.values())-set(by_id)) if incoming else []
    if unknown:raise ValueError('Unknown dependencies: '+repr(unknown))
    result=[]
    while incoming:
        ready=sorted(k for k,v in incoming.items() if not v)
        if not ready:raise ValueError('Cyclic asset dependencies')
        result.extend(ready)
        for k in ready:incoming.pop(k)
        for v in incoming.values():v.difference_update(ready)
    return result


def load_bundle(root):
    root=Path(root).resolve()
    suite=read(root/'protocol/SUITE.json')
    cohort=read(root/'protocol/COHORT.json')
    require(digest(read(root/suite['metric_policy_file']))==suite['metric_policy_sha256'],'Metric policy differs from suite binding')
    for name,expected in suite.get('contract_file_sha256',{}).items():
        require(file_digest(root/name)==expected,'Contract file differs from suite binding: '+name)
    return root,suite,cohort


def validate(suite,cohort):
    sources=cohort['sources'];ids=[s['source_id'] for s in sources]
    require(len(ids)==len(set(ids))==5,'Exactly five source IDs required')
    require(len({s['source_cluster_id'] for s in sources})==5,'Five independent source clusters required')
    require(all(s['seed']==42 and s['current_use']=='DEVELOPMENT_REUSED' for s in sources),'Seed or development status mismatch')
    require(not (set(ids)&set(suite['calibration_source_ids'])),'CAL/DEV leak')
    require(suite.get('cohort_sha256',digest(cohort))==digest(cohort),'Cohort differs from frozen suite')
    families=suite['families'];by_id={f['family_id']:f for f in families}
    require(len(by_id)==len(families),'Duplicate family')
    for f in families:
        require(f['quality_videos']==5 and f['source_ids']==ids and f['seed']==42,'Family source count, order or seed mismatch')
        require(f['model_namespace'] in ('d4','native40'),'Unknown model namespace')
        require(f['recipe_sha256']==digest(f['recipe']),'Recipe digest mismatch')
        ref=f.get('reference_family')
        if ref:
            require(ref in by_id and by_id[ref]['model_namespace']==f['model_namespace'],'Cross-model quality reference')
        if f.get('full_steps') is not None:
            fs=f['full_steps'];require(fs==sorted(set(fs)) and all(0<=s<40 for s in fs),'Invalid native-step mask')
            require(set(range(4)).issubset(fs) and set(range(15,19)).issubset(fs),'Expert warmup missing')
            require(f['native_branch_calls_per_video']==2*len(fs),'CFG branch budget mismatch')
    pairs=[('d4_c64_sidecar','d4_c64_decoded'),('d4_c128i8_sidecar','d4_c128i8_decoded')]
    for a,b in pairs:
        fa,fb=by_id[a],by_id[b]
        differences={k for k in set(fa['recipe'])|set(fb['recipe']) if fa['recipe'].get(k)!=fb['recipe'].get(k)}
        require(differences=={'probe_base_policy','dynamic_exact_C_P_sidecar'},'Observation pair changes extra recipe fields: '+repr(differences))
        require(fa['recipe']['alpha']==fb['recipe']['alpha']==6.4,'Ridge changed')
    for a,b in [('d4_c64_sidecar','d4_c128i8_sidecar'),('d4_c64_decoded','d4_c128i8_decoded')]:
        ra,rb=by_id[a]['recipe'],by_id[b]['recipe']
        differences={k for k in set(ra)|set(rb) if ra.get(k)!=rb.get(k)}
        require(differences=={'codec','encoder_asset','int8_recipe'},'Codec pair changes extra recipe fields: '+repr(differences))
    for group in suite['comparison_groups']:
        require(all(x in by_id for x in group['family_ids']),'Comparison family missing')
    return {'status':'PASS_STATIC_SUITE_CONTRACT','families':len(families),'core_families':sum(f['tier']=='core' for f in families),'sources':ids,'new_GPU_jobs':0}


def selection(suite,names,conditional=False):
    by_id={f['family_id']:f for f in suite['families']}
    selected=set(names or [f['family_id'] for f in suite['families'] if f['tier']=='core' or conditional])
    if not selected<=set(by_id):raise ValueError('Unknown families: '+repr(selected-set(by_id)))
    changed=True
    while changed:
        changed=False
        for k in list(selected):
            deps=list(by_id[k].get('required_families',[]))
            ref=by_id[k].get('reference_family')
            if ref:deps.append(ref)
            for dep in deps:
                if dep not in selected:selected.add(dep);changed=True
    return [f for f in suite['families'] if f['family_id'] in selected]


def build_plan(suite,cohort,families,quality_mode,timing):
    nodes=[]
    def add(key,kind,requires=(),**other):
        node={'id':key,'kind':kind,'requires':list(requires),'status':'PLANNED',**other}
        nodes.append(node);return key
    # Artifact classes are shared; runtime request/branch state is never shared.
    for asset in suite['assets']:
        add(asset['id'],asset['kind'],asset.get('requires',[]),**{k:v for k,v in asset.items() if k not in ('id','kind','requires')})
    source_ids=[s['source_id'] for s in cohort['sources']]
    for source in cohort['sources']:
        add('input:'+source['source_id'],'external_input',['private_source_catalog'],source_id=source['source_id'],identity={k:source[k] for k in ('image_sha256','prompt_sha256','seed','source_cluster_id')})
    by_id={f['family_id']:f for f in families}
    fork_ids=[f['family_id'] for f in families if f.get('prefix_fork_eligible')]
    quality_tasks={}
    if quality_mode=='prefix-fork' and fork_ids:
        for source in source_ids:
            deps=['input:'+source,'d4_model_binding','d4_frozen_cal','adapter:d4_codec','acceptance:d4_codec','adapter:d4_prefix_fork','acceptance:d4_prefix_fork']
            for fid in fork_ids:deps+=by_id[fid].get('asset_requires',[])
            key=add('fork:'+source,'quality_prefix_fork',sorted(set(deps)),source_id=source,family_ids=fork_ids,shared_steps=[0,1,2],fork_step=3,one_source_at_a_time=True,official_request_latency_eligible=False,official_peak_memory_eligible=False,runner_contract='D4_PREFIX_FORK_V1')
            for fid in fork_ids:quality_tasks[(fid,source)]=key
    for family in families:
        fid=family['family_id'];namespace=family['model_namespace']
        for source in source_ids:
            key=quality_tasks.get((fid,source))
            if key is None:
                deps=['input:'+source]+family['asset_requires']
                key=add('quality:'+fid+':'+source,'reference_import' if family.get('archive_reuse') else 'quality_full_request',deps,family_id=fid,source_id=source,model_namespace=namespace,method_sha256=digest(family['recipe']),runner_contract=family['runner_contract'],quality_originals=1,official_request_latency_eligible=False,archive_reuse=family.get('archive_reuse',False))
                quality_tasks[(fid,source)]=key
            records=['mp4_sha256','decoded_rgb24_sha256','recipe_sha256','source_binding','initial_noise_sha256','step_trace','actual_counters']
            records+=['historical_generation_binding','final_latent_sha256_or_UNAVAILABLE'] if family.get('archive_reuse') else ['final_latent_sha256']
            add('video:'+fid+':'+source,'video_artifact',[key],family_id=fid,source_id=source,path='families/'+fid+'/quality/'+source+'.mp4',must_record=records)
        ref=family.get('reference_family')
        deps=['metric_binding']+['video:'+fid+':'+s for s in source_ids]
        if ref:deps+=['video:'+ref+':'+s for s in source_ids]
        add('metrics:'+fid,'source_paired_scoring',deps,family_id=fid,reference_family=ref,score_cache_key=['video_sha256','image_sha256','dimension','metric_scope_sha256','evaluator_sha256','weight_sha256','preprocess_version','scoring_seed'],statistical_unit='source_cluster',expected_rows=5)
        if family.get('diagnostic_kind'):
            diagnostic_deps=list(family.get('diagnostic_requires',[]))
            if family['model_namespace']=='native40':
                owner=add('owner_trace:'+fid,'candidate_owned_trace',['video:'+fid+':'+s for s in source_ids],family_id=fid,source_ids=source_ids,own_input_and_history_only=True,requires_native_history_mask=True,missing_trace_policy='reproduce the same bound family; never substitute Dense trace')
                diagnostic_deps.append(owner)
            add('diagnostic:'+fid,'untimed_mechanism_replay',diagnostic_deps,family_id=fid,scope=family['diagnostic_kind'],windows=family.get('diagnostic_windows'),actual_candidate_teacher_calls_must_be_counted=True)
        if family['role']=='candidate':
            add('screen:'+fid,'screen_decision',['metrics:'+fid],family_id=fid,policy='protocol/METRIC_POLICY.json',requires_decision='PASS',producer='five-source quality and identity screen; no default promotion')
        if timing and family['role']=='candidate':
            for source in source_ids:
                ref_requires=by_id[ref].get('timing_asset_requires',by_id[ref]['asset_requires'])
                add('timing:'+fid+':'+source,'fresh_paired_full_requests',sorted(set(['screen:'+fid,'input:'+source]+family['asset_requires']+ref_requires)),family_id=fid,source_id=source,candidate_full_requests=1,reference_full_requests=1,reference_family=ref,activation='predeclared_screen_pass',same_allocation=True,order='AB for even source index; BA for odd source index',archive_seconds_eligible=False,prefix_fork_eligible=False)
    selected=set(by_id)
    for group in suite['comparison_groups']:
        fs=[x for x in group['family_ids'] if x in selected]
        contrasts=[pair for pair in group.get('contrasts',[]) if all(x in selected for x in pair)]
        if group.get('contrasts'):
            fs=[x for x in fs if any(x in pair for pair in contrasts)]
        if len(fs)>1:
            deps=['metrics:'+x for x in fs]+['diagnostic:'+x for x in fs if by_id[x].get('diagnostic_kind')]
            add('comparison:'+group['group_id'],'comparison_report',deps,family_ids=fs,contrasts=contrasts,coverage='FULL' if set(fs)==set(group['family_ids']) else 'PARTIAL_EXPLICIT',reference_only=True,extra_quality_renders=0)
    # Only retained/generated videos feed scoring. Dense traces are never a
    # runtime dependency of a closed-loop surrogate or of its native teachers.
    for node in nodes:
        if node['kind'] in ('quality_full_request','quality_prefix_fork'):
            require(not any('dense_trace' in x or 'dev_teacher' in x for x in node['requires']),'Offline teacher data used as online input')
    used={n['id'] for n in nodes if n['kind'] in ('video_artifact','source_paired_scoring','comparison_report','untimed_mechanism_replay','fresh_paired_full_requests')}
    by_node={n['id']:n for n in nodes}
    stack=list(used)
    while stack:
        item=stack.pop()
        if item not in by_node:raise ValueError('Missing asset node '+item)
        for dep in by_node[item]['requires']:
            if dep not in used:used.add(dep);stack.append(dep)
    nodes=[n for n in nodes if n['id'] in used]
    order=topological(nodes)
    retained={n['id']:n for n in nodes}
    def online_ancestors(key):
        found=set();pending=list(retained[key]['requires'])
        while pending:
            dep=pending.pop()
            if dep not in found:
                found.add(dep)
                if retained[dep]['kind']!='screen_decision':pending.extend(retained[dep]['requires'])
        return found
    for node in nodes:
        if node['kind'] in ('quality_full_request','quality_prefix_fork'):
            forbidden=[key for key in online_ancestors(node['id']) if 'dense_trace' in key or 'dev_teacher' in key]
            # A declared gate may use earlier experiments, but no oracle trace
            # is an online input. Gate dependencies remain review artifacts.
            if forbidden:
                raise ValueError('Offline teacher trace in runtime dependency ancestry: '+node['id'])
    primary=5*len(families)
    reused=5*sum(bool(f.get('archive_reuse')) for f in families)
    return {'schema':'FFNDS_FIVE_VIDEO_TASK_DAG_V1','suite_id':suite['suite_id'],'suite_sha256':digest(suite),'quality_mode':quality_mode,'selected_families':[f['family_id'] for f in families],'budget':{'quality_slots':primary,'max_archived_quality_reuse':reused,'new_quality_originals_if_reuse_verified':primary-reused,'new_quality_originals_without_reuse':primary,'candidate_timing_full_requests_if_all_pass':5*sum(f['role']=='candidate' for f in families) if timing else 0,'reference_timing_full_requests_if_all_pass':5*sum(f['role']=='candidate' for f in families) if timing else 0,'timing_is_additional_to_quality':True,'warmups_calibration_diagnostics':'separate producer receipts; never counted as independent video sources'},'nodes':nodes,'topological_order':order}


def materialize(args,root,suite,cohort):
    validate(suite,cohort)
    families=selection(suite,args.family,args.include_conditional)
    if args.d4_reference=='render':
        families=copy.deepcopy(families)
        for family in families:
            if family['family_id']=='d4_frozen_reference':
                family['archive_reuse']=False
                family['asset_requires']=family['timing_asset_requires']
                family['runner_contract']='D4_FROZEN_FRESH_RENDER_V1'
    plan=build_plan(suite,cohort,families,args.quality_mode,args.include_timing)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    lock={'suite_id':suite['suite_id'],'suite_sha256':digest(suite),'cohort_sha256':digest(cohort),'selected_families':plan['selected_families'],'quality_mode':args.quality_mode,'include_timing':args.include_timing,'d4_reference':args.d4_reference}
    write(out/'SUITE_LOCK.json',lock)
    write(out/'TASK_DAG.json',plan)
    write(out/'protocol/COHORT.json',cohort)
    write(out/'protocol/MODELS.json',suite['model_contracts'])
    for filename in ('SUITE.json','METRIC_POLICY.json','NATIVE40_CONTRACT.json','SCHEDULES.json'):
        write(out/'protocol'/filename,read(root/'protocol'/filename))
    for name in suite.get('contract_file_sha256',{}):
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True)
        data=(root/name).read_bytes()
        if target.exists() and target.read_bytes()!=data:raise ValueError('Refusing to overwrite a different contract: '+name)
        target.write_bytes(data)
    for folder in ('shared/inputs','shared/calibration/d4','shared/calibration/native40','shared/compiled/d4','shared/references/d4','shared/references/native40','shared/traces/native40','shared/metric_cache','receipts','runtime_private','comparisons'):
        (out/folder).mkdir(parents=True,exist_ok=True)
    for family in families:
        directory=out/'families'/family['family_id']
        write(directory/'SPEC.json',family)
        for folder in ('quality','latents','traces','diagnostics','timing','metrics','logs'):(directory/folder).mkdir(parents=True,exist_ok=True)
        for source in cohort['sources']:
            request={'schema':'FFNDS_FIVE_VIDEO_REQUEST_V1','suite_id':suite['suite_id'],'suite_sha256':digest(suite),'family_id':family['family_id'],'recipe_sha256':digest(family['recipe']),'source_id':source['source_id'],'source_cluster_id':source['source_cluster_id'],'image_sha256':source['image_sha256'],'prompt_sha256':source['prompt_sha256'],'seed':42,'geometry':cohort['geometry'],'model_namespace':family['model_namespace'],'runner_contract':family['runner_contract'],'recipe':family['recipe'],'quality_outputs':{'video':'quality/'+source['source_id']+'.mp4','final_latent':'latents/'+source['source_id']+'.safetensors','receipt':'quality/'+source['source_id']+'.json'},'runtime_binding_status':'UNRESOLVED','actual_video_status':'NOT_GENERATED'}
            write(directory/'requests'/(source['source_id']+'.json'),request)
    template={'schema':'FFNDS_EXTERNAL_ARTIFACT_RECEIPT_V1','suite_sha256':digest(suite),'asset_id':'REPLACE_WITH_TASK_DAG_ID','spec_sha256':None,'status':'TEMPLATE_NOT_COMPLETE','decision':None,'evidence_kind':None,'producer_identity':{'implementation_sha256':None,'runtime_binding_sha256':None},'files':[{'path':'ABSOLUTE_OR_RELATIVE_ARTIFACT_PATH','sha256':None}],'notes':'Actual producer output only. Acceptance needs TARGET_DEVICE_MODEL_ACCEPTANCE; acceptance/resource/screen nodes need decision PASS. Set COMPLETE only after actual files and evidence are checked.'}
    write(out/'protocol/RECEIPT_TEMPLATE.json',template)
    print(json.dumps({'status':'PLAN_MATERIALIZED_NO_GPU_JOBS','root':str(out),'budget':plan['budget'],'nodes':len(plan['nodes'])},ensure_ascii=False,indent=2))


def status(args):
    plan=read(args.root/'TASK_DAG.json');by_id={n['id']:n for n in plan['nodes']}
    observed={};invalid=[];duplicates=set()
    for path in sorted((args.root/'receipts').glob('*.json')):
        try:
            receipt=read(path);key=receipt.get('asset_id')
            require(key in by_id and receipt['suite_sha256']==plan['suite_sha256'],'Unknown asset or suite fingerprint mismatch')
            require(receipt['spec_sha256']==digest(by_id[key]),'Task fingerprint mismatch')
            require(receipt['status']=='COMPLETE' and receipt.get('files'),'No actual artifacts')
            if key in observed or key in duplicates:
                observed.pop(key,None);duplicates.add(key)
                raise ValueError('Duplicate receipt for asset; all copies quarantined')
            for f in receipt['files']:
                p=Path(f['path']);p=p if p.is_absolute() else args.root/p
                require(p.is_file() and file_digest(p)==f['sha256'],'Missing or changed artifact')
            observed[key]={'path':str(path),'receipt':receipt}
        except (AssertionError,KeyError,OSError,ValueError) as error:invalid.append({'receipt':str(path),'reason':str(error)})
    complete={};ready=[];blocked=[];unusable=[]
    for key in plan['topological_order']:
        node=by_id[key]
        missing=[d for d in node['requires'] if d not in complete]
        if key in observed:
            receipt=observed[key]['receipt']
            decision_required=node['kind'] in ('screen_decision','acceptance','resource_preflight')
            decision_ok=not decision_required or receipt.get('decision')=='PASS'
            device_ok=node['kind']!='acceptance' or receipt.get('evidence_kind')=='TARGET_DEVICE_MODEL_ACCEPTANCE'
            if not missing and decision_ok and device_ok:complete[key]=observed[key]['path'];continue
            unusable.append({'id':key,'missing':missing,'decision':receipt.get('decision'),'decision_PASS_required':decision_required,'target_device_model_evidence_required':node['kind']=='acceptance'})
        row={'id':key,'kind':node['kind'],'missing':missing}
        (blocked if missing else ready).append(row)
    print(json.dumps({'status':'ARTIFACT_INVENTORY_ONLY','observed_valid_file_receipts':len(observed),'usable_with_dependencies':len(complete),'ready_for_its_named_producer':ready,'blocked':blocked,'observed_but_unusable':unusable,'invalid_receipts':invalid,'GPU_jobs_started':0},ensure_ascii=False,indent=2))


def bind_inputs(args,cohort):
    raw=read(args.catalog);rows=raw['sources'] if isinstance(raw,dict) else raw
    by_id={r['source_id']:r for r in rows};resolved=[]
    if len(by_id)!=len(rows):raise ValueError('Duplicate source ID in private catalog')
    for expected in cohort['sources']:
        row=by_id[expected['source_id']];path=Path(row['image_path']).expanduser()
        if not path.is_absolute():path=args.catalog.resolve().parent/path
        prompt=row['prompt']
        if file_digest(path)!=expected['image_sha256']:raise ValueError('Image identity mismatch: '+expected['source_id'])
        if hashlib.sha256(prompt.encode('utf-8')).hexdigest()!=expected['prompt_sha256']:raise ValueError('Prompt identity mismatch: '+expected['source_id'])
        if row.get('seed',42)!=42:raise ValueError('Seed mismatch')
        resolved.append({**expected,'image_path':str(path.resolve()),'prompt':prompt})
    write(args.out,{'schema':'FFNDS_RESOLVED_FIVE_SOURCES_V1','catalog_sha256':file_digest(args.catalog),'sources':resolved})
    print(json.dumps({'status':'FIVE_INPUT_IDENTITIES_VERIFIED','sources':[s['source_id'] for s in resolved],'output':str(args.out),'public_protocol_contains_prompt_text':False}))


def summarize(args,suite,cohort):
    rows=list(csv.DictReader(args.input.open(newline='')))
    required={'family_id','source_id','reference_family','metric','candidate','reference'}
    if not rows or not required<=set(rows[0]):raise ValueError('Missing paired-results columns')
    ids=[s['source_id'] for s in cohort['sources']];families={f['family_id'] for f in suite['families']}
    namespaces={f['family_id']:f['model_namespace'] for f in suite['families']}
    groups={}
    for row in rows:
        if row['family_id'] not in families or row['source_id'] not in ids:raise ValueError('Unbound family/source')
        if row['reference_family'] not in families or namespaces[row['family_id']]!=namespaces[row['reference_family']]:raise ValueError('Unbound or cross-model reference family')
        key=(row['family_id'],row['reference_family'],row['metric']);groups.setdefault(key,[]).append(row)
    result=[]
    for (family,reference,metric),items in sorted(groups.items()):
        seen=[r['source_id'] for r in items]
        if len(set(seen))!=len(seen):raise ValueError('Repeated rows are not independent source replicates; aggregate repeats first')
        if set(seen)!=set(ids):
            result.append({'family_id':family,'metric':metric,'status':'PARTIAL','missing_sources':sorted(set(ids)-set(seen))});continue
        pairs=[]
        for r in items:
            a,b=float(r['candidate']),float(r['reference'])
            if not (math.isfinite(a) and math.isfinite(b)):raise ValueError('Nonfinite metric')
            pairs.append({'source_id':r['source_id'],'candidate':a,'reference':b,'difference':a-b})
        diff=[r['difference'] for r in pairs]
        entry={'family_id':family,'reference_family':reference,'metric':metric,'status':'COMPLETE_FIVE_DEVELOPMENT_SOURCES','n_sources':5,'pairs':pairs,'mean_difference':statistics.fmean(diff),'median_difference':statistics.median(diff),'min_difference':min(diff),'max_difference':max(diff),'negative_differences':sum(x<0 for x in diff),'positive_differences':sum(x>0 for x in diff),'generalization_claim':False}
        if metric in ('warm_wall_s','gpu_step_ms'):
            if not all(r['candidate']>0 and r['reference']>0 for r in pairs):raise ValueError('Timing must be positive')
            entry['geometric_mean_reference_over_candidate']=math.exp(statistics.fmean(math.log(r['reference']/r['candidate']) for r in pairs))
            entry['timing_receipt_validation_required']=True
        result.append(entry)
    write(args.out,{'schema':'FFNDS_FIVE_SOURCE_PAIRED_SUMMARY_V1','scope':'development screen; no population inference or automatic promotion','artifact_identity_verified':False,'identity_requirement':'Validate producing receipts and paired-input identities before interpreting this numeric CSV summary','groups':result})
    print(json.dumps({'status':'PAIRED_SUMMARY_WRITTEN','groups':len(result),'output':str(args.out)}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parents[1])
    sub=p.add_subparsers(dest='action',required=True)
    sub.add_parser('validate')
    c=sub.add_parser('materialize');c.add_argument('--out',type=Path,required=True);c.add_argument('--family',action='append');c.add_argument('--include-conditional',action='store_true');c.add_argument('--quality-mode',choices=('full','prefix-fork'),default='full');c.add_argument('--include-timing',action='store_true');c.add_argument('--d4-reference',choices=('archive','render'),default='archive')
    s=sub.add_parser('status');s.add_argument('--root',type=Path,required=True)
    b=sub.add_parser('bind-inputs');b.add_argument('--catalog',type=Path,required=True);b.add_argument('--out',type=Path,required=True)
    a=sub.add_parser('summarize');a.add_argument('--input',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=p.parse_args();root,suite,cohort=load_bundle(args.bundle)
    if args.action=='validate':print(json.dumps(validate(suite,cohort),ensure_ascii=False,indent=2))
    elif args.action=='materialize':materialize(args,root,suite,cohort)
    elif args.action=='status':status(args)
    elif args.action=='bind-inputs':bind_inputs(args,cohort)
    elif args.action=='summarize':summarize(args,suite,cohort)


if __name__=='__main__':
    try:main()
    except (ValueError,AssertionError,KeyError,OSError) as exc:
        print('EXPERIMENT_PROTOCOL_ERROR: '+str(exc),file=sys.stderr)
        raise SystemExit(2)
