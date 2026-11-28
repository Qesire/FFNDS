#!/usr/bin/env python3
"""Assemble the immutable experiment catalogue from reviewed source designs."""
import json
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from plan import digest, validate, build_plan


def load(p):return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def main():
    root=Path(__file__).resolve().parents[1]
    audit=load(root/'RUNTIME_BINDINGS.json')
    d4=load(root/'fourstep_families.json')
    n40=load(root/'native40_families.json')
    contract_files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'contracts').glob('*.md'))}
    ids=audit['source_order']
    cohort={'schema':'FFNDS_FIVE_VIDEO_COHORT_V1','cohort_id':'dev5_graph_state_fixed_20261128','evidence_commit':audit['evidence_head'],'sources':audit['sources'],'geometry':audit['geometry'],'private_catalog_required':True,'calibration_source_ids':audit['calibration']['source_ids'],'archive_bindings':audit['archive_bindings'],'statistical_unit':'source_cluster','sample_scope':'DEVELOPMENT_REUSED; five already exposed stress/median sources, no heldout claim'}
    families=[]
    def add(fid,namespace,role,phase,recipe,requires,**kw):
        f={'family_id':fid,'model_namespace':namespace,'role':role,'phase':phase,'tier':'core','quality_videos':5,'source_ids':ids,'seed':42,'recipe':recipe,'recipe_sha256':digest(recipe),'asset_requires':requires,'archive_reuse':False,'reference_family':None,'required_families':[],'runtime_status':'IMPLEMENTATION_OR_EXECUTION_BINDING_REQUIRED',**kw}
        families.append(f)
    add('d4_frozen_reference','d4','reference','D0',{'method':'BF16 wide8192 + high OUT-ABS + low mass-centered OUT-D','steps':4,'expert_schedule':['high','high','low','low'],'native_anchor_steps':[0,2],'tile_rows':8192,'native_P_rows':64,'method_binding_sha256':audit['archive_bindings']['method_binding_sha256']},['d4_reference_archive'],runner_contract='D4_VERIFIED_REFERENCE_IMPORT_V1',archive_reuse=True,timing_asset_requires=['d4_model_binding','d4_frozen_cal','d4_frozen_runtime_binding'],fresh_reference_option='materialize --d4-reference render; archive then not required')
    for f in d4['families']:
        if f.get('stage')=='CONDITIONAL_FOLLOWUP':continue
        recipe={k:v for k,v in f.items() if k not in ('family_id','quality_videos','source_ids','seed','geometry','status','prerequisites','source_quality_baseline_family','timing_reference','encoder_shared_with')}
        recipe['int8_recipe']=d4['int8_recipe'] if f['codec']=='c128_int8' else None
        recipe['codec_arithmetic']={'c64':'same frozen BF16 basis bits; FP32 accumulation for C@B and code@B.T with TF32 disabled; code and reconstructed C rounded RNE to BF16','int8':'anchor BF16 C converted to FP32; FP32 full-group max/127; RNE signed INT8; FP32 code*scale then RNE to BF16','readout':'reconstructed BF16 C enters unchanged frozen readout arithmetic; exact sidecar is original BF16 C_P'}
        recipe['runtime_policy']='preserve frozen graph; no combined_graph or staged rewrite'
        recipe['execution_contract_sha256']=contract_files['contracts/D4_EXECUTION.md']
        recipe['sidecar_layout']='natural production layout; report 0.024414GiB exact-P sidecar explicitly'
        required=['d4_model_binding','d4_frozen_cal','adapter:d4_codec','acceptance:d4_codec']
        if f['codec']=='c_rank64_bf16':required+=['d4_c64_basis']
        diagnostic_requires=['capture:d4_dev_panels','adapter:d4_codec']+(['d4_c64_basis'] if f['codec']=='c_rank64_bf16' else [])
        add(f['family_id'],'d4','candidate','D1',recipe,required,runner_contract='D4_C_ONLY_CODEC_FAMILY_V1',reference_family='d4_frozen_reference',prefix_fork_eligible=True,diagnostic_kind='same frozen current-input P64+H448 windows; codec/observation contrasts before and after actual block tail',diagnostic_requires=diagnostic_requires)
    for f in n40['families']:
        fid=f['family_id'];sid=f['schedule_id']
        recipe={'mechanism':f['mechanism'],'parameters':f['parameters'],'model_namespace':'native40','schedule_id':sid,'schedule':n40['schedules'].get(sid),'native40_contract':'protocol/NATIVE40_CONTRACT.json','solver_history':'native UniPC; never clear merely at expert switch','capture_policy':'quality passes may collect trace; clean timing is separate'}
        required=['native40_model_binding','adapter:native40_dense','acceptance:native40_dense']
        details={}
        if fid=='n40_dense':
            role='reference';runner='NATIVE40_DENSE_REFERENCE_V1';details['native_branch_calls_per_video']=80
            recipe['trace']={'latent_states':41,'guided_flows':40,'dtype':'float32','native_only':True}
        elif 'layer_' in fid:
            role='candidate';runner='NATIVE40_LAYERWISE_FAMILY_V1'
            required+=['native40_layer_cal','adapter:native40_layer','acceptance:native40_layer','host_cache_capacity_binding']
            if sid=='W8':required+=['gate:native40_w8'];details['required_families']=['n40_layer_w4_host']
            details['network_branch_calls_per_video']=80
            details['native_anchor_branch_calls_per_video']=2*len(n40['schedules'][sid]['native_anchor_steps'])
            details['diagnostic_kind']='same-current-input H rows through attention and FFN; exact host lifecycle and transfer ledger'
            details['diagnostic_requires']=['native40_model_binding','native40_layer_cal','adapter:native40_layer']
            details['diagnostic_windows']={'layers':[0,19,39],'steps':[1,9,16,24,36],'CFG_branches':['unconditional','conditional'],'P_rows':64,'H_rows':256,'separate_teacher_and_transfer_cost_ledger':True}
            details['recipe_completeness']='STRUCTURE_FROZEN_ORIGINAL40_CAL_TRAINING_BINDING_REQUIRED'
        else:
            role='candidate';runner='NATIVE40_GUIDED_FLOW_FAMILY_V1'
            required+=['adapter:guided_flow','acceptance:guided_flow']
            recipe['common_flow_contract']=n40['common_flow_contract']
            recipe['predictor_contract_sha256']=contract_files['contracts/NATIVE40_PREDICTORS.md']
            details['full_steps']=n40['schedules'][sid]['native_steps']
            details['native_branch_calls_per_video']=2*len(details['full_steps'])
            details['diagnostic_kind']='same current input and same native history; cross-replay all four predictor formulas; teacher does not update generation'
            details['diagnostic_requires']=['capture:native40_dense_trace','native40_model_binding','adapter:guided_flow']
            details['diagnostic_windows']={'steps':[6,21,32],'owner':'this family own closed-loop trajectory','teacher_windows_per_family':15,'native_CFG_branch_calls_per_family':30,'same_window_predictors':['hold','velocity_generator_reference','scalar_input_response_control','input_multisecant_rank2'],'aggregation_group':'S18_primary_four_owner'}
            if f['optional']:
                required+=['gate:flow_extension']
                details['required_families']=['n40_flow_hold_s18','n40_flow_vgen_s18','n40_flow_scalar_s18','n40_flow_ms_r2_s18']
                details['diagnostic_windows']['aggregation_group']='separate_extension_never_add_to_S18_primary'
                details['diagnostic_windows']['same_window_predictors']=['input_multisecant_rank2','input_multisecant_rank3'] if fid=='n40_flow_ms_r3_s18' else ['velocity_generator_reference','input_multisecant_rank2']
                if sid=='S14':details['required_families'].append('n40_flow_vgen_s14' if fid=='n40_flow_ms_r2_s14' else 'n40_flow_ms_r2_s14')
        add(fid,'native40',role,f['phase'],recipe,required,runner_contract=runner,reference_family=None if role=='reference' else 'n40_dense',tier='conditional' if f['optional'] else 'core',**details)
    assets=[]
    def asset(key,kind,producer,requires=(),**kw):assets.append({'id':key,'kind':kind,'producer':producer,'requires':list(requires),**kw})
    asset('private_source_catalog','external_binding','execution-host original source registry',fields=['original prompt text','actual image path','image/prompt SHA','source cluster','seed'],public_prompt_available=False)
    asset('metric_binding','external_binding','same existing seven-dimension VBench evaluator',expected_metric_scope_sha256=audit['archive_bindings']['metric_scope_sha256'])
    asset('d4_model_binding','external_binding','current D4 model/runtime identity validation',expected_method_binding_sha256=audit['archive_bindings']['method_binding_sha256'])
    asset('d4_frozen_cal','external_binding','existing frozen per-expert/per-layer FFN and attention assets',['d4_model_binding'])
    asset('d4_frozen_runtime_binding','external_binding','existing frozen D4 runner with fresh execution identity',['d4_model_binding','d4_frozen_cal'],used_for='fresh reference rendering and same-allocation timing')
    asset('d4_reference_archive','external_binding','hash-checked import of five centered originals',['private_source_catalog'],identity=audit['archive_bindings'],historical_seconds_reusable=False)
    asset('native40_model_binding','external_binding','native40 original checkpoint, condition, CFG and UniPC binding',contract='protocol/NATIVE40_CONTRACT.json',D4_substitution_allowed=False)
    asset('host_cache_capacity_binding','resource_preflight','actual host and GPU capacity probe',['native40_model_binding'],principal_state_GiB=90.79163122177124,needs=['host state capacity','pinned-memory budget','bounded GPU layer staging','teacher weights','transfer counters'])
    for name in ('d4_codec','d4_capture','d4_prefix_fork','native40_dense','native40_layer','guided_flow'):
        asset('adapter:'+name,'implementation','versioned adapter implementation with source receipt',implementation_status='IMPLEMENTATION_REQUIRED' if name!='native40_dense' else 'EXISTING_NATIVE_INTERFACE_REQUIRES_NEW_BINDING',contract='contracts/RUNTIME_CONTRACTS.md')
    for name,model in [('d4_codec','d4_model_binding'),('d4_prefix_fork','d4_model_binding'),('native40_dense','native40_model_binding'),('native40_layer','native40_model_binding'),('guided_flow','native40_model_binding')]:
        asset('acceptance:'+name,'acceptance','CPU golden and actual target-device interface acceptance',['adapter:'+name,model],recorded_model_or_GPU_acceptance=False)
    asset('capture:d4_cal','calibration_capture','single pass on the three CAL sources',['private_source_catalog','d4_model_binding','d4_frozen_cal','adapter:d4_capture'],sources=audit['calibration']['source_ids'],schema='contracts/ASSET_CONTRACTS.md',outputs=['complete-token uncentered moments','P64+H448 panels','full-group INT8 scales','bound tail subsets'],raw_quality_video_outputs=0)
    asset('d4_c_moments','calibration_artifact','capture:d4_cal',['capture:d4_cal'],axes='source,low-layer,head,channel128,channel128',dtype='float64',centered=False)
    asset('d4_c64_basis','compiled_asset','python builders/compile_c64.py',['d4_c_moments'],source_weighting='equal-source C^T C / row_count',rank=64,shared_consumers=['d4_c64_sidecar','d4_c64_decoded'],compiler_status='IMPLEMENTED_CPU_VERIFIED',GPU_runtime_status='separate acceptance required')
    asset('capture:d4_dev_panels','diagnostic_capture','single frozen-background pass for five DEV sources',['private_source_catalog','d4_model_binding','d4_frozen_cal','adapter:d4_capture'],sources=ids,used_to_fit_basis=False,P_rows=64,H_rows=448,quality_latency_eligible=False)
    asset('native40_layer_cal','calibration_capture','original40 selected/P64 asset builder',['private_source_catalog','native40_model_binding','adapter:native40_layer'],sources=audit['calibration']['source_ids'],old_D4_or_old_UA_plus_C_asset_compatible=False,status_detail='REQUIRES_ORIGINAL40_CURRENT_METHOD_CAL',training_recipe_binding='OPEN: source version, objectives, sampling time/age, expert/branch/layer mapping and output validation must be frozen before DEV generation',shared_consumers=['n40_layer_w4_host','n40_layer_w8_host'])
    asset('capture:native40_dense_trace','shared_trace','retain traces during n40_dense quality production',['video:n40_dense:'+s for s in ids],latent_states_per_source=41,guided_flows_per_source=40,dtype='float32',principal_GiB=3.057847023010254,allowed_use='offline diagnostics only',forbidden_use='candidate online labels/state')
    asset('gate:native40_w8','screen_decision','W4 stability and resource review',['screen:n40_layer_w4_host','diagnostic:n40_layer_w4_host','host_cache_capacity_binding'],requires_decision='PASS',no_user_permission_request_implied=True)
    primary_flow=('n40_flow_hold_s18','n40_flow_vgen_s18','n40_flow_scalar_s18','n40_flow_ms_r2_s18')
    asset('gate:flow_extension','screen_decision','S18 same-window mechanism and five-source quality review',['metrics:'+x for x in primary_flow]+['diagnostic:'+x for x in primary_flow],requires_decision='PASS',no_user_permission_request_implied=True)
    groups=[]
    for g in d4['comparison_groups']:
        if g.get('stage'):continue
        group={**g,'family_ids':list(dict.fromkeys(x for pair in g['contrasts'] for x in pair))};groups.append(group)
    for g in n40['comparison_groups']:groups.append({**g,'group_id':g['id'].lower()})
    suite={'schema':'FFNDS_FIVE_VIDEO_SUITE_V1','suite_id':'topology_families_dev5_20261128_v1','evidence_commit':audit['evidence_head'],'cohort_sha256':digest(cohort),'family_definition':'one frozen recipe, five fixed independent sources, one seed42 quality original per source','calibration_source_ids':audit['calibration']['source_ids'],'families':families,'comparison_groups':groups,'assets':assets,'model_contracts':{'d4':{'steps':4,'experts':['high','high','low','low'],'quality_reference':'d4_frozen_reference','native40_weights_substitution_allowed':False},'native40':n40['native40_binding']},'source_statistical_scope':cohort['sample_scope'],'core_quality_slots':60,'core_new_quality_originals_if_D4_reference_reused':55,'conditional_quality_slots':15,'reserved_unfrozen_recipes':[f for f in d4['families'] if f.get('stage')=='CONDITIONAL_FOLLOWUP'],'shadow_protocol':n40['shadow_protocol'],'metric_policy_file':'protocol/METRIC_POLICY.json','metric_policy_sha256':digest(load(root/'protocol/METRIC_POLICY.json')),'timing_policy':'fresh same-allocation full candidate/reference pair per source after quality screening; no timing from prefix-fork or instrumented captures','no_GPU_jobs_submitted':True}
    suite['contract_file_sha256']=contract_files
    save(root/'protocol/COHORT.json',cohort)
    save(root/'protocol/NATIVE40_CONTRACT.json',n40['native40_binding'])
    save(root/'protocol/SCHEDULES.json',n40['schedules'])
    save(root/'protocol/SUITE.json',suite)
    for f in families:
        save(root/'families'/f['family_id']/'SPEC.json',f)
        save(root/'families'/f['family_id']/'VIDEO_SLOTS.json',{'family_id':f['family_id'],'status':'NOT_GENERATED','slots':[{'source_id':s,'seed':42,'expected_video':'quality/'+s+'.mp4','expected_latent':'latents/'+s+'.safetensors','actual_sha256':None} for s in ids]})
    core=[f for f in families if f['tier']=='core']
    plan=build_plan(suite,cohort,core,'full',True)
    save(root/'ASSET_TREE.json',plan)
    save(root/'STATIC_SUITE_CHECK.json',validate(suite,cohort))
    print(json.dumps({'status':'SUITE_ASSEMBLED','core_families':len(core),'conditional_families':len(families)-len(core),'quality_slots':5*len(core),'new_if_D4_reused':5*(len(core)-1),'asset_nodes':len(plan['nodes'])}))


if __name__=='__main__':main()
