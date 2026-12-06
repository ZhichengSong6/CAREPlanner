"""Round25 retained-set preparation/replay, with no invented brake model.

Every original numerical input is retained. Only after actual result and
optical replays agree may the redundant original bag container be retired.
"""
import importlib.util,shutil,sys
import numpy as np
from runtime_common import *

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def canonical(x):
    if isinstance(x,dict):return{k:canonical(v)for k,v in x.items()if k not in('file','native_summary_path','raw_run_directory','query_files')}
    if isinstance(x,list):return[canonical(v)for v in x]
    return x

def legacy():
    path=WORKTREE/'experiments/viscdf_round24/current_retention.py';text=path.read_text()
    text=text.replace("if not result['reached'] or not result['safety_pass'] or","if not result['valid'] or not result['safety_pass'] or")
    s=importlib.util.spec_from_file_location('_round25_retained_encoding',path);m=importlib.util.module_from_spec(s)
    exec(compile(text,str(path),'exec'),m.__dict__);m.OUT=OUT;m.TMP=TMP/'retention';m.TMP.mkdir(exist_ok=True)
    return m

def prepare(tag):
    folder=OUT/'windows'/tag;r=json.loads((folder/'result.json').read_text())
    if not r['safety_pass']or not r['valid']or (folder/'diagnostic_abort.json').exists():raise RuntimeError('Anomalous launch must retain complete minimum raw set')
    if not r['reached']:
        cause=OUT/'failure_causes'/ (tag+'.json')
        if not cause.exists()or json.loads(cause.read_text()).get('facility_failure')is not False:raise RuntimeError('Unreached retention needs checked attribution first')
    if not(OUT/'CF'/tag/'input_identity.json').exists():raise RuntimeError('Causal capture missing')
    legacy().prepare(tag)

def replay(tag):
    source=OUT/'windows'/tag;packet=OUT/'current_retention'/tag;identity=json.loads((packet/'prepared.json').read_text())
    root=OUT/'current_replay';folder=root/'windows'/tag;folder.mkdir(parents=True,exist_ok=True)
    exclude={'result.json','physical_distances.npz','producer_proof.json','S6.json','map_receipt_join.json','signoff_snapshot_join.json','record_qualification.json','minimum_raw_manifest.json','native_original.zip'}
    for p in source.iterdir():
        if p.name in exclude:continue
        target=folder/p.name
        if not target.exists():target.symlink_to(p,target_is_directory=p.is_dir())
    timing=root/'windows/timing'
    if not timing.exists():timing.symlink_to(OUT/'windows/timing',target_is_directory=True)
    original=json.loads((source/'result.json').read_text());score=module('_round25_retained_score',Path(__file__).with_name('window_score.py'));score.OUT=root
    with np.load(packet/'native_grids.npz')as z:grids=[(int(t),int(r),s.copy(),int(v))for t,r,s,v in zip(z['stamps'],z['receipts'],z['states'],z['versions'])]
    score.native_grids=lambda unused:grids;default_sha=score.sha
    score.sha=lambda p:identity['source_bag_sha256']if Path(p).name=='geometry_observations.bag'else default_sha(p)
    got=score.score(tag)
    optics=module('_round25_retained_optics',Path(__file__).with_name('online_viscdf_audit.py'));optics.OUT=root;optics.run(tag)
    d4=json.loads((root/'VisCDF_online'/tag/'D4.json').read_text());old4=json.loads((OUT/'VisCDF_online'/tag/'D4.json').read_text())
    d3=json.loads((root/'VisCDF_online'/tag/'D3.json').read_text());old3=json.loads((OUT/'VisCDF_online'/tag/'D3.json').read_text())
    receipt=module('_round25_retained_maps',Path(__file__).with_name('rehearsal_qualification.py'));receipt.OUT=root;joined=receipt.map_receipts(tag)
    selected=[r['selected_then_seen_3s']for r in d4['rows']]
    def count(key,value):return sum(x is value for r in selected for x in(r[key]or[]))
    got.update(observation_count=d4['selections'],observation_arrivals=d4['arrivals'],observation_hits=sum(r.get('pose_hit')is True for r in d4['rows']),
        selected_then_seen_any=count('any_sensor',True),selected_then_seen_sensor=count('selected_sensor',True),
        selected_then_seen_any_censored=count('any_sensor',None),selected_then_seen_sensor_censored=count('selected_sensor',None),
        map_receipts_pass=joined['passed'],D4_all_arrivals_complete=d4['all_arrivals_have_O2_O3_O4'])
    got.pop('brake_categories',None);got.pop('brake_category_scope',None)
    # These are fixed explicit disabled/unavailable values, checked against
    # actual effective controls and CV identity, not copied measured metrics.
    control=json.loads((source/'effective_controls.json').read_text())
    if any(control.get(k)!='false'for k in('CARE_BRAKE_AWARE_SIGNOFF','CARE_BRAKE_AWARE_MONITOR','CARE_STOP_OUTPUT_LATCH','CARE_REALTIME_GLOBAL_STOP')):raise RuntimeError('Unexpected active brake stack')
    if json.loads((OUT/'TB3/CV/summary.json').read_text())['eligible']:raise RuntimeError('Retention branch assumes no selected method')
    got.update(S1_rejections=0,monitor_brakes=0,monitor_mean_recovery_s=0.,monitor_recovery_scope='Monitor explicitly disabled; no events',signoff_timing_scope='Native F0 evaluator, not TB2-S',
        new_safety_layer_events=[],new_safety_layer_scope='S1/S2/S3/S4 all disabled; original native safety events retained separately.',
        CF_M_brake_fraction_interval=None,CF_M_unsupported_fraction=None,CF_M_unavailable_reason='No_TB3_method_selected',
        CF_M_scope='No method passed registered20fold CV; no selected TB3 error envelope exists. Not encoded as zero.')
    filters=[json.loads(l)for p in(source/'viscdf_audit').glob('filters_*.jsonl')for l in p.open()if l.strip()]
    lo=got['clock']['arm_clock_ns'];hi=got['clock']['cutoff_ros_ns']
    got['filter_calls']=sum(r.get('contract')is None and r.get('ros_ns')is not None and lo<=r['ros_ns']<=hi for r in filters)
    got['filter_call_scope']='Original full _candidate_geometry calls inside the window; derived AV-R any-target receipts excluded. Cheap frustum prechecks are separate in random_search logs.'
    if control.get('CARE_AV_SCOPE_VERSION')=='2':
        from query_role_counts import counts as query_counts
        got.update(query_counts(source,lo,hi))
    reg=json.loads(Path(json.loads((source/'prepared.json').read_text())['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())
    plan=reg['rows'][json.loads((source/'prepared.json').read_text())['index']]
    if plan.get('generated_scene_index')is not None:got.update(generated_scene_index=plan['generated_scene_index'],generated_category=plan['generated_category'],generated_version=plan['generated_version'])
    cols={k:bool(canonical(v)==canonical(original.get(k)))for k,v in got.items()}
    missing=sorted(set(original)-set(got))
    proof=dict(tag=tag,passed=all(cols.values())and not missing and canonical(d3)==canonical(old3)and canonical(d4)==canonical(old4),columns=cols,missing_columns=missing,
        D3_identical=canonical(d3)==canonical(old3),D4_identical=canonical(d4)==canonical(old4),
        CF_inputs_bitwise=json.loads((packet/'prepared.json').read_text())['CF_input_arrays_bitwise'],CF_M_unavailable_no_selected_method=True,
        exact_consumed_maps_retained=True,prepared_sha256=sha(packet/'prepared.json'))
    save(packet/'replay.json',proof)
    if not proof['passed']:raise RuntimeError('Retained replay differs '+str([k for k,v in cols.items()if not v])+str(missing))
    print('Round25 retained replay passed',tag,flush=True)

def retire(tag):
    folder=OUT/'windows'/tag;packet=OUT/'current_retention'/tag
    if(folder/'postprocessing_failure.json').exists():raise RuntimeError('Facility anomaly keeps full minimum raw set until report')
    c2_authority=None
    if(folder/'implementation_scope_anomaly.json').exists():
        # The continuation explicitly permits the already-reported C2 raw
        # container to follow verified retention. No other anomaly is waived.
        authority=OUT/'authorization_updates/round25_continuation.json'
        stage=OUT/'stage_snapshot.json';inputs=OUT/'VQ2/input_packet.json'
        if tag!='c635rr010e1retry2' or not all(p.is_file() for p in(authority,stage,inputs)):
            raise RuntimeError('Implementation-scope anomaly keeps full minimum raw set until report')
        if json.loads(authority.read_text()).get('AVR')!='Uniform random pose selection only; preserve original V1 guidance':
            raise RuntimeError('Missing continuation authority')
        c2_authority=dict(scope='Only C2, explicitly released after the prior stage report in continuation section7',
            authority_sha256=sha(authority),reported_stage_sha256=sha(stage),VQ2_input_packet_sha256=sha(inputs),
            anomaly_retained_sha256=sha(folder/'implementation_scope_anomaly.json'))
    proof=json.loads((packet/'replay.json').read_text());identity=json.loads((packet/'prepared.json').read_text())
    result=json.loads((folder/'result.json').read_text());log=json.loads((folder/'record_qualification.json').read_text())
    if not proof['passed']or not result['valid']or not result['safety_pass']or not log['qualified']or(folder/'diagnostic_abort.json').exists():raise RuntimeError('Keep anomalous raw set')
    if not result['reached']:
        cause=json.loads((OUT/'failure_causes'/(tag+'.json')).read_text())
        if cause.get('facility_failure')is not False or cause.get('checked')is not True:raise RuntimeError('Unreached attribution not checked')
    archive=folder/'native_original.zip';st=archive.stat()
    if sha(archive)!=identity['source_archive_sha256']:raise RuntimeError('Original archive changed')
    private=Path(json.loads((folder/'prepared.json').read_text())['folder'])
    aliases=[archive]+[p for p in private.rglob('*.zip')if p.stat().st_ino==st.st_ino and p.stat().st_dev==st.st_dev]
    if len(aliases)!=st.st_nlink or any(sha(p)!=identity['source_archive_sha256']for p in aliases):raise RuntimeError('Archive alias not accounted')
    files=[]
    for root in(folder,packet,OUT/'VisCDF_online'/tag,OUT/'CF'/tag):
        for p in root.rglob('*'):
            if p.is_file()and not p.is_symlink()and p!=archive:files.append(dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size))
    files+=json.loads((packet/'existing_text_sources.json').read_text())
    runtime=private/'baseline/fixed/runtime'
    for p in [*runtime.glob('outputs/cdf_model_ab/*'+tag+'*'),*runtime.glob('logs/c5_5_vbc_gcdf_regime/*'+tag+'*/run/*')]:
        if p.is_file():files.append(dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size))
    row=dict(tag=tag,paths=[str(p)for p in aliases],original_sha256=identity['source_archive_sha256'],unique_bytes=st.st_size,
        retained=files,replay_sha256=sha(packet/'replay.json'),irreversible=True,
        user_authorization='Round25 rolling retention: normal safe windows; safe facility-free unreached windows after checked attribution.',
        omission='Unrequested ROS bag topics and original container retired irreversibly; numerical causal states/commands, native UNKNOWN timeline, full floating private maps, physical1ms states, D3/D4/emitter records and native text remain.')
    if c2_authority:row['reported_C2_authorization']=c2_authority
    save(packet/'retirement_before.json',row)
    for p in aliases:p.unlink()
    row['completed_wall_ns']=time.time_ns();save(packet/'retired.json',row)
    print('Round25 verified raw container retired',tag,st.st_size/1e9,'GB',flush=True)

if __name__=='__main__':
    sys.path.extend([str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23'),str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    with allocation('Round25 current retained-set '+sys.argv[1]):{'prepare':prepare,'replay':replay,'retire':retire}[sys.argv[1]](sys.argv[2])
