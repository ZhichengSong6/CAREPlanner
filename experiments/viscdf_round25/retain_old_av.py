"""Round25-authorized retention of old safe, facility-free AV failures.

Preparation/replay write only a new Round25 evidence tree. Original archives
are not retired by either action; retirement requires separate verified proof.
"""
import argparse,importlib.util,sys,shutil
from round25_common import *

CONTEXT=OUT/'retention/old_AV'

def bind(tag):
    source=R24/'windows'/tag;result=json.loads((source/'result.json').read_text())
    causes=json.loads((R24/'diagnostics/AV_failure_causes.json').read_text());cause=next(r for r in causes['rows']if r['tag']==tag)
    if not result['valid']or not result['safety_pass']or causes['facility_failures']!=0 or cause['primary_cause']!=5:raise RuntimeError('Only already-attributed safe AV liveness failures are in scope')
    if not json.loads((source/'record_qualification.json').read_text())['qualified']:raise RuntimeError('Original logging unqualified')
    if not (OUT/'AW/results_with_grid_transitions.json').exists():raise RuntimeError('Extract AV-N analysis before retention')
    if not (OUT/'VQ/states.json').exists()or not(OUT/'AP/results.json').exists():raise RuntimeError('Preserve VQ/AP inputs first')
    for base,original in(('windows',source),('CF',R24/'CF'/tag),('VisCDF_online',R24/'VisCDF_online'/tag)):
        target=CONTEXT/base/tag;target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.symlink_to(original,target_is_directory=True)
        if target.resolve()!=original.resolve():raise RuntimeError('Unexpected original input alias')
    timing=CONTEXT/'windows/timing'
    if not timing.exists():timing.symlink_to(R24/'windows/timing',target_is_directory=True)
    tmp=TMP/'retention';tmp.mkdir(exist_ok=True)
    path=WORKTREE/'experiments/viscdf_round24/current_retention.py';text=path.read_text()
    # Only the reached predicate changes; the preceding evidence gate implements
    # the user's new safe-unreached/attribution allowance in section5.4.
    if text.count("if not result['reached'] or not result['safety_pass'] or")!=1:raise RuntimeError('Unknown retention preparation gate')
    text=text.replace("if not result['reached'] or not result['safety_pass'] or","if not result['valid'] or not result['safety_pass'] or",1)
    # The current reader adds provenance fields absent in historical results.
    # Compare every historically recorded field, permitting only new keys.
    text=text.replace('canonical(newcf)==canonical(oldcf)','canonical(project_original(newcf,oldcf))==canonical(oldcf)')
    text=text.replace('canonical(got[k])==canonical(expected[k])','canonical(project_original(got[k],expected[k]))==canonical(expected[k])')
    spec=importlib.util.spec_from_file_location('_round25_old_av_retention',path);module=importlib.util.module_from_spec(spec)
    exec(compile(text,str(path),'exec'),module.__dict__);module.OUT=CONTEXT;module.TMP=tmp
    module.project_original=project_original
    # Replay the historical numerical version with its original331f... table,
    # rather than silently comparing it to the later corrected2935... model.
    # Corrected pending21 CF has its own separate replay below/at retirement.
    legacy=CONTEXT/'legacy_CF_model';(legacy/'TB2').mkdir(parents=True,exist_ok=True)
    parameter=R24/'TB2/pre_M_correction/TB2/e_M.json';wanted=json.loads((R24/'CF'/tag/'result.json').read_text())['parameter_sha256']
    if sha(parameter)!=wanted:raise RuntimeError('Original CF parameter identity unavailable')
    p=legacy/'TB2/e_M.json'
    if not p.exists():p.symlink_to(parameter)
    metadata=legacy/'TB2/native_build'
    if not metadata.exists():metadata.symlink_to(R24/'TB2/native_build',target_is_directory=True)
    sys.path.insert(0,str(WORKTREE/'experiments/viscdf_round24'))
    import tb2_forecast
    tb2_forecast.OUT=legacy
    replay_parameters=CONTEXT/'current_replay/TB2';replay_parameters.mkdir(parents=True,exist_ok=True)
    p=replay_parameters/'e_M.json'
    if not p.exists():p.symlink_to(parameter)
    save(OUT/'retention/authorization'/ (tag+'.json'),dict(tag=tag,original_result_sha256=sha(source/'result.json'),
         original_cause=cause,original_cause_sha256=sha(R24/'diagnostics/AV_failure_causes.json'),
         original_retention_source_sha256=sha(path),executed_retention_source_sha256=hashlib.sha256(text.encode()).hexdigest(),
         modified_predicate='Original reached requirement replaced by valid; safe, LOG and facility-free attributed liveness conditions all remain required.',
         user_authorization='Round25 section5.4: safe, facility-free unreached windows may be compacted after automatic attribution and replay.',
         VQ_states_sha256=sha(OUT/'VQ/states.json'),AW_sha256=sha(OUT/'AW/results_with_grid_transitions.json'),AP_sha256=sha(OUT/'AP/results.json'),
         original_archive_present=(source/'native_original.zip').exists(),unique_information_deleted=False))
    return module

def project_original(new,old):
    if isinstance(old,dict):
        if not isinstance(new,dict)or not set(old)<=set(new):raise RuntimeError('Retained replay lost historical fields')
        return{k:project_original(new[k],v)for k,v in old.items()}
    if isinstance(old,list):
        if not isinstance(new,list)or len(new)!=len(old):raise RuntimeError('Retained replay changed list length')
        return[project_original(a,b)for a,b in zip(new,old)]
    return new

def run(action,tag):
    module=bind(tag)
    if action=='prepare':
        live=json.loads((DISK/'live.json').read_text());archive=CONTEXT/'windows'/tag/'native_original.zip'
        import zipfile
        with zipfile.ZipFile(archive)as z:amount=next(r.file_size for r in z.infolist()if r.filename.endswith('geometry_observations.bag'))
        if live['project_upper_bytes']+amount+500_000_000>92_000_000_000:raise RuntimeError('Insufficient temporary retention reserve')
    getattr(module,action)(tag)

def retire(tag):
    if not tag.startswith('c634av'):raise RuntimeError('Only authorized18 old AV archives')
    bind(tag);folder=R24/'windows'/tag;packet=CONTEXT/'current_retention'/tag
    proof=json.loads((packet/'replay.json').read_text());corrected=json.loads((packet/'corrected_CF_replay.json').read_text())
    identity=json.loads((packet/'prepared.json').read_text())
    if not proof['passed']or not corrected['passed']:raise RuntimeError('Both numerical CF revisions and full window/optics must replay')
    p=folder/'native_original.zip';st=p.stat()
    if sha(p)!=identity['source_archive_sha256']:raise RuntimeError('Original ZIP identity changed')
    private=Path(json.loads((folder/'prepared.json').read_text())['folder'])
    aliases=[p]+[q for q in private.rglob('*.zip')if q.stat().st_ino==st.st_ino and q.stat().st_dev==st.st_dev]
    if len(aliases)!=st.st_nlink or any(sha(q)!=identity['source_archive_sha256']for q in aliases):raise RuntimeError('Unaccounted original ZIP alias')
    retained=[]
    for root in(folder,packet,R24/'VisCDF_online'/tag,R24/'CF'/tag,R24/'CF_AV_corrected_M/CF'/tag):
        for f in root.rglob('*'):
            if f.is_file()and not f.is_symlink()and f!=p:retained.append(dict(file=str(f),sha256=sha(f),bytes=f.stat().st_size))
    # Source observations, planner selector and original stdout remain needed
    # for VQ/AP/AW and attribution, independently of the container being retired.
    runtime=private/'baseline/fixed/runtime';dependencies=[*runtime.glob('outputs/cdf_model_ab/*'+tag+'*'),
        *runtime.glob('logs/c5_5_vbc_gcdf_regime/*'+tag+'*/run/controlled.log'),
        *runtime.glob('logs/c5_5_vbc_gcdf_regime/*'+tag+'*/run/waypoint_generator.log'),
        Path(json.loads((folder/'result.json').read_text())['raw_run_directory']).parent/'local_scp_selector.jsonl']
    retained+=json.loads((packet/'existing_text_sources.json').read_text())
    for f in dependencies:
        if f.is_file():retained.append(dict(file=str(f),sha256=sha(f),bytes=f.stat().st_size))
    row=dict(tag=tag,paths=[str(q)for q in aliases],original_sha256=identity['source_archive_sha256'],unique_bytes=st.st_size,
        replay_sha256=sha(packet/'replay.json'),corrected_CF_replay_sha256=sha(packet/'corrected_CF_replay.json'),retained=retained,
        irreversible=True,omission='Unselected ROS bag topics and original ZIP/bag container are retired irreversibly. All requested numerical window, CF, native maps, physics, D3/D4, source selection/trigger evidence and producer records remain.',
        user_authorization='Round25 section5.4: safe facility-free unreached windows after checked liveness attribution and retained-set replay.')
    save(packet/'retirement_before.json',row)
    for q in aliases:q.unlink()
    row['completed_wall_ns']=time.time_ns();save(packet/'retired.json',row)
    print('Verified old AV ZIP retired',tag,st.st_size/1e9,'GB',flush=True)

def recheck_existing(tag):
    """Recompare an already computed replay after provenance-schema review."""
    module=bind(tag);root=CONTEXT/'current_replay';packet=CONTEXT/'current_retention'/tag
    expected=json.loads((R24/'windows'/tag/'result.json').read_text());got=json.loads((root/'windows'/tag/'result.json').read_text())
    cols={k:module.canonical(project_original(got[k],expected[k]))==module.canonical(expected[k])for k in got if got[k]is not None}
    comparisons={}
    for name,file in [('D3','VisCDF_online/'+tag+'/D3.json'),('D4','VisCDF_online/'+tag+'/D4.json'),('CF_M','CF/'+tag+'/result.json')]:
        old=json.loads((R24/file).read_text());new=json.loads((root/file).read_text())
        comparisons[name+'_identical']=module.canonical(project_original(new,old))==module.canonical(old)
    old=packet/'replay.json'
    if old.exists():shutil.copy2(old,packet/('replay_provenance_schema_before_'+str(time.time_ns())+'.json'))
    proof=dict(tag=tag,passed=all(cols.values())and all(comparisons.values()),columns=cols,**comparisons,
        prepared_sha256=sha(packet/'prepared.json'),comparison_policy='Every original field is compared recursively; added local_recovery_evidence:null and native-reader provenance are allowed only as extra keys. File locations are excluded by the unchanged historical canonical comparison.')
    save(old,proof)
    if not proof['passed']:raise RuntimeError('Stored replay still differs')
    print('Existing measured replay rechecked',tag,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','replay','retire']);p.add_argument('tag');a=p.parse_args()
    with allocation('Round25 old AV retained-set '+a.action):
        if a.action=='retire':retire(a.tag)
        else:run(a.action,a.tag)
