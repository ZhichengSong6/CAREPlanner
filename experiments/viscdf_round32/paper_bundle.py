"""Verified <=50MB sufficient-input package for paper tables, not raw replay.

Retirement deliberately drops full floating maps and unneeded ROS/log data.
Those original online streams cannot be reconstructed from this package.
Protected anomalous windows never enter that retirement path.
"""
import argparse, csv, io, shutil, sys, tempfile, zipfile
import numpy as np
from round26_common import *
from host_metrics import rtf_from_csv

PHYSICS=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
KEEP={'result.json','prepared.json','record_qualification.json','launch_return.json',
      'launch_classification.json','effective_controls.json','S6.json','producer_proof.json',
      'paper_retirement.json','world_observer.json','bootstrap.json',
      'HOST.json','host_census.jsonl','host_census_live.json','host_census_ended.json'}
PROTECTED25={'c635rra010e1','c635rag010e1','c635ra025e1','c635ra015d1','c635arg022e1'}

def root_for(round_number):return STUDY/('viscdf_round'+str(round_number))
def package_path(round_number,tag):return OUT/'paper_windows'/('round'+str(round_number))/(tag+'.zip')
def digest(data):return hashlib.sha256(data).hexdigest()

def native_members(root,tag,result):
    run=Path(result['raw_run_directory']);found={}
    # All native CSV decisions support attribution; discard oversized duplicate
    # diagnostics and unrelated full stdout. Never substitute altered CSV rows.
    excluded={'local_witness_diagnostics.csv','local_witness_selector_diagnostics.csv','local_gcdf_query.csv',
              'actuator_command.csv','tracker_desired_velocity.csv','joint_states.csv'}
    cause=root/'failure_causes'/(tag+'.json')
    if cause.exists():excluded-=set(json.loads(cause.read_text()).get('native_evidence',{}))
    for p in run.glob('*.csv'):
        if p.name not in excluded:found[p.name]=p.read_bytes()
    archive=root/'current_retention'/tag/'native_text.zip'
    if not archive.exists():archive=root/'windows'/tag/'native_original.zip'
    if archive.exists():
        with zipfile.ZipFile(archive)as z:
            for name in z.namelist():
                if name.startswith('run/')and name.endswith('.csv')and Path(name).name not in excluded:
                    data=z.read(name);key=Path(name).name
                    if key in found and found[key]!=data:raise RuntimeError('Native CSV encodings differ '+key)
                    found[key]=data
    if 'execution_vbc_summary.csv'not in found:raise RuntimeError('Missing native execution negative evidence')
    return found

def prepare(round_number,tag):
    root=root_for(round_number);folder=root/'windows'/tag
    result=json.loads((folder/'result.json').read_text())
    if not result['valid']or not result['safety_pass']:raise RuntimeError('Unsafe/invalid window requires full raw preservation')
    if not json.loads((folder/'record_qualification.json').read_text())['qualified']:raise RuntimeError('Unqualified recording')
    if not result['reached']:
        cause=root/'failure_causes'/(tag+'.json')
        if not cause.exists()or not json.loads(cause.read_text()).get('checked'):raise RuntimeError('Unreached result needs checked attribution before packaging')
    target=package_path(round_number,tag)
    if target.exists():return target
    files={}
    def add(path,name):
        if path.exists()and path.is_file()and not path.is_symlink():files[name]=path.read_bytes()
    for p in folder.glob('*.json'):
        if p.name not in('minimum_raw_manifest.json',):add(p,'window/'+p.name)
    for name in ('physics.bin','physical_distances.npz','arm_events.jsonl','initial_native_state.npy','host_census.jsonl','readiness_membership.jsonl'):
        add(folder/name,'window/'+name)
    for sub in ('command_audit','viscdf_audit','sensor_write_audit','f2_escape_audit'):
        for p in(folder/sub).glob('*'):add(p,'window/'+sub+'/'+p.name)
    for p in(root/'VisCDF_online'/tag).glob('*'):add(p,'optics/'+p.name)
    for p in(root/'windows/timing'/tag).glob('*'):add(p,'timing/'+p.name)
    for name,data in native_members(root,tag,result).items():files['native/'+name]=data
    summary=Path(result['native_summary_path']);add(summary,'native/case_summary.json')
    add(root/'failure_causes'/(tag+'.json'),'attribution.json')
    if 'window/physics.bin'not in files or 'window/physical_distances.npz'not in files:
        raise RuntimeError('Actual physical/safety arrays are required')
    manifest=dict(round=round_number,tag=tag,source_result_sha256=sha(folder/'result.json'),
        members=[dict(name=n,bytes=len(v),sha256=digest(v))for n,v in sorted(files.items())],
        sufficient_for='Round26 statistics6 and paper-tables7: actual result, arrival,waiting,safety samples,emitter proof,D3,D4,sensor-write provenance,clockRTF,native decisions and attribution.',
        not_full_raw_replay=True,full_maps_not_retained=True,original_container_reconstruction_possible=False)
    target.parent.mkdir(parents=True,exist_ok=True);temp=target.with_suffix('.new')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for name,data in sorted(files.items()):
            z.writestr(name,data,compress_type=zipfile.ZIP_STORED if name.endswith(('.gz','.zip')) or (round_number<29 and name.endswith('.npz'))else zipfile.ZIP_DEFLATED)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    if temp.stat().st_size>50_000_000:
        raise RuntimeError('Paper package exceeds50MB; nothing retired: '+str(temp.stat().st_size))
    os.replace(temp,target);print('Paper bundle prepared',tag,round(target.stat().st_size/1e6,3),'MB',flush=True)
    return target

def replay(round_number,tag):
    target=package_path(round_number,tag);scratch_environment()
    with zipfile.ZipFile(target)as z:
        manifest=json.loads(z.read('manifest.json'))
        for row in manifest['members']:
            if digest(z.read(row['name']))!=row['sha256']:raise RuntimeError('Package member differs '+row['name'])
        expected=json.loads(z.read('window/result.json'));native=json.loads(z.read('native/case_summary.json'))
        lo=int(expected['clock']['arm_clock_ns']);hi=lo+60_000_000_000
        raw=np.frombuffer(z.read('window/physics.bin'),PHYSICS)
        phy=raw[(raw['ns']>=lo)&(raw['ns']<=hi)]
        if not len(phy)or np.any(np.diff(phy['ns'])!=1_000_000):raise RuntimeError('Paper physics gap')
        dt=np.minimum(np.diff(phy['ns'])*1e-9,.001)
        speed=np.max(abs(phy['states'][:,7:14]),axis=1)
        success_ns=lo+int(native['time_to_success_s']*1e9)if native.get('task_success')else hi
        waits=(speed[:-1]<=.01)&(phy['ns'][:-1]<=success_ns)
        total=longest=cur=0.
        for flag,d in zip(waits,dt):
            if flag:cur+=d;total+=d;longest=max(longest,cur)
            else:cur=0.
        with np.load(io.BytesIO(z.read('window/physical_distances.npz')))as distance:
            dmin=max(0.,float(distance['distance_signed_m'].min()))
        d4=json.loads(z.read('optics/D4.json'));observed=[r['selected_then_seen_3s']for r in d4['rows']]
        count=lambda key:sum(v is True for r in observed for v in(r[key]or[]))
        censor=lambda key:sum(v is None for r in observed for v in(r[key]or[]))
        counts=dict(reached=bool(native.get('task_success')),arrival_sim_s=native.get('time_to_success_s'),
            final_distance_cm=100*native['final_position_error_m'],near_static_before_success_s=total,
            longest_stagnation_before_success_s=longest,waiting_count=int(np.count_nonzero(waits&~np.r_[False,waits[:-1]])),
            d_min_m=dmin,penetration_upper_mm=25-1000*dmin/np.sqrt(3),moving_contact_frames=int(np.count_nonzero(phy['contacts'])),
            observation_count=d4['selections'],observation_arrivals=d4['arrivals'],observation_hits=sum(r.get('pose_hit')is True for r in d4['rows']),
            selected_then_seen_any=count('any_sensor'),selected_then_seen_sensor=count('selected_sensor'),
            selected_then_seen_any_censored=censor('any_sensor'),selected_then_seen_sensor_censored=censor('selected_sensor'))
        names={'selection':'selection','guidance':'guidance','safety':'safety','selected_pose_measurement':'measurement','warmup':'warmup'}
        roles={k+'_VisCDF_queries':0 for k in list(names.values())+['unclassified']};filter_calls=0
        for name in z.namelist():
            if name.startswith('window/viscdf_audit/queries_')and name.endswith('.jsonl'):
                for line in z.read(name).decode().splitlines():
                    row=json.loads(line)
                    if row.get('source')=='viscdf'and row.get('ros_ns')is not None and lo<=row['ros_ns']<=hi:
                        roles[names.get(row.get('role'),'unclassified')+'_VisCDF_queries']+=1
            if name.startswith('window/viscdf_audit/filters_')and name.endswith('.jsonl'):
                for line in z.read(name).decode().splitlines():
                    row=json.loads(line);filter_calls+=int(row.get('contract')is None and row.get('ros_ns')is not None and lo<=row['ros_ns']<=hi)
        counts.update({k:v for k,v in roles.items()if k in expected});counts['filter_calls']=filter_calls
        temporary=Path(tempfile.mkdtemp(prefix='paper_replay_',dir=str(TMP)))
        try:
            for name in z.namelist():
                if name.startswith('window/command_audit/')or name=='window/effective_controls.json':
                    dst=temporary/name[len('window/'):];dst.parent.mkdir(exist_ok=True);dst.write_bytes(z.read(name))
            negatives=[]
            for row in csv.DictReader(io.StringIO(z.read('native/execution_vbc_summary.csv').decode())):
                t=int(row['%time']);text=','.join([row.get('field.data','')]+row.get(None,[]))
                if lo<=t<=hi and 'has_violation=1'in text:negatives.append((t,text))
            from command_proof import prove
            proof=prove(temporary,lo,hi,negatives)
            if not proof['passed']:raise RuntimeError('Paper emitter proof failed')
            counts['original_continuations']=proof['original_outputs_after_negative']
        finally:shutil.rmtree(temporary)
        timing=rtf_from_csv(z.read('timing/clock_pairs.csv').decode(),json.loads(z.read('timing/task_clock.json')))
        for name,key in [('RTF_median','median'),('RTF_min','minimum'),('RTF_complete_bins','complete_bins')]:
            if name in expected:counts[name]=timing[key]
        mismatches={k:dict(expected=expected.get(k),actual=v)for k,v in counts.items()if expected.get(k)!=v}
        if mismatches:raise RuntimeError('Paper-only exact replay differs: '+str(mismatches))
        denominators={k:sum(v is not None for r in observed for v in(r[k]or[]))for k in('any_sensor','selected_sensor')}
    receipt=dict(passed=True,tag=tag,round=round_number,package=str(target),package_sha256=sha(target),
        bytes=target.stat().st_size,actual_recomputed_fields=counts,target_denominators=denominators,RTF=timing,
        only_package_inputs_used=True,source_code_sha256=sha(__file__))
    save(target.with_suffix('.replay.json'),receipt);print('Paper-only replay PASS',tag,len(counts),'fields',flush=True)
    return receipt

def retire(round_number,tag):
    root=root_for(round_number);folder=root/'windows'/tag;target=package_path(round_number,tag)
    receipt=json.loads(target.with_suffix('.replay.json').read_text())
    if not receipt['passed']or receipt['package_sha256']!=sha(target)or receipt['source_code_sha256']!=sha(__file__):
        raise RuntimeError('Paper-only replay is missing/stale')
    if round_number==25 and tag in PROTECTED25:raise RuntimeError('Recording/facility anomaly retains full original set')
    if any((folder/n).exists()for n in('diagnostic_abort.json','recording_anomaly.json','postprocessing_failure.json'))or(root/'ST/marker_moves'/(tag+'.json')).exists():
        raise RuntimeError('Facility anomaly retains full raw, including an archived diagnostic marker')
    result=json.loads((folder/'result.json').read_text())
    if not result['safety_pass']:raise RuntimeError('Safety anomaly retains full raw')
    if not result['reached']:
        cause=json.loads((root/'failure_causes'/(tag+'.json')).read_text())
        if not cause.get('checked')or cause.get('facility_failure'):raise RuntimeError('Checked non-facility attribution required')
    paths=[]
    for p in folder.rglob('*'):
        if p.is_file()and not p.is_symlink()and not(p.parent==folder and p.name in KEEP):paths.append(p)
    for base in(root/'CF'/tag,root/'current_retention'/tag,root/'contacts'/tag):
        paths += [p for p in base.rglob('*')if p.is_file()and not p.is_symlink()]
    private=Path(result['raw_run_directory']);rt=private.parents[3]
    for base in(private,rt/'logs/c5_5_vbc_gcdf_regime'/private.parent.name,
                rt/'outputs/cdf_model_ab'/(tag+'_ros_logs')):
        paths += [p for p in base.rglob('*')if p.is_file()and not p.is_symlink()]
    # Completed native ZIP links carry the same retired window container.
    paths += [p for p in rt.glob('*live_'+tag+'.zip')if p.is_file()]
    rows=[dict(file=str(p),bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512,sha256=sha(p))for p in dict.fromkeys(paths)]
    intent=OUT/'paper_retirement'/('round'+str(round_number))/(tag+'.json')
    save(intent,dict(completed=False,rows=rows,package_sha256=sha(target),irreversible=True,
        dropped='Full floating maps, causal-CF arrays and unneeded raw/log encodings. Paper-table sufficient inputs retained; original online stream/container reconstruction impossible.'))
    for row in rows:Path(row['file']).unlink()
    done=json.loads(intent.read_text());done.update(completed=True,unlinked_logical_bytes=sum(r['bytes']for r in rows),
        accounting_note='Hardlinked encodings may share blocks; do not equate summed deleted sizes with physical project space released.')
    save(intent,done);save(folder/'paper_retirement.json',dict(receipt=str(intent),package=str(target),package_sha256=sha(target)))
    print('Paper retention completed',tag,'original full streams retired',flush=True)

def retire_logs(round_number,tag):
    """Backfill only leftover inactive ROS logs for already retired normals."""
    root=root_for(round_number);folder=root/'windows'/tag
    if not(folder/'paper_retirement.json').exists():raise RuntimeError('Original paper retirement must already be complete')
    if any((folder/n).exists()for n in('diagnostic_abort.json','recording_anomaly.json','postprocessing_failure.json'))or(root/'ST/marker_moves'/(tag+'.json')).exists():
        raise RuntimeError('Anomalous raw logs remain protected')
    if round_number==25 and tag in PROTECTED25:raise RuntimeError('Protected historical anomaly')
    r=json.loads((folder/'result.json').read_text());q=json.loads((folder/'record_qualification.json').read_text())
    if not r['valid']or not r['safety_pass']or not q['qualified']:raise RuntimeError('Qualified safe normal only')
    if not r['reached']and not json.loads((root/'failure_causes'/(tag+'.json')).read_text()).get('checked'):
        raise RuntimeError('Unreached attribution missing')
    packet=package_path(round_number,tag);receipt=json.loads(packet.with_suffix('.replay.json').read_text())
    history=OUT/'implementation_history'/(receipt['source_code_sha256']+'.py')
    if not receipt['passed']or receipt['package_sha256']!=sha(packet):raise RuntimeError('Verified paper package required')
    if receipt['source_code_sha256']!=sha(__file__)and(not history.exists()or sha(history)!=receipt['source_code_sha256']):
        raise RuntimeError('Original replay implementation is not preserved')
    prepared=json.loads((folder/'prepared.json').read_text());private=Path(prepared['folder'])
    if private!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Unexpected private scope')
    runtime=private/'baseline/fixed/runtime';base=runtime/'outputs/cdf_model_ab'/(tag+'_ros_logs')
    from host_control import process
    for p in Path('/proc').glob('[0-9]*'):
        row=process(int(p.name))
        if row and row['state']!='Z'and str(runtime)in row['cmdline']:
            raise RuntimeError('Completed private runtime still has an active process; keep its logs')
    paths=[p for p in base.rglob('*')if p.is_file()and not p.is_symlink()]
    files=[dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512)for p in paths]
    ledger=OUT/'paper_retirement/extra_roslogs'/('round%d_%s.json'%(round_number,tag))
    if ledger.exists():raise RuntimeError('Never overwrite an earlier log-retirement ledger')
    save(ledger,dict(completed=False,tag=tag,rows=files,package_sha256=sha(packet),
        original_replay_source_sha256=receipt['source_code_sha256'],irreversible=True,
        scope='Unneeded inactive ROS stdout/log encodings only. All required table inputs remain in the verified<=50MB paper packet. Original ROS logs cannot be reconstructed from that packet.'))
    for row in files:
        p=Path(row['file'])
        if sha(p)!=row['sha256']:raise RuntimeError('Private log changed before unlink')
        p.unlink()
    value=json.loads(ledger.read_text());value.update(completed=True,unlinked_allocated_bytes=sum(r['allocated_bytes']for r in files));save(ledger,value)
    print('Retired inactive normal ROS logs',tag,value['unlinked_allocated_bytes']/1e6,'MB',flush=True)
    return value

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','replay','retire','retire-logs']);p.add_argument('round',type=int);p.add_argument('tag');a=p.parse_args()
    {'prepare':prepare,'replay':replay,'retire':retire,'retire-logs':retire_logs}[a.action](a.round,a.tag)
