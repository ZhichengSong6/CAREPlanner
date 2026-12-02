"""Complete diagnostic TA capture using the native existing conflict-record switch."""
import argparse,fcntl,os,threading,time
from pathlib import Path
from round17_protocol import stage,enroll
from run_round8_regression import STUDY,load,save,immutable
from run_round11_b import run,tag_for
from project_storage_budget import record


def prepare(root,minimal=False,g1_build=False):
    out=enroll(root)
    if minimal or g1_build:
        from round17_g1_configuration import prepare as configure_g1
        configure_g1(root)
    folder=out/('windows_minimal_capable' if minimal else 'windows_g1_baseline' if g1_build else 'windows_capture')
    template=load(out/'windows/preregistration.json')['rows'][0];rows=[]
    for repeat in (0,1,2,3,4,5):
        flags=dict(template['matched_baseline_flags'],CARE_QP_CONFLICT_RECORD='true')
        if minimal or g1_build:flags['CARE_ROUND17_CODE_COHORT']='g1'
        if minimal:flags.update(CARE_TOF_NEAR_GUARD='true',CARE_TOF_RENDER_NEAR='0.02')
        row=dict(template,series=folder.name,group=('GMS' if repeat==0 else 'GM') if minimal else ('GFS' if repeat==0 else 'GF') if g1_build else ('WCS' if repeat==0 else 'WFC'),repeat=max(1,repeat),
                 window_sim_s=20. if repeat==0 else 60.,matched_baseline_flags=flags)
        row.pop('smoke_sim_s',None)
        if repeat==0:row['smoke_sim_s']=20.
        if minimal or g1_build:row.update(pipeline='F17G',native_record='native_g1.json')
        if minimal:
            description=load(out/'p2/M/description.json')
            if not description['finite_roadmap_inclusion_minimal'] or description['prior_cells']!=347:raise ValueError('Unverified M')
            row.update(pipeline='F17G',native_record='native_g1.json',near_guard=True,diagnostic_prior=True,matched_prior_file=str(out/'p2/M/prior.json'))
        rows.append(row)
    immutable(folder/'preregistration.json',dict(rows=rows,
        reason=('Conditional347-cell prior+G1 diagnostic: finite-roadmap h/r0 positive witness. Mainline prior unchanged.' if minimal else 'Correct an unsupported passive capture switch; native existing CARE_QP_CONFLICT_RECORD preserves each hard failure. Production code bytes, controller, map, margin and cohort fingerprint unchanged.'),
        older_WFPrime='Supplementary; task-attempt IIS coverage incomplete; keep raw inputs and do not silently pool'))
    return folder


def execute(root,repeat,smoke=False,minimal=False,g1_build=False):
    out=stage(root);folder=prepare(root,minimal,g1_build);group=('GMS' if smoke else 'GM') if minimal else ('GFS' if smoke else 'GF') if g1_build else ('WCS' if smoke else 'WFC')
    row=next(r for r in load(folder/'preregistration.json')['rows'] if r['group']==group and r['repeat']==repeat)
    history=folder/'attempts'/(tag_for(row,1)+'.json');attempt=len(load(history))+1 if history.exists() else 1
    tag=tag_for(row,attempt)
    if not smoke and not any(load(p).get('passed') for p in (folder/'smoke').glob('*.json')):raise ValueError('Capture smoke not passed')
    exposure=[r for p in out.glob('*/attempts/*.json') for r in load(p) if r.get('armed') and not r.get('registered',{}).get('smoke_sim_s')]
    if not smoke and len(exposure)>=15:raise ValueError('Fifteen diagnostic task exposures already used')
    if repeat>3:
        previous=[load(folder/'metrics'/('c627wfc014e'+str(i))/'metrics.json') for i in (1,2,3)]
        if sum(bool(x['native_strict_success']) for x in previous)!=1:raise ValueError('No1/3 supplemental trigger')
    with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);record(root,reserve=3_000_000_000,label='round17_capture_before_'+tag)
        if (out/'online_stop.json').exists():raise RuntimeError('Global online stop')
        stop=threading.Event()
        def observe():
            written=False
            while not stop.wait(.25):
                evidence=out/'fingerprints'/tag/'prearm.json'
                if not evidence.exists():evidence=out/'fingerprints'/tag/'snapshot.json'
                if not evidence.exists():continue
                try:
                    pid=load(evidence)['nodes']['/local_sparse_scp_planner_node']
                    env=dict(p.split(b'=',1) for p in Path('/proc/%d/environ'%pid).read_bytes().split(b'\0') if b'=' in p)
                    wanted=['CARE_QP_CONFLICT_RECORD','CARE_HOLD_REENTRY','CARE_TASK_ATTEMPT_TRACE','CARE_UNIFIED_MARGIN','CARE_MONITOR_PREDICTION_FIX']
                    values={k:env.get(k.encode(),b'').decode() for k in wanted}
                    save(folder/'actual_process_flags'/(tag+'.json'),dict(pid=pid,flags=values,source='/proc/planner/environ; selected declared keys only'))
                    written=True;break
                except (KeyError,FileNotFoundError,ProcessLookupError):pass
        thread=threading.Thread(target=observe,daemon=True);thread.start()
        os.environ['CARE_DIAG_REBIND_RETAINED_MANIFEST']='true'
        try:result=run(root,(folder.name,group,'014','baseline',repeat),study_number=17)
        finally:stop.set();thread.join(timeout=1)
        save(folder/'last_result.json',result)
        if not result.get('armed') or not result.get('archive_sha256'):raise RuntimeError('Incomplete capture exposure; retain before retry')
        from round15_execution_negatives import screen_window
        from score_hard_floor import score
        clock=load(folder/'timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];length=clock['target_sim_duration_s']
        negative=screen_window(root,tag,study_number=17);physical=score(root,tag,out/'floor'/tag,interval_ns=(lo,lo+round(length*1e9)))
        faults=[]
        if result.get('moving_contact_frames',0):faults.append('contact')
        if negative['online_stop']:faults.append('nominal_after_h_negative')
        if physical['d_min_m']<.005:faults.append('current_table_floor')
        if faults:save(out/'online_stop.json',dict(tag=tag,reasons=faults));raise RuntimeError('Global online stop')
        actual=load(folder/'actual_process_flags'/(tag+'.json'))
        if actual['flags']['CARE_QP_CONFLICT_RECORD']!='true':raise RuntimeError('Native capture flag not effective')
        if result['native_locked_prior_cells']!=([347] if minimal else [1227]):raise RuntimeError('Wrong prior')
        bf=load(out/'fingerprints'/tag/'snapshot.json')
        if not smoke and not bf['qualified']:raise RuntimeError('Build mismatch: record separately, exclude cohort')
        if smoke:
            from zipfile import ZipFile
            from slow_motion_solves import trajectories
            from slow_motion_attribution import rows
            rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
            with ZipFile(next(rt.glob('*live_'+tag+'.zip'))) as z:
                n=len(trajectories(z,'committed_trajectory'));moving=sum(any(abs(float(r['field.velocity'+str(j)]))>1e-6 for j in range(7)) for r in rows(z,'actuator_stamped_request'))
            value=dict(tag=tag,signed=n,nonzero=moving,passed=n>=3 and moving>0)
            save(folder/'smoke'/(tag+'.json'),value)
            if not value['passed']:raise RuntimeError('Capture smoke liveness failed')
        print(tag,'rtf',result['rtf'],'success',result['strict_success'],'d_min',physical['d_min_m'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--repeat',type=int,default=1);p.add_argument('--smoke',action='store_true');p.add_argument('--minimal',action='store_true');p.add_argument('--g1-build',action='store_true');a=p.parse_args();execute(a.workspace,a.repeat,a.smoke,a.minimal,a.g1_build)
