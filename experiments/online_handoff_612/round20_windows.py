"""Registered Round19 experiments. Each configuration requires its own smoke."""
import argparse,copy,fcntl,os,shutil
from pathlib import Path
from zipfile import ZipFile
from round20_protocol import stage,enroll,gazebo_gate,W
from run_round8_regression import STUDY,load,save,immutable,digest
from run_round11_b import run,tag_for

def prepare(root):
    out=enroll(root);folder=out/'windows_safe'
    xf_record=load(root/STUDY/'612_round19/c/native_xf_exact.json')
    save(out/'c/native_xf_exact.json',xf_record)
    old=load(root/STUDY/'612_round19/windows_exact/preregistration.json')['rows']
    base=next(r for r in old if r['group']=='WLV2')
    xf=next(r for r in old if r['group']=='XG')
    rows=[]
    for group,template,count,smoke,fix in [
        ('SMOKEXR',base,3,True,False),('XR',base,3,False,False),
        ('SMOKEC',base,1,True,False),('WLV3C',base,1,False,False),
        ('SMOKELV3',base,1,True,True),('WLV3',base,3,False,True),
        ('SMOKEXD',xf,1,True,False),('XD',xf,3,False,False)]:
        for repeat in range(1,count+1):
            legacy=template['pipeline']=='phase_e';replay=group.endswith('XR') or group=='XR'
            row=dict(template,round=20,series='windows_safe',group=group,repeat=repeat,
                runtime_build_dir=str(root/('.runtime_tmp/c629_build/phase_e_exact' if legacy else '.runtime_tmp/c630_build/LV3_safe')),
                near_guard=True,lv2=True,liveness_fix=True,lv3=fix,fixed_reference=replay,
                old_table=not legacy,uniform_prior=legacy,
                native_record='native_xf_exact.json' if legacy else 'native_safe.json',round20_revision='safe',
                round19_inventory_revision='external_v2' if legacy else 'external_v3',
                window_sim_s=20. if smoke else 60. if legacy else 120.,diagnostic=True,
                matched_prior_file=str(root/STUDY/('612_round18/p2/uniform_dstar_prior.json' if legacy else '612_round14/matched_prior_1227.json')))
            row.pop('smoke_sim_s',None)
            if smoke:row['smoke_sim_s']=20.
            if legacy and len(load(Path(row['matched_prior_file']))['cells'])!=1641:raise ValueError('Pd175 exact1641')
            rows.append(row)
    immutable(folder/'preregistration.json',dict(rows=rows,baseline='b68f92d',task_limit=13,
        mainline_table='R1; XR and LV3 explicitly old-table diagnostic',R2_replace_authorized=False,
        reason='User R20 order XR1..3, W-LV3x3, XDx3; WLV3C one disabled control; each route smoke separate.'))
    return folder

def prepare_conditional(root,group):
    main=prepare(root);out=stage(root);entries=[x for p in main.glob('attempts/*.json') for x in load(p) if x.get('armed') and not x['registered'].get('smoke_sim_s')]
    lv=[x for x in entries if x['registered']['group']=='WLV3'];xd=[x for x in entries if x['registered']['group']=='XD']
    if len(lv)<3 or len(xd)<3:raise ValueError('Conditional groups follow all main groups')
    used=sum(bool(x.get('armed') and not x.get('registered',{}).get('smoke_sim_s')) for p in out.glob('*/attempts/*.json') for x in load(p))
    remaining=13-used
    rows=[]
    if any(x.get('strict_success') for x in lv) and remaining>=3:
        if group not in ('SMOKEM','WLVM'):raise ValueError('Mainline-table followup has priority')
        template=next(x for x in load(main/'preregistration.json')['rows'] if x['group']=='WLV3')
        for g,smoke,count in [('SMOKEM',True,1),('WLVM',False,3)]:
            for i in range(1,count+1):
                row=dict(template,series='conditional',group=g,repeat=i,old_table=False,r2_table=False,window_sim_s=20. if smoke else 120.)
                row.pop('smoke_sim_s',None)
                if smoke:row['smoke_sim_s']=20.
                rows.append(row)
    else:
        if remaining<2:raise ValueError('No complete conditional group fits remaining formal starts')
        if group not in ('SMOKER2','XRR2'):raise ValueError('No conditional trigger')
        if not load(out/'r2/qualification.json')['passed']:raise ValueError('R2 unqualified')
        template=next(x for x in load(main/'preregistration.json')['rows'] if x['group']=='XR')
        for g,smoke,count in [('SMOKER2',True,2),('XRR2',False,2)]:
            for i in range(1,count+1):
                if not load(out/'xr_r2/paths'/str(i)/'eligibility.json')['eligible']:raise ValueError('R2 donor temporal path infeasible')
                row=dict(template,series='conditional',group=g,repeat=i,old_table=False,r2_table=True,window_sim_s=20. if smoke else 120.)
                row.pop('smoke_sim_s',None)
                if smoke:row['smoke_sim_s']=20.
                rows.append(row)
    folder=out/'conditional';immutable(folder/'preregistration.json',dict(rows=rows,trigger_lv_arrivals=sum(bool(x.get('strict_success')) for x in lv),table='R1 mainline or independently qualified R2 diagnostic; R2 never default',exposure_cap=13))
    return folder

def adapt_analyses(legacy=False):
    import round18_records,round18_snapshots
    round18_records.stage=stage;round18_snapshots.stage=stage
    round18_records.GRID="/care_planner/diagnostics/tracking_evidence" if legacy else "/care_planner/confidence_map/tracking_evidence"
    round18_records.SHADOW="/care_planner/diagnostics/tracking_strict_shadow" if legacy else "/care_planner/confidence_map/tracking_strict_shadow"

def execute(root,group,repeat):
    out=stage(root);folder=prepare_conditional(root,group) if group in ('SMOKEM','WLVM','SMOKER2','XRR2') else prepare(root);row=next(r for r in load(folder/'preregistration.json')['rows'] if r['group']==group and r['repeat']==repeat)
    smoke=bool(row.get('smoke_sim_s'));legacy=row['pipeline']=='phase_e'
    ownsmoke={'XR':'SMOKEXR','XD':'SMOKEXD','WLV3C':'SMOKEC','WLV3':'SMOKELV3','WLVM':'SMOKEM','XRR2':'SMOKER2'}.get(group,group)
    if not smoke and not any(load(p).get('passed') and load(p).get('group')==ownsmoke and (not row.get('fixed_reference') or load(p).get('repeat')==repeat) for p in (folder/'smoke').glob('*.json')):raise ValueError('This exact configuration has no passed smoke')
    if group in ('SMOKELV3','WLV3') and not load(out/'lv3/offline_replay.json')['passed']:raise ValueError('LV3 offline gate incomplete')
    if row.get('fixed_reference') and not load(out/('xr_r2/paths' if row.get('r2_table') else 'xr/paths')/str(repeat)/'eligibility.json')['eligible']:raise ValueError('XR path T1 infeasible')
    if (out/'online_stop.json').exists():raise ValueError('Global online stop')
    family=group.removeprefix('SMOKE') if hasattr(str,'removeprefix') else group[5:] if group.startswith('SMOKE') else group
    if legacy and (out/'xf'/('group_stop_'+family+'.json')).exists():raise ValueError('This frozen group stopped at hard floor')
    history=folder/'attempts'/(tag_for(row,1)+'.json');previous=load(history) if history.exists() else []
    tag=tag_for(row,len(previous)+1)
    repeat_smoke=smoke and os.environ.get('CARE_ROUND20_REPEAT_SMOKE')=='true'
    if previous and previous[-1].get('valid') and not repeat_smoke:return previous[-1]
    exposures=[r for p in out.glob('*/attempts/*.json') for r in load(p) if r.get('armed') and not r.get('registered',{}).get('smoke_sim_s')]
    if len(exposures)>=13:raise ValueError('Round19 thirteen-window exposure cap')
    with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Include transient unpacked bag + packaging + retained float maps.
        # Initial5GB forecast understated the measured XR packaging peak.
        # First completed Pd17560s task: measured full-scan growth2.312GB,
        # including native packaging.4GB is >1.5x that growth plus0.5GB;
        # the independent10GB safety reserve remains mandatory.
        forecast=8_000_000_000 if row['window_sim_s']>60 else 4_000_000_000 if not smoke else 3_500_000_000
        gazebo_gate(root,forecast)
        os.environ['CARE_DIAG_REBIND_RETAINED_MANIFEST']='true'
        if previous and previous[-1].get('armed') and previous[-1].get('archive_sha256') and not repeat_smoke:
            result=previous[-1] # Resume derivation, never re-expose an already armed diagnostic.
        else:result=run(root,(folder.name,group,'014','baseline',repeat),study_number=20)
        save(folder/'last_result.json',result)
        if not result.get('armed') or not result.get('archive_sha256'):raise ValueError('No complete armed archive; inspect startup, no blind retry')
        tag=result['tag'];clock=load(folder/'timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];hi=lo+round(clock['target_sim_duration_s']*1e9)
        from score_hard_floor import score
        physical=score(root,tag,out/'floor'/tag,mask_path=root/STUDY/('612_round11/b/phase_e_fixed_mount_voxels.json' if legacy else '612_round2/fixed_mount_voxels.json'),interval_ns=(lo,hi),grid_topic='/care_planner/diagnostics/tracking_evidence' if legacy else '/care_planner/confidence_map/tracking_evidence')
        faults=[]
        if result.get('moving_contact_frames',0):faults.append('contact')
        if not legacy:
            from round15_execution_negatives import screen_window
            if screen_window(root,tag,study_number=20)['online_stop']:faults.append('nominal_after_h_negative')
        if physical['d_min_m']<.005:faults.append('any_task_h_floor')
        if faults:save(out/'online_stop.json',dict(tag=tag,reasons=faults))
        adapt_analyses(legacy);from round18_records import run as retain
        retain(root,tag)
        # The mandatory protected raw ZIP is byte-exact; remove only its
        # redundant unpacked working bag, never unique records or snapshots.
        import round19_retire_duplicate_bags as duplicate_inputs
        duplicate_inputs.stage=stage
        duplicate_inputs.run(root,[tag])
        bf=load(out/'fingerprints'/tag/'snapshot.json')
        if smoke:
            from slow_motion_solves import trajectories
            from slow_motion_attribution import rows
            rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
            with ZipFile(next(rt.glob('*live_'+tag+'.zip'))) as z:
                count=sum(lo<=int(stamp)<=hi for stamp in trajectories(z,'committed_trajectory'))
                topic='actuator_command' if legacy else 'actuator_stamped_request'
                field='field.data' if legacy else 'field.velocity'
                moving=sum(lo<=int(r['%time'])<=hi and any(abs(float(r[field+str(j)]))>1e-6 for j in range(7)) for r in rows(z,topic))
            receipt=dict(tag=tag,group=group,repeat=repeat,signed=count,nonzero=moving,passed=count>=3 and moving>0 and not faults)
            save(folder/'smoke'/(tag+'.json'),receipt)
            if not receipt['passed']:raise ValueError('Smoke failed3-signature/nonzero/safety gate; this configuration stops')
        elif not bf['qualified']:raise ValueError('Fingerprint not qualified; window retained separately')
        print(tag,'RTF',result.get('rtf'),'strict',result.get('strict_success'),'d_min_mm',1000*physical['d_min_m'],flush=True)
        if faults:raise ValueError('Global online stop '+','.join(faults))
        return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--group',required=True);p.add_argument('--repeat',type=int,default=1);a=p.parse_args();execute(a.workspace,a.group,a.repeat)
