"""Prospectively registered R18 diagnostics, fixed code cohort and retained raw inputs."""
import argparse,fcntl,os,shutil
from pathlib import Path
from zipfile import ZipFile
from round18_protocol import stage,enroll,gazebo_gate
from run_round8_regression import STUDY,load,save,immutable,digest
from run_round11_b import run,tag_for

def prepare(root):
    out=enroll(root);folder=out/'windows_lv_guard';template=load(root/STUDY/'612_round17/windows_g1_baseline/preregistration.json')['rows'][1]
    rows=[]
    for group,fix,count in [('SMOKE0',False,1),('SMOKELV',True,1),('WLV0',False,1),('WLV',True,3)]:
      for repeat in range(1,count+1):
        row=dict(template,round=18,series='windows_lv_guard',group=group,repeat=repeat,pipeline='F18H',native_record='native_lv_guard.json',attestation_revision='wire_v2',
            window_sim_s=20. if group.startswith('SMOKE') else 120.,liveness_fix=fix)
        row['matched_baseline_flags']=dict(template['matched_baseline_flags'])
        if group.startswith('SMOKE'):row['smoke_sim_s']=20.
        rows.append(row)
    immutable(folder/'preregistration.json',dict(rows=rows,reason='Tprime selfcheck stopped;120sim s diagnostic windows. All code bytes identical; CARE_LIVENESS_FIX only changes scheduling. Mainline table/acceleration/UNKNOWN guards unchanged.'))
    # Never publish a native manifest pointing to an older binary by omission.
    native=load(out/'build/F18H_native_pending.json');build=root/'.runtime_tmp/c628_build/F18H'
    for name,pkg in [('local_sparse_scp_planner_node','egocentric_arm_planner'),('confidence_map_node','care_confidence_map'),('trajectory_vbc_selector_temporal_cluster_node','care_confidence_map'),('trajectory_execution_manager_node','egocentric_arm_planner'),('cpp_forbidden_voxel_gpu_shadow_node','care_collision_cdf')]:
        record=load(build/'native'/(name+'.json'))
        if any(digest(build/'tree'/p)!=h for p,h in record['sources'].items()):raise ValueError('Staged build changed')
        native['binaries']['devel/lib/'+pkg+'/'+name]=dict(file=str(build/'native'/name),sha256=record['sha256'])
    for rel,v in native['binaries'].items():
        target=build/'native'/Path(v['file']).name
        if not target.exists():target.symlink_to(v['file'])
    manifest=load(build/'tree/round3_sources.json');manifest['files'].update(native['changed_sources'])
    manifest['native_sha256']=digest(build/'native/local_sparse_scp_planner_node')
    save(build/'tree/round3_sources.json',manifest)
    safety=build/'safety';meta=load(safety/'build.json');meta['sources'].update(native['changed_sources']);meta['binaries']={n:digest(safety/n) for n in meta['binaries']};save(safety/'build.json',meta)
    save(out/'c/native_lv_guard.json',native)
    return folder

def execute(root,group,repeat=1):
    out=stage(root);folder=prepare(root);row=next(r for r in load(folder/'preregistration.json')['rows'] if r['group']==group and r['repeat']==repeat)
    smoke=group.startswith('SMOKE');stem=tag_for(row,1);history=folder/'attempts'/(stem+'.json');attempt=len(load(history))+1 if history.exists() else 1;tag=tag_for(row,attempt)
    if not smoke and not any(load(p).get('passed') for p in (folder/'smoke').glob('*.json')):raise ValueError('No passed current-code smoke')
    if group=='WLV' and not (out/'lv/policy_replay.json').exists():raise ValueError('Offline LV policy replay required')
    if (out/'online_stop.json').exists():raise RuntimeError('Global online stop')
    tasks=[r for p in out.glob('*/attempts/*.json') for r in load(p) if r.get('armed') and not r.get('registered',{}).get('smoke_sim_s')]
    if len(tasks)>=13:raise RuntimeError('Task exposure cap13')
    with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
      fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);gazebo_gate(root)
      os.environ['CARE_DIAG_REBIND_RETAINED_MANIFEST']='true'
      result=run(root,(folder.name,group,'014','baseline',repeat),study_number=18)
      save(folder/'last_result.json',result)
      if not result.get('armed') or not result.get('archive_sha256'):raise RuntimeError('Startup or capture incomplete; inspect before retry')
      from round15_execution_negatives import screen_window
      from score_hard_floor import score
      clock=load(folder/'timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];hi=lo+round(clock['target_sim_duration_s']*1e9)
      negative=screen_window(root,tag,study_number=18);physical=score(root,tag,out/'floor'/tag,interval_ns=(lo,hi))
      faults=[]
      if result.get('moving_contact_frames',0):faults.append('contact')
      if negative['online_stop']:faults.append('nominal_after_h_negative')
      if physical['d_min_m']<.005:faults.append('current_table_floor')
      if faults:save(out/'online_stop.json',dict(tag=tag,reasons=faults));raise RuntimeError('Global online stop')
      from round18_records import run as retain
      retained=retain(root,tag)
      # The original archive is kept; float journals remain alongside it until
      # complete stage joins and all derivations have been made and reported.
      bf=load(out/'fingerprints'/tag/'snapshot.json')
      if not smoke and not bf['qualified']:raise RuntimeError('Unqualified build; keep window separate')
      if smoke:
        from slow_motion_solves import trajectories
        from slow_motion_attribution import rows
        rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
        with ZipFile(next(rt.glob('*live_'+tag+'.zip'))) as z:
          n=len(trajectories(z,'committed_trajectory'));moving=sum(any(abs(float(r['field.velocity'+str(j)]))>1e-6 for j in range(7)) for r in rows(z,'actuator_stamped_request'))
        record=dict(tag=tag,signed=n,nonzero=moving,passed=n>=3 and moving>0,scope='20sim s smoke, not a task result')
        save(folder/'smoke'/(tag+'.json'),record)
        if not record['passed']:raise RuntimeError('Smoke fewer than3 signatures or no motion; stop this configuration')
      print(tag,'RTF',result['rtf'],'arrived',result['strict_success'],'d_min_mm',1000*physical['d_min_m'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['SMOKE0','SMOKELV','WLV0','WLV'],required=True);p.add_argument('--repeat',type=int,default=1);a=p.parse_args();execute(a.workspace,a.group,a.repeat)
