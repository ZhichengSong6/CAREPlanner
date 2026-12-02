"""D-prime separate20sim diagnostic with a per-thread CPU timer sampler, no main-window mixing."""
import argparse,fcntl,os,shutil
from pathlib import Path
from round17_protocol import W,stage
from run_round8_regression import STUDY,load,immutable,save
from run_round11_b import run,tag_for
from project_storage_budget import record
from round11_sources import copy_tree
from round17_protocol import sha


def execute(root,version2=False):
    out=stage(root);folder=out/('d_profile_cpu_v2' if version2 else 'd_profile_cpu');group='DPT' if version2 else 'DPC';pipeline='F17T' if version2 else 'F17C';native_name='native_cpu_profile_v2.json' if version2 else 'native_cpu_profile.json'
    row=dict(load(out/'windows_g1_baseline/preregistration.json')['rows'][0],group=group,series=folder.name,pipeline=pipeline,native_record=native_name,window_sim_s=20.,smoke_sim_s=20.)
    immutable(folder/'preregistration.json',dict(rows=[row],task_window=False,
       intervention='Only opt-in per-thread CPU timer sampling and dedicated wrapper; safety and perception unchanged. Not included in W or its build cohort.'))
    build=root/'.runtime_tmp/c627_build'/pipeline;tree=build/'tree'
    if not tree.exists():copy_tree(root/'.runtime_tmp/c627_build/F17G/tree',tree)
    launch='src/arm_description/launch/gazebo_maixsense_world.launch'
    content=(tree/launch).read_text().replace('$(find gazebo_ros)/launch/empty_world.launch','$(find arm_description)/launch/round17_profile_empty_world.launch')
    local='src/arm_description/launch/round17_profile_empty_world.launch'
    xml=Path('/opt/ros/noetic/share/gazebo_ros/launch/empty_world.launch').read_text()
    xml=xml.replace('pkg="gazebo_ros" type="$(arg script_type)"','pkg="arm_description" type="round17_cpu_wrapper.py"')
    sampler='src/arm_description/scripts/round17_cpu_wrapper.py'
    additions={launch:content.encode(),local:xml.encode(),sampler:(W/'experiments/online_handoff_612/round17_cpu_wrapper.py').read_bytes()}
    for relative,data in additions.items():
        target=tree/relative;target.parent.mkdir(parents=True,exist_ok=True)
        temporary=target.with_name(target.name+'.profile');temporary.write_bytes(data);temporary.chmod(0o755 if relative.endswith('.py') else 0o644);os.replace(temporary,target)
    native=load(out/'c/native_g1.json');native.update(pipeline=pipeline,source_tree=str(tree),tracking_base_tree=str(tree))
    native['changed_sources'].update({rel:sha(tree/rel) for rel in additions})
    native['round16_f_sources'].extend(additions)
    save(out/'c'/native_name,native)
    if not (tree/'round3_sources.json').exists():shutil.copy2(root/'.runtime_tmp/c627_build/F17G/tree/round3_sources.json',tree/'round3_sources.json')
    manifest=load(tree/'round3_sources.json');manifest['files'].update(native['changed_sources']);save(tree/'round3_sources.json',manifest)
    for name in ('native','safety'):
        target=build/name
        if not target.exists():target.symlink_to(root/'.runtime_tmp/c627_build/F17G'/name,target_is_directory=True)
    history=folder/'attempts'/('c627'+group.lower()+'014e1.json')
    attempt=len(load(history))+1 if history.exists() else 1
    tag=tag_for(row,attempt);log=root/'.runtime_tmp'/tag/'scratch/packing'/('phase_e_goal_014_live_'+tag)/'common_runner.log'
    os.environ['CARE_GAZEBO_CPU_PROFILE_LIB']=str(root/'.runtime_tmp/c627_build/cpu_profile'/('sampler_v2.so' if version2 else 'sampler.so'))
    os.environ.update(CARE_GAZEBO_STACK_PROFILE='true',CARE_GAZEBO_STACK_DIRECTORY=str(folder/'stacks'/tag),
         CARE_GAZEBO_PROFILE_ARM_LOG=str(log),CARE_DIAG_REBIND_RETAINED_MANIFEST='true')
    with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);record(root,reserve=2_000_000_000,label='round17_Dprime')
        if (out/'online_stop.json').exists():raise RuntimeError('Global online stop')
        result=run(root,(folder.name,group,'014','baseline',1),study_number=17);save(folder/'result.json',result)
        if result.get('moving_contact_frames',0):
            save(out/'online_stop.json',dict(tag=tag,reasons=['contact']));raise RuntimeError('Global contact stop')
        if result.get('armed') and result.get('archive_sha256'):
            from round15_execution_negatives import screen_window
            from score_hard_floor import score
            clock=load(folder/'timing'/tag/'task_clock.json');lo=clock['arm_clock_ns']
            negative=screen_window(root,tag,study_number=17)
            physical=score(root,tag,out/'floor'/tag,interval_ns=(lo,lo+20_000_000_000))
            if negative['online_stop'] or physical['d_min_m']<.005:
                save(out/'online_stop.json',dict(tag=tag,reasons=['Dprime_current_table_safety_stop']))
                raise RuntimeError('Global current-table safety stop')

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--version2',action='store_true');a=p.parse_args();execute(a.workspace,a.version2)
