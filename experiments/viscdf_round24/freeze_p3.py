"""Freeze one candidate build before physical qualification; never marks pass."""
import json,shutil,subprocess
from round24_common import *

def run():
    roles={r:sha(OUT/'TB2'/('e_'+r+'.json')) for r in ('M','S')}
    if json.loads((OUT/'qualification/TB2_M.json').read_text()).get('qualified')is not True:raise RuntimeError('TB2-M must pass first')
    records={n:json.loads(p.read_text()) for n,p in {
        'signoff_driver':OUT/'P3/native_build/tb2_signoff_bench_node.json',
        'online':OUT/'P3/native_build/tb2_online.json','monitor':OUT/'P3/native_build/tb2_monitor_node.json',
        'selector':OUT/'P3/native_build/trajectory_vbc_selector_temporal_cluster_node.json','tracker':OUT/'P3/build/trajectory_execution_manager_node.json','stock_gate':OUT/'P3/build/stock_gate.json'}.items()}
    reader=OUT/'qualification/TB2_M_reader.json'
    evidence=json.loads(reader.read_text())
    if evidence.get('qualified') is not True or evidence.get('online_library_sha256')!=records['online']['sha256']or evidence.get('e_M_sha256')!=roles['M']:
        raise RuntimeError('Requalify the actual native M reader before freezing a bench build')
    pending=json.loads((OUT/'qualification/TB2_M_pending21.json').read_text())
    if pending.get('qualified')is not True or pending.get('online_library_sha256')!=records['online']['sha256']or pending.get('full_pending21_history')is not True or pending.get('e_M_sha256')!=roles['M']:
        raise RuntimeError('Qualify the complete pending-command window before freezing a new bench build')
    script_names=('joint_velocity_rate_limiter_node.py','shared_stop_latch.py','command_audit.py','tb1_brake_channel.py','tb2_epoch.py','tb2_inline_monitor.py','optimized_trajectory_continuity_node.py')
    identity=__import__('hashlib').sha256(json.dumps(dict(actors={k:r['sha256'] for k,r in records.items()},scripts={n:sha(WORKTREE/'src/egocentric_arm_planner/scripts'/n)for n in script_names}),sort_keys=True).encode()).hexdigest()
    directory=TMP/('P3_final_'+identity[:16]);directory.mkdir(exist_ok=True);actors={}
    for name,r in records.items():
        p=Path(r['file'])
        if sha(p)!=r['sha256']:raise RuntimeError('Candidate actor changed')
        for f,want in r.get('source_dependencies',{}).items():
            if sha(f)!=want:raise RuntimeError('Rebuild changed candidate dependency '+f)
            if any(x in f for x in ('brake_bound_b3','brake_table_b3','brake_safety_b3','brake_safety_monitor_b3')):raise RuntimeError('B3 reachable')
        dest=directory/p.name
        if dest.exists() and sha(dest)!=sha(p):raise RuntimeError('Prior frozen actor differs; archive candidate with all receipts before replacement')
        if not dest.exists():shutil.copy2(p,dest)
        actors[name]=dict(file=str(dest),sha256=sha(dest),source_dependencies=r.get('source_dependencies',{}))
    scripts={}
    for name in script_names:
        relative='src/egocentric_arm_planner/scripts/'+name;p=WORKTREE/relative;dest=directory/'scripts'/name;dest.parent.mkdir(exist_ok=True)
        if dest.exists() and sha(dest)!=sha(p):raise RuntimeError('Prior frozen script differs')
        if not dest.exists():shutil.copy2(p,dest)
        scripts[relative]=dict(file=str(dest),sha256=sha(dest));actors.setdefault('limiter',dict(file=str(directory/'scripts/joint_velocity_rate_limiter_node.py'),sha256=sha(WORKTREE/'src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py')))
    result=dict(qualified=False,physical_receipts_required=True,role_sha256=roles,actors=actors,runtime_scripts=scripts,
        canonical_motion_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),M_reader_qualification_sha256=sha(reader),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip(),source_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=WORKTREE,text=True)),controller_fingerprint=CONTROLLER,B3_dependency_count=0)
    p=OUT/'P3/final_build.json'
    if p.exists() and json.loads(p.read_text())!=result:
        for name in ('P3','S2','S3','S4'):
            q=OUT/'qualification'/(name+'.json')
            if q.exists() and json.loads(q.read_text()).get('qualified')is True:raise RuntimeError('Never replace a physically qualified final build')
        old=OUT/'P3/candidates'/(sha(p)+'.json');save(old,json.loads(p.read_text()))
        act=OUT/'P3/actuation.json'
        if act.exists():save(old.with_name(old.stem+'_actuation.json'),json.loads(act.read_text()))
    save(p,result)
    save(OUT/'P3/actuation.json',dict(stock_gate=actors['stock_gate']['file'],stock_gate_sha256=actors['stock_gate']['sha256'],limiter=actors['limiter']['file'],limiter_sha256=actors['limiter']['sha256'],files={v['file']:v['sha256'] for v in scripts.values()},final_build_sha256=sha(p)))
    print('Frozen unqualified P3 candidate',sha(p),flush=True)

if __name__=='__main__':
    with allocation('freeze isolated P3 candidate before stock bench'):run()
