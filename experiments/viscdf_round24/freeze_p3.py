"""Freeze one candidate build before physical qualification; never marks pass."""
import json,shutil,subprocess
from round24_common import *

def run():
    roles={r:sha(OUT/'TB2'/('e_'+r+'.json')) for r in ('M','S')}
    if json.loads((OUT/'qualification/TB2_M.json').read_text()).get('qualified')is not True:raise RuntimeError('TB2-M must pass first')
    records={n:json.loads(p.read_text()) for n,p in {
        'online':OUT/'P3/native_build/tb2_online.json','monitor':OUT/'P3/native_build/tb2_monitor_node.json',
        'selector':OUT/'P3/native_build/trajectory_vbc_selector_temporal_cluster_node.json','tracker':OUT/'P3/build/trajectory_execution_manager_node.json','stock_gate':OUT/'P3/build/stock_gate.json'}.items()}
    directory=TMP/'P3_final';directory.mkdir(exist_ok=True);actors={}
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
    for name in ('joint_velocity_rate_limiter_node.py','shared_stop_latch.py','command_audit.py','tb1_brake_channel.py','tb2_epoch.py','tb2_inline_monitor.py','optimized_trajectory_continuity_node.py'):
        relative='src/egocentric_arm_planner/scripts/'+name;p=WORKTREE/relative;dest=directory/'scripts'/name;dest.parent.mkdir(exist_ok=True)
        if dest.exists() and sha(dest)!=sha(p):raise RuntimeError('Prior frozen script differs')
        if not dest.exists():shutil.copy2(p,dest)
        scripts[relative]=dict(file=str(dest),sha256=sha(dest));actors.setdefault('limiter',dict(file=str(directory/'scripts/joint_velocity_rate_limiter_node.py'),sha256=sha(WORKTREE/'src/egocentric_arm_planner/scripts/joint_velocity_rate_limiter_node.py')))
    result=dict(qualified=False,physical_receipts_required=True,role_sha256=roles,actors=actors,runtime_scripts=scripts,
        canonical_motion_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip(),source_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=WORKTREE,text=True)),controller_fingerprint=CONTROLLER,B3_dependency_count=0)
    p=OUT/'P3/final_build.json'
    if p.exists() and json.loads(p.read_text())!=result:raise RuntimeError('Never mutate a frozen P3 build')
    save(p,result)
    save(OUT/'P3/actuation.json',dict(stock_gate=actors['stock_gate']['file'],stock_gate_sha256=actors['stock_gate']['sha256'],limiter=actors['limiter']['file'],limiter_sha256=actors['limiter']['sha256'],files={v['file']:v['sha256'] for v in scripts.values()},final_build_sha256=sha(p)))
    print('Frozen unqualified P3 candidate',sha(p),flush=True)

if __name__=='__main__':
    with allocation('freeze isolated P3 candidate before stock bench'):run()
