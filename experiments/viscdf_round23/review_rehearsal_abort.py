"""Independent R-A review and byte-preserving authorized diagnostic archive."""
import ctypes as ct
import json
import os
import subprocess
import time
import numpy as np
from round23_common import ROOT,OUT,STUDY,F0_SOURCE,WORKTREE,sha,save
from window_score import native_grids,PHYSICS
from command_proof import WIRE
from launch_evidence import assess

def run(tag):
    folder=OUT/'windows'/tag;marker=folder/'diagnostic_abort.json';original=marker.read_bytes();event=json.loads(original)
    planned=event.get('reason')=='rehearsal_abort_before_arm'
    if event.get('reason') not in ('rehearsal_abort_before_arm','measured_map_missing_before_physics') or not event.get('diagnostic_abort'):raise RuntimeError('Unreviewed diagnostic cause: retained')
    if (OUT/'online_stop.json').exists():raise RuntimeError('Actual round-wide safety stop remains active')
    classification=assess(tag,rehearsal=True)
    if classification['arm_count'] or classification['tracker_original_outputs_total'] or classification['negative_decisions']:
        raise RuntimeError('R-A had arm/motion/negative evidence; retain marker')
    prepared=json.loads((folder/'prepared.json').read_text());runtime=__import__('pathlib').Path(prepared['folder'])/'baseline/fixed/runtime'
    bag=runtime/'outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_010_live_'+tag)/'run/geometry_observations.bag'
    maps=native_grids(bag);phy=np.fromfile(folder/'physics.bin',dtype=PHYSICS)
    contacts=int(np.count_nonzero(phy['contacts']));lo=json.loads((folder/'monitor_arm.json').read_text())['ros_ns'];hi=event.get('sim_ns',event.get('detected_sim_ns'))
    chosen=phy[(phy['ns']>=lo)&(phy['ns']<=hi+1_000_000)]
    t=np.repeat(chosen['ns'],2);t[::2]-=1_000_000;q=np.ascontiguousarray(chosen['states'].reshape(-1,14)[:,:7]);keep=(t>=lo)&(t<=hi);t=t[keep];q=np.ascontiguousarray(q[keep])
    if not len(t) or t[-1]<hi-1_000_000:raise RuntimeError('Physical review interval incomplete')
    index=np.searchsorted(np.array([m[0] for m in maps]),t,'right')-1
    if np.any(index<0):raise RuntimeError('No preceding map for actual material pose')
    maskfile=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json';mask=np.array([np.ravel_multi_index(v['index'],(38,38,23)) for v in json.loads(maskfile.read_text())['voxels']],np.int32)
    libpath=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so';lib=ct.CDLL(str(libpath))
    a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.wg_init.argtypes=[ct.c_char_p];lib.wg_batch.argtypes=[a,ct.c_int,b,i,ct.c_int,a,i,i]
    if lib.wg_init(str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').encode()):raise RuntimeError('Geometry init failed')
    minimum=float('inf')
    for k in np.unique(index):
        select=index==k;poses=np.ascontiguousarray(q[select]);d=np.empty(len(poses));ids=np.empty(len(poses),np.int32);links=np.empty(len(poses),np.int32)
        if lib.wg_batch(poses,len(poses),maps[k][2],mask,22,d,ids,links):raise RuntimeError('Material review failed')
        minimum=min(minimum,float(d.min()))
    if minimum<.005 or contacts:raise RuntimeError('R-A independent safety review failed; marker retained')
    guard=json.loads((OUT/'checks/final_arm_guard.json').read_text())
    if not guard['passed'] or guard['production_guard_source_sha256']!=sha(WORKTREE/'experiments/viscdf_round23/harness/round22_prearm.py'):raise RuntimeError('R-A isolated guard evidence not current')
    if not any(r['kind']=='R-A' and r['emitted']==0 for r in guard.get('rehearsal_hook_cases',[])):raise RuntimeError('Missing isolated injection selftest')
    if not planned:
        tests=json.loads((OUT/'checks/P1_supervisor.json').read_text())
        if not tests['passed'] or tests['supervisor_sha256']!=sha(WORKTREE/'experiments/viscdf_round23/window_supervisor.py') or not any(r['kind']=='startup_seed' and r['passed'] for r in tests['rows']):raise RuntimeError('Missing seed handoff fix/selftest')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=WORKTREE,text=True).strip()
    protected=STUDY/'612_round21/online_stop.json';protected_sha=sha(protected)
    archive=OUT/'ST/archived'/tag/'diagnostic_abort.original.json';archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.exists():raise RuntimeError('Never overwrite diagnostic archive')
    result=dict(passed=planned,recovery_eligible=True,tag=tag,rehearsal='R-A',arm_messages=0,planner_motion_commands=0,
        independent_review=dict(material_poses=len(q),d_min_m=minimum,contacts=contacts,original_continuations=0,interval_sim_ns=[int(lo),int(hi)],raw_bag_sha256=sha(bag),raw_physics_sha256=sha(folder/'physics.bin')),
        four_conditions=dict(cause='Intentional final-arm injection' if planned else 'Child subscriber had no map preceding enrollment physics; parent cached map was not handed over. Retained supervisor_live and original diagnostic identify this path.',
            fix_commit=commit,remedy='Injection active only for registered R-A' if planned else 'Parent atomically retains its actual cached map at enrollment; child seeds before subscribing and forbids future seed timestamps',
            isolated_selftest=sha(OUT/'checks/final_arm_guard.json'),producer_classification=sha(folder/'launch_classification.json')),
        source=str(marker),archive=str(archive),sha256_before=sha(marker),protected612_sha256=protected_sha,wall_ns=time.time_ns())
    save(folder/'RA_review.json',result)
    if marker.read_bytes()!=original:raise RuntimeError('Marker changed during review')
    os.rename(marker,archive)
    for directory in (marker.parent,archive.parent):
        fd=os.open(str(directory),os.O_RDONLY|os.O_DIRECTORY);os.fsync(fd);os.close(fd)
    result['sha256_after']=sha(archive)
    if result['sha256_after']!=result['sha256_before'] or sha(protected)!=protected_sha:raise RuntimeError('Archive/protected marker changed')
    save(folder/'RA_review.json',result);save(OUT/'RH/attempts'/(tag+'.json'),result)
    if planned:save(OUT/'RH/RA.json',result)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    import sys
    run(sys.argv[1])
