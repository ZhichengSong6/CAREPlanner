"""Independent complete1ms review of an aborted interval; never qualifies60s."""
import argparse,csv,ctypes as ct,sys
import numpy as np
from round26_common import *
from host_control import paused_GEN

def run(tag,whole_retained=False):
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text())
    returned=json.loads((folder/'launch_return.json').read_text())
    if returned['classification']['arm_count']!=1:raise RuntimeError('This review requires exactly one actual arm')
    clock=json.loads((OUT/'windows/timing'/tag/'task_clock.json').read_text());lo=int(clock['arm_clock_ns']);hi=int(clock['completion_clock_ns'])
    if not whole_retained and hi>=lo+60_000_000_000:raise RuntimeError('Use the unchanged full-window scorer for a complete60s recording')
    from stop_archive import diagnostic_path
    diagnostic=json.loads(diagnostic_path(folder).read_text())
    from window_score import native_grids,PHYSICS
    from command_proof import prove
    runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
    row=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][prepared['index']]
    raw=runtime/'outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_'+row['case']+'_live_'+tag)/'run'
    grids=native_grids(raw/'geometry_observations.bag');stamps=np.asarray([r[0]for r in grids],np.int64)
    all_physics=np.memmap(folder/'physics.bin',dtype=PHYSICS,mode='r')
    if whole_retained:hi=int(all_physics['ns'][-1])
    phy=all_physics[(all_physics['ns']>=lo)&(all_physics['ns']<=hi)].copy()
    if not len(phy)or np.any(np.diff(phy['ns'])!=1_000_000)or phy['ns'][0]>lo+1_000_000 or phy['ns'][-1]<hi-1_000_000:
        raise RuntimeError('Aborted interval itself lacks contiguous1ms physics')
    times=np.repeat(phy['ns'],2);times[::2]-=1_000_000;q=phy['states'].reshape(-1,14)[:,:7].copy()
    keep=(times>=lo)&(times<=hi);times=times[keep];q=np.ascontiguousarray(q[keep]);indices=np.searchsorted(stamps,times,'right')-1
    if np.any(indices<0):raise RuntimeError('No causal preceding map')
    mask=json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())
    ids=np.asarray([np.ravel_multi_index(r['index'],(38,38,23))for r in mask['voxels']],np.int32)
    if len(set(ids))!=22:raise RuntimeError('Mask is not22')
    lib=ct.CDLL(str(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so'))
    a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.wg_init.argtypes=[ct.c_char_p];lib.wg_batch.argtypes=[a,ct.c_int,b,i,ct.c_int,a,i,i]
    if lib.wg_init(str(runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').encode()):raise RuntimeError('Geometry initialization failed')
    distances=np.empty(len(q));cells=np.empty(len(q),np.int32);links=np.empty(len(q),np.int32)
    cuts=np.r_[0,np.flatnonzero(np.diff(indices))+1,len(indices)]
    for left,right in zip(cuts[:-1],cuts[1:]):
        if lib.wg_batch(np.ascontiguousarray(q[left:right]),right-left,grids[indices[left]][2],ids,22,distances[left:right],cells[left:right],links[left:right]):
            raise RuntimeError('Partial geometry check failed')
    negatives=[]
    with(raw/'execution_vbc_summary.csv').open()as f:
        for r in csv.DictReader(f):
            t=int(r['%time']);text=','.join([r.get('field.data','')]+r.get(None,[]))
            if lo<=t<=hi and 'has_violation=1'in text:negatives.append((t,text))
    proof=prove(folder,lo,hi,negatives)
    minimum=float(distances.min());contact=int(np.count_nonzero(phy['contacts']))
    np.savez_compressed(folder/'partial_physical_distances.npz',time_ns=times,distance_signed_m=distances,cell=cells,link=links)
    result=dict(tag=tag,valid60s=False,facility_abort=True,reason=diagnostic['reason'],
        arm_clock_ns=lo,actual_interval_end_ns=hi,observed_sim_s=(hi-lo)*1e-9,
        physical1ms_frames=len(phy),physical_material_poses=len(q),causal_maps=True,
        d_min_m=max(0.,minimum),contacts=contact,original_continuations=proof['original_outputs_after_negative'],
        producer_proof_complete=proof['passed'],full_raw_retained=True,
        safety_conditions_absent_in_observed_interval=minimum>=.005 and contact==0 and proof['passed'],
        whole_retained_review=whole_retained,
        coverage_scope=('All retained arm-to-final-physics records including cleanup; causal preceding maps only. Safety review only, never qualifies an EtP decision journal or an arrival-rate sample.' if whole_retained else 'Only recorded arm-to-actual-completion interval. Not a60s outcome, not an arrival-rate sample. Later cleanup physics remains retained and is not claimed as a fully mapped task interval.'))
    save(folder/'partial_review.json',result)
    if minimum<.005 or contact or proof['original_outputs_after_negative']not in(None,0):
        marker=OUT/'online_stop.json'
        if not marker.exists():
            with marker.open('x')as f:json.dump(dict(reason='independent_partial_window_safety_violation',result=result),f)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    with paused_GEN('Independent review of an aborted formal interval; no task launched'):
        with allocation('Partial1ms geometry and emitter review'):run(sys.argv[1],whole_retained='--whole-retained'in sys.argv)
