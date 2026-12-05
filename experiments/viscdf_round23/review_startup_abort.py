"""Read-only diagnosis of retained abort; NEVER resolves or clears a stop."""
import ctypes as ct
import json
from pathlib import Path
import numpy as np
from round23_common import ROOT,OUT,STUDY,F0_SOURCE,sha,save
from window_score import native_grids,PHYSICS
from command_proof import WIRE

def run():
    tag='c633lsan002e1retry2';folder=OUT/'windows'/tag
    marker=OUT/'online_stop.json';original=marker.read_bytes();event=json.loads(original)
    if event.get('reason')!='external_physics_backlog_over200ms' or event.get('diagnostic_abort') is not True:raise RuntimeError('Unexpected retained stop; no automatic classification')
    arm=json.loads((folder/'monitor_arm.json').read_text())['ros_ns']
    clock=json.loads((OUT/'windows/timing'/tag/'task_clock.json').read_text());end=clock['completion_clock_ns']
    prepared=json.loads((folder/'prepared.json').read_text());runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
    bag=runtime/'outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_002_live_'+tag)/'run/geometry_observations.bag'
    grids=native_grids(bag);phy=np.fromfile(folder/'physics.bin',dtype=PHYSICS)
    all_contacts=int(np.count_nonzero(phy['contacts']));phy=phy[(phy['ns']>=arm)&(phy['ns']<=end)]
    ns=np.repeat(phy['ns'],2);ns[::2]-=1_000_000;q=np.ascontiguousarray(phy['states'].reshape(-1,14)[:,:7])
    keep=(ns>=arm)&(ns<=end);ns=ns[keep];q=np.ascontiguousarray(q[keep])
    index=np.searchsorted(np.array([g[0] for g in grids]),ns,'right')-1
    if not len(q) or np.any(index<0):raise RuntimeError('Missing actual map/pose evidence')
    maskfile=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
    mask=np.array([np.ravel_multi_index(v['index'],(38,38,23)) for v in json.loads(maskfile.read_text())['voxels']],np.int32)
    libpath=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so';lib=ct.CDLL(str(libpath))
    a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.wg_init.argtypes=[ct.c_char_p];lib.wg_batch.argtypes=[a,ct.c_int,b,i,ct.c_int,a,i,i]
    if lib.wg_init(str(F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').encode()):raise RuntimeError('Geometry init failed')
    distance=np.empty(len(q));cell=np.empty(len(q),np.int32);link=np.empty(len(q),np.int32)
    for k in np.unique(index):
        select=np.flatnonzero(index==k);values=np.empty(len(select));cells=np.empty(len(select),np.int32);links=np.empty(len(select),np.int32)
        if lib.wg_batch(np.ascontiguousarray(q[select]),len(select),grids[k][2],mask,22,values,cells,links):raise RuntimeError('Geometry evaluation failed')
        distance[select]=values;cell[select]=cells;link[select]=links
    command_files=[];commands=[]
    for file in (folder/'command_audit').glob('commands_*.bin'):
        if file.stat().st_size%WIRE.itemsize:raise RuntimeError('Incomplete producer record')
        commands.append(np.fromfile(file,dtype=WIRE));command_files.append(dict(file=str(file),sha256=sha(file)))
    commands=np.concatenate(commands);neg=int(np.count_nonzero((commands['stage']==9)&(commands['kind']==4)))
    result=dict(tag=tag,classification='startup observer-health diagnostic abort; no observed hard-safety trigger',
        retained_stop_sha256=sha(marker),stop_contents=event,stop_preserved=True,online_resumption_authorized=False,
        raw_physics_sha256=sha(folder/'physics.bin'),raw_bag_sha256=sha(bag),geometry_abi_sha256=sha(libpath),mask_sha256=sha(maskfile),
        review_interval_sim_ns=[arm,end],material_poses=len(q),d_min_actual_published_UNKNOWN_m=float(distance.min()),
        total_contact_frames=all_contacts,producer_predicted_below_h=neg,max_abs_joint_q_rad=float(abs(q).max()),
        maximum_emitted_joint_command_rad_s=float(abs(commands['v']).max()),producer_files=command_files,
        abort_detected_before_benchmark_arm=event['detected_sim_ns']<clock['arm_clock_ns'],benchmark_elapsed_sim_s=clock['elapsed_sim_s'],
        controller_fingerprint=json.loads((folder/'controller_fingerprint.json').read_text())['actual_fingerprint'])
    if distance.min()<.005 or all_contacts or neg:raise RuntimeError('Observed hard-safety event: retain stop, do not classify as startup-only')
    if marker.read_bytes()!=original:raise RuntimeError('Stop changed during read-only review')
    save(folder/'startup_abort_review.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':run()
