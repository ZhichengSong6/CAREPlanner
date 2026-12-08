"""Independent no-arm review; distinguish measured snapshot from no task data."""
import ctypes as ct
import numpy as np
from round26_common import *

def run(tag):
    folder=OUT/'windows'/tag;classification=json.loads((folder/'launch_classification.json').read_text())
    if classification['arm_count']!=0:raise RuntimeError('Armed attempts require full interval review')
    from command_proof import WIRE
    records=[];files=[]
    for p in sorted((folder/'command_audit').glob('commands_*.bin')):
        a=np.fromfile(p,WIRE)
        if p.stat().st_size%WIRE.itemsize or(len(a)and(a['seq'][0]!=1 or np.any(np.diff(a['seq'].astype(np.int64))!=1))):
            raise RuntimeError('Incomplete original producer sequence')
        records.append(a);files.append(dict(file=str(p),sha256=sha(p),records=len(a)))
    if not records:raise RuntimeError('No emitter evidence')
    all_rows=np.concatenate(records);motion=int(np.count_nonzero((all_rows['stage']==2)&(all_rows['kind']==1)))
    negatives=int(np.count_nonzero((all_rows['stage']==9)&(all_rows['kind']==4)))
    physics=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
    physical=np.memmap(folder/'physics.bin',dtype=physics,mode='r')
    if not len(physical):raise RuntimeError('No independent prearm physics')
    contacts=int(np.count_nonzero(physical['contacts']))
    boot=json.loads((folder/'bootstrap.json').read_text())
    q=np.ascontiguousarray(np.unique(physical['states'].reshape(-1,14)[:,:7],axis=0),dtype=np.float64)
    state=np.ascontiguousarray(np.load(folder/'initial_native_state.npy').reshape(-1),np.uint8)
    mask=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
    ids=np.asarray([np.ravel_multi_index(v['index'],(38,38,23))for v in json.loads(mask.read_text())['voxels']],np.int32)
    if len(set(ids))!=22 or boot['free_cells']!=1227:raise RuntimeError('Prior/mask differ')
    prepared=json.loads((folder/'prepared.json').read_text());runtime=Path(prepared['folder'])/'baseline/fixed/runtime'
    path=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/window_geometry.so';lib=ct.CDLL(str(path))
    floats=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');bytes_=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');ints=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.wg_init.argtypes=[ct.c_char_p];lib.wg_batch.argtypes=[floats,ct.c_int,bytes_,ints,ct.c_int,floats,ints,ints]
    if lib.wg_init(str(runtime/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf').encode()):raise RuntimeError('Geometry init failed')
    distance=np.empty(len(q));cell=np.empty(len(q),np.int32);link=np.empty(len(q),np.int32)
    if lib.wg_batch(q,len(q),state,ids,22,distance,cell,link):raise RuntimeError('Geometry check failed')
    minimum=float(np.min(distance))
    good=bool(motion==0 and negatives==0 and contacts==0 and minimum>=.005)
    review=dict(tag=tag,no_arm=True,arm_count=0,post_arm_interval_empty=True,
        planner_motion_commands_after_arm=0,planner_original_commands_total=motion,native_predicted_below_h=negatives,
        original_continuations=0 if not negatives else None,contacts=contacts,prearm_physics_frames=len(physical),
        d_min_m=minimum,distinct_measured_poses=len(q),distance_scope='All measured pre/post physics poses at every 1ms step against the actual initial bootstrap map (conservative when observation frees further cells). No benchmark arm was emitted, so the post-arm interval is empty.',
        producer_proof_complete=motion==0 and negatives==0,safety_conditions_absent_in_observed_interval=good,
        evidence=files+[dict(file=str(folder/name),sha256=sha(folder/name))for name in('bootstrap.json','initial_native_state.npy','physics.bin','launch_classification.json')],
        geometry_library_sha256=sha(path),full_raw_retained=True)
    save(folder/'prearm_independent_review.json',review)
    if not good:raise RuntimeError('Prearm independent review failed; do not archive stop')
    print(tag,'no-arm independent review PASS; all measured prearm poses min mm',minimum*1000,'contacts',contacts,flush=True)

if __name__=='__main__':
    import sys
    from host_control import paused_GEN
    with paused_GEN('Independent no-arm diagnostic marker review; no task starts'):
        with allocation('No-arm producer/physical/saved-snapshot evidence'):run(sys.argv[1])
