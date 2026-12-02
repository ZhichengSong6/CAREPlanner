"""Invoke production unifiedFrame on every frozen segment's measured control-cycle states."""
import argparse,ctypes as ct,os,shlex,subprocess
from pathlib import Path
import numpy as np
from compute_fixed_mount_mask import RobotGeometry
from round15_p2_stop_probe import solids
from round16_evidence import X,metric,maps,output
from run_round8_regression import STUDY,load,save,digest

W=Path(__file__).resolve().parents[2]

def run(root):
 out=output(root)/'c/monitor_native';out.mkdir(parents=True,exist_ok=True);source=Path(__file__).with_suffix('.cpp');binary=out/'monitor.so'
 flagsfile=root/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime/build/care_confidence_map/CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir/flags.make'
 options=dict(line.split(' = ',1) for line in flagsfile.read_text().splitlines() if ' = ' in line);flags=[]
 for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):flags+=shlex.split(options[key].replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'))
 subprocess.run(['/usr/bin/c++','-I'+str(W/'src/care_confidence_map/include'),*flags,'-O2','-shared','-fPIC',str(source),'-o',str(binary),'-lcrypto'],check=True)
 os.environ.update(CARE_TRACKING_ENVELOPE_FILE=str(root/STUDY/'612_round5/e1/tracking_envelope.json'),CARE_SPEED_CAP_FROM_ENVELOPE='true',CARE_UNKNOWN_HARD_FLOOR_M='0.005')
 g=RobotGeometry(W/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');templates=solids(g,np.zeros(7));parts=[p for link in sorted(g.geometry_by_link.keys()-g.fixed_links) for p in g.geometry_by_link[link]];links=[p['link'] for p in parts]
 # Match the ordering used by the production primitive witness serializer.
 if [r['name'] for r in templates]!=[p['name'] for p in parts]:raise ValueError('Primitive ordering differs')
 envelope=load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file'];inputs=out/'input.json';save(inputs,dict(urdf=str(g.path),envelope=envelope,solids=templates))
 lib=ct.CDLL(str(binary));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');integer=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
 lib.monitor_create.argtypes=[ct.c_char_p];lib.monitor_create.restype=ct.c_void_p;lib.monitor_error.restype=ct.c_char_p;lib.monitor_evaluate.argtypes=[ct.c_void_p,a,a,b,ct.c_int,integer,a];lib.monitor_free.argtypes=[ct.c_void_p]
 handle=lib.monitor_create(str(inputs).encode())
 if not handle:raise RuntimeError(lib.monitor_error().decode())
 poses=g.poses(sorted(set(links)),np.zeros(7));sample=np.stack([poses[p['link']]@p['origin'] for p in parts],axis=1);selfcheck=[]
 for state,speed,expected in [(1,0.,1),(0,0.,0),(2,0.,0),(1,100.,-1)]:
  status=np.empty(1,np.int32);witness=np.zeros((1,6));lib.monitor_evaluate(handle,np.ascontiguousarray(sample),np.full((1,7),speed),np.full(38*38*23,state,np.uint8),1,status,witness)
  if status[0]!=expected:raise ValueError('Native stop-kernel self-check failed')
  selfcheck.append(dict(uniform_state=state,joint_speed_rad_s=speed,status=int(status[0])))
 save(out/'selfcheck.json',dict(passed=True,rows=selfcheck))
 reports=[]
 try:
  for tag in X:
   _,folder=metric(root,tag);phy=np.load(folder/(tag+'_physical.npz'));grid=maps(root,tag);timeline=load(folder/'window_scores'/(tag+'.json'))['timeline']['trajectories'];records=[]
   for row in timeline:
    owner=int(row['exec_ns']);dest=out/tag/(str(owner)+'.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():records.append(load(dest));continue
    end=row.get('next_exec_ns') or owner+round(row['duration_ros_s']*1e9);sel=np.flatnonzero((phy['t_ns']>=owner)&(phy['t_ns']<end))[::10]
    if not len(sel):record=dict(owner=owner,status='no_measured_owner_interval',checked=0)
    else:
     q=phy['q'][sel];poses=g.poses(sorted(set(links)),q);transforms=np.stack([poses[p['link']]@p['origin'] for p in parts],axis=1);vel=np.ascontiguousarray(phy['dq'][sel]);at=int(np.searchsorted(grid['stamps'],owner,'right')-1)
     if at<0:raise ValueError('No native signature map')
     status=np.empty(len(sel),np.int32);witness=np.zeros((len(sel),6));lib.monitor_evaluate(handle,np.ascontiguousarray(transforms),vel,np.ascontiguousarray(grid['states'][at]),len(sel),status,witness)
     if np.any(status==-2):raise RuntimeError(lib.monitor_error().decode())
     failures=np.flatnonzero(status<=0);j=int(failures[0]) if len(failures) else 0
     record=dict(owner=owner,status='reject' if len(failures) else 'pass',checked=len(sel),stop_veto_samples=int((status==0).sum()),unsupported_speed_samples=int((status==-1).sum()),map_stamp_ns=int(grid['stamps'][at]),
       first_witness=None if not len(failures) else dict(physical_ns=int(phy['t_ns'][sel[j]]),result=int(status[j]),link_index=int(witness[j,0]),cell=int(witness[j,1]),raw_m=float(witness[j,2]),predicted_m=float(witness[j,3]),reserve_m=float(witness[j,4]),state=int(witness[j,5])))
     np.savez_compressed(dest.with_suffix('.npz'),physical_ns=phy['t_ns'][sel],status=status,witness=witness)
    save(dest,record);records.append(record)
   result=dict(tag=tag,segments=len(records),rejected=sum(r['status']=='reject' for r in records),passed=sum(r['status']=='pass' for r in records),missing=sum(r['status'].startswith('no_') for r in records),records=records);reports.append(result);save(out/(tag+'.json'),result);print(tag,result['rejected'],result['passed'],result['missing'],flush=True)
 finally:lib.monitor_free(handle)
 save(out/'summary.json',dict(windows=reports,source_sha256=digest(source),binary_sha256=digest(binary),
    unified_header_sha256=digest(W/'src/care_confidence_map/include/care_confidence_map/unified_margin.hpp'),
    scope='Exact production unifiedFrame(signing=false), original E1 occupied floors, donor measured q/dq each10 native physics ticks; fixed native snapshot at segment signature. This is the stop-envelope geometry decision; source-age transport validity remains in c5, not inferred here.'))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
