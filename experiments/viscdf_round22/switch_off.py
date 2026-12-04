"""Compositional OFF replay of retained XG wire inputs at changed boundaries.

Unchanged source is checked independently. This is a deterministic recorded-
input replay, not another closed-loop Gazebo exposure.
"""
import ast
import copy
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import types
from zipfile import ZipFile
import numpy as np
import yaml
from common import ROOT,WORKTREE,F0_SOURCE,OUT,STUDY,JOINTS,SWITCHES,sha,save
sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
from shared_stop_latch import SharedStopLatch,NOMINAL,BRAKE,SUPPRESSED
from joint_position_envelope import cap_velocity


class Stamp:
    def __init__(self,ns=0):self.ns=int(ns)
    def to_sec(self):return self.ns*1e-9
    def to_nsec(self):return self.ns
    def __sub__(self,b):return Stamp(self.ns-b.ns)
    def __deepcopy__(self,memo):return Stamp(self.ns)


def message(**kwargs):return types.SimpleNamespace(**kwargs)
class Publisher:
    def __init__(self):self.value=None
    def publish(self,m):self.value=copy.deepcopy(m)


def methods(root,classname,names,namespace,file='joint_velocity_rate_limiter_node.py'):
    path=root/'src/egocentric_arm_planner/scripts'/file;tree=ast.parse(path.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==classname)
    chosen=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in names]
    if len(chosen)!=len(names):raise RuntimeError('Missing production replay method')
    exec(compile(ast.Module(body=chosen,type_ignores=[]),str(path),'exec'),namespace)
    return type(classname,(),{x.name:namespace[x.name] for x in chosen})


def limiter(root,clock,config):
    ros=message(Time=message(now=lambda:Stamp(clock[0])),core=message(is_shutdown_requested=lambda:False),
        is_shutdown=lambda:False,logwarn_throttle=lambda *a:None)
    ns=dict(rospy=ros,np=np,cap_velocity=cap_velocity,Float64MultiArray=message,String=message,
        JointState=lambda:message(header=message()),NOMINAL=NOMINAL,BRAKE=BRAKE,SUPPRESSED=SUPPRESSED)
    cls=methods(root,'JointVelocityRateLimiter',['_desired_cb','_position_cb','_set_hold','_vbc_hold_cb','_gcdf_hold_cb',
        '_timer_tick','_shutdown_requested','_publish_summary'],ns)
    n=cls();n._lock=threading.Lock();n._output_latch=SharedStopLatch();n._stopping=False;n.dof=7;n.rate=100.;n.input_timeout=.1
    n._desired=n._last_output=np.zeros(7);n._desired_received=n._last_tick=None;n._vbc_hold=n._gcdf_hold=False
    n._input_count=n._output_count=n._limited_cycle_count=n._held_input_count=0;n._max_accel_ratio=0.
    n.pub=Publisher();n.stamped_pub=Publisher();n.summary_pub=Publisher();n.joint_names=JOINTS
    n.velocity_limits=np.array([config['mpc']['joint_velocity_limits'][j] for j in JOINTS])
    n.acceleration_limits=np.array([config['mpc']['joint_acceleration_limits'][j] for j in JOINTS])
    n._position_envelope=True;n._position=None;n._position_stamp=None
    n._position_lower=np.array([config['mpc']['joint_position_limits'][j]['lower'] for j in JOINTS])+.01
    n._position_upper=np.array([config['mpc']['joint_position_limits'][j]['upper'] for j in JOINTS])-.01
    n._position_limited_cycles=n._position_infeasible_cycles=n._position_unavailable_cycles=0
    return n


def core_library():
    source=Path(__file__).resolve().with_name('switch_core_pair.cpp');baseline=F0_SOURCE/'src/care_velocity_controller/include/care_velocity_controller/expiring_velocity_core.hpp'
    signature=hashlib.sha256((sha(source)+sha(baseline)+sha(WORKTREE/'src/care_velocity_controller/include/care_velocity_controller/expiring_velocity_core.hpp')).encode()).hexdigest()
    binary=Path('/tmp')/('care_round22_off_core_'+signature[:20]+'.so')
    if not binary.exists():subprocess.run(['c++','-std=c++14','-O2','-shared','-fPIC','-I'+str(WORKTREE/'src/care_velocity_controller/include'),
        '-DCARE_F0_CORE="'+str(baseline)+'"',str(source),'-o',str(binary)],check=True)
    lib=ct.CDLL(str(binary));d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');lib.replay_native_core_pair.argtypes=[d,ct.c_int,d]
    return lib,signature


def source_projection():
    checks=[]
    for rel in ['src/egocentric_arm_planner/src/local_sparse_scp_planner.cpp','src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp']:
        before=(F0_SOURCE/rel).read_text();after=(WORKTREE/rel).read_text()
        after=after.replace('#include <care_confidence_map/brake_safety_b3.hpp>\n','')
        after=re.sub(r'^\s*care_confidence_map::startBrakeSignoffB3\(\);\n','\n',after,flags=re.M)
        after=after.replace('  if(!care_confidence_map::acceptBrakeSignoffB3(msg,"planner_signoff"))return;\n','')
        needle='    if(care_confidence_map::b3Flag("CARE_BRAKE_AWARE_SIGNOFF")) {'
        while needle in after:
            begin=after.index(needle);pos=after.index('{',begin);depth=1;pos+=1
            while depth:
                depth+=(after[pos]=='{')-(after[pos]=='}');pos+=1
            after=after[:begin]+after[pos:]
        # Ignore whitespace only outside string/character literals; compare
        # every remaining original token, including branch/publish ordering.
        token=re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/|[^\s]')
        normalize=lambda t:[x for x in token.findall(t) if not x.startswith('//') and not x.startswith('/*')]
        equal=normalize(before)==normalize(after)
        checks.append(dict(file=rel,unchanged_when_new_hooks_removed=equal,baseline_sha256=sha(F0_SOURCE/rel),candidate_sha256=sha(WORKTREE/rel)))
        if not equal:raise RuntimeError('Unrelated changes in signoff source '+rel)
    save(OUT/'switch_off/source_projection.json',dict(passed=True,checks=checks,
        scope='Original planner and VBC decision bodies remain token-identical; only independent disabled identity hooks precede them'))


def replay_bag(file,tag,core,gate):
    import rosbag
    config=yaml.safe_load((F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
    clock=[0];nodes=[limiter(root,clock,config) for root in (F0_SOURCE,WORKTREE)]
    measured=np.zeros(7);incoming=np.zeros(7);cmd_stamp=0.;sequence=ingress=0;previous=None
    core_rows=[];limiter_rows=[];gates=[];counts={}
    topics=['/clock','/care_arm/joint_states','/care_arm/arm_group_velocity_controller/command_stamped',
        '/care_planner/execution/tracker_velocity_desired','/care_planner/optimized_trajectory','/care_planner/committed_trajectory']
    with rosbag.Bag(str(file)) as bag:
        for topic,msg,receipt in bag.read_messages(topics=topics):
            counts[topic]=counts.get(topic,0)+1;clock[0]=receipt.to_nsec()
            if topic=='/care_arm/joint_states':
                measured=np.array(msg.velocity,float);position=message(name=msg.name,position=msg.position,header=message(stamp=Stamp(msg.header.stamp.to_nsec())))
                for n in nodes:n._position_cb(position)
            elif topic=='/care_planner/execution/tracker_velocity_desired':
                for n in nodes:n._desired_cb(message(data=list(msg.data)))
            elif topic=='/care_arm/arm_group_velocity_controller/command_stamped':
                clock[0]=msg.header.stamp.to_nsec()
                for n in nodes:n._timer_tick(None)
                a,b=nodes;equal=a.pub.value.data==b.pub.value.data and a.summary_pub.value.data==b.summary_pub.value.data
                if not equal:raise RuntimeError('Limiter OFF mismatch '+tag+' '+str(clock[0]))
                limiter_rows.append(dict(stamp_ns=clock[0],equal=True,baseline=a.pub.value.data,candidate=b.pub.value.data,
                    status=a._last_status,summary=a.summary_pub.value.data))
                incoming=np.array(msg.velocity,float);cmd_stamp=msg.header.stamp.to_sec();sequence=msg.header.seq;ingress+=1
            elif topic=='/clock':
                now=msg.clock.to_sec();period=0. if previous is None else now-previous;previous=now
                core_rows.append([now,period,cmd_stamp,sequence,ingress,bool(ingress),*incoming,*measured,0.])
            else:
                knots=np.array([[*p.positions,*p.velocities,*p.accelerations,p.time_from_start.to_nsec()] for p in msg.points],float)
                if knots.shape[1]!=22:raise RuntimeError('Retained XG knot schema changed')
                answer=gate.b3_signoff_off_replay(np.ascontiguousarray(knots),len(knots))
                if answer:raise RuntimeError('Disabled B3 gate changed a recorded trajectory')
                gates.append(dict(topic=topic,stamp_ns=msg.header.stamp.to_nsec(),knots=len(knots),identity_hook=True))
    array=np.ascontiguousarray(core_rows,float);out=np.empty((len(array),10))
    mismatches=core.replay_native_core_pair(array,len(array),out)
    if mismatches:raise RuntimeError('Native controller core OFF mismatch '+str(mismatches))
    dest=OUT/'switch_off'/tag;dest.mkdir(exist_ok=True)
    np.savez_compressed(dest/'native_core.npz',inputs=array,decisions=out)
    with (dest/'limiter_decisions.jsonl').open('w') as f:
        for row in limiter_rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
    save(dest/'trajectory_identity_hooks.json',gates)
    result=dict(tag=tag,passed=True,source_bag_sha256=sha(file),wire_events=counts,
        native_controller_decisions=len(array),limiter_decisions=len(limiter_rows),trajectory_identity_hooks=len(gates),
        native_controller_mismatches=int(mismatches),limiter_mismatches=0,identity_hook_mismatches=0,
        native_core_statuses={str(int(m)):int(np.sum(out[:,1]==m)) for m in np.unique(out[:,1])},
        scope='Actual native policy headers and Python limiter method bodies on retained wire event order; actual new signoff hook on every retained optimized/committed path. Original upstream optimizer/verifier bodies are independently token-checked, not rerun as a closed-loop simulation.')
    save(dest/'assessment.json',result);print(json.dumps(result),flush=True);return result


def run():
    for flag in SWITCHES:os.environ[flag]='false'
    source_projection();core,signature=core_library()
    gate=ct.CDLL(str(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/b3_probe.so'))
    d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');gate.b3_signoff_off_replay.argtypes=[d,ct.c_int]
    rows=[]
    for repeat in (1,2,3):
        tag='c629exg014e'+str(repeat);dest=OUT/'switch_off/inputs'/tag;dest.mkdir(parents=True,exist_ok=True)
        bag=dest/'geometry_observations.bag'
        if not bag.exists():
            with ZipFile(STUDY/'612_round19/retained'/tag/'native_original.zip') as z,z.open('run/geometry_observations.bag') as src,bag.open('xb') as target:
                import shutil;shutil.copyfileobj(src,target)
        rows.append(replay_bag(bag,tag,core,gate))
    save(OUT/'switch_off/output_boundaries.json',dict(passed=True,rows=rows,core_pair_source_signature=signature,
        switches={f:False for f in SWITCHES},scope='Output/signoff boundaries. Neural model and continuity commit replay are separately required.'))


if __name__=='__main__':run()
