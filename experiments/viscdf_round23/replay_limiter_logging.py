"""Both OFF/logging settings on reconstructed retained limiter input order.

Reports the distinction between pair equality and reproducing historical
outputs. Never promotes this boundary check into full RP qualification.
"""
import json
import os
import shutil
import time
import zipfile
import numpy as np
import yaml
from common import ROOT, WORKTREE, F0_SOURCE, OLD, STUDY, OUT, TMP, WINDOWS, SWITCHES, sha, save
from replay_recorded import helper

def run():
    import rosbag
    h=helper();dest=OUT/'replay/limiter_logging';dest.mkdir(exist_ok=True)
    os.environ['CARE_COMMAND_AUDIT_DIR']=str(dest)
    for flag in SWITCHES:os.environ[flag]='false'
    cfg=yaml.safe_load((F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
    rows=[];all_extra=[]
    for tag in WINDOWS+['c629exg014e'+str(i) for i in (1,2,3)]:
        archive=OLD/'windows'/tag/'native_original.zip' if tag in WINDOWS else STUDY/'612_round19/retained'/tag/'native_original.zip'
        bag=TMP/'replay/geometry_observations.bag'
        if bag.exists():raise RuntimeError('Do not reuse an unverified extracted bag')
        with zipfile.ZipFile(archive) as z,z.open('run/geometry_observations.bag') as src,bag.open('xb') as dst:shutil.copyfileobj(src,dst)
        expected=json.loads((OUT/'replay'/tag/'assessment.json').read_text())['input_bag_sha256']
        if sha(bag)!=expected:raise RuntimeError('Input changed')
        clock=[0];nodes=[h.limiter(root,clock,cfg) for root in (F0_SOURCE,WORKTREE,WORKTREE)]
        decisions=0;different=[0,0];historical=0;timing=[]
        topics=['/care_arm/joint_states','/care_planner/execution/tracker_velocity_desired',
                '/care_arm/arm_group_velocity_controller/command_stamped']
        with rosbag.Bag(str(bag)) as b:
            for topic,msg,stamp in b.read_messages(topics=topics):
                clock[0]=stamp.to_nsec()
                if topic=='/care_arm/joint_states':
                    value=h.message(name=msg.name,position=msg.position,header=h.message(stamp=h.Stamp(msg.header.stamp.to_nsec())))
                    for n in nodes:n._position_cb(value)
                elif topic=='/care_planner/execution/tracker_velocity_desired':
                    for n in nodes:n._desired_cb(h.message(data=list(msg.data)))
                else:
                    clock[0]=msg.header.stamp.to_nsec();times=[]
                    for i,node in enumerate(nodes):
                        os.environ['CARE_COMMAND_AUDIT_LOG']='true' if i==2 else 'false'
                        began=time.perf_counter_ns();node._timer_tick(None);times.append(time.perf_counter_ns()-began)
                    os.environ['CARE_COMMAND_AUDIT_LOG']='false';decisions+=1
                    for i in (1,2):
                        different[i-1]+=int(nodes[0].pub.value.data!=nodes[i].pub.value.data or nodes[0].summary_pub.value.data!=nodes[i].summary_pub.value.data)
                    historical+=int(nodes[0].pub.value.data!=list(msg.velocity));timing.append(times)
        bag.unlink()
        array=np.asarray(timing,dtype=np.int64);extra=array[:,2]-array[:,1];all_extra.extend(extra.tolist())
        np.save(dest/(tag+'_cycle_ns.npy'),array)
        row=dict(tag=tag,decisions=decisions,a_off_mismatches=different[0],b_logging_mismatches=different[1],
            historical_mismatches=historical,logging_extra_ns=dict(p50=float(np.percentile(extra,50)),p99=float(np.percentile(extra,99))))
        rows.append(row);save(dest/(tag+'.json'),row);print(tag,decisions,different,flush=True)
    save(dest/'assessment.json',dict(qualified=False,boundary_check_passed=all(not r['a_off_mismatches'] and not r['b_logging_mismatches'] for r in rows),
        rows=rows,logging_extra_ns=dict(p50=float(np.percentile(all_extra,50)),p99=float(np.percentile(all_extra,99))),
        scope='Production limiter method bodies, same reconstructed bag recorder order. Added logging overhead at this boundary only, not a full planner control cycle. Historical callback schedule is absent.'))

if __name__=='__main__':run()
