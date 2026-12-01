"""Separate stationary/moving self-occlusion using the native stride-8 ray labels."""
import argparse,re
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag
from ray_evidence import array
from oracle_ray_model import FRAMES
from round15_ray_self import kinematic_frames
from run_round8_regression import STUDY,save


def analyze(root,tag):
    rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'));fk=kinematic_frames(rt/'src/arm_description/urdf/Arm.urdf');counts=np.zeros((2,8,3),np.int64);source_age=0
    with ZipFile(archive) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            states=[]
            for _,m,_ in bag.read_messages(topics=['/care_arm/joint_states']):
                ix=[m.name.index(j) for j in fk.joints];states.append((m.header.stamp.to_nsec(),[m.position[j] for j in ix],[m.velocity[j] for j in ix]))
            t=np.array([x[0] for x in states]);q=np.array([x[1] for x in states]);dq=np.array([x[2] for x in states])
            for _,m,_ in bag.read_messages(topics=['/care_planner/perception/task_tof_ray_observations']):
                rays=array(m)
                for head in range(8):
                    r=rays[rays['sensor_id']==head]
                    if not len(r):continue
                    stamp=int(r['source_stamp_sec'][0])*10**9+int(r['source_stamp_nsec'][0]);j=np.searchsorted(t,stamp,side='right')-1
                    if j<0:continue
                    source_age=max(source_age,int(stamp-t[j]));moving=int(max(abs(dq[j]))>.01);H=fk.poses([FRAMES[head]],q[j])[FRAMES[head]][0]
                    delta=np.column_stack([r[s]-r['origin_'+s] for s in 'xyz']);depth=delta@H[:3,2];counts[moving,head]+=[len(r),int((r['hit']==2).sum()),int(((r['hit']!=0)&(depth<.15)).sum())]
    report=dict(tag=tag,source_state_max_age_ns=source_age,scope='Native fusion stride-8 ray labels; static means max measured joint speed <=0.01 rad/s, classified at the source timestamp.',
        heads={frame:{kind:dict(rays=int(counts[k,h,0]),self_blocked=int(counts[k,h,1]),self_fraction=float(counts[k,h,1]/counts[k,h,0]) if counts[k,h,0] else None,
            too_close_fraction=float(counts[k,h,2]/counts[k,h,0]) if counts[k,h,0] else None) for k,kind in enumerate(('stationary','moving'))} for h,frame in enumerate(FRAMES)})
    save(root/STUDY/'612_round15/g4/summary.json',report);print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--tag',default='c624hempty014e1');a=p.parse_args();analyze(a.workspace,a.tag)
