"""Export B3 wrong-binding evidence before any retirement of its raw data.

Stopping displacement uses the same collision primitives for both controllers,
with every recorded 1ms pre/post pose. The angular material discretization is
bracketed; this is a matched diagnostic, not qualification of B4.
"""
import itertools
import math
import xml.etree.ElementTree as ET
import numpy as np
from common import F0_SOURCE, OLD, OUT, sha, save
from a1_oracle import Oracle, origin
from stock_compare import PHYSICS
from exclusive_compute import allocation

LINKS=['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3']

def materials():
    path=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf';result=[]
    for link in ET.parse(path).findall('link'):
        if link.get('name') not in LINKS:continue
        for collision in link.findall('collision'):
            geom=collision.find('geometry');transform=origin(collision.find('origin'));cover=0.
            if geom.find('box') is not None:
                half=np.fromstring(geom.find('box').get('size'),sep=' ')/2
                points=np.asarray(list(itertools.product((-1,1),repeat=3)))*half
            elif geom.find('cylinder') is not None:
                item=geom.find('cylinder');r=float(item.get('radius'));z=float(item.get('length'))/2
                angle=np.arange(128)*2*math.pi/128
                points=np.vstack([np.column_stack((r*np.cos(angle),r*np.sin(angle),np.full(128,s*z))) for s in (-1,1)])
                cover=2*r*math.sin(math.pi/256)
            elif geom.find('sphere') is not None:
                r=float(geom.find('sphere').get('radius'))
                points=np.vstack((np.eye(3),-np.eye(3)))*r
                # Six axis directions cover a sphere within this Euclidean gap.
                cover=r*math.sqrt(2-2/math.sqrt(3))
            else:raise RuntimeError('Unexpected comparison geometry')
            points=points@transform[:3,:3].T+transform[:3,3]
            result.append(dict(link=link.get('name'),points=points,cover=cover))
    return result,sha(path)

def read_stopping(file,trigger,end):
    raw=np.memmap(file,dtype=PHYSICS,mode='r',shape=(file.stat().st_size//PHYSICS.itemsize,))
    i=np.searchsorted(raw['ns'],trigger,side='right')-1
    if i<0:raise RuntimeError('No preceding physical trigger pose')
    select=np.flatnonzero((raw['ns']>=raw['ns'][i])&(raw['ns']<=end))
    states=np.asarray(raw['state'][select])
    poses=np.stack((states[:,:7],states[:,14:21]),axis=1).reshape(-1,7)
    velocities=np.stack((states[:,7:14],states[:,21:28]),axis=1).reshape(-1,7)
    return dict(q0=poses[1],q=poses,dq0=velocities[1],t=raw['ns'][select].copy(),
                dq=velocities,contacts=int(raw['contacts'][select].sum()),
                origin_lag_ns=int(trigger-raw['ns'][i]))

def score(oracle,parts,samples):
    # Old sessions immediately reset into the next independent trial. A fixed
    # post-stop tail can therefore include a teleport. End this trial at the
    # FIRST confirmed fifty-ms rest dwell, before any subsequent pose setup.
    rest=None;end_step=len(samples['t'])
    per_step=np.max(abs(samples['dq'].reshape(-1,2,7)),axis=(1,2))
    for start in range(len(per_step)-49):
        if np.all(per_step[start:start+50]<.0005):
            rest=int(samples['t'][start]);end_step=start+50;break
    if rest is None:raise RuntimeError('No sustained physical rest inside trial scope')
    frames=oracle.transforms(np.vstack((samples['q0'],samples['q'][:2*end_step])))
    lower={l:0. for l in LINKS};upper=lower.copy()
    for part in parts:
        link=part['link'];T=frames[link]
        world=np.einsum('nij,pj->npi',T[:,:3,:3],part['points'])+T[:,:3,3][:,None,:]
        delta=np.linalg.norm(world[1:]-world[0],axis=2).max(axis=1)
        rotation=T[1:,:3,:3]-T[0,:3,:3]
        norm=np.linalg.svd(rotation,compute_uv=False)[:,0]
        lower[link]=max(lower[link],float(delta.max()))
        upper[link]=max(upper[link],float((delta+norm*part['cover']).max()))
    return dict(displacement_lower_m=lower,displacement_upper_m=upper,
        trigger_dq_rad_s=samples['dq0'].tolist(),contacts=samples['contacts'],
        measured_rest_ns=rest,examined_through_ns=int(samples['t'][end_step-1]),
        rest_dwell_samples=50,origin_lag_ns=samples['origin_lag_ns'])

def run():
    import json
    import yaml
    import hashlib
    folder=OUT/'B3_binding/binding_compare_v3';stimuli=json.loads((folder/'stimuli.json').read_text())['rows']
    oracle=Oracle();parts,geometry=materials();rows=[]
    for i,stimulus in enumerate(stimuli):
        old=stimulus['old_record'];new=json.loads((folder/('%02d.json'%i)).read_text())
        old_session=OLD/'B3/validation2/sessions'/old['session']
        old_physics=old_session/'physics.bin';new_physics=folder/'physics.bin'
        if old_physics.exists():old_full_sha=sha(old_physics)
        else:
            frozen_evidence=json.loads((OUT/'B3_binding/evidence_at_raw_retirement.json').read_text())
            old_full_sha=next(r['old_physics_sha256'] for r in frozen_evidence['rows'] if r['old_trial']==old['index'])
            old_physics=OUT/'B3_binding/comparison_raw'/('%04d.expiring.physics.bin'%old['index'])
        a=read_stopping(old_physics,old['trigger_ros_ns'],old['settled_native_ros_ns']+100_000_000)
        b=read_stopping(new_physics,new['trigger_ros_ns'],new['end_ros_ns'])
        av=score(oracle,parts,a);bv=score(oracle,parts,b)
        provenance=json.loads((old_session/'provenance.json').read_text())
        config=F0_SOURCE/'src/arm_description/config/controllers_watchdog.yaml'
        if sha(config)!=provenance['controller_config_sha256']:raise RuntimeError('Old controller parameter source changed')
        old_binding=dict(controllers=yaml.safe_load(config.read_text())['care_arm'],
            loaded_controller_so_sha256=provenance['controller_so_sha256'],
            command_topic='/care_arm/arm_group_velocity_controller/command_stamped',
            message_type='sensor_msgs/JointState',limiter_rate_hz=100.,physics_step_s=provenance['physics_step_s'],
            ros_control_plugin=ET.parse(old_session/'arm_physics.urdf').find('.//plugin[@name="gazebo_ros_control"]').attrib)
        old_binding_hash=hashlib.sha256(json.dumps(old_binding,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        rows.append(dict(old_trial=old['index'],target_link=stimulus['design']['target_link'],
            target_speed_mps=stimulus['design']['target_speed_mps'],expiring=av,stock=bv,
            planned_trigger_phase_s=old['trigger_phase_s'],actual_stock_trigger_phase_s=(new['trigger_ros_ns']-new['begin_ros_ns'])/1e9,
            expiring_stop_to_rest_ms=None if av['measured_rest_ns'] is None else (av['measured_rest_ns']-old['trigger_ros_ns'])/1e6,
            stock_stop_to_rest_ms=None if bv['measured_rest_ns'] is None else (bv['measured_rest_ns']-new['trigger_ros_ns'])/1e6,
            old_record_sha256=stimulus['old_record_sha256'],stock_record_sha256=sha(folder/('%02d.json'%i)),
            old_physics_sha256=old_full_sha,retained_old_physics_input_sha256=sha(old_physics),
            new_physics_sha256=sha(new_physics),
            expiring_live_components=json.loads((old_session/'live_components.json').read_text()),
            expiring_fingerprint=old_binding_hash,expiring_fingerprint_fields=old_binding,
            stock_controller_fingerprint=new['controller_fingerprint']))
    save(OUT/'B3_binding/evidence.json',dict(rows=rows,geometry_sha256=geometry,
        B3_sha256=sha(OLD/'B3/brake_table_B3.json'),B3_qualification_remains=False,
        B4_qualified=False,B4_trials=0,calibration_role='Section2.5 controller binding diagnostic only',
        measured_quantity='Maximum material displacement from the last post-physics pose at/before stop request to every retained1ms pre/post pose through rest, on identical collision primitives. Lower/upper bracket material angular sampling only; not a continuous-time stopping certificate.',
        physics_sampling_s=.001,comparisons_use_same_reference_knots=True,
        qualification_limit='Actual start-state/trigger differences are reported. These trials do not pass through a planner and cannot be B4 calibration.',
        raw_B3_retirement_evidence_exported=True))
    for r in rows:
        print(r['old_trial'],r['target_speed_mps'],'wrist3 mm',
              r['expiring']['displacement_lower_m']['wrist_link3']*1000,
              r['stock']['displacement_lower_m']['wrist_link3']*1000,flush=True)

if __name__=='__main__':
    with allocation('B3_binding_offline'):run()
