"""Stock controller and limiter replays, with explicit missing-boundary audit.

Does not qualify a full replay by composing partial checks. In particular,
hash-only model logs and missing internal callback inputs remain unavailable.
"""
import csv
import ctypes as ct
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
from common import ROOT, WORKTREE, STUDY, OLD, OUT, TMP, WINDOWS, SWITCHES, F0_SOURCE, sha, save

def helper():
    path=WORKTREE/'experiments/viscdf_round22/switch_off.py'
    spec=importlib.util.spec_from_file_location('limiter_replay_methods',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    import command_audit
    original=module.methods
    def methods(root,classname,names,namespace,file='joint_velocity_rate_limiter_node.py'):
        namespace['command_audit']=command_audit
        return original(root,classname,names,namespace,file)
    module.methods=methods
    return module

def zip_inventory(archive):
    counts={};model=[]
    names={'signoff_identity':'run/execution_audit_identity.csv','commit':'run/committed_trajectory.csv',
        'limiter':'run/rate_limiter_summary.csv','tracker_output':'run/tracker_desired_velocity.csv',
        'final_joint_command':'run/actuator_command.csv'}
    with zipfile.ZipFile(archive) as z:
        for key,name in names.items():
            counts[key]=sum(bool(l.strip()) for l in z.open(name))-1 if name in z.namelist() else None
        if 'root/cdf_input_domain.jsonl' in z.namelist():
            for line in z.open('root/cdf_input_domain.jsonl'):
                r=json.loads(line)
                if r.get('event')=='request':model.append(r)
        counts['hash_only_CQ01_model_requests']=len(model)
        counts['hash_only_CQ01_model_pairs']=sum(r['pairs'] for r in model)
        # Preserve request hashes without claiming they reconstruct the payload.
    return counts,model

def replay(tag,archive,h):
    import rosbag
    import yaml
    folder=OUT/'replay'/tag;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'assessment.json').exists():return json.loads((folder/'assessment.json').read_text())
    temp=TMP/'replay';temp.mkdir(parents=True,exist_ok=True)
    bag=temp/'geometry_observations.bag'
    # The first inspected bag was extracted before this runner. Verify it
    # against ZIP CRC/size; all later bags use the same streamed extraction.
    with zipfile.ZipFile(archive) as z:
        if bag.exists():
            import zlib
            crc=0
            with bag.open('rb') as f:
                for part in iter(lambda:f.read(1024*1024),b''):crc=zlib.crc32(part,crc)
            member=z.getinfo('run/geometry_observations.bag')
            if bag.stat().st_size!=member.file_size or crc!=member.CRC:raise RuntimeError('Wrong cached input bag')
        else:
            with z.open('run/geometry_observations.bag') as src,bag.open('xb') as dst:shutil.copyfileobj(src,dst)
    bag_sha=sha(bag);inventory,model_requests=zip_inventory(archive)
    save(folder/'model_request_hashes.json',model_requests)
    config=yaml.safe_load((F0_SOURCE/'src/egocentric_arm_planner/config/planner_c5_5_vbc_gcdf_regime.yaml').read_text())
    clock=[0];nodes=[h.limiter(root,clock,config) for root in (F0_SOURCE,WORKTREE)]
    decisions=0;pair_mismatches=0;historical_mismatches=0;timing=[];commands=[];current=np.zeros(7)
    topic_counts={};trajectory=[]
    topics=['/clock','/care_arm/joint_states','/care_arm/arm_group_velocity_controller/command',
        '/care_arm/arm_group_velocity_controller/command_stamped','/care_planner/execution/tracker_velocity_desired',
        '/care_planner/optimized_trajectory','/care_planner/committed_trajectory']
    gate=ct.CDLL(str(ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/b3_probe.so'))
    d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');gate.b3_signoff_off_replay.argtypes=[d,ct.c_int]
    for flag in SWITCHES:os.environ[flag]='false'
    os.environ['CARE_COMMAND_AUDIT_LOG']='false'
    with rosbag.Bag(str(bag)) as recording:
        all_topics=recording.get_type_and_topic_info().topics
        with (folder/'limiter_outputs.jsonl').open('w') as outputs:
            for topic,msg,receipt in recording.read_messages(topics=topics):
                topic_counts[topic]=topic_counts.get(topic,0)+1;clock[0]=receipt.to_nsec()
                if topic=='/care_arm/joint_states':
                    m=h.message(name=msg.name,position=msg.position,header=h.message(stamp=h.Stamp(msg.header.stamp.to_nsec())))
                    for node in nodes:node._position_cb(m)
                elif topic=='/care_planner/execution/tracker_velocity_desired':
                    for node in nodes:node._desired_cb(h.message(data=list(msg.data)))
                elif topic=='/care_arm/arm_group_velocity_controller/command_stamped':
                    clock[0]=msg.header.stamp.to_nsec();durations=[]
                    for node in nodes:
                        began=time.perf_counter_ns();node._timer_tick(None);durations.append(time.perf_counter_ns()-began)
                    a,b=nodes
                    equal=(a.pub.value.data==b.pub.value.data and a.summary_pub.value.data==b.summary_pub.value.data)
                    decisions+=1;pair_mismatches+=int(not equal)
                    historical_mismatches+=int(a.pub.value.data!=list(msg.velocity))
                    timing.append(durations)
                    outputs.write(json.dumps(dict(stamp_ns=clock[0],baseline=a.pub.value.data,candidate=b.pub.value.data,equal=equal),separators=(',',':'))+'\n')
                elif topic=='/care_arm/arm_group_velocity_controller/command':current=np.asarray(msg.data,dtype=np.float64)
                elif topic=='/clock':commands.append(current.copy())
                else:
                    knots=np.ascontiguousarray([[*p.positions,*p.velocities,*p.accelerations,p.time_from_start.to_nsec()] for p in msg.points],float)
                    mismatch=int(gate.b3_signoff_off_replay(knots,len(knots)))
                    trajectory.append(dict(topic=topic,stamp_ns=msg.header.stamp.to_nsec(),knots=len(knots),mismatch=mismatch))
        present=set(all_topics)
        missing_control_topics=[t for t in ['/care_planner/execution_gcdf/hard_hold',
             '/care_planner/execution/predicted_vbc_verification_hold','/care_planner/execution/vbc_stop_request'] if t not in present]
    binary=folder/'stock_command_inputs.bin';np.asarray(commands,dtype='<f8').tofile(binary)
    np.save(folder/'limiter_cycle_times_ns.npy',np.asarray(timing,dtype=np.uint64))
    modes={};stock=TMP/'stock_virtual_probe'
    for mode in ('stock_reference','a_off','b_logging'):
        target=folder/mode;target.mkdir(exist_ok=True)
        env=dict(os.environ,CARE_STOP_OUTPUT_LATCH='false',CARE_COMMAND_AUDIT_LOG='true' if mode=='b_logging' else 'false',
            CARE_COMMAND_AUDIT_DIR=str(target),LD_LIBRARY_PATH='/opt/ros/noetic/lib:'+os.environ.get('LD_LIBRARY_PATH',''))
        if mode!='stock_reference':env['LD_PRELOAD']=str(TMP/'libstock_output_gate.so')
        else:env.pop('LD_PRELOAD',None)
        p=subprocess.run([str(stock),str(binary),str(target/'cycle_times_ns.bin')],env=env,capture_output=True,text=True)
        if p.returncode:raise RuntimeError(p.stderr+p.stdout)
        modes[mode]=json.loads(p.stdout);save(target/'result.json',modes[mode])
    a=np.fromfile(folder/'a_off/cycle_times_ns.bin',dtype='<u8').astype(float)
    b=np.fromfile(folder/'b_logging/cycle_times_ns.bin',dtype='<u8').astype(float)
    extra=b[100:]-a[100:]
    result=dict(tag=tag,source_archive_sha256=sha(archive),input_bag_sha256=bag_sha,
        native_inventory=inventory,wire_events=topic_counts,limiter_pair_decisions=decisions,
        limiter_pair_mismatches=pair_mismatches,limiter_mismatches_against_historical_output=historical_mismatches,
        historical_limitation='Bag recorder receipt times do not encode the limiter callback schedule. Pair replay uses identical reconstructed callback order; disagreement with historical outputs is disclosed.',
        signoff_identity_hooks=len(trajectory),signoff_identity_hook_mismatches=sum(r['mismatch'] for r in trajectory),
        stock_virtual_replay=modes,stock_logging_extra_ns=dict(p50=float(np.percentile(extra,50)),p99=float(np.percentile(extra,99))),
        missing_hold_input_topics=missing_control_topics,
        missing_decision_replays=['complete signoff/verifier decision','complete continuity commit decision',
             'full model input payloads','full local-planner/MPC decision','full tracker state-machine decision'],
        qualified=False,scope='Actual stock library virtual method and production limiter method bodies, not a complete end-to-end replay')
    save(folder/'trajectory_identity_hooks.json',trajectory);save(folder/'assessment.json',result)
    bag.unlink() # Verified immutable ZIP remains the original source.
    print(tag,'limiter',decisions,'mismatch',pair_mismatches,'stock',len(commands),'missing full boundaries',flush=True)
    return result

def run():
    h=helper();rows=[]
    for tag in WINDOWS+['c629exg014e'+str(i) for i in (1,2,3)]:
        archive=OLD/'windows'/tag/'native_original.zip' if tag in WINDOWS else STUDY/'612_round19/retained'/tag/'native_original.zip'
        rows.append(replay(tag,archive,h))
    save(OUT/'replay/summary.json',dict(rows=rows,qualified=False))
    save(OUT/'qualification/RP.json',dict(qualified=False,reason='Required full decision boundaries are absent; partial equality does not certify full replay.'))

if __name__=='__main__':run()
