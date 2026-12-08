"""External F0L supervisor: measured geometry/contact and emitter evidence.

No braking table/model, search oracle, planner input or native timer is changed.
All STOP markers are exclusive-created and retained.
"""
import ctypes as ct
import json
import os
from pathlib import Path
import threading
import time
import numpy as np
import rospy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool,String

WIRE=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
COMMAND=np.dtype([('seq','<u8'),('begin','<u8'),('end','<u8'),('sim','<u8'),('stage','<u8'),('kind','<u8'),('owner','<u8'),('pid','<u8'),('v','<f8',7)])

def clock_race_retry(previous_clock,latest_clock,checked,available_bytes,already_retried):
    # A callback can deliver a newer /clock while files/commands are read.
    # Re-enter once without sleeping only if unread physical evidence exists.
    # The next iteration still evaluates every frame and the same 200ms cap.
    return (not already_retried and latest_clock-previous_clock>80_000_000
        and latest_clock-checked>200_000_000 and available_bytes>=WIRE.itemsize)

def run():
    folder=Path(os.environ['CARE_ROUND25_WINDOW_DIR']);marker=Path(os.environ['CARE_GLOBAL_STOP_FILE'])
    enrollment=json.loads((folder/'monitor_arm.json').read_text())
    arm=enrollment['ros_ns'];grids=[];mutex=threading.Lock()
    diagnostic=folder/'diagnostic_abort.json'
    rospy.init_node('round25_external_supervisor',disable_signals=True)
    hold=rospy.Publisher('/care_planner/execution_gcdf/hard_hold',Bool,queue_size=1,latch=True)
    ready=rospy.Publisher('/care_planner/execution/round25_supervisor',String,queue_size=10,latch=True)
    def grid(m):
        f={v.name:v for v in m.fields};field=f['state']
        if (m.height,m.width,field.count)!=(38,38,23):raise RuntimeError('Wrong measured map geometry')
        state=np.ndarray((38,38,23),np.uint8,buffer=m.data,offset=field.offset,strides=(m.row_step,m.point_step,1)).copy().reshape(-1)
        with mutex:
            grids.append((m.header.stamp.to_nsec(),state));grids.sort(key=lambda r:r[0]);grids[:]=grids[-400:]
    if enrollment.get('grid_file'):
        seed=PointCloud2();seed.deserialize(Path(enrollment['grid_file']).read_bytes())
        if seed.header.stamp.to_nsec()>arm:raise RuntimeError('Parent map seed is from the future')
        grid(seed)
    sub=rospy.Subscriber('/care_planner/diagnostics/tracking_evidence',PointCloud2,grid,queue_size=100)
    mask=json.loads(Path(os.environ['CARE_FIXED_MASK_FILE']).read_text())['voxels']
    ids=np.array([np.ravel_multi_index(v['index'],(38,38,23)) for v in mask],np.int32)
    if len(set(ids))!=22:raise RuntimeError('Fixed mask is not22 cells')
    lib=ct.CDLL(os.environ['CARE_GEOMETRY_LIBRARY']);lib.wg_error.restype=ct.c_char_p
    a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.wg_init.argtypes=[ct.c_char_p];lib.wg_batch.argtypes=[a,ct.c_int,b,i,ct.c_int,a,i,i]
    if lib.wg_init(os.environ['CARE_GEOMETRY_URDF'].encode()):raise RuntimeError(lib.wg_error().decode())
    offset=0;physical_enrolled=False;command_offsets={};negative=None;checked=arm;minimum=float('inf');count=0;emissions=0
    last_report=0.;started=time.monotonic();is_ready=False;recent_commands=[];clock_retry=False
    recovery_enabled=os.environ.get('CARE_TB2_LOCAL_RECOVERY')=='true'
    if not recovery_enabled:
        from vector_command_history import CommandHistory
        vector_history=CommandHistory(COMMAND)
    recovery_negatives=[];recovery_owner_cache={};recovery_signature=None;recoveries=[]
    if recovery_enabled:
        from tb2_recovery_proof import completed,inspect,EvidenceError
    def stop(reason,event,**extra):
        now=rospy.Time.now().to_nsec()
        row=dict(reason=reason,event_sim_ns=int(event),detected_sim_ns=now,latency_sim_s=(now-int(event))*1e-9,**extra)
        destination=diagnostic if extra.get('diagnostic_abort',False) else marker
        try:
            with destination.open('x') as f:json.dump(row,f);f.flush();os.fsync(f.fileno())
        except FileExistsError:pass
        hold.publish(Bool(data=True))
    while not rospy.is_shutdown():
        loop_started=time.perf_counter_ns()
        now=rospy.Time.now().to_nsec()
        if marker.exists() or diagnostic.exists():hold.publish(Bool(data=True));time.sleep(.005);continue
        with mutex:maps=list(grids)
        if not maps:
            if time.monotonic()-started>10:stop('external_map_missing',now,diagnostic_abort=True)
            time.sleep(.005);continue
        path=folder/'physics.bin'
        if not physical_enrolled:
            n=path.stat().st_size//WIRE.itemsize
            if n:
                history=np.memmap(path,dtype=WIRE,mode='r',shape=(n,))
                # All earlier frames belong to locked, unarmed startup. Skip
                # them before geometry work, while retaining their raw bytes.
                offset=int(np.searchsorted(history['ns'],arm,'left'))*WIRE.itemsize
                del history;physical_enrolled=True
        with path.open('rb') as f:
            f.seek(offset);raw=f.read(WIRE.itemsize*512)
        complete=len(raw)//WIRE.itemsize;phy=np.frombuffer(raw[:complete*WIRE.itemsize],WIRE)
        # Never evaluate a future physics frame with an older current clock.
        now=rospy.Time.now().to_nsec();processing_clock=now
        usable=int(np.searchsorted(phy['ns'],now,'right'));phy=phy[:usable];offset+=usable*WIRE.itemsize
        active=phy[phy['ns']>=arm]
        if len(active):
            if np.any(active['contacts']):stop('contact',active['ns'][np.flatnonzero(active['contacts'])[0]])
            sample_ns=np.repeat(active['ns'],2);sample_ns[::2]-=1_000_000
            q=np.ascontiguousarray(active['states'].reshape(-1,14)[:,:7]);eligible=sample_ns>=arm
            sample_ns=sample_ns[eligible];q=np.ascontiguousarray(q[eligible])
            stamps=np.array([m[0] for m in maps]);which=np.searchsorted(stamps,sample_ns,'right')-1
            if np.any(which<0):stop('measured_map_missing_before_physics',int(sample_ns[np.flatnonzero(which<0)[0]]),diagnostic_abort=True)
            else:
                for index in np.unique(which):
                    chosen=which==index;part_q=np.ascontiguousarray(q[chosen]);part_ns=sample_ns[chosen];n=len(part_q)
                    distances=np.empty(n);cells=np.empty(n,np.int32);links=np.empty(n,np.int32)
                    if lib.wg_batch(part_q,n,maps[index][1],ids,22,distances,cells,links):raise RuntimeError(lib.wg_error().decode())
                    count+=n;minimum=min(minimum,float(distances.min()))
                    if np.any(distances<.005):
                        k=int(np.argmin(distances));stop('d_min_below_h',int(part_ns[k]),distance_m=float(distances[k]),link=int(links[k]),cell=int(cells[k]))
                checked=int(active['ns'][-1])
        physical_finished=time.perf_counter_ns()
        commands=[]
        for file in sorted((folder/'command_audit').glob('commands_*.bin')):
            start=command_offsets.get(str(file),0)
            with file.open('rb') as f:f.seek(start);data=f.read()
            n=len(data)//COMMAND.itemsize;command_offsets[str(file)]=start+n*COMMAND.itemsize
            received=np.frombuffer(data[:n*COMMAND.itemsize],COMMAND)
            selected=received if recovery_enabled else received[received['sim']>=arm]
            commands.extend(selected.copy())
        emissions+=len(commands)
        if recovery_enabled:recent_commands.extend(commands)
        cutoff=time.monotonic_ns()-2_000_000_000
        if recovery_enabled:
            recovery_negatives.extend(r for r in commands if r['stage']==9 and r['kind']==4)
            # Newly read old publications must be checked once even if their
            # file arrived late; prune them only after the evidence check.
            recent_commands=[r for r in recent_commands if r['stage']!=9]
        else:
            negative,events=vector_history.update(commands,cutoff)
            for event in events:stop(event['reason'],event['event'],**event['extra'])
            recent_commands=[]
        recent_commands.sort(key=lambda r:int(r['begin']))
        if recovery_enabled:
            path=folder/'stop.latch.recoveries.jsonl'
            signature=(path.stat().st_size,path.stat().st_mtime_ns) if path.exists() else None
            try:
                if signature!=recovery_signature:
                    recoveries=completed(folder,os.environ['CARE_TB2_M_SHA256']);recovery_signature=signature
                proof=inspect(recovery_negatives+recent_commands,recoveries,folder,output_window=(arm,now),owner_cache=recovery_owner_cache)
                if proof['violations']:
                    violation=proof['violations'][0]
                    stop('original_output_after_predicted_h',violation['sim'],evidence=violation)
                elif proof['unresolved']:
                    stop('forwarded_source_unresolved_after_negative',now,diagnostic_abort=True,evidence=proof['unresolved'][0])
                negative=proof['active_negative']
            except (EvidenceError,OSError,ValueError,KeyError,TypeError) as exc:
                stop('local_recovery_evidence_invalid',now,diagnostic_abort=True,error=str(exc))
            recent_commands=[r for r in recent_commands if r['end']>=cutoff]
        for row in ([] if recovery_enabled else recent_commands):
            if row['stage']==9 and row['kind']==4:
                if negative is None:negative=dict(mono=int(row['begin']),sim=int(row['sim']))
            elif negative is not None and row['end']>=negative['mono']:
                if row['stage']==2 and row['kind']==1:
                    stop('original_output_after_predicted_h',negative['sim'],stage=2,output_begin_mono_ns=int(row['begin']),decision_mono_ns=negative['mono'])
                elif row['stage'] in (3,4,6,7) and row['kind']==8 and np.any(row['v']):
                    # Unknown forwarded provenance cannot prove safe origin.
                    # Abort conservatively, without claiming a demonstrated
                    # nominal violation if the input could be a brake ramp.
                    stop('forwarded_source_unresolved_after_negative',negative['sim'],stage=int(row['stage']),diagnostic_abort=True)
        # Geometry and file processing may advance /clock substantially. Use
        # a fresh clock sample for readiness/deadline decisions, not the one
        # captured before that work.
        commands_finished=time.perf_counter_ns()
        now=rospy.Time.now().to_nsec()
        announce_ready=False
        # Readiness means caught up with BOTH streams and successful geometry,
        # never merely "a first map arrived". The parent has no task authority
        # until this condition is published.
        if not is_ready and count and 0<=now-checked<=80_000_000 and not marker.exists() and not diagnostic.exists():
            is_ready=True;announce_ready=True
        if is_ready and clock_race_retry(processing_clock,now,checked,path.stat().st_size-offset,clock_retry):
            with (folder/'supervisor_clock_resamples.jsonl').open('a')as f:
                f.write(json.dumps(dict(previous_clock_ns=processing_clock,latest_clock_ns=now,checked_ns=checked,
                    wall_ns=time.time_ns(),unread_physical_bytes=path.stat().st_size-offset))+'\n')
            clock_retry=True
            continue
        clock_retry=False
        if is_ready and now-checked>200_000_000:stop('external_physics_backlog_over200ms',checked,diagnostic_abort=True,
            physical_processing_wall_ms=(physical_finished-loop_started)/1e6,
            command_processing_wall_ms=(commands_finished-physical_finished)/1e6)
        elif not is_ready and time.monotonic()-started>15:stop('external_startup_catchup_timeout',checked,diagnostic_abort=True)
        if announce_ready or time.monotonic()-last_report>.05:
            report=dict(checked_physics_ns=checked,simulation_ns=now,backlog_sim_s=(now-checked)*1e-9,
                ready=is_ready,checked_material_poses=count,d_min_m=None if not np.isfinite(minimum) else minimum,command_records=emissions,negative=negative,mask_cells=22,
                physical_processing_wall_ms=(physical_finished-loop_started)/1e6,command_processing_wall_ms=(commands_finished-physical_finished)/1e6)
            p=folder/'supervisor_live.json';t=p.with_suffix('.tmp')
            with t.open('w') as f:
                json.dump(report,f);f.flush();os.fsync(f.fileno())
            os.replace(t,p)
            with (folder/'supervisor_heartbeat.jsonl').open('a') as f:f.write(json.dumps(report)+'\n')
            # The receiver reads this file immediately when readiness arrives.
            # Publishing first races with the previous/missing status file.
            if announce_ready:
                ready.publish(String(data='ready=1 mask=22 external=1 braking_model=none status_file='+str(p)))
            last_report=time.monotonic()
        time.sleep(.002)

if __name__=='__main__':run()
