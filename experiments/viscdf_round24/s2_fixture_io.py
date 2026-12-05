"""Actual measured-origin inputs and independent bench stimulus utilities."""
import ctypes as ct,json,sys,time
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

class Predictor:
    def __init__(self):
        from tb2_forecast import Forecast
        from tb1_motion import Motion
        self.native=Forecast('M','tb2_online');self.motion=Motion()
        a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')
        self.native.library.tb2_monitor_velocity_bound.argtypes=[a,i,a,ct.c_int,ct.c_int64,a,a]
        if sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp')!=json.loads((OUT/'TB2/e_M.json').read_text())['implementation_sha256']:raise RuntimeError('Canonical prediction changed')
    def predict(self,state,decision,history,extra=None):
        state=np.asarray(state,float);history=np.asarray(history,float);times=np.ascontiguousarray(history[:,0],np.int64);commands=np.ascontiguousarray(history[:,1:],float)
        out=np.empty(22);extra=np.zeros(7)if extra is None else np.ascontiguousarray(extra,float)
        if self.native.library.tb2_monitor_velocity_bound(np.ascontiguousarray(state[8:15]),times,commands,len(times),int(decision),extra,out):self.native.failure()
        if int(out[21]):raise RuntimeError('Independent fixture uses an unsupported M error bin')
        path=self.motion.predict(state[1:8],state[8:15],int(state[0]),int(decision),times,commands,latency_ns=21_000_000)
        return dict(path=path,required_m=.005+out[14:21],velocity_upper=out[:7],material_speed_upper_mps=out[7:14])

def actual_input(bench,trial):
    import rospy
    from shared_stop_latch import SharedStopLatch
    latch=SharedStopLatch(str(bench.active),force=True)
    try:
        with latch.guard()as stop:
            now=rospy.Time.now().to_nsec()
            if stop.latched:raise RuntimeError('Actual M guard already stopped before stimulus')
            with bench.samples.lock:state=list(bench.samples.latest['joint'])
            source=trial/'audit/issued_history.json';record=json.loads(source.read_text())
            if record['e_M_sha256']!=sha(OUT/'TB2/e_M.json'):raise RuntimeError('Actual history role mismatch')
            history=np.asarray(record['commands'],float);history=history[history[:,0]<=now]
            if not len(history)or history[0,0]>state[0]or not 0<=now-state[0]<=50_000_000:raise RuntimeError('Actual source/history age not qualified')
            return state,now,history
    finally:latch.close()

def publish_fixture(bench,trial,fixture,source='S2_native_qualified_fixture'):
    from s3_production import make_message
    from shared_stop_latch import SharedStopLatch
    import tb2_epoch,rospy
    m=make_message(fixture);owner=m.header.stamp.to_nsec();latch=SharedStopLatch(str(bench.active),force=True)
    try:
        deadline=time.monotonic()+10;bench.last_fixture_setup_recovery=False
        while True:
            sent=False
            with latch.guard()as stop:
                now=rospy.Time.now().to_nsec();m.header.stamp=rospy.Time(now//1_000_000_000,now%1_000_000_000);owner=now
                if stop.latched:
                    ready=json.loads((trial/'audit/local_rest_ready.json').read_text())
                    # A test fixture starts only with a newly produced rest
                    # certificate. Retain older failed setup episodes; do not
                    # extend a production lease or change recovery semantics.
                    if 0<=now-int(ready['decision_ns'])<=1_000_000:
                        sent=tb2_epoch.recover(stop,owner,owner,now,ready)
                        bench.last_fixture_setup_recovery=sent
                else:sent=True
                if sent:
                    bench.committed.publish(m);tb2_epoch.authorize_published(m,source,owner)
            if sent:break
            if time.monotonic()>deadline:raise RuntimeError('No fresh measured-rest certificate for S2 fixture setup')
            time.sleep(.0005)
    finally:latch.close()
    bench.samples.wait(lambda:int(bench.samples.tracker.get('execution_stamp_ns','0'))==owner and bench.samples.tracker.get('execution_state')=='EXECUTING',15,'Actual S2 fixture executing')
    return owner

def settle(bench,owner,cleanup=False):
    import rospy
    from shared_stop_latch import SharedStopLatch
    import command_audit
    latch=SharedStopLatch(str(bench.active),force=True)
    try:
        with latch.guard()as stop:
            if cleanup and not stop.latched:
                began=command_audit.begin();now=rospy.Time.now().to_nsec();stop.trip_if_below(float('nan'),.005,now,owner);command_audit.record(began,now,9,4,owner,[0.]*7)
        if cleanup:bench.negative.publish('S2_bench_cleanup=1 execution_stamp_ns='+str(owner))
        bench.samples.wait(lambda:max(abs(np.asarray(bench.samples.latest['joint'][8:15])))<.0005,20,'S2 actual stock rest')
        until=rospy.Time.now().to_nsec()+150_000_000;bench.samples.wait(lambda:rospy.Time.now().to_nsec()>=until,15,'S2 actual rest dwell')
        with latch.guard()as stop:return list(stop.words)
    finally:latch.close()

def measured_cleanup(bench,trial,owner,model):
    """Capture and trip at the same output-mutex decision, never a later join."""
    import rospy,command_audit
    from shared_stop_latch import SharedStopLatch
    latch=SharedStopLatch(str(bench.active),force=True);record=None;prediction=None
    try:
        with latch.guard()as stop:
            if not stop.latched:
                now=rospy.Time.now().to_nsec()
                with bench.samples.lock:state=list(bench.samples.latest['joint'])
                issued=json.loads((trial/'audit/issued_history.json').read_text())
                history=np.asarray(issued['commands'],float);history=history[history[:,0]<=now]
                if issued['e_M_sha256']!=sha(OUT/'TB2/e_M.json'):raise RuntimeError('Cleanup actual role mismatch')
                # Compute the fixture forecast after the stop; keeping this
                # mutex for an offline geometry operation would add latency.
                began=command_audit.begin();stop.trip_if_below(float('nan'),.005,now,owner);command_audit.record(began,now,9,4,owner,[0.]*7)
                record=dict(state=state,decision_ns=now,history=history.tolist())
        if record is not None:
            bench.negative.publish('S2_bench_cleanup=1 execution_stamp_ns='+str(owner))
            prediction=model.predict(record['state'],record['decision_ns'],np.asarray(record['history'],float))
            record['required_m']=prediction['required_m'].tolist()
    finally:latch.close()
    return record,prediction

def physical(bench,begin,end):
    from collect_validation import PHYSICS
    file=bench.folder/'physics.bin';n=file.stat().st_size//PHYSICS.itemsize
    data=np.memmap(file,dtype=PHYSICS,mode='r',shape=(n,));a=data[(data['ns']>=begin)&(data['ns']<=end)].copy()
    if not len(a)or np.any(np.diff(a['ns'])!=1_000_000):raise RuntimeError('S2 physical1ms gap')
    return a

def monitor_rows(trial):
    rows=[]
    for name in('inline_monitor.jsonl','monitor.jsonl'):
        p=trial/'audit'/name
        if not p.exists():continue
        for line in p.read_text().splitlines(keepends=True):
            if not line.endswith('\n'):continue
            row=json.loads(line);row['audit_source']=name;rows.append(row)
    return rows

def is_true(value):return value is True or value=='true'
