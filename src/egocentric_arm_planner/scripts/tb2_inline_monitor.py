"""Default-off TB2-M check in the limiter's output critical section.

The caller holds the shared output mutex throughout propose/check/latch/publish.
The proposed frame is held for the next10ms check interval plus measured11ms
stop propagation: canonical L21ms is unchanged. No later unexamined nominal
frame may pass; the output boundary must enforce the certificate's11ms hardware lease (brake begins by unchanged21ms).
This module is a candidate until the stock-chain S2/S3/S4 receipt is complete.
"""
import ctypes as ct
import io,json,os,threading,time,struct,bisect,hashlib
from collections import deque
from pathlib import Path
import numpy as np
import rospy
from sensor_msgs.msg import JointState,PointCloud2
import command_audit

def causal_suffix(history,cutoff):
    """Keep the last command at/before cutoff and every later command."""
    history=list(history)
    if not history:return history
    first=max(0,bisect.bisect_right([r[0]for r in history],int(cutoff))-1)
    return history[first:]

class InlineMonitor:
    def __init__(self,joint_names):
        requested=os.environ.get('CARE_BRAKE_AWARE_MONITOR')=='true'
        if requested and os.environ.get('CARE_TB2_INLINE_MONITOR')!='true':raise RuntimeError('TB2-M requires the inline output-chain monitor')
        self.enabled=requested
        if not self.enabled:return
        self.names=list(joint_names);self.lock=threading.Lock();self.states=deque(maxlen=200);self.maps=deque(maxlen=200);self.history=deque(maxlen=1000)
        self.library=ct.CDLL(os.environ['CARE_TB2_ONLINE_LIBRARY']);self.library.tb1_forecast_error.restype=ct.c_char_p
        self.library.tb1_forecast_init.argtypes=[ct.c_char_p]*6
        array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');integer=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');byte=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        self.library.tb2_measured_clearance.argtypes=[array,array,ct.c_int64,ct.c_int64,integer,array,ct.c_int,array,byte,ct.c_uint32,array]
        args=[os.environ[k] for k in ('CARE_TB2_M_PARAMETERS','CARE_TB2_M_SHA256','CARE_TB1_FK_URDF','CARE_TB1_PRIMITIVE_URDF','CARE_TB1_FIXED_MASK')]+['M']
        if self.library.tb1_forecast_init(*[v.encode() for v in args]):raise RuntimeError(self.library.tb1_forecast_error().decode())
        parameters=json.loads(Path(args[0]).read_text())
        self.lease_ns=int(parameters['latency_ns'])-int(parameters['limiter_period_ns'])
        if self.lease_ns!=11_000_000:raise RuntimeError('TB2 fixed21ms/10ms timing differs')
        self.input_audit=os.environ.get('CARE_TB2_INPUT_AUDIT_LOG')=='true'
        self.sha=args[1];self.audit=Path(os.environ['CARE_TB1_AUDIT_DIR']);self.audit.mkdir(parents=True,exist_ok=True)
        self.certificate=Path(os.environ['CARE_STOP_LATCH_FILE']+'.tb2_certificate.json');self.sequence=0
        self.subscribers=[rospy.Subscriber('/care_arm/joint_states',JointState,self.state,queue_size=100),rospy.Subscriber('/care_planner/diagnostics/tracking_evidence',PointCloud2,self.grid,queue_size=100)]

    def state(self,msg):
        try:
            order=[msg.name.index(j) for j in self.names];q=np.array([msg.position[i] for i in order]);dq=np.array([msg.velocity[i] for i in order])
            if not np.all(np.isfinite(q)) or not np.all(np.isfinite(dq)):raise ValueError('Nonfinite measured state')
            with self.lock:self.states.append((msg.header.stamp.to_nsec(),q,dq))
        except (ValueError,IndexError):return

    def grid(self,msg):
        # Preserve the entire original message, including stamp and revision.
        stream=io.BytesIO();msg.serialize(stream);wire=np.frombuffer(stream.getvalue(),np.uint8)
        with self.lock:self.maps.append((msg.header.stamp.to_nsec(),wire))

    @staticmethod
    def save(path,row):
        tmp=Path(str(path)+'.new')
        with tmp.open('w') as f:json.dump(row,f,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)

    def propose(self,stop,now,velocity):
        """Return safe and latch first on failure; never publish a negative here."""
        if not self.enabled:return True
        enrolled=Path(os.environ['CARE_TB1_ARM_FILE']).exists()
        # Until enrollment, an unavailable/unsafe forecast requests a zero
        # bootstrap hold rather than latching an uninitialized sensor stream.
        # The limiter withholds the proposed output; no motion is authorized.
        began=time.monotonic_ns();self.sequence+=1;prediction=None;why=None
        try:
            if stop is None:raise RuntimeError('TB2-M requires output latch')
            if stop.latched:return False
            with self.lock:
                states=[s for s in self.states if s[0]<=now];maps=[m for m in self.maps if m[0]<=now]
            if not states or not maps:raise RuntimeError('TB2-M measured state/map missing')
            stamp,q,dq=max(reversed(states),key=lambda r:r[0]);map_stamp,wire=max(reversed(maps),key=lambda r:r[0])
            if now-stamp>50_000_000 or now-map_stamp>100_000_000:raise RuntimeError('TB2-M stale measured state/map')
            history=causal_suffix(self.history,min(stamp,int(now)-21_000_000))
            pending=np.max(np.abs(np.asarray([v for _,v in causal_suffix(self.history,int(now)-21_000_000)]+[np.asarray(velocity,float)])),axis=0)
            if not history or history[0][0]>stamp:raise RuntimeError('TB2-M issued history does not cover measured state')
            if history[-1][0]==now:history[-1]=(now,np.asarray(velocity,float))
            else:history.append((now,np.asarray(velocity,float)))
            times=np.ascontiguousarray([r[0] for r in history],np.int64);commands=np.ascontiguousarray([r[1] for r in history],float);result=np.empty(3)
            code=self.library.tb2_measured_clearance(np.ascontiguousarray(q),np.ascontiguousarray(dq),stamp,now,times,commands,len(times),np.ascontiguousarray(pending,float),wire,len(wire),result)
            if code:raise RuntimeError(self.library.tb1_forecast_error().decode())
            prediction=float(result[0]);safe=np.isfinite(prediction) and prediction>=.005
            row=dict(sequence=self.sequence,source='limiter_inline',decision_ns=int(now),valid_until_ns=int(now+self.lease_ns),state_ns=int(stamp),map_stamp_ns=int(map_stamp),map_version=int(result[2]),e_M_sha256=self.sha,prediction_m=prediction,proposed_velocity=list(map(float,velocity)),safe=bool(safe),compute_us=(time.monotonic_ns()-began)/1000.,lookahead='proposed frame guarded before release; next10ms check + measured11ms propagation within unchanged L21ms')
            if self.input_audit:
                row['input']=dict(state_ns=int(stamp),q=q.tolist(),dq=dq.tolist(),pending_velocity_upper=pending.tolist(),commands=[[int(t),*map(float,v)]for t,v in history],map_message_sha256=hashlib.sha256(wire.tobytes()).hexdigest())
        except Exception as e:
            safe=False;why=str(e);row=dict(sequence=self.sequence,decision_ns=int(now),safe=False,e_M_sha256=self.sha,prediction_m=None,reason=why,compute_us=(time.monotonic_ns()-began)/1000.)
        if not safe and enrolled:
            if stop is None:raise RuntimeError('Cannot latch TB2 input/forecast failure')
            negative_began=command_audit.begin()
            stop.trip_if_below(float('nan') if prediction is None else prediction,.005,now,0)
            command_audit.record(negative_began,now,9,4,0,[0.]*7)
        # Binary certificate is consumed only under the same output mutex.
        epoch=0
        if os.environ.get('CARE_TB2_LOCAL_RECOVERY')=='true':
            import tb2_epoch
            epoch=tb2_epoch.epoch()[2]
        packet=struct.pack('<8Q7d',0x5442324345525431,1,self.sequence,int(now),int(now+self.lease_ns),epoch,int(bool(safe)),0,*map(float,velocity))
        from tb2_epoch import persist
        persist(Path(str(self.certificate)+'.bin'),packet)
        row['authority_enrolled']=bool(enrolled)
        self.save(self.certificate,row)
        with (self.audit/'inline_monitor.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        return bool(safe)

    def issued(self,now,velocity):
        if not self.enabled:return
        value=(int(now),np.asarray(velocity,float).copy())
        if self.history and self.history[-1][0]==now:self.history[-1]=value
        else:self.history.append(value)
        self.save(self.audit/'issued_history.json',dict(e_M_sha256=self.sha,commands=[[int(t),*map(float,v)] for t,v in causal_suffix(self.history,int(now)-100_000_000)]))

    def seed_zero(self,stamp,velocity):
        if not self.enabled:return
        if self.history or np.max(np.abs(velocity))>0.:raise RuntimeError('TB2 startup history must be attested zero')
        self.history.append((int(stamp),np.zeros(7)))
