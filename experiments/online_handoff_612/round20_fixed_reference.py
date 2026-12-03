"""Diagnostic fixed reference producer. Admission, audits and tracker retain authority."""
import os,json,re,threading
from pathlib import Path
import numpy as np

class Reference:
    def __init__(self,file):
        with np.load(file) as z:
            self.t=z['t'];self.q=z['q'];self.v=z['dq']
        self.end=float(self.t[-1]);self.acc=np.diff(self.v,axis=0)/np.diff(self.t)[:,None]
        if np.max(abs(self.acc))>.5+1e-8:raise ValueError('Reference acceleration limit')
        if np.max(abs(np.diff(self.q,axis=0)-.5*(self.v[:-1]+self.v[1:])*np.diff(self.t)[:,None]))>1e-9:raise ValueError('Reference native interpolation mismatch')
    def at(self,s):
        s=np.clip(np.asarray(s),0,self.end);i=np.clip(np.searchsorted(self.t,s,'right')-1,0,len(self.t)-2);d=s-self.t[i]
        return self.q[i]+self.v[i]*d[...,None]+.5*self.acc[i]*d[...,None]**2,self.v[i]+self.acc[i]*d[...,None]
    def nearest(self,q,lo,hi):
        use=np.flatnonzero((self.t>=max(0,lo-.015))&(self.t<=min(hi,self.end)))
        if not len(use):return lo
        j=use[np.argmin(np.sum((self.q[use]-q)**2,axis=1))]
        return max(lo,float(self.t[j]))
    def segment(self,start,ramp=False,ramp_age=0.):
        # Ramps after a real stop only slow the fixed time law. This .08rad/s²
        # reserve plus the existing .5/1.1² bound stays below .5rad/s².
        D=max(1.,float(abs(self.v).max())/.08) if ramp else 0.
        tt=np.linspace(0,.5,26)
        integral=lambda x:np.where(x<D,x*x/(2*D),x-.5*D) if D else x
        phase=start+(integral(ramp_age+tt)-integral(ramp_age) if ramp else tt)
        phase=np.minimum(phase,self.end)
        q,v=self.at(phase)
        if ramp:v=v*np.clip((ramp_age+tt)/D,0.,1.)[:,None]
        # Native-compatible trapezoid integration; no inverse differentiation.
        q=np.vstack([q[0],q[0]+np.cumsum(.5*(v[:-1]+v[1:])*np.diff(tt)[:,None],axis=0)])
        if abs(np.diff(v,axis=0)/.02).max()>.5+1e-8:raise ValueError('Segment acceleration exceeds .5')
        return tt,q,v,float(phase[-1])

def fields(text):return dict(re.findall(r'([A-Za-z_][\w]*)=([^\s]+)',text))

def main():
    if os.environ.get('CARE_FIXED_REFERENCE_REPLAY')!='true':return
    if os.environ.get('CARE_DIAGNOSTIC_RUN')!='true':raise RuntimeError('Fixed reference is diagnostic only')
    import ctypes,signal
    ctypes.CDLL(None).prctl(1,signal.SIGTERM)  # Die with the owning benchmark watcher.
    import rospy
    from std_msgs.msg import String
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
    from egocentric_arm_planner.msg import CandidateTransfer
    rospy.init_node('round20_fixed_reference',anonymous=False)
    retime=os.environ.get('CARE_REPLAY_AUDIT_RETIME')=='true'
    factors=(1.,.8,.6,.4,.3,.2,.1,.05) if retime else (1.,)
    ref=Reference(os.environ['CARE_FIXED_REFERENCE_FILE']);log=Path(os.environ['CARE_FIXED_REFERENCE_LOG']);log.parent.mkdir(parents=True,exist_ok=True)
    lock=threading.RLock();state=dict(armed=False,q=None,names=None,phase=0.,upper=0.,pending=None,last_sent=-1.,last_commit=-1.,tracker={},stopped=False,complete=False,ready=False,ramp_epoch=None,factor_index=0)
    def emit(kind,**data):
        with log.open('a') as f:f.write(json.dumps(dict(event=kind,ros_ns=rospy.Time.now().to_nsec(),**data),separators=(',',':'))+'\n')
    def arm(msg):
        with lock:
            if not state['armed']:state['armed']=True;emit('armed',token=msg.data)
    def joint(msg):
        names=['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3']
        try:q=np.array([msg.position[msg.name.index(j)] for j in names])
        except (ValueError,IndexError):return
        with lock:state.update(q=q,names=names)
    def tracker(msg):
        f=fields(msg.data)
        with lock:
            state['tracker']=f
            if f.get('execution_state')=='STOPPING':state.update(stopped=True,ramp_epoch=None)
            if state['q'] is not None and state['upper']>state['phase']:
                state['phase']=ref.nearest(state['q'],state['phase'],state['upper'])
    def outcome(msg):
        f=fields(msg.data)
        with lock:
            p=state['pending']
            if p is None:return
            if str(p['stamp']) not in (f.get('raw_stamp_ns'),f.get('raw_candidate_stamp_ns')):return
            emit('audit_result',reference_start=p['start'],reference_end=p['end'],coefficient=p.get('coefficient',1.),fields=f)
            if f.get('committed') in ('1','true'):
                state['upper']=p['end'];state['last_commit']=rospy.Time.now().to_sec();state['stopped']=False
                if p['new_ramp']:state['ramp_epoch']=state['last_commit']
                state['factor_index']=0
            elif retime:
                # Freshness failures cannot prove this speed unsafe. Retry that
                # coefficient; geometric veto advances through the whole ordered
                # scale list. Every offer still receives original continuity,
                # GCDF, VBC, final binding and the native monitor.
                reason=f.get('failure_kind','none')
                if 'state_evidence' not in reason and 'stamp' not in reason and f.get('safety_gate')!='state_evidence':
                    state['factor_index']=(state['factor_index']+1)%len(factors)
            state['pending']=None
    rospy.Subscriber('/care_planner/benchmark/arm',String,arm,queue_size=1)
    rospy.Subscriber('/care_arm/joint_states',JointState,joint,queue_size=1)
    rospy.Subscriber('/care_planner/execution/tracker_summary',String,tracker,queue_size=1)
    rospy.Subscriber('/care_planner/verification_outcome',String,outcome,queue_size=30)
    pub=rospy.Publisher('/care_planner/local_planner/candidate_trajectory/planned',CandidateTransfer,queue_size=1)
    ready_pub=rospy.Publisher('/care_planner/diagnostics/fixed_reference_ready',String,queue_size=1,latch=True)
    def tick(event):
        with lock:
            if not state['ready'] and state['q'] is not None and pub.get_num_connections()>0:
                error=float(abs(state['q']-ref.q[0]).max())
                if error>.01:raise RuntimeError('Fixed-reference start differs from measured start')
                state['ready']=True;ready_pub.publish(String(data='XR_READY measured_joint_state_and_bound_receiver=1'));emit('ready',start_error_inf=error)
            now=rospy.Time.now().to_sec()
            if not state['armed'] or state['q'] is None or state['complete']:return
            p=state['pending']
            if p is not None:
                if now-p['sent']>2.:emit('admission_no_terminal',raw_stamp=p['stamp']);state['pending']=None
                else:return
            f=state['tracker'];mode=f.get('execution_state','HOLD')
            if mode=='STOPPING':return
            if now-state['last_sent']<.1:return
            if state['last_commit']>0 and mode=='EXECUTING' and float(f.get('phase_s','0'))<.20:return
            start=state['phase']
            if start>=ref.end-.02:
                state['complete']=True;emit('reference_complete',phase=start);return
            ramp=state['stopped'] or (state['last_commit']>0 and mode in ('HOLD','STOPPED_HOLD','STOPPED'))
            age=max(0.,now-state['ramp_epoch']) if state['ramp_epoch'] is not None else 0.
            tt,q,v,end=ref.segment(start,ramp=ramp or state['ramp_epoch'] is not None,ramp_age=age)
            factor=factors[state['factor_index']]
            msg=CandidateTransfer();msg.action='planned';traj=JointTrajectory();traj.header.stamp=rospy.Time.now();traj.joint_names=state['names']
            for t,qq,vv in zip(tt,q,v):
                point=JointTrajectoryPoint();point.positions=qq.tolist();point.velocities=(vv*factor).tolist();point.time_from_start=rospy.Duration.from_sec(float(t)/factor);traj.points.append(point)
            msg.trajectory=traj;msg.planned_prefix_context=''
            stamp=traj.header.stamp.to_nsec();state.update(last_sent=now,pending=dict(stamp=stamp,sent=now,start=start,end=end,new_ramp=ramp and state['ramp_epoch'] is None,coefficient=factor))
            emit('reference_offer',raw_stamp=stamp,start=start,end=end,from_rest=ramp,start_error_inf=float(abs(q[0]-state['q']).max()),duration_s=.5/factor,coefficient=factor)
            if retime:emit('retime_candidate',raw_stamp=stamp,coefficient=factor,t=(tt/factor).tolist(),q=q.tolist(),dq=(v*factor).tolist(),authority='Native continuity then complete production audit; no command or monitoring authority')
            pub.publish(msg)
    rospy.Timer(rospy.Duration(.02),tick)
    emit('retime_switch',CARE_REPLAY_AUDIT_RETIME=retime,coefficients=list(factors),native_timers_suppressed=False)
    emit('producer_ready',reference_file=os.environ['CARE_FIXED_REFERENCE_FILE'],duration_s=ref.end,
        authority='Existing single-flight bound transport -> GCDF -> exact VBC -> consistency -> committed tracker; original execution audit/monitor unchanged')
    rospy.spin()

if __name__=='__main__':main()
