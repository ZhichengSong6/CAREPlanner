"""EtP decision ownership using existing F0 transitions, never a safety hold.

All original execution-audit, hold, freshness, and timer methods are inherited.
Only observation/task scheduling may follow a fresh EtP phase request. An
execution safety transition always wins. No acquisition/FREE event is forged.
"""
import json,os


def manager_class(original):
    if os.environ.get('CARE_ETP_BASELINE','false')!='true':
        raise RuntimeError('EtP adapter is default off')
    import rospy
    from std_msgs.msg import String

    class EtPRegime(original):
        def __init__(self):
            self._etp_phase=None;self._etp_stamp=None;self._etp_sequence=0
            super().__init__()
            self._etp_reply=rospy.Publisher('/care_planner/etp/phase_reply',String,queue_size=4)
            self._etp_sub=rospy.Subscriber('/care_planner/etp/phase_request',String,self._etp_request,queue_size=4)

        def _etp_request(self,message):
            try:
                r=json.loads(message.data);sequence=r['sequence'];phase=r['phase'];stamp=int(r['stamp_ns'])
                if type(sequence)is not int or sequence<1 or phase not in('goal','exploration'):return
                now=rospy.Time.now()
                # Reuse the original manager freshness bound; there is no new
                # EtP grace period and no stale request can change a mode.
                if not 0<=(now.to_nsec()-stamp)*1e-9<=self.input_timeout:return
                with self._lock:
                    if sequence<self._etp_sequence:return
                    if sequence==self._etp_sequence and self._etp_phase is not None and phase!=self._etp_phase:return
                    unsafe=bool(self.execution_last_unsafe or
                        (self.vbc_unsafe_execution_stamp_ns>0 and
                         self.vbc_unsafe_execution_stamp_ns==self.tracker_execution_stamp_ns))
                    permitted=bool(self.execution_ready and not(phase=='goal'and unsafe))
                    if permitted:
                        self._etp_phase=phase;self._etp_stamp=now;self._etp_sequence=sequence
                        original._transition_locked(self,self.NORMAL if phase=='goal'else self.REPAIR,
                            'etp_task_or_exploration_decision',now)
                    reply=dict(sequence=sequence,phase=phase,accepted=permitted,
                        execution_unsafe=unsafe,state=self.state,stamp_ns=now.to_nsec(),
                        hold_or_audit_override=False)
                self._etp_reply.publish(String(data=json.dumps(reply)))
            except (KeyError,TypeError,ValueError):return

        def _transition_locked(self,new_state,reason,now):
            phase=getattr(self,'_etp_phase',None);stamp=getattr(self,'_etp_stamp',None)
            # Execution faults are never suppressed, even by a fresh decision.
            if str(reason).startswith('execution_'):
                self._etp_phase=None
                return original._transition_locked(self,new_state,reason,now)
            desired=self.NORMAL if phase=='goal'else self.REPAIR
            if (phase is not None and stamp is not None and
                    self._fresh(stamp,now,self.input_timeout)and new_state!=desired):
                self._etp_decision_deferred=getattr(self,'_etp_decision_deferred',0)+1
                return
            return original._transition_locked(self,new_state,reason,now)
    return EtPRegime
