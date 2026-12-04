"""Replay actual retained XG commit messages through both production methods."""
import copy
import hashlib
import io
import json
import os
import threading
import types
from common import F0_SOURCE,WORKTREE,OUT,SWITCHES,save
from switch_off import methods,Stamp,Publisher,message
from shared_stop_latch import SharedStopLatch,NOMINAL,SUPPRESSED


def make(root,clock):
    ns=dict(rospy=message(Time=message(now=lambda:Stamp(clock[0]))),copy=copy,String=message,NOMINAL=NOMINAL,SUPPRESSED=SUPPRESSED)
    cls=methods(root,'OptimizedTrajectoryContinuityNode',['_publish_committed','_publish_execution_audit','_state_guard'],ns,
        file='optimized_trajectory_continuity_node.py')
    n=cls();n._lock=threading.RLock();n._output_latch=SharedStopLatch();n._replacement_raw_floor_ns=0
    n._replacement_active_locked=lambda now:False;n._publish_summary_locked=lambda:None
    n.committed_pub=Publisher();n.execution_audit_pub=Publisher();n.execution_audit_identity_pub=Publisher()
    n.execution_audit_enabled=True;n._committed_publish_count=n._continuation_count=n._execution_audit_publish_count=0
    return n


def payload(msg):
    stream=io.BytesIO();msg.serialize(stream);return hashlib.sha256(stream.getvalue()).hexdigest()


def run():
    import rosbag
    for flag in SWITCHES:os.environ[flag]='false'
    rows=[];clock=[0]
    for repeat in (1,2,3):
        tag='c629exg014e'+str(repeat);nodes=[make(root,clock) for root in (F0_SOURCE,WORKTREE)]
        bag=OUT/'switch_off/inputs'/tag/'geometry_observations.bag'
        with rosbag.Bag(str(bag)) as stream:
            for topic,msg,t in stream.read_messages(topics=['/care_planner/committed_trajectory']):
                clock[0]=t.to_nsec()
                for node in nodes:node._publish_committed(msg,'retained_commit',0.)
                a,b=nodes
                equal=payload(a.committed_pub.value)==payload(b.committed_pub.value) and payload(a.execution_audit_pub.value)==payload(b.execution_audit_pub.value)
                equal=equal and a.execution_audit_identity_pub.value.data==b.execution_audit_identity_pub.value.data
                if not equal:raise RuntimeError('Continuity OFF commit or audit payload changed')
                rows.append(dict(tag=tag,execution_stamp_ns=msg.header.stamp.to_nsec(),equal=True,payload_sha256=payload(a.committed_pub.value),
                    execution_audit_identity=a.execution_audit_identity_pub.value.data))
    save(OUT/'switch_off/continuity.json',dict(passed=True,commits=len(rows),mismatches=0,rows=rows,
        scope='Production final commit/audit publication bodies on every retained XG commit; upstream acceptance logic is unchanged'))
    print('Continuity OFF commits',len(rows),'mismatches0',flush=True)


if __name__=='__main__':run()
