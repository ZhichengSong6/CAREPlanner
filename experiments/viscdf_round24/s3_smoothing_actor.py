"""Trace actual frozen rebase/publish code in a full production node instance.

Upstream data are explicitly bench fixtures. No production method is replaced,
and no native timer is stopped. A line-trace scheduling barrier makes the stop
race occur inside measured-origin smoothing, rather than at a request proxy.
"""
import copy,hashlib,importlib.util,json,os,sys,threading,time
from pathlib import Path
import rospy
from trajectory_msgs.msg import JointTrajectory

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,row):
    p=Path(p);temporary=Path(str(p)+'.new')
    with temporary.open('w')as f:json.dump(row,f,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(temporary,p)

def main():
    final=json.loads(Path(os.environ['CARE_TB2_FINAL_BUILD']).read_text());record=final['runtime_scripts']['src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py'];source=Path(record['file'])
    if sha(source)!=record['sha256']:raise RuntimeError('Production smoother source changed')
    spec=importlib.util.spec_from_file_location('_frozen_production_smoother',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rospy.init_node('optimized_trajectory_continuity');node=module.OptimizedTrajectoryContinuityNode()
    if not node.smooth_handoff_rebase_enabled or node.smooth_handoff_rebase_max_shift_inf!=.10 or node.smooth_handoff_joint_state_max_age_s!=.05:raise RuntimeError('Frozen smoothing parameters differ')
    import inspect
    lines,begin=inspect.getsourcelines(node._measured_rebase_candidate_locked)
    target=begin+next(i for i,s in enumerate(lines)if s.strip()=='applied_delta = []')
    request_root=Path(os.environ['CARE_S3_SMOOTH_ROOT']);request_root.mkdir(exist_ok=True);busy=threading.Lock()
    def callback(raw):
        if not busy.acquire(False):raise RuntimeError('Only one smoothing fixture may be in flight')
        folder=request_root/str(raw.header.stamp.to_nsec());folder.mkdir(exist_ok=True);entered=False;entry=None
        try:
            def trace(frame,event,arg):
                nonlocal entered,entry
                if (event=='line' and frame.f_code.co_name=='_measured_rebase_candidate_locked' and frame.f_code.co_filename==str(source)and frame.f_lineno==target and not entered):
                    entered=True
                    entry=dict(source_file=str(source),source_sha256=record['sha256'],function=frame.f_code.co_name,line=target,owner=raw.header.stamp.to_nsec(),entered_mono_ns=time.monotonic_ns(),entered_sim_ns=rospy.Time.now().to_nsec(),
                        measured_q=list(frame.f_locals['measured']),target_delta=list(frame.f_locals['target_delta']),actual_enabled=bool(frame.f_locals['enabled']),actor_pid=os.getpid(),native_timer_present=node.timer is not None)
                    save(folder/'entered.json',entry);deadline=time.monotonic()+2
                    while not(folder/'release.json').exists():
                        if time.monotonic()>deadline:raise RuntimeError('Smoothing scheduling barrier was not released after stop')
                        time.sleep(.0002)
                return trace
            with node._state_guard('S3_frozen_smoothing_fixture'):
                node._tb2_commit_approvals[raw.header.stamp.to_nsec()]=raw.header.stamp.to_nsec()
                sys.settrace(trace)
                try:out,diag=node._smooth_handoff_rebase_candidate_locked(raw,rospy.Time.now())
                finally:sys.settrace(None)
                if not entered or not diag.get('applied'):raise RuntimeError('Fixture did not exercise actual measured-origin smoothing')
                node._tb2_commit_approvals[out.header.stamp.to_nsec()]=raw.header.stamp.to_nsec()
            before=node._committed_publish_count
            node._publish_committed(out,'candidate_verified_safe_committed',0.)
            with node._output_latch.guard()as stop:words=list(stop.words)
            result=dict(entry=entry,diag=diag,returned_mono_ns=time.monotonic_ns(),committed_publications_before=before,committed_publications_after=node._committed_publish_count,latch_words=words,
                old_candidate_not_published=node._committed_publish_count==before,upstream='Previously native-qualified bench trajectory fixture; no synthetic joint-command publisher replaces the production smoother/publish method',production_method_replaced=False)
            save(folder/'result.json',result)
        except Exception as exc:save(folder/'failure.json',dict(error=repr(exc),actor_pid=os.getpid()));rospy.logerr('S3 smoothing fixture failed: %r',exc)
        finally:sys.settrace(None);busy.release()
    sub=rospy.Subscriber('/tb2_bench/smoothing_fixture',JointTrajectory,callback,queue_size=1)
    save(request_root/'ready.json',dict(source_sha256=record['sha256'],actor_pid=os.getpid(),target_function='_measured_rebase_candidate_locked',target_line=target,native_timer_rate_hz=node.rate))
    rospy.spin()

if __name__=='__main__':main()
