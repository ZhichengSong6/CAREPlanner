"""One real candidate-chain smoke; never counted toward S2/S3 quantities."""
import json,sys,time
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
sys.path.insert(0,str(Path(json.loads((OUT/'P3/final_build.json').read_text())['actors']['limiter']['file']).parent))

def run():
    from stock_bench_session import StockBench
    from shared_stop_latch import SharedStopLatch
    import tb2_epoch
    import rospy
    from trajectory_msgs.msg import JointTrajectory,JointTrajectoryPoint
    with StockBench('smoke') as bench:
        fixture=next(r for r in json.loads((OUT/'TB2/V3/design.json').read_text())['rows'] if r['index']==452)
        folder=bench.start_trial(0,fixture['q0'],s2=True,s4=True)
        message=JointTrajectory();message.joint_names=JOINTS;message.header.stamp=rospy.Time.now();token=message.header.stamp.to_nsec()
        for knot in fixture['knots']:
            ns,q,v=knot['t_ns'],knot['q'],knot['v']
            point=JointTrajectoryPoint();point.positions=q;point.velocities=v;point.time_from_start=rospy.Duration(ns//1_000_000_000,ns%1_000_000_000);message.points.append(point)
        latch=SharedStopLatch(str(bench.active),force=True)
        try:
            with latch.guard():
                bench.committed.publish(message);tb2_epoch.authorize_published(message,'bench_smoke_fixed_fixture',token)
            bench.samples.wait(lambda:int(bench.samples.tracker.get('execution_stamp_ns','0'))==token,10,'candidate trajectory accepted')
            target=rospy.Time.now().to_nsec()+300_000_000
            bench.samples.wait(lambda:rospy.Time.now().to_nsec()>=target,15,'candidate actual execution')
            with latch.guard() as guard:
                stamp=rospy.Time.now().to_nsec();guard.trip_if_below(.004,.005,stamp,1)
            bench.negative.publish('execution_stamp_ns='+str(token))
            bench.samples.wait(lambda:max(abs(np.asarray(bench.samples.latest['joint'][8:15])))<.0005,15,'actual stock rest')
            target=rospy.Time.now().to_nsec()+150_000_000
            bench.samples.wait(lambda:rospy.Time.now().to_nsec()>=target,15,'candidate rest dwell')
            with latch.guard() as guard:words=list(guard.words)
            save(folder/'smoke.json',dict(candidate_only=True,not_counted_as_S2_S3=True,fixture_V3_index=452,final_build_sha256=bench.final_sha,original_after_latch=words[24],latch=words,decision_ns=stamp))
            if words[24]:raise RuntimeError('Candidate original output after stop; bench only, no task launch')
        finally:latch.close()

if __name__=='__main__':
    with allocation('one real P3 candidate-chain smoke, not task window'):run()
