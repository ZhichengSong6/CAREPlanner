"""Time the exact added S1 check, with the same stock bench actors loaded.

The full native evaluator latency is separately measured in task/rehearsal CSVs;
this adapter reports only production Signoff::check including snapshot binding.
"""
import argparse,json,sys,time,threading
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

def run(limit):
    import rospy
    from std_msgs.msg import String
    from trajectory_msgs.msg import JointTrajectory
    from stock_bench_session import StockBench
    from s3_production import make_message,percentile
    fixture_rows=json.loads((OUT/'TB2/V3/design.json').read_text())['rows']
    folder=OUT/'P3/S1';folder.mkdir(exist_ok=True);received={};mutex=threading.Lock();rows=[]
    def result(msg):
        row=json.loads(msg.data)
        with mutex:received[int(row['stamp_ns'])]=row
    with StockBench('S1')as bench:
        setup=next(r for r in fixture_rows if r['index']==452);trial=bench.start_trial(0,setup['q0'],s2=True,s4=True)
        sub=rospy.Subscriber('/tb2_bench/signoff_result',String,result,queue_size=100)
        pub=rospy.Publisher('/tb2_bench/signoff_fixture',JointTrajectory,queue_size=1)
        driver=bench.spawn('S1_production_driver',[bench.final['actors']['signoff_driver']['file']],dict(CARE_BRAKE_AWARE_SIGNOFF='true',CARE_BRAKE_AWARE_MONITOR='false'))
        bench.samples.wait(lambda:pub.get_num_connections()>0,20,'Actual production S-only signoff fixture subscriber')
        previous=0
        for fixture in fixture_rows[:limit]:
            message=make_message(fixture);stamp=max(previous+1,rospy.Time.now().to_nsec());previous=stamp
            message.header.stamp=rospy.Time(stamp//1_000_000_000,stamp%1_000_000_000);pub.publish(message)
            bench.samples.wait(lambda:stamp in received or driver.poll()is not None,60,'Production S1 fixture response')
            if driver.poll()is not None:raise RuntimeError('Production S-only driver exited')
            with mutex:row=received.pop(stamp)
            if row['parameter_sha256']!=sha(OUT/'TB2/e_S.json')or row['source']!='production_Signoff_check':raise RuntimeError('Wrong signoff role/function')
            row.update(fixture_V3_index=fixture['index'],final_build_sha256=bench.final_sha,controller_fingerprint=bench.identity['actual_fingerprint'])
            rows.append(row);save(folder/'trials'/('%04d.json'%fixture['index']),row)
            if len(rows)%20==0:print('Production S1 timing',len(rows),flush=True)
        values=[float(r['compute_us'])/1000for r in rows]
        receipt=dict(qualified=bool(rows),final_build_sha256=bench.final_sha,trials=len(rows),latency_ms=percentile(values),rows=rows,
            scope='Added production Signoff::check wall time including actual immutable trajectory/grid evidence. Original frozen VBC/GCDF checks are not replaced; complete evaluator latency is reported from task CSVs. The discrepancy between planned and recorded GCDF margin is pending the user configuration decision.',session=str(bench.folder))
        save(folder/'result.json',receipt);save(OUT/'qualification/S1.json',dict(qualified=bool(rows),final_build_sha256=bench.final_sha,result_sha256=sha(folder/'result.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=480);a=p.parse_args()
    final=json.loads((OUT/'P3/final_build.json').read_text());sys.path.insert(0,str(Path(final['actors']['limiter']['file']).parent))
    with allocation('S1 exact production function timing on stock bench'):run(a.limit)
