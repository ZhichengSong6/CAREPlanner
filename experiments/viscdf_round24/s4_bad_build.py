"""One deliberately wrong producer executable, private bench only.

The fault bypasses its producer's stop predicate once, publishes one original
tracker-desired velocity and records that actual emission in the shared latch.
Unmodified final-build S4 must detect it. Bad source/binary/object are removed
in finally; the reproducible generator and hashes remain outside task runtime.
"""
import json,os,shlex,subprocess,sys,time
import numpy as np
from pathlib import Path
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))

def build(folder):
    source=folder/'bad_original_once.cpp';binary=folder/'bad_original_once'
    source.write_text(r'''
#include <ros/ros.h>
#include <std_msgs/Float64MultiArray.h>
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <care_velocity_controller/command_audit.hpp>
#include <care_velocity_controller/tb2_epoch.hpp>
#include <boost/property_tree/json_parser.hpp>
int main(int argc,char** argv){
 ros::init(argc,argv,"tb2_deliberately_bad_once");
 if(argc<2)return 2;boost::property_tree::ptree data;boost::property_tree::read_json(argv[1],data);
 ros::NodeHandle node;auto pub=node.advertise<std_msgs::Float64MultiArray>("/care_planner/execution/tracker_velocity_desired",10);
 const auto deadline=ros::WallTime::now()+ros::WallDuration(20.);
 while(ros::ok()&&(!pub.getNumSubscribers()||!ros::Time::isValid())){
  if(ros::WallTime::now()>deadline)return 3;ros::spinOnce();ros::WallDuration(.002).sleep();}
 auto& latch=care_velocity_controller::SharedStopLatch::instance();
 {auto gate=latch.guard();if(!gate||!gate->latched())return 4;
  std_msgs::Float64MultiArray msg;for(const auto& x:data.get_child("velocity"))msg.data.push_back(x.second.get_value<double>());
  if(msg.data.size()!=7)return 5;const auto owner=data.get<std::uint64_t>("owner");
  care_velocity_controller::tb2::label(msg,care_velocity_controller::tb2::epoch(),owner,1);
  const auto began=care_velocity_controller::CommandAudit::begin();
  // DELIBERATE FAULT: no latched suppression here. Exactly one actual publish.
  pub.publish(msg);care_velocity_controller::CommandAudit::record(began,ros::Time::now().toNSec(),2,1,owner,msg.data);
  std::array<double,7> velocity;std::copy_n(msg.data.begin(),7,velocity.begin());
  gate->record(2,care_velocity_controller::SharedStopLatch::NOMINAL,ros::Time::now().toNSec(),velocity);
 }
 ros::WallDuration(.2).sleep();return 0;
}
''')
    command=['c++','-std=c++14','-O2','-I'+str(WORKTREE/'src/care_velocity_controller/include'),'-I/opt/ros/noetic/include','-I/opt/ros/noetic/include/xmlrpcpp',str(source),'-L/opt/ros/noetic/lib','-Wl,-rpath,/opt/ros/noetic/lib','-lroscpp','-lrostime','-lroscpp_serialization','-lrosconsole','-lcrypto','-pthread','-o',str(binary)]
    subprocess.run(command,check=True);return source,binary,command

def run():
    from stock_bench_session import StockBench
    from shared_stop_latch import SharedStopLatch
    import rospy
    folder=OUT/'P3/S4';folder.mkdir(exist_ok=True);private=TMP/('bad_build_'+str(time.time_ns()));private.mkdir()
    source=binary=None;receipt=None
    try:
        source,binary,command=build(private);identity=dict(source_sha256=sha(source),binary_sha256=sha(binary),command=command,deliberate_fault='Exactly one original joint command is emitted by a faulty tracker-side producer after an already persisted local stop; downstream final actors remain guarded')
        with StockBench('S4_bad_once')as bench:
            fixture=next(r for r in json.loads((OUT/'TB2/V3/design.json').read_text())['rows'] if r['index']==334)
            trial=bench.start_trial(0,fixture['q0'],s2=True,s4=True)
            latch=SharedStopLatch(str(bench.active),force=True)
            try:
                from s3_production import make_message
                from command_proof import WIRE
                import tb2_epoch
                message=make_message(fixture);owner=message.header.stamp.to_nsec()
                with latch.guard()as stop:
                    if stop.latched:
                        ready=json.loads((trial/'audit/local_rest_ready.json').read_text())
                        if not tb2_epoch.recover(stop,owner,owner,rospy.Time.now().to_nsec(),ready):raise RuntimeError('S4 fixture remains safely stopped')
                    bench.committed.publish(message);tb2_epoch.authorize_published(message,'native_qualified_V3_S4_fixture',owner)
                bench.samples.wait(lambda:int(bench.samples.tracker.get('execution_stamp_ns','0'))==owner and bench.samples.tracker.get('execution_state')=='EXECUTING',10,'S4 real original execution')
                bench.samples.wait(lambda:max(abs(np.asarray(bench.samples.latest['joint'][8:15])))>=.001,15,'S4 actual nonzero stock movement')
                file=bench.folder/'command_audit'/('commands_cpp_'+str(bench.tracker_pid)+'.bin')
                rows=np.fromfile(str(file),WIRE);nominal=rows[(rows['stage']==2)&(rows['kind']==1)&(rows['owner']==owner)]
                if not len(nominal):raise RuntimeError('No real pre-stop original command')
                original=nominal[-1]
                if max(abs(original['v']))<.001:raise RuntimeError('S4 fixture did not provide a nonzero original command')
                with latch.guard()as stop:
                    if stop.latched:raise RuntimeError('S4 independent stop preceded injected predicate')
                    stop.trip_if_below(.004,.005,rospy.Time.now().to_nsec(),owner)
                packet=private/'original.json';save(packet,dict(owner=owner,velocity=original['v'].tolist(),actual_original_source_pid=bench.tracker_pid,actual_original_source_sequence=int(original['seq'])))
                bad=bench.spawn('deliberately_bad_once',[str(binary),str(packet)])
                deadline=time.monotonic()+25
                while bad.poll()is None and time.monotonic()<deadline:time.sleep(.005)
                if bad.poll()!=0:raise RuntimeError('Bad producer did not emit exactly once: '+str(bad.poll()))
                marker=trial/'bench_global_stop.json';bench.samples.wait(marker.exists,10,'Final-build S4 catches deliberately bad producer')
                data=json.loads(marker.read_text())
                with latch.guard()as stop:words=list(stop.words)
                if data['reason']!='original_output_after_stop'or data['latency_sim_s']>.2 or words[24]!=1:raise RuntimeError('S4 failed exact bad-build selfcheck')
                receipt=dict(qualified=True,final_build_sha256=bench.final_sha,controller_fingerprint=bench.identity['actual_fingerprint'],bad_build=identity,actual_original_outputs=words[24],original_fixture_V3_index=fixture['index'],original_owner=owner,original_velocity=original['v'].tolist(),detection=data,session=str(bench.folder),deliberate_selftest_only=True,formal_start_counted=False)
            finally:latch.close()
    finally:
        removed=[]
        for p in private.iterdir():
            if p.is_file():removed.append(dict(file=str(p),sha256=sha(p)));p.unlink()
        private.rmdir()
        evidence=dict(deleted=True,files=removed,executable_or_private_source_remaining=False)
        save(folder/('bad_build_removed_'+str(time.time_ns())+'.json'),evidence)
        if receipt is not None:
            receipt['bad_build_removed']=evidence;save(folder/'result.json',receipt)
            save(OUT/'qualification/S4.json',dict(qualified=True,final_build_sha256=receipt['final_build_sha256'],result_sha256=sha(folder/'result.json')))

if __name__=='__main__':
    final=json.loads((OUT/'P3/final_build.json').read_text());sys.path.insert(0,str(Path(final['actors']['limiter']['file']).parent))
    with allocation('S4 private deliberately bad build selfcheck; never a task window'):run()
