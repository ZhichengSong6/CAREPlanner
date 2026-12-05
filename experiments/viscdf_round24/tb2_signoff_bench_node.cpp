// Bench adapter only: the exact production Signoff::check, not a second audit.
#include <care_confidence_map/tb1_signoff.hpp>
#include <std_msgs/String.h>
#include <chrono>
int main(int argc,char** argv){
  ros::init(argc,argv,"tb2_signoff_bench");
  try{
    if(!care_tb1::flag("CARE_BRAKE_AWARE_SIGNOFF")||care_tb1::flag("CARE_BRAKE_AWARE_MONITOR"))
      throw std::runtime_error("Signoff fixture process requires S-only role");
    ros::NodeHandle node;auto out=node.advertise<std_msgs::String>("/tb2_bench/signoff_result",20);
    care_tb1::Signoff::instance().start();
    auto input=node.subscribe<trajectory_msgs::JointTrajectory>("/tb2_bench/signoff_fixture",20,
      [&](const trajectory_msgs::JointTrajectoryConstPtr& msg){
        const auto began=std::chrono::steady_clock::now();
        const auto result=care_tb1::Signoff::instance().check(*msg,"signoff");
        const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-began).count();
        boost::property_tree::ptree row;row.put("stamp_ns",msg->header.stamp.toNSec());row.put("safe",result.safe);
        row.put("compute_us",us);row.put("stop_origin_intervals",result.stop_origins);row.put("reason",result.reason);
        row.put("parameter_sha256",care_tb1::environment("CARE_TB2_S_SHA256"));row.put("source","production_Signoff_check");
        std::ostringstream stream;boost::property_tree::write_json(stream,row,false);std_msgs::String text;text.data=stream.str();out.publish(text);
      });
    ros::spin();
  }catch(const std::exception& e){ROS_FATAL_STREAM("TB2 S fixture: "<<e.what());return 1;}
  return 0;
}
