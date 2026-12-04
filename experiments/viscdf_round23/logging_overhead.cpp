// Active production publish method and passive map-use receipt cost.
// No Gazebo, controller or task is started. No native timer is disabled.
#define CARE_STOP_LATCH_BENCH
#include <egocentric_arm_planner/trajectory_execution_manager.hpp>
#include <care_confidence_map/map_use_audit.hpp>
#include <care_confidence_map/QueryConfidence.h>
#include <chrono>
#include <fstream>

namespace egocentric_arm_planner {
struct StopLatchOutputBench {
  static void prepare(TrajectoryExecutionManager& t,ros::NodeHandle& nh){
    t.velocity_command_pub_=nh.advertise<std_msgs::Float64MultiArray>("/round23_overhead/velocity",1);
  }
  static void emit(TrajectoryExecutionManager& t,const Eigen::VectorXd& v){t.publishVelocityCommand(v,1,123);}
};
}
int main(int argc,char** argv){
  if(argc!=4)return 2;
  ros::init(argc,argv,std::string("round23_overhead_")+argv[1],ros::init_options::NoRosout);
  ros::NodeHandle nh;egocentric_arm_planner::TrajectoryExecutionManager tracker;
  egocentric_arm_planner::StopLatchOutputBench::prepare(tracker,nh);
  const auto v=Eigen::VectorXd::Constant(7,.25);
  const int points=std::stoi(argv[3]);care_confidence_map::QueryConfidence srv;
  srv.request.points.resize(points);srv.response.confidence.assign(points,1.f);
  srv.response.current_visibility.assign(points,.5f);srv.response.inside_map.assign(points,1);
  srv.response.evidence_occupancy.assign(points,0.f);srv.response.evidence_last_seen_s.assign(points,1.);
  srv.response.evidence_prior.assign(points,0.f);srv.response.evidence_instance="overhead_fixture";
  srv.response.evidence_revision=37;srv.response.evidence_stamp=ros::Time::now();
  std::ofstream out(argv[2]);out<<"tracker_ns,map_receipt_ns\n";
  for(int i=0;i<10500;++i){
    const auto start=std::chrono::steady_clock::now();
    egocentric_arm_planner::StopLatchOutputBench::emit(tracker,v);
    const auto middle=std::chrono::steady_clock::now();
    care_confidence_map::MapUseAudit::record(srv,123,"signoff_overhead",ros::Time::now().toNSec(),ros::WallTime::now().toNSec());
    const auto end=std::chrono::steady_clock::now();
    if(i>=500)out<<std::chrono::duration_cast<std::chrono::nanoseconds>(middle-start).count()<<','
      <<std::chrono::duration_cast<std::chrono::nanoseconds>(end-middle).count()<<'\n';
  }
  return 0;
}
