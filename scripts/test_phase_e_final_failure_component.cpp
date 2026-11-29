#include "egocentric_arm_planner/local_sparse_scp_planner.hpp"

#include <boost/make_shared.hpp>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace egocentric_arm_planner {
struct KnownGroundFixture {
  ros::NodeHandle nh;
  LocalSparseSCPPlanner p;
  unsigned i=0;
  const double origin=ros::SteadyTime::now().toSec();
  static void require(bool test,const std::string& error) {
    if(!test)throw std::runtime_error(error);
  }
  KnownGroundFixture() {
    p.final_failure_recovery_enabled_=true;
    p.terminal_retention_enabled_=true;
    p.terminal_goal_revision_=1;
    p.mode_epoch_=2;
    p.dof_=7;p.num_intervals_=4;p.dt_=.05;
    p.velocity_limits_=Eigen::VectorXd::Constant(7,1.);
    p.acceleration_limits_=Eigen::VectorXd::Constant(7,2.);
    p.q_min_=Eigen::VectorXd::Constant(7,-2.);
    p.q_max_=Eigen::VectorXd::Constant(7,2.);
    for(int j=1;j<=7;++j)p.joint_names_.push_back("j"+std::to_string(j));
    p.has_joint_state_=true;p.has_reference_=true;
    p.latest_joint_state_.header.stamp=ros::Time::now();
    p.latest_joint_state_.name=p.joint_names_;
    p.latest_joint_state_.position.assign(7,0.);p.latest_joint_state_.velocity.assign(7,0.);
    p.latest_reference_.header.stamp=ros::Time::now();p.latest_reference_.joint_names=p.joint_names_;
    trajectory_msgs::JointTrajectoryPoint a,b;
    a.positions.assign(7,0.);a.velocities.assign(7,0.);
    b=a;b.positions[0]=.01;b.time_from_start=ros::Duration(1.);
    p.latest_reference_.points={a,b};
    p.summary_pub_=nh.advertise<std_msgs::String>("summary",12);
    p.witness_request_pub_=nh.advertise<care_collision_cdf::CollisionCDFWitnessRequest>("witness",2);
    p.query_trajectory_pub_=nh.advertise<trajectory_msgs::JointTrajectory>("query",2);
  }
  void send(const std::string& gate,const std::string& result,const std::string& kind="none") {
    ++i;
    const auto raw=i==1 ? 40651000000ULL : 40651000000ULL+i;
    const auto audit=i==1 ? 40708000000ULL : 40708000000ULL+i;
    p.final_failure_recovery_.offer(raw,1,p.finalFailureGoalLocked(),p.mode_epoch_);
    auto msg=boost::make_shared<std_msgs::String>();
    msg->data="seq="+std::to_string(i+2)+" result="+result+" safety_gate="+gate+" failure_kind="+kind+
        " committed=0 execution_stamp_ns=0 raw_candidate_stamp_ns="+std::to_string(raw)+
        " audited_trajectory_stamp_ns="+std::to_string(audit);
    p.finalVerificationCallback(msg);
  }
  void study() {
    send("start_continuity","timeout");
    require(p.plan_requested_ && p.plan_request_reason_=="final_failure_start_continuity","no recovered task demand");
    require(p.final_failure_recovery_.waiting.size()==1,"failure credited before actual start");
    p.timerCallback(ros::TimerEvent());
    double elapsed=ros::SteadyTime::now().toSec()-origin;
    require(elapsed<2. && p.waiting_for_cdf_ && !p.current_query_stamp_.isZero() &&
            p.final_failure_recovery_.last_started_plan!=0 && p.final_failure_recovery_.waiting.empty(),
            "actual first CDF query not dispatched before 2 s");
    std::cout<<"OBSERVED gate=start_continuity raw=40651000000 audit=40708000000 seq=3 outcome=actual_plan"
             <<" plan="<<p.final_failure_recovery_.last_started_plan<<" query="<<p.current_query_stamp_.toNSec()
             <<" elapsed_s="<<elapsed<<std::endl;
    p.plan_running_=false;p.waiting_for_cdf_=false;
    for(const auto& entry:std::vector<std::pair<std::string,std::string>>{
           {"gcdf","timeout"},{"gcdf_mixed","unsafe"},{"vbc","unsafe"},
           {"vbc_protocol","protocol_invalid"},{"certificate_protocol","protocol_invalid"},
           {"state_evidence","timeout"}}) {
      p.plan_requested_=false;
      send(entry.first,entry.second,entry.first=="state_evidence"?"measured_wrist_clearance_evidence_unavailable":"none");
      require(p.plan_requested_ && p.plan_request_reason_.find("final_failure_")==0,"unrouted "+entry.first);
      std::cout<<"OBSERVED gate="<<entry.first<<" result="<<entry.second<<" reason="<<p.plan_request_reason_<<std::endl;
    }
    p.state_evidence_retry_pending_="2:fixture";
    p.plan_requested_=false;send("state_evidence","timeout","live_state_stale");
    require(!p.plan_requested_ && !p.state_evidence_retry_pending_.empty(),"duplicate state ticket");
    std::cout<<"OBSERVED route=existing_state_retry key="<<p.state_evidence_retry_pending_<<std::endl;
    p.candidate_replacement_pending_=true;
    require(p.final_failure_recovery_.startAge(ros::SteadyTime::now().toSec()+3.,true)>2.,
            "pending flags hid actual-start age");
    p.state_evidence_retry_pending_.clear();p.candidate_replacement_pending_=false;
    p.liveness_.terminal_reason="task_terminal_software_fault";
    send("gcdf","unsafe");
    require(p.final_failure_recovery_.waiting.empty() && !p.plan_requested_,"terminal queued a plan");
    std::cout<<"OBSERVED route=named_terminal terminal="<<p.liveness_.terminal_reason<<std::endl;
  }
};
}
int main(int argc,char** argv) {
  const char* expected=std::getenv("CARE_COMPONENT_MASTER");const char* actual=std::getenv("ROS_MASTER_URI");
  if(!expected || !actual || std::string(expected)!=actual || std::string(actual).find("http://127.0.0.1:")!=0)return 2;
  ros::init(argc,argv,"care_final_failure_fixture");
  try {egocentric_arm_planner::KnownGroundFixture t;t.study();}
  catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
