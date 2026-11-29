#include "egocentric_arm_planner/local_sparse_scp_planner.hpp"

#include <boost/make_shared.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace egocentric_arm_planner {
struct KnownGroundFixture {
  ros::NodeHandle nh;
  LocalSparseSCPPlanner p;
  unsigned publication=0;
  std::vector<std::string> dispositions;
  ros::Subscriber disposition_sub;
  static void require(bool value,const std::string& why) {
    if (!value) throw std::runtime_error(why);
  }
  KnownGroundFixture() {
    p.final_failure_recovery_enabled_=true;p.final_vbc_owner_return_enabled_=true;
    p.replacement_budget_v3_=true;p.candidate_replacement_execution_v2_=true;
    p.candidate_replacement_enabled_=true;p.safe_frontier_recovery_enabled_=true;
    p.repair_mode_=true;p.repair_observation_phase_=true;p.mode_epoch_=3;
    p.terminal_retention_enabled_=true;p.terminal_goal_revision_=1;
    p.dof_=7;p.visibility_waypoint_weight_=1.;p.latest_single_waypoint_active_=true;
    p.joint_names_={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    p.summary_pub_=nh.advertise<std_msgs::String>("summary",10);
    p.local_r1_handoff_pub_=nh.advertise<std_msgs::String>("handoff",12);
    p.candidate_replacement_trigger_pub_=nh.advertise<std_msgs::String>("trigger",12);
    p.candidate_replacement_grant_pub_=nh.advertise<std_msgs::String>("grant",12);
    p.replacement_task_disposition_pub_=nh.advertise<std_msgs::String>("disposition",12,true);
    disposition_sub=nh.subscribe<std_msgs::String>("disposition",12,[this](const std_msgs::StringConstPtr& v){
      dispositions.push_back(v->data);
    });
  }
  void target(std::istringstream& in) {
    std::string token,region,bits;int head,direction,owner;double x,y,z;
    in>>token>>region>>head>>direction>>bits>>owner>>x>>y>>z;
    auto point=boost::make_shared<std_msgs::Float64MultiArray>();
    point->data={double(++publication),double(owner),1.,x,y,z};
    p.vbcObligationPointsCallback(point);
    auto waypoint=boost::make_shared<std_msgs::Float64MultiArray>();
    for (const auto& name:{token,region,"care_sensor_v1_"+std::to_string(head),
                           "care_r1_action_v1_"+std::to_string(direction),"care_qmask_v1_"+bits}) {
      std_msgs::MultiArrayDimension d;d.label=name;waypoint->layout.dim.push_back(d);
    }
    double value;
    while (in>>value) waypoint->data.push_back(value);
    p.singleWaypointQCallback(waypoint);
    require(p.latest_observation_token_==token,"the returned waypoint never reached the native token");
  }
  static boost::shared_ptr<std_msgs::String> rest(std::istringstream& in) {
    auto msg=boost::make_shared<std_msgs::String>();std::getline(in>>std::ws,msg->data);return msg;
  }
  void final(std::istringstream& in) {
    unsigned long long raw,query;in>>raw>>query;
    p.current_query_stamp_.fromNSec(query);p.last_query_ros_time_=p.current_query_stamp_;
    ++p.plan_sequence_;p.plan_requested_=false;p.plan_running_=false;
    p.final_vbc_no_progress_.remember(raw,p.mode_epoch_,p.plan_sequence_);
    p.final_failure_recovery_.offer(raw,p.plan_sequence_,1,p.mode_epoch_);
    p.finalVerificationCallback(rest(in));
  }
  void feedback(const std_msgs::StringConstPtr& msg) {
    require(!p.candidate_replacement_pending_ && p.final_vbc_no_progress_.progress.blocked(),
            "archived return did not restore the target's recorded five failures");
    auto handoff=p.final_vbc_owner_return_;
    const auto key=p.replacementLineageLocked();
    const auto proof=p.replacement_proof_.at(key);
    require(handoff.raw==46591000000ull && handoff.audit==46637000000ull && handoff.lease==5 &&
            proof.raw==42419000000ull && proof.audit==42470000000ull,
            "both exact native audits and the actual owner grant are required");
    const double query=47.256;
    require(p.liveness_.tracker_state=="STOPPED_HOLD" && p.liveness_.tracker_source=="stopped_safety_hold",
            "physical tracker hold missing before the archive query");
    p.evaluateReturnedVbcOwnerLocked(handoff.applied_ros_s,true);
    require(!p.replacementTerminalLocked(),"stale feedback closed the task");
    p.final_vbc_owner_return_.audited_repeated_points={{{10000,0,70000}}};
    p.evaluateReturnedVbcOwnerLocked(query,true);
    require(!p.replacementTerminalLocked(),"opposite-side point closed the task");
    p.final_vbc_owner_return_=handoff;p.plan_running_=true;
    p.evaluateReturnedVbcOwnerLocked(query,true);
    require(!p.replacementTerminalLocked(),"current work was discarded");p.plan_running_=false;
    p.evaluateReturnedVbcOwnerLocked(query,false);
    require(!p.replacementTerminalLocked() && p.final_vbc_owner_return_.restored_token.empty(),
            "source observation did not supersede historical counterexamples");
    p.final_vbc_owner_return_=handoff;
    const double previous=p.safe_frontier_recovery_.feedback_query_time;
    p.final_vbc_owner_return_enabled_=false;p.observationProgressCallback(msg);
    require(!p.replacementTerminalLocked(),"flag-off run reached a new terminal");
    p.safe_frontier_recovery_.feedback_query_time=previous;
    p.final_vbc_owner_return_enabled_=true;p.observationProgressCallback(msg);
    require(p.replacementTerminalLocked() && !p.plan_requested_ && !p.plan_running_ &&
            p.replacement_task_reason_=="restored_owner_final_vbc_exhausted",
            "fresh same-cell feedback never reached C3");
    const auto until=ros::WallTime::now()+ros::WallDuration(1.);
    while (dispositions.empty() && ros::WallTime::now()<until) {ros::spinOnce();ros::WallDuration(.005).sleep();}
    require(!dispositions.empty() && dispositions.back().find("proof_raw_candidate_stamp_ns=42419000000")!=std::string::npos,
            "C3 intent missing the restored owner's own rejection");
    std::cout<<"OBSERVED "<<dispositions.back()<<" trigger_raw="<<handoff.raw<<" trigger_audit="<<handoff.audit
             <<" lease="<<handoff.lease<<" feedback_query_ros_s="<<query<<" variants_passed=5"<<std::endl;
  }
  void measured(std::istringstream& in) {
    unsigned long long header;in>>header;
    auto measured=boost::make_shared<sensor_msgs::JointState>();
    measured->header.stamp.fromNSec(header);measured->name=p.joint_names_;
    for (auto* values:{&measured->position,&measured->velocity}) {
      values->resize(7);for (double& x:*values) in>>x;
    }
    p.jointStateCallback(measured);
  }
  void tracker(std::istringstream& in) {
    measured(in);p.executionSummaryCallback(rest(in));
    if (p.replacement_terminal_ack_)
      std::cout<<"OBSERVED state="<<p.replacement_task_state_<<" stage=tracker_hold_observed"
               <<" execution_stamp_ns="<<p.liveness_.tracker_execution_ns
               <<" tracker_sample_ns="<<p.liveness_.tracker_sample_ns
               <<" measured_speed_inf="<<p.replacement_terminal_speed_<<std::endl;
  }
  void replay(const char* path) {
    std::ifstream file(path);std::string line;
    while (std::getline(file,line)) {
      std::istringstream in(line);unsigned long long stamp;std::string type;in>>stamp>>type;
      ros::Time t;t.fromNSec(stamp);ros::Time::setNow(t);
      if (type=="target") target(in);
      else if (type=="final") final(in);
      else if (type=="tracker") tracker(in);
      else if (type=="measured") measured(in);
      else if (type=="feedback") feedback(rest(in));
      else if (type=="lease") {
        auto msg=rest(in);
        if (msg->data.find("action=reserve ")==0) ros::WallDuration(.52).sleep();
        p.candidateReplacementCallback(msg);
        if (msg->data.find("action=reserve")==0) require(p.candidate_replacement_pending_,"recorded lease denied");
        if (msg->data.find("action=finish request_id=5 ")==0) p.timerCallback(ros::TimerEvent());
      }
    }
    require(p.replacementTerminalLocked() && p.replacement_terminal_ack_,"terminal not acknowledged by physical HOLD");
  }
};
}
int main(int argc,char** argv) {
  const char* master=std::getenv("ROS_MASTER_URI");const char* private_master=std::getenv("CARE_COMPONENT_MASTER");
  const char* source=std::getenv("CARE_OWNER_RETURN_SOURCE");
  if (!master || !private_master || !source || std::string(master)!=private_master ||
      std::string(master).find("http://127.0.0.1:")!=0) return 2;
  ros::init(argc,argv,"care_returned_vbc_owner_fixture");
  try {egocentric_arm_planner::KnownGroundFixture fixture;fixture.replay(source);}
  catch (const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
