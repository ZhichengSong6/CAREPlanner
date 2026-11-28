#include "egocentric_arm_planner/local_sparse_scp_planner.hpp"
#include <boost/make_shared.hpp>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace egocentric_arm_planner {

// The production planner already exposes this friend to native component fixtures.
// The test links the unmodified production object and uses real roscpp publication.
struct KnownGroundFixture {
  LocalSparseSCPPlanner p;
  ros::NodeHandle nh;
  ros::Subscriber sub;
  std::vector<std::string> events;

  static void require(bool value,const std::string& message) {
    if (!value) throw std::runtime_error(message);
  }
  KnownGroundFixture() {
    p.replacement_budget_v3_=true; p.repair_mode_=true; p.safe_frontier_recovery_enabled_=true;
    p.candidate_replacement_enabled_=true; p.repair_observation_phase_=true;
    p.mode_epoch_=7;p.terminal_goal_revision_=2;p.latest_vbc_obligation_id_=42;
    p.latest_vbc_obligation_points_={Eigen::Vector3d(.1,.2,.7)};
    for (int j=0;j<7;++j) p.joint_names_.push_back("fixture_joint_"+std::to_string(j));
    const std::string topic="/care_component_fixture/task_disposition";
    p.replacement_task_disposition_pub_=nh.advertise<std_msgs::String>(topic,32,true);
    sub=nh.subscribe<std_msgs::String>(topic,32,[this](const std_msgs::StringConstPtr& e){events.push_back(e->data);});
    const auto deadline=ros::WallTime::now()+ros::WallDuration(2.);
    while (!p.replacement_task_disposition_pub_.getNumSubscribers() && ros::WallTime::now()<deadline) {
      ros::spinOnce();ros::WallDuration(.005).sleep();
    }
    require(p.replacement_task_disposition_pub_.getNumSubscribers()>0,"private ROS observer did not connect");
  }
  void expect(const std::string& state,const std::string& stage,const std::string& cause={}) {
    const auto deadline=ros::WallTime::now()+ros::WallDuration(1.);
    while (ros::WallTime::now()<deadline) {
      ros::spinOnce();
      for (const auto& msg:events)
        if (msg.find("state="+state+" ")!=std::string::npos && msg.find("stage="+stage+" ")!=std::string::npos &&
            (cause.empty() || msg.find("reason="+cause+" ")!=std::string::npos)) {
          std::cout<<"OBSERVED "<<msg<<std::endl;return;
        }
      ros::WallDuration(.005).sleep();
    }
    throw std::runtime_error("no published "+state+"/"+stage);
  }
  void charge(unsigned i) {
    const auto lineage=p.replacementLineageLocked();
    const auto old=p.latest_observation_token_;
    const auto token="care_obs_v1_fixture_"+std::to_string(i);
    const unsigned long long raw=1000+i,audit=2000+i,execution=3000+i;
    const ReplacementLeaseIdentity lease{i,p.mode_epoch_,500+i,old,lineage,false};
    p.latest_observation_token_=token;
    require(p.replacement_budget_.applied(lease,token,p.plan_sequence_),"invalid fixture lease");
    ++p.plan_sequence_;
    require(p.replacement_budget_.published(p.plan_sequence_,raw,p.mode_epoch_,token,token,token,lineage),
            "raw did not match its selected proposal");
    auto receipt=boost::make_shared<std_msgs::String>();
    receipt->data="result=safe safety_gate=vbc committed=1 verification_view=repair_prefix_brake_hold raw_candidate_stamp_ns="+
        std::to_string(raw)+" audited_trajectory_stamp_ns="+std::to_string(audit)+" execution_stamp_ns="+std::to_string(execution);
    auto traj=boost::make_shared<trajectory_msgs::JointTrajectory>();
    traj->header.stamp.fromNSec(execution);traj->header.frame_id=p.terminal_base_frame_;traj->joint_names=p.joint_names_;
    trajectory_msgs::JointTrajectoryPoint pt;pt.positions.assign(7,0.);traj->points={pt};
    if (i%2) {p.terminalCommitCallback(traj);p.finalVerificationCallback(receipt);}
    else {p.finalVerificationCallback(receipt);p.terminalCommitCallback(traj);}
    p.finalVerificationCallback(receipt);p.terminalCommitCallback(traj);
    require(p.replacement_budget_.remaining(lineage)==5-static_cast<int>(i),"incorrect debit/duplicate");
  }
  void smooth() {
    auto msg=boost::make_shared<std_msgs::Bool>();msg->data=true;p.smoothReplanRequestCallback(msg);
  }
  void publishObligation(int sequence,int id,double x) {
    auto msg=boost::make_shared<std_msgs::Float64MultiArray>();
    msg->data={double(sequence),double(id),1.,x,.2,.7};
    p.vbcObligationPointsCallback(msg);
    p.replacementEvidenceLocked(); // the same routine invoked by the native periodic timer
  }
  void tracker(double speed) {
    auto msg=boost::make_shared<std_msgs::String>();
    const auto now=ros::Time::now();p.latest_joint_state_.header.stamp=now;
    p.has_joint_state_=true;p.latest_joint_state_.name=p.joint_names_;
    p.latest_joint_state_.position.assign(7,0.);p.latest_joint_state_.velocity.assign(7,speed);
    msg->data="execution_state=HOLD source=last_reference_hold complete=0 execution_aborted=0 execution_stamp_ns=0 phase_s=0 sample_ros_ns="+std::to_string(now.toNSec());
    p.executionSummaryCallback(msg);
  }
  void study() {
    p.latest_observation_token_="care_obs_v1_fixture_base";
    for (unsigned i=1;i<=4;++i) charge(i);
    require(!p.plan_requested_ && events.empty(),"early exhaustion");
    charge(5);
    expect("task_continue_known_space","plan_request_accepted");
    require(p.plan_requested_ && p.plan_request_reason_=="task_continue_known_space","no formal request");
    p.plan_requested_=false;smooth();
    require(p.plan_requested_ && p.plan_request_reason_=="smooth_handoff_repair","exhausted lineage rejected ordinary smooth request");
    p.plan_requested_=false;
    p.selectRepairTargetLocked();
    auto& steering=p.safe_frontier_recovery_;steering.active=true;steering.attempts=SafeFrontierRecovery::max_attempts+1;
    smooth();
    require(!p.plan_requested_ && !p.replacementTerminalLocked() && p.replacement_wakeup_.waiting,
            "unproved inability must wait for evidence");
    expect("task_continue_known_space","awaiting_required_evidence");
    publishObligation(1,43,.15);
    require(p.plan_requested_ && !p.replacement_wakeup_.waiting && !p.replacementTerminalLocked(),
            "new observation obligation failed to wake work");
    expect("task_continue_known_space","plan_request_accepted","new_reference_or_observation_evidence");
    p.plan_requested_=false;p.replacementEvidenceLocked();
    require(!p.plan_requested_,"unchanged evidence repeatedly queued the task");
    publishObligation(2,42,.1);
    p.plan_requested_=false;smooth();
    require(p.safe_frontier_recovery_.blocked(),"old steering ledger was replenished");
    auto& evidence=p.replacement_proof_[p.replacementLineageLocked()];
    evidence={"geometry_rejected:no_accepted_view","care_obs_v1_foreign",99,0,0,p.mode_epoch_,p.replacementPointsLocked()};
    smooth();require(!p.replacementTerminalLocked(),"foreign proof declared unobservable");
    evidence.token=p.latest_observation_token_;
    evidence.points.clear();
    smooth();require(!p.replacementTerminalLocked(),"different blocker set declared unobservable");
    evidence.points=p.replacementPointsLocked();
    smooth();
    expect("task_terminal_blocked_unobservable","intent");
    require(p.replacementTerminalLocked() && !p.plan_requested_ && !p.plan_running_,"terminal did not stop pending work");
    smooth();require(!p.plan_requested_ && !p.startPlan(),"terminal admitted another plan");
    tracker(.02);require(!p.replacement_terminal_ack_,"holding at high measured speed acknowledged");
    tracker(0.);expect("task_terminal_blocked_unobservable","tracker_hold_observed");
    require(p.replacement_terminal_ack_,"measured stop not acknowledged");
  }
};
}

int main(int argc,char** argv) {
  const char* expected=std::getenv("CARE_COMPONENT_MASTER");
  const char* actual=std::getenv("ROS_MASTER_URI");
  if (!expected || !actual || std::string(expected)!=actual || std::string(actual).find("http://127.0.0.1:")!=0) {
    std::cerr<<"Run through the private component-master launcher"<<std::endl;return 2;
  }
  ros::init(argc,argv,"care_replacement_disposition_fixture");
  try {
    egocentric_arm_planner::KnownGroundFixture fixture;fixture.study();
    std::cout<<"PASS real native callbacks, formal continuation, matching proof and measured-hold acknowledgement"<<std::endl;
  } catch(const std::exception& exc){std::cerr<<"FAIL "<<exc.what()<<std::endl;return 1;}
}
