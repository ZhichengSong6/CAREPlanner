#include "egocentric_arm_planner/local_sparse_scp_planner.hpp"
#include <boost/make_shared.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace egocentric_arm_planner {
struct KnownGroundFixture {
  LocalSparseSCPPlanner p;
  ros::NodeHandle nh;
  ros::Subscriber listener, state_listener;
  std::vector<std::string> states;
  uint64_t delivered=0;
  static void require(bool ok,const std::string& why) {if(!ok)throw std::runtime_error(why);}
  static ros::Time time(uint64_t ns) {ros::Time t;t.fromNSec(ns);return t;}
  static Eigen::VectorXd vec(std::istream& in,int n=7) {
    Eigen::VectorXd v(n);for(int i=0;i<n;++i)require(bool(in>>v[i]),"truncated archive vector");return v;
  }
  static std::vector<trajectory_msgs::JointTrajectoryPoint> readPath(std::istream& in) {
    size_t n=0;in>>n;require(n>1 && n<10000,"invalid archived path");
    std::vector<trajectory_msgs::JointTrajectoryPoint> result;
    while(n--) {
      trajectory_msgs::JointTrajectoryPoint point;auto q=vec(in),v=vec(in),a=vec(in);
      double t=0.;in>>t;point.time_from_start.fromNSec(static_cast<uint64_t>(t));
      point.positions.assign(q.data(),q.data()+7);point.velocities.assign(v.data(),v.data()+7);
      point.accelerations.assign(a.data(),a.data()+7);result.push_back(point);
    }
    return result;
  }
  bool saw(const std::string& field) const {
    return std::any_of(states.begin(),states.end(),[&](const std::string& row){return row.find(field)!=std::string::npos;});
  }
  void nextQuery(unsigned step) {
    delivered=0;
    ros::Time::setNow(ros::Time::now()+ros::Duration(.12));
    p.timerCallback(ros::TimerEvent());
    for (int i=0;i<100 && !delivered;++i) {ros::spinOnce();ros::WallDuration(.002).sleep();}
    require(delivered && delivered==p.current_query_stamp_.toNSec() && unsigned(p.plan_frontier_.ladder_stage)==step &&
            p.waiting_for_cdf_ && p.plan_running_,"missing changed native query at stage "+std::to_string(step));
  }
  void exerciseStages(const std::string& tag,bool has_target) {
    // The recorded failure and state start the replay. Subsequent aborts are controlled
    // numerical failures, used only to exercise later scheduling and the certified handoff.
    p.abortPlan("fixture_unsolved_lower_speed");
    nextQuery(ReplanLadder::ShortHorizon);
    const int short_end=p.plan_frontier_.ladder_stop_k;
    require(short_end>0 && short_end<p.num_intervals_ && p.plan_u_bar_.rightCols(p.num_intervals_-short_end+1).isZero(1e-12),
            "stage two must change the actual CDF seed and stop beforehand");
    p.abortPlan("fixture_unsolved_short_horizon");
    if (has_target) {
      nextQuery(ReplanLadder::Observation);
      const int k=p.plan_frontier_.ladder_observation_k;
      require(k>0 && !p.plan_schedule_.empty(),"no bound R1 at executable prefix");
      const auto& selected=p.plan_schedule_.front();
      require((selected.joint_mask.array()*(p.plan_q_ref_.col(k)-selected.q).array()).abs().maxCoeff()<1e-12,
              "stage three did not use the actual selected R1 joint coordinates");
      p.abortPlan("fixture_unsolved_real_R1");
    } else {
      ros::Time::setNow(ros::Time::now()+ros::Duration(.12));
      p.timerCallback(ros::TimerEvent());
      require(!p.plan_running_ && p.replan_ladder_.stage==ReplanLadder::Observation,"missing wait for genuine observation");
      p.ladder_tracker_ready_=true;p.ladder_arm_ack_ns_=ros::Time::now().toNSec();
      p.liveness_.tracker_received=ros::SteadyTime::now().toSec();
      p.replan_ladder_.since-=.501;
      p.replanLadderTimer(ros::WallTimerEvent());
    }
    require(p.replan_ladder_.stage==ReplanLadder::Exhausted && !p.plan_requested_ && !p.replacementTerminalLocked(),
            "unresolved safety denial must result in reversible exhaustion");
    for (int i=0;i<20 && !saw(" state=replan_exhausted ");++i){ros::spinOnce();ros::WallDuration(.002).sleep();}
    require(saw(" state=replan_exhausted ") && saw(" authenticated_path_requested=1"),"certified-path handoff was not published");
    p.ladder_tracker_ready_=true;p.ladder_arm_ack_ns_=ros::Time::now().toNSec();
    p.liveness_.tracker_received=ros::SteadyTime::now().toSec();
    p.replan_ladder_.since-=1.001;
    p.replanLadderTimer(ros::WallTimerEvent());
    require(p.replan_ladder_.stage==ReplanLadder::LowerSpeed && p.replan_ladder_.cycle==2 && p.plan_requested_,
            "exhaustion did not start a full new cycle");
    nextQuery(ReplanLadder::LowerSpeed);
    require(!p.ladder_last_signed_ns_,"fixture issued an unreviewed trajectory");
    std::cout<<"LADDER_STAGES tag="<<tag<<" half_horizon="<<short_end<<" r1_prefix_objective="<<has_target
             <<" actual_restart_query="<<delivered<<" exhausted_with_terminal=0 signed=0"<<std::endl;
  }
  void exerciseWatchdog(const std::string& tag) {
    // This independent controlled idle episode starts from the archived receiver's
    // q and goal. No CDF worker or measured/signed successor is supplied.
    p.replan_ladder_.served();p.plan_running_=p.plan_requested_=p.waiting_for_cdf_=false;
    const double now=ros::SteadyTime::now().toSec();
    p.ladder_tracker_ready_=true;p.liveness_.tracker_received=now;
    p.ladder_arm_ack_ns_=ros::Time::now().toNSec()-151000000;
    p.replanLadderTimer(ros::WallTimerEvent());
    require(p.replan_ladder_.unserved<0.,"stale physical ACK affected watchdog");
    p.ladder_arm_ack_ns_=ros::Time::now().toNSec();
    p.ladder_tracker_executing_=true;p.replanLadderTimer(ros::WallTimerEvent());
    require(p.replan_ladder_.unserved<0.,"certified execution counted as unsigned idle");
    p.ladder_tracker_executing_=false;p.replanLadderTimer(ros::WallTimerEvent());
    require(p.replan_ladder_.unserved>=0. && !p.replan_ladder_.named,"watchdog did not arm on physical idle");
    p.replan_ladder_.unserved-=1.001;p.replan_ladder_.forced-=1.001;
    p.replanLadderTimer(ros::WallTimerEvent());
    for (int i=0;i<50 && !saw(" state=waiting_for_signed_trajectory ");++i){ros::spinOnce();ros::WallDuration(.002).sleep();}
    require(saw(" state=waiting_for_signed_trajectory ") && !p.plan_running_ && !p.plan_requested_,
            "one-second genuine named idle requires no invented solver");
    p.replan_ladder_.forced-=2.001;p.replanLadderTimer(ros::WallTimerEvent());
    require(p.replan_ladder_.stage==ReplanLadder::LowerSpeed && p.plan_requested_,"three-second watchdog did not escalate");
    nextQuery(ReplanLadder::LowerSpeed);
    require(!p.ladder_last_signed_ns_,"watchdog supplied an unreviewed motion");
    std::cout<<"LADDER_WATCHDOG tag="<<tag<<" stale_ack_rejected=1 existing_execution_excluded=1"
             <<" one_second_named=1 three_second_actual_query="<<delivered<<" signed=0"<<std::endl;
  }
  void run(std::istream& in,std::istream& settings) {
    std::string tag,token;bool repair,was_running,has_r1;
    uint64_t seq,stamp,raw,audit,owner,epoch,measurement,reference;
    double peak;
    in>>tag>>seq>>stamp>>raw>>audit>>owner>>epoch>>repair>>measurement>>reference>>peak>>token>>was_running;
    auto q=vec(in),dq=vec(in),goal=vec(in),xyz=vec(in,3),quat=vec(in,4);
    in>>has_r1;auto qr=vec(in),mask=vec(in);
    RepairPrefixSelection pref;in>>pref.session>>pref.revision>>pref.prefix_s>>pref.brake_dt_s>>pref.brake_steps;
    auto accel=vec(in);pref.acceleration.assign(accel.data(),accel.data()+7);
    std::string wire;std::getline(in,wire);std::getline(in,wire);require(wire.size()>150,"missing final wire");
    p.has_reference_=true;p.latest_reference_.points=readPath(in);
    const auto prior=readPath(in);
    p.dof_=7;p.joint_names_={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    std::string source;uint64_t key=0;double horizon=0.;
    settings>>source>>key>>p.num_intervals_>>horizon;
    require(tag==source && seq==key && p.num_intervals_>0 && horizon>0.,"archived solver settings identify a different receipt");
    p.dt_=horizon/p.num_intervals_;
    p.q_min_=vec(settings);p.q_max_=vec(settings);p.velocity_limits_=vec(settings);
    p.acceleration_limits_=vec(settings);p.latest_executed_command_=vec(settings);
    p.mode_epoch_=p.plan_mode_epoch_=epoch;p.plan_sequence_=owner+(was_running?1:0);
    p.plan_running_=was_running;p.waiting_for_cdf_=was_running;
    p.terminal_retention_enabled_=true;p.terminal_goal_valid_=true;p.terminal_goal_revision_=1;
    p.terminal_goal_.translation()=xyz;p.terminal_goal_.linear()=Eigen::Quaterniond(quat[3],quat[0],quat[1],quat[2]).toRotationMatrix();
    p.unified_monitor_enabled_=true;p.final_failure_recovery_enabled_=true;p.replan_ladder_enabled_=true;p.liveness_watchdog_enabled_=true;
    p.repair_mode_=p.plan_repair_mode_=repair;p.repair_observation_phase_=true;p.repair_hold_initialization_enabled_=true;
    p.repair_executable_view_enabled_=true;p.repair_prefix_binding_enabled_=true;p.repair_executable_settings_.prefixes={pref.prefix_s};
    p.repair_executable_settings_.acceleration=accel;p.repair_executable_settings_.brake_dt=pref.brake_dt_s;
    p.repair_executable_settings_.max_brake_steps=pref.brake_steps;p.latest_prefix_selection_=p.plan_prefix_selection_=pref;
    p.primitive_observation_guard_enabled_=true;p.cdf_slack_enabled_=false;p.has_joint_state_=true;
    p.latest_joint_state_.name=p.latest_reference_.joint_names=p.joint_names_;
    p.latest_joint_state_.header.stamp=time(measurement);p.latest_reference_.header.stamp=time(reference);
    p.latest_joint_state_.position.assign(q.data(),q.data()+7);p.latest_joint_state_.velocity.assign(dq.data(),dq.data()+7);
    p.latest_observation_token_=p.plan_observation_token_=token;
    p.latest_single_waypoint_q_=qr;p.latest_single_waypoint_joint_mask_=mask;p.latest_single_waypoint_active_=p.has_single_waypoint_q_=has_r1;
    p.latest_frontier_.active=has_r1;p.latest_frontier_.frontier_weight_scale=p.latest_frontier_.qvis_weight_scale=has_r1?1.:0.;
    p.latest_frontier_.q=qr;p.latest_frontier_.joint_mask=mask;
    p.repair_no_progress_.observe(q);p.final_vbc_no_progress_.progress.observe(q);p.selectRepairTargetLocked();
    if (repair && (seq==101 || seq==67)) {
      auto& counter=p.final_vbc_no_progress_.progress;counter.counts[counter.active.target]=RepairNoProgress::max_failures;
      p.candidate_replacement_trigger_pending_=true;p.candidate_replacement_epoch_=epoch;
      p.candidate_replacement_trigger_observation_token_=token;
      p.candidate_replacement_trigger_deadline_=time(stamp)+ros::Duration(1.);
      p.candidate_replacement_trigger_wall_deadline_=ros::WallTime::now()+ros::WallDuration(1.25);
    }
    std::string err;const std::string urdf=std::getenv("CARE_H1_GEOMETRY");
    require(p.primitive_observation_guard_.initialize(urdf+"/Arm.urdf",urdf+"/Arm_with_self_filter_collision.urdf",
        "base_link",p.joint_names_,{"base_link","link1"},&err),err);
    p.force_vbc_bootstrap_pub_=nh.advertise<std_msgs::Bool>("bootstrap",4);
    p.summary_pub_=nh.advertise<std_msgs::String>("summary",4);
    p.local_r1_handoff_pub_=nh.advertise<std_msgs::String>("r1",4);
    p.replacement_task_disposition_pub_=nh.advertise<std_msgs::String>("disposition",4);
    p.witness_request_pub_=nh.advertise<care_collision_cdf::CollisionCDFWitnessRequest>("witness",4);
    p.query_trajectory_pub_=nh.advertise<trajectory_msgs::JointTrajectory>("query",4);
    listener=nh.subscribe<trajectory_msgs::JointTrajectory>("query",4,[this](const trajectory_msgs::JointTrajectoryConstPtr& m){delivered=m->header.stamp.toNSec();});
    state_listener=nh.subscribe<std_msgs::String>("disposition",16,[this](const std_msgs::StringConstPtr& m){states.push_back(m->data);});
    for(int i=0;i<100 && (!p.query_trajectory_pub_.getNumSubscribers() || !p.replacement_task_disposition_pub_.getNumSubscribers());++i)
      ros::WallDuration(.003).sleep();
    require(p.query_trajectory_pub_.getNumSubscribers(),"private query topic not connected");
    p.ladder_raw_peaks_[raw]=peak;p.final_failure_recovery_.offer(raw,owner,1,epoch);
    MonitorStartRefusal::Q start;std::copy_n(q.data(),7,start.begin());
    std::vector<double> shape{repair?pref.prefix_s:0.};
    for (const auto& point:prior) {
      shape.push_back(point.time_from_start.toSec());
      for(int j=0;j<7;++j)shape.push_back(point.positions[j]-prior.front().positions[j]);
      shape.insert(shape.end(),point.velocities.begin(),point.velocities.end());
      shape.insert(shape.end(),point.accelerations.begin(),point.accelerations.end());
    }
    p.monitor_start_refusal_.offer(raw,1,epoch,start,shape);
    ros::Time::setNow(time(stamp));
    const double t=ros::SteadyTime::now().toSec();
    auto msg=boost::make_shared<std_msgs::String>();msg->data=wire;p.finalVerificationCallback(msg);
    require(p.replan_ladder_.stage==ReplanLadder::LowerSpeed && p.plan_requested_,tag+" did not schedule changed input");
    if (!repair) require(!p.monitor_start_refusal_.offer(raw+1,1,epoch,start,shape),"identical denied path escaped");
    p.timerCallback(ros::TimerEvent());
    for(int i=0;i<120 && !delivered;++i){ros::spinOnce();ros::WallDuration(.002).sleep();}
    const double elapsed=ros::SteadyTime::now().toSec()-t;
    require(delivered && delivered==p.current_query_stamp_.toNSec() && p.plan_running_ && p.waiting_for_cdf_ &&
            p.final_failure_recovery_.waiting.empty() && p.replan_ladder_.plan==p.plan_sequence_,
            tag+" #"+std::to_string(seq)+" missing real first CDF, state="+p.plan_request_reason_);
    require(p.plan_frontier_.ladder_speed_limit<=peak*.5+1e-9 && elapsed<(repair?2.:1.),"late or unchanged speed limit");
    require(!p.replacementTerminalLocked() && p.ladder_last_signed_ns_==0,"invented termination or signature");
    require(saw(" state=replan_lower_speed "),"the initial named recovery state did not reach the consumer");
    std::cout<<"OBSERVED tag="<<tag<<" seq="<<seq<<" source_raw="<<raw<<" source_audit="<<audit
        <<" initial_map_ns="<<p.ladder_recent_map_ns_<<" elapsed_wall_s="<<elapsed<<" query="<<delivered
        <<" step=1 cap_rad_s="<<p.plan_frontier_.ladder_speed_limit<<" plan="<<p.plan_sequence_
        <<" original_trigger_still_owned="<<p.candidate_replacement_trigger_pending_<<" signed=0"<<std::endl;
    if(tag=="c617g2empty1retry1" || (tag=="c617g2empty2retry1" && seq==81))
      exerciseStages(tag,has_r1 && repair);
    if(tag=="c617g2empty3retry2") exerciseWatchdog(tag);
  }
};
}

int main(int argc,char** argv) {
  const char* master=std::getenv("CARE_COMPONENT_MASTER"),*active=std::getenv("ROS_MASTER_URI");
  if(!master || !active || std::string(active)!=master || std::string(master).find("http://127.0.0.1:")!=0 ||
      !std::getenv("CARE_H1_INPUT") || !std::getenv("CARE_H1_CASE_SETTINGS") || !std::getenv("CARE_H1_GEOMETRY"))return 2;
  ros::init(argc,argv,"replan_ladder_fixture",ros::init_options::AnonymousName);ros::NodeHandle master_lifetime;
  try {
    std::ifstream input(std::getenv("CARE_H1_INPUT")),settings(std::getenv("CARE_H1_CASE_SETTINGS"));std::string entry;int count=0;
    while(input>>entry) {if(entry!="CASE")throw std::runtime_error("bad case delimiter");
      egocentric_arm_planner::KnownGroundFixture test;test.run(input,settings);++count;}
    if(count!=9)throw std::runtime_error("missing one of the nine independently replayed cases");
  } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
