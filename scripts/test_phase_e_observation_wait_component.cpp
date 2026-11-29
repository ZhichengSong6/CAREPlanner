#include "egocentric_arm_planner/local_sparse_scp_planner.hpp"

#include <boost/make_shared.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace egocentric_arm_planner {
struct KnownGroundFixture {
  LocalSparseSCPPlanner p;
  ros::NodeHandle n;
  unsigned seq=0;
  std::uint64_t plan=0, epoch=0, stamp=0, measured=0, reference=0, retired=0, refreshed=0;
  std::string token;
  Eigen::VectorXd q,dq,goal,after_q,after_dq;
  bool enabled;
  ros::Subscriber subscriber;
  std::uint64_t observed_query=0;
  static void expect(bool yes,const std::string& reason) {
    if(!yes) throw std::runtime_error(reason);
  }
  static Eigen::VectorXd vector(std::istream& input,int dim=7) {
    Eigen::VectorXd out(dim);
    for(int i=0;i<dim;++i) expect(bool(input>>out[i]),"incomplete numeric source record");
    return out;
  }
  static ros::Time when(std::uint64_t ns) { ros::Time t;t.fromNSec(ns);return t; }
  explicit KnownGroundFixture(bool on):enabled(on) {
    p.final_failure_recovery_enabled_=true;p.final_failure_observation_overlap_=on;
    p.repair_mode_=true;p.repair_observation_phase_=true;p.mode_epoch_=3;
    p.terminal_retention_enabled_=true;p.terminal_goal_valid_=true;p.terminal_goal_revision_=1;
    p.repair_executable_view_enabled_=true;p.repair_hold_initialization_enabled_=true;
    p.primitive_observation_guard_enabled_=true;p.cdf_slack_enabled_=false;
    p.num_intervals_=20;p.dt_=.05;p.dof_=7;
    p.joint_names_={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    p.q_min_=Eigen::VectorXd::Constant(7,-3.);p.q_max_=Eigen::VectorXd::Constant(7,3.);
    p.velocity_limits_=Eigen::VectorXd::Constant(7,1.);
    p.acceleration_limits_=Eigen::VectorXd::Constant(7,.5);
    p.repair_executable_settings_.acceleration=p.acceleration_limits_;
    p.repair_executable_settings_.prefixes={.25};
    const std::string geom=std::getenv("CARE_G3_GEOMETRY");
    std::string error;
    expect(p.primitive_observation_guard_.initialize(geom+"/Arm.urdf",geom+"/Arm_with_self_filter_collision.urdf",
        "base_link",p.joint_names_,{"base_link","link1"},&error),"FK initialization "+error);
    p.summary_pub_=n.advertise<std_msgs::String>("summary",4);
    p.force_vbc_bootstrap_pub_=n.advertise<std_msgs::Bool>("bootstrap",4);
    p.witness_request_pub_=n.advertise<care_collision_cdf::CollisionCDFWitnessRequest>("witness",2);
    p.query_trajectory_pub_=n.advertise<trajectory_msgs::JointTrajectory>("query",2);
    p.local_r1_handoff_pub_=n.advertise<std_msgs::String>("handoff",3);
    p.candidate_replacement_trigger_pub_=n.advertise<std_msgs::String>("trigger",3);
    subscriber=n.subscribe<trajectory_msgs::JointTrajectory>("query",2,
        [this](const trajectory_msgs::JointTrajectoryConstPtr& msg){observed_query=msg->header.stamp.toNSec();});
    const auto until=ros::WallTime::now()+ros::WallDuration(1.);
    while(p.query_trajectory_pub_.getNumSubscribers()==0 && ros::WallTime::now()<until)
      ros::WallDuration(.005).sleep();
    expect(p.query_trajectory_pub_.getNumSubscribers()>0,"no private subscriber for real outgoing query");
  }
  void state() {
    p.has_joint_state_=true;p.has_reference_=true;
    p.latest_joint_state_.header.stamp=when(measured);p.latest_joint_state_.name=p.joint_names_;
    p.latest_joint_state_.position.assign(q.data(),q.data()+7);
    p.latest_joint_state_.velocity.assign(dq.data(),dq.data()+7);
    p.latest_reference_.header.stamp=when(reference);p.latest_reference_.joint_names=p.joint_names_;
    trajectory_msgs::JointTrajectoryPoint start,end;
    start.positions.assign(q.data(),q.data()+7);start.velocities.assign(7,0.);
    end=start;end.positions.assign(goal.data(),goal.data()+7);end.time_from_start=ros::Duration(4.);
    p.latest_reference_.points={start,end};
    p.repair_no_progress_.observe(q);p.final_vbc_no_progress_.progress.observe(q);
    p.selectRepairTargetLocked();
  }
  void verify(const std::string& wire) {
    auto msg=boost::make_shared<std_msgs::String>();msg->data=wire;
    std::istringstream f(wire);
    std::string word;
    FinalFailureRecovery::Fields fields;
    while(f>>word) {
      const auto eq=word.find('=');if(eq!=std::string::npos)fields[word.substr(0,eq)]=word.substr(eq+1);
    }
    const auto raw=std::stoull(fields.at("raw_candidate_stamp_ns"));
    const auto audit=std::stoull(fields.at("audited_trajectory_stamp_ns"));
    p.final_failure_recovery_.offer(raw,plan,1,epoch);
    p.latest_observation_token_=token;
    ros::Time::setNow(when(stamp));state();
    if(seq==67) {
      auto& counter=p.final_vbc_no_progress_.progress;
      counter.counts[counter.active.target]=RepairNoProgress::max_failures;
      p.candidate_replacement_trigger_pending_=true;p.candidate_replacement_epoch_=p.mode_epoch_;
      p.candidate_replacement_trigger_observation_token_=token;
      p.candidate_replacement_trigger_deadline_=when(retired);
      p.candidate_replacement_trigger_wall_deadline_=ros::WallTime::now()+ros::WallDuration(2.);
    }
    auto t0=ros::SteadyTime::now();
    p.finalVerificationCallback(msg);
    if(seq==67) {
      p.timerCallback(ros::TimerEvent());
      expect(!p.plan_running_ && p.candidate_replacement_trigger_pending_ && !p.current_query_stamp_.toNSec(),
             "an overlapping task preempted a real replacement lease");
      // Original trigger held the legacy planning channel for >0.6 s wall clock.
      ros::WallDuration(.644).sleep();
      ros::Time::setNow(when(retired));measured=refreshed;q=after_q;dq=after_dq;
      p.latest_joint_state_.header.stamp=when(measured);
      p.latest_joint_state_.position.assign(q.data(),q.data()+7);
      p.latest_joint_state_.velocity.assign(dq.data(),dq.data()+7);
    }
    p.timerCallback(ros::TimerEvent());
    if(!enabled) {
      expect(!p.final_failure_recovery_.last_started_plan && p.final_failure_recovery_.waiting.size()==1,
             "disabled baseline unexpectedly began the task-direction search");
      std::cout<<"OBSERVED seq="<<seq<<" enabled=0 actual_cdf=0"<<std::endl;
      return;
    }
    const auto send=ros::SteadyTime::now()-t0;
    for(int i=0;i<100 && !observed_query;++i) {ros::spinOnce();ros::WallDuration(.002).sleep();}
    expect(p.plan_frontier_.observation_wait.raw==raw && p.plan_frontier_.observation_wait.audit==audit,
           "overlap did not keep actual failed raw/audit");
    expect(p.waiting_for_cdf_ && p.current_query_stamp_.toNSec()==observed_query &&
           p.final_failure_recovery_.last_started_plan && p.final_failure_recovery_.waiting.empty() &&
           send.toSec()<2.,"no actual published CDF request within two seconds");
    expect(p.plan_observation_token_==token && p.latest_observation_token_==token,"R1 visibility token changed");
    expect((p.plan_q_bar_.col(0)-q).norm()<1e-9 &&
           (p.plan_q_bar_.col(p.num_intervals_)-q).lpNorm<Eigen::Infinity>()>.001,"no real motion seed");
    const auto& req=p.current_witness_request_;
    for (const auto& g:p.plan_frontier_.observation_wait.witnesses) {
      bool task=false,brake=false;
      for(std::size_t i=0;i<req.original_timestep.size();++i) {
        Eigen::Vector3d point(req.point_flat[3*i],req.point_flat[3*i+1],req.point_flat[3*i+2]);
        if((point-g.point).lpNorm<Eigen::Infinity>()>1e-5)continue;
        if(req.original_timestep[i]<=p.num_intervals_)task=true;else brake=true;
      }
      expect(task && brake,"true rejected cell missing in task or executable-prefix query");
    }
    if(seq==67)expect(p.final_vbc_no_progress_.progress.blocked(),"original direction failure ledger lost");
    FinalFailureRecovery::Failure e;e.raw=raw;e.audit=audit;e.owner={plan,1,epoch,false};e.gate="vbc";e.result="unsafe";
    auto stale=fields;stale["vbc_evidence"]="{}";p.offerObservationWaitTaskLocked(e,stale);
    expect(!p.waiting_task_.raw,"invalid evidence created a trial");
    ++e.audit;p.offerObservationWaitTaskLocked(e,fields);
    expect(!p.waiting_task_.raw,"a different audited trajectory authorized overlap");--e.audit;
    p.offerObservationWaitTaskLocked(e,fields);expect(!p.waiting_task_.raw,"unchanged evidence bought another trial");
    const auto original_failures=p.repair_no_progress_.failures();
    const auto direction_failures=p.final_vbc_no_progress_.progress.failures();
    p.abortPlan("cdf_wait_timeout");
    expect(!p.plan_running_ && !p.waiting_for_cdf_ &&
           p.repair_no_progress_.failures()==original_failures &&
           p.final_vbc_no_progress_.progress.failures()==direction_failures &&
           p.repair_observation_phase_ && p.latest_observation_token_==token,
           "task-direction failure changed the original R1 failure budget or observation identity");
    p.latest_observation_token_="different_after_dispatch";
    expect(!p.observationWaitCurrentLocked(p.plan_frontier_.observation_wait),"retired token can publish");
    std::cout<<"OBSERVED seq="<<seq<<" enabled=1 owner_plan="<<plan<<" actual_cdf="<<observed_query
             <<" elapsed_wall_s="<<send.toSec()<<" goal="<<p.plan_frontier_.observation_wait.goal
             <<" witnesses="<<p.plan_frontier_.observation_wait.witnesses.size()
             <<" span_rad="<<(p.plan_q_bar_.col(p.num_intervals_)-q).lpNorm<Eigen::Infinity>()
             <<" source_raw="<<raw<<" source_audit="<<audit<<" token="<<token<<" signed=0"<<std::endl;
  }
  void run(const std::vector<std::string>& lines) {
    for(const auto& row:lines) {
      std::istringstream s(row);std::string tag;s>>tag;
      if(tag=="CASE")s>>seq>>plan>>epoch>>stamp>>measured>>reference>>token;
      else if(tag=="STATE") {
        q=vector(s);dq=vector(s);goal=vector(s);p.terminal_goal_.translation()=vector(s,3);
        Eigen::VectorXd xyzw=vector(s,4);
        p.terminal_goal_.linear()=Eigen::Quaterniond(xyzw[3],xyzw[0],xyzw[1],xyzw[2]).toRotationMatrix();
      } else if(tag=="TARGET") {
        s>>p.latest_vbc_obligation_id_;p.latest_vbc_obligation_points_={vector(s,3)};
        p.latest_single_waypoint_q_=vector(s);p.latest_single_waypoint_joint_mask_=vector(s);
        p.has_single_waypoint_q_=true;p.latest_single_waypoint_active_=true;
      } else if(tag=="RETIRE") {s>>retired>>refreshed;after_q=vector(s);after_dq=vector(s);}
      else if(tag=="FINAL")verify(row.substr(6));
    }
  }
};
}

int main(int argc,char** argv) {
  const auto* master=std::getenv("CARE_COMPONENT_MASTER");
  const auto* current=std::getenv("ROS_MASTER_URI");
  if(!master || !current || std::string(master)!=current || std::string(master).find("http://127.0.0.1:")!=0 ||
     !std::getenv("CARE_G3_SOURCE") || !std::getenv("CARE_G3_GEOMETRY"))return 2;
  ros::init(argc,argv,"observation_wait_component",ros::init_options::AnonymousName);
  try {
    std::ifstream source(std::getenv("CARE_G3_SOURCE"));std::string line;
    std::vector<std::vector<std::string>> cases;
    while(std::getline(source,line)) {
      if(line.compare(0,5,"CASE ")==0)cases.emplace_back();
      if(cases.empty())throw std::runtime_error("expected real incident");
      cases.back().push_back(line);
    }
    if(cases.size()!=2)throw std::runtime_error("expected both historical L2 misses");
    for(const auto& c:cases)for(bool enabled:{false,true}) {
      egocentric_arm_planner::KnownGroundFixture fixture(enabled);fixture.run(c);
    }
  } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
  return 0;
}
