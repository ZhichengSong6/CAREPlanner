#include "egocentric_arm_planner/local_sparse_scp_planner.hpp"

#include <boost/make_shared.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace egocentric_arm_planner {
struct KnownGroundFixture {
  LocalSparseSCPPlanner planner;
  ros::NodeHandle node;
  ros::Subscriber query_sub;
  std::uint64_t observed=0;
  trajectory_msgs::JointTrajectory delivered;
  static void require(bool value,const std::string& reason) {
    if(!value)throw std::runtime_error(reason);
  }
  static ros::Time at(std::uint64_t stamp) {ros::Time t; t.fromNSec(stamp);return t;}
  static Eigen::VectorXd vector(std::istream& in,int n=7) {
    Eigen::VectorXd x(n);for(int i=0;i<n;++i)require(bool(in>>x[i]),"incomplete source vector");return x;
  }
  void exerciseClearanceReceipt(const std::string& wire) {
    auto& p=planner;auto& ledger=p.monitor_start_refusal_;
    ledger=MonitorStartRefusal(); // Separate receipt-routing exercise from the historical #91 replay.
    std::map<std::string,std::string> f;std::istringstream fields(wire);std::string word;
    while(fields>>word) {const auto pos=word.find('=');if(pos!=std::string::npos)f[word.substr(0,pos)]=word.substr(pos+1);}
    require(f.at("safety_gate")=="vbc" && f.at("unified_check")=="tracking_clearance" && f.at("seq")=="34",
            "missing original independent clearance-only receipt");
    const auto raw=std::stoull(f.at("raw_candidate_stamp_ns")),audit=std::stoull(f.at("audited_trajectory_stamp_ns"));
    MonitorStartRefusal::Receipt r;
    std::string start=f.at("start_q");std::replace(start.begin(),start.end(),',',' ');std::istringstream qs(start);
    for(double& q:r.start)require(bool(qs>>q),"bad original start");
    r.map=std::stoull(f.at("map_stamp_ns"));r.has_point=true;r.cell=f.at("blocker_cell");r.blocker=f.at("blocker");
    std::string point=f.at("blocker_point_m");std::replace(point.begin(),point.end(),',',' ');std::istringstream xyz(point);
    for(double& x:r.point) require(bool(xyz>>x),"bad archived witness");
    const auto goal=p.finalFailureGoalLocked(),epoch=p.mode_epoch_;const auto& token=p.latest_observation_token_;
    const std::vector<double> prior{0.,.125,0.},alt{0.,.0625,0.};
    require(ledger.offer(1,goal,epoch,r.start,prior) && ledger.candidateDenied(goal,1,2,"fixture_prior",r).raw,
            "could not set up an isolated earlier monitor veto");
    require(!ledger.offer(3,goal,epoch,r.start,prior) && ledger.beginSlower(goal,epoch,token,r.start,.125,.25),
            "failed to establish controlled retry owner");
    const auto msg=boost::make_shared<std_msgs::String>();msg->data=wire;
    p.monitorRefusalReceipt(msg,false);
    require(ledger.retry().level==1,"unowned pure tracking clearance consumed an attempt");
    require(ledger.offer(raw,goal,epoch,r.start,alt,1),"could not register the receipt's raw as the fixture alternate");
    p.monitorRefusalReceipt(msg,false);
    require(ledger.retry().level==2 && ledger.retry().cap==.03125 && !ledger.paused,"matching clearance did not spend exactly one trial");
    p.monitorRefusalReceipt(msg,false);
    require(ledger.retry().level==2 && !ledger.paused,"duplicate pure clearance consumed both attempts");
    std::cout<<"OBSERVED routing=clearance_only original_seq=34 raw="<<raw<<" audit="<<audit
             <<" real_unmodified_wire=1 owner_fixture=1 unowned_level=1 owned_level=2 repeat_level=2 signed=0"<<std::endl;
  }
  void run(bool on,std::istream& data) {
    auto& p=planner;
    std::uint64_t failure_time=0, measured=0, ref=0, raw=0,audit=0,owner=0,duplicate=0;
    int obligation=0;
    std::string token,session,veto,clearance;
    Eigen::VectorXd q,dq,goal,position,quaternion,q_vis,mask,cell;
    Eigen::MatrixXd original(21,22);
    std::string header;data>>header>>failure_time>>duplicate>>measured>>ref>>raw>>audit>>owner>>p.mode_epoch_>>token
        >>p.latest_frontier_.active>>p.visibility_frontier_horizon_step_>>p.latest_frontier_.frontier_weight_scale>>p.latest_frontier_.qvis_weight_scale;
    require(header=="CONTEXT","missing real #91 identity");
    q=vector(data);dq=vector(data);goal=vector(data);position=vector(data,3);quaternion=vector(data,4);
    data>>obligation;cell=vector(data,3);q_vis=vector(data);mask=vector(data);
    RepairPrefixSelection prefix; data>>prefix.session>>prefix.revision>>prefix.prefix_s>>prefix.brake_dt_s>>prefix.brake_steps;
    const Eigen::VectorXd accel=vector(data);prefix.acceleration.assign(accel.data(),accel.data()+7);
    for(int i=0;i<21;++i)original.row(i)=vector(data,22).transpose();
    std::getline(data,veto);std::getline(data,veto);require(veto.size()>100,"incomplete original final verification wire");
    std::getline(data,clearance);
    p.num_intervals_=20;p.dt_=.05;p.dof_=7;
    p.joint_names_={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    p.q_min_=Eigen::VectorXd::Constant(7,-3.);p.q_max_=Eigen::VectorXd::Constant(7,3.);
    p.velocity_limits_=Eigen::VectorXd::Constant(7,1.);p.acceleration_limits_=accel;
    p.terminal_retention_enabled_=true;p.terminal_goal_valid_=true;p.terminal_goal_revision_=1;
    p.terminal_goal_.translation()=position;
    p.terminal_goal_.linear()=Eigen::Quaterniond(quaternion[3],quaternion[0],quaternion[1],quaternion[2]).toRotationMatrix();
    p.unified_monitor_enabled_=true;p.monitor_duplicate_replan_=on;p.final_failure_recovery_enabled_=true;
    p.repair_mode_=true;p.repair_observation_phase_=true;p.plan_repair_mode_=true;p.plan_mode_epoch_=p.mode_epoch_;
    p.repair_hold_initialization_enabled_=true;p.repair_executable_view_enabled_=true;p.repair_prefix_binding_enabled_=true;
    p.repair_executable_settings_.prefixes={prefix.prefix_s};p.repair_executable_settings_.acceleration=accel;
    p.repair_executable_settings_.brake_dt=prefix.brake_dt_s;p.repair_executable_settings_.max_brake_steps=prefix.brake_steps;
    p.plan_prefix_selection_=prefix;p.latest_prefix_selection_=prefix;
    p.plan_sequence_=owner+1;p.primitive_observation_guard_enabled_=true;p.cdf_slack_enabled_=false;
    p.latest_observation_token_=token;p.plan_observation_token_=token;p.latest_vbc_obligation_id_=obligation;
    p.latest_vbc_obligation_points_={cell};p.latest_single_waypoint_q_=q_vis;p.latest_single_waypoint_joint_mask_=mask;
    p.has_single_waypoint_q_=true;p.latest_single_waypoint_active_=true;
    ros::Time::setNow(at(failure_time));
    p.has_joint_state_=true;p.latest_joint_state_.header.stamp=at(measured);p.latest_joint_state_.name=p.joint_names_;
    p.latest_joint_state_.position.assign(q.data(),q.data()+7);p.latest_joint_state_.velocity.assign(dq.data(),dq.data()+7);
    p.has_reference_=true;p.latest_reference_.header.stamp=at(ref);p.latest_reference_.joint_names=p.joint_names_;
    trajectory_msgs::JointTrajectoryPoint a,b;a.positions.assign(q.data(),q.data()+7);a.velocities.assign(7,0.);b=a;
    b.positions.assign(goal.data(),goal.data()+7);b.time_from_start=ros::Duration(4);p.latest_reference_.points={a,b};
    p.repair_no_progress_.observe(q);p.final_vbc_no_progress_.progress.observe(q);p.selectRepairTargetLocked();
    std::string error;const std::string geometry=std::getenv("CARE_G2_GEOMETRY");
    require(p.primitive_observation_guard_.initialize(geometry+"/Arm.urdf",geometry+"/Arm_with_self_filter_collision.urdf",
        "base_link",p.joint_names_,{"base_link","link1"},&error),error);
    p.summary_pub_=node.advertise<std_msgs::String>("summary",4);
    p.force_vbc_bootstrap_pub_=node.advertise<std_msgs::Bool>("bootstrap",4);
    p.witness_request_pub_=node.advertise<care_collision_cdf::CollisionCDFWitnessRequest>("witness",2);
    p.query_trajectory_pub_=node.advertise<trajectory_msgs::JointTrajectory>("query",2);
    p.local_r1_handoff_pub_=node.advertise<std_msgs::String>("handoff",2);
    p.candidate_replacement_trigger_pub_=node.advertise<std_msgs::String>("trigger",2);
    query_sub=node.subscribe<trajectory_msgs::JointTrajectory>("query",2,[this](const trajectory_msgs::JointTrajectoryConstPtr& msg){observed=msg->header.stamp.toNSec();delivered=*msg;});
    for(int i=0;i<200 && !p.query_trajectory_pub_.getNumSubscribers();++i)ros::WallDuration(.005).sleep();
    require(p.query_trajectory_pub_.getNumSubscribers()>0,"no private native query subscriber");
    Eigen::MatrixXd qs=original.leftCols(7).transpose(), us=original.block(1,7,20,7).transpose();
    p.plan_previous_command_=original.block(0,7,1,7).transpose();
    MonitorStartRefusal::Q start{};std::copy_n(q.data(),7,start.begin());
    // The rejected raw is the pose/velocity/acceleration wire, not the downstream rebased signed shape.
    std::vector<double> shape{prefix.prefix_s};
    for(int i=0;i<21;++i) {
      shape.push_back(original(i,21)*1.e-9);
      for(int j=0;j<7;++j)shape.push_back(original(i,j)-original(0,j));
      for(int j=7;j<21;++j)shape.push_back(original(i,j));
    }
    require(p.monitor_start_refusal_.offer(raw,1,p.mode_epoch_,start,shape),"archive raw registration failed");
    p.final_failure_recovery_.offer(raw,owner,1,p.mode_epoch_);
    auto wire=boost::make_shared<std_msgs::String>();wire->data=veto;p.finalVerificationCallback(wire);
    require(p.monitor_start_refusal_.pending_reason=="monitor_infeasible","exact #91 veto was not accepted");
    ros::Time::setNow(at(duplicate));
    care_collision_cdf::CollisionCDFConstraintBatch batch;
    require(!p.publishCandidateTrajectory(qs,us,"base_link",token,batch,qs,us,{}),"duplicate was published");
    if(!on) {
      require(p.monitor_start_refusal_.paused && !p.plan_requested_ &&
              p.plan_request_reason_=="rejected_candidate_duplicate","legacy duplicate did not suppress requests");
      std::cout<<"OBSERVED enabled=0 duplicate_held=1 actual_cdf=0 source_raw="<<raw<<std::endl;return;
    }
    require(!p.monitor_start_refusal_.paused && p.plan_requested_ && p.monitor_start_refusal_.retry().raw==raw &&
            p.monitor_start_refusal_.retry().audit==audit && p.plan_request_reason_=="monitor_refused_lower_speed",
            "actual rejected duplicate did not schedule an alternate");
    const double cap=p.monitor_start_refusal_.retry().cap;
    auto t0=ros::SteadyTime::now();
    p.timerCallback(ros::TimerEvent());
    for(int i=0;i<100 && !observed;++i) {ros::spinOnce();ros::WallDuration(.002).sleep();}
    const double elapsed=(ros::SteadyTime::now()-t0).toSec();
    if(!p.plan_running_ || !p.waiting_for_cdf_ || !observed)std::cerr<<"CDF state running="<<p.plan_running_<<" requested="<<p.plan_requested_<<" wait="<<p.waiting_for_cdf_<<" reason="<<p.plan_request_reason_<<" block="<<p.plan_block_timing_.current().reason<<" token="<<p.latest_observation_token_<<" retry="<<p.monitor_start_refusal_.pending_reason<<" native="<<p.current_query_stamp_.toNSec()<<" received="<<observed<<std::endl;
    require(p.plan_running_ && p.waiting_for_cdf_ && observed>0 && p.current_query_stamp_.toNSec()==observed &&
            p.final_failure_recovery_.waiting.empty() && elapsed<2.,"no fresh native CDF query within two seconds");
    require(p.plan_frontier_.monitor_retry.raw==raw && p.plan_observation_token_==token &&
            p.plan_mode_epoch_==p.mode_epoch_ && p.finalFailureGoalLocked()==1,"wrong planning state");
    const auto speed=p.plan_u_bar_.cwiseAbs().maxCoeff();
    const auto span=(p.plan_q_bar_.colwise()-q).cwiseAbs().maxCoeff();
    require(speed<=cap+1.e-9 && span>.001,"native CDF seed did not change or exceeds lower limit");
    if(const char* output=std::getenv("CARE_G2_QUERY_WIRE")) {
      std::ofstream file(output);
      file<<std::setprecision(17);
      require(delivered.points.size()>=21 && delivered.joint_names==p.joint_names_,"incomplete real query");
      for(const auto& knot:delivered.points) {
        require(knot.positions.size()==7 && knot.velocities.size()==7,"missing query state");
        file<<knot.time_from_start.toNSec();
        for(double v:knot.positions)file<<" "<<v;
        for(double v:knot.velocities)file<<" "<<v;
        file<<"\n";
      }
      require(bool(file),"could not export actual native CDF query");
    }
    // Safe fallback when an alternate has no solution. The selected failure is controlled, not an observed #91 outcome.
    p.abortPlan("fixture_capped_solver_no_solution");
    require(!p.plan_running_ && !p.plan_requested_ && p.monitor_start_refusal_.paused &&
            p.plan_request_reason_=="monitor_refused_wait_new_evidence","unsolved retry was not bounded");
    p.requestPlanLocked("smooth_handoff_repair");
    require(!p.plan_requested_ && !p.replacementTerminalLocked(),"a timer released hold or invented a terminal");
    std::cout<<"OBSERVED enabled=1 duplicate_held=1 actual_cdf="<<observed<<" goal=1 epoch="<<p.mode_epoch_
             <<" token="<<token<<" source_raw="<<raw<<" source_audit="<<audit<<" cell="<<p.monitor_start_refusal_.retry().cell
             <<" cap_rad_s="<<cap<<" query_peak_rad_s="<<speed<<" query_span_rad="<<span<<" elapsed_wall_s="<<elapsed
             <<" unresolved_hold="<<p.plan_request_reason_<<" signed=0"<<std::endl;
    exerciseClearanceReceipt(clearance);
  }
};
}

int main(int argc,char** argv) {
  const auto* master=std::getenv("CARE_COMPONENT_MASTER");const auto* current=std::getenv("ROS_MASTER_URI");
  if(!master || !current || std::string(master)!=current || std::string(master).find("http://127.0.0.1:")!=0 ||
     !std::getenv("CARE_G2_SOURCE") || !std::getenv("CARE_G2_GEOMETRY"))return 2;
  ros::init(argc,argv,"monitor_duplicate_component",ros::init_options::AnonymousName);
  ros::NodeHandle keep_master_alive;
  try {
    for(bool enabled:{false,true}) {
      std::ifstream source(std::getenv("CARE_G2_SOURCE"));
      egocentric_arm_planner::KnownGroundFixture fixture;fixture.run(enabled,source);
    }
  } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
