// Link the exact production manager object. The fixture alone uses -fno-access-control.
#include <pinocchio/fwd.hpp>
#include <egocentric_arm_planner/trajectory_execution_manager.hpp>
#include <boost/make_shared.hpp>
#include <iostream>
#include <stdexcept>

int main(int argc,char**argv) {
#ifdef H2_TERMINAL_MONITOR_FIXTURE
  if(argc!=4) return 2;
#else
  if(argc!=3) return 2;
#endif
  ros::init(argc,argv,"h2_speed_callback_fixture",ros::init_options::NoSigintHandler|ros::init_options::NoRosout);
  ros::Time::setNow(ros::Time(2,0));
  egocentric_arm_planner::TrajectoryExecutionManager m;
  m.joint_names_={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  m.unified_.load(argv[2],argv[1],m.joint_names_,.005);
  m.envelope_speed_cap_=true;
  m.has_active_trajectory_=true;
  m.active_execution_stamp_ns_=12345678;
  Eigen::VectorXd direction(7);direction<<.19,-.13,.22,.15,-.08,.18,-.27;
  const double ratio=m.unified_.maximumRatio(direction);
  unsigned n=0;
  auto feed=[&](double factor){
    auto state=boost::make_shared<sensor_msgs::JointState>();
    state->name=m.joint_names_;state->header.stamp=ros::Time(2,++n*1000000);
    state->position.assign(7,0.);state->velocity.resize(7);
    for(int i=0;i<7;++i) state->velocity[i]=direction[i]*(factor/ratio);
    m.jointStateCallback(state);
  };
  auto insist=[](bool cond){if(!cond) throw std::runtime_error("unexpected H2 production callback state");};
  feed(.99);insist(!m.measured_cap_fault_ && !m.measured_cap_exceedances_);
  feed(1.025);insist(!m.measured_cap_fault_ && m.measured_cap_exceedances_==1 && !m.execution_vbc_stop_stamp_ns_);
  feed(1.050001);insist(m.measured_cap_fault_ && m.measured_cap_exceedances_==2 &&
                         m.execution_vbc_stop_stamp_ns_==m.active_execution_stamp_ns_);
  feed(1.025);insist(m.measured_cap_fault_ && m.measured_cap_exceedances_==3);
  feed(0.0);insist(!m.measured_cap_fault_ && m.execution_vbc_stop_stamp_ns_==m.active_execution_stamp_ns_);
  m.envelope_speed_cap_=false;m.execution_vbc_stop_stamp_ns_=0;
  feed(1.08);insist(!m.measured_cap_fault_ && m.measured_cap_exceedances_==3 && !m.execution_vbc_stop_stamp_ns_);
  std::cout<<"physical_callback_checks 6 "<<m.measured_cap_exceedances_<<" 12345678\n";
#ifdef H2_TERMINAL_MONITOR_FIXTURE
  m.unified_.loadPhase(argv[3],argv[1],m.joint_names_);
  ros::NodeHandle local("~");
  m.velocity_command_pub_=local.advertise<std_msgs::Float64MultiArray>("zero_command",1);
  m.reference_state_pub_=local.advertise<sensor_msgs::JointState>("reference",1);
  m.summary_pub_=local.advertise<std_msgs::String>("summary",1);
  m.has_active_trajectory_=false;m.has_last_reference_=true;
  m.hold_last_reference_when_no_trajectory_=true;m.phased_reference_issued_=true;
  m.active_start_issued_=true;m.active_execution_stamp_ns_=87654321;
  m.active_trajectory_duration_s_=1.;m.active_trajectory_start_time_=ros::Time(1,0);
  m.stop_margins_["link1"]=.005;
  ros::Time::setNow(ros::Time(3,0));
  feed(0.);m.latest_joint_state_.header.stamp=ros::Time(3,0);
  insist(m.supervisesTerminalHold());
  m.executionTimerCallback(ros::TimerEvent{});
  insist(m.stop_state_.token==87654321 && !m.has_last_reference_ && !m.supervisesTerminalHold());
  std::cout<<"terminal_hold_missing_map_retired 87654321\n";
#endif
}
