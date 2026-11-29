// Link the exact production manager object. The fixture alone uses -fno-access-control.
#include <pinocchio/fwd.hpp>
#include <egocentric_arm_planner/trajectory_execution_manager.hpp>
#include <boost/make_shared.hpp>
#include <iostream>
#include <stdexcept>

int main(int argc,char**argv) {
  if (argc!=3) return 2;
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
}
