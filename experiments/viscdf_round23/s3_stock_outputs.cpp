// ROS output-chain bench. Compile production tracker/MPC translation units
// with the friend declaration only; their native timers remain running.
#define CARE_STOP_LATCH_BENCH
#include <egocentric_arm_planner/trajectory_execution_manager.hpp>
#include <egocentric_arm_planner/velocity_qp_mpc_waypoint.hpp>
#include <class_loader/class_loader.hpp>
#include <controller_interface/controller_base.h>
#include <hardware_interface/robot_hw.h>
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <hardware_interface/joint_command_interface.h>
#include <ros/master.h>
#include <chrono>
#include <thread>
#include <fstream>
#include <atomic>

namespace egocentric_arm_planner {
struct StopLatchOutputBench {
  static void emit(TrajectoryExecutionManager& tracker,VelocityQPMPCWaypoint& mpc,double value,bool queued) {
    const auto v=Eigen::VectorXd::Constant(7,value);
    mpc.publishVelocity(v);tracker.publishVelocityCommand(v);
    tracker.publishReferenceState(Eigen::VectorXd::Zero(7),v);
    if(queued) {
      trajectory_msgs::JointTrajectoryPtr next(new trajectory_msgs::JointTrajectory);
      next->header.stamp=ros::Time::now();next->joint_names=tracker.joint_names_;
      trajectory_msgs::JointTrajectoryPoint a,b;a.positions.assign(7,0.);a.velocities.assign(7,0.);
      a.time_from_start=ros::Duration(0.);b=a;b.time_from_start=ros::Duration(.1);next->points={a,b};
      tracker.trajectoryCallback(next);mpc.referenceCallback(next);
      mpc.publishPrediction(Eigen::MatrixXd::Zero(7,mpc.num_intervals_+1),
        Eigen::VectorXd::Zero(7*mpc.num_intervals_),"base_link",next->header.stamp);
    }
  }
};
}

int main(int argc,char** argv) {
  if(argc!=4)return 2;const int trial=std::stoi(argv[1]);const auto status=std::string(argv[2]);const auto beginfile=std::string(argv[3]);
  ros::init(argc,argv,"s3_native_"+std::to_string(trial),ros::init_options::NoSigintHandler);
  ros::NodeHandle nh,pnh("/s3_native_config"),controller_nh("/s3_controller");
  try {
    egocentric_arm_planner::TrajectoryExecutionManager tracker;egocentric_arm_planner::VelocityQPMPCWaypoint mpc;
    if(!tracker.initialize(nh,pnh) || !mpc.initialize(nh,pnh))throw std::runtime_error("S3 native initialization failed");
    std::vector<std::string> names;pnh.getParam("joint_names",names);
    std::array<double,7> q{},v{},effort{},command{};hardware_interface::VelocityJointInterface hardware;
    for(int j=0;j<7;++j){hardware_interface::JointStateHandle state(names.at(j),&q[j],&v[j],&effort[j]);hardware.registerHandle(hardware_interface::JointHandle(state,&command[j]));}
    hardware_interface::RobotHW robot;robot.registerInterface(&hardware);
    class_loader::ClassLoader loader("/opt/ros/noetic/lib/libvelocity_controllers.so");
    auto controller=loader.createInstance<controller_interface::ControllerBase>("velocity_controllers::JointGroupVelocityController");
    controller_interface::ControllerBase::ClaimedResources claimed;
    if(!controller->initRequest(&robot,nh,controller_nh,claimed))throw std::runtime_error("Stock controller init failed");
    auto states=nh.advertise<sensor_msgs::JointState>("/care_arm/joint_states",1);
    ros::AsyncSpinner spinner(2);spinner.start();
    // Wait for the real Python limiter to connect to both native ends.
    auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while(ros::ok() && std::chrono::steady_clock::now()<deadline) {
      auto master=ros::master::V_TopicInfo{};ros::master::getTopics(master);bool ready=false;
      for(const auto& t:master)if(t.name=="/s3_controller/command_stamped")ready=true;
      if(ready)break;std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    auto& latch=care_velocity_controller::SharedStopLatch::instance();
    // Topic registration precedes TCPROS connection completion. Keep native
    // timers running while transport handshakes settle before the trial clock.
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    controller->startRequest(ros::Time::now());
    const auto began=std::chrono::steady_clock::now();const auto began_ns=care_velocity_controller::SharedStopLatch::monotonicNs();
    {std::ofstream f(beginfile);f<<began_ns<<'\n';}
    std::atomic<bool> done{false};
    std::thread hardware_thread([&]{auto next=std::chrono::steady_clock::now();auto previous=ros::Time::now();
      while(!done){next+=std::chrono::milliseconds(1);std::this_thread::sleep_until(next);const auto now=ros::Time::now();
        const double dt=(now-previous).toSec();for(int j=0;j<7;++j){v[j]=command[j];q[j]+=dt*v[j];}
        controller->updateRequest(now,ros::Duration(dt));previous=now;
        sensor_msgs::JointState state;state.header.stamp=now;state.name=names;state.position.assign(q.begin(),q.end());state.velocity.assign(v.begin(),v.end());states.publish(state);}
    });
    const bool smoothing=trial%3==0,queued=trial%3==1;
    std::atomic<bool> emission_done{false};
    std::thread emissions([&]{auto next=began;
      while(!emission_done){const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
        egocentric_arm_planner::StopLatchOutputBench::emit(tracker,mpc,smoothing?.4+.1*std::sin(70.*elapsed):.5,queued);
        next+=std::chrono::milliseconds(10);std::this_thread::sleep_until(next);}});
    // Predicate is evaluated INSIDE the output-chain mutex. Deliberately
    // straddle10ms emission boundaries, including queued old references.
    const auto offset=std::chrono::microseconds(trial%2? -100:100);
    std::this_thread::sleep_until(began+std::chrono::milliseconds(100)+offset);
    std::uint64_t decision=0,latch_ns=0;
    {auto gate=latch.guard();gate->tripIfBelow(-.001,.005,ros::Time::now().toNSec(),trial+1);decision=gate->words()[4];latch_ns=gate->words()[5];}
    std::this_thread::sleep_until(began+std::chrono::milliseconds(220));
    emission_done=true;emissions.join();done=true;hardware_thread.join();controller->stopRequest(ros::Time::now());
    spinner.stop();
    {std::ofstream f(status);f<<"{\"trial\":"<<trial<<",\"began_mono_ns\":"<<began_ns
      <<",\"decision_mono_ns\":"<<decision<<",\"latch_mono_ns\":"<<latch_ns
      <<",\"smoothing\":"<<(smoothing?"true":"false")<<",\"queued\":"<<(queued?"true":"false")<<"}\n";}
    ros::shutdown();return 0;
  }catch(const std::exception& e){ROS_FATAL_STREAM("S3 actual output bench: "<<e.what());ros::shutdown();return 1;}
}
