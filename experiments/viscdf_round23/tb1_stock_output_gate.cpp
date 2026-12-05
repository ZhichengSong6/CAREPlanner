// TB1 candidate: trusted100Hz limiter brake forwarding; NOT YET QUALIFIED.
// Safety output boundary around the unchanged ROS stock controller library.
// No command timeout, watchdog or alternative controller is introduced.
// OFF delegates to the original stock methods. The original plugin, type,
// parameters and libraries remain loaded and fingerprinted independently.
#include <forward_command_controller/forward_joint_group_command_controller.h>
#include <gazebo_ros_control/default_robot_hw_sim.h>
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <care_velocity_controller/command_audit.hpp>
#include <dlfcn.h>
#include <array>
#include <cmath>
#include <stdexcept>
#include "tb1_brake_channel.hpp"
#include "tb1_stock_enrollment.hpp"

using Stock=forward_command_controller::ForwardJointGroupCommandController<hardware_interface::VelocityJointInterface>;
using Latch=care_velocity_controller::SharedStopLatch;
using Audit=care_velocity_controller::CommandAudit;
constexpr const char* UPDATE="_ZN26forward_command_controller34ForwardJointGroupCommandControllerIN18hardware_interface22VelocityJointInterfaceEE6updateERKN3ros4TimeERKNS4_8DurationE";
constexpr const char* CALLBACK="_ZN26forward_command_controller34ForwardJointGroupCommandControllerIN18hardware_interface22VelocityJointInterfaceEE9commandCBERKN5boost10shared_ptrIKN8std_msgs18Float64MultiArray_ISaIvEEEEE";
constexpr const char* WRITE="_ZN18gazebo_ros_control17DefaultRobotHWSim8writeSimEN3ros4TimeENS1_8DurationE";
const std::array<double,7> ACCEL{{3.,3.,4.,4.,6.,6.,6.}};

template<class Fn> Fn original(const char* library,const char* symbol){
  void* handle=dlopen(library,RTLD_LAZY|RTLD_LOCAL);
  if(!handle)throw std::runtime_error(dlerror());
  void* address=dlsym(handle,symbol);if(!address)throw std::runtime_error(dlerror());
  Dl_info info{};
  if(!dladdr(address,&info)||std::string(info.dli_fname).find("/opt/ros/noetic/lib/")!=0)
    throw std::runtime_error("Output gate did not bind the original ROS stock library");
  return reinterpret_cast<Fn>(address);
}

std::array<double,7> brakeCommand(Latch::Guard& guard,std::uint64_t sim_ns){
  auto& e=care_tb1::outputEnrollment();
  auto frame=care_tb1::readLimiterFrame(e.path);
  auto result=care_tb1::trustedBrake(frame,sim_ns,guard.words()[6],guard.words()[5]);
  if(e.brake_epoch==guard.words()[5]){
    for(std::size_t j=0;j<7;++j){
      // A late queued frame must never increase or reverse the brake profile.
      if(result.velocity[j]*e.previous_brake[j]<0.||e.previous_brake[j]==0.)result.velocity[j]=0.;
      else result.velocity[j]=std::copysign(std::min(std::abs(result.velocity[j]),std::abs(e.previous_brake[j])),e.previous_brake[j]);
    }
  }
  e.brake_epoch=guard.words()[5];e.previous_brake=result.velocity;
  return result.velocity;
}

extern "C" void care_stock_update(Stock*,const ros::Time&,const ros::Duration&)
  asm("_ZN26forward_command_controller34ForwardJointGroupCommandControllerIN18hardware_interface22VelocityJointInterfaceEE6updateERKN3ros4TimeERKNS4_8DurationE");
extern "C" void care_stock_update(Stock* self,const ros::Time& time,const ros::Duration& period){
  using Fn=void(*)(Stock*,const ros::Time&,const ros::Duration&);
  static Fn delegate=original<Fn>("/opt/ros/noetic/lib/libvelocity_controllers.so",UPDATE);
  std::lock_guard<std::recursive_mutex> local(care_tb1::outputMutex());
  auto& enrollment=care_tb1::outputEnrollment();auto guard=enrollment.active().guard();const bool stop=guard&&guard->latched();
  const auto began=Audit::begin();std::array<double,7> values{};
  if(stop){
    std::vector<double> command(self->n_joints_,0.);
    const auto brake=brakeCommand(*guard,time.toNSec());
    for(std::size_t i=0;i<command.size();++i){command[i]=i<7?brake[i]:0.;
      self->joints_[i].setCommand(command[i]);if(i<7)values[i]=command[i];}
    self->commands_buffer_.writeFromNonRT(command); // flush queued nominal buffer
  }else{
    delegate(self,time,period);
    if(guard||began)for(std::size_t i=0;i<7&&i<self->joints_.size();++i)values[i]=self->joints_[i].getCommand();
  }
  const auto kind=stop?Latch::BRAKE:Latch::NOMINAL;
  // Without S3 this layer merely forwards. Its upstream origin must be
  // correlated from producer evidence; never label an unknown origin safe.
  Audit::record(began,time.toNSec(),4,guard?std::uint64_t(kind):8,0,values);
  if(guard)guard->record(4,kind,time.toNSec(),values);
}

// The stock library exports this virtual thunk with an inlined method body.
// Interpose it as well; intercepting only update() would miss virtual calls.
// The -40 vcall offset is pinned by the fingerprinted x86_64 stock ABI and
// verified against real ControllerBase virtual dispatch in the bench.
extern "C" void care_stock_update_thunk(void*,const ros::Time&,const ros::Duration&)
  asm("_ZTv0_n40_N26forward_command_controller34ForwardJointGroupCommandControllerIN18hardware_interface22VelocityJointInterfaceEE6updateERKN3ros4TimeERKNS4_8DurationE");
extern "C" void care_stock_update_thunk(void* ptr,const ros::Time& time,const ros::Duration& period){
  auto table=*reinterpret_cast<char***>(ptr);
  auto offset=*reinterpret_cast<std::ptrdiff_t*>(reinterpret_cast<char*>(table)-40);
  care_stock_update(reinterpret_cast<Stock*>(reinterpret_cast<char*>(ptr)+offset),time,period);
}

extern "C" void care_stock_command(Stock*,const std_msgs::Float64MultiArrayConstPtr&)
  asm("_ZN26forward_command_controller34ForwardJointGroupCommandControllerIN18hardware_interface22VelocityJointInterfaceEE9commandCBERKN5boost10shared_ptrIKN8std_msgs18Float64MultiArray_ISaIvEEEEE");
extern "C" void care_stock_command(Stock* self,const std_msgs::Float64MultiArrayConstPtr& msg){
  using Fn=void(*)(Stock*,const std_msgs::Float64MultiArrayConstPtr&);
  static Fn delegate=original<Fn>("/opt/ros/noetic/lib/libvelocity_controllers.so",CALLBACK);
  std::lock_guard<std::recursive_mutex> local(care_tb1::outputMutex());
  auto& enrollment=care_tb1::outputEnrollment();auto guard=enrollment.active().guard();
  if(guard&&guard->latched()){
    self->commands_buffer_.writeFromNonRT(std::vector<double>(self->n_joints_,0.));
    guard->record(6,Latch::SUPPRESSED,ros::Time::now().toNSec(),{});return;
  }
  const auto began=Audit::begin();delegate(self,msg);
  if(began)Audit::record(began,ros::Time::now().toNSec(),6,guard?std::uint64_t(Latch::NOMINAL):8,0,msg->data);
}

// Access protected data through pointers to members of the actual base class,
// without a downcast to a fabricated derived object or any layout assumptions.
struct HWSimMembers: gazebo_ros_control::DefaultRobotHWSim{
  static auto velocity(){return &HWSimMembers::joint_velocity_;}
  static auto command(){return &HWSimMembers::joint_velocity_command_;}
};

extern "C" void care_stock_hardware_write(gazebo_ros_control::DefaultRobotHWSim*,ros::Time,ros::Duration)
  asm("_ZN18gazebo_ros_control17DefaultRobotHWSim8writeSimEN3ros4TimeENS1_8DurationE");
extern "C" void care_stock_hardware_write(gazebo_ros_control::DefaultRobotHWSim* self,ros::Time time,ros::Duration period){
  using Fn=void(*)(gazebo_ros_control::DefaultRobotHWSim*,ros::Time,ros::Duration);
  static Fn delegate=original<Fn>("/opt/ros/noetic/lib/libdefault_robot_hw_sim.so",WRITE);
  std::lock_guard<std::recursive_mutex> local(care_tb1::outputMutex());
  auto& enrollment=care_tb1::outputEnrollment();
  auto& command=self->*HWSimMembers::command();const auto& velocity=self->*HWSimMembers::velocity();
  enrollment.observe(time.toNSec(),velocity);
  auto guard=enrollment.active().guard();const bool stop=guard&&guard->latched();
  if(stop){const auto brake=brakeCommand(*guard,time.toNSec());
    for(std::size_t i=0;i<command.size();++i)command[i]=i<7?brake[i]:0.;}
  const auto began=Audit::begin();delegate(self,time,period);
  const auto kind=stop?Latch::BRAKE:Latch::NOMINAL;
  Audit::record(began,time.toNSec(),7,guard?std::uint64_t(kind):8,0,command);
  if(guard){std::array<double,7> values{};std::copy_n(command.begin(),std::min(command.size(),std::size_t(7)),values.begin());
    guard->record(7,kind,time.toNSec(),values);}
}
