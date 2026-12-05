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
#include <limits>
#include "tb2_brake_channel.hpp"
#include "tb1_stock_enrollment.hpp"
#include <care_velocity_controller/tb2_epoch.hpp>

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

namespace {
struct RecoveryOutput {
  std::string path;std::uint64_t accepted_epoch=0,updated_epoch=0,accepted_kind=3,accepted_owner=0,updated_kind=3,updated_owner=0;
};
RecoveryOutput recovery;
bool inlineEnabled(){const char* p=std::getenv("CARE_TB2_INLINE_MONITOR");return p&&std::string(p)=="true";}
void checkCertificate(Latch::Guard* guard,const std::string& path,std::uint64_t now){
  if(!guard||guard->latched()||!inlineEnabled())return;
  const char* arm=std::getenv("CARE_TB1_ARM_FILE");
  // A physical bench enrolls a new latch only after measured rest. Its
  // authority belongs to that immutable latch, never the preceding trial.
  const char* bench=std::getenv("CARE_TB1_BENCH_ROOT");
  const std::string authority=(bench&&*bench)?path+".authority.json":(arm?arm:"");
  if(authority.empty()||access(authority.c_str(),F_OK))return;
  struct Certificate {std::uint64_t magic,version,sequence,decision,expiry,epoch,safe,reserved;double proposed[7];};
  static_assert(sizeof(Certificate)==120,"TB2 inline certificate ABI");
  Certificate cert{};const int fd=open((path+".tb2_certificate.json.bin").c_str(),O_RDONLY|O_CLOEXEC);
  const auto n=fd<0?-1:pread(fd,&cert,sizeof(cert),0);if(fd>=0)close(fd);
  const auto epoch=care_velocity_controller::tb2::epoch(path);
  // At11ms without a renewed guard, latch. The existing trusted brake
  // fallback decrements by the next10ms boundary even if the limiter stalls:
  // first brake <=11+10=21ms from the same prediction clock. No extra latency.
  if(n!=sizeof(cert)||cert.expiry-cert.decision!=21000000ULL-10000000ULL||cert.magic!=0x5442324345525431ULL||cert.version!=1||!cert.safe||cert.epoch!=epoch[2]||now>=cert.expiry||cert.decision>now+1000000ULL){
    const auto began=Audit::begin();const bool tripped=guard->tripIfBelow(std::numeric_limits<double>::quiet_NaN(),.005,now,0);
    if(tripped)Audit::record(began,now,9,4,0,std::array<double,7>{});
  }
}
}

extern "C" void care_stock_update(Stock*,const ros::Time&,const ros::Duration&)
  asm("_ZN26forward_command_controller34ForwardJointGroupCommandControllerIN18hardware_interface22VelocityJointInterfaceEE6updateERKN3ros4TimeERKNS4_8DurationE");
extern "C" void care_stock_update(Stock* self,const ros::Time& time,const ros::Duration& period){
  using Fn=void(*)(Stock*,const ros::Time&,const ros::Duration&);
  static Fn delegate=original<Fn>("/opt/ros/noetic/lib/libvelocity_controllers.so",UPDATE);
  std::lock_guard<std::recursive_mutex> local(care_tb1::outputMutex());
  auto& enrollment=care_tb1::outputEnrollment();auto guard=enrollment.active().guard();
  checkCertificate(guard.get(),enrollment.path,time.toNSec());const bool stop=guard&&guard->latched();
  const auto began=Audit::begin();std::array<double,7> values{};
  if(stop){
    std::vector<double> command(self->n_joints_,0.);
    const auto brake=brakeCommand(*guard,time.toNSec());
    for(std::size_t i=0;i<command.size();++i){command[i]=i<7?brake[i]:0.;
      self->joints_[i].setCommand(command[i]);if(i<7)values[i]=command[i];}
    self->commands_buffer_.writeFromNonRT(command); // flush queued nominal buffer
  }else{
    if(care_velocity_controller::tb2::recoveryEnabled()) {
      const auto epoch=care_velocity_controller::tb2::epoch(enrollment.path);
      if(recovery.path!=enrollment.path||recovery.accepted_epoch!=epoch[2])
        self->commands_buffer_.writeFromNonRT(std::vector<double>(self->n_joints_,0.));
      const bool fresh=recovery.path==enrollment.path&&recovery.accepted_epoch==epoch[2];
      recovery.updated_kind=fresh?recovery.accepted_kind:std::uint64_t(Latch::HOLD);
      recovery.updated_owner=fresh?recovery.accepted_owner:0;
      recovery.path=enrollment.path;recovery.updated_epoch=epoch[2];
    }
    delegate(self,time,period);
    if(guard||began)for(std::size_t i=0;i<7&&i<self->joints_.size();++i)values[i]=self->joints_[i].getCommand();
  }
  const auto kind=stop?Latch::BRAKE:care_velocity_controller::tb2::recoveryEnabled()?static_cast<Latch::Kind>(recovery.updated_kind):Latch::NOMINAL;
  // Without S3 this layer merely forwards. Its upstream origin must be
  // correlated from producer evidence; never label an unknown origin safe.
  Audit::record(began,time.toNSec(),4,guard?std::uint64_t(kind):8,care_velocity_controller::tb2::recoveryEnabled()?recovery.updated_owner:0,values);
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
  if(care_velocity_controller::tb2::recoveryEnabled()) {
    const auto epoch=care_velocity_controller::tb2::epoch(enrollment.path);
    if(!care_velocity_controller::tb2::authorized(*msg,epoch,enrollment.path)) {
      if(guard)guard->record(6,Latch::SUPPRESSED,ros::Time::now().toNSec(),{});
      return;
    }
    const auto& label=msg->layout.dim[0].label;const auto last=label.rfind(':'),before=label.rfind(':',last-1);
    recovery.accepted_kind=std::stoull(label.substr(last+1));recovery.accepted_owner=std::stoull(label.substr(before+1,last-before-1));
    recovery.path=enrollment.path;recovery.accepted_epoch=epoch[2];
  }
  const auto began=Audit::begin();delegate(self,msg);
  if(began)Audit::record(began,ros::Time::now().toNSec(),6,guard?(care_velocity_controller::tb2::recoveryEnabled()?recovery.accepted_kind:std::uint64_t(Latch::NOMINAL)):8,care_velocity_controller::tb2::recoveryEnabled()?recovery.accepted_owner:0,msg->data);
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
  auto guard=enrollment.active().guard();
  checkCertificate(guard.get(),enrollment.path,time.toNSec());const bool stop=guard&&guard->latched();
  if(stop){const auto brake=brakeCommand(*guard,time.toNSec());
    for(std::size_t i=0;i<command.size();++i)command[i]=i<7?brake[i]:0.;}
  else if(care_velocity_controller::tb2::recoveryEnabled()) {
    const auto epoch=care_velocity_controller::tb2::epoch(enrollment.path);
    if(recovery.path!=enrollment.path||recovery.updated_epoch!=epoch[2])
      std::fill(command.begin(),command.end(),0.);
  }
  const auto began=Audit::begin();delegate(self,time,period);
  const bool current=!care_velocity_controller::tb2::recoveryEnabled()||(recovery.path==enrollment.path&&recovery.updated_epoch==care_velocity_controller::tb2::epoch(enrollment.path)[2]);
  const auto kind=stop?Latch::BRAKE:care_velocity_controller::tb2::recoveryEnabled()?static_cast<Latch::Kind>(current?recovery.updated_kind:std::uint64_t(Latch::HOLD)):Latch::NOMINAL;
  Audit::record(began,time.toNSec(),7,guard?std::uint64_t(kind):8,care_velocity_controller::tb2::recoveryEnabled()&&current?recovery.updated_owner:0,command);
  if(guard){std::array<double,7> values{};std::copy_n(command.begin(),std::min(command.size(),std::size_t(7)),values.begin());
    guard->record(7,kind,time.toNSec(),values);}
}
