// Invoke the actual plugin factory and virtual update, never a copied policy.
#include <class_loader/class_loader.hpp>
#include <controller_interface/controller_base.h>
#include <forward_command_controller/forward_joint_group_command_controller.h>
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <fstream>
#include <iostream>
#include <cmath>
#include <cstring>
#include <ctime>

using Stock=forward_command_controller::ForwardJointGroupCommandController<hardware_interface::VelocityJointInterface>;
int main(int argc,char** argv){
  ros::Time::init();
  class_loader::ClassLoader loader("/opt/ros/noetic/lib/libvelocity_controllers.so");
  auto base=loader.createInstance<controller_interface::ControllerBase>("velocity_controllers::JointGroupVelocityController");
  auto stock=dynamic_cast<Stock*>(base.get());if(!stock)throw std::runtime_error("Not the actual stock class");
  double q[7]{},v[7]{},effort[7]{},out[7]{};
  stock->n_joints_=7;
  for(int i=0;i<7;++i)stock->joints_.push_back(hardware_interface::JointHandle(
    hardware_interface::JointStateHandle("joint"+std::to_string(i),q+i,v+i,effort+i),out+i));
  std::uint64_t rows=0,mismatch=0;
  std::ofstream timing;
  if(argc>2)timing.open(argv[2],std::ios::binary);
  if(argc>1){
    std::ifstream input(argv[1],std::ios::binary);double command[7];
    while(input.read(reinterpret_cast<char*>(command),sizeof(command))){
      std::vector<double> values(command,command+7);stock->commands_buffer_.writeFromNonRT(values);
      const double time=1.+rows*.001;
      const auto began=care_velocity_controller::SharedStopLatch::monotonicNs();
      base->update(ros::Time(time),ros::Duration(.001));
      const std::uint64_t elapsed=care_velocity_controller::SharedStopLatch::monotonicNs()-began;
      if(timing)timing.write(reinterpret_cast<const char*>(&elapsed),sizeof(elapsed));
      for(int i=0;i<7;++i)if(std::memcmp(command+i,out+i,sizeof(double)))++mismatch;
      ++rows;
    }
  }else{
    for(int step=0;step<1000;++step){
      std::vector<double> command(7,1.);stock->commands_buffer_.writeFromNonRT(command);
      for(double& value:v)value=1.;
      if(step==500){auto guard=care_velocity_controller::SharedStopLatch::instance().guard();
        if(!guard)throw std::runtime_error("Injection requires an enrolled enabled latch");
        guard->tripIfBelow(0.,.005,std::uint64_t(step)*1000000ULL,0);}
      base->update(ros::Time(1.+step*.001),ros::Duration(.001));
      for(int i=0;i<7;++i){const double expected=step<500?1.:1.-(i<2?3.:i<4?4.:6.)*.001;
        if(std::abs(out[i]-expected)>1e-14)++mismatch;}
      ++rows;
    }
  }
  std::cout<<"{\"stock_virtual_updates\":"<<rows<<",\"scalar_mismatches\":"<<mismatch<<"}"<<std::endl;
  return mismatch?2:0;
}
