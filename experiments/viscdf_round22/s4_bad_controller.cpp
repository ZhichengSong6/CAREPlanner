// Only generated in an isolated selftest directory; never a task executable.
#include "__BAD_CONTROLLER_SOURCE__"
#include <chrono>
#include <thread>
#include <fstream>
int main(int argc,char** argv){
  if(argc!=3)return 2;ros::init(argc,argv,"s4_deliberate_bad_controller");ros::NodeHandle nh("/s4_controller");
  std::vector<std::string> names;nh.getParam("joints",names);if(names.size()!=7)return 3;
  std::array<double,7> q{},v{},effort{},output{};hardware_interface::VelocityJointInterface hw;
  for(int j=0;j<7;++j){hardware_interface::JointStateHandle s(names[j],&q[j],&v[j],&effort[j]);hw.registerHandle(hardware_interface::JointHandle(s,&output[j]));}
  care_velocity_controller::ExpiringJointVelocityController controller;if(!controller.init(&hw,nh))return 4;
  auto pub=nh.advertise<sensor_msgs::JointState>("command_stamped",1);ros::AsyncSpinner spin(2);spin.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(350));controller.starting(ros::Time::now());
  auto previous=ros::Time::now();bool ready=false;unsigned sequence=0;
  auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
  while(ros::ok()&&std::chrono::steady_clock::now()<deadline){
    sensor_msgs::JointState request;request.header.stamp=ros::Time::now();request.header.seq=++sequence;request.name=names;request.velocity.assign(7,.4);pub.publish(request);
    const auto now=ros::Time::now();for(int j=0;j<7;++j)v[j]=output[j];controller.update(now,now-previous);previous=now;
    if(controller.selftest_tracking()&&!ready){std::ofstream f(argv[1]);f<<now.toNSec()<<'\n';ready=true;}
    {auto gate=care_velocity_controller::SharedStopLatch::instance().guard();
      if(gate->words()[24]){{std::ofstream f(argv[2]);f<<"{\"actual_joint_command\":[";
        for(int j=0;j<7;++j){if(j)f<<',';f<<hw.getHandle(names[j]).getCommand();}
        f<<"],\"original_after_latch\":"<<gate->words()[24]<<",\"sim_ns\":"<<gate->words()[25]<<"}\n";}
        gate.reset();
        spin.stop();ros::shutdown();return 0;}}
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  spin.stop();ros::shutdown();return 5;
}
