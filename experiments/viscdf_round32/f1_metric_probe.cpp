// Offline regression probe. No ROS master, publishers, map or path input.
#include <egocentric_arm_planner/primitive_observation_guard.hpp>
#include <iostream>
#include <iomanip>
int main(int argc,char** argv) {
  if(argc!=3)return 2;
  using namespace egocentric_arm_planner;
  PrimitiveObservationGuard guard;std::string error;
  std::vector<std::string> names={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  if(!guard.initialize(argv[1],argv[2],"base_link",names,{"base_link","link1"},&error)) {
    std::cerr<<error<<std::endl;return 3;
  }
  Eigen::MatrixXd q(7,1);PrimitiveObservationPoint point;point.ordinary_path_guard=true;
  while(std::cin>>q(0,0)) {
    for(int j=1;j<7;++j)if(!(std::cin>>q(j,0)))return 4;
    for(int j=0;j<3;++j)if(!(std::cin>>point.point[j]))return 4;
    std::vector<PrimitiveObservationGuard::Row> rows;
    if(!guard.linearize(q,{point},&rows,&error,true)||rows.size()!=1)return 5;
    std::cout<<std::setprecision(17)<<rows[0].distance_m-.5*std::sqrt(3.)*.05;
    for(int j=0;j<7;++j)std::cout<<' '<<rows[0].gradient[j];
    std::cout<<'\n';
  }
  return 0;
}
