// Exact row comparison and adversarial polynomial coverage using the real implementations.
#include <pinocchio/fwd.hpp>
#include <care_confidence_map/envelope_speed_cap.hpp>
#include <iostream>
using namespace care_confidence_map;

int main(int argc,char**argv) {
  if(argc!=4) return 2;
  std::vector<std::string> joints={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  UnifiedMargin table;
  table.load(argv[2],argv[1],joints,.005);
  table.loadPhase(argv[3],argv[1],joints);
  const std::vector<int> map={0,1,2,3,4,5,6};
  std::string request;
  while(std::cin>>request) {
    if(request=="lookup") {
      std::string link;unsigned p;double v;std::cin>>link>>p>>v;
      try{auto r=table.atPhaseSpeed(link,v,p);std::cout<<"row "<<std::hexfloat<<r.e<<" "<<r.s<<" "<<r.r<<" "<<r.tau<<"\n";}
      catch(const UnsupportedUnifiedSpeed&){std::cout<<"outside\n";}
    } else if(request=="trajectory") {
      std::size_t n;std::cin>>n;
      trajectory_msgs::JointTrajectory t;t.joint_names=joints;
      for(std::size_t i=0;i<n;++i){
        trajectory_msgs::JointTrajectoryPoint p;double stamp;std::cin>>stamp;
        p.time_from_start.fromSec(stamp);p.positions.resize(7);p.velocities.resize(7);
        for(double& x:p.positions)std::cin>>x;
        for(double& x:p.velocities)std::cin>>x;
        t.points.push_back(p);
      }
      ReferencePhaseSchedule s;s.reset(t,map,table.settleTime(),table.startTime());
      std::string reason;std::cout<<"schedule "<<s.spans().size()<<" "<<insideEnvelopeSpeedCap(table,t,map,reason)<<"\n";
      for(const auto& p:s.spans())std::cout<<"span "<<std::hexfloat<<p.lo<<" "<<p.hi<<" "<<p.mask<<"\n";
    } else return 3;
  }
}
