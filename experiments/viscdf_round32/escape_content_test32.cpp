#include <care_confidence_map/escape_content32.hpp>
#include <iostream>
int main(){
 trajectory_msgs::JointTrajectory t;t.header.seq=21;t.header.stamp.fromNSec(900000000);t.header.frame_id="base_link";
 for(int j=0;j<7;++j)t.joint_names.push_back("j"+std::to_string(j));
 for(int k=0;k<2;++k){trajectory_msgs::JointTrajectoryPoint p;p.time_from_start.fromNSec(k*350000000ULL);
  for(int j=0;j<7;++j){p.positions.push_back(.1*j+(k?.01:0.));p.velocities.push_back(0.);}t.points.push_back(p);}
 std::cout<<care_f2::contentHash(t)<<'\n';return 0;
}
