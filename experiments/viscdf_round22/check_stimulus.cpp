#include <egocentric_arm_planner/execution_motion_contract.hpp>
#include <cstdint>
extern "C" int check_stimulus(const std::int64_t* times,const double*q,const double*v,int n){
  trajectory_msgs::JointTrajectory curve;
  for(int k=0;k<n;++k){trajectory_msgs::JointTrajectoryPoint p;p.time_from_start.fromNSec(times[k]);
    p.positions.assign(q+7*k,q+7*(k+1));p.velocities.assign(v+7*k,v+7*(k+1));curve.points.push_back(p);}
  const std::vector<int> mapping{0,1,2,3,4,5,6};
  const auto result=egocentric_arm_planner::executionMotionViolation(curve,mapping,
    std::vector<double>(7,2.),std::vector<double>{3,3,4,4,6,6,6});
  if(result.empty())return 0;
  if(result=="continuous_acceleration_limit")return 1;
  if(result=="motion_velocity_discontinuity")return 2;
  return 3;
}
