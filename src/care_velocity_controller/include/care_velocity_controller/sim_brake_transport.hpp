#pragma once

#include <care_velocity_controller/sim_hard_brake.hpp>
#include <trajectory_msgs/JointTrajectory.h>

namespace care_sim_brake {

inline void writeReference(const Reference& r, std::uint64_t owner, std::uint64_t start_ns, std::uint64_t applied_ns,
                           const std::vector<std::string>& names, trajectory_msgs::JointTrajectory& msg) {
  msg.header.frame_id=std::string("care_sim_hard_curve_v1/")+std::to_string(owner)+"/"+std::to_string(applied_ns);
  msg.header.stamp.fromNSec(start_ns); msg.joint_names=names;
  msg.points.resize(r.count);
  for (std::size_t i=0;i<r.count;++i) {
    auto& p=msg.points[i]; const auto& knot=r.knots[i]; p.time_from_start.fromNSec(knot.offset_ns);
    p.positions.assign(knot.state.q.begin(),knot.state.q.end());
    p.velocities.assign(knot.state.v.begin(),knot.state.v.end());
    p.accelerations.assign(knot.state.a.begin(),knot.state.a.end());
  }
}

inline bool readReference(const trajectory_msgs::JointTrajectory& msg, const std::vector<std::string>& names,
                          Reference& out) {
  std::uint64_t owner=0,applied=0;
  if (!receiptIdentity(msg.header.frame_id,owner,applied) || msg.header.stamp.isZero() ||
      applied<msg.header.stamp.toNSec() || applied-msg.header.stamp.toNSec()>20000000 ||
      msg.joint_names!=names || names.size()!=7 || msg.points.empty() || msg.points.size()>Reference::capacity) return false;
  Reference r;
  for(const auto& p:msg.points) {
    const auto t=p.time_from_start.toNSec();
    if (p.positions.size()!=7 || p.velocities.size()!=7 || p.accelerations.size()!=7 ||
        (r.count==0 ? t!=0 : t<=r.knots[r.count-1].offset_ns)) return false;
    auto& k=r.knots[r.count++]; k.offset_ns=t;
    for(std::size_t j=0;j<7;++j) {
      k.state.q[j]=p.positions[j]; k.state.v[j]=p.velocities[j]; k.state.a[j]=p.accelerations[j];
      if (!std::isfinite(k.state.q[j]) || !std::isfinite(k.state.v[j]) || !std::isfinite(k.state.a[j])) return false;
    }
  }
  for(std::size_t j=0;j<7;++j)
    if(r.knots[r.count-1].state.v[j]!=0. || r.knots[r.count-1].state.a[j]!=0.) return false;
  out=r; return true;
}
}  // namespace care_sim_brake
