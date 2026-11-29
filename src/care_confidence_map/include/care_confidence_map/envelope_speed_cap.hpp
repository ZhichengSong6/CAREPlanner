#pragma once

#include <care_confidence_map/trajectory_motion.hpp>
#include <care_confidence_map/unified_margin.hpp>
#include <trajectory_msgs/JointTrajectory.h>
#include <iomanip>
#include <sstream>

namespace care_confidence_map {

// Every physical-link speed is a convex sum of |affine velocity| on one
// controller polynomial. Its maximum is attained at an endpoint. Also
// check the two received knot velocities explicitly copied by the tracker.
inline bool insideEnvelopeSpeedCap(const UnifiedMargin& table,
    const trajectory_msgs::JointTrajectory& trajectory,const std::vector<int>& mapping,
    std::string& reason) {
  if(!table.enabled() || mapping.size()!=7 || trajectory.points.empty()) {
    reason="missing_speed_cap_inputs";return false;
  }
  auto check=[&](const Eigen::VectorXd& dq) {
    std::string link;
    if(table.maximumRatio(dq,&link)<=1.) return true;
    std::ostringstream out;
    out<<std::setprecision(17)<<"speed_envelope_rejected link="<<link
       <<" speed_mps="<<table.speed(link,dq)<<" cap_mps="<<table.cap(link);
    reason=out.str();return false;
  };
  Eigen::VectorXd q0(7),q1(7),v(7);
  const auto n=trajectory.joint_names.size();
  for(auto i:mapping) if(i<0 || static_cast<size_t>(i)>=n) {
    reason="invalid_speed_cap_mapping";return false;
  }
  for(size_t i=0;i<trajectory.points.size();++i) {
    const auto& point=trajectory.points[i];
    if(point.positions.size()!=n || point.velocities.size()!=n) {
      reason="missing_speed_cap_knots";return false;
    }
    for(int j=0;j<7;++j) {q1[j]=point.positions[mapping[j]];v[j]=point.velocities[mapping[j]];}
    if(!q1.allFinite() || !v.allFinite()) {reason="nonfinite_speed_cap_knot";return false;}
    if((i==0 || i+1==trajectory.points.size()) && !check(v)) return false;
    if(i) {
      const auto& prev=trajectory.points[i-1];
      const double dt=(point.time_from_start-prev.time_from_start).toSec();
      if(!(dt>0.) || !std::isfinite(dt)) {reason="invalid_speed_cap_times";return false;}
      const Eigen::VectorXd c=trajectoryCurvature(prev,point,mapping);
      if(!c.allFinite()) {reason="invalid_speed_cap_curve";return false;}
      if(!check((q1-q0+4.*c)/dt) || !check((q1-q0-4.*c)/dt)) return false;
    }
    q0=q1;
  }
  return true;
}
}
