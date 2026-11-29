#pragma once
#include <care_confidence_map/tracking_safety.hpp>

namespace care_confidence_map {

// The caller splits the stop at the reaction boundary and each joint's stop
// time. Three poses then describe the exact quadratic on this subinterval.
// Success certifies the entire interval against the original distance floor.
inline bool proveStopInterval(const VbcPrimitiveModel& model, const TrajectoryRiskEvaluator& fk,
                             const Eigen::VectorXd& q, const Eigen::VectorXd& dq,
                             const Eigen::VectorXd& acceleration, double reaction,
                             double begin, double end, const Eigen::Vector3d& cell,
                             double floor, int* remaining_fk, double* clearance) {
  if (!(begin>=0. && end>=begin && reaction>=0.) || !std::isfinite(end) ||
      q.size()!=dq.size() || q.size()!=acceleration.size() || !acceleration.allFinite() ||
      (acceleration.array()<=0.).any()) return false;
  const auto inside=[&](double t){return begin<t && t<end;};
  if (inside(reaction)) return false;
  for (Eigen::Index j=0;j<dq.size();++j)
    if (inside(reaction+std::abs(dq[j])/acceleration[j])) return false;
  const Eigen::VectorXd first=stoppingPose(q,dq,acceleration,reaction,begin);
  const Eigen::VectorXd last=stoppingPose(q,dq,acceleration,reaction,end);
  const Eigen::VectorXd mid=stoppingPose(q,dq,acceleration,reaction,0.5*(begin+end));
  return model.provePointOutsideContinuousTrajectory(fk,{first,last},cell,floor,remaining_fk,
                                                      {mid-0.5*(first+last)},clearance);
}

} // namespace care_confidence_map
