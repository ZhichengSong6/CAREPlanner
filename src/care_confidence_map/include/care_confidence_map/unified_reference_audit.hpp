#pragma once

#include <care_confidence_map/unified_margin.hpp>
#include <care_confidence_map/trajectory_motion.hpp>

namespace care_confidence_map {
inline std::vector<Eigen::VectorXd> referenceIntervalSpeedBounds(
    const trajectory_msgs::JointTrajectory& trajectory,const std::vector<int>& mapping,
    const std::vector<Eigen::VectorXd>& q,const std::vector<double>& times,
    const std::vector<Eigen::VectorXd>& curves,const std::vector<double>& starts,
    const std::vector<VbcPrimitiveFrame>& frames) {
  // The tracker copies explicit endpoint velocities, and interpolates
  // inside each segment. Its quadratic derivative is affine in time.
  std::vector<Eigen::VectorXd> bounds;
  for (size_t f=0;f<starts.size();++f) {
    Eigen::VectorXd v=Eigen::VectorXd::Zero(7);
    if (q.size()>1) {
      size_t i=frames[f].original_eval_timestep;
      const double dt=times.at(i+1)-times.at(i);
      if (!(dt>0.)) {throw std::invalid_argument("path_time_invalid");}
      const double a=(starts[f]-times[i])/dt;
      const double b=((f+1<starts.size()?starts[f+1]:times.back())-times[i])/dt;
      const Eigen::VectorXd delta=q[i+1]-q[i];
      const auto& c=curves.at(i);
      v=((delta+(4.-8.*a)*c)/dt).cwiseAbs().cwiseMax(((delta+(4.-8.*b)*c)/dt).cwiseAbs());
    }
    for (size_t idx: {size_t(0), trajectory.points.size()-1}) {
      if ((idx==0 && f!=0) || (idx!=0 && f+1!=starts.size())) continue;
      const auto& knot=trajectory.points[idx];
      if (knot.velocities.size()!=trajectory.joint_names.size()) {throw std::invalid_argument("path_velocity_dimension_invalid");}
      for (int j=0;j<7;++j) {
        const double val=knot.velocities.at(mapping[j]); if (!std::isfinite(val)) {throw std::invalid_argument("path_velocity_nonfinite");}
        v[j]=std::max(v[j],std::abs(val));
      }
    }
    bounds.push_back(std::move(v));
  }
  return bounds;
}

// The online selector and read-only path certifier evaluate identical intervals,
// interpolant derivatives, native swept bodies and calibrated per-link margins.
inline std::string auditUnifiedReference(const UnifiedMargin& table,
    const VbcPrimitiveModel& geometry, const TrajectoryRiskEvaluator& evaluator,
    const trajectory_msgs::JointTrajectory& trajectory, const std::vector<int>& mapping,
    const std::vector<Eigen::VectorXd>& q, const std::vector<int>& indices,
    const std::vector<double>& times, const std::vector<Eigen::VectorXd>& curves,
    const sensor_msgs::PointCloud2& cloud, const VbcGrid& grid, const TrackingMargins& occupied,
    const ReferencePhaseSchedule& schedule, UnifiedWitness& receipt,const StartRecovery* recovery=nullptr) {
  std::vector<VbcPrimitiveFrame> frames;
  std::vector<int> steps;
  std::vector<double> starts;
  std::string error;
  if (!geometry.computeContinuousTrajectory(evaluator,q,indices,times,&frames,&steps,&starts,
                                                    &error,true,curves)) {return "path_fk_failed";}
  std::vector<Eigen::VectorXd> bounds;
  try { bounds=referenceIntervalSpeedBounds(trajectory,mapping,q,times,curves,starts,frames); }
  catch(const std::invalid_argument& error) { return error.what(); }
  for (bool signing:{false,true}) {
    for (size_t f=0;f<frames.size();++f) {
      const double until=f+1<frames.size()?starts[f+1]:times.back();
      const auto phases=table.phased()?schedule.covering(starts[f],until):allReferencePhases;
      if (!unifiedFrame(table,frames[f],bounds[f],cloud,grid,occupied,signing,starts[f],receipt,phases,recovery)) {
        return signing ? "path_tracking_clearance" : "path_stop_clearance";
      }
    }
  }
  return "pass";
}
}  // namespace care_confidence_map
