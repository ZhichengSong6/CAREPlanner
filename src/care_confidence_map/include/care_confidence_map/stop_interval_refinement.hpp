#pragma once
#include <care_confidence_map/tracking_safety.hpp>
#include <care_confidence_map/speed_tracking_margin.hpp>

namespace care_confidence_map {

struct BrakingResponse {
  TrackingMargins reserve;
  double max_joint_speed=0., max_reaction=0., speed_error=0.;

  void load(const std::string& urdf, const TrackingMargins& links) {
    const char* path=std::getenv("CARE_BRAKING_RESPONSE_FILE");
    if (!path || !*path) throw std::runtime_error("Missing braking response record");
    boost::property_tree::ptree record;
    boost::property_tree::read_json(path,record);
    if (record.get<std::string>("schema")!="care_braking_response_v1" ||
        record.get<std::string>("urdf_sha256")!=trackingUrdfDigest(urdf))
      throw std::runtime_error("Braking response geometry mismatch");
    max_joint_speed=record.get<double>("max_abs_joint_speed_rad_s");
    max_reaction=record.get<double>("max_reaction_s");
    speed_error=record.get<double>("max_ee_speed_error_mps");
    if (!std::isfinite(max_joint_speed) || max_joint_speed<=0. ||
        !std::isfinite(max_reaction) || max_reaction<=0. ||
        !std::isfinite(speed_error) || speed_error<0.)
      throw std::runtime_error("Invalid braking response calibration domain");
    for (const auto& link:links) {
      const auto& data=record.get_child("links."+link.first);
      const double value=data.get<double>("reserve_m");
      if (!std::isfinite(value) || value<.001) throw std::runtime_error("Invalid braking reserve for "+link.first);
      reserve[link.first]=value;
    }
  }

  bool covers(const Eigen::VectorXd& velocity, double reaction) const {
    return velocity.allFinite() && velocity.cwiseAbs().maxCoeff()<=max_joint_speed+1e-12 &&
           reaction<=max_reaction+1e-12;
  }
};

inline Eigen::VectorXd brakingVelocity(const Eigen::VectorXd& dq, const Eigen::VectorXd& a,
                                       double reaction, double t) {
  return (dq.array().sign()*(dq.cwiseAbs().array()-a.array()*std::max(0.,t-reaction)).max(0.)).matrix();
}

// Frame times split the measured stopping model at each joint's brake transition.
// Expand the nominal speed range by the observed physical response discrepancy.
inline TrackingMargins physicalBrakingFloors(const SpeedTrackingSchedule& schedule,
    const Eigen::VectorXd& q, const Eigen::VectorXd& dq, const Eigen::VectorXd& acceleration,
    double reaction, double begin, double end, double speed_error) {
  const double mid=.5*(begin+end);
  const Eigen::VectorXd qmid=stoppingPose(q,dq,acceleration,reaction,mid);
  const Eigen::VectorXd left=brakingVelocity(dq,acceleration,reaction,begin);
  const Eigen::VectorXd right=brakingVelocity(dq,acceleration,reaction,end);
  const double speed=schedule.kinematics.at(qmid,.5*(left+right));
  double error=speed_error;
  if (end>begin)
    error+=.5*(end-begin)*schedule.kinematics.accelerationBound(
        left.cwiseAbs().cwiseMax(right.cwiseAbs()),(right-left).cwiseAbs()/(end-begin));
  return schedule.range(speed-error,speed+error);
}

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
