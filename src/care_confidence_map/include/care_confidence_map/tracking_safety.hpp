#pragma once
#include <care_confidence_map/vbc_primitive_model.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <openssl/sha.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstdlib>

namespace care_confidence_map {

inline bool trackingSafetyEnabled() {
  const char* flag = std::getenv("CARE_TRACKING_SAFETY_MARGIN");
  return flag && std::string(flag) == "true";
}

using TrackingMargins = std::map<std::string,double>;

inline std::string trackingUrdfDigest(const std::string& urdf) {
  std::ifstream input(urdf, std::ios::binary);
  if (!input) throw std::runtime_error("tracking calibration URDF unavailable");
  std::string bytes((std::istreambuf_iterator<char>(input)), {});
  unsigned char hash[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(bytes.data()),bytes.size(),hash);
  std::ostringstream digest;
  for (auto byte : hash) digest << std::hex << std::setfill('0') << std::setw(2) << int(byte);
  return digest.str();
}

inline TrackingMargins loadTrackingMargins(const std::string& urdf) {
  const char* file = std::getenv("CARE_TRACKING_ENVELOPE_FILE");
  if (!file || !*file) throw std::runtime_error("CARE_TRACKING_ENVELOPE_FILE missing");
  boost::property_tree::ptree record;
  boost::property_tree::read_json(file, record);
  if (record.get<std::string>("schema") != "care_tracking_envelope_v1" ||
      record.get<std::string>("urdf_sha256") != trackingUrdfDigest(urdf) ||
      record.get<int>("sample_count") <= 0) throw std::runtime_error("tracking calibration identity mismatch");
  TrackingMargins margins;
  for (const std::string link : {"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"}) {
    const auto& item = record.get_child("links."+link);
    const double p = item.get<double>("p999_m"), m = item.get<double>("tracking_inflation_m");
    if (!std::isfinite(p) || p < 0. || !std::isfinite(m) || m + 1e-12 < p + .001)
      throw std::runtime_error("invalid tracking calibration for "+link);
    margins[link] = std::max(m, p+.001);
  }
  return margins;
}

// Exact primitive/point SDF with a conservative displacement bound for the
// complete time interval. Return early only on a visitor-requested veto.
template<class Visitor>
bool visitTrackingTube(const VbcPrimitiveFrame& frame, const VbcGrid& grid,
                       const TrackingMargins& margins, double original_floor, Visitor visit) {
  for (size_t j=0; j<frame.primitives.size(); ++j) {
    const auto& p=frame.primitives[j];
    const double floor=std::max(original_floor, margins.at(p.link_name));
    const double motion=frame.motion_bounds.empty() ? 0. : frame.motion_bounds.at(j);
    const auto extent=p.aabbHalfExtent(floor + motion + 1e-12);
    if (!extent.allFinite() || !p.center.allFinite() || !std::isfinite(motion) || motion < 0.)
      throw std::runtime_error("invalid tracking sweep");
    const Eigen::Array3i low=((p.center-extent-grid.min)/grid.resolution).array().ceil().template cast<int>();
    const Eigen::Array3i high=((p.center+extent-grid.min)/grid.resolution).array().floor().template cast<int>();
    for(int x=low.x(); x<=high.x(); ++x) for(int y=low.y(); y<=high.y(); ++y)
      for(int z=low.z(); z<=high.z(); ++z) {
        const Eigen::Vector3d point=grid.min+grid.resolution*Eigen::Vector3d(x,y,z);
        const double distance=p.signedDistance(point)-motion;
        if (distance <= floor+1e-12 && !visit(x,y,z,point,p,distance,floor)) return false;
      }
  }
  return true;
}

// Each joint stops independently with the configured acceleration magnitude.
inline Eigen::VectorXd stoppingPose(const Eigen::VectorXd& q, const Eigen::VectorXd& dq,
                                    const Eigen::VectorXd& acceleration, double reaction, double t) {
  const Eigen::ArrayXd brake=(dq.cwiseAbs().array()/acceleration.array()).min(std::max(0.,t-reaction));
  return (q.array()+dq.array()*std::min(t,reaction)+dq.array()*brake-
          .5*dq.array().sign()*acceleration.array()*brake.square()).matrix();
}

} // namespace care_confidence_map
