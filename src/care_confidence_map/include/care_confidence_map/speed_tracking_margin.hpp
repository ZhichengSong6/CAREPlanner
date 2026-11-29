#pragma once
#include <care_confidence_map/tracking_safety.hpp>
#include <urdf/model.h>
#include <algorithm>
#include <array>

namespace care_confidence_map {

inline bool speedMarginEnabled() {
  const char* flag = std::getenv("CARE_SPEED_SCHEDULED_MARGIN");
  return flag && std::string(flag) == "true";
}

inline double cubePenetrationBound(double resolution, double center_clearance) {
  // A point x inside the cube has depth h - ||x||_inf. ||x||_inf >= ||x||_2/sqrt(3).
  return std::max(0., .5 * resolution - center_clearance / std::sqrt(3.));
}

// The reference and measured speed are the translation speed of the EE_link origin
// in base_link. Propagate the twist in the same chain as the deployed URDF.
class EndEffectorSpeed {
  struct Segment {
    Eigen::Vector3d offset, axis;
    Eigen::Matrix3d rotation;
    int joint;
  };
  std::vector<Segment> segments_;
public:
  void load(const std::string& urdf, const std::vector<std::string>& joints) {
    urdf::Model robot;
    if (!robot.initFile(urdf)) throw std::runtime_error("Cannot load speed kinematics");
    segments_.clear();
    std::vector<std::string> active;
    auto link = robot.getLink("EE_link");
    while (link && link->name != "base_link") {
      const auto j = link->parent_joint;
      if (!j || j->mimic) throw std::runtime_error("Unsupported EE speed chain");
      const auto& t = j->parent_to_joint_origin_transform;
      Segment s;
      s.offset = Eigen::Vector3d(t.position.x,t.position.y,t.position.z);
      s.rotation = Eigen::Quaterniond(t.rotation.w,t.rotation.x,t.rotation.y,t.rotation.z).toRotationMatrix();
      s.joint = -1;
      if (j->type != urdf::Joint::FIXED) {
        auto pos = std::find(joints.begin(),joints.end(),j->name);
        if (pos==joints.end() || (j->type!=urdf::Joint::REVOLUTE && j->type!=urdf::Joint::CONTINUOUS))
          throw std::runtime_error("Unsupported joint in speed kinematics: "+j->name);
        s.joint = int(std::distance(joints.begin(),pos));
        s.axis = Eigen::Vector3d(j->axis.x,j->axis.y,j->axis.z).normalized();
        if (!s.axis.allFinite()) throw std::runtime_error("Invalid joint axis: "+j->name);
        active.push_back(j->name);
      }
      segments_.push_back(s);
      link = robot.getLink(j->parent_link_name);
    }
    std::reverse(active.begin(),active.end());
    if (!link || active!=joints || active.size()!=7) throw std::runtime_error("EE speed joint identity mismatch");
    std::reverse(segments_.begin(),segments_.end());
  }

  double at(const Eigen::VectorXd& q, const Eigen::VectorXd& v) const {
    if (segments_.empty() || q.size()!=7 || v.size()!=7 || !q.allFinite() || !v.allFinite())
      throw std::runtime_error("Invalid state for EE speed");
    Eigen::Matrix3d rotation=Eigen::Matrix3d::Identity();
    Eigen::Vector3d omega=Eigen::Vector3d::Zero(), velocity=Eigen::Vector3d::Zero();
    for (const auto& s:segments_) {
      velocity += omega.cross(rotation*s.offset);
      rotation *= s.rotation;
      if (s.joint>=0) {
        omega += (rotation*s.axis)*v[s.joint];
        rotation *= Eigen::AngleAxisd(q[s.joint],s.axis).toRotationMatrix();
      }
    }
    return velocity.norm();
  }

  // For an offset following multiple rotations, each first derivative has
  // norm <= |dq| and each second derivative <= |ddq|+dq^2. The product
  // rule bounds its acceleration for all poses and times in the interval.
  double accelerationBound(const Eigen::VectorXd& vmax, const Eigen::VectorXd& amax) const {
    double omega=0., alpha=0., bound=0.;
    for (const auto& s:segments_) {
      bound += s.offset.norm()*(omega*omega+alpha);
      if (s.joint>=0) {omega+=vmax[s.joint]; alpha+=amax[s.joint];}
    }
    return bound;
  }
};

struct SpeedTrackingSchedule {
  std::array<double,5> edges{{.000001,.02,.05,.1,.2}};
  std::array<TrackingMargins,6> bands;
  TrackingMargins fallback;
  EndEffectorSpeed kinematics;

  bool enabled() const {return !fallback.empty();}
  void load(const std::string& urdf,const std::vector<std::string>& joint_names,const TrackingMargins& original) {
    const char* path=std::getenv("CARE_SPEED_ENVELOPE_FILE");
    if (!path || !*path) throw std::runtime_error("Missing CARE_SPEED_ENVELOPE_FILE");
    boost::property_tree::ptree tree;
    boost::property_tree::read_json(path,tree);
    if (tree.get<std::string>("schema")!="care_tracking_speed_envelope_v1" ||
        tree.get<std::string>("urdf_sha256")!=trackingUrdfDigest(urdf))
      throw std::runtime_error("Speed calibration source mismatch");
    const auto& e=tree.get_child("speed_edges_mps");
    if (e.size()!=edges.size()) throw std::runtime_error("Invalid speed bin count");
    size_t i=0;
    for (const auto& pair:e) if (pair.second.get_value<double>()!=edges.at(i++))
      throw std::runtime_error("Unexpected speed calibration bins");
    for (const auto& link:original) {
      const auto& row=tree.get_child("links."+link.first);
      const auto& m=row.get_child("margin_m");
      if (m.size()!=bands.size()) throw std::runtime_error("Missing speed margins: "+link.first);
      double peak=0.; i=0;
      for (const auto& pair:m) {
        const double v=pair.second.get_value<double>();
        if (!std::isfinite(v) || v<.001) throw std::runtime_error("Invalid speed margin: "+link.first);
        bands.at(i++)[link.first]=v;
        peak=std::max(peak,v);
      }
      const double full=row.get<double>("fallback_m");
      if (!std::isfinite(full) || full+1e-12<peak) throw std::runtime_error("Invalid fallback: "+link.first);
      fallback[link.first]=std::max(full,peak);
    }
    const char* endpoint_urdf=std::getenv("CARE_SPEED_KINEMATIC_URDF");
    if (!endpoint_urdf || !*endpoint_urdf || tree.get<std::string>("endpoint_urdf_sha256")!=trackingUrdfDigest(endpoint_urdf))
      throw std::runtime_error("EE speed endpoint model identity mismatch");
    kinematics.load(endpoint_urdf,joint_names);
  }

  TrackingMargins range(double lo,double hi) const {
    if (!std::isfinite(lo) || !std::isfinite(hi) || lo>hi) return fallback;
    const auto first=std::lower_bound(edges.begin(),edges.end(),std::max(0.,lo))-edges.begin();
    const auto last=std::lower_bound(edges.begin(),edges.end(),std::max(0.,hi))-edges.begin();
    TrackingMargins result=bands.at(first);
    for (auto j=first+1;j<=last;++j)
      for (auto& link:result) link.second=std::max(link.second,bands[j].at(link.first));
    return result;
  }

  // q(s)=q0+s*(q1-q0)+4s(1-s)c is the tracker interpolation. A swept
  // frame encloses all poses in [begin,end], including any speed-bin crossings.
  TrackingMargins interval(const Eigen::VectorXd& q0,const Eigen::VectorXd& q1,
      const Eigen::VectorXd& c,double h,double begin,double end) const {
    if (!(h>0. && begin>=-1e-8 && end<=1.+1e-8 && end>=begin))
      throw std::runtime_error("Invalid tracking interval");
    const double mid=.5*(begin+end);
    const Eigen::VectorXd delta=q1-q0;
    const Eigen::VectorXd v0=(delta+(4.-8.*begin)*c)/h, v1=(delta+(4.-8.*end)*c)/h;
    const Eigen::VectorXd qmid=q0+mid*delta+4.*mid*(1.-mid)*c;
    const double v=kinematics.at(qmid,.5*(v0+v1));
    const double error=.5*h*(end-begin)*kinematics.accelerationBound(
        v0.cwiseAbs().cwiseMax(v1.cwiseAbs()),8.*c.cwiseAbs()/(h*h));
    return range(v-error,v+error);
  }

  std::vector<TrackingMargins> swept(const std::vector<Eigen::VectorXd>& q,const std::vector<double>& t,
      const std::vector<Eigen::VectorXd>& curves,const std::vector<VbcPrimitiveFrame>& frames,
      const std::vector<double>& frame_times) const {
    if (frames.size()!=frame_times.size() || q.empty() || t.size()!=q.size() ||
        (!curves.empty() && curves.size()+1!=q.size())) throw std::runtime_error("Incomplete speed sweep");
    std::vector<TrackingMargins> out;
    out.reserve(frames.size());
    if (q.size()==1) return std::vector<TrackingMargins>(frames.size(),fallback);
    const Eigen::VectorXd zero=Eigen::VectorXd::Zero(7);
    for (size_t f=0;f<frames.size();++f) {
      const size_t i=frames[f].original_eval_timestep;
      const double start=t.at(i),h=t.at(i+1)-start;
      const double finish=f+1<frames.size()?frame_times[f+1]:t.back();
      out.push_back(interval(q[i],q[i+1],curves.empty()?zero:curves[i],h,
                             (frame_times[f]-start)/h,(finish-start)/h));
    }
    return out;
  }
};
} // namespace care_confidence_map
