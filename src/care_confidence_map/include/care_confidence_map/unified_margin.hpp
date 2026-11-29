#pragma once

#include <care_confidence_map/tracking_safety.hpp>
#include <care_confidence_map/tracking_evidence_grid.hpp>
#include <array>
#include <algorithm>

namespace care_confidence_map {

inline bool unifiedMarginEnabled() {
  const char* flag=std::getenv("CARE_UNIFIED_MARGIN");
  return flag && std::string(flag)=="true";
}

struct UnifiedRow {
  double e=0., s=0., r=0., tau=0.;
  bool supported=false;
};

class UnsupportedUnifiedSpeed : public std::runtime_error {
public:
  explicit UnsupportedUnifiedSpeed(const std::string& link)
      : std::runtime_error("unified speed outside calibration for "+link) {}
};

class UnifiedMargin {
  struct Link {
    std::array<double,7> lever;
    std::array<UnifiedRow,11> rows;
    double maximum=0.;
  };
  std::map<std::string,Link> links_;
  const std::array<double,11> upper_{{1e-6,.01,.03,.08,.18,.4,1.,2.,4.,8.,16.}};
  std::string sha_;
  static std::vector<double> numbers(const boost::property_tree::ptree& tree,const std::string& key) {
    std::vector<double> result;
    for (const auto& item:tree.get_child(key)) {
      const auto val=item.second.get_value<std::string>();
      result.push_back(val=="null" ? std::numeric_limits<double>::quiet_NaN() : item.second.get_value<double>());
    }
    return result;
  }
public:
  static constexpr double hardFloor() {return .005;}
  bool enabled() const {return !links_.empty();}
  const std::string& sha() const {return sha_;}
  void load(const std::string& file,const std::string& urdf,const std::vector<std::string>& joints,double floor) {
    boost::property_tree::ptree tree;
    boost::property_tree::read_json(file,tree);
    const std::vector<std::string> expected_joints{"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    std::vector<std::string> names;
    for (auto& kv:tree.get_child("joint_names")) names.push_back(kv.second.get_value<std::string>());
    const auto edges=numbers(tree,"speed_upper_mps");
    if (tree.get<std::string>("schema")!="care_brake_start_v1" ||
        tree.get<std::string>("urdf_sha256")!=trackingUrdfDigest(urdf) || names!=joints ||
        joints!=expected_joints || floor!=hardFloor() || tree.get<double>("hard_floor_m")!=floor ||
        edges.size()!=upper_.size() || !std::equal(edges.begin(),edges.end(),upper_.begin()) ||
        tree.get_child("links").size()!=7) throw std::runtime_error("unified calibration identity mismatch");
    std::map<std::string,Link> loaded;
    for (const std::string key:{"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"}) {
      auto& link=loaded[key];
      const auto& data=tree.get_child("links."+key);
      const auto lever=numbers(data,"lever_m"), e=numbers(data,"e_m"), s=numbers(data,"s_m"),
                 r=numbers(data,"r_m"), tau=numbers(data,"tau_s");
      link.maximum=data.get<double>("max_calibrated_speed_mps");
      if (lever.size()!=7 || !std::all_of(lever.begin(),lever.end(),[](double v){return std::isfinite(v)&&v>=0.;}) ||
          *std::max_element(lever.begin(),lever.end())<=0. || !std::isfinite(link.maximum) ||
          link.maximum<0. || link.maximum>upper_.back() || e.size()!=upper_.size() ||
          s.size()!=e.size() || r.size()!=e.size() || tau.size()!=e.size())
        throw std::runtime_error("invalid unified calibration domain: "+key);
      std::copy(lever.begin(),lever.end(),link.lever.begin());
      for (size_t i=0;i<e.size();++i) {
        if (std::isnan(e[i]) || std::isnan(s[i]) || std::isnan(r[i]) || std::isnan(tau[i])) {
          if (i==0 || upper_[i-1]<link.maximum) throw std::runtime_error("missing unified speed bin: "+key);
          continue;
        }
        const double reserve=(floor+e[i])+s[i];
        if (!(e[i]>=0. && s[i]>=0. && tau[i]>=0.) || !std::isfinite(reserve) ||
            !std::isfinite(r[i]) || !std::isfinite(tau[i]) || std::abs(r[i]-reserve)>1e-12 ||
            (i && link.rows[i-1].supported && (e[i]<link.rows[i-1].e || s[i]<link.rows[i-1].s)))
          throw std::runtime_error("nonmonotonic or invalid unified calibration: "+key);
        link.rows[i]={e[i],s[i],reserve,tau[i],true};
      }
    }
    sha_=trackingUrdfDigest(file);
    links_=std::move(loaded);
  }
  void loadEnvironment(const std::string& urdf,const std::vector<std::string>& joints) {
    const char* file=std::getenv("CARE_BRAKE_START_ENVELOPE_FILE");
    const char* floor=std::getenv("CARE_UNKNOWN_HARD_FLOOR_M");
    if (!file || !*file) throw std::runtime_error("missing CARE_BRAKE_START_ENVELOPE_FILE");
    load(file,urdf,joints,floor?boost::lexical_cast<double>(floor):hardFloor());
  }
  const UnifiedRow& at(const std::string& name,const Eigen::VectorXd& dq) const {
    const auto& link=links_.at(name);
    if (dq.size()!=7 || !dq.allFinite()) throw std::invalid_argument("incomplete joint velocity");
    double speed=0.;
    for (int j=0;j<7;++j) {
      // Match Python binary64 arithmetic even with a compiler that supports FMA.
      const volatile double product=link.lever[j]*std::abs(dq[j]);
      speed+=product;
    }
    const auto i=std::lower_bound(upper_.begin(),upper_.end(),speed)-upper_.begin();
    if (speed>link.maximum || size_t(i)>=upper_.size() || !link.rows[i].supported)
      throw UnsupportedUnifiedSpeed(name);
    return link.rows[i];
  }
};

struct UnifiedWitness {
  std::string result="pass",blocker="none";
  Eigen::Vector3i cell=Eigen::Vector3i::Zero();
  Eigen::Vector3d point=Eigen::Vector3d::Zero();
  std::string link;
  double raw=0.,predicted=0.,reserve=0.,phase=0.;
  bool has_cell=false;
};

// The radius s encloses every material-point displacement from the trigger
// through settling, including command latency. Subtract it once from the
// instantaneous solid clearance. A physical measurement has no tracking error.
inline bool unifiedFrame(const UnifiedMargin& table,const VbcPrimitiveFrame& frame,
    const Eigen::VectorXd& dq,const sensor_msgs::PointCloud2& cloud,const VbcGrid& grid,
    const TrackingMargins& occupied_floors,bool signing,double phase,UnifiedWitness& result) {
  struct Floors {double reserve,stop,occupied;};
  std::map<std::string,Floors> values;
  TrackingMargins query;
  for (const auto& link:occupied_floors) {
    const auto& row=table.at(link.first,dq);
    const double occupied_floor=std::max(UnifiedMargin::hardFloor(),link.second);
    const double occupied=occupied_floor+row.s+(signing?row.e:0.);
    values[link.first]={row.r,row.s,occupied};
    query[link.first]=std::max(occupied,signing?row.r:UnifiedMargin::hardFloor()+row.s);
  }
  return visitTrackingTube(frame,grid,query,0.,[&](int x,int y,int z,const Eigen::Vector3d& point,
      const VbcPrimitive& solid,double distance,double) {
    auto state=TrackingEvidenceGrid::state(cloud,x,y,z);
    if (state==1) return true;
    const auto& f=values.at(solid.link_name);
    const double predicted=distance-f.stop;
    const bool stopping=state==2 ? predicted<std::max(UnifiedMargin::hardFloor(),occupied_floors.at(solid.link_name))
                                 : predicted<UnifiedMargin::hardFloor();
    const bool cannot_sign=signing && distance<(state==2?f.occupied:f.reserve);
    if (!stopping && !cannot_sign) return true;
    result.result=stopping?"monitor_infeasible":"tracking_clearance";
    result.blocker=state==2?"occupied":"unknown";
    result.has_cell=true;
    result.cell=Eigen::Vector3i(x,y,z);
    result.point=point;
    result.link=solid.link_name;
    result.raw=distance;result.predicted=predicted;result.reserve=f.reserve;result.phase=phase;
    return false;
  });
}

inline bool unifiedGrid(const sensor_msgs::PointCloud2& cloud,VbcGrid& grid) {
  if (!TrackingEvidenceGrid::valid(cloud) || cloud.header.frame_id!="base_link" ||
      cloud.header.stamp.isZero()) return false;
  std::array<double,4> meta;
  std::memcpy(meta.data(),cloud.data.data(),sizeof(meta));
  grid.min=Eigen::Vector3d(meta[0],meta[1],meta[2]);
  grid.resolution=meta[3];
  grid.max=grid.min+meta[3]*Eigen::Vector3d(cloud.height-1,cloud.width-1,cloud.fields[4].count-1);
  return grid.min.allFinite() && grid.max.allFinite() && std::abs(grid.resolution-.05)<=1e-12;
}

} // namespace care_confidence_map
