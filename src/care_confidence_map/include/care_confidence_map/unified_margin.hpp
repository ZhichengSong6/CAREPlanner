#pragma once

#include <care_confidence_map/tracking_safety.hpp>
#include <care_confidence_map/tracking_evidence_grid.hpp>
#include <care_confidence_map/reference_phase.hpp>
#include <care_confidence_map/issued_reference_phase.hpp>
#include <array>
#include <algorithm>

namespace care_confidence_map {

inline bool unifiedMarginEnabled() {
  const char* flag=std::getenv("CARE_UNIFIED_MARGIN");
  return flag && std::string(flag)=="true";
}

inline bool envelopeSpeedCapEnabled() {
  const char* flag=std::getenv("CARE_SPEED_CAP_FROM_ENVELOPE");
  return flag && std::string(flag)=="true";
}

inline bool phaseEnvelopeEnabled() {
  const char* flag=std::getenv("CARE_PHASE_ENVELOPE");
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
    std::vector<UnifiedRow> rows;
    std::map<unsigned,std::vector<UnifiedRow>> phases;
    double maximum=0.;
  };
  std::map<std::string,Link> links_;
  std::vector<double> upper_{1e-6,.01,.03,.08,.18,.4,1.,2.,4.,8.,16.};
  std::string sha_;
  std::string phase_sha_;
  double settle_=0., start_=0.;
  static std::vector<double> numbers(const boost::property_tree::ptree& tree,const std::string& key) {
    std::vector<double> result;
    for (const auto& item:tree.get_child(key)) {
      const auto val=item.second.get_value<std::string>();
      result.push_back(val=="null" ? std::numeric_limits<double>::quiet_NaN() : item.second.get_value<double>());
    }
    return result;
  }
  static bool validEdges(const std::vector<double>& e) {
    const std::vector<double> legacy{1e-6,.01,.03,.08,.18,.4,1.,2.,4.,8.,16.};
    const std::vector<double> r1{0.,.01,.02,.04,.06,.08,.10,.13,.18,.25,.30,.4,1.,2.,4.,8.,16.};
    return e==legacy || e==r1;
  }
public:
  static constexpr double hardFloor() {return .005;}
  bool enabled() const {return !links_.empty();}
  const std::string& sha() const {return sha_;}
  bool phased() const {return !phase_sha_.empty();}
  const std::string& phaseSha() const {return phase_sha_;}
  double settleTime() const {return settle_;}
  double startTime() const {return start_;}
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
        !validEdges(edges) ||
        tree.get_child("links").size()!=7) throw std::runtime_error("unified calibration identity mismatch");
    upper_=edges;
    std::map<std::string,Link> loaded;
    for (const std::string key:{"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"}) {
      auto& link=loaded[key];
      link.rows.resize(upper_.size());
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
    phase_sha_.clear();
    links_=std::move(loaded);
  }
  void loadPhase(const std::string& file,const std::string& urdf,const std::vector<std::string>& joints) {
    if(!enabled()) throw std::runtime_error("phase calibration requires a frozen speed domain");
    boost::property_tree::ptree tree;
    boost::property_tree::read_json(file,tree);
    std::vector<std::string> names;
    for(const auto& x:tree.get_child("joint_names")) names.push_back(x.second.get_value<std::string>());
    const auto edges=numbers(tree,"speed_upper_mps");
    const auto start=tree.get<double>("T_start_s"),settle=tree.get<double>("T_settle_s");
    if(tree.get<std::string>("schema")!="care_phase_envelope_v1" || names!=joints ||
       tree.get<std::string>("urdf_sha256")!=trackingUrdfDigest(urdf) ||
       tree.get<double>("hard_floor_m")!=hardFloor() || edges.size()!=upper_.size() ||
       !std::equal(edges.begin(),edges.end(),upper_.begin()) || tree.get_child("links").size()!=links_.size() ||
       !std::isfinite(start) || !(start>0.) || !std::isfinite(settle) || !(settle>0.))
      throw std::runtime_error("inconsistent phase table identity");
    auto loaded=links_;
    for(auto& link:loaded) {
      const auto& root=tree.get_child("links."+link.first);
      const auto lever=numbers(root,"lever_m");
      const auto& group=root.get_child("phases");
      if(lever.size()!=7 || !std::equal(lever.begin(),lever.end(),link.second.lever.begin()) ||
         root.get<double>("max_calibrated_speed_mps")!=link.second.maximum || group.size()!=5)
          throw std::runtime_error("different phase calibration domain: "+link.first);
      for(unsigned p:{Hold,Start,Cruise,Decel,Brake}) {
        link.second.phases[p].resize(upper_.size());
        const auto& rows=group.get_child(referencePhaseName(p));
        if(rows.size()!=upper_.size()) throw std::runtime_error("incomplete phase table");
        size_t index=0;
        double prev_e=0.,prev_s=0.;
        for(const auto& item:rows) {
          auto& row=link.second.phases[p][index];
          const auto& x=item.second;
          if(x.data()=="null") {row=UnifiedRow{}; ++index;continue;}
          const auto e=x.get<double>("e_m"),s=x.get<double>("s_m"),tau=x.get<double>("tau_s");
          const auto r=(hardFloor()+e)+s;
          if(!std::isfinite(r) || !std::isfinite(tau) || tau<0. || e<prev_e || s<prev_s ||
            !std::isfinite(x.get<double>("r_m")) || std::abs(x.get<double>("r_m")-r)>1e-12 ||
            (p==Hold && (index!=0 || s!=0.))) throw std::runtime_error("invalid phase clearance row");
          row={e,s,r,tau,true};prev_e=e;prev_s=s;++index;
        }
      }
    }
    links_=std::move(loaded);settle_=settle;start_=start;phase_sha_=trackingUrdfDigest(file);
  }
  void loadEnvironment(const std::string& urdf,const std::vector<std::string>& joints) {
    const char* file=std::getenv("CARE_BRAKE_START_ENVELOPE_FILE");
    const char* floor=std::getenv("CARE_UNKNOWN_HARD_FLOOR_M");
    const std::string header=__FILE__;
    const auto include=header.rfind("/include/care_confidence_map/");
    const std::string selected=file&&*file ? file : include!=std::string::npos ?
        header.substr(0,include)+"/config/brake_start_envelope_r1.json" : "src/care_confidence_map/config/brake_start_envelope_r1.json";
    const auto digest=trackingUrdfDigest(selected);
    const bool diagnostic=std::getenv("CARE_DIAGNOSTIC_RUN") && std::string(std::getenv("CARE_DIAGNOSTIC_RUN"))=="true";
    const bool old=std::getenv("CARE_DIAG_OLD_BRAKE_TABLE") && std::string(std::getenv("CARE_DIAG_OLD_BRAKE_TABLE"))=="true";
    const bool r2=diagnostic && std::getenv("CARE_DIAG_VALIDATED_R2") && std::string(std::getenv("CARE_DIAG_VALIDATED_R2"))=="true";
    if(digest!="77d983bfbdcbcecf5f72c8be97666a6e0e602b6dc75782628e53a8d08a616193" &&
       !(diagnostic && old && digest=="fb9fc5df85b6f791aef9ea5e938b389e5de6d687d1c18354612b61f8dddb2c8b") &&
       !(r2 && digest=="28114faa380896d85c411ea14fcde75a48e288110ae401d76994db99a0ae0357"))
      throw std::runtime_error("unapproved brake table; old table requires explicit diagnostic flag");
    load(selected,urdf,joints,floor?boost::lexical_cast<double>(floor):hardFloor());
    if(phaseEnvelopeEnabled()) {
      const char* phase=std::getenv("CARE_PHASE_ENVELOPE_FILE");
      if(!phase || !*phase) throw std::runtime_error("missing CARE_PHASE_ENVELOPE_FILE");
      loadPhase(phase,urdf,joints);
    }
  }
  double speed(const std::string& name,const Eigen::VectorXd& dq) const {
    const auto& link=links_.at(name);
    if (dq.size()!=7 || !dq.allFinite()) throw std::invalid_argument("incomplete joint velocity");
    double speed=0.;
    for (int j=0;j<7;++j) {
      // Match Python binary64 arithmetic even with a compiler that supports FMA.
      const volatile double product=link.lever[j]*std::abs(dq[j]);
      speed+=product;
    }
    return speed;
  }
  double cap(const std::string& name) const {return links_.at(name).maximum;}
  const std::array<double,7>& levers(const std::string& name) const { return links_.at(name).lever; }

  // Invert the calibrated contiguous prefix of closed-upper-edge bins. Between
  // knots the nearest endpoint can be half an interval away. Keep that travelled
  // distance in addition to the original static/stop/tracking envelope.
  double solverSpeedLimit(const std::string& name,double clearance,double half_interval) const {
    if (phased() || !std::isfinite(clearance) || !std::isfinite(half_interval) || half_interval<0.)
      throw std::invalid_argument("invalid one-dimensional solver speed query");
    const auto& link=links_.at(name);
    double safe=0.;
    for (size_t i=0;i<upper_.size();++i) {
      const auto& row=link.rows[i];
      if (!row.supported || clearance<row.r) break;
      const double end=std::min(upper_[i],link.maximum);
      const double inside=half_interval>0. ? (clearance-row.r)/half_interval : end;
      safe=std::max(safe,std::min(end,inside));
      if (inside<end || end==link.maximum) break;
    }
    return safe;
  }

  double maximumRatio(const Eigen::VectorXd& dq,std::string* owner=nullptr) const {
    double ratio=0.;
    for (const auto& item:links_) {
      const double v=speed(item.first,dq);
      const double current=v==0. ? 0. : v/item.second.maximum;
      if(current>ratio) {
        ratio=current;
        if(owner) *owner=item.first;
      }
    }
    return ratio;
  }
  const UnifiedRow& atSpeed(const std::string& name,double speed) const {
    const auto& link=links_.at(name);
    if(!std::isfinite(speed) || speed<0.)throw UnsupportedUnifiedSpeed(name);
    const auto i=std::lower_bound(upper_.begin(),upper_.end(),speed)-upper_.begin();
    if (speed>link.maximum || size_t(i)>=upper_.size() || !link.rows[i].supported)
      throw UnsupportedUnifiedSpeed(name);
    return link.rows[i];
  }
  const UnifiedRow& at(const std::string& name,const Eigen::VectorXd& dq) const {
    return atSpeed(name,this->speed(name,dq));
  }
  UnifiedRow atPhaseSpeed(const std::string& name,double speed,unsigned phases) const {
    const auto& link=links_.at(name);
    const auto b=static_cast<size_t>(std::lower_bound(upper_.begin(),upper_.end(),speed)-upper_.begin());
    if(!phased() || !std::isfinite(speed) || speed<0. || speed>link.maximum ||
       b>=upper_.size() || !phases || (phases & ~allReferencePhases)) throw UnsupportedUnifiedSpeed(name);
    UnifiedRow result;
    for(unsigned p:{Hold,Start,Cruise,Decel,Brake}) if(phases & p) {
      // A nonzero speed cannot be the hold side of a mixed interval.
      if(p==Hold && b!=0 && phases!=Hold) continue;
      const auto& row=link.phases.at(p)[b];
      if(!row.supported) throw UnsupportedUnifiedSpeed(name+"/"+referencePhaseName(p));
      result.e=std::max(result.e,row.e);result.s=std::max(result.s,row.s);
      result.r=std::max(result.r,row.r);result.tau=std::max(result.tau,row.tau);result.supported=true;
    }
    if(!result.supported) throw UnsupportedUnifiedSpeed(name);
    return result;
  }
  UnifiedRow at(const std::string& name,const Eigen::VectorXd& dq,unsigned phases) const {
    return phased()?atPhaseSpeed(name,speed(name,dq),phases):at(name,dq);
  }
};

struct UnifiedWitness {
  std::string result="pass",blocker="none";
  Eigen::Vector3i cell=Eigen::Vector3i::Zero();
  Eigen::Vector3d point=Eigen::Vector3d::Zero();
  std::string link;
  double raw=0.,predicted=0.,reserve=0.,phase=0.;
  unsigned phase_mask=0;
  bool has_cell=false;
};

inline bool startRecoveryEnabled() {
  const char* v=std::getenv("CARE_START_RECOVERY");
  const char* d=std::getenv("CARE_DIAGNOSTIC_RUN");
  return v && std::string(v)=="true" && d && std::string(d)=="true";
}
// Diagnostic recovery changes only a pre-existing UNKNOWN planning-margin
// violation. Occupied checks and the physical h+s stopping test stay strict.
struct StartRecovery {
  VbcPrimitiveFrame initial;
  Eigen::VectorXd velocity;
  double acceleration=.5;
  double maximumSpeed(const UnifiedMargin& table,const std::string& link,double t) const {
    if(velocity.size()!=7 || !velocity.allFinite() || !std::isfinite(t) || t<0.)return -1.;
    Eigen::VectorXd brake=(velocity.cwiseAbs().array()-acceleration*t).max(0.).matrix();
    return table.speed(link,brake);
  }
  double solverLimit(const UnifiedMargin& table,const std::string& link,double original,
      double initial_clearance,double phase,double* braking=nullptr) const {
    if(braking)*braking=-1.;
    if(!startRecoveryEnabled() || velocity.size()!=7 || !velocity.allFinite() || phase<0. ||
       phase>velocity.cwiseAbs().maxCoeff()/acceleration+1e-9 || initial_clearance>=table.at(link,velocity).r)return original;
    const double value=maximumSpeed(table,link,phase);
    if(braking)*braking=value;
    return std::max(original,value);
  }
  double reserve(const UnifiedMargin& table,const VbcPrimitive& body,const Eigen::Vector3d& point,
      const Eigen::VectorXd& current,double phase,const UnifiedRow& row) const {
    if(!startRecoveryEnabled() || velocity.size()!=7 || phase<0. ||
       phase>velocity.cwiseAbs().maxCoeff()/acceleration+1e-9)return row.r;
    double d0=std::numeric_limits<double>::infinity();
    for(const auto& p:initial.primitives)if(p.link_name==body.link_name)d0=std::min(d0,p.signedDistance(point));
    if(!std::isfinite(d0) || d0>=table.at(body.link_name,velocity).r ||
       table.speed(body.link_name,current)>maximumSpeed(table,body.link_name,phase)+1e-9)return row.r;
    // Never worsen the initial deficit, never remove the h+s stop enclosure.
    return std::max(UnifiedMargin::hardFloor()+row.s,std::min(row.r,d0));
  }
};

// Same rigid material geometry and 32-vertex cylinder rim correction as the
// empirical calibration. At a physical hold the signed q must still own e_hold.
inline double heldMaterialErrorUpper(const VbcPrimitive& measured,const VbcPrimitive& target) {
  if(measured.link_name!=target.link_name || measured.collision_index!=target.collision_index ||
     measured.kind!=target.kind) throw std::invalid_argument("different held collision primitive");
  const Eigen::Matrix3d rotation=measured.rotation-target.rotation;
  const Eigen::Vector3d offset=measured.center-target.center;
  double upper=0.;
  if(measured.kind==PrimitiveKind::Box) {
    for(int x:{-1,1}) for(int y:{-1,1}) for(int z:{-1,1}) {
      const Eigen::Vector3d p(x*measured.half_size.x(),y*measured.half_size.y(),z*measured.half_size.z());
      upper=std::max(upper,(offset+rotation*p).norm());
    }
  } else if(measured.kind==PrimitiveKind::Cylinder) {
    const double pi=std::acos(-1.);
    for(int j=0;j<32;++j) for(int z:{-1,1}) {
      const Eigen::Vector3d p(measured.radius*std::cos(2.*pi*j/32),measured.radius*std::sin(2.*pi*j/32),
                              z*measured.half_length);
      upper=std::max(upper,(offset+rotation*p).norm());
    }
    upper+=rotation.norm()/std::sqrt(2.)*measured.radius*(1.-std::cos(pi/32.));
  } else throw std::invalid_argument("unsupported phase calibration primitive");
  return upper;
}

// The radius s encloses every material-point displacement from the trigger
// through settling, including command latency. Subtract it once from the
// instantaneous solid clearance. A physical measurement has no tracking error.
inline bool unifiedFrame(const UnifiedMargin& table,const VbcPrimitiveFrame& frame,
    const Eigen::VectorXd& dq,const sensor_msgs::PointCloud2& cloud,const VbcGrid& grid,
    const TrackingMargins& occupied_floors,bool signing,double phase,UnifiedWitness& result,
    unsigned phases=allReferencePhases,const StartRecovery* recovery=nullptr) {
  struct Floors {double reserve,stop,occupied;};
  std::map<std::string,Floors> values;
  TrackingMargins query;
  for (const auto& link:occupied_floors) {
    const auto row=table.at(link.first,dq,phases);
    const double occupied_floor=std::max(UnifiedMargin::hardFloor(),link.second);
    const double occupied=table.phased() && signing ?
        occupied_floor+(row.r-UnifiedMargin::hardFloor()) : occupied_floor+row.s+(signing?row.e:0.);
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
    const auto row=table.at(solid.link_name,dq,phases);
    const double reserve=state==0 && signing && recovery ? recovery->reserve(table,solid,point,dq,phase,row):f.reserve;
    const bool cannot_sign=signing && distance<(state==2?f.occupied:reserve);
    if (!stopping && !cannot_sign) return true;
    result.result=stopping?"monitor_infeasible":"tracking_clearance";
    result.blocker=state==2?"occupied":"unknown";
    result.has_cell=true;
    result.cell=Eigen::Vector3i(x,y,z);
    result.point=point;
    result.link=solid.link_name;
    result.raw=distance;result.predicted=predicted;result.reserve=f.reserve;result.phase=phase;result.phase_mask=phases;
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

// Both the final verifier and tracker consume an actual issued history through
// the measured source time. An unknown predecessor keeps every phase active.
inline bool measuredIssuedFrame(const UnifiedMargin& table,const VbcPrimitiveFrame& measured,
    const Eigen::VectorXd& velocity,const sensor_msgs::PointCloud2& cloud,const VbcGrid& grid,
    const TrackingMargins& occupied,const IssuedReferencePhase& issued,const VbcPrimitiveModel& model,
    TrajectoryRiskEvaluator& fk,UnifiedWitness& witness,std::string& reason) {
  const bool held=table.phased() && issued.phases==Hold;
  Eigen::VectorXd v=velocity;
  if(held) {
    if(issued.q.size()!=7 || v.lpNorm<Eigen::Infinity>()>.001) {
      reason="phase_hold_outside_physical_stationarity";return false;
    }
    v.setZero();
  }
  if(!unifiedFrame(table,measured,v,cloud,grid,occupied,false,0.,witness,issued.phases)) return false;
  if(!held) return true;
  std::vector<VbcPrimitiveFrame> ref;std::string error;
  if(!model.computeTrajectory(fk,{issued.q},&ref,&error) ||
      ref.front().primitives.size()!=measured.primitives.size()) {
    reason="phase_hold_reference_fk_unavailable";return false;
  }
  for(size_t j=0;j<measured.primitives.size();++j) {
    const auto& physical=measured.primitives[j];
    const double actual=heldMaterialErrorUpper(physical,ref.front().primitives[j]);
    const double bound=table.atPhaseSpeed(physical.link_name,0.,Hold).e;
    if(!std::isfinite(actual) || actual>bound) {
      std::ostringstream out;
      out<<std::setprecision(17)<<"phase_hold_tracking_error link="<<physical.link_name
         <<" actual_upper_m="<<actual<<" frozen_e_hold_m="<<bound;
      reason=out.str();return false;
    }
  }
  if(!unifiedFrame(table,ref.front(),v,cloud,grid,occupied,true,0.,witness,Hold)) {
    reason="phase_hold_reference_clearance link="+witness.link;return false;
  }
  return true;
}

} // namespace care_confidence_map
