// Read-only native path preview for the certified-path service.
#include <care_confidence_map/unified_reference_audit.hpp>
#include <care_confidence_map/envelope_speed_cap.hpp>
#include <ros/serialization.h>
#include <numeric>
#include <memory>

using namespace care_confidence_map;
namespace {
const std::array<std::string,7> links{{"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"}};
thread_local std::string last_error;
struct Audit {
  TrajectoryRiskEvaluator fk;
  VbcPrimitiveModel geometry;
  UnifiedMargin margin;
  TrackingMargins occupied;
  sensor_msgs::PointCloud2 cloud;
  VbcGrid grid;
};
template<class Op> int guarded(Op op) {
  try {last_error.clear();op();return 0;}
  catch(const std::exception& e){last_error=e.what();return -1;}
}
}

extern "C" const char* care_reference_error() {return last_error.c_str();}
extern "C" void* care_reference_create(const char* kinematics,const char* solids,const char* expected_sha) {
  std::unique_ptr<Audit> a(new Audit());
  if(guarded([&] {
    std::string error;
    if(!a->fk.initializeKinematics(kinematics,"base_link",&error) ||
       !a->geometry.load(solids,{"base_link"},&error)) throw std::runtime_error(error);
    a->margin.loadEnvironment(solids,a->fk.activeJointNames());
    if(!a->margin.enabled() || a->margin.phased()) throw std::runtime_error("speed profile requires the one-dimensional G2 table");
    if (a->margin.sha() != expected_sha) throw std::runtime_error("native profile envelope hash differs");
    a->occupied=loadTrackingMargins(solids);
  })) return nullptr;
  return a.release();
}
extern "C" void care_reference_destroy(Audit* a) {delete a;}
extern "C" int care_reference_grid(Audit* a,const unsigned char* states,const int* dims,
                                    const double* origin,double res,uint64_t ns) {
  return guarded([&] {
    a->cloud=TrackingEvidenceGrid::make(dims[0],dims[1],dims[2],{origin[0],origin[1],origin[2]},res);
    a->cloud.header.frame_id="base_link";
    a->cloud.header.stamp.fromNSec(ns);
    for(int x=0;x<dims[0];++x) for(int y=0;y<dims[1];++y)
      std::memcpy(&a->cloud.data[TrackingEvidenceGrid::offset(a->cloud,x,y,0)],
                  states+(x*dims[1]+y)*dims[2],dims[2]);
    if(!unifiedGrid(a->cloud,a->grid)) throw std::runtime_error("invalid speed profile grid");
  });
}

// Effective clearance is min(UNKNOWN distance, OCCUPIED distance minus its
// pre-existing extra floor). Outside cells are UNKNOWN, as in unifiedFrame.
extern "C" int care_reference_distances(Audit* a,const double* qs,size_t n,double* output) {
  return guarded([&] {
    std::vector<Eigen::VectorXd> poses;
    for(size_t i=0;i<n;++i) poses.emplace_back(Eigen::Map<const Eigen::VectorXd>(qs+7*i,7));
    std::vector<VbcPrimitiveFrame> frames;
    std::string error;
    if(!a->geometry.computeTrajectory(a->fk,poses,&frames,&error)) throw std::runtime_error(error);
    for(size_t i=0;i<n;++i) {
      double* best=output+7*i;
      std::fill(best,best+7,std::numeric_limits<double>::infinity());
      for(const auto& p:frames.at(i).primitives) {
        const auto j=std::distance(links.begin(),std::find(links.begin(),links.end(),p.link_name));
        if(j==7) throw std::runtime_error("unmapped moving link");
        const double extra=std::max(0.,a->occupied.at(p.link_name)-a->margin.hardFloor());
        for(double radius=.05;;radius*=2.) {
          const double scan=std::min(radius,best[j])+extra;
          const auto ext=p.aabbHalfExtent(std::max(0.,scan)+1e-12);
          Eigen::Vector3i lo=((p.center-ext-a->grid.min)/a->grid.resolution).array().ceil().cast<int>();
          Eigen::Vector3i hi=((p.center+ext-a->grid.min)/a->grid.resolution).array().floor().cast<int>();
          for(int x=lo.x();x<=hi.x();++x) for(int y=lo.y();y<=hi.y();++y) for(int z=lo.z();z<=hi.z();++z) {
            const auto state=TrackingEvidenceGrid::state(a->cloud,x,y,z);
            if(state==1) continue;
            const Eigen::Vector3d pt=a->grid.min+a->grid.resolution*Eigen::Vector3d(x,y,z);
            best[j]=std::min(best[j],p.signedDistance(pt)-(state==2?extra:0.));
          }
          if(best[j]<=radius) break;
        }
      }
    }
  });
}
extern "C" int care_reference_verdict(Audit* a,const unsigned char* bytes,size_t count) {
  return guarded([&] {
    trajectory_msgs::JointTrajectory t;
    ros::serialization::IStream input(const_cast<unsigned char*>(bytes),count);
    ros::serialization::deserialize(input,t);
    if(t.joint_names!=a->fk.activeJointNames() || t.points.size()<2 || t.points.size()>4096)
      throw std::runtime_error("invalid native profile shape");
    std::vector<int> map(7),indices(t.points.size());
    std::iota(map.begin(),map.end(),0);std::iota(indices.begin(),indices.end(),0);
    std::vector<Eigen::VectorXd> q;
    std::vector<double> times;
    for(const auto& p:t.points) {
      const double s=p.time_from_start.toSec();
      if(p.positions.size()!=7 || p.velocities.size()!=7 ||
         !(times.empty()?s==0.:s>times.back())) throw std::runtime_error("invalid native profile knots");
      q.emplace_back(Eigen::Map<const Eigen::VectorXd>(p.positions.data(),7));
      if(!q.back().allFinite()) throw std::runtime_error("nonfinite profile");
      times.push_back(s);
    }
    std::string reason;
    if(!insideEnvelopeSpeedCap(a->margin,t,map,reason)) throw std::runtime_error(reason);
    UnifiedWitness w;
    ReferencePhaseSchedule schedule;
    reason=auditUnifiedReference(a->margin,a->geometry,a->fk,t,map,q,indices,times,
         trajectoryCurvatures(t,map),a->cloud,a->grid,a->occupied,schedule,w);
    if(reason!="pass") {
      std::ostringstream detail;detail<<reason<<" "<<w.result<<" "<<w.link<<" cell="<<w.cell.transpose()
          <<" lower_m="<<w.raw<<" margin_m="<<w.reserve<<" phase_s="<<w.phase;
      throw std::runtime_error(detail.str());
    }
  });
}
