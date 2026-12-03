#pragma once
#include <care_confidence_map/unified_margin.hpp>
namespace care_confidence_map {
inline bool antiTrapEnabled(){const char* v=std::getenv("CARE_ANTI_TRAP");const char* d=std::getenv("CARE_DIAGNOSTIC_RUN");return v&&d&&std::string(v)=="true"&&std::string(d)=="true";}
inline bool antiTrapAllows(double previous,double current,double escape,bool terminal=false){
 return terminal || current>=escape || current>=previous-1e-10;
}
struct UnknownNearest {double distance=std::numeric_limits<double>::infinity();Eigen::Vector3i cell=Eigen::Vector3i::Zero();};
inline std::map<std::string,UnknownNearest> antiTrapNearest(const VbcPrimitiveFrame& frame,const sensor_msgs::PointCloud2& cloud,const VbcGrid& grid){
 std::map<std::string,UnknownNearest> result;
 for(const auto& body:frame.primitives){auto& best=result[body.link_name];
  for(double radius=.05;;radius*=2.){
   const auto ext=body.aabbHalfExtent(std::max(0.,std::min(radius,best.distance))+1e-12);
   const Eigen::Vector3i lo=((body.center-ext-grid.min)/grid.resolution).array().ceil().cast<int>();
   const Eigen::Vector3i hi=((body.center+ext-grid.min)/grid.resolution).array().floor().cast<int>();
   for(int x=lo.x();x<=hi.x();++x)for(int y=lo.y();y<=hi.y();++y)for(int z=lo.z();z<=hi.z();++z){
    if(TrackingEvidenceGrid::state(cloud,x,y,z)!=0)continue;
    const double dd=body.signedDistance(grid.min+grid.resolution*Eigen::Vector3d(x,y,z));
    if(dd<best.distance){best.distance=dd;best.cell=Eigen::Vector3i(x,y,z);}
   }
   if(best.distance<=radius)break;
   if(radius>8.)throw std::runtime_error("anti_trap_unknown_query_unbounded");
  }
 }
 return result;
}
inline bool antiTrapAudit(const UnifiedMargin& table,const VbcPrimitiveModel& geometry,const TrajectoryRiskEvaluator& fk,
 const std::vector<Eigen::VectorXd>& q,const std::vector<double>& times,const sensor_msgs::PointCloud2& cloud,const VbcGrid& grid,
 const Eigen::Vector3d* goal,UnifiedWitness& witness,int& active,double& minimum_gap){
 std::vector<VbcPrimitiveFrame> frames;std::string error;if(!geometry.computeTrajectory(fk,q,&frames,&error))throw std::runtime_error(error);
 std::map<std::string,UnknownNearest> previous;active=0;minimum_gap=std::numeric_limits<double>::infinity();
 for(size_t k=0;k<frames.size();++k){
  bool terminal=false;
  if(goal){std::vector<FramePoseInBase> poses;if(!fk.computeFramePosesForConfiguration(q[k],{"EE_link"},&poses,&error)||poses.size()!=1)throw std::runtime_error("anti_trap_goal_fk");terminal=(poses[0].translation_base-*goal).norm()<=.02;}
  auto current=antiTrapNearest(frames[k],cloud,grid);
  for(const auto& row:current){const double escape=table.atSpeed(row.first,.02).r;minimum_gap=std::min(minimum_gap,row.second.distance-escape);
   if(k && row.second.distance<previous.at(row.first).distance){++active;
    if(!antiTrapAllows(previous.at(row.first).distance,row.second.distance,escape,terminal)){
     witness.result="tracking_clearance";witness.blocker="unknown";witness.has_cell=true;witness.cell=row.second.cell;witness.point=grid.min+grid.resolution*row.second.cell.cast<double>();witness.link=row.first;witness.raw=row.second.distance;witness.reserve=escape;witness.phase=times[k];witness.predicted=row.second.distance;return false;
    }
   }
  }
  previous=std::move(current);
 }
 return true;
}
}
