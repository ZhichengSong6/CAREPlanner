// Independent representation: exact triangulated boxes and1024-sided capped
// cylinder meshes; analytic sphere/AABB. Native candidate uses convex solids.
#include <fcl/fcl.h>
#include <Eigen/Core>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <limits>
#include <vector>
namespace {
using Model=fcl::BVHModel<fcl::OBBRSSd>;
std::map<std::array<double,4>,std::shared_ptr<Model>> cache;
std::shared_ptr<Model> mesh(int kind,const double* d){
 std::array<double,4> key{{double(kind),d[0],d[1],d[2]}};
 auto found=cache.find(key);if(found!=cache.end())return found->second;
 std::vector<fcl::Vector3d> vertices;std::vector<fcl::Triangle> faces;
 if(kind==0){
  for(int i=0;i<8;++i)vertices.emplace_back((i&1)?d[0]:-d[0],(i&2)?d[1]:-d[1],(i&4)?d[2]:-d[2]);
  const int quads[6][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
  for(const auto& q:quads){faces.emplace_back(q[0],q[1],q[2]);faces.emplace_back(q[0],q[2],q[3]);}
 }else{
  constexpr int n=1024;const double pi=std::acos(-1.);
  for(int side=0;side<2;++side)for(int j=0;j<n;++j)vertices.emplace_back(d[0]*std::cos(2*pi*j/n),d[0]*std::sin(2*pi*j/n),side?d[1]:-d[1]);
  vertices.emplace_back(0,0,-d[1]);vertices.emplace_back(0,0,d[1]);
  for(int j=0;j<n;++j){const int k=(j+1)%n;faces.emplace_back(j,k,n+j);faces.emplace_back(k,n+k,n+j);faces.emplace_back(2*n,k,j);faces.emplace_back(2*n+1,n+j,n+k);}
 }
 auto result=std::make_shared<Model>();result->beginModel();result->addSubModel(vertices,faces);result->endModel();cache[key]=result;return result;
}
}
extern "C" double cube_reference32(int kind,const double* dimensions,
    const double* row_rotation,const double* position,const double* center){
 Eigen::Vector3d p(position[0],position[1],position[2]),c(center[0],center[1],center[2]);
 Eigen::Matrix3d rotation=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(row_rotation);
 if(kind==2)return std::max(0.,((p-c).cwiseAbs().array()-.025).max(0.).matrix().norm()-dimensions[0]);
 Eigen::Vector3d local=rotation.transpose()*(c-p);
 const bool inside=kind==0?(local.cwiseAbs().array()<=Eigen::Map<const Eigen::Vector3d>(dimensions).array()).all():std::hypot(local.x(),local.y())<=dimensions[0]&&std::abs(local.z())<=dimensions[1];
 if(inside||(p-c).cwiseAbs().maxCoeff()<=.025)return 0.;
 fcl::Transform3d pose=fcl::Transform3d::Identity(),box_pose=fcl::Transform3d::Identity();pose.linear()=rotation;pose.translation()=p;box_pose.translation()=c;
 fcl::CollisionObjectd body(mesh(kind,dimensions),pose),cube(std::make_shared<fcl::Boxd>(.05,.05,.05),box_pose);
 fcl::CollisionRequestd collision;fcl::CollisionResultd hit;fcl::collide(&body,&cube,collision,hit);if(hit.isCollision())return 0.;
 fcl::DistanceRequestd request;request.enable_signed_distance=false;request.enable_nearest_points=true;request.distance_tolerance=1e-9;
 fcl::DistanceResultd result;fcl::distance(&body,&cube,request,result);
 return std::isfinite(result.min_distance)?std::max(0.,result.min_distance):std::numeric_limits<double>::quiet_NaN();
}
