// Offline independent libFCL reference, reusing the validated scene_geometry
// CollisionObjectd/DistanceRequestd API. The candidate implementation uses
// HPP-FCL instead. No mesh tessellation or optional Python binding is needed.
#include <fcl/fcl.h>
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
extern "C" double cube_reference32(int kind,const double* dimensions,
    const double* row_major_rotation,const double* position,const double* center) {
  std::shared_ptr<fcl::CollisionGeometryd> shape;
  if(kind==0)shape=std::make_shared<fcl::Boxd>(2*dimensions[0],2*dimensions[1],2*dimensions[2]);
  else if(kind==1)shape=std::make_shared<fcl::Cylinderd>(dimensions[0],2*dimensions[1]);
  else if(kind==2)shape=std::make_shared<fcl::Sphered>(dimensions[0]);
  else return std::numeric_limits<double>::quiet_NaN();
  fcl::Transform3d pose=fcl::Transform3d::Identity(),cube_pose=fcl::Transform3d::Identity();
  pose.linear()=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(row_major_rotation);
  pose.translation()=Eigen::Vector3d(position[0],position[1],position[2]);
  cube_pose.translation()=Eigen::Vector3d(center[0],center[1],center[2]);
  auto cube_shape=std::make_shared<fcl::Boxd>(.05,.05,.05);
  fcl::CollisionObjectd body(shape,pose),cube(cube_shape,cube_pose);
  fcl::CollisionRequestd collision;fcl::CollisionResultd contact;
  fcl::collide(&body,&cube,collision,contact);if(contact.isCollision())return 0.;
  fcl::DistanceRequestd request;request.enable_signed_distance=false;
  request.enable_nearest_points=true;request.distance_tolerance=1e-9;
  fcl::DistanceResultd result;fcl::distance(&body,&cube,request,result);
  if(!std::isfinite(result.min_distance))return std::numeric_limits<double>::quiet_NaN();
  return std::max(0.,result.min_distance);
}
