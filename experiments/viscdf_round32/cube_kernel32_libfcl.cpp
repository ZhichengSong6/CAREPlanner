// Offline candidate using the already validated libFCL CollisionObject API.
// Same21 native primitive geometry and18-double ABI, independent of HPP-FCL.
#include <fcl/fcl.h>
#include <Eigen/Core>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
namespace {thread_local std::string error;}
extern "C" const char* cube_error32(){return error.c_str();}
extern "C" int cube_distances32(const double* data,int n,const double* centers,
    int m,double resolution,double* out) {
  try {
    if(n<1||m<1||resolution!=.05)throw std::runtime_error("invalid cube batch");
    auto cube_shape=std::make_shared<fcl::Boxd>(.05,.05,.05);
    fcl::CollisionRequestd collision;fcl::DistanceRequestd request;
    request.enable_signed_distance=false;request.enable_nearest_points=true;request.distance_tolerance=1e-9;
    for(int i=0;i<n;++i){const double* s=data+18*i;
      std::shared_ptr<fcl::CollisionGeometryd> shape;
      if(s[0]==0&&s[13]>0&&s[14]>0&&s[15]>0)shape=std::make_shared<fcl::Boxd>(2*s[13],2*s[14],2*s[15]);
      else if(s[0]==1&&s[16]>0&&s[17]>0)shape=std::make_shared<fcl::Cylinderd>(s[16],2*s[17]);
      else if(s[0]==2&&s[16]>0)shape=std::make_shared<fcl::Sphered>(s[16]);
      else throw std::runtime_error("invalid native primitive");
      fcl::Transform3d pose=fcl::Transform3d::Identity();
      pose.linear()=Eigen::Map<const Eigen::Matrix3d>(s+4);pose.translation()=Eigen::Vector3d(s[1],s[2],s[3]);
      if(!pose.matrix().allFinite()||(pose.linear().transpose()*pose.linear()-Eigen::Matrix3d::Identity()).norm()>1e-8)
        throw std::runtime_error("invalid native pose");
      fcl::CollisionObjectd body(shape,pose);
      for(int j=0;j<m;++j){fcl::Transform3d box_pose=fcl::Transform3d::Identity();
        box_pose.translation()=Eigen::Vector3d(centers[3*j],centers[3*j+1],centers[3*j+2]);
        if(!box_pose.matrix().allFinite())throw std::runtime_error("invalid cube center");
        fcl::CollisionObjectd cube(cube_shape,box_pose);fcl::CollisionResultd hit;
        fcl::collide(&body,&cube,collision,hit);
        if(hit.isCollision()){out[i*m+j]=-1.;continue;}
        fcl::DistanceResultd result;fcl::distance(&body,&cube,request,result);
        if(!std::isfinite(result.min_distance)||result.min_distance<0)throw std::runtime_error("invalid separated distance");
        out[i*m+j]=result.min_distance;
      }
    }
    return 0;
  }catch(const std::exception& exception){error=exception.what();return 1;}
}
