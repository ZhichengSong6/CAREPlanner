// Pure offline geometry ABI. No ROS, scene files, map state or planner startup.
#include <hpp/fcl/distance.h>
#include <hpp/fcl/shape/geometric_shapes.h>
#include <Eigen/Core>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
namespace { thread_local std::string error; }
extern "C" const char* cube_error32() { return error.c_str(); }
extern "C" int cube_distances32(const double* shapes, int n,
    const double* centers, int m, double resolution, double* result) {
  try {
    if (!shapes || !centers || !result || n<1 || m<1 || resolution!=.05)
      throw std::runtime_error("invalid geometry batch");
    hpp::fcl::Box cube(resolution,resolution,resolution);
    hpp::fcl::DistanceRequest request(true); request.gjk_tolerance=1e-9;
    for (int i=0; i<n; ++i) {
      const double* s=shapes+18*i;
      Eigen::Vector3d position(s[1],s[2],s[3]);
      Eigen::Matrix3d rotation=Eigen::Map<const Eigen::Matrix3d>(s+4);
      if (!position.allFinite() || !rotation.allFinite() ||
          (rotation.transpose()*rotation-Eigen::Matrix3d::Identity()).norm()>1e-8)
        throw std::runtime_error("invalid primitive pose");
      std::unique_ptr<hpp::fcl::ShapeBase> shape;
      if (s[0]==0 && s[13]>0 && s[14]>0 && s[15]>0)
        shape.reset(new hpp::fcl::Box(2*s[13],2*s[14],2*s[15]));
      else if (s[0]==1 && s[16]>0 && s[17]>0)
        shape.reset(new hpp::fcl::Cylinder(s[16],2*s[17]));
      else if (s[0]==2 && s[16]>0) shape.reset(new hpp::fcl::Sphere(s[16]));
      else throw std::runtime_error("invalid native primitive dimensions/kind");
      for (int j=0; j<m; ++j) {
        Eigen::Vector3d center(centers[3*j],centers[3*j+1],centers[3*j+2]);
        if (!center.allFinite()) throw std::runtime_error("invalid cube center");
        hpp::fcl::DistanceResult distance;
        double value=hpp::fcl::distance(shape.get(),hpp::fcl::Transform3f(rotation,position),
            &cube,hpp::fcl::Transform3f(Eigen::Matrix3d::Identity(),center),request,distance);
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite FCL result");
        result[i*m+j]=value;
      }
    }
    return 0;
  } catch (const std::exception& exception) { error=exception.what(); return 1; }
}
