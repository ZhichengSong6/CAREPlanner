// Independent polyhedral reference for the offline native-primitive ABI.
// Boxes are exact12-triangle solids; cylinders are1024-sided inscribed prisms.
// Spheres use the analytic sphere/AABB distance. No production code is imported.
#include <hpp/fcl/distance.h>
#include <hpp/fcl/BVH/BVH_model.h>
#include <hpp/fcl/shape/geometric_shapes.h>
#include <Eigen/Core>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <vector>
namespace {
using Model=hpp::fcl::BVHModel<hpp::fcl::OBBRSS>;
std::map<std::array<double,4>,std::shared_ptr<Model>> cache;
std::shared_ptr<Model> mesh(int kind,const double* d) {
  std::array<double,4> key{{double(kind),d[0],d[1],d[2]}};
  auto found=cache.find(key);if(found!=cache.end())return found->second;
  std::vector<hpp::fcl::Vec3f> v;std::vector<hpp::fcl::Triangle> t;
  if(kind==0) {
    for(int i=0;i<8;++i)v.emplace_back((i&1)?d[0]:-d[0],(i&2)?d[1]:-d[1],(i&4)?d[2]:-d[2]);
    const int faces[6][4]={{0,1,3,2},{4,6,7,5},{0,4,5,1},{2,3,7,6},{0,2,6,4},{1,5,7,3}};
    for(const auto& f:faces){t.emplace_back(f[0],f[1],f[2]);t.emplace_back(f[0],f[2],f[3]);}
  } else {
    constexpr int n=1024;const double pi=std::acos(-1.);
    for(int side=0;side<2;++side)for(int j=0;j<n;++j)
      v.emplace_back(d[0]*std::cos(2*pi*j/n),d[0]*std::sin(2*pi*j/n),side?d[1]:-d[1]);
    v.emplace_back(0,0,-d[1]);v.emplace_back(0,0,d[1]);
    for(int j=0;j<n;++j){const int k=(j+1)%n;
      t.emplace_back(j,k,n+j);t.emplace_back(k,n+k,n+j);
      t.emplace_back(2*n,k,j);t.emplace_back(2*n+1,n+j,n+k);}
  }
  auto result=std::make_shared<Model>();result->beginModel();result->addSubModel(v,t);result->endModel();cache[key]=result;return result;
}
}
extern "C" double cube_reference32(int kind,const double* dimensions,
    const double* row_major_rotation,const double* position,const double* center) {
  Eigen::Vector3d p(position[0],position[1],position[2]),c(center[0],center[1],center[2]);
  Eigen::Matrix3d r=Eigen::Map<const Eigen::Matrix<double,3,3,Eigen::RowMajor>>(row_major_rotation);
  if(kind==2)return std::max(0.,((p-c).cwiseAbs().array()-.025).max(0.).matrix().norm()-dimensions[0]);
  // Mesh surface distance needs explicit containment handling for solids.
  const Eigen::Vector3d local=r.transpose()*(c-p);
  const bool center_inside=kind==0 ? (local.cwiseAbs().array()<=Eigen::Map<const Eigen::Vector3d>(dimensions).array()).all()
    : std::hypot(local.x(),local.y())<=dimensions[0] && std::abs(local.z())<=dimensions[1];
  if(center_inside || (p-c).cwiseAbs().maxCoeff()<=.025)return 0.;
  auto body=mesh(kind,dimensions);hpp::fcl::Box cube(.05,.05,.05);
  hpp::fcl::DistanceRequest request(true);request.gjk_tolerance=1e-10;
  hpp::fcl::DistanceResult result;
  return std::max(0.,hpp::fcl::distance(body.get(),hpp::fcl::Transform3f(r,p),&cube,
    hpp::fcl::Transform3f(Eigen::Matrix3d::Identity(),c),request,result));
}
