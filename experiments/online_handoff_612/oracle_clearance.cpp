// Offline exact centre-lattice certificate for a sampled case014 joint pose.
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>
#include <fcl/fcl.h>

namespace {
using Vec = Eigen::Vector3d;
using Transform = Eigen::Transform<double, 3, Eigen::Isometry>;
using Shape = std::shared_ptr<fcl::CollisionGeometryd>;

double sdf(int kind, const double *half, const Vec &point) {
  Vec d = point.cwiseAbs()-Vec(half[0],half[1],half[2]);
  if (kind == 2) {
    d.x() = std::hypot(point.x(),point.y())-half[0];
    d.y() = -INFINITY;
  }
  return d.cwiseMax(0.).norm()+std::min(0.,d.maxCoeff());
}
}

// Reason 0 is success, 1 UNKNOWN, 2 OCCUPIED, 3 grid boundary, 4 real ground,
// 5 nonadjacent body collision. Fixed supports never exempt a moving link.
extern "C" int oracle_clearance(const double *poses, const int *kinds, const double *half,
                                const int *owners, int count, const unsigned char *grid,
                                const int *dims, const double *origin, double res,
                                const double *floor, int *which, double *gap) {
  which[0]=which[1]=which[2]=-1;
  *gap=INFINITY;
  thread_local std::vector<Shape> robot;
  thread_local std::vector<double> old_sizes;
  std::vector<double> sizes(half,half+3*count);
  if (sizes != old_sizes) {
    robot.clear();
    for (int i=0;i<count;++i) {
      const auto size=half+3*i;
      if (kinds[i]==1) robot.push_back(std::make_shared<fcl::Boxd>(2*size[0],2*size[1],2*size[2]));
      else robot.push_back(std::make_shared<fcl::Cylinderd>(size[0],2*size[2]));
    }
    old_sizes=sizes;
  }

  std::vector<Transform> tf(count);
  std::vector<Vec> extents(count);
  for (int p=0;p<count;++p) {
    const auto size=half+3*p;
    const auto T=poses+16*p;
    auto &frame=tf[p];
    frame.matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(T);
    const Vec c=frame.translation();
    const auto R=frame.linear();
    for (int j=0;j<3;++j) {
      extents[p][j]=kinds[p]==1 ? R.row(j).cwiseAbs().dot(Vec(size[0],size[1],size[2]))
                               : std::hypot(R(j,0),R(j,1))*size[0]+std::abs(R(j,2))*size[2];
    }
    const int owner=owners[p];
    if (owner==0) continue;
    const double unknown=floor[2*owner], occupied=floor[2*owner+1];
    const double limit=std::max(unknown,occupied);
    int lo[3],hi[3];
    *gap=c.z()-extents[p].z();
    if (*gap<0.) {which[0]=p;return 4;}
    for (int j=0;j<3;++j) {
      const double low=c[j]-extents[p][j], high=c[j]+extents[p][j];
      *gap=std::min(low-(origin[j]-.5*res), origin[j]+(dims[j]-.5)*res-high)-unknown;
      if (*gap<0.) {which[0]=p;return 3;}
      lo[j]=std::max(0,int(std::ceil((low-limit-origin[j])/res-1e-10)));
      hi[j]=std::min(dims[j]-1,int(std::floor((high+limit-origin[j])/res+1e-10)));
    }
    for (int x=lo[0];x<=hi[0];++x) for (int y=lo[1];y<=hi[1];++y) {
      for (int z=lo[2];z<=hi[2];++z) {
        const int flat=(x*dims[1]+y)*dims[2]+z;
        if (grid[flat]==1) continue;
        const Vec centre(origin[0]+x*res,origin[1]+y*res,origin[2]+z*res);
        const double d=sdf(kinds[p],size,R.transpose()*(centre-c));
        *gap=d-(grid[flat]==2?occupied:unknown);
        if (*gap < -1e-12) {which[0]=p;which[1]=flat;return grid[flat]==2?2:1;}
      }
    }
  }
  for(int a=0;a<count;++a) for(int b=a+1;b<count;++b) {
    if(std::abs(owners[a]-owners[b])<=1) continue;
    if(((tf[a].translation()-tf[b].translation()).cwiseAbs()-extents[a]-extents[b]).maxCoeff()>0)
      continue;
    fcl::CollisionRequestd request;
    fcl::CollisionResultd result;
    fcl::collide(robot[a].get(),tf[a],robot[b].get(),tf[b],request,result);
    if(result.isCollision()) {which[0]=a;which[2]=b;*gap=0.;return 5;}
  }
  *gap=INFINITY;
  return 0;
}

// Independent simulated environment check after selecting a route. The planning
// certificate above only reads the current observed map, never world occupancy.
extern "C" int oracle_actual_contact(const double *poses, const int *kinds, const double *half,
                                     int nbody, int count, int *pair) {
  std::vector<Transform> world(count);
  std::vector<Shape> shape(count);
  std::vector<Vec> extent(count);
  for (int j=0;j<count;++j) {
    if(kinds[j]==3) continue; // Ground plane already checked by oracle_clearance.
    const auto size=half+3*j;
    world[j].matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(poses+16*j);
    const auto rotation=world[j].linear();
    if(kinds[j]==1) shape[j]=std::make_shared<fcl::Boxd>(2*size[0],2*size[1],2*size[2]);
    else shape[j]=std::make_shared<fcl::Cylinderd>(size[0],2*size[2]);
    for(int k=0;k<3;++k)
      extent[j][k]=kinds[j]==1 ? rotation.row(k).cwiseAbs().dot(Vec(size[0],size[1],size[2]))
           : std::hypot(rotation(k,0),rotation(k,1))*size[0]+std::abs(rotation(k,2))*size[2];
  }
  for(int a=0;a<nbody;++a) for(int b=nbody;b<count;++b) {
    if(kinds[b]==3 ||
       ((world[a].translation()-world[b].translation()).cwiseAbs()-extent[a]-extent[b]).maxCoeff()>0)
      continue;
    fcl::CollisionRequestd request; fcl::CollisionResultd result;
    fcl::collide(shape[a].get(),world[a],shape[b].get(),world[b],request,result);
    if(result.isCollision()){pair[0]=a;pair[1]=b;return 1;}
  }
  return 0;
}
