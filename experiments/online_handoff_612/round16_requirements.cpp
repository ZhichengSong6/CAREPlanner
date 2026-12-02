// Offline centre requirements. Self-collision is tested against actual meshes separately.
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
extern "C" void requirements(const double*poses,int n,const int*kinds,const double*half,
 const int*owners,int count,const double*margins,uint64_t*hard,uint64_t*reserve,unsigned char*valid){
 constexpr int nx=38,ny=38,nz=23,words=(nx*ny*nz+63)/64;const double origin[3]={-.95,-.95,0.};const int dims[3]={nx,ny,nz};
#pragma omp parallel for schedule(dynamic,64) if(n>=256)
 for(int row=0;row<n;++row){valid[row]=3;
  for(int p=0;p<count;++p){const int owner=owners[p];if(!owner)continue;
   const auto T=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(poses+(row*count+p)*16);
   const Eigen::Vector3d c=T.block<3,1>(0,3);const Eigen::Matrix3d R=T.block<3,3>(0,0);auto size=half+3*p;
   Eigen::Vector3d extent;for(int j=0;j<3;++j)extent[j]=kinds[p]==1?R.row(j).cwiseAbs().dot(Eigen::Vector3d(size[0],size[1],size[2])):
    std::hypot(R(j,0),R(j,1))*size[0]+std::abs(R(j,2))*size[2];
   const double rh=.005,rr=margins[owner],radius=std::max(rh,rr);int lo[3],hi[3];
   for(int j=0;j<3;++j){double clearance=std::min(c[j]-extent[j]-(origin[j]-.025),origin[j]+(dims[j]-.5)*.05-c[j]-extent[j]);
    if(clearance<rh)valid[row]&=~1;if(clearance<rr)valid[row]&=~2;
    lo[j]=std::max(0,int(std::ceil((c[j]-extent[j]-radius-origin[j])/.05-1e-10)));
    hi[j]=std::min(dims[j]-1,int(std::floor((c[j]+extent[j]+radius-origin[j])/.05+1e-10)));
   }
   for(int x=lo[0];x<=hi[0];++x)for(int y=lo[1];y<=hi[1];++y)for(int z=lo[2];z<=hi[2];++z){
    Eigen::Vector3d point=R.transpose()*(Eigen::Vector3d(origin[0]+x*.05,origin[1]+y*.05,z*.05)-c);
    Eigen::Vector3d d=point.cwiseAbs()-Eigen::Vector3d(size[0],size[1],size[2]);
    if(kinds[p]==2){d.x()=std::hypot(point.x(),point.y())-size[0];d.y()=-INFINITY;}
    double gap=d.cwiseMax(0.).norm()+std::min(0.,d.maxCoeff());int id=(x*ny+y)*nz+z;
    if(gap<rh-1e-12)hard[row*words+id/64]|=uint64_t(1)<<(id%64);
    if(gap<rr-1e-12)reserve[row*words+id/64]|=uint64_t(1)<<(id%64);
   }
  }
 }
}
