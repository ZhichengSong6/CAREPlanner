// Production primitive SDF against the offline bootstrap SDF on recorded maps.
#include <care_confidence_map/primitive_geometry.hpp>
#include "oracle_clearance.cpp"
#include <cstdint>
#include <omp.h>
extern "C" void round15_parity(const double* poses,int n,const int* kinds,const double* half,
    const int* owners,int count,const double* xyz,const int* ids,int points,
    const unsigned char* states,const int* state_index,const double* margins,
    double* native_min,double* offline_min,double* errors,uint64_t* required) {
  constexpr int N=38*38*23,words=(N+63)/64;
#pragma omp parallel for schedule(dynamic,8)
  for(int row=0;row<n;++row) {
    for(int link=0;link<8;++link)native_min[row*8+link]=offline_min[row*8+link]=INFINITY;
    double error=0.;
    for(int p=0;p<count;++p) {
      const int owner=owners[p];if(!owner)continue;
      care_confidence_map::VbcPrimitive primitive;
      primitive.kind=kinds[p]==1?care_confidence_map::PrimitiveKind::Box:care_confidence_map::PrimitiveKind::Cylinder;
      const auto T=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(poses+(row*count+p)*16);
      primitive.center=T.block<3,1>(0,3);primitive.rotation=T.block<3,3>(0,0);
      primitive.half_size=Eigen::Vector3d(half[p*3],half[p*3+1],half[p*3+2]);
      primitive.radius=half[p*3];primitive.half_length=half[p*3+2];
      for(int i=0;i<points;++i) {
        const int id=ids[i];if(id>=0 && states[state_index[row]*N+id]!=0)continue;
        const Eigen::Vector3d point(xyz[i*3],xyz[i*3+1],xyz[i*3+2]);
        const double a=primitive.signedDistance(point);
        const double b=sdf(kinds[p],half+p*3,primitive.rotation.transpose()*(point-primitive.center));
        error=std::max(error,std::abs(a-b));
        auto& na=native_min[row*8+owner];auto& of=offline_min[row*8+owner];na=std::min(na,a);of=std::min(of,b);
        if(id>=0 && a<margins[owner]-1e-12)required[row*words+id/64]|=uint64_t(1)<<(id%64);
      }
    }
    errors[row]=error;
  }
}
