// Offline exact positive path length in each native voxel before the endpoint guard.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

extern "C" void i5_ray_cells(const double* origins, const double* ends, const uint8_t* hits,
    int count, const double* origin, const int* dims, double res, double guard,
    double min_range, double max_range, double* maximum, int* writer, uint8_t* occupied) {
  auto flat = [&](const std::array<int,3>& cell) {
    for(int axis=0;axis<3;++axis) if(cell[axis]<0 || cell[axis]>=dims[axis]) return -1;
    return (cell[0]*dims[1]+cell[1])*dims[2]+cell[2];
  };
  for(int row=0;row<count;++row) {
    const double* a=origins+3*row;
    const double* b=ends+3*row;
    std::array<double,3> u;
    for(int j=0;j<3;++j)u[j]=b[j]-a[j];
    double length=std::hypot(std::hypot(u[0],u[1]),u[2]);
    if(!std::isfinite(length)||length<min_range||length>max_range||length<=0.)continue;
    std::array<int,3> cell,sign;
    std::array<double,3> crossing,increment;
    for(int axis=0;axis<3;++axis) {
      u[axis]/=length;
      cell[axis]=static_cast<int>(std::floor((a[axis]-origin[axis])/res+.5));
      sign[axis]=(u[axis]>0)-(u[axis]<0);
      crossing[axis]=sign[axis]?(origin[axis]+(cell[axis]+.5*sign[axis])*res-a[axis])/u[axis]:std::numeric_limits<double>::infinity();
      increment[axis]=sign[axis]?res/std::abs(u[axis]):std::numeric_limits<double>::infinity();
    }
    double begin=0.;const double stop=hits[row]?std::max(0.,length-guard):length;
    while(begin<stop) {
      const double leave=std::min(stop,*std::min_element(crossing.begin(),crossing.end()));
      const int id=flat(cell);
      if(id>=0 && leave>begin+1e-13 && leave-begin>maximum[id]) {
        maximum[id]=leave-begin;
        writer[id]=row;
      }
      if(leave>=stop)break;
      for(int j=0;j<3;++j)if(crossing[j]<=leave+1e-13){cell[j]+=sign[j];crossing[j]+=increment[j];}
      begin=std::max(begin,leave);
    }
    if(hits[row]) {
      for(int j=0;j<3;++j)cell[j]=static_cast<int>(std::llround((b[j]-origin[j])/res));
      const int id=flat(cell);if(id>=0)occupied[id]=1;
    }
  }
}
