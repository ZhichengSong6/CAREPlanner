// Offline mapper replay on already validated/calibrated PointCloud2 segments.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using Cell = std::array<int,3>;
using Vec = std::array<double,3>;
int flat(const Cell& c, const int* dims) {
  for(int k=0;k<3;++k) if(c[k]<0 || c[k]>=dims[k]) return -1;
  return (c[0]*dims[1]+c[1])*dims[2]+c[2];
}
Cell cell(const Vec& p, const double* origin, double res) {
  Cell index;
  for(int k=0;k<3;++k) index[k]=int(std::llround((p[k]-origin[k])/res));
  return index;
}
}

extern "C" void trace_segments(const double* origins,const double* ends,const uint8_t* hits,int n,
    const double* origin,const int* dims,double res,double guard,double min_range,double max_range,
    double step,int target,uint8_t* grid,uint8_t* flags,double* first) {
  for(int i=0;i<n;++i) {
    Vec a,b,v;
    for(int k=0;k<3;++k) {a[k]=origins[3*i+k];b[k]=ends[3*i+k];v[k]=b[k]-a[k];}
    const double len=std::hypot(v[0],std::hypot(v[1],v[2]));
    if(!std::isfinite(len)||len<min_range||len>max_range||len<=0) continue;
    for(double& k:v) k/=len;
    const double end=hits[i]?std::max(0.,len-guard):len;
    auto write=[&](const Cell& index,int state,double d) {
      const int id=flat(index,dims);
      if(id<0) return;
      grid[id]=std::max(grid[id],static_cast<uint8_t>(state));
      if(id==target) {
        flags[i]|=static_cast<uint8_t>(state);
        if(first[i]<0.) first[i]=d;
      }
    };
    if(step>0.) {
      for(double d=0.;d<end;d+=step) {
        Vec p;
        for(int k=0;k<3;++k) p[k]=a[k]+v[k]*d;
        write(cell(p,origin,res),1,d);
      }
    } else {
      // Amanatides--Woo. Advance all tied axes together; edge/corner contact
      // with zero segment length does not claim either side voxel as free.
      Cell c,sign;
      Vec next,delta;
      for(int k=0;k<3;++k) {
        c[k]=int(std::floor((a[k]-origin[k])/res+.5));
        sign[k]=(v[k]>0)-(v[k]<0);
        next[k]=sign[k]?(origin[k]+(c[k]+.5*sign[k])*res-a[k])/v[k]:std::numeric_limits<double>::infinity();
        delta[k]=sign[k]?res/std::abs(v[k]):std::numeric_limits<double>::infinity();
      }
      double begin=0.;
      while(begin<end) {
        const double leave=std::min(end,std::min(next[0],std::min(next[1],next[2])));
        if(leave>begin+1e-13) write(c,1,std::max(0.,begin));
        if(leave>=end) break;
        for(int k=0;k<3;++k) if(next[k]<=leave+1e-13) {c[k]+=sign[k];next[k]+=delta[k];}
        begin=std::max(begin,leave);
      }
    }
    write(cell(b,origin,res),hits[i]?2:1,len);
  }
}
