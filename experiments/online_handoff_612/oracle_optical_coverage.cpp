// Enumerate every intersected map cube for the actual sampled optical rays.
// This diagnostic never updates the observation model or the known map.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

extern "C" void optical_coverage(const double *pose,const double *pixels,int nrays,
      const double *depth,const unsigned char *hit,double near,double far,const double *origin,
      const int *dims,double res,const unsigned char *grid,const int *roi,int head,
      unsigned char *flags,int *example) {
  const double inf=std::numeric_limits<double>::infinity();
  for(int ray=0;ray<nrays;++ray) {
    std::array<double,3> o,d,dt,next;
    std::array<int,3> cell,step,terminal;
    for(int k=0;k<3;++k) {
      const double *r=pose+4*k;
      o[k]=r[3];
      d[k]=r[0]*pixels[2*ray]+r[1]*pixels[2*ray+1]+r[2];
      cell[k]=std::floor((o[k]-origin[k])/res+.5);
      step[k]=d[k]>0?1:(d[k]<0?-1:0);
      dt[k]=step[k]?res/std::abs(d[k]):inf;
      next[k]=step[k]?(origin[k]+(cell[k]+.5*step[k])*res-o[k])/d[k]:inf;
      terminal[k]=hit[ray]?std::floor((o[k]+d[k]*depth[ray]-origin[k])/res+.5):-1;
    }
    auto index=[&](const std::array<int,3> &v) {
      if(v[0]<0||v[0]>=dims[0]||v[1]<0||v[1]>=dims[1]||v[2]<0||v[2]>=dims[2])return -1;
      return (v[0]*dims[1]+v[1])*dims[2]+v[2];
    };
    const int end=index(terminal);
    const bool occupied=end>=0&&grid[end]==2;
    double begin=0.;
    for(int crossings=0;begin<far&&crossings<256;++crossings) {
      const double leave=std::min(far,std::min(next[0],std::min(next[1],next[2])));
      const int flat=index(cell);
      const int slot=flat>=0?roi[flat]:-1;
      if(slot>=0&&leave>begin+1e-12) {
        auto mark=[&](int bit) {
          const unsigned char flag=1u<<bit;
          if(!(flags[slot]&flag)) example[7*slot+bit]=head*nrays+ray;
          flags[slot]|=flag;
        };
        if(begin<near)mark(0);
        if(leave>near) {
          mark(1);
          if(!hit[ray])mark(2);
          else if(depth[ray]<std::max(near,begin)-1e-9) {
            if(hit[ray]==2)mark(3);
            else mark(occupied?4:5);
          }
          else mark(6);
        }
      }
      if(leave>=far)break;
      for(int k=0;k<3;++k) if(next[k]<=leave+1e-12){cell[k]+=step[k];next[k]+=dt[k];}
      begin=leave;
    }
  }
}
