// Offline-only replay of the retained F0 free traversal and G1 near guard.
// Ground partition is OFF. No optical label or ray is used by an online planner.
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <tf2/LinearMath/Vector3.h>
constexpr int N=38*38*23;
int cell(double x,double y,double z){const long a=std::llround((x+.95)/.05),b=std::llround((y+.95)/.05),c=std::llround(z/.05);return a<0||a>=38||b<0||b>=38||c<0||c>=23?-1:(a*38+b)*23+c;}
extern "C" void traverse(const double* rays,int count,const float* confidence,const float* occupancy,const float* bootstrap,const float* test,int prior,double start,double step,double endpoint_guard,double minimum,double maximum,std::uint32_t* output){
  std::fill(output,output+N,0u);bool occupied[N]={};
  for(int i=0;i<count;++i){const double* p=rays+14*i;bool finite=true;for(int j=0;j<6;++j)finite&=std::isfinite(p[j]);if(!finite)continue;
    const int sensor=int(p[6]);const bool hit=p[7]!=0.;const int kind=int(p[8]);
    if(sensor<0||sensor>=8||kind<0||kind>2||(kind!=0&&hit)||(kind==0&&!hit)||(kind==2&&p[13]==0))continue;
    const tf2::Vector3 endpoint(p[0],p[1],p[2]),origin(p[3],p[4],p[5]);
    const tf2::Vector3 delta=endpoint-origin;const double range=delta.length();
    if(!std::isfinite(range)||range<minimum||range>maximum)continue;
    if(p[12]!=0.&&p[12]!=1.)continue;
    if(!std::isfinite(p[9])||!std::isfinite(p[10])||!std::isfinite(p[11]))continue;
    bool near=p[12]==1.;int ni=cell(p[9],p[10],p[11]);
    if(!near&&ni>=0)near=occupancy[ni]<=.5f&&std::max(std::max(confidence[ni],prior?bootstrap[ni]:0.f),test[ni])>.5f;
    const tf2::Vector3 direction=delta/range;
    const double end=hit?std::max(start,range-endpoint_guard):range;
    if(near&&end>=start)for(double d=start;d<end;d+=step){const tf2::Vector3 sample=origin+direction*d;int j=cell(sample.x(),sample.y(),sample.z());if(j>=0)output[j]|=std::uint32_t(1)<<sensor;}
    const int ei=cell(p[0],p[1],p[2]);if(hit&&ei>=0)occupied[ei]=true;
  }
  for(int i=0;i<N;++i)if(occupied[i]||occupancy[i]>.5f)output[i]=0;
}
