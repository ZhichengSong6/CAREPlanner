#include "oracle_raster.cpp"
extern "C" void near_self_rays(const double* transforms,const int* kinds,const double* sizes,
 int nbody,const double* pixels,int n,unsigned char* blocked) {
 for(int i=0;i<n;++i) {
  blocked[i]=0;const Vector ray{pixels[2*i],pixels[2*i+1],1.};
  for(int b=0;b<nbody && !blocked[i];++b) {
   const double* T=transforms+12*b;const Vector o=translation(T),d=rotate(T,ray);const double* h=sizes+3*b;
   double lo=.02,hi=.15;
   if(!clipAxis(o.z,d.z,h[2],lo,hi))continue;
   if(kinds[b]==1) {
    if(clipAxis(o.x,d.x,h[0],lo,hi)&&clipAxis(o.y,d.y,h[1],lo,hi))blocked[i]=1;
   } else {
    const double a=d.x*d.x+d.y*d.y,bv=o.x*d.x+o.y*d.y,c=o.x*o.x+o.y*o.y-h[0]*h[0];
    if(a<1e-20){blocked[i]=c<=0;continue;}
    const double disc=bv*bv-a*c;if(disc<0)continue;
    const double rt=std::sqrt(disc);lo=std::max(lo,(-bv-rt)/a);hi=std::min(hi,(-bv+rt)/a);
    blocked[i]=lo<=hi;
   }
  }
 }
}
