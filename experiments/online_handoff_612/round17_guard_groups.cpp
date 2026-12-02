// Exact symbolic form of the native near-cell guard. Only offline analysis.
#include "round14_geometry.cpp"
#include <algorithm>
extern "C" void guard_groups(const double* optical,const double* local_body,
 const int* kinds,const double* sizes,int nbody,const double* pixels,int nrays,
 const double* depths,const unsigned char* classes,const int* near_ids,int ng,
 uint64_t* free_bits,uint64_t* occupied_bits,int* guard_counts,int* counts) {
 const int dims[3]={38,38,23};const double origin[3]={-.95,-.95,0.};
 const int words=(38*38*23+63)/64;
 const Vector camera=translation(optical),measured_origin=wire(camera);
 for(int i=0;i<nrays;++i) {
  const int hit=classes[i];const double axial=hit?depths[i]:.75;
  if(hit && axial<.15){++counts[0];if(hit==2)++counts[2];}
  const Vector p{pixels[2*i]*axial,pixels[2*i+1]*axial,axial};
  const Vector endpoint=wire(point(camera,rotate(optical,hit?wire(p):p),1.));
  const Vector delta=difference(endpoint,measured_origin);const double range=norm(delta);
  const double depth=optical[2]*delta.x+optical[6]*delta.y+optical[10]*delta.z;
  if(depth<.15 || (hit?depth>.75:std::abs(depth-.75)>.0001) || range<=0 || range-.025<=.15*range/depth)continue;
  Vector start=wire(point(measured_origin,delta,.15/depth));
  const Vector end=hit!=1?wire(point(endpoint,delta,-.025/range)):endpoint;
  const Vector segment=difference(end,start);const double length=norm(segment);
  if(length<.05 || length>1.5)continue;
  const Vector ray{pixels[2*i],pixels[2*i+1],1.};const double raynorm=norm(ray);
  const Vector near_opt{.02*ray.x/raynorm,.02*ray.y/raynorm,.02/raynorm};
  bool self=false;
  for(int b=0;b<nbody && !self;++b) {
   const double* T=local_body+12*b;
   self=signedDistance(kinds[b],sizes+3*b,point(translation(T),rotate(T,near_opt),1.))<=0.;
  }
  const int near_id=cell(wire(point(camera,rotate(optical,near_opt),1.)),origin,dims,.05);
  const int* found=std::lower_bound(near_ids,near_ids+ng,near_id);
  int group=0;
  if(!self) {
   if(near_id<0 || found==near_ids+ng || *found!=near_id){group=-1;++counts[1];}
   else {group=1+int(found-near_ids);++guard_counts[group-1];}
  }
  if(group>=0)for(double d=0.;d<(hit==1?length-.025:length);d+=.025) {
   const int id=cell(point(start,segment,d/length),origin,dims,.05);
   if(id>=0)free_bits[group*words+id/64]|=uint64_t(1)<<(id%64);
  }
  if(hit==1){const int id=cell(endpoint,origin,dims,.05);if(id>=0)occupied_bits[id/64]|=uint64_t(1)<<(id%64);}
 }
}
