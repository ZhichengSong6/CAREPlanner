// Offline observation witnesses, identical native guard and25mm write semantics.
#include "round14_geometry.cpp"
static bool chord(Vector a,Vector b,const double* center,double expand,double minimum){
 Vector d=difference(b,a);double enter=0.,leave=1.;const double p[3]={a.x,a.y,a.z},v[3]={d.x,d.y,d.z};
 for(int j=0;j<3;++j){const double low=center[j]-expand,high=center[j]+expand;
  if(std::abs(v[j])<1e-15){if(p[j]<low||p[j]>high)return false;continue;}
  double x=(low-p[j])/v[j],y=(high-p[j])/v[j];if(x>y)std::swap(x,y);enter=std::max(enter,x);leave=std::min(leave,y);if(leave<enter)return false;
 }
 return (leave-enter)*norm(d)>=minimum;
}
extern "C" int potential_rays(const double* optical,const double* pixels,int nrays,const double* centers,int nt,int* selected){
 Vector camera=translation(optical);int count=0;
 for(int i=0;i<nrays;++i){Vector ray{pixels[2*i],pixels[2*i+1],1.};Vector a=point(camera,rotate(optical,ray),.02),b=point(camera,rotate(optical,ray),.75);
  for(int j=0;j<nt;++j)if(chord(a,b,centers+3*j,.025001,0.)){selected[count++]=i;break;}
 }
 return count;
}
extern "C" void guarded_chords(const double* optical,const double* local_body,const int* kinds,const double* sizes,int nbody,
 const double* pixels,int nrays,const double* depths,const unsigned char* classes,const unsigned char* known,
 const double* centers,int nt,unsigned char* state,unsigned char* no,unsigned char* visible){
 int stats[3]={0};closure_guarded_map(optical,local_body,kinds,sizes,nbody,pixels,nrays,depths,classes,known,state,no,stats);
 const Vector camera=translation(optical),origin_camera=wire(camera);const int dims[3]={38,38,23};const double grid_origin[3]={-.95,-.95,0.};
 for(int i=0;i<nrays;++i){int hit=classes[i];double axial=hit?depths[i]:.75;
  Vector p{pixels[2*i]*axial,pixels[2*i+1]*axial,axial};Vector end=wire(point(camera,rotate(optical,hit?wire(p):p),1.));
  Vector delta=difference(end,origin_camera);double range=norm(delta),depth=optical[2]*delta.x+optical[6]*delta.y+optical[10]*delta.z;
  if(depth<.15||(hit?depth>.75:std::abs(depth-.75)>.0001)||range<=0||range-.025<=.15*range/depth)continue;
  Vector start=wire(point(origin_camera,delta,.15/depth));Vector adapter_end=hit!=1?wire(point(end,delta,-.025/range)):end;
  Vector segment=difference(adapter_end,start);double length=norm(segment);if(length<.05||length>1.5)continue;
  Vector free_end=hit==1?point(adapter_end,segment,-.025/length):adapter_end;
  Vector ray{pixels[2*i],pixels[2*i+1],1.};double rn=norm(ray);Vector near{.02*ray.x/rn,.02*ray.y/rn,.02/rn};bool self=false;
  for(int b=0;b<nbody&&!self;++b){const double* T=local_body+12*b;self=signedDistance(kinds[b],sizes+3*b,point(translation(T),rotate(T,near),1.))<=0.;}
  int id=cell(wire(point(camera,rotate(optical,near),1.)),grid_origin,dims,.05);if(!self&&(id<0||known[id]!=1))continue;
  for(int j=0;j<nt;++j)if(!visible[j]&&chord(start,free_end,centers+3*j,.025,.025000001))visible[j]=1;
 }
}
