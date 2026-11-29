// The geometry, float32 wire casts and self-filter must match the validated G4 renderer.
#include "oracle_raster.cpp"
#include <array>
#include <vector>

namespace {
Vector into(const double* tf, Vector p, bool position) {
  if(position) p={p.x-tf[3],p.y-tf[7],p.z-tf[11]};
  return {tf[0]*p.x+tf[4]*p.y+tf[8]*p.z,tf[1]*p.x+tf[5]*p.y+tf[9]*p.z,
          tf[2]*p.x+tf[6]*p.y+tf[10]*p.z};
}
bool slab(Vector a,Vector v,Vector c,double half,double& lo,double& hi) {
  return clipAxis(a.x-c.x,v.x,half,lo,hi)&&clipAxis(a.y-c.y,v.y,half,lo,hi)&&clipAxis(a.z-c.z,v.z,half,lo,hi);
}
bool prior_occupied(Vector a, Vector direction, double end,const unsigned char* grid,
                    const double* origin,const int* extent,double res) {
  double start[3]={a.x,a.y,a.z},v[3]={direction.x,direction.y,direction.z},next[3],step[3];
  int cell[3],sg[3];
  for(int j=0;j<3;++j){
    cell[j]=int(std::floor((start[j]-origin[j])/res+.5));
    sg[j]=(v[j]>0)-(v[j]<0);
    next[j]=sg[j]?(origin[j]+(cell[j]+.5*sg[j])*res-start[j])/v[j]:INFINITY;
    step[j]=sg[j]?res/std::abs(v[j]):INFINITY;
  }
  double now=0.;
  while(now<end-1e-12){
    const double leave=std::min(end,std::min(next[0],std::min(next[1],next[2])));
    if(leave>now+1e-12 && cell[0]>=0&&cell[0]<extent[0]&&cell[1]>=0&&cell[1]<extent[1]&&
       cell[2]>=0&&cell[2]<extent[2]&&grid[(cell[0]*extent[1]+cell[1])*extent[2]+cell[2]]==2)return true;
    if(leave>=end)break;
    for(int j=0;j<3;++j)if(next[j]<=leave+1e-13){cell[j]+=sg[j];next[j]+=step[j];}
    now=std::max(now,leave);
  }
  return false;
}
}

// Per head, per mapper: first failing stage or an external finite free writer.
// Reasons 0 pass; 1 near; 2 far/absent finite surface; 3 FOV; 4 world in front;
// 5 endpoint/guard; 6 fixed-lattice miss; 7 self occlusion. Mixed rays remain counted.
extern "C" void target_views(const double* poses,const int* kinds,const double* dims,int nb,int np,
     const double* heads,const double* pixels,int nr,const double* target,double rs,double near,double far,
     int* why,int* ray_count,int* first_px,int* first_obj,double* hits,int* self_free,
     const unsigned char* map,const double* map_origin,const int* shape,int check_grid) {
  const Vector centre{target[0],target[1],target[2]};
  const double half=.5*rs;
  for(int h=0;h<8;++h) {
    const double* H=heads+16*h;
    const Vector cam=translation(H);
    const Vector rel=into(H,centre,true);
    const double zspan=half*(std::abs(H[2])+std::abs(H[6])+std::abs(H[10]));
    int primary=rel.z+zspan<=0?3:rel.z+zspan<near?1:rel.z-zspan>far?2:3;
    for(int m=0;m<3;++m) why[3*h+m]=primary;
    if(primary!=3 || rel.z+zspan<=0) continue;
    std::vector<Vector> local_o(np);
    for(int j=0;j<np;++j) local_o[j]=into(poses+16*j,cam,true);
    for(int i=0;i<nr;++i) {
      const Vector src{pixels[2*i],pixels[2*i+1],1.}, dir=rotate(H,src);
      double in=near,out=far;
      if(!slab(cam,dir,centre,half,in,out)||!(out>in+1e-12)) continue;
      int obj=-1;double dep=far;
      for(int j=0;j<np;++j) {
        const double val=enter(kinds[j],dims+3*j,local_o[j],into(poses+16*j,dir,false));
        if(val>near && val<dep){dep=val;obj=j;}
      }
      int failure=0; bool self=obj>=0 && obj<nb;
      if(obj>=nb) {
        const Vector contact=point(cam,dir,dep);
        for(int j=0;j<nb&&!self;++j) self=signedDistance(kinds[j],dims+3*j,into(poses+16*j,contact,true))<=.001;
      }
      auto fail=[&](int m,int reason){++ray_count[(3*h+m)*8+reason];};
      if(obj<0)failure=2;
      else if(dep<=in+1e-12)failure=self?7:4;
      if(failure){for(int m=0;m<3;++m) fail(m,failure);continue;}
      const Vector camera=wire(cam);
      const Vector measured=wire(point(cam,rotate(H,wire({src.x*dep,src.y*dep,dep})),1.));
      const Vector delta=difference(measured,camera);const double len=norm(delta);
      const double z=H[2]*delta.x+H[6]*delta.y+H[10]*delta.z;
      const Vector origin=wire(point(camera,delta,near/z));
      const Vector end=self?wire(point(measured,delta,-.025/len)):measured;
      const Vector segment=difference(end,origin);const double length=norm(segment);
      if(z<near||z>far||length<.05||length>1.5||len-.025<=near*len/z){
        for(int m=0;m<3;++m)fail(m,self?7:5);continue;
      }
      const Vector unit{segment.x/length,segment.y/length,segment.z/length};
      const double limit=self?length:std::max(0.,length-.025);
      double lo=0.,hi=limit;
      if(!slab(origin,unit,centre,half,lo,hi)||hi<=lo+1e-13){
        for(int m=0;m<3;++m)fail(m,self?7:5);continue;
      }
      if(check_grid && prior_occupied(origin,unit,lo,map,map_origin,shape,rs)) {
        for(int m=0;m<3;++m)fail(m,4);
        continue;
      }
      for(int m=0;m<3;++m) {
        const double step=m==0?.025:m==2?.010:0.;
        double d=lo;
        bool wrote=!step;
        if(step) for(d=0.;d<limit;d+=step) {
          const Vector sample=point(origin,unit,d);
          if(sample.x>=centre.x-half&&sample.x<centre.x+half&&sample.y>=centre.y-half&&
             sample.y<centre.y+half&&sample.z>=centre.z-half&&sample.z<centre.z+half){wrote=true;break;}
        }
        if(self) {
          self_free[3*h+m]+=wrote;
          fail(m,7);
        } else if(wrote) {
          const int k=3*h+m;
          if(first_px[k]<0){first_px[k]=i;first_obj[k]=obj;hits[2*k]=dep;hits[2*k+1]=d;}
          fail(m,0);
        } else fail(m,6);
      }
    }
    for(int m=0;m<3;++m) {
      const int j=3*h+m;
      if(ray_count[8*j]>0){why[j]=0;continue;}
      // First failure along the most advanced usable ray; preserve all mixed per-ray counts.
      for(int reason: {6,5,4,7,2}) if(ray_count[8*j+reason]){why[j]=reason;break;}
    }
  }
}
