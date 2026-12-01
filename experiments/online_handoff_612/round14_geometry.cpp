// Offline bootstrap closure. Reuse the calibrated primitive/ray kernels.
#include "oracle_clearance.cpp"
#include "oracle_raster.cpp"
#include <cstdint>
#include <omp.h>
extern "C" void closure_requirements(const double* poses,int n,const int* kinds,
    const double* half,const int* owners,int count,const double* margins,
    uint64_t* hard,uint64_t* reserve,unsigned char* valid) {
  constexpr int nx=38,ny=38,nz=23,N=nx*ny*nz,words=(N+63)/64;
  const int dims[3]={nx,ny,nz};const double origin[3]={-.95,-.95,0.};
  const std::vector<unsigned char> free(N,1);const double zero[16]={0};
#pragma omp parallel for schedule(dynamic,64) if(n>=256)
  for(int row=0;row<n;++row) {
    const double* body=poses+row*count*16;int which[3];double gap;
    if(oracle_clearance(body,kinds,half,owners,count,free.data(),dims,origin,.05,zero,which,&gap)) {valid[row]=0;continue;}
    valid[row]=3;
    for(int p=0;p<count;++p) {
      const int owner=owners[p];if(!owner)continue;
      const auto T=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(body+16*p);
      const Eigen::Vector3d center=T.block<3,1>(0,3);const Eigen::Matrix3d rot=T.block<3,3>(0,0);
      const auto size=half+3*p;Eigen::Vector3d extent;
      for(int j=0;j<3;++j)extent[j]=kinds[p]==1?rot.row(j).cwiseAbs().dot(Eigen::Vector3d(size[0],size[1],size[2])):
        std::hypot(rot(j,0),rot(j,1))*size[0]+std::abs(rot(j,2))*size[2];
      const double rh=.005,rr=margins[owner],radius=std::max(rh,rr);
      int low[3],high[3];
      for(int j=0;j<3;++j) {
        const double clearance=std::min(center[j]-extent[j]-(origin[j]-.025),origin[j]+(dims[j]-.5)*.05-center[j]-extent[j]);
        if(clearance<rh)valid[row]&=~1;
        if(clearance<rr)valid[row]&=~2;
        low[j]=std::max(0,int(std::ceil((center[j]-extent[j]-radius-origin[j])/.05-1e-10)));
        high[j]=std::min(dims[j]-1,int(std::floor((center[j]+extent[j]+radius-origin[j])/.05+1e-10)));
      }
      for(int x=low[0];x<=high[0];++x)for(int y=low[1];y<=high[1];++y)for(int z=low[2];z<=high[2];++z) {
        const Eigen::Vector3d local=rot.transpose()*(Eigen::Vector3d(origin[0]+x*.05,origin[1]+y*.05,z*.05)-center);
        const double distance=sdf(kinds[p],size,local);const int id=(x*ny+y)*nz+z;
        if(distance<rh-1e-12)hard[row*words+id/64]|=uint64_t(1)<<(id%64);
        if(distance<rr-1e-12)reserve[row*words+id/64]|=uint64_t(1)<<(id%64);
      }
    }
  }
}
extern "C" void closure_guarded_map(const double* optical,const double* local_body,
    const int* kinds,const double* sizes,int nbody,const double* pixels,int nrays,
    const double* depths,const unsigned char* classes,const unsigned char* known,
    unsigned char* state,unsigned char* no_return,int* counts) {
  const int dims[3]={38,38,23};const double origin[3]={-.95,-.95,0.};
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
    const Vector near_world=wire(point(camera,rotate(optical,near_opt),1.));
    const int near_id=cell(near_world,origin,dims,.05);
    const bool allowed=self || (near_id>=0 && known[near_id]==1);
    if(!allowed)++counts[1];
    if(allowed)for(double d=0.;d<(hit==1?length-.025:length);d+=.025) {
      const int id=cell(point(start,segment,d/length),origin,dims,.05);
      if(id>=0){if(hit)state[id]=std::max<unsigned char>(state[id],1);else no_return[id]=1;}
    }
    if(hit==1){const int id=cell(endpoint,origin,dims,.05);if(id>=0)state[id]=2;}
  }
}
