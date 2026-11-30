// A candidate generator for the axisymmetric empty Gazebo world. Each returned
// construction is subsequently verified by the original eight-head map renderer.
#include "h4_optical.cpp"

extern "C" void j4_radial_candidates(const double* body, const double* heads,
    const int* kind, const double* dim, int nb,const double* ground,
    const double* pixels,int nr,int count,double rlo,double rhi,double zlo,double zhi,
    double* result,int* labels) {
  std::vector<Vector> origins(nb+1);
  for (int q=0;q<count;++q) {
    const double* b=body+q*nb*16;
    for (int h=0;h<8;++h) {
      const double* head=heads+(q*8+h)*16;
      Vector cam=translation(head), origin=wire(cam);
      for(int j=0;j<=nb;++j)origins[j]=into(j==nb?ground:b+j*16,cam,true);
      for(int cls=0;cls<2;++cls)result[((q*8+h)*2+cls)*4]=-infinity;
      for(int i=0;i<nr;++i) {
        Vector pix{pixels[2*i],pixels[2*i+1],1.};
        Vector dir=rotate(head,pix);
        double lo=.15,hi=.75;
        constexpr double pad=.022;
        if(!clipAxis(cam.z-(zlo+zhi)*.5, dir.z,(zhi-zlo)*.5+pad,lo,hi))continue;
        double a=dir.x*dir.x+dir.y*dir.y;
        double nearest=a?std::max(lo,std::min(hi,-(cam.x*dir.x+cam.y*dir.y)/a)):lo;
        auto rho=[&](double t){return std::hypot(cam.x+t*dir.x,cam.y+t*dir.y);};
        if(rho(nearest)>rhi+pad || std::max(rho(lo),rho(hi))<rlo-pad)continue;
        int obj=-1,cl=0;double depth=.75;
        for(int j=0;j<=nb;++j) {
          const double* tf=j==nb?ground:b+j*16;
          const double val=enter(kind[j],dim+3*j,origins[j],into(tf,dir,false));
          if(val>.15 && val<depth) {depth=val;obj=j;}
        }
        if(obj<0)continue;
        cl=obj<nb?1:0;
        if(!cl) {
          const Vector hit=point(cam,dir,depth);
          for(int j=0;j<nb&&!cl;++j)
            cl=signedDistance(kind[j],dim+3*j,into(b+j*16,hit,true))<=.001;
        }
        const Vector local=wire({pix.x*depth,pix.y*depth,depth});
        const Vector measured=wire(point(cam,rotate(head,local),1.));
        const Vector delta=difference(measured,origin);const double len=norm(delta);
        const double z=head[2]*delta.x+head[6]*delta.y+head[10]*delta.z;
        if(z<.15||z>.75||len<=0.||len-.025<=.15*len/z)continue;
        const Vector s=wire(point(origin,delta,.15/z));
        const Vector end=cl?wire(point(measured,delta,-.025/len)):measured;
        const Vector seg=difference(end,s);const double length=norm(seg);
        if(length<.05||length>1.5)continue;
        const double limit=cl?length:std::max(0.,length-.025);
        int out=(q*8+h)*2+cl;
        auto sample=[&](Vector p,int k) {
          const double r=std::hypot(p.x,p.y);
          const double spare=std::min(std::min(r-rlo,rhi-r),std::min(p.z-zlo,zhi-p.z));
          if(spare>result[4*out]) {
            result[4*out]=spare;result[4*out+1]=p.x;result[4*out+2]=p.y;result[4*out+3]=p.z;
            labels[3*out]=i;labels[3*out+1]=obj;labels[3*out+2]=k;
          }
        };
        int k=0;
        for(double t=0.;t<limit;t+=.025,++k)sample(point(s,seg,t/length),k);
        if(cl)sample(end,-1);
      }
    }
  }
}
