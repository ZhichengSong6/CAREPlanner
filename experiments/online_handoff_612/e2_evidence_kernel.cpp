// E2 retains D0's independently tested exact primitive/cube and analytic surface routines.
#include "volumetric_unknown_kernel.cpp"
#include <chrono>

namespace e2 {
constexpr int side=5, subcount=125, nc=7, nv=2, nf=5;
constexpr double step=.010, half=.005, diagonal=.008660254038;
enum Class { prior_class, partial, swept, ground, never, certified, occupied };
inline int idsub(int i,int j,int k) { return (i*side+j)*side+k; }
inline size_t stats_id(int t,int entity,int entities,int variant,int cat,int field) {
  return ((((size_t)t*entities+entity)*nv+variant)*nc+cat)*nf+field;
}
std::vector<Solid> solids(int np,const int* kinds,const int* links,const double* sizes,const double* tf) {
  std::vector<Solid> ps(np);
  for(int j=0;j<np;j++){
    auto& p=ps[j];p.id=j;p.kind=kinds[j];p.link=links[j];p.size=Eigen::Map<const V>(sizes+3*j);
    const double* a=tf+12*j;
    for(int k=0;k<3;k++){ for(int l=0;l<3;l++)p.rot(k,l)=a[k*4+l];p.center[k]=a[k*4+3]; }
  }
  return ps;
}
int cls(bool pri,bool free,bool hit,bool ray,bool old,bool gr) {
  if(hit)return occupied;
  if(pri)return prior_class;
  if(free)return certified;
  if(ray)return partial;
  if(old)return swept;
  return gr?ground:never;
}
inline bool past(int64_t value,int64_t cut) { return value && value<cut; }
inline bool geom_contains(const V& w,const std::vector<Solid>& baseline,const double* radii) {
  for(const auto& p:baseline) if(p.signed_distance(p.local(w))<=radii[p.id]+epsilon)return true;
  return false;
}
// Each byte records center included, possibly intersects, and wholly contained by ONE convex prior.
extern "C" void e2_geom_prior(int np,const int* kinds,const int* links,const double* sizes,const double* tf,const double* radii,uint8_t* mask) {
  auto ps=solids(np,kinds,links,sizes,tf);
  for(auto& p:ps){
    double r=radii[p.id];V ext=p.extent()+V::Constant(r);
    I lo=grid(p.center-ext,step).cwiseMax(0),hi=grid(p.center+ext,step).cwiseMin(shape*side-I::Ones());
    for(int i=lo.x();i<=hi.x();i++)for(int j=lo.y();j<=hi.y();j++)for(int k=lo.z();k<=hi.z();k++){
      int fid=coarse_index(i/side,j/side,k/side)*subcount+idsub(i%side,j%side,k%side);
      auto& m=mask[fid];if(m==7)continue;
      V c=lower+V(i+.5,j+.5,k+.5)*step;double d=p.signed_distance(p.local(c))-r;
      if(d>diagonal+epsilon)continue;
      m|=2;
      if(d<=epsilon)m|=1;
      if(d<=-diagonal){m=7;continue;}
      if(d<=epsilon){bool full=true;Aabb box{c,V::Constant(half)};
        for(int b=0;b<8&&full;b++)full=p.signed_distance(p.local(corner(box,b)))<=r+epsilon;
        if(full)m=7;
      }
    }
  }
}
extern "C" void e2_initial(int np,int nl,const int* kinds,const int* links,const double* sizes,const double* tf,uint8_t* intersect,double* distances){
  const auto ps=solids(np,kinds,links,sizes,tf);
  for(const auto& p:ps)if(p.link>=0){
    I lo=grid(p.center-p.extent(),coarse).cwiseMax(0),hi=grid(p.center+p.extent(),coarse).cwiseMin(shape-I::Ones());
    for(int i=lo.x();i<=hi.x();i++)for(int j=lo.y();j<=hi.y();j++)for(int k=lo.z();k<=hi.z();k++){
      auto id=p.link*coarse_count+coarse_index(i,j,k);
      V c=lower+V(i+.5,j+.5,k+.5)*coarse,x=p.local(c);double d=p.signed_distance(x);
      distances[id]=std::min(distances[id],d);
      if(intersects(p,{c,V::Constant(.025)},d,x))intersect[id]=1;
    }
  }
}
// Single-pose, deployed-prior-variant microbenchmark. The clock covers primitive transforms,
// cache lookup and short-circuit gate evaluation. Source reconstruction and FK are priced separately.
extern "C" int e2_query_timing(int nt,int np,const int* kinds,const int* links,const double* sizes,const double* tf,
 const double* past_tf,int past_n,const int* limits,const int64_t* times,const uint8_t* prior,const int64_t* free_ns,
 const int64_t* occ_ns,const uint16_t* rays,const uint16_t* packets,const int64_t* first,const int64_t* touch,
 const int64_t* filled,const double* margin,double* out) {
  const auto model=solids(np,kinds,links,sizes,past_tf);
  const History history(model,past_tf,past_n);
  using Clock=std::chrono::steady_clock;
  for(int i=0;i<nt;i++)for(int sch=0;sch<3;sch++) {
    auto tic=Clock::now();auto ps=solids(np,kinds,links,sizes,tf+(size_t)i*np*12);
    const auto now=times[i];const int limit=limits[i];int status=0;
    for(auto& p:ps){
      if(p.link<0||status==1)continue;
      auto extra=sch?0.:margin[p.link];V ext=p.extent()+V::Constant(extra);
      I lo=grid(p.center-ext,coarse).cwiseMax(0),hi=grid(p.center+ext,coarse).cwiseMin(shape-I::Ones());
      for(int x=lo.x();x<=hi.x()&&status!=1;x++)for(int y=lo.y();y<=hi.y()&&status!=1;y++)for(int z=lo.z();z<=hi.z()&&status!=1;z++){
        int cid=coarse_index(x,y,z);
        if(prior[cid]||free_ns[cid]<=now||occ_ns[cid]<=now)continue;
        V c=lower+V(x+.5,y+.5,z+.5)*coarse,local=p.local(c);double dc=p.signed_distance(local);
        if(!sch){if(dc<=extra+epsilon)status=1;continue;}
        if(!intersects(p,{c,V::Constant(.025)},dc,local))continue;
        for(int a=0;a<5&&status!=1;a++)for(int b=0;b<5&&status!=1;b++)for(int d=0;d<5&&status!=1;d++){
          int fid=cid*125+idsub(a,b,d);
          if((rays[fid] && rays[fid]<=packets[i]) || (sch==2&&past(filled[fid],now)))continue;
          V fc=c+V(a-2,b-2,d-2)*step;double sd=p.signed_distance(p.local(fc));
          if(sd>diagonal+epsilon)continue;
          if(sd<=epsilon&&(sch==1||!past(first[fid],now))){status=1;continue;}
          if(std::abs(sd)>diagonal+epsilon)continue;
          Result g;improve(ps,p,{fc,V::Constant(.005)},c,g,nullptr,0,false);
          if(g.upper<=epsilon)continue;
          if(g.low<=epsilon){status=2;continue;}
          bool old=false;
          if(sch==2&&limit&&past(touch[fid],now))for(auto& h:model)if(h.link>=0&&history.any(history.nodes[h.id],0,limit,g.xyz)){old=true;break;}
          if(!old)status=1;else if(status!=1)status=2;
        }
      }
    }
    const double us=std::chrono::duration<double,std::micro>(Clock::now()-tic).count();
    out[(i*3+sch)*2]=status;out[(i*3+sch)*2+1]=us;
  }
  return 0;
}
// The history ledgers contain measured poses only. Counterfactual curves use immutable evidence at
// their dispatch stamp. Their q vectors never modify these three ledgers or one another's support.
extern "C" int e2_replay(int nt,int np,int nl,int nh,const int* kinds,const int* links,const double* sizes,
 const double* tf,const double* past_tf,int past_n,const int* past_count,const int64_t* stamps,const uint8_t* prior,const uint8_t* gp,
 const int64_t* free_ns,const int64_t* occ_ns,const uint16_t* fine_ray,const uint16_t* pkt,
 const uint8_t* known_ground,const double* radii,const double* margins,int64_t* historical_center,int64_t* historical_touched,int64_t* historical_full,
 double* output,double* center_output,double* height_totals,double* initial_missing) {
  if(!nt||!past_n||nl<1||nl>24||np>128)return -1;
  const int entities=nl+1+shape.z();
  const int nsub=coarse_count*subcount;
  std::vector<int> seen_link(nsub,-1),seen_robot(nsub,-1);
  auto baseline=solids(np,kinds,links,sizes,past_tf);
  const History tree(baseline,past_tf,past_n);
  for(int t=0;t<nt;t++){
    const auto ps=solids(np,kinds,links,sizes,tf+(size_t)t*np*12);
    const auto cut=stamps[t];const int limit=past_count[t];
    for(auto& p:ps){
      if(p.link<0)continue;
      const auto& initial=baseline[p.id];
      const double lever=p.kind==0?p.size.norm():std::hypot(p.size.x(),p.kind==1?p.size.z():0.);
      // Every material point moved by at most this bound. It sharpens the continuous
      // q0+radius prior at the shared boundary, including the exact task start.
      const bool all_prior_geom=(p.center-initial.center).norm()+(p.rot-initial.rot).norm()*lever<=radii[p.id]+epsilon;
      const V extent=p.extent(),e=extent+V::Constant(std::max(.001,margins[p.link]));
      I clo=grid(p.center-e,coarse).cwiseMax(0),chi=grid(p.center+e,coarse).cwiseMin(shape-I::Ones());
      const I fmin=grid(p.center-extent,step).cwiseMax(0),fmax=grid(p.center+extent,step).cwiseMin(shape*side-I::Ones());
      for(int i=clo.x();i<=chi.x();i++)for(int j=clo.y();j<=chi.y();j++)for(int k=clo.z();k<=chi.z();k++){
        int cid=coarse_index(i,j,k); V cc=lower+V(i+.5,j+.5,k+.5)*coarse;
        V lc=p.local(cc);double dc=p.signed_distance(lc);
        bool pri=prior[cid],free=free_ns[cid]<=cut,hit=occ_ns[cid]<=cut;
        if(!pri&&!free&&!hit){
          for(int s=0;s<3;s++){
            double margin=s==0?0.:s==1?.00075:margins[p.link];
            if((s<2&&p.link==0)||dc>margin+epsilon)continue;
            double* dst=center_output+((size_t)t*nl+p.link)*3*3+s*3;
            if(!dst[0] || margin-dc>dst[1]) {dst[0]=1;dst[1]=std::max(0.,margin-dc);dst[2]=cid;}
          }
        }
        if(!intersects(p,{cc,V::Constant(.025)},dc,lc))continue;
        const I b(i*side,j*side,k*side),fl=fmin.cwiseMax(b),fh=fmax.cwiseMin(b+I::Constant(side-1));
        for(int x=fl.x();x<=fh.x();x++)for(int y=fl.y();y<=fh.y();y++)for(int z=fl.z();z<=fh.z();z++){
          const int fid=cid*subcount+idsub(x-b.x(),y-b.y(),z-b.z());const uint8_t m=gp[fid];
          const V fc=lower+V(x+.5,y+.5,z+.5)*step;
          const V loc=p.local(fc);const double d=p.signed_distance(loc);
          if(d>diagonal+epsilon)continue;
          const bool ray=fine_ray[fid] && fine_ray[fid]<=pkt[t];
          const bool pinned=hit || free || (pri && m==7) || ray;
          const bool old=past(historical_center[fid],cut),old_any=past(historical_touched[fid],cut),old_full=past(historical_full[fid],cut);
          const Aabb fine_box{fc,V::Constant(half)};
          if(t<nh&&!pinned){
            if(d<=epsilon&&!historical_center[fid])historical_center[fid]=cut;
            if(!historical_touched[fid]&&intersects(p,fine_box,d,loc))historical_touched[fid]=cut;
            if(!historical_full[fid]&&d<=epsilon){
              bool filled=d<=-diagonal;
              if(!filled){filled=true;for(int bidx=0;bidx<8&&filled;bidx++)filled=p.signed_distance(p.local(corner(fine_box,bidx)))<=epsilon;}
              if(filled)historical_full[fid]=cut;
            }
          }
          const int who[3]={p.link,nl,nl+1+k};
          if(d<=epsilon){
            const int id=t*nl+p.link;
            const bool new_link=seen_link[fid]!=id,new_robot=seen_robot[fid]!=t;
            if(new_link||new_robot){
              seen_link[fid]=id;seen_robot[fid]=t;
              for(int v=0;v<nv;v++){const int c=cls(v?(all_prior_geom||(m&1)):pri,free,hit,ray,old,known_ground[cid]);
                if(new_link){output[stats_id(t,p.link,entities,v,c,0)]++;
                  if(height_totals)height_totals[((p.link*shape.z()+k)*nv+v)*nc+c]++;
                  if(initial_missing&&!t&&c==never)initial_missing[((p.link*coarse_count+cid)*nv+v)*3]++;}
                if(new_robot)for(int jv=1;jv<3;jv++)output[stats_id(t,who[jv],entities,v,c,0)]++;
              }
            }
          }
          if(std::abs(d)>diagonal+epsilon)continue;
          // D0's surface search returns a point on the exterior of this link and a rigorous
          // geometric upper bound. Mixed evidence in one sub-box is reflected in each possible
          // class's upper bound. Only the exact point can establish a positive lower bound.
          const double box_upper=.025-((fc-cc).cwiseAbs()-V::Constant(half)).cwiseMax(0.).maxCoeff();
          int possible[nv]={0,0};
          bool improve_needed=false;
          for(int v=0;v<nv;v++){
            for(int pv=0;pv<=1;pv++){
              if(!v&&bool(pv)!=pri)continue;
              if(v&&((pv&&!all_prior_geom&&!(m&2))||(!pv&&(all_prior_geom||(m&4)))))continue;
              for(int ov=0;ov<=1;ov++){
                if((ov&&!old_any)||(!ov&&old_full))continue;
                int c=cls(pv,free,hit,ray,ov,known_ground[cid]);possible[v]|=1<<c;
                auto dst=output+stats_id(t,p.link,entities,v,c,0);
                // Link/height may have different dominating witnesses; retain both.
                if(box_upper>std::min(dst[1],output[stats_id(t,nl+1+k,entities,v,c,1)])+tight)improve_needed=true;
              }
            }
          }
          if(!improve_needed && !(initial_missing&&!t)){for(int v=0;v<nv;v++)for(int c=0;c<nc;c++)if(possible[v]&(1<<c))
               for(int e:who){auto u=output+stats_id(t,e,entities,v,c,2);*u=std::max(*u,box_upper);} continue;}
          Result result;improve(ps,p,fine_box,cc,result,nullptr,0,false);
          if(result.upper<=0)continue;
          for(int v=0;v<nv;v++)for(int c=0;c<nc;c++)if(possible[v]&(1<<c))
               {for(int e:who){auto u=output+stats_id(t,e,entities,v,c,2);*u=std::max(*u,result.upper);}
                if(initial_missing&&!t&&c==never){auto u=initial_missing+((p.link*coarse_count+cid)*nv+v)*3+2;*u=std::max(*u,result.upper);}}
          if(result.low<=0)continue;
          bool point_old=old_full;
          if(!pinned&&!point_old&&old_any&&limit){
            if(tree.any(tree.nodes[p.id],0,limit,result.xyz))point_old=true;
            else for(auto& oldp:baseline) if(oldp.link>=0&&oldp.id!=p.id&&tree.any(tree.nodes[oldp.id],0,limit,result.xyz)){point_old=true;break;}
          }
          for(int v=0;v<nv;v++){
            const bool pcover=!v?pri:all_prior_geom || (m&4) || ((m&2)&&geom_contains(result.xyz,baseline,radii));
            int c=cls(pcover,free,hit,ray,point_old,known_ground[cid]);
            if(initial_missing&&!t&&c==never){auto u=initial_missing+((p.link*coarse_count+cid)*nv+v)*3+1;*u=std::max(*u,result.low);}
            for(int e:who){auto dst=output+stats_id(t,e,entities,v,c,0);
              if(result.low>dst[1]){dst[1]=result.low;dst[2]=std::max(dst[2],result.low);dst[3]=cid;dst[4]=p.id;}}
          }
        }
      }
    }
  }
  return 0;
}
}
