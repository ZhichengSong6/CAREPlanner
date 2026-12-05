// Offline fully-known scene feasibility, actual Gazebo collision STL meshes.
#include "/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612/experiments/online_handoff_612/round16_mesh_rays.cpp"
extern "C" double scene_radius(void* handle){double r=0.;for(const auto& t:static_cast<Mesh*>(handle)->t)for(const auto& p:{t.a,t.b,t.c})r=std::max(r,std::sqrt(dot(p,p)));return r;}
extern "C" void scene_bounds(void* handle,double* out){const auto& b=static_cast<Mesh*>(handle)->nodes[0];for(int j=0;j<3;++j){out[j]=b.lo[j];out[j+3]=b.hi[j];}}
extern "C" int scene_constraints(void** handles,const double* matrices,int bodies,const int* owners,const double* boxes,int nb,int flags,double* out){
  std::vector<fcl::CollisionObjectd> objects;objects.reserve(bodies);
  std::vector<Eigen::AlignedBox3d> bounds;bounds.reserve(bodies);
  for(int i=0;i<bodies;++i){fcl::Transform3d T=fcl::Transform3d::Identity();for(int j=0;j<3;++j){T.translation()[j]=matrices[16*i+4*j+3];for(int k=0;k<3;++k)T.linear()(j,k)=matrices[16*i+4*j+k];}objects.emplace_back(static_cast<Mesh*>(handles[i])->shape,T);}
  for(int i=0;i<bodies;++i){const auto& local=static_cast<Mesh*>(handles[i])->nodes[0];Eigen::AlignedBox3d box;
    for(int bits=0;bits<8;++bits){Eigen::Vector3d p;for(int j=0;j<3;++j){p[j]=matrices[16*i+4*j+3];for(int k=0;k<3;++k)p[j]+=matrices[16*i+4*j+k]*((bits&(1<<k))?local.hi[k]:local.lo[k]);}box.extend(p);}
    box.min().array()-=1e-12;box.max().array()+=1e-12;bounds.push_back(box);}
  fcl::DistanceRequestd request;request.enable_signed_distance=false;
  fcl::CollisionRequestd collision;int n=0;
  auto gap=[&](int i,fcl::CollisionObjectd& object,const Eigen::AlignedBox3d& other){
    Eigen::Vector3d delta=(bounds[i].min()-other.max()).cwiseMax(other.min()-bounds[i].max()).cwiseMax(Eigen::Vector3d::Zero());
    const double lower=std::nextafter(delta.norm(),-std::numeric_limits<double>::infinity());
    // An enclosing-box separation is a valid lower bound, not a mesh distance.
    // Near5cm use exact FCL; far constraints need only a conservative proof.
    if(lower>.055&&!(flags&8))return lower;
    fcl::CollisionResultd hit;fcl::collide(&objects[i],&object,collision,hit);if(hit.isCollision())return 0.;
    fcl::DistanceResultd d;fcl::distance(&objects[i],&object,request,d);return d.min_distance;
  };
  if(flags&1)for(int i=0;i<bodies;++i)for(int b=0;b<nb;++b){const double* x=boxes+6*b;auto shape=std::make_shared<fcl::Boxd>(x[3],x[4],x[5]);fcl::Transform3d T=fcl::Transform3d::Identity();T.translation()=fcl::Vector3d(x[0],x[1],x[2]);fcl::CollisionObjectd box(shape,T);
    Eigen::AlignedBox3d bb(T.translation()-fcl::Vector3d(x[3],x[4],x[5])/2.,T.translation()+fcl::Vector3d(x[3],x[4],x[5])/2.);bb.min().array()-=1e-12;bb.max().array()+=1e-12;out[n++]=gap(i,box,bb);}
  if(flags&2)for(int i=0;i<bodies;++i)for(int j=i+1;j<bodies;++j)if(std::abs(owners[i]-owners[j])>1)out[n++]=gap(i,objects[j],bounds[j]);
  if(flags&4)for(int i=0;i<bodies;++i)if(owners[i]>0)out[n++]=bounds[i].min()[2];
  return n;
}
extern "C" void scene_clearance(void** handles,const double* matrices,int bodies,const int* owners,const double* boxes,int nb,double* out){
  std::vector<double> values(bodies*nb+bodies*bodies+bodies);scene_constraints(handles,matrices,bodies,owners,boxes,nb,7,values.data());
  out[0]=out[1]=out[2]=1e6;int k=0;
  for(int i=0;i<bodies*nb;++i)out[0]=std::min(out[0],values[k++]);
  for(int i=0;i<bodies;++i)for(int j=i+1;j<bodies;++j)if(std::abs(owners[i]-owners[j])>1)out[1]=std::min(out[1],values[k++]);
  for(int i=0;i<bodies;++i)if(owners[i]>0)out[2]=std::min(out[2],values[k++]);
}
