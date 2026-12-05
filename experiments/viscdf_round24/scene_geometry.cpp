// Offline fully-known scene feasibility, actual Gazebo collision STL meshes.
#include "/home/zhicheng/Project/CAREPlanner/.worktrees/online-planner-612/experiments/online_handoff_612/round16_mesh_rays.cpp"
extern "C" double scene_radius(void* handle){double r=0.;for(const auto& t:static_cast<Mesh*>(handle)->t)for(const auto& p:{t.a,t.b,t.c})r=std::max(r,std::sqrt(dot(p,p)));return r;}
extern "C" void scene_clearance(void** handles,const double* matrices,int bodies,const int* owners,const double* boxes,int nb,double* out){
  out[0]=out[1]=out[2]=1e6;
  std::vector<fcl::CollisionObjectd> objects;objects.reserve(bodies);
  for(int i=0;i<bodies;++i){fcl::Transform3d T=fcl::Transform3d::Identity();for(int j=0;j<3;++j){T.translation()[j]=matrices[16*i+4*j+3];for(int k=0;k<3;++k)T.linear()(j,k)=matrices[16*i+4*j+k];}objects.emplace_back(static_cast<Mesh*>(handles[i])->shape,T);}
  // Conservative actual-mesh local AABB transformed to world ground plane.
  // The fixed base legitimately contacts the mounting plane and is excluded.
  for(int i=0;i<bodies;++i)if(owners[i]>0){const auto& bounds=static_cast<Mesh*>(handles[i])->nodes[0];
    for(int bits=0;bits<8;++bits){double z=matrices[16*i+11];for(int axis=0;axis<3;++axis)z+=matrices[16*i+8+axis]*((bits&(1<<axis))?bounds.hi[axis]:bounds.lo[axis]);out[2]=std::min(out[2],z);}}
  fcl::DistanceRequestd request;request.enable_signed_distance=false;
  fcl::CollisionRequestd collision;
  for(int i=0;i<bodies;++i){
    for(int b=0;b<nb;++b){const double* x=boxes+6*b;auto shape=std::make_shared<fcl::Boxd>(x[3],x[4],x[5]);fcl::Transform3d T=fcl::Transform3d::Identity();T.translation()=fcl::Vector3d(x[0],x[1],x[2]);fcl::CollisionObjectd box(shape,T);fcl::CollisionResultd hit;fcl::collide(&objects[i],&box,collision,hit);if(hit.isCollision()){out[0]=0.;continue;}fcl::DistanceResultd d;fcl::distance(&objects[i],&box,request,d);out[0]=std::min(out[0],d.min_distance);}
    for(int j=i+1;j<bodies;++j){if(std::abs(owners[i]-owners[j])<=1)continue;fcl::CollisionResultd hit;fcl::collide(&objects[i],&objects[j],collision,hit);if(hit.isCollision()){out[1]=0.;continue;}fcl::DistanceResultd d;fcl::distance(&objects[i],&objects[j],request,d);out[1]=std::min(out[1],d.min_distance);}
  }
}
