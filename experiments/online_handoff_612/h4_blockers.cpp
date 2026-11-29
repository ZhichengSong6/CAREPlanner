// Offline swept centre queries. The two masks keep every involving moving link.
#include "oracle_clearance.cpp"
#include <cstdint>

extern "C" int h4_blocking_cells(const double* frames,const int* kinds,const double* half,
    const int* owner,int n,int nbody,const int* dims,const double* origin,double res,
    const double* margin,const double* sweep,uint8_t* unknown,uint8_t* occupied) {
  int flags=0;
  thread_local std::vector<Shape> shapes;
  thread_local std::vector<double> cache;
  std::vector<double> sizes(half,half+3*n);
  if (sizes!=cache) {
    shapes.clear();
    for (int i=0;i<n;++i) {
      const double* s=half+3*i;
      if (kinds[i]==1) shapes.push_back(std::make_shared<fcl::Boxd>(2*s[0],2*s[1],2*s[2]));
      else if(kinds[i]==2) shapes.push_back(std::make_shared<fcl::Cylinderd>(s[0],2*s[2]));
      else shapes.push_back(nullptr);
    }
    cache=sizes;
  }
  std::vector<Transform> tf(n);
  std::vector<Vec> ext(n);
  for(int i=0;i<n;++i) {
    auto& T=tf[i];T.matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(frames+16*i);
    if (!shapes[i]) continue;
    const auto R=T.linear();
    const auto c=T.translation();
    const auto s=half+3*i;
    for(int j=0;j<3;++j)
      ext[i][j]=kinds[i]==1 ? R.row(j).cwiseAbs().dot(Vec(s[0],s[1],s[2])) :
          std::hypot(R(j,0),R(j,1))*s[0]+std::abs(R(j,2))*s[2];
    if(i>=nbody || !owner[i]) continue;
    const int l=owner[i];
    const double du=margin[2*l]+sweep[l],dobs=margin[2*l+1]+sweep[l];
    const double radius=std::max(du,dobs);
    if(c.z()-ext[i].z()<sweep[l]-1e-12) flags|=2;
    std::array<int,3> low,hi;
    for(int j=0;j<3;++j) {
      double a=c[j]-ext[i][j],b=c[j]+ext[i][j];
      if(std::min(a-(origin[j]-.5*res),origin[j]+(dims[j]-.5)*res-b)<du-1e-12) flags|=1;
      low[j]=std::max(0,int(std::ceil((a-radius-origin[j])/res-1e-10)));
      hi[j]=std::min(dims[j]-1,int(std::floor((b+radius-origin[j])/res+1e-10)));
    }
    const uint8_t bit=uint8_t(1<<l);
    for(int x=low[0];x<=hi[0];++x)for(int y=low[1];y<=hi[1];++y)for(int z=low[2];z<=hi[2];++z) {
      Vec p(origin[0]+res*x,origin[1]+res*y,origin[2]+res*z);
      const double d=sdf(kinds[i],s,R.transpose()*(p-c));
      const int k=(x*dims[1]+y)*dims[2]+z;
      if(d<du-1e-12)unknown[k]|=bit;
      if(d<dobs-1e-12)occupied[k]|=bit;
    }
  }
  for(int i=0;i<nbody;++i)for(int j=i+1;j<n;++j) {
    if(!shapes[j] || (j<nbody && std::abs(owner[i]-owner[j])<=1)) continue;
    const double motion=sweep[owner[i]]+(j<nbody?sweep[owner[j]]:0.);
    const Vec gap=(tf[i].translation()-tf[j].translation()).cwiseAbs()-ext[i]-ext[j];
    if(gap.maxCoeff()>motion+1e-7)continue;
    fcl::DistanceRequestd request;
    request.gjk_solver_type=fcl::GST_LIBCCD;
    fcl::DistanceResultd result;
    fcl::distance(shapes[i].get(),tf[i],shapes[j].get(),tf[j],request,result);
    if(result.min_distance<=motion+1e-7)flags|=j<nbody?4:8;
  }
  return flags;
}

extern "C" double h4_self_overlap(const double* frames,const int* kinds,const double* half,
                                 const int* owner,int n,int* pair) {
  thread_local std::vector<Shape> solids;
  thread_local std::vector<double> prior;
  std::vector<double> sizes(half,half+3*n);
  if(sizes!=prior) {
    solids.clear();
    for(int i=0;i<n;++i) {
      const double* s=half+3*i;
      if(kinds[i]==1)solids.push_back(std::make_shared<fcl::Boxd>(2*s[0],2*s[1],2*s[2]));
      else solids.push_back(std::make_shared<fcl::Cylinderd>(s[0],2*s[2]));
    }
    prior=sizes;
  }
  std::vector<Transform> tf(n);
  std::vector<Vec> ext(n);
  for(int i=0;i<n;++i) {
    tf[i].matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(frames+16*i);
    const auto R=tf[i].linear();const double* s=half+3*i;
    for(int j=0;j<3;++j)ext[i][j]=kinds[i]==1? R.row(j).cwiseAbs().dot(Vec(s[0],s[1],s[2])):
        std::hypot(R(j,0),R(j,1))*s[0]+std::abs(R(j,2))*s[2];
  }
  double worst=0.;pair[0]=pair[1]=-1;
  for(int i=0;i<n;++i)for(int j=i+1;j<n;++j) {
    if(std::abs(owner[i]-owner[j])<=1)continue;
    if(((tf[i].translation()-tf[j].translation()).cwiseAbs()-ext[i]-ext[j]).maxCoeff()>0)continue;
    fcl::CollisionRequestd req(8,true);fcl::CollisionResultd result;
    fcl::collide(solids[i].get(),tf[i],solids[j].get(),tf[j],req,result);
    std::vector<fcl::Contactd> contacts;result.getContacts(contacts);
    for(auto& contact:contacts)if(contact.penetration_depth>worst) {
      worst=contact.penetration_depth;pair[0]=i;pair[1]=j;
    }
  }
  return worst;
}
