// Offline only: front-face ray casting against the actual donor visual meshes.
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>
#include <memory>
#include <fcl/fcl.h>
namespace {
using V=std::array<double,3>;
V sub(V a,V b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
V cross(V a,V b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Tri{V a,b,c,lo,hi,center;};
struct Node{V lo,hi;int start,end,left=-1,right=-1;};
struct Mesh{
 std::vector<Tri> t;std::vector<Node> nodes;
 std::shared_ptr<fcl::BVHModel<fcl::OBBRSSd>> shape;
 int build(int a,int b){
  Node n;n.start=a;n.end=b;n.lo={{1e100,1e100,1e100}};n.hi={{-1e100,-1e100,-1e100}};
  for(int i=a;i<b;++i)for(int k=0;k<3;++k){n.lo[k]=std::min(n.lo[k],t[i].lo[k]);n.hi[k]=std::max(n.hi[k],t[i].hi[k]);}
  int id=nodes.size();nodes.push_back(n);
  if(b-a>12){int axis=0;for(int k=1;k<3;++k)if(n.hi[k]-n.lo[k]>n.hi[axis]-n.lo[axis])axis=k;
   int m=(a+b)/2;std::nth_element(t.begin()+a,t.begin()+m,t.begin()+b,[axis](const Tri&a,const Tri&b){return a.center[axis]<b.center[axis];});
   int l=build(a,m),r=build(m,b);nodes[id].left=l;nodes[id].right=r;
  }return id;
 }
 bool box(const Node&n,V o,V d,double near,double far)const{
  for(int k=0;k<3;++k){if(std::abs(d[k])<1e-15){if(o[k]<n.lo[k]||o[k]>n.hi[k])return false;}
   else{double a=(n.lo[k]-o[k])/d[k],b=(n.hi[k]-o[k])/d[k];near=std::max(near,std::min(a,b));far=std::min(far,std::max(a,b));if(near>far)return false;}}
  return true;
 }
 void cast(int id,V o,V d,double near,double&best)const{
  const auto&n=nodes[id];if(!box(n,o,d,near,best))return;
  if(n.left>=0){cast(n.left,o,d,near,best);cast(n.right,o,d,near,best);return;}
  for(int i=n.start;i<n.end;++i){auto e1=sub(t[i].b,t[i].a),e2=sub(t[i].c,t[i].a),p=cross(d,e2);double det=dot(e1,p);
   if(det<=1e-14)continue; // Gazebo's ordinary one-sided visual materials.
   auto s=sub(o,t[i].a);double u=dot(s,p)/det;if(u<0||u>1)continue;
   auto q=cross(s,e1);double v=dot(d,q)/det;if(v<0||u+v>1)continue;
   double at=dot(e2,q)/det;if(at>near&&at<best)best=at;
  }
 }
};
thread_local std::string error;
}
extern "C" const char* mesh_error(){return error.c_str();}
extern "C" void* mesh_load(const char*path,const double*scale){
 Assimp::Importer loader;auto scene=loader.ReadFile(path,aiProcess_Triangulate|aiProcess_JoinIdenticalVertices|aiProcess_PreTransformVertices);
 if(!scene){error=loader.GetErrorString();return nullptr;}
 auto result=new Mesh;
 for(unsigned j=0;j<scene->mNumMeshes;++j){auto m=scene->mMeshes[j];
  for(unsigned f=0;f<m->mNumFaces;++f){auto face=m->mFaces[f];if(face.mNumIndices!=3)continue;Tri t;
   V*v[3]={&t.a,&t.b,&t.c};for(int p=0;p<3;++p){auto pt=m->mVertices[face.mIndices[p]];*v[p]={{pt.x*scale[0],pt.y*scale[1],pt.z*scale[2]}};}
   for(int k=0;k<3;++k){t.lo[k]=std::min({t.a[k],t.b[k],t.c[k]});t.hi[k]=std::max({t.a[k],t.b[k],t.c[k]});t.center[k]=(t.a[k]+t.b[k]+t.c[k])/3.;}result->t.push_back(t);
  }
 }if(result->t.empty()){delete result;error="Empty visual mesh";return nullptr;}
 std::vector<fcl::Vector3d> points;std::vector<fcl::Triangle> faces;
 for(const auto&t:result->t){int i=points.size();for(auto p:{t.a,t.b,t.c})points.emplace_back(p[0],p[1],p[2]);faces.emplace_back(i,i+1,i+2);}
 result->shape=std::make_shared<fcl::BVHModel<fcl::OBBRSSd>>();result->shape->beginModel();result->shape->addSubModel(points,faces);result->shape->endModel();
 result->build(0,result->t.size());return result;
}
extern "C" void mesh_free(void*p){delete static_cast<Mesh*>(p);}
extern "C" void mesh_cast(void*p,const double*T,const double*pixels,int n,double near,double far,double*out){
 auto&m=*static_cast<Mesh*>(p);V o={{T[3],T[7],T[11]}};
 for(int i=0;i<n;++i){V d;for(int k=0;k<3;++k)d[k]=T[4*k]*pixels[2*i]+T[4*k+1]*pixels[2*i+1]+T[4*k+2];double best=far;m.cast(0,o,d,near,best);out[i]=best<far?best:INFINITY;}
}
extern "C" double mesh_distance(void*a,const double*A,void*b,const double*B){
 auto&ma=*static_cast<Mesh*>(a);auto&mb=*static_cast<Mesh*>(b);
 fcl::Transform3d ta,tb;ta.matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(A);tb.matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(B);
 fcl::DistanceRequestd request;fcl::DistanceResultd result;
 return fcl::distance(ma.shape.get(),ta,mb.shape.get(),tb,request,result);
}
extern "C" void mesh_self(void**handles,const double*poses,int n,int count,const int*owners,unsigned char*out){
 for(int row=0;row<n;++row){out[row]=1;
  std::vector<fcl::Transform3d> T(count);std::vector<fcl::Vector3d> centers(count),extents(count);
  for(int p=0;p<count;++p){T[p].matrix()=Eigen::Map<const Eigen::Matrix<double,4,4,Eigen::RowMajor>>(poses+(row*count+p)*16);
   auto&m=*static_cast<Mesh*>(handles[p]);auto lo=m.nodes[0].lo,hi=m.nodes[0].hi;fcl::Vector3d c,h;
   for(int k=0;k<3;++k){c[k]=(lo[k]+hi[k])*.5;h[k]=(hi[k]-lo[k])*.5;}
   centers[p]=T[p]*c;extents[p]=T[p].linear().cwiseAbs()*h;
  }
  for(int a=0;a<count&&out[row];++a)for(int b=a+1;b<count;++b){
   if(std::abs(owners[a]-owners[b])<=1)continue;
   if(((centers[a]-centers[b]).cwiseAbs()-extents[a]-extents[b]).maxCoeff()>0)continue;
   auto&ma=*static_cast<Mesh*>(handles[a]);auto&mb=*static_cast<Mesh*>(handles[b]);fcl::CollisionRequestd request;fcl::CollisionResultd result;
   fcl::collide(ma.shape.get(),T[a],mb.shape.get(),T[b],request,result);if(result.isCollision()){out[row]=0;break;}
  }
 }
}
