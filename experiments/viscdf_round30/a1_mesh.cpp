// Offline A1 only. Actual visual triangles, one-sided as Gazebo materials.
// BVH/ray semantics follow the validated round16_mesh_rays.cpp oracle;
// pair batching avoids millions of Python calls. No runtime search uses it.
#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>
namespace {
using V=std::array<double,3>;
V sub(V a,V b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
V cross(V a,V b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
struct Tri{V a,b,c,lo,hi,center;};
struct Node{V lo,hi;int start,end,left=-1,right=-1;};
struct Mesh{
 std::vector<Tri> t;std::vector<Node> nodes;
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
   if(det<=1e-14)continue;
   auto s=sub(o,t[i].a);double u=dot(s,p)/det;if(u<0||u>1)continue;
   auto q=cross(s,e1);double v=dot(d,q)/det;if(v<0||u+v>1)continue;
   double at=dot(e2,q)/det;if(at>near&&at<best)best=at;
  }
 }
};
thread_local std::string error;
}
extern "C" const char* a1_error(){return error.c_str();}
extern "C" void* a1_load(const char*path,const double*scale){
 Assimp::Importer loader;auto scene=loader.ReadFile(path,aiProcess_Triangulate|aiProcess_JoinIdenticalVertices|aiProcess_PreTransformVertices);
 if(!scene){error=loader.GetErrorString();return nullptr;}
 auto result=new Mesh;
 for(unsigned j=0;j<scene->mNumMeshes;++j){auto m=scene->mMeshes[j];
  for(unsigned f=0;f<m->mNumFaces;++f){auto face=m->mFaces[f];if(face.mNumIndices!=3)continue;Tri t;
   V*v[3]={&t.a,&t.b,&t.c};for(int p=0;p<3;++p){auto pt=m->mVertices[face.mIndices[p]];*v[p]={{pt.x*scale[0],pt.y*scale[1],pt.z*scale[2]}};}
   for(int k=0;k<3;++k){t.lo[k]=std::min({t.a[k],t.b[k],t.c[k]});t.hi[k]=std::max({t.a[k],t.b[k],t.c[k]});t.center[k]=(t.a[k]+t.b[k]+t.c[k])/3.;}result->t.push_back(t);
  }
 }if(result->t.empty()){delete result;error="Empty visual mesh";return nullptr;}
 result->build(0,result->t.size());return result;
}
extern "C" void a1_free(void*p){delete static_cast<Mesh*>(p);}
extern "C" void a1_occluded(void**handles,const double*body,const double*head,
 const double*points,const unsigned char*eligible,int n,int meshes,unsigned char*out){
 #pragma omp parallel for schedule(dynamic,64)
 for(int row=0;row<n;++row)for(int s=0;s<8;++s){
  int index=row*8+s;out[index]=0;if(!eligible[index])continue;
  const auto*H=head+index*16;V start={{H[3],H[7],H[11]}},delta;
  for(int k=0;k<3;++k)delta[k]=points[row*3+k]-start[k];
  double axial=H[2]*delta[0]+H[6]*delta[1]+H[10]*delta[2];
  // Ray parameter is fractional distance to p. Render clip is optical z.
  double near=.02/axial,best=1.-1e-9;
  for(int part=0;part<meshes;++part){
   const auto*T=body+(row*meshes+part)*16;V o,d;
   for(int k=0;k<3;++k){o[k]=0;d[k]=0;
    for(int j=0;j<3;++j){o[k]+=T[j*4+k]*(start[j]-T[j*4+3]);d[k]+=T[j*4+k]*delta[j];}}
   static_cast<Mesh*>(handles[part])->cast(0,o,d,near,best);
   if(best<1.-1e-9){out[index]=1;break;}
  }
 }
}
