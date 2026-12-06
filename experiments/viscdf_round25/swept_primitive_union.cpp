// Read-only point distance to a finite union of filled collision primitives.
// No ROS, controller, model parameter or trajectory-prediction dependency.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
namespace {
using V=std::array<double,3>;
struct Body {int kind;V dims,c,lo,hi,axis;std::array<double,9> rotation;};
struct Node {V lo,hi;int left=-1,right=-1,first=0,last=0;};
std::string error;
struct Union {
 std::vector<Body> bodies;std::vector<int> order;std::vector<Node> nodes;
 int build(int first,int last){
  Node node;node.first=first;node.last=last;
  node.lo.fill(std::numeric_limits<double>::infinity());node.hi.fill(-std::numeric_limits<double>::infinity());
  for(int i=first;i<last;++i)for(int j=0;j<3;++j){node.lo[j]=std::min(node.lo[j],bodies[order[i]].lo[j]);node.hi[j]=std::max(node.hi[j],bodies[order[i]].hi[j]);}
  int at=int(nodes.size());nodes.push_back(node);
  if(last-first>8){
   int axis=0;for(int j=1;j<3;++j)if(node.hi[j]-node.lo[j]>node.hi[axis]-node.lo[axis])axis=j;
   int mid=(first+last)/2;
   std::nth_element(order.begin()+first,order.begin()+mid,order.begin()+last,[&](int a,int b){return bodies[a].lo[axis]+bodies[a].hi[axis]<bodies[b].lo[axis]+bodies[b].hi[axis];});
   int left=build(first,mid),right=build(mid,last);nodes[at].left=left;nodes[at].right=right;
  }
  return at;
 }
 static double lower(const Node& b,const V& p){double sum=0.;for(int j=0;j<3;++j){double d=std::max(0.,std::max(b.lo[j]-p[j],p[j]-b.hi[j]));sum+=d*d;}return sum;}
 static double distance2(const Body& b,const V& p){
  if(b.kind==2){double sum=0.;for(int j=0;j<3;++j){double d=p[j]-b.c[j];sum+=d*d;}double d=std::max(0.,std::sqrt(sum)-b.dims[0]);return d*d;}
  if(b.kind==1){double length2=0.,axial=0.;for(int j=0;j<3;++j){double d=p[j]-b.c[j];length2+=d*d;axial+=d*b.axis[j];}double radial=std::max(0.,std::sqrt(std::max(0.,length2-axial*axial))-b.dims[0]);double end=std::max(0.,std::abs(axial)-b.dims[1]/2.);return radial*radial+end*end;}
  V q{};for(int j=0;j<3;++j)for(int k=0;k<3;++k)q[j]+=b.rotation[3*k+j]*(p[k]-b.c[k]);
  double sum=0.;for(int j=0;j<3;++j){double d=std::max(0.,std::abs(q[j])-b.dims[j]/2.);sum+=d*d;}return sum;
 }
 double search(int at,const V& p,double best)const{
  const auto& node=nodes[at];if(lower(node,p)>best+1e-24)return best;
  if(node.left<0){for(int i=node.first;i<node.last;++i){best=std::min(best,distance2(bodies[order[i]],p));if(best==0.)break;}return best;}
  int a=node.left,b=node.right;if(lower(nodes[a],p)>lower(nodes[b],p))std::swap(a,b);
  best=search(a,p,best);return best==0.?0.:search(b,p,best);
 }
};
}
extern "C" const char* spu_error(){return error.c_str();}
extern "C" int spu_distances(const double* frames,int poses,const int* kinds,const double* dims,const double* offsets,int parts,const double* points,int count,double* result){
 try{
  if(poses<1||parts<1||count<1||std::size_t(poses)*parts>1000000)throw std::runtime_error("Invalid filled primitive union size");
  for(std::size_t i=0;i<std::size_t(poses)*16;++i)if(!std::isfinite(frames[i]))throw std::runtime_error("Nonfinite predicted pose");
  for(std::size_t i=0;i<std::size_t(count)*3;++i)if(!std::isfinite(points[i]))throw std::runtime_error("Nonfinite actual material point");
  for(std::size_t i=0;i<std::size_t(parts)*16;++i)if(!std::isfinite(offsets[i]))throw std::runtime_error("Nonfinite primitive origin");
  for(std::size_t i=0;i<std::size_t(parts)*3;++i)if(!std::isfinite(dims[i]))throw std::runtime_error("Nonfinite primitive dimension");
  Union u;u.bodies.reserve(std::size_t(poses)*parts);
  for(int p=0;p<poses;++p)for(int part=0;part<parts;++part){
   Body body;body.kind=kinds[part];if(body.kind<0||body.kind>2)throw std::runtime_error("Unknown primitive");
   for(int j=0;j<3;++j)body.dims[j]=dims[3*part+j];
   if(body.dims[0]<=0.||(body.kind==0&&(body.dims[1]<=0.||body.dims[2]<=0.))||(body.kind==1&&body.dims[1]<=0.))throw std::runtime_error("Invalid primitive dimensions");
   const double* a=frames+16*p;const double* b=offsets+16*part;
   for(int i=0;i<3;++i){
    body.c[i]=a[4*i+3];for(int k=0;k<3;++k)body.c[i]+=a[4*i+k]*b[4*k+3];
    for(int j=0;j<3;++j){body.rotation[3*i+j]=0.;for(int k=0;k<3;++k)body.rotation[3*i+j]+=a[4*i+k]*b[4*k+j];}
   }
   body.axis.fill(0.);
   if(body.kind==1){double norm=0.;for(int i=0;i<3;++i){body.axis[i]=body.rotation[3*i+2];norm+=body.axis[i]*body.axis[i];}norm=std::sqrt(norm);for(double& value:body.axis)value/=norm;for(double value:body.axis)if(value!=0.){if(value<0.)for(double& component:body.axis)component=-component;break;}}
   for(int i=0;i<3;++i){
    double extent=body.dims[0];
    if(body.kind==0){extent=0.;for(int j=0;j<3;++j)extent+=std::abs(body.rotation[3*i+j])*body.dims[j]/2.;}
    if(body.kind==1)extent=body.dims[0]*std::sqrt(std::max(0.,1.-body.axis[i]*body.axis[i]))+body.dims[1]*std::abs(body.axis[i])/2.;
    body.lo[i]=std::nextafter(body.c[i]-extent-1e-12,-std::numeric_limits<double>::infinity());body.hi[i]=std::nextafter(body.c[i]+extent+1e-12,std::numeric_limits<double>::infinity());
   }
   u.bodies.push_back(body);
  }
  // Remove only exactly identical filled sets. Sphere rotation and cylinder
  // roll/sign of its axis do not change their geometry. No rounding/binning.
  auto less=[](const Body& a,const Body& b){
   if(a.kind!=b.kind)return a.kind<b.kind;
   for(int j=0;j<3;++j)if(a.dims[j]!=b.dims[j])return a.dims[j]<b.dims[j];
   for(int j=0;j<3;++j)if(a.c[j]!=b.c[j])return a.c[j]<b.c[j];
   if(a.kind==0)for(int j=0;j<9;++j)if(a.rotation[j]!=b.rotation[j])return a.rotation[j]<b.rotation[j];
   if(a.kind==1)for(int j=0;j<3;++j)if(a.axis[j]!=b.axis[j])return a.axis[j]<b.axis[j];
   return false;
  };
  std::sort(u.bodies.begin(),u.bodies.end(),less);u.bodies.erase(std::unique(u.bodies.begin(),u.bodies.end(),[&](const Body& a,const Body& b){return !less(a,b)&&!less(b,a);}),u.bodies.end());
  u.order.resize(u.bodies.size());std::iota(u.order.begin(),u.order.end(),0);u.nodes.reserve(2*u.bodies.size());u.build(0,int(u.bodies.size()));
  #pragma omp parallel for schedule(dynamic,64) num_threads(2)
  for(int i=0;i<count;++i){V p{{points[3*i],points[3*i+1],points[3*i+2]}};result[i]=std::sqrt(u.search(0,p,std::numeric_limits<double>::infinity()));}
  return 0;
 }catch(const std::exception& e){error=e.what();return 1;}
}
