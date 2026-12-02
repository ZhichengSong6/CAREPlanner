// Read-only replay of the exact deployed scalar stop-envelope geometry kernel.
#include <care_confidence_map/unified_margin.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <memory>
using namespace care_confidence_map;
struct Probe {
  UnifiedMargin table;TrackingMargins floors;VbcPrimitiveFrame frame;
  VbcGrid grid{Eigen::Vector3d(-.95,-.95,0.),Eigen::Vector3d(.90,.90,1.10),.05};
  sensor_msgs::PointCloud2 cloud=TrackingEvidenceGrid::make(38,38,23,{{-.95,-.95,0.}},.05);
};
static thread_local std::string last_error;
extern "C" const char* monitor_error(){return last_error.c_str();}
extern "C" void* monitor_create(const char* file) {
 try {
  auto p=std::unique_ptr<Probe>(new Probe);boost::property_tree::ptree j;boost::property_tree::read_json(file,j);
  p->table.load(j.get<std::string>("envelope"),j.get<std::string>("urdf"),{"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"},.005);
  p->floors=loadTrackingMargins(j.get<std::string>("urdf"));
  for(const auto& item:j.get_child("solids")) {
   const auto& r=item.second;VbcPrimitive b;b.link_name=r.get<std::string>("link");b.collision_name=r.get<std::string>("name");
   const auto kind=r.get<std::string>("type");b.kind=kind=="box"?PrimitiveKind::Box:kind=="cylinder"?PrimitiveKind::Cylinder:PrimitiveKind::Sphere;
   int k=0;for(const auto& v:r.get_child("half_size"))b.half_size[k++]=v.second.get_value<double>();
   b.radius=r.get<double>("radius");b.half_length=r.get<double>("half_length");p->frame.primitives.push_back(b);
  }
  return p.release();
 }catch(const std::exception& e){last_error=e.what();return nullptr;}
}
extern "C" void monitor_free(void* p){delete static_cast<Probe*>(p);}
extern "C" void monitor_evaluate(void* handle,const double* transforms,const double* velocities,
 const unsigned char* states,int n,int* result,double* witness) {
 auto& p=*static_cast<Probe*>(handle);const int m=p.frame.primitives.size();
 for(int x=0;x<38;++x)for(int y=0;y<38;++y)for(int z=0;z<23;++z)
  p.cloud.data[TrackingEvidenceGrid::offset(p.cloud,x,y,z)]=states[(x*38+y)*23+z];
 const std::vector<std::string> names{"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"};
 for(int i=0;i<n;++i) {
  for(int j=0;j<m;++j){const auto* t=transforms+(i*m+j)*16;auto& b=p.frame.primitives[j];
   for(int a=0;a<3;++a){b.center[a]=t[a*4+3];for(int c=0;c<3;++c)b.rotation(a,c)=t[a*4+c];}}
  Eigen::VectorXd v(7);for(int k=0;k<7;++k)v[k]=velocities[i*7+k];UnifiedWitness w;
  try {
   result[i]=unifiedFrame(p.table,p.frame,v,p.cloud,p.grid,p.floors,false,0.,w)?1:0;
   witness[i*6]=std::find(names.begin(),names.end(),w.link)-names.begin();
   witness[i*6+1]=w.has_cell?(w.cell.x()*38+w.cell.y())*23+w.cell.z():-1;
   witness[i*6+2]=w.raw;witness[i*6+3]=w.predicted;witness[i*6+4]=w.reserve;witness[i*6+5]=w.blocker=="occupied"?2:0;
  }catch(const UnsupportedUnifiedSpeed& e){result[i]=-1;}
  catch(const std::exception& e){result[i]=-2;last_error=e.what();}
 }
}
