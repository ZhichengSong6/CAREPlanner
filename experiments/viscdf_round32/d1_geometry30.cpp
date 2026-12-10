// Offline diagnostics only. No ROS initialization, publishers or planner.
#include <care_confidence_map/vbc_primitive_model.hpp>
#include <care_confidence_map/gcdf_primitive_anchors.hpp>
#include <cstring>
using namespace care_confidence_map;
namespace {TrajectoryRiskEvaluator fk;VbcPrimitiveModel model;std::string err;}
extern "C" const char* d1_error(){return err.c_str();}
extern "C" int d1_init(const char* urdf,const char* primitive){
 try{if(!fk.initializeKinematics(urdf,"base_link",&err)||!model.load(primitive,{"base_link","link1"},&err))return -1;return model.primitives().size();}
 catch(const std::exception& e){err=e.what();return -1;}}
extern "C" int d1_centers(const double* q,const double* xyz,int n,float* out,int* body){
 try{std::vector<VbcPrimitiveFrame> frames;
  if(!model.computeTrajectory(fk,{Eigen::Map<const Eigen::VectorXd>(q,7)},&frames,&err))return 1;
  for(int i=0;i<n;++i){double best=std::numeric_limits<double>::infinity();int b=-1;
   for(std::size_t j=0;j<frames[0].primitives.size();++j){double d=frames[0].primitives[j].signedDistanceXYZ(xyz[3*i],xyz[3*i+1],xyz[3*i+2]);if(d<best){best=d;b=j;}}
   out[i]=static_cast<float>(best);body[i]=b;}
  return 0;
 }catch(const std::exception& e){err=e.what();return 1;}}
extern "C" double d1_displacement(const double* delta){
 try{std::vector<std::string> names={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  auto bounds=model.displacementBounds(names,Eigen::Map<const Eigen::VectorXd>(delta,7));return *std::max_element(bounds.begin(),bounds.end());
 }catch(const std::exception& e){err=e.what();return std::numeric_limits<double>::quiet_NaN();}}
extern "C" int d1_shapes(const double* q,double* out){
 try{std::vector<VbcPrimitiveFrame> frames;if(!model.computeTrajectory(fk,{Eigen::Map<const Eigen::VectorXd>(q,7)},&frames,&err))return -1;
  int i=0;for(const auto& p:frames[0].primitives){double* d=out+18*i++;d[0]=static_cast<int>(p.kind);
   for(int j=0;j<3;++j){d[1+j]=p.center[j];d[13+j]=p.half_size[j];}
   for(int j=0;j<9;++j)d[4+j]=p.rotation.data()[j];d[16]=p.radius;d[17]=p.half_length;}
  return i;
 }catch(const std::exception& e){err=e.what();return -1;}}

extern "C" const char* d1_link_name(int i){return i>=0&&i<(int)model.primitives().size()?model.primitives()[i].link_name.c_str():"invalid";}
extern "C" const char* d1_collision_name(int i){return i>=0&&i<(int)model.primitives().size()?model.primitives()[i].collision_name.c_str():"invalid";}
