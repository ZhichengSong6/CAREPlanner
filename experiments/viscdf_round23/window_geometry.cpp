// Offline exact1ms material-to-UNKNOWN center distances, no brake-table use.
#include <care_confidence_map/vbc_primitive_model.hpp>
#include <set>
using namespace care_confidence_map;
namespace {TrajectoryRiskEvaluator fk;VbcPrimitiveModel model;std::string error;}
extern "C" const char* wg_error(){return error.c_str();}
extern "C" int wg_init(const char* urdf){
  try{if(!fk.initializeKinematics(urdf,"base_link",&error)||!model.load(urdf,{"base_link","world"},&error))return 1;return 0;}
  catch(const std::exception& e){error=e.what();return 1;}}
extern "C" int wg_batch(const double* qs,int nq,const unsigned char* states,const int* mask,int nm,double* out,int* ids,int* links){
  try{
    std::set<int> excluded(mask,mask+nm);
    const std::vector<std::string> names={"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"};
    for(int i=0;i<nq;++i){std::vector<VbcPrimitiveFrame> frames;
      if(!model.computeTrajectory(fk,{Eigen::Map<const Eigen::VectorXd>(qs+7*i,7)},&frames,&error))return 1;
      double best=std::numeric_limits<double>::infinity();int cell=-1,link=-1;
      for(double radius:{.025,.05,.1,.2,.4,1.,4.}){
        for(const auto& p:frames.at(0).primitives){
          const auto extent=p.aabbHalfExtent(std::min(radius,best)+1e-12);
          const Eigen::Vector3d origin(-.95,-.95,0.);
          Eigen::Array3i lo=((p.center-extent-origin)/.05).array().ceil().cast<int>();
          Eigen::Array3i hi=((p.center+extent-origin)/.05).array().floor().cast<int>();
          lo=lo.max(Eigen::Array3i::Zero());hi=hi.min(Eigen::Array3i(37,37,22));
          for(int x=lo.x();x<=hi.x();++x)for(int y=lo.y();y<=hi.y();++y)for(int z=lo.z();z<=hi.z();++z){
            const int index=(x*38+y)*23+z;if(states[index] || excluded.count(index))continue;
            const double distance=p.signedDistance(origin+.05*Eigen::Vector3d(x,y,z));
            if(distance<best){best=distance;cell=index;link=std::find(names.begin(),names.end(),p.link_name)-names.begin();}
          }
        }
        if(best<=radius)break;
      }
      out[i]=best;ids[i]=cell;links[i]=link;
    }return 0;
  }catch(const std::exception& e){error=e.what();return 1;}}
extern "C" int wg_used(const double* qs,int nq,const unsigned char* eligible,double margin,unsigned char* used){
  try{const Eigen::Vector3d origin(-.95,-.95,0.);
    for(int i=0;i<nq;++i){std::vector<VbcPrimitiveFrame> frames;
      if(!model.computeTrajectory(fk,{Eigen::Map<const Eigen::VectorXd>(qs+7*i,7)},&frames,&error))return 1;
      for(const auto& p:frames.at(0).primitives){const auto extent=p.aabbHalfExtent(margin+1e-12);
        Eigen::Array3i lo=((p.center-extent-origin)/.05).array().ceil().cast<int>();
        Eigen::Array3i hi=((p.center+extent-origin)/.05).array().floor().cast<int>();
        lo=lo.max(Eigen::Array3i::Zero());hi=hi.min(Eigen::Array3i(37,37,22));
        for(int x=lo.x();x<=hi.x();++x)for(int y=lo.y();y<=hi.y();++y)for(int z=lo.z();z<=hi.z();++z){
          int id=(x*38+y)*23+z;if(eligible[id]&&!used[id]&&p.signedDistance(origin+.05*Eigen::Vector3d(x,y,z))<margin)used[id]=1;
        }
      }
    }return 0;
  }catch(const std::exception& e){error=e.what();return 1;}}
