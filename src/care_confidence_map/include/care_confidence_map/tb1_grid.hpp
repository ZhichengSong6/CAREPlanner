#pragma once
#include <pinocchio/fwd.hpp>
#include <care_confidence_map/vbc_primitive_model.hpp>
#include <sensor_msgs/PointCloud2.h>
#include <set>
#include <cstring>
#include <stdexcept>

namespace care_tb1 {
// The frozen mapper's organized-column format and measured lattice centers.
// This class has no stopping-distance table or braking assumption.
struct Grid {
  sensor_msgs::PointCloud2ConstPtr wire;
  Eigen::Vector3d origin;double resolution=0.;int nx=0,ny=0,nz=0;
  std::uint64_t version=0;std::set<std::size_t> mask;
  void read(sensor_msgs::PointCloud2ConstPtr p) {
    if(!p||p->is_bigendian||(p->fields.size()!=5&&p->fields.size()!=6)||!p->height||!p->width||
       p->fields[4].name!="state"||p->fields[4].offset!=32||p->fields[4].datatype!=sensor_msgs::PointField::UINT8||
       !p->fields[4].count||p->data.size()!=std::size_t(p->height)*p->row_step||p->row_step!=p->width*p->point_step||
       p->point_step!=32+p->fields[4].count+(p->fields.size()==6?8:0))throw std::runtime_error("Malformed TB1 evidence grid");
    for(int j=0;j<4;++j)if(p->fields[j].datatype!=sensor_msgs::PointField::FLOAT64||p->fields[j].offset!=8u*j||p->fields[j].count!=1)
      throw std::runtime_error("Invalid TB1 grid metadata");
    nx=p->height;ny=p->width;nz=p->fields[4].count;double meta[4];std::memcpy(meta,p->data.data(),32);
    origin=Eigen::Vector3d(meta[0],meta[1],meta[2]);resolution=meta[3];
    if(!origin.allFinite()||(origin-Eigen::Vector3d(-.95,-.95,0.)).cwiseAbs().maxCoeff()>1e-12||
       !std::isfinite(resolution)||std::abs(resolution-.05)>1e-12||nx!=38||ny!=38||nz!=23)
      throw std::runtime_error("Unexpected TB1 measured lattice");
    for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){
      std::memcpy(meta,&p->data[x*p->row_step+y*p->point_step],32);
      if(std::abs(meta[0]-origin.x()-x*resolution)>1e-10||std::abs(meta[1]-origin.y()-y*resolution)>1e-10||
         std::abs(meta[2]-origin.z())>1e-10||meta[3]!=resolution)throw std::runtime_error("Nonuniform TB1 lattice");
      for(int z=0;z<nz;++z)if(p->data[x*p->row_step+y*p->point_step+32+z]>2)throw std::runtime_error("Invalid TB1 evidence state");
    }
    version=0;
    if(p->fields.size()==6){
      const auto& f=p->fields[5];
      if(f.name!="care_snapshot_version"||f.datatype!=sensor_msgs::PointField::UINT32||f.count!=2||f.offset!=32u+nz)
        throw std::runtime_error("Invalid TB1 map identity");
      std::uint32_t words[2];std::memcpy(words,&p->data[f.offset],8);version=(std::uint64_t(words[1])<<32)|words[0];
    }
    wire=std::move(p);
  }
  template<class Function> void near(const care_confidence_map::VbcPrimitive& body,double margin,Function visit)const {
    const auto extent=body.aabbHalfExtent(margin+1e-12);
    Eigen::Array3i lo=((body.center-extent-origin)/resolution).array().ceil().cast<int>();
    Eigen::Array3i hi=((body.center+extent-origin)/resolution).array().floor().cast<int>();
    lo=lo.max(Eigen::Array3i::Zero());hi=hi.min(Eigen::Array3i(nx-1,ny-1,nz-1));
    for(int x=lo.x();x<=hi.x();++x)for(int y=lo.y();y<=hi.y();++y)for(int z=lo.z();z<=hi.z();++z){
      const std::size_t id=(x*ny+y)*nz+z;
      if(!mask.count(id)&&wire->data[x*wire->row_step+y*wire->point_step+32+z]==0)visit(origin+resolution*Eigen::Vector3d(x,y,z),id);
    }
  }
};
}
