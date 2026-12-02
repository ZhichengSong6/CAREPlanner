#pragma once
#include <sensor_msgs/PointCloud2.h>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <cstdlib>
#include <care_confidence_map/snapshot_version.hpp>

namespace care_confidence_map {
constexpr double tracking_grid_max_age_s=.10;
constexpr char tracking_grid_topic[]="/care_planner/confidence_map/tracking_evidence";
inline bool trackingInputTraceEnabled() {
  const char* flag=std::getenv("CARE_TRACKING_INPUT_TRACE");
  return flag && std::string(flag)=="true";
}
// Organized columns in native map order. Each point carries its base-frame
// x/y, first z, resolution and the complete column's time-qualified cell states.
struct TrackingEvidenceGrid {
  static constexpr uint32_t metadata_bytes=4*sizeof(double);
  static sensor_msgs::PointCloud2 make(int nx,int ny,int nz,const std::array<double,3>& origin,double res) {
    sensor_msgs::PointCloud2 cloud;
    cloud.height=nx; cloud.width=ny; cloud.point_step=metadata_bytes+nz;
    cloud.row_step=cloud.width*cloud.point_step; cloud.is_dense=true;
    for (const auto* name: {"x","y","z","resolution","state"}) {
      sensor_msgs::PointField f; f.name=name; f.offset=cloud.fields.size()*sizeof(double);
      const bool state=f.name=="state";
      f.datatype=state ? sensor_msgs::PointField::UINT8 : sensor_msgs::PointField::FLOAT64;
      f.count=state ? nz : 1; cloud.fields.push_back(f);
    }
    cloud.data.resize(size_t(nx)*cloud.row_step);
    for(int x=0;x<nx;++x) for(int y=0;y<ny;++y) {
      const std::array<double,4> meta{{origin[0]+x*res,origin[1]+y*res,origin[2],res}};
      std::memcpy(&cloud.data[x*cloud.row_step+y*cloud.point_step],meta.data(),metadata_bytes);
    }
    return cloud;
  }
  static bool valid(const sensor_msgs::PointCloud2& c) {
    const bool versioned=c.fields.size()==6 && c.fields[5].name=="care_snapshot_version" &&
      c.fields[5].offset==metadata_bytes+c.fields[4].count && c.fields[5].count==2 &&
      c.fields[5].datatype==sensor_msgs::PointField::UINT32;
    return c.height && c.width && (c.fields.size()==5 || versioned) && c.fields[4].name=="state" &&
      !c.is_bigendian && c.fields[4].offset==metadata_bytes && c.fields[4].count>0 &&
      c.fields[4].datatype==sensor_msgs::PointField::UINT8 &&
      c.point_step==metadata_bytes+c.fields[4].count+(versioned?8:0) &&
      size_t(c.row_step)==size_t(c.width)*c.point_step && c.data.size()==size_t(c.row_step)*c.height;
  }
  static size_t offset(const sensor_msgs::PointCloud2& c,int x,int y,int z) {
    return size_t(x)*c.row_step+size_t(y)*c.point_step+metadata_bytes+z;
  }
  static uint8_t state(const sensor_msgs::PointCloud2& c,int x,int y,int z) {
    if (x<0 || y<0 || z<0 || unsigned(x)>=c.height || unsigned(y)>=c.width ||
        unsigned(z)>=c.fields[4].count) return 0;
    return c.data[offset(c,x,y,z)];
  }
};
} // namespace care_confidence_map
