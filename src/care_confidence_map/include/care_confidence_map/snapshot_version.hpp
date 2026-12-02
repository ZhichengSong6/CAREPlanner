#pragma once
#include <sensor_msgs/PointCloud2.h>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>

namespace care_confidence_map {
inline bool snapshotVersionsEnabled(){const auto* f=std::getenv("CARE_AUDIT_SNAPSHOT_VERSIONS");return f && std::string(f)=="true";}
inline uint64_t snapshotVersion(const sensor_msgs::PointCloud2& c){
  for(const auto& f:c.fields)if(f.name=="care_snapshot_version") {
    if(c.is_bigendian || f.datatype!=sensor_msgs::PointField::UINT32 || f.count!=2 || f.offset+8>c.point_step || c.data.size()<c.point_step)return 0;
    uint64_t value=0;std::memcpy(&value,c.data.data()+f.offset,8);return value;
  }
  return 0;
}
inline void stampSnapshotVersion(sensor_msgs::PointCloud2& c,uint64_t version){
  if(!snapshotVersionsEnabled())return;
  if(!version || c.is_bigendian || !c.point_step || c.row_step!=c.width*c.point_step || c.data.size()!=size_t(c.row_step)*c.height)
    return; // Recording failure leaves original control bytes intact; version0 is unqualified.
  uint32_t offset=c.point_step;bool found=false;
  for(const auto& f:c.fields)if(f.name=="care_snapshot_version"){offset=f.offset;found=true;}
  if(!found){
    auto old=std::move(c.data);const uint32_t stride=c.point_step;c.point_step+=8;c.row_step=c.width*c.point_step;
    c.data.resize(size_t(c.row_step)*c.height);
    for(size_t i=0;i<size_t(c.width)*c.height;++i)std::memcpy(c.data.data()+i*c.point_step,old.data()+i*stride,stride);
    sensor_msgs::PointField field;field.name="care_snapshot_version";field.offset=offset;field.datatype=sensor_msgs::PointField::UINT32;field.count=2;c.fields.push_back(field);
  }
  for(size_t i=0;i<size_t(c.width)*c.height;++i)std::memcpy(c.data.data()+i*c.point_step+offset,&version,8);
}
inline uint64_t receiptVersion(const std::string& key){const auto i=key.rfind(':');return i==std::string::npos?0:std::stoull(key.substr(i+1));}
}
