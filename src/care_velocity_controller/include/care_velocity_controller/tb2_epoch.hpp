#pragma once
// Default-off production local-brake recovery generations. All functions are
// called under the same stop-file guard as their publication/output operation.
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <stdexcept>
#include <unistd.h>
#include <std_msgs/Float64MultiArray.h>
#include <trajectory_msgs/JointTrajectory.h>
#include <ros/serialization.h>
#include <openssl/sha.h>
#include <boost/property_tree/json_parser.hpp>
#include <sstream>
#include <iomanip>
#include <vector>
namespace care_velocity_controller { namespace tb2 {
inline bool recoveryEnabled(){const char* v=std::getenv("CARE_TB2_LOCAL_RECOVERY");return v&&std::string(v)=="true";}
using Epoch=std::array<std::uint64_t,8>;
constexpr std::uint64_t EPOCH_MAGIC=0x54423245504f4348ULL;
inline std::string path(){const char* p=std::getenv("CARE_STOP_LATCH_FILE");if(!p||!*p)throw std::runtime_error("TB2 recovery has no output latch");return p;}
inline Epoch epoch(const std::string& latch_path=""){
  if(!recoveryEnabled())return Epoch{};
  const int fd=open(((latch_path.empty()?path():latch_path)+".epoch.bin").c_str(),O_RDONLY|O_CLOEXEC);if(fd<0)throw std::runtime_error("TB2 epoch absent");
  Epoch out{};const auto n=pread(fd,out.data(),sizeof(out),0);close(fd);
  if(n!=sizeof(out)||out[0]!=EPOCH_MAGIC||out[1]!=1)throw std::runtime_error("TB2 epoch corrupt");
  return out;
}
inline void label(std_msgs::Float64MultiArray& msg,const Epoch& e,std::uint64_t owner,std::uint64_t kind){
  if(!recoveryEnabled())return;
  std_msgs::MultiArrayDimension d;d.label="care_tb2_epoch_v1:"+std::to_string(e[2])+":"+std::to_string(owner)+":"+std::to_string(kind);d.size=7;d.stride=7;msg.layout.dim={d};
}
inline bool authorized(const std_msgs::Float64MultiArray& msg,const Epoch& e,const std::string& latch_path=""){
  if(!recoveryEnabled())return true;
  if(msg.layout.dim.size()!=1||msg.data.size()!=7)return false;
  const auto& s=msg.layout.dim[0].label;const std::string prefix="care_tb2_epoch_v1:";
  if(s.compare(0,prefix.size(),prefix))return false;
  try{
    std::size_t at=prefix.size(),n=0;const auto generation=std::stoull(s.substr(at),&n);at+=n;if(s.at(at++)!=':')return false;
    const auto owner=std::stoull(s.substr(at),&n);at+=n;if(s.at(at++)!=':')return false;
    const auto kind=std::stoull(s.substr(at),&n);at+=n;
    const bool basic=at==s.size()&&generation==e[2]&&kind>=1&&kind<=3&&(kind!=1||owner>=e[3]);
    if(!basic)return false;
    if(kind!=1)return true;
    boost::property_tree::ptree record;boost::property_tree::read_json((latch_path.empty()?path():latch_path)+".authorized_commits/owner_"+std::to_string(owner)+".json",record);
    return record.get<std::uint64_t>("epoch")==e[2]&&record.get<std::uint64_t>("execution_stamp_ns")==owner&&!record.get_child("serialized_sha256s").empty();
  }catch(...){return false;}
}
inline bool authorizedTrajectory(const trajectory_msgs::JointTrajectory& msg,const Epoch& e){
  if(!recoveryEnabled())return true;
  try{
    if(msg.header.stamp.toNSec()<e[3])return false;
    const auto n=ros::serialization::serializationLength(msg);std::vector<std::uint8_t> body(n);
    ros::serialization::OStream out(body.data(),n);ros::serialization::serialize(out,msg);
    unsigned char bytes[32];SHA256(body.data(),body.size(),bytes);std::ostringstream digest;
    for(auto b:bytes)digest<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(b);
    boost::property_tree::ptree row;boost::property_tree::read_json(path()+".authorized_commits/"+digest.str()+".json",row);
    return row.get<std::uint64_t>("epoch")==e[2]&&row.get<std::uint64_t>("execution_stamp_ns")==msg.header.stamp.toNSec()&&row.get<std::string>("serialized_sha256")==digest.str();
  }catch(...){return false;}
}
}}
