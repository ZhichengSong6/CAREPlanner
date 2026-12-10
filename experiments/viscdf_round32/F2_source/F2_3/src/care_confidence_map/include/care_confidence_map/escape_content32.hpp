#pragma once
#include <trajectory_msgs/JointTrajectory.h>
#include <openssl/sha.h>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
namespace care_f2 {
// Identical binary canonicalization in escape_binding32.py. ROS-owned header
// sequence/stamp are excluded; audit stamp and execution owner bind separately.
inline std::string contentHash(const trajectory_msgs::JointTrajectory& t) {
  SHA256_CTX ctx;SHA256_Init(&ctx);
  auto bytes=[&](const void* p,std::size_t n){SHA256_Update(&ctx,p,n);};
  auto integer=[&](std::uint64_t x){unsigned char b[8];for(int i=0;i<8;++i)b[i]=(x>>(8*i))&255;bytes(b,8);};
  auto string=[&](const std::string& s){integer(s.size());bytes(s.data(),s.size());};
  auto vector=[&](const std::vector<double>& v){integer(v.size());for(double x:v){std::uint64_t bits;std::memcpy(&bits,&x,8);integer(bits);}};
  string("care_f2_exact_content_v1");string(t.header.frame_id);integer(t.joint_names.size());
  for(const auto& name:t.joint_names)string(name);integer(t.points.size());
  for(const auto& p:t.points){integer(p.time_from_start.sec);integer(p.time_from_start.nsec);vector(p.positions);vector(p.velocities);vector(p.accelerations);vector(p.effort);}
  unsigned char digest[32];SHA256_Final(digest,&ctx);std::ostringstream out;
  for(unsigned char c:digest)out<<std::hex<<std::setw(2)<<std::setfill('0')<<int(c);return out.str();
}
}
