#pragma once
// Read only while holding the same window stop-file mutex as the limiter.
// No ROS queue provenance is inferred from equal numerical velocities.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace care_tb1 {
struct LimiterFrame {
  std::uint64_t magic,version,sequence,sim_ns,kind,pid,latch_mono,reserved;
  double velocity[7];
};
static_assert(sizeof(LimiterFrame)==120,"Python/C++ trusted limiter frame mismatch");
constexpr std::uint64_t LIMITER_MAGIC=0x544231434D443031ULL;
inline LimiterFrame readLimiterFrame(const std::string& latch_path) {
  const int fd=open((latch_path+".limiter.bin").c_str(),O_RDONLY|O_CLOEXEC);
  if(fd<0)throw std::runtime_error("Missing trusted limiter enrollment");
  LimiterFrame frame{};const auto n=pread(fd,&frame,sizeof(frame),0);close(fd);
  if(n!=sizeof(frame)||frame.magic!=LIMITER_MAGIC||frame.version!=1||!frame.sequence||
      (frame.kind!=1&&frame.kind!=2)||!frame.pid)throw std::runtime_error("Invalid trusted limiter frame");
  for(double v:frame.velocity)if(!std::isfinite(v))throw std::runtime_error("Nonfinite trusted limiter output");
  return frame;
}
struct BrakeOutput {std::array<double,7> velocity{};bool pending=false,fallback=false;};
inline BrakeOutput trustedBrake(const LimiterFrame& frame,std::uint64_t sim_ns,
    std::uint64_t latch_sim_ns,std::uint64_t latch_mono) {
  BrakeOutput out;
  // Normal mode forwards only a limiter frame from this exact latch epoch.
  const bool fresh=frame.kind==2&&frame.latch_mono==latch_mono;
  if(frame.kind==2&&!fresh){
    // A completed local recovery can be re-latched before its first new
    // limiter callback. Only the physically verified zero rest frame survives.
    bool zero=true;for(double value:frame.velocity)zero=zero&&value==0.;
    if(zero)return out;
    throw std::runtime_error("Nonzero trusted brake belongs to a different latch epoch");
  }
  // ROS process clocks can lag one physical step. Earlier frame values are
  // already issued; a future frame more than one limiter period is invalid.
  if(frame.sim_ns>sim_ns+1000000ULL)throw std::runtime_error("Future trusted limiter frame");
  const auto age=sim_ns>=frame.sim_ns?sim_ns-frame.sim_ns:0;
  const auto since=sim_ns>=latch_sim_ns?sim_ns-latch_sim_ns:0;
  std::uint64_t ticks=0;
  if(fresh&&age<10000000ULL){
    std::copy(frame.velocity,frame.velocity+7,out.velocity.begin());return out;
  }
  // Before the next100Hz limiter result, retain only its last issued value
  // as the explicit delay part of the brake profile, never a queued nominal.
  out.pending=!fresh&&since<10000000ULL;
  if(!out.pending){out.fallback=true;ticks=fresh?age/10000000ULL:since/10000000ULL;}
  const std::array<double,7> acceleration{{3.,3.,4.,4.,6.,6.,6.}};
  for(std::size_t j=0;j<7;++j)out.velocity[j]=std::copysign(std::max(0.,std::abs(frame.velocity[j])-double(ticks)*.01*acceleration[j]),frame.velocity[j]);
  return out;
}
}
