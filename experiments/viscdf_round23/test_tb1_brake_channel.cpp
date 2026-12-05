#include "tb1_brake_channel.hpp"
#include <cassert>
#include <cmath>
int main(){
  care_tb1::LimiterFrame f{};f.kind=1;f.sim_ns=1000000000;f.velocity[0]=.3;f.velocity[1]=-.3;
  auto pending=care_tb1::trustedBrake(f,1005000000,1000000000,17);
  assert(pending.pending&&!pending.fallback&&pending.velocity[0]==.3&&pending.velocity[1]==-.3);
  auto fallback=care_tb1::trustedBrake(f,1010000000,1000000000,17);
  assert(!fallback.pending&&fallback.fallback&&std::abs(fallback.velocity[0]-.27)<1e-14);
  f.kind=2;f.latch_mono=17;f.sim_ns=1010000000;f.velocity[0]=.27;
  auto trusted=care_tb1::trustedBrake(f,1015000000,1000000000,17);
  assert(!trusted.pending&&!trusted.fallback&&trusted.velocity[0]==.27);
  auto stale=care_tb1::trustedBrake(f,1020000000,1000000000,17);
  assert(stale.fallback&&std::abs(stale.velocity[0]-.24)<1e-14);
  bool refused=false;try{care_tb1::trustedBrake(f,1015000000,1000000000,18);}catch(...){refused=true;}assert(refused);
  refused=false;try{care_tb1::trustedBrake(f,1000000000,1000000000,17);}catch(...){refused=true;}assert(refused);
  auto rest=care_tb1::trustedBrake(f,2010000000,1000000000,17);
  for(double v:rest.velocity)assert(v==0.);
}
