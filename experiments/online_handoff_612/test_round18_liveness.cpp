#include "egocentric_arm_planner/liveness_task_policy.hpp"
#include <cassert>
using namespace egocentric_arm_planner;
int main(){
  LivenessTaskPolicy p;
  for(int i=0;i<1200;++i){double t=i*.5;
    bool request=p.tick(t,true,true);
    if(i%2==0 && i>=2)assert(request);
    if(request)p.attempted(t);
  }
  assert(!p.tick(601.,true,false));
  assert(!p.tick(0.,true,true)); // simulation reset
  assert(p.tick(1.,true,true));
  p.attempted(1.);assert(!p.tick(1.5,true,true));assert(p.tick(2.,true,true));
  LivenessTaskPolicy held;assert(!held.tick(0.,true,true));assert(held.tick(1.,true,true));
  assert(held.pending);assert(!held.tick(1.5,true,true));assert(held.tick(2.,true,true));
  RepairViewProgress v;assert(!v.tick(0.,"A",1.,false));assert(v.tick(3.,"A",1.,false));
  assert(!v.blocked(3.,"A"));assert(v.tick(6.,"A",1.,false));assert(v.blocked(15.99,"A"));
  assert(!v.blocked(16.,"A"));assert(!v.tick(7.,"B",1.,false));
  assert(!v.tick(9.,"B",1.,true));assert(!v.tick(11.,"B",1.,false));
  assert(v.tick(12.,"B",1.,false));
}
