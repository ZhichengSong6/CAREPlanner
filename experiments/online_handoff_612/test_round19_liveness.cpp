#include "egocentric_arm_planner/liveness_task_policy.hpp"
#include "egocentric_arm_planner/monitor_start_refusal.hpp"
#include <cassert>
#include <iostream>
using namespace egocentric_arm_planner;
int main(){
 std::vector<uint8_t> plain{1,2,3,4,5,6}, annotated{1,2,3,0,0,0,0,0,0,0,17,4,5,6,0,0,0,0,0,0,0,18};
 assert(semanticTrackingBytes(plain,3)==semanticTrackingBytes(annotated,11,3));
 annotated[4]=99;assert(semanticTrackingBytes(plain,3)==semanticTrackingBytes(annotated,11,3));
 annotated[12]=42;assert(semanticTrackingBytes(plain,3)!=semanticTrackingBytes(annotated,11,3));
 ExactSolveMemo memo;assert(memo.claim("state1/map1/goal1/init1"));assert(!memo.claim("state1/map1/goal1/init1"));
 assert(memo.claim("state1/map2/goal1/init1"));assert(memo.claim("state2/map2/goal1/init1"));assert(memo.claim("state2/map2/goal1/init2"));
 MonitorStartRefusal m;MonitorStartRefusal::Q q{};std::vector<double> shape{0.,.1,.2};MonitorStartRefusal::Receipt r;
 assert(m.offer(1,1,1,q,shape));m.candidateDenied(1,1,11,"test",r);
 assert(!m.offer(2,1,1,q,shape)); // Original default behaviour.
 assert(m.offer(3,1,1,q,shape,0,false)); // No cached negative; full audit must run.
 assert(!m.offer(3,1,1,q,shape,0,false)); // Raw identity is never reused.
 unsetenv("CARE_LIVENESS_FIX_V2");assert(!livenessV2Enabled());
 std::cout<<"R19 liveness: exact-input repeat withheld; changed inputs eligible; legacy cache unchanged; no negative result reused in V2\n";
}
