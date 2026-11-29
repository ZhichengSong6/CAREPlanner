#include "egocentric_arm_planner/monitor_start_refusal.hpp"
#include <cassert>
#include <string>

using Ledger=egocentric_arm_planner::MonitorStartRefusal;

int main() {
  Ledger s;Ledger::Q q{},far{};
  const std::vector<double> a{0.,.1,.26},b{0.,.1,.29},c{0.,.1,.36};
  Ledger::Receipt r;r.start=q;r.hint=q;r.map=70;r.measured=90;r.has_point=true;
  r.blocker="unknown";r.cell="3,4,5";r.point={{.1,.2,.3}};
  assert(s.offer(1,2,3,q,a));
  assert(!s.candidateDenied(1,1,6,"wrong_goal",r).raw);
  assert(!s.candidateDenied(2,77,6,"unowned",r).raw);
  assert(s.candidateDenied(2,1,6,"a",r).raw==1);
  assert(!s.candidateDenied(2,1,6,"a",r).raw);
  auto close=q;close[4]=.000999;
  assert(!s.offer(2,2,3,close,a) && s.paused);
  s.newDirection();
  assert(s.offer(3,2,3,close,b)); // Same start and 0.1s hint, genuinely different later path.
  r.execution=100;
  assert(!s.executionDenied(2,r).raw); // Wire order can reverse on ROS topics.
  auto first=s.signedCandidate(2,3,9,100,"b");
  assert(first.raw==3 && first.audit==9 && first.execution==100 && first.failures==1);
  assert(!s.executionDenied(2,r).raw && !s.paused);
  assert(s.offer(4,2,3,q,c));assert(!s.signedCandidate(2,4,11,101,"c").raw);
  r.execution=101;
  auto second=s.executionDenied(2,r);
  assert(std::string(second.state)=="start_refused_hold" && second.failures==2 && s.paused);
  assert(!s.observed({{.1,.2,.4}},90) && !s.observed(r.point,70));
  assert(s.paused);
  assert(s.observed(r.point,71) && !s.paused);
  assert(s.offer(5,2,3,q,a));
  far[1]=.001;assert(!Ledger::sameStart(q,far));
  s.signedCandidate(2,5,12,102,"a");
  s.moved(102);r.execution=102;assert(!s.executionDenied(2,r).raw);
  s.bind(8);assert(s.offer(6,8,1,q,a) && !s.paused);
}
