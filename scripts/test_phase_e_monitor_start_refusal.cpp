#include "egocentric_arm_planner/monitor_start_refusal.hpp"
#include <cassert>
#include <string>

using Ledger=egocentric_arm_planner::MonitorStartRefusal;

static void boundedSolve() {
  Ledger l;
  Ledger::Q q{{-.011686,.012408,.216248,.005668,-.0000046,.0000178,.0000014}};
  Ledger::Receipt r;r.start=q;r.hint=q;r.map=42408000000;r.has_point=true;
  r.cell="21,20,11";r.blocker="unknown";r.point={{.05,0.,.55}};
  const uint64_t raw=42264000000, audit=42292000000;
  std::vector<double> refused{0.,.125,0.}, slower{0.,.0625,0.}, slowest{0.,.03125,0.};
  assert(l.offer(raw,1,3,q,refused));
  assert(!l.candidateDenied(1,raw,audit,"ordinary_tracking_clearance",r,true).raw);
  assert(l.candidateDenied(1,raw,audit,"refused",r).raw==raw);
  assert(!l.offer(42452000000,1,3,q,refused));
  assert(l.beginSlower(1,3,"actual_token",q,.125,.25));
  assert(l.retry().level==1 && l.retry().raw==raw && l.retry().audit==audit);
  assert(l.retry().cap==.0625 && !l.paused && l.relevant(1,3,"actual_token",q));
  assert(l.offer(42460000000,1,3,q,slower,1));
  assert(!l.relevant(1,3,"retired_token",q));
  assert(!l.candidateDenied(1,raw,audit,"late_duplicate",r).raw);
  auto stale=r;stale.has_point=false;
  assert(!l.candidateDenied(1,42460000000,42461000000,"no_spatial_proof",stale,true).raw);
  assert(l.candidateDenied(1,42460000000,42461000000,"tracking_clearance",r,true).raw);
  assert(!l.candidateDenied(1,42460000000,42461000000,"duplicate_tracking_clearance",r,true).raw);
  assert(l.retry().level==2 && l.retry().cap==.03125 && !l.paused);
  assert(l.offer(42470000000,1,3,q,slowest,2));
  assert(l.candidateDenied(1,42470000000,42471000000,"tracking_clearance",r,true).raw);
  assert(l.paused && l.retry().cap==0. && l.pending_reason=="monitor_refused_wait_new_evidence");
  l.started();assert(l.paused);
  assert(!l.measuredChanged(q) && !l.observed({{.05,.05,.55}},r.map+1));
  assert(!l.observed(r.point,r.map) && l.paused);
  assert(l.observed(r.point,r.map+1) && !l.paused && !l.retry().raw);

  assert(l.offer(51,1,3,q,refused));
  assert(l.candidateDenied(1,51,52,"near_zero",r).raw);
  assert(!l.offer(53,1,3,q,refused) && !l.beginSlower(1,3,"actual_token",q,.005,.25));
  assert(l.paused && l.pending_reason=="monitor_refused_wait_new_evidence");
  l.changedOwner(3,"actual_token");assert(l.paused);
  auto moved=q;moved[1]+=.002;
  assert(l.measuredChanged(moved) && !l.paused);
}

int main() {
  boundedSolve();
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
