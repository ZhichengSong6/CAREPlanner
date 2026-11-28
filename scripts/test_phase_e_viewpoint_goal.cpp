#include <egocentric_arm_planner/viewpoint_goal.hpp>
#include <egocentric_arm_planner/replacement_commit_budget.hpp>
#include <cassert>
int main() {
  using namespace egocentric_arm_planner;
  ViewpointFrontiers sources;
  ViewpointFrontiers::Cell target={{21,20,14}},other={{21,19,15}};
  sources.record(60,{target},true);sources.record(60,{other},false);
  assert(sources.contains(60,target) && sources.contains(60,other));
  assert(!sources.contains(59,target) && ViewpointFrontiers::token(3,60,777)=="care_viewpoint_v1_3_60_777");
  for(unsigned i=61;i<=68;++i)sources.record(i,{},true);
  assert(!sources.contains(60,target));
  ViewpointGoal goal;
  goal.startAt(10.,2.);
  assert(goal.update(11.,2.,true).empty());
  assert(goal.update(12.,2.,true)=="no_progress");
  goal.startAt(10.,2.);
  for(int i=1;i<8;++i) assert(goal.update(10.+i,2.-.1*i,true).empty());
  assert(goal.update(18.,1.,true)=="timeout");
  goal.startAt(10.,1.);
  assert(goal.update(10.,1.,false)=="token_invalid");
  ReplacementCommitBudget ledger;
  assert(ledger.beginViewpoint("live",11));
  assert(!ledger.beginViewpoint("live",11));
  assert(ledger.remaining("live")==4);
  for(unsigned i=12;i<16;++i) assert(ledger.beginViewpoint("live",i));
  assert(!ledger.beginViewpoint("live",16));
}
