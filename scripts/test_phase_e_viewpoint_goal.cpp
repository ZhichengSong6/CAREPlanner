#include <egocentric_arm_planner/viewpoint_goal.hpp>
#include <egocentric_arm_planner/replacement_commit_budget.hpp>
#include <cassert>
int main() {
  using namespace egocentric_arm_planner;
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
