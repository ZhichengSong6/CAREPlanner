#include "egocentric_arm_planner/replacement_contract_state.hpp"
#include "egocentric_arm_planner/safe_frontier_recovery.hpp"
#include <cassert>
#include <iostream>

using namespace egocentric_arm_planner;

int main() {
  ReplacementLeaseIdentity lease{3, 7, 22, "care_obs_v1_old", "g/o", false};
  assert(lease.matches(3,7,22,"care_obs_v1_old"));
  assert(!lease.matches(2,7,22,"care_obs_v1_old"));
  assert(!lease.matches(3,8,22,"care_obs_v1_old"));
  assert(!lease.matches(3,7,23,"care_obs_v1_old"));
  assert(!lease.matches(3,7,22,"care_obs_v1_new"));
  lease.owner=true; assert(!lease.matches(3,7,22,"care_obs_v1_old"));

  ReplacementContractState policy;
  for (unsigned i=1;i<=3;++i) {
    assert(policy.fail("g/o",i)==i && policy.terminal.empty());
    assert(policy.cooling("g/o",i+.499) && !policy.cooling("g/o",i+.5));
    assert(!policy.cooling("g/other",i));
  }
  auto same_lineage=policy;
  assert(same_lineage.fail("g/o",4)==4 && same_lineage.task_count==4 &&
         same_lineage.terminal=="task_terminal_software_fault");
  assert(policy.fail("g/other",4)==1 && policy.task_count==4 &&
         policy.terminal=="task_terminal_software_fault");
  ReplacementContractState distinct;
  for (unsigned i=1;i<=4;++i) {
    assert(distinct.fail("g/"+std::to_string(i),i)==1);
    assert(distinct.task_count==i);
    assert((distinct.terminal.empty())==(i<=3));
  }
  distinct=ReplacementContractState(); // only a genuinely new goal starts another task
  assert(distinct.fail("new/o",1)==1 && distinct.task_count==1 && distinct.terminal.empty());

  SafeFrontierRecovery b;
  b.select("q",1); auto first=b.replacementCharge();
  assert(b.reserveReplacementAfterVbc(false)); b.sealReplacementCharge(first);
  b.cancelContractReservation(first);
  assert(b.attempts==0 && !b.active && b.unapplied_replacements==0);
  b.advance(); auto previous=b.replacementCharge(); assert(b.reserveReplacement());
  b.sealReplacementCharge(previous);
  b.segments=2; b.advance(); b.segments=3;
  b.cancelContractReservation(previous); b.cancelContractReservation(previous);
  assert(b.attempts==2 && b.active && b.segments==3 && b.unapplied_replacements==0);
  auto saved=b.replacementCharge(); assert(b.reserveReplacement()); b.sealReplacementCharge(saved);
  b.select("other",1); b.advance(); b.cancelContractReservation(saved);
  assert(b.attempts==1); b.select("q",1); assert(b.attempts==2 && b.segments==3);
  while (b.attempts<5) b.advance();
  auto final=b.replacementCharge(); assert(b.reserveReplacement()); b.sealReplacementCharge(final);
  assert(b.final_stage_replacement_used);
  b.cancelContractReservation(final); assert(b.attempts==5 && !b.final_stage_replacement_used);
  std::cout << "contract identity, per-lineage retry and independent refunds PASS\n";
}
