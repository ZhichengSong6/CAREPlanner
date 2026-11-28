#include "egocentric_arm_planner/replacement_commit_budget.hpp"
#include <cassert>
#include <iostream>
using namespace egocentric_arm_planner;

int main() {
  ReplacementCommitBudget budget;
  const std::string line="2/obligation/7", old="care_obs_v1_old", token="care_obs_v1_new";
  ReplacementLeaseIdentity lease{17,4,21,old,line,false};
  assert(budget.remaining(line)==5 && budget.hasGrantCapacity(line));
  budget.noteExhaustion(line,4,{{{0,1,2}},{{1,2,3}}});  // unrelated steering cap, credit balance still full
  assert(!budget.newEvidence(line,5,{{{0,1,2}}},true).eligible && budget.remaining(line)==5);
  assert(!budget.applied(lease,old,2));
  auto owner=lease; owner.owner=true; assert(!budget.applied(owner,token,2));
  assert(budget.applied(lease,token,2));
  assert(!budget.published(2,101,4,token,token,token,line));  // solve started before application
  assert(!budget.published(3,101,5,token,token,token,line));
  assert(!budget.published(3,101,4,old,token,token,line));
  assert(!budget.published(3,101,4,token,old,token,line));
  assert(!budget.published(3,101,4,token,token,old,line));
  assert(!budget.published(3,101,4,token,token,token,"foreign"));
  assert(budget.published(3,101,4,token,token,token,line));
  assert(budget.published(4,102,4,token,token,token,line));
  assert(!budget.certified(101,201,301)); assert(!budget.executedMessage(302)); // crossed identities
  assert(!budget.certified(102,202,301)); // a different raw cannot claim the signed execution
  assert(!budget.certified(111,222,302));
  assert(budget.remaining(line)==5);
  auto debit=budget.executedMessage(301);
  assert(debit && debit.source.lease.id==17 && debit.source.raw==101 && debit.audit==201 && debit.execution==301);
  assert(debit.remaining==4 && budget.lastSigned(line)==301);
  assert(!budget.certified(102,201,301) && !budget.executedMessage(301));
  assert(!budget.published(5,103,4,token,token,token,line));

  lease.id++; const std::string next="care_obs_v1_other";
  assert(budget.applied(lease,next,6)); assert(budget.published(7,104,4,next,next,next,line));
  budget.tokenChanged(old,4);
  assert(!budget.published(8,105,4,next,next,next,line));
  assert(!budget.executedMessage(304));
  assert(budget.certified(104,204,304));  // actual execution seen before its audit, raw bound before token changed
  assert(budget.remaining(line)==3);
  for (unsigned i=0;i<2;++i) {
    ++lease.id; assert(budget.applied(lease,next,9));
    assert(budget.published(10,110+i,4,next,next,next,line));
    assert(!budget.certified(110+i,210+i,310+i));
    assert(budget.executedMessage(310+i));
  }
  assert(budget.remaining(line)==1);
  ++lease.id; assert(budget.applied(lease,next,12)); assert(budget.published(13,120,4,next,next,next,line));
  assert(!budget.hasGrantCapacity(line) && budget.remaining(line)==1);
  budget.rejected(120); assert(budget.hasGrantCapacity(line) && budget.remaining(line)==1);
  assert(!budget.certified(120,220,320) && !budget.executedMessage(320));
  for (const auto* reason: {"contract_error","generation_expired","stale_measured_state","observation_already_seen"}) {
    (void) reason; budget.invalid(line,15.); assert(budget.cooling(line,15.499) && !budget.cooling(line,15.5));
    assert(!budget.cooling("foreign",15.2) && budget.remaining(line)==1);
  }
  assert(budget.published(14,121,4,next,next,next,line)); assert(!budget.executedMessage(321));
  assert(budget.certified(121,221,321)); assert(budget.remaining(line)==0 && !budget.hasGrantCapacity(line));
  assert(budget.remaining("foreign")==5);
  ReplacementCommitBudget::Points all{{{0,1,2}},{{1,2,3}}}, less{{{0,1,2}}}, unrelated{{{9,9,9}}};
  budget.noteExhaustion(line,4,all);
  assert(!budget.newEvidence(line,4,all,true).eligible && !budget.newEvidence(line,4,unrelated,true).eligible);
  assert(!budget.newEvidence(line,4,{},true).eligible);  // disentangle obligation clear from measured evidence
  auto copied=budget;
  auto e=copied.newEvidence(line,4,less,false);
  assert(e.eligible && !e.credited && copied.remaining(line)==0);
  assert(!copied.newEvidence(line,5,less,false).eligible);
  e=budget.newEvidence(line,5,all,true);
  assert(e.credited && e.reason=="mode_epoch_changed" && budget.remaining(line)==1);
  assert(!budget.newEvidence(line,6,less,true).eligible);
  ReplacementContinuationWake wake;
  ReplacementContinuationWake::Snapshot sample{3,1,500,line,token,all,0};
  wake.arm(sample); assert(!wake.consume(sample));
  auto stale=sample; stale.reference=0; assert(!wake.consume(stale));
  auto changed=sample; changed.reference=501;
  assert(wake.consume(changed) && !wake.consume(changed));
  wake.arm(changed); changed.points=less; assert(wake.consume(changed));
  wake.arm(changed); changed.seen_fraction=250000; assert(wake.consume(changed));
  wake.arm(changed); changed.epoch++; assert(wake.consume(changed));
  std::cout << "commit identity, grant capacity, independent rejected outcomes, one evidence credit PASS\n";
}
