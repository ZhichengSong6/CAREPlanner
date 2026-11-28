#include "egocentric_arm_planner/planner_liveness_diagnostics.hpp"
#include "egocentric_arm_planner/safe_frontier_recovery.hpp"
#include <cassert>
#include <vector>

int main() {
  egocentric_arm_planner::PlannerLivenessDiagnostics d;
  assert(d.sample(1.,true,true,false,false)==0.);
  assert(d.sample(3.,true,true,false,false)==2.);
  assert(d.sample(3.5,true,true,false,false)>2.);
  d.interrupt();
  assert(d.sample(4.,true,true,false,false)==0.);
  assert(d.sample(7.,true,true,true,false)==0.);
  assert(d.sample(8.,true,true,false,true)==0.);
  assert(d.sample(9.,false,true,false,false)==0.);
  assert(d.sample(10.,true,false,false,false)==0.);
  d.terminal_reason="task_terminal_blocked_unobservable";
  assert(d.sample(15.,true,true,false,false)==0.);

  using Evidence = egocentric_arm_planner::StateEvidenceDiagnostics;
  Evidence evidence;
  Evidence::Event first{"3:obligation:1","state_evidence","snapshot_stale",100,101};
  evidence.record(first,Evidence::TicketReserved,10.);
  Evidence::Event unrelated{"3:obligation:2","state_evidence","measured_state_stale",104,105};
  evidence.record(unrelated,Evidence::Hold,10.2);
  evidence.record(evidence.reserved,Evidence::Hold,10.5);
  assert(evidence.unpaired.size()==3 && evidence.unpaired.front().raw==100 && evidence.unpaired.back().raw==100);
  assert(evidence.unpaired.front().phase==Evidence::TicketReserved && evidence.unpaired.back().phase==Evidence::Hold);
  assert(evidence.unpaired.front().wall==10. && evidence.unpaired.back().wall==10.5);
  assert(evidence.unpaired[1].key==unrelated.key && evidence.reserved.key==first.key);
  assert(std::string(Evidence::name(evidence.reserved.phase))=="ticket_reserved");
  assert(std::string(Evidence::name(evidence.unpaired.back().phase))=="hold");

  egocentric_arm_planner::SafeFrontierRecovery b;
  std::vector<int> starts,ends;
  b.budget_observer=[&](const char*,int before,int,bool) {starts.push_back(before);ends.push_back(b.attempts);};
  b.select("owner",2);
  auto ticket=b.replacementCharge();
  assert(b.reserveReplacementAfterVbc(false));
  b.sealReplacementCharge(ticket);
  assert((starts==std::vector<int>{0,1}) && (ends==std::vector<int>{1,2}));
  assert(b.refundUnappliedReplacement(ticket));
  assert(starts.back()==2 && ends.back()==1);
}
