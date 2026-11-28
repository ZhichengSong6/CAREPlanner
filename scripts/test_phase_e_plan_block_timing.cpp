#include "egocentric_arm_planner/plan_block_timing.hpp"
#include <cassert>
#include <sstream>
#include <vector>
using namespace egocentric_arm_planner;
int main() {
  PlanBlockTiming clock;
  std::vector<PlanBlockInterval> closed;
  std::vector<double> elapsed;
  auto record = [&](const PlanBlockInterval& last, double, double duration) {
    closed.push_back(last); elapsed.push_back(duration);
  };
  clock.transition("replacement_pending",false,3,100.,10.,record);
  clock.transition("replacement_pending",false,3,100.1,10.1,record);
  assert(closed.empty());
  clock.transition("replacement_pending",true,3,99.,11.,record);
  assert(!closed.at(0).requested && elapsed.at(0)==1.);
  clock.transition("state_evidence_retry_pending",true,3,101.,11.5,record);
  clock.transition("state_evidence_retry_pending",true,4,102.,12.,record);
  std::ostringstream current;clock.appendSummary(current,12.125);
  assert(current.str().find("plan_blocked_s_state_evidence_retry_pending=0.625000")!=std::string::npos);
  clock.transition("",false,4,105.,13.,record);
  assert(closed.size()==4 && closed.at(2).epoch==3);
  std::ostringstream total;clock.appendSummary(total,20.);
  assert(total.str().find("plan_blocked_s_replacement_pending=0.500000")!=std::string::npos);
  assert(total.str().find("plan_refused_s_replacement_pending=1.000000")!=std::string::npos);
}
