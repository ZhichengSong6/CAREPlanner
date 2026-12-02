#include <egocentric_arm_planner/hold_reentry.hpp>
#include <cassert>
#include <vector>
using egocentric_arm_planner::HoldReentry;
int main() {
  HoldReentry h;std::vector<double> attempts;
  for(int i=0;i<=120;++i)if(h.tick(i*.5,1,true,true,0,"task_terminal_replan_exhausted"))attempts.push_back(i*.5);
  assert(!attempts.empty() && attempts.front()<=1.);
  for(unsigned i=1;i<attempts.size();++i)assert(attempts[i]-attempts[i-1]<=5.);
  assert(60.-attempts.back()<=5.);
  // Freshness restoration and new FREE evidence wake before a later backoff.
  h.tick(60.1,1,true,false,0,"stale_state");
  assert(h.tick(60.2,1,true,true,0,"fresh_state"));
  assert(h.tick(60.3,1,true,true,1,"new_free"));
  h.tick(61.,1,false,true,1,"executing");
  assert(!h.tick(61.1,1,true,true,1,"hold"));
  assert(h.tick(61.6,1,true,true,1,"hold"));
  assert(!h.tick(62.,2,true,true,1,"new_goal"));
  return 0;
}
