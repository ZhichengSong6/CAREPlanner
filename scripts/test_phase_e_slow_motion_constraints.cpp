#include "egocentric_arm_planner/slow_motion_diagnostics.hpp"
#include <cassert>
#include <sstream>

int main() {
  egocentric_arm_planner::SlowConstraintStats rows;
  rows.add(.2,40.,1e-5);         // The multiplier is irrelevant far from the bound.
  rows.add(.000003,0.,1e-5);     // Tight but not supported by a multiplier.
  rows.add(0.,40.,1e-5,false);   // Fixed start or tighter overlapping box.
  rows.add(-2e-8,.01,1e-5);
  rows.add(std::numeric_limits<double>::quiet_NaN(),1.,1e-5);
  assert(rows.sides==4 && rows.tight==3 && rows.dual_active==1);
  assert(rows.minimum==-2e-8 && rows.peak_multiplier==.01);
  std::ostringstream output;
  egocentric_arm_planner::SlowConstraintStats empty;
  empty.write(output,"vbc");
  assert(output.str().find("vbc_min_gap=nan")!=std::string::npos);
}
