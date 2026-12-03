#pragma once
#include <algorithm>
#include <cmath>
namespace egocentric_arm_planner {
// Only the local numerical trust box is expanded. The separately supplied
// physical/algorithmic cap remains an intersection, including terminal zero.
inline bool includeNumericalBrake(double brake,double cap_lower,double cap_upper,
                                  double& lower,double& upper) {
  if(!std::isfinite(brake) || !std::isfinite(cap_lower) || !std::isfinite(cap_upper) ||
     cap_lower>cap_upper || brake<cap_lower || brake>cap_upper)return false;
  const double lo=std::max(cap_lower,std::min(lower,brake));
  const double hi=std::min(cap_upper,std::max(upper,brake));
  const bool changed=lo!=lower || hi!=upper;lower=lo;upper=hi;return changed;
}
}
