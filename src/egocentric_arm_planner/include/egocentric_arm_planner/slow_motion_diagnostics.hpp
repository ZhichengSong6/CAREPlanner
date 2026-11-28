#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <ostream>

namespace egocentric_arm_planner {

// A tight primal row can be redundant. Keep a second count for rows with a
// positive multiplier on the same side of the ORIGINAL QP inequality.
struct SlowConstraintStats {
  int sides = 0, tight = 0, dual_active = 0;
  double minimum = std::numeric_limits<double>::infinity();
  double peak_multiplier = 0.;
  void add(double margin, double multiplier, double tolerance, bool identifiable = true) {
    if (!std::isfinite(margin)) return;
    ++sides;
    minimum = std::min(minimum, margin);
    if (margin > tolerance) return;
    ++tight;
    if (identifiable && std::isfinite(multiplier) && multiplier > 1e-6) {
      ++dual_active;
      peak_multiplier = std::max(peak_multiplier, multiplier);
    }
  }
  void write(std::ostream& out, const char* name) const {
    out << " " << name << "_sides=" << sides << " " << name << "_tight=" << tight
        << " " << name << "_dual_active=" << dual_active << " " << name << "_min_gap="
        << (sides ? minimum : std::numeric_limits<double>::quiet_NaN())
        << " " << name << "_max_tight_dual=" << peak_multiplier;
  }
};
} // namespace egocentric_arm_planner
