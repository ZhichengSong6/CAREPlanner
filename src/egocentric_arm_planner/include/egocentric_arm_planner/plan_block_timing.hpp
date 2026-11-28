#pragma once
#include <algorithm>
#include <iomanip>
#include <map>
#include <ostream>
#include <string>

namespace egocentric_arm_planner {

struct PlanBlockInterval {
  std::string reason;
  bool requested = false;
  unsigned long long epoch = 0;
  double wall_start = 0.;
  double steady_start = 0.;
};

// The caller owns the planner mutex. Steady time measures duration, UTC correlates ROS logs.
class PlanBlockTiming {
 public:
  const PlanBlockInterval& current() const { return current_; }

  template<typename OnClose>
  void transition(const std::string& reason, bool requested, unsigned long long epoch,
                  double wall, double steady, OnClose close) {
    if (current_.reason == reason && (reason.empty() ||
        (current_.requested == requested && current_.epoch == epoch))) return;
    if (!current_.reason.empty()) {
      const double duration = std::max(0., steady - current_.steady_start);
      totals_[{current_.requested, current_.reason}] += duration;
      close(current_, wall, duration);
    }
    current_.reason = reason;
    current_.requested = requested;
    current_.epoch = epoch;
    current_.wall_start = wall;
    current_.steady_start = steady;
  }

  void appendSummary(std::ostream& out, double steady) const {
    auto totals = totals_;
    if (!current_.reason.empty())
      totals[{current_.requested,current_.reason}] += std::max(0.,steady-current_.steady_start);
    out << " plan_block_reason=" << (current_.reason.empty() ? "none" : current_.reason)
        << " plan_block_requested=" << current_.requested;
    for (const auto& row : totals)
      out << (row.first.first ? " plan_blocked_s_" : " plan_refused_s_")
          << row.first.second << "=" << std::fixed << std::setprecision(6) << row.second;
  }

 private:
  PlanBlockInterval current_;
  std::map<std::pair<bool,std::string>,double> totals_;
};

}  // namespace egocentric_arm_planner
