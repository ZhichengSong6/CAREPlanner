#pragma once

#include <ros/time.h>
#include <cstdlib>
#include <cstring>

namespace egocentric_arm_planner {
namespace task_deadlines {

inline bool simulationEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("CARE_SIM_CLOCK_DEADLINES");
    return value && std::strcmp(value, "true") == 0;
  }();
  return enabled;
}

// Absolute lease clocks are comparable across processes on the same host.
inline ros::Time now() {
  if (simulationEnabled()) return ros::Time::now();
  const auto wall = ros::WallTime::now();
  return ros::Time(wall.sec, wall.nsec);
}

// A local elapsed interval uses a steady host clock in the legacy mode.
inline double elapsedClock() {
  return simulationEnabled() ? ros::Time::now().toSec() : ros::SteadyTime::now().toSec();
}

}  // namespace task_deadlines
}  // namespace egocentric_arm_planner
