#pragma once
#include <ros/time.h>
#include <cstdlib>
#include <cstring>

namespace care_confidence_map {
namespace behavior_clock {
inline bool simulationEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("CARE_SIM_CLOCK_DEADLINES");
    return value && std::strcmp(value, "true") == 0;
  }();
  return enabled;
}

inline ros::Time now() {
  if (simulationEnabled()) return ros::Time::now();
  const ros::WallTime wall = ros::WallTime::now();
  return ros::Time(wall.sec, wall.nsec);
}
}  // namespace behavior_clock
}  // namespace care_confidence_map
