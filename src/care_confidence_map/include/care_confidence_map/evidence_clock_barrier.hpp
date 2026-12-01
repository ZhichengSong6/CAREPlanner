#pragma once
#include <cstdint>
namespace care_confidence_map {
// The wall budget bounds CPU/transport waiting. Robot freshness is still
// checked afterwards using exactly the original ROS thresholds.
template<class Ros,class Wall,class Sleep>
std::uint64_t orderedEvidenceClock(std::uint64_t source, Ros ros, Wall wall, Sleep sleep) {
  auto now=ros();const double begin=wall();
  while(now<source && wall()-begin<.020) {
    sleep();const auto next=ros();
    if(next<now)return next;
    now=next;
  }
  return now;
}
}
