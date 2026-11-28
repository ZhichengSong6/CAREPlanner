#pragma once
#include <Eigen/Core>
#include <string>

namespace egocentric_arm_planner {
struct ViewpointGoal {
  uint64_t id=0,epoch=0;
  bool waiting_normal=false,reached=false;
  std::string token;
  Eigen::VectorXd q;
  double start=0.,last_progress=0.,best=0.;
  void startAt(double now,double distance) { start=last_progress=now;best=distance; }
  std::string update(double now,double distance,bool token_current) {
    if(!token_current) return "token_invalid";
    if(now-start>=8.) return "timeout";
    if(distance<best-.0001) { best=distance; last_progress=now; }
    if(now-last_progress>=2.) return "no_progress";
    return {};
  }
};
} // namespace egocentric_arm_planner
