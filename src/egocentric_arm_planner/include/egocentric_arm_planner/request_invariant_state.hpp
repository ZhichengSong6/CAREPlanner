#pragma once

#include <cstdlib>
#include <sstream>
#include <string>
#include <ros/ros.h>
#include <std_msgs/String.h>

namespace egocentric_arm_planner {
// Operational request latches are sampled under the existing tracker callback
// lock and published after its release. This input is independent of C1 recording.
class RequestInvariantState {
 public:
  explicit RequestInvariantState(ros::NodeHandle& node) : node_(node) {}
  void sample(bool running, bool requested, unsigned long long plan, unsigned long long epoch) {
    static const bool enabled = [] {
      const char* flag = std::getenv("CARE_REQUEST_INVARIANT");
      return flag && std::string(flag) == "true";
    }();
    if (!enabled) return;
    stamp_ = ros::Time::now().toNSec();
    running_ = running;
    requested_ = requested;
    plan_ = plan;
    epoch_ = epoch;
  }
  ~RequestInvariantState() {
    if (!stamp_) return;
    static ros::Publisher out = node_.advertise<std_msgs::String>(
        "/care_planner/local_planner/request_invariant_state", 100, false);
    std::ostringstream row;
    row << "ros_ns=" << stamp_ << " running=" << running_ << " requested=" << requested_
        << " plan=" << plan_ << " epoch=" << epoch_;
    std_msgs::String message;
    message.data = row.str();
    out.publish(message);
  }
 private:
  ros::NodeHandle& node_;
  unsigned long long stamp_=0, plan_=0, epoch_=0;
  bool running_=false, requested_=false;
};
}
