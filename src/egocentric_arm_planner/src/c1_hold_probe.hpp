#pragma once

#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <ros/ros.h>
#include <std_msgs/String.h>

namespace care_hold_accounting {
// The outer stack object survives the planner's original mutex scope. No
// decision callback, parameter or service is reachable from this recorder.
class Snapshot {
 public:
  explicit Snapshot(ros::NodeHandle& node) : node_(node) {}
  bool enabled() const {
    static const bool enabled = [] {
      const char* flag = std::getenv("CARE_HOLD_TIMELINE");
      return flag && std::string(flag) == "true";
    }();
    return enabled;
  }
  std::ostream& stream() {
    if (!row_) row_.reset(new std::ostringstream);
    return *row_;
  }
  ~Snapshot() {
    if (!row_) return;
    const std::string data = row_->str();
    static ros::Publisher publisher = node_.advertise<std_msgs::String>(
        "/care_planner/local_planner/hold_accounting", 100, false);
    std_msgs::String message;
    message.data = data;
    publisher.publish(message);
  }
 private:
  ros::NodeHandle& node_;
  std::unique_ptr<std::ostringstream> row_;
};
}  // namespace care_hold_accounting
