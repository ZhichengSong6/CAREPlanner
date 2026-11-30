#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>

namespace care_confidence_map {

struct GazeboRayIntrinsics {
  std::size_t width = 0, height = 0;
  double focal = 0.;

  static GazeboRayIntrinsics fromHorizontalFov(
      std::size_t width, std::size_t height, double horizontal_fov) {
    return {width, height, double(width) / (2. * std::tan(horizontal_fov / 2.))};
  }

  double x(std::size_t u) const { return (double(u) - (width - 1.) / 2.) / focal; }
  double y(std::size_t v) const { return (double(v) - (height - 1.) / 2.) / focal; }

  // Squared tangent of the angle between (x,y,1) and the measured point.
  double angularErrorSquared(std::size_t u, std::size_t v,
                            double px, double py, double pz) const {
    double a = x(u), b = y(v), dot = a * px + b * py + pz;
    if (dot <= 0.) return INFINITY;
    double c = b * pz - py, d = px - a * pz, e = a * py - b * px;
    return (c*c + d*d + e*e) / (dot * dot);
  }
};

class IntrinsicsCheck {
 public:
  static constexpr double maximum_error_deg = .01;
  bool observe(double maximum_error_deg_in_frame) {
    window_.push_back(maximum_error_deg_in_frame);
    if (window_.size() > 15) window_.pop_front();
    failed_ = failed_ || maximum_error_deg_in_frame > maximum_error_deg;
    return !failed_;
  }
  bool ready() const { return !failed_ && !window_.empty(); }
  bool failed() const { return failed_; }
  double windowMax() const {
    return window_.empty() ? 0. : *std::max_element(window_.begin(), window_.end());
  }

 private:
  std::deque<double> window_;
  bool failed_ = false;
};
}  // namespace care_confidence_map
