#pragma once
#include <care_velocity_controller/sim_brake_governor.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace care_velocity_controller {
// ROS-independent policy used directly by the controller update and its tests.
// Time is simulation/ROS time. No wall-time or physical deceleration guarantee.
class ExpiringVelocityCore {
 public:
  using Joints = std::array<double, 7>;
  enum Mode : uint8_t { WAITING, TRACKING, BRAKING, LATCHED };
  struct Command {
    Joints velocity{};
    double stamp = 0.;
    uint32_t sequence = 0;
    uint64_t ingress = 0;
    bool valid = false;
    std::uint64_t execution_owner = 0;
    bool monitored_stop = false;
  };
  Joints velocity_limits{{2.,2.,2.,2.,2.5,2.5,2.5}};
  Joints acceleration_limits{{3.,3.,4.,4.,6.,6.,6.}};
  double timeout = .1, max_step = .02, stopped_tolerance = .001;
  care_sim_brake::Governor simulated_brake;
  Mode mode = WAITING;
  bool clock_fault = false;
  Joints output{};
  double command_stamp = 0., fault_stamp = 0., stopped_stamp = 0.;
  uint32_t command_sequence = 0;
  uint64_t rejected = 0, rearm_successes = 0, rearm_rejections = 0;

  void validate() const {
    for (double v : {timeout, max_step, stopped_tolerance})
      if (!std::isfinite(v) || v <= 0.) throw std::invalid_argument("invalid controller timing/tolerance");
    for (size_t j=0; j<7; ++j)
      if (!std::isfinite(velocity_limits[j]) || velocity_limits[j] <= 0. ||
          !std::isfinite(acceleration_limits[j]) || acceleration_limits[j] <= 0.)
        throw std::invalid_argument("invalid joint limits");
  }
  void start(double now) {
    validate();
    mode=WAITING; clock_fault=false; output.fill(0.); latest_=Command(); target_.fill(0.);
    last_time_=floor_=last_stamp_=now;
    command_stamp=fault_stamp=stopped_stamp=0.; command_sequence=0;
    last_ingress_=0; rejected=rearm_successes=rearm_rejections=0;
    simulated_brake.reset(); applied_history_=false; applied_acceleration_.fill(0.);
  }
  void update(double now, double period, const Command& incoming, bool rearm,
              const Joints& measured, const Joints* position=nullptr) {
    const auto previous_output=output;
    bool accepted_motion_input=false;
    const bool bad_clock = !std::isfinite(now) || now < last_time_ ||
                           !std::isfinite(period) || period < 0.;
    const double dt = bad_clock ? 0. : std::max(0., std::min({now-last_time_, period, max_step}));
    if (bad_clock) { clock_fault=true; fault(now); }
    if (std::isfinite(now)) last_time_=now;
    // Expiry is evaluated BEFORE a late replacement is allowed to renew a lease.
    if (mode == TRACKING && now-command_stamp >= timeout) fault(now);
    if (incoming.ingress && incoming.ingress != last_ingress_) {
      last_ingress_=incoming.ingress;
      bool valid = incoming.valid && std::isfinite(incoming.stamp) && incoming.stamp > floor_ &&
                   incoming.stamp > last_stamp_ && incoming.stamp <= now && now-incoming.stamp < timeout;
      for (size_t j=0; j<7; ++j)
        valid = valid && std::isfinite(incoming.velocity[j]) &&
                std::abs(incoming.velocity[j]) <= velocity_limits[j];
      if (valid && !clock_fault) {
        last_stamp_=incoming.stamp; latest_=incoming;
        if (mode == WAITING || mode == TRACKING) { accept(incoming); accepted_motion_input=true; }
      } else { ++rejected; }
    }
    if (rearm) {
      const bool fresh_zero = latest_.valid && latest_.stamp > stopped_stamp &&
                              latest_.stamp <= now && now-latest_.stamp < timeout && zero(latest_.velocity, 1e-12);
      if (mode == LATCHED && !clock_fault && fresh_zero && zero(measured, stopped_tolerance)) {
        // Explicit rearm may only apply zero. Subsequent motion needs a newly
        // generated command after this update, never a buffered pre-rearm command.
        accept(latest_); floor_=now; ++rearm_successes;
      } else { ++rearm_rejections; }
    }
    const bool regular_step=std::isfinite(period) && period>0. && period<=max_step && std::abs(dt-period)<1.e-8;
    if(simulated_brake.enabled && (simulated_brake.owner || simulated_brake.pending_owner) &&
       mode==TRACKING && !regular_step) fault(now);
    for (size_t j=0; j<7; ++j) {
      const double desired = mode == TRACKING ? target_[j] : 0.;
      const double delta = acceleration_limits[j]*dt;
      output[j] += std::max(-delta, std::min(delta, desired-output[j]));
    }
    if (simulated_brake.enabled) {
      care_sim_brake::Sample initial;
      if(position) initial.q=*position;
      initial.v=previous_output;
      initial.a=applied_acceleration_;
      const bool regular=regular_step;
      const auto prior_owner=simulated_brake.owner, failures=simulated_brake.unavailable;
      simulated_brake.command(std::isfinite(now)?std::llround(now*1.e9):0,
          mode==TRACKING && !clock_fault && regular, accepted_motion_input,
          incoming.execution_owner,incoming.monitored_stop,position && applied_history_ && regular,
          initial,measured,stopped_tolerance,output,regular?std::llround(period*1.e9):0,&applied_position_);
      if(prior_owner && simulated_brake.unavailable!=failures) {
        fault(now);
        for(std::size_t j=0;j<output.size();++j) {
          const double delta=acceleration_limits[j]*dt;
          output[j]=previous_output[j]+std::max(-delta,std::min(delta,-previous_output[j]));
        }
      }
      if(regular)
        for(std::size_t j=0;j<output.size();++j) applied_acceleration_[j]=(output[j]-previous_output[j])/period;
      if(position) applied_position_=*position;
      applied_history_=regular && position;
    }
    if (mode == BRAKING && zero(output, 1e-12)) {
      output.fill(0.); mode=LATCHED; stopped_stamp=now;
    }
  }
 private:
  bool applied_history_=false;
  Joints applied_acceleration_{}, applied_position_{};
  double last_time_=0., floor_=0., last_stamp_=0.;
  uint64_t last_ingress_=0;
  Joints target_{};
  Command latest_;
  static bool zero(const Joints& values, double tolerance) {
    for (double v : values) if (!std::isfinite(v) || std::abs(v) > tolerance) return false;
    return true;
  }
  void accept(const Command& c) {
    target_=c.velocity; command_stamp=c.stamp; command_sequence=c.sequence; mode=TRACKING;
  }
  void fault(double now) {
    if (mode != BRAKING && mode != LATCHED) { mode=BRAKING; fault_stamp=now; }
  }
};
}  // namespace care_velocity_controller
