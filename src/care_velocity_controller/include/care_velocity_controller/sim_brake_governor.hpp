#pragma once

#include <care_velocity_controller/sim_hard_brake.hpp>

namespace care_sim_brake {

class Governor {
 public:
  bool enabled=false;
  double fraction=.5;
  Joints lower{},upper{},acceleration{},speed{};
  std::uint64_t owner=0, active_motion=0, attempted=0, opened=0, unavailable=0;
  std::int64_t start_ns=0, applied_ns=0, pending_ns=0;
  std::uint64_t pending_owner=0;
  Reference reference;
  void reset() {
    owner=active_motion=attempted=opened=unavailable=0; start_ns=0;
    pending_owner=0; pending_ns=0; reference.count=0;
  }
  // Every call here is made after the controller's ordinary freshness, fault,
  // stamped-ingress and speed checks. Only signed tracker stops can enter.
  bool command(std::int64_t now, bool healthy, bool new_command,
               std::uint64_t command_owner, bool stop, bool history,
               const Sample& actual, const Joints& measured_velocity,
               double stop_tolerance, Joints& output, std::int64_t step_ns=0,
               const Joints* previous_q=nullptr) {
    if (!enabled) return false;
    if (!healthy) {
      owner=0; pending_owner=0; active_motion=0; reference.count=0;
      return false;
    }
    if (new_command && command_owner && !stop) {
      bool rested = owner && now >= start_ns+reference.knots[reference.count-1].offset_ns;
      for (double v:measured_velocity) rested=rested && std::isfinite(v) && std::abs(v)<=stop_tolerance;
      if (!owner || (command_owner>owner && rested)) {
        if (command_owner>active_motion && command_owner>attempted) {
          owner=pending_owner=0; active_motion=command_owner; reference.count=0;
        }
      }
    }
    if (!owner && new_command && stop && command_owner && command_owner==active_motion &&
        command_owner>attempted) {
      attempted=pending_owner=command_owner;
      pending_ns=now;
    }
    if (pending_owner) {
      if(now-pending_ns>50000000 || now<pending_ns) {
        ++unavailable; pending_owner=0;
      } else if(history) {
        Sample left=actual;
        if(previous_q) left.q=*previous_q;
        if(reference.make(left,acceleration,fraction,speed,lower,upper)) {
          owner=pending_owner; pending_owner=0; applied_ns=now;
          start_ns=now-step_ns; ++opened;
        }
      }
    }
    if (!owner) return false;
    const auto sample=reference.at(now-start_ns);
    const auto& last=reference.knots[reference.count-1].state;
    for(std::size_t j=0;j<7;++j) {
      const double endpoint=actual.q[j]+last.q[j]-sample.q[j];
      if(!std::isfinite(endpoint) || actual.q[j]<lower[j] || actual.q[j]>upper[j] ||
         endpoint<lower[j] || endpoint>upper[j]) {
        owner=0; reference.count=0; ++unavailable;
        return false;
      }
    }
    output=sample.v;
    return true;
  }
};

}  // namespace care_sim_brake
