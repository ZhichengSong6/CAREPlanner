#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace egocentric_arm_planner {

// One state retry ticket can be reserved and then expire before the next
// planner launch. Preserve both causal boundaries, even for the same raw/audit.
struct StateEvidenceDiagnostics {
  enum Phase { TicketReserved, Hold };
  struct Event {
    std::string key, failure, subreason;
    unsigned long long raw=0, audit=0;
    double wall=0.;
    Phase phase=Hold;
  };
  Event reserved;
  std::vector<Event> unpaired;
  const Event& record(Event event, Phase phase, double steady) {
    event.phase=phase;event.wall=steady;
    if (phase==TicketReserved) reserved=event;
    unpaired.push_back(event);
    return unpaired.back();
  }
  static const char* name(Phase phase) {
    return phase==TicketReserved ? "ticket_reserved" : "hold";
  }
};

// The native callbacks interrupt an interval even when two transitions lie
// between consecutive 2 Hz samples. Uses a monotonic clock for all durations.
struct PlannerLivenessDiagnostics {
  double silent_since = -1.;
  double last_receipt = -1.;
  double tracker_received = -1.;
  unsigned long long receipt_count = 0;
  unsigned long long tracker_sample_ns = 0, tracker_execution_ns = 0;
  std::string tracker_state = "unknown", tracker_source = "unknown";
  std::string disposition = "none", disposition_reason = "none";
  std::string terminal_reason = "none";

  void interrupt() { silent_since = -1.; }
  double sample(double now, bool holding, bool outside, bool running, bool queued) {
    if (!holding || !outside || running || queued || terminal_reason != "none") {
      interrupt();
      return 0.;
    }
    if (silent_since < 0. || now < silent_since) silent_since = now;
    return now-silent_since;
  }
};

} // namespace egocentric_arm_planner
