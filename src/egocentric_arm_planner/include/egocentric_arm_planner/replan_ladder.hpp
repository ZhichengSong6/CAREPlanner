#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace egocentric_arm_planner {

// Single task owner. A retry changes a solver constraint or requests a real
// observation. Reversible exhaustion never supplies a safety certificate.
struct ReplanLadder {
  using Id=std::uint64_t;
  enum Stage { Idle, LowerSpeed, ShortHorizon, Observation, Exhausted };
  Stage stage=Idle;
  Id goal=0,revision=0,cycle=0,plan=0,origin_raw=0,origin_audit=0;
  double peak=0.,since=0.,unserved=-1.,forced=-1.;
  bool named=false;

  static const char* name(Stage s) {
    switch(s) {
      case Idle:return "task_planning";
      case LowerSpeed:return "replan_lower_speed";
      case ShortHorizon:return "replan_short_horizon";
      case Observation:return "replan_observation_candidate";
      case Exhausted:return "replan_exhausted";
    }
    return "invalid";
  }
  bool solver() const {return stage==LowerSpeed || stage==ShortHorizon || stage==Observation;}
  void bind(Id next) {
    if (goal==next) return;
    const auto old=revision;*this=ReplanLadder{};goal=next;revision=old+1;
  }
  void set(Stage next,double now) {
    stage=next;since=now;plan=0;++revision;
    if (next==LowerSpeed) ++cycle;
  }
  // An overlapped failure from an older plan cannot consume a newer trial.
  bool refusal(Id owner,double now,Id raw,Id audit,double observed_peak) {
    if (!goal || stage==Exhausted || (stage!=Idle && (!owner || owner!=plan))) return false;
    if (stage==Idle) {
      origin_raw=raw;origin_audit=audit;peak=std::max(0.,observed_peak);
    }
    set(static_cast<Stage>(int(stage)+1),now);return true;
  }
  void served() {
    set(Idle,0.);unserved=forced=-1.;named=false;origin_raw=origin_audit=0;
  }
  // 1 s names an actual idle receiver, 3 s must change its input/owner.
  // An already executing certified segment ends the unserved period.
  enum Tick { None, Name, Escalate, Restart };
  Tick tick(double now,bool ready_without_execution,bool watchdog) {
    if (!ready_without_execution) {unserved=forced=-1.;named=false;return None;}
    if (unserved<0. || now<unserved) {unserved=now;forced=now;named=false;}
    if (stage==Exhausted && now-since>=1.) {set(LowerSpeed,now);return Restart;}
    if (watchdog && stage!=Exhausted && now-forced>=3.) {
      forced=now;
      set(stage==Idle?LowerSpeed:static_cast<Stage>(int(stage)+1),now);return Escalate;
    }
    if (watchdog && !named && now-unserved>=1.) {named=true;return Name;}
    return None;
  }
  double speedCap(double native_min) const {
    // Without a predecessor (watchdog), use half the configured smallest bound.
    return .5*(peak>0.?std::min(peak,native_min):native_min);
  }
};
}  // namespace egocentric_arm_planner
