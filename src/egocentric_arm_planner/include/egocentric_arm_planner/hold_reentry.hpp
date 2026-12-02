#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace egocentric_arm_planner {
inline bool holdReentryEnabled() {
  const char* v=std::getenv("CARE_HOLD_REENTRY");return v && std::string(v)=="true";
}
inline bool taskAttemptTraceEnabled() {
  const char* v=std::getenv("CARE_TASK_ATTEMPT_TRACE");return v && std::string(v)=="true";
}
// Scheduling only: never clears a rejected-candidate ledger, speed cap,
// observation budget, lease, geometry witness or any signing/execution gate.
struct HoldReentry {
  std::uint64_t goal=0,evidence=0,attempt=0;
  double due=-1.,last=-1.;bool was_fresh=false;
  std::string reason;
  void reset() {*this=HoldReentry{};}
  bool tick(double now,std::uint64_t owner,bool held,bool fresh,
            std::uint64_t free_revision,const std::string& why) {
    if(owner!=goal){reset();goal=owner;}
    if(!held){due=-1.;reason.clear();was_fresh=fresh;evidence=free_revision;return false;}
    if(due<0.){due=now+.5;reason=why;was_fresh=fresh;evidence=free_revision;return false;}
    const bool changed=free_revision!=evidence || (fresh && !was_fresh);
    evidence=free_revision;was_fresh=fresh;
    // Clock reset never leaves a timer waiting in the old time domain.
    if(last>=0. && now<last)due=now+.5;
    if(!changed && now+1e-9<due)return false;
    last=now;++attempt;reason=why;
    // The existing timer period is .5sim s; a4s backoff leaves margin below5s.
    due=now+std::min(4.,.5*double(std::uint64_t(1)<<std::min<std::uint64_t>(attempt,3)));
    return true;
  }
};
}
