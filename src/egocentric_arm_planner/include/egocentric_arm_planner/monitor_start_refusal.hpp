#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace egocentric_arm_planner {

// Planner accounting only. The joint-space path is the full offered raw
// trajectory, without its wall-dependent header. The selector owns signing.
class MonitorStartRefusal {
 public:
  using Id=std::uint64_t;
  using Q=std::array<double,7>;
  using Point=std::array<double,3>;
  struct Receipt {
    Id execution=0, measured=0, map=0;
    Q start{}, hint{};
    std::string blocker,cell;
    bool has_point=false;
    Point point{};
  };
  struct Candidate {
    Id raw=0,goal=0,epoch=0,audit=0,execution=0;
    Q start{};
    std::vector<double> shape;
    std::string signed_shape;
    unsigned retry_level=0;
    Id retry_source=0;
    bool finished=false;
  };
  struct Retry {
    Id raw=0,audit=0,goal=0,epoch=0;
    std::string token,cell;
    Q start{};
    unsigned level=0;
    double initial_peak=0.,cap=0.,prefix=0.;
  };
  struct Action {
    const char* state="ignored";
    Id raw=0,audit=0,execution=0;
    unsigned failures=0;
  };
  bool paused=false;
  unsigned consecutive=0;
  std::string pending_reason;

  static bool sameStart(const Q& a,const Q& b) {
    for(unsigned j=0;j<a.size();++j)if(std::abs(a[j]-b[j])>=1e-3)return false;
    return true;
  }

  void bind(Id goal) {
    if(goal==goal_)return;
    *this=MonitorStartRefusal();goal_=goal;
  }
  bool offer(Id raw,Id goal,Id epoch,const Q& start,const std::vector<double>& shape,unsigned trial=0,bool permit_shape_cache=true) {
    bind(goal);
    if(!raw || shape.empty() || candidates_.count(raw))return false;
    duplicate_raw_=duplicate_audit_=0;duplicate_cell_.clear();
    for(auto i=denied_.rbegin();i!=denied_.rend();++i) {
      // Future admission/monitor inputs are not known here. R19 never reuses
      // a negative shape result across that unknown context: run all audits.
      if(!permit_shape_cache)break;
      const auto& f=*i;
      if(sameStart(start,f.start) && shape.size()==f.shape.size() &&
          std::equal(shape.begin(),shape.end(),f.shape.begin(),[](double a,double b){return std::abs(a-b)<=1e-9;})) {
        if(!paused || pending_reason!="start_refused_hold") {
          paused=true;pending_reason="rejected_candidate_duplicate";
          if(f.receipt.has_point) {duplicate_raw_=f.raw;duplicate_audit_=f.audit;duplicate_cell_=f.receipt.cell;}
        }
        return false;
      }
    }
    if(candidates_.size()>=256) {
      const auto& e=candidates_.begin()->second;
      if(e.execution)executions_.erase(e.execution);
      candidates_.erase(candidates_.begin());
    }
    Candidate c;c.raw=raw;c.goal=goal;c.epoch=epoch;c.start=start;c.shape=shape;c.retry_level=trial;
    if(trial)c.retry_source=retry_.raw;
    candidates_.emplace(raw,std::move(c));return true;
  }
  Action candidateDenied(Id goal,Id raw,Id audit,const std::string& signature,const Receipt& r,bool limited_trial_only=false) {
    auto i=candidates_.find(raw);
    if(!audit || i==candidates_.end() || i->second.goal!=goal || i->second.finished || i->second.execution)return {};
    auto& c=i->second;
    const bool active_trial=c.retry_level && c.retry_source==retry_.raw &&
        c.epoch==retry_.epoch && c.retry_level==retry_.level && retry_.cap>0. && !paused;
    if(limited_trial_only && (!active_trial || !r.has_point || !r.map || r.cell.empty()))return {};
    c.audit=audit;c.signed_shape=signature;c.finished=true;
    remember(c,r);
    if(active_trial) {
      advance();
      return {paused ? "monitor_refused_wait_new_evidence" : "monitor_refused_lower_speed",raw,audit,0,consecutive};
    }
    if(!paused || (!retry_.raw && pending_reason!="start_refused_hold"))pending_reason="monitor_infeasible";
    return {"monitor_infeasible",raw,audit,0,consecutive};
  }
  Action signedCandidate(Id goal,Id raw,Id audit,Id execution,const std::string& signature) {
    auto i=candidates_.find(raw);
    if(!execution || !audit || i==candidates_.end() || i->second.goal!=goal || i->second.finished)return {};
    auto& c=i->second;
    if(c.execution || executions_.count(execution))return {};
    c.audit=audit;c.execution=execution;c.signed_shape=signature;executions_[execution]=raw;
    const auto early=before_signature_.find(execution);
    if(early==before_signature_.end())return {};
    auto r=early->second;before_signature_.erase(early);return executionDenied(goal,r);
  }
  Action executionDenied(Id goal,const Receipt& r) {
    if(!r.execution || !r.measured || r.execution<=last_moved_)return {};
    const auto owner=executions_.find(r.execution);
    if(owner==executions_.end()) {
      if(before_signature_.size()>=64)before_signature_.erase(before_signature_.begin());
      before_signature_.emplace(r.execution,r);return {};
    }
    auto& c=candidates_.at(owner->second);
    if(c.finished || c.goal!=goal || c.execution!=r.execution)return {};
    c.finished=true;remember(c,r);
    if(!consecutive || !sameStart(r.start,refused_start_))consecutive=0;
    refused_start_=r.start;++consecutive;
    paused=consecutive>=2;
    pending_reason=paused?"start_refused_hold":"execution_start_refused";
    return {paused?"start_refused_hold":"execution_start_refused",c.raw,c.audit,c.execution,consecutive};
  }
  const Retry& retry() const {return retry_;}
  bool relevant(Id goal,Id epoch,const std::string& token,const Q& q) const {
    return retry_.raw && retry_.goal==goal && retry_.epoch==epoch && retry_.token==token && sameStart(q,retry_.start);
  }
  bool beginSlower(Id goal,Id epoch,const std::string& token,const Q& start,double peak,double prefix) {
    if(pending_reason!="rejected_candidate_duplicate" || !duplicate_raw_ || !std::isfinite(peak) ||
       !std::isfinite(prefix) || prefix<=0.)return false;
    if(!relevant(goal,epoch,token,start)) {
      retry_={};retry_.goal=goal;retry_.epoch=epoch;retry_.token=token;retry_.start=start;
      retry_.raw=duplicate_raw_;retry_.audit=duplicate_audit_;retry_.cell=duplicate_cell_;
      retry_.initial_peak=peak;retry_.prefix=prefix;
    }
    advance();return !paused;
  }
  void waitForEvidence() {
    if(!retry_.raw || (paused && pending_reason=="start_refused_hold"))return;
    retry_.cap=0.;paused=true;pending_reason="monitor_refused_wait_new_evidence";
  }
  void changedOwner(Id epoch,const std::string& token) {
    if(retry_.raw && (retry_.epoch!=epoch || retry_.token!=token))resetRetry();
  }
  void moved(Id execution) {
    if(!execution || execution<=last_moved_)return;
    last_moved_=execution;
    if(execution>=last_denied_execution_) {
      consecutive=0;
      if(paused && pending_reason=="start_refused_hold") {paused=false;pending_reason.clear();}
    }
  }
  bool measuredChanged(const Q& q) {
    const bool remaining_wait=paused && pending_reason=="monitor_refused_wait_new_evidence";
    if(retry_.raw && !sameStart(q,retry_.start))resetRetry();
    if(remaining_wait && !paused)return true;
    if(!consecutive && !paused)return false;
    const Q& previous=consecutive?refused_start_:denied_.back().start;
    if(sameStart(previous,q))return false;
    const bool was_paused=paused;paused=false;consecutive=0;pending_reason.clear();return was_paused;
  }
  bool observed(const Point& point,Id evidence_stamp) {
    bool removed=false;
    for(auto i=denied_.begin();i!=denied_.end();) {
      bool matches=i->receipt.has_point && evidence_stamp>i->receipt.map;
      for(int j=0;matches && j<3;++j)matches=std::abs(point[j]-i->receipt.point[j])<=1.e-5;
      if(matches && i->receipt.blocker=="unknown") {i=denied_.erase(i);removed=true;}
      else ++i;
    }
    if(!removed)return false;
    const Q& origin=retry_.raw ? retry_.start : refused_start_;
    const bool still_blocked=std::any_of(denied_.begin(),denied_.end(),[&](const Denied& d){return sameStart(d.start,origin);});
    if(!still_blocked) {paused=false;consecutive=0;pending_reason.clear();retry_={};}
    return !still_blocked;
  }
  void newDirection() {paused=false;pending_reason.clear();retry_={};}
  void started() {if(!paused)pending_reason.clear();}

 private:
  struct Denied {Q start;std::vector<double> shape;Receipt receipt;Id raw,audit;};
  Retry retry_;
  Id duplicate_raw_=0,duplicate_audit_=0;
  std::string duplicate_cell_;
  void advance() {
    if(paused && pending_reason=="start_refused_hold")return;
    // A bounded alternative must be able to leave the original 1 mrad start neighbourhood.
    if(retry_.level<2) {
      const double cap=std::ldexp(retry_.initial_peak,-int(retry_.level+1));
      if(cap*retry_.prefix>1.e-3) {
        ++retry_.level;retry_.cap=cap;paused=false;pending_reason="monitor_refused_lower_speed";return;
      }
    }
    waitForEvidence();
  }
  void resetRetry() {
    if(paused && pending_reason=="monitor_refused_wait_new_evidence") {paused=false;pending_reason.clear();}
    retry_={};
  }
  void remember(const Candidate& c,const Receipt& r) {
    if(denied_.size()>=128)denied_.pop_front();
    denied_.push_back({r.start,c.shape,r,c.raw,c.audit});
    last_denied_execution_=std::max(last_denied_execution_,c.execution);
  }
  Id goal_=0,last_moved_=0,last_denied_execution_=0;
  Q refused_start_{};
  std::map<Id,Candidate> candidates_;
  std::map<Id,Id> executions_;
  std::map<Id,Receipt> before_signature_;
  std::deque<Denied> denied_;
};
} // namespace egocentric_arm_planner
