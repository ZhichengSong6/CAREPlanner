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
    bool finished=false;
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
  bool offer(Id raw,Id goal,Id epoch,const Q& start,const std::vector<double>& shape) {
    bind(goal);
    if(!raw || shape.empty() || candidates_.count(raw))return false;
    for(const auto& f:denied_) {
      if(sameStart(start,f.start) && shape.size()==f.shape.size() &&
          std::equal(shape.begin(),shape.end(),f.shape.begin(),[](double a,double b){return std::abs(a-b)<=1e-9;})) {
        paused=true;pending_reason="rejected_candidate_duplicate";return false;
      }
    }
    if(candidates_.size()>=256) {
      const auto& e=candidates_.begin()->second;
      if(e.execution)executions_.erase(e.execution);
      candidates_.erase(candidates_.begin());
    }
    Candidate c;c.raw=raw;c.goal=goal;c.epoch=epoch;c.start=start;c.shape=shape;
    candidates_.emplace(raw,std::move(c));return true;
  }
  Action candidateDenied(Id goal,Id raw,Id audit,const std::string& signature,const Receipt& r) {
    auto i=candidates_.find(raw);
    if(!audit || i==candidates_.end() || i->second.goal!=goal || i->second.finished || i->second.execution)return {};
    auto& c=i->second;c.audit=audit;c.signed_shape=signature;c.finished=true;
    remember(c,r);pending_reason="monitor_infeasible";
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
  void moved(Id execution) {
    if(!execution || execution<=last_moved_)return;
    last_moved_=execution;
    if(execution>=last_denied_execution_) {
      consecutive=0;
      if(paused && pending_reason=="start_refused_hold") {paused=false;pending_reason.clear();}
    }
  }
  bool measuredChanged(const Q& q) {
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
    const bool still_blocked=std::any_of(denied_.begin(),denied_.end(),[&](const Denied& d){return sameStart(d.start,refused_start_);});
    if(!still_blocked) {paused=false;consecutive=0;pending_reason.clear();}
    return !still_blocked;
  }
  void newDirection() {paused=false;pending_reason.clear();}
  void started() {if(!paused)pending_reason.clear();}

 private:
  struct Denied {Q start;std::vector<double> shape;Receipt receipt;};
  void remember(const Candidate& c,const Receipt& r) {
    if(denied_.size()>=128)denied_.pop_front();
    denied_.push_back({r.start,c.shape,r});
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
