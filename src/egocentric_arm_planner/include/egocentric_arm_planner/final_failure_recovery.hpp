#pragma once

#include <algorithm>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <tuple>

namespace egocentric_arm_planner {

struct FinalFailureRecovery {
  using Id = std::uint64_t;
  using Fields = std::map<std::string,std::string>;
  struct Candidate { Id plan=0, goal=0, epoch=0; bool committed=false; };
  struct Failure {
    Id raw=0, audit=0, seq=0;
    std::string gate, result, kind;
    Candidate owner;
    double wall=0.;
  };
  std::map<Id,Candidate> candidates;
  std::deque<Id> published;
  std::set<std::tuple<Id,Id,Id>> handled;
  std::deque<Failure> waiting;
  double last_start=-1., first_eligible=-1., last_demand=-1.;
  Id last_started_plan=0, passive_goal_revision=0;

  void resetGoal() {
    last_start=first_eligible=last_demand=-1.;
  }

  static std::string field(const Fields& f,const std::string& key) {
    const auto i=f.find(key);return i==f.end()?std::string():i->second;
  }
  static bool number(const std::string& text, Id* result) {
    if(text.empty() || text.find_first_not_of("0123456789")!=std::string::npos)return false;
    try { *result=std::stoull(text);return true; } catch(...) { return false; }
  }
  void offer(Id raw,Id plan,Id goal,Id epoch) {
    if(!raw || candidates.count(raw))return;
    candidates.emplace(raw,Candidate{plan,goal,epoch,false});published.push_back(raw);
    if(published.size()>512) {
      const Id old=published.front();published.pop_front();candidates.erase(old);
      auto k=handled.lower_bound(std::make_tuple(old,0,0));
      while(k!=handled.end() && std::get<0>(*k)==old)k=handled.erase(k);
    }
  }
  // A final audited candidate and an already-owned execution are different
  // ROS contracts. Stale execution audit messages cannot create a task demand.
  std::string consume(const Fields& f,Id goal,double now,Failure* out) {
    Failure e;
    e.result=field(f,"result");e.gate=field(f,"safety_gate");e.kind=field(f,"failure_kind");
    Id execution=0;
    if(!number(field(f,"raw_candidate_stamp_ns"),&e.raw) ||
       !number(field(f,"audited_trajectory_stamp_ns"),&e.audit) ||
       !number(field(f,"seq"),&e.seq) || !number(field(f,"execution_stamp_ns"),&execution) ||
       !e.raw || !e.audit || !e.seq || e.gate.empty())return "not_candidate_identity";
    auto i=candidates.find(e.raw);
    if(i==candidates.end())return "unowned_raw";
    if(e.result=="safe" && field(f,"committed")=="1" && execution) {
      i->second.committed=true;return "committed";
    }
    if(execution || field(f,"committed")!="0" ||
       (e.result!="timeout" && e.result!="unsafe" && e.result!="protocol_invalid"))return "not_final_failure";
    e.owner=i->second;e.wall=now;*out=e;
    if(e.owner.goal!=goal)return "retired_goal";
    if(e.owner.committed)return "retired_committed_raw";
    if(!handled.insert(std::make_tuple(e.raw,e.audit,e.seq)).second)return "duplicate";
    return "accepted";
  }
  void started(Id plan,double now) {last_started_plan=plan;last_start=now;}
  double startAge(double now,bool eligible) {
    if(first_eligible<0. && eligible)first_eligible=now;
    return eligible?std::max(0.,now-(last_start>=0.?last_start:first_eligible)):0.;
  }
  bool demandDue(double now,double age) {
    if(age<1. || (last_demand>=0. && now-last_demand<.5))return false;
    last_demand=now;return true;
  }
  static bool holding(const std::string& state,const std::string& source) {
    return state.find("HOLD")!=std::string::npos ||
      (source.size()>=5 && source.compare(source.size()-5,5,"_hold")==0);
  }
};

} // namespace egocentric_arm_planner
