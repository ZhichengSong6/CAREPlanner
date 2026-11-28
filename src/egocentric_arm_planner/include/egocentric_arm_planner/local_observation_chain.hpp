#pragma once

#include "egocentric_arm_planner/replacement_contract_state.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace egocentric_arm_planner {

// A scheduling contract. No state of this object authorizes motion.
struct LocalObservationChain {
  using Stamp = ReplacementLeaseIdentity::Stamp;
  using Cell = std::array<int,3>;
  using Joints = std::array<double,7>;
  using Fields = std::map<std::string,std::string>;
  enum class Phase { Idle, Ready, Planning, Auditing, Executing, Feedback };
  struct Key {
    Stamp request=0, epoch=0, query=0;
    long long obligation=-1;
    std::string token;
    Cell cell{};
    bool matches(const Key& k) const {
      return request==k.request && epoch==k.epoch && query==k.query && obligation==k.obligation &&
          token==k.token && cell==k.cell;
    }
  };
  struct Step {
    unsigned number=0;
    int sensor=-1;
    Joints seed{}, target{}, mask{};
    Stamp seed_stamp=0;
    double start=std::numeric_limits<double>::quiet_NaN(), target_margin=std::numeric_limits<double>::quiet_NaN();
    bool full_fov=false;
    bool useful() const {
      if(!std::isfinite(start) || !std::isfinite(target_margin))return false;
      if(target_margin>=-.020-1e-10)return full_fov;
      return target_margin-start>=.005-1e-10;
    }
    bool valid() const {
      if (!number || number>6 || sensor<0 || sensor>7 || !seed_stamp || !useful()) return false;
      bool moves=false;
      for (unsigned i=0;i<seed.size();++i) {
        if (!std::isfinite(seed[i]) || !std::isfinite(target[i]) || (mask[i]!=0. && mask[i]!=1.)) return false;
        const double delta=std::abs(target[i]-seed[i]);
        if (delta>.05+1e-9 || (!mask[i] && delta>1e-8)) return false;
        moves=moves || delta>1e-8;
      }
      return moves;
    }
  };
  struct Rays {
    Stamp all=0,hits=0,selected=0,selected_hits=0,free=0,selected_free=0;
    bool valid() const {
      return hits<=all && selected<=all && selected_hits<=selected && selected_hits<=hits &&
          free<=all && selected_free<=free && selected_free<=selected;
    }
  };
  struct Tracker { Stamp stamp=0; bool complete=false,aborted=false; };
  Key key;
  ReplacementLeaseIdentity lease;
  Phase phase=Phase::Idle;
  Step step;
  unsigned weak=0;
  Stamp opened=0, plan=0, raw=0, audit=0, execution=0, completed=0, feedback_stamp=0, echo_stamp=0;
  double actual_margin=std::numeric_limits<double>::quiet_NaN();
  bool first_committed=false;
  Rays rays;
  // Wire trajectory, final receipt and tracker callback use separate ROS topics.
  std::set<Stamp> deliveries;
  std::map<Stamp,Tracker> tracker_events;
  double expires_wall=0.;

  bool active() const { return phase!=Phase::Idle; }
  bool bind(const Key& k,const ReplacementLeaseIdentity& l,Stamp now) {
    if (active() || !now || !l.matches(k.request,k.epoch,k.query,k.token) ||
        l.lineage.empty() || k.obligation<0 || k.token.find("care_obs_v1_")!=0) return false;
    *this=LocalObservationChain();key=k;lease=l;opened=now;phase=Phase::Ready;return true;
  }
  bool accept(const Key& k,const Step& next) {
    if (phase!=Phase::Ready || !key.matches(k) || !next.valid() ||
        next.number!=step.number+1 || (step.number && next.sensor!=step.sensor)) return false;
    step=next;phase=Phase::Planning;plan=raw=audit=execution=completed=feedback_stamp=echo_stamp=0;
    deliveries.clear();tracker_events.clear();actual_margin=std::numeric_limits<double>::quiet_NaN();
    rays=Rays();return true;
  }
  bool publish(Stamp seq,Stamp stamp) {
    if(phase!=Phase::Planning || !seq || plan!=seq || !stamp)return false;
    raw=stamp;phase=Phase::Auditing;return true;
  }
  bool certified(Stamp r,Stamp a,Stamp e) {
    if(phase!=Phase::Auditing || r!=raw || !a || !e || (execution && (execution!=e || audit!=a)))return false;
    audit=a;execution=e;return joined();
  }
  bool delivered(Stamp e) {
    if(phase!=Phase::Auditing || !e)return false;
    if(deliveries.size()>=32 && !deliveries.count(e))deliveries.erase(deliveries.begin());
    deliveries.insert(e);return joined();
  }
  bool joined() {
    if(phase!=Phase::Auditing || !execution || !deliveries.count(execution))return false;
    phase=Phase::Executing;first_committed=true;return true;
  }
  bool finish(Stamp e,Stamp timestamp) {
    if(phase!=Phase::Executing || e!=execution || timestamp<execution)return false;
    completed=timestamp;phase=Phase::Feedback;return true;
  }
  std::string feedback(Stamp stamp,double end,const Rays& source) {
    if(phase!=Phase::Feedback || !completed || stamp<completed || !std::isfinite(end) || !source.valid()) return {};
    feedback_stamp=stamp;actual_margin=end;rays=source;weak=(end-step.start<.005-1e-10 ? weak+1 : 0);
    if(source.hits)return "target_echo";
    if(weak>=2)return "two_small_gains";
    if(step.number>=6)return "step_limit";
    phase=Phase::Ready;return "ready";
  }
  bool endpoint(Stamp packet,Stamp now,const Rays& source) const {
    return active() && opened && packet>=opened && packet<=now && source.valid() && source.hits;
  }
  static bool text(const Fields& f,const std::string& name,std::string& value) {
    auto it=f.find(name);if(it==f.end() || it->second.empty())return false;
    value=it->second;return true;
  }
  template<class T> static bool number(const std::string& word,T& value) {
    std::istringstream in(word);in.imbue(std::locale::classic());in>>std::noskipws>>value;
    return !in.fail() && in.eof();
  }
  template<class T> static bool field(const Fields& f,const std::string& name,T& value) {
    std::string s;if(!text(f,name,s))return false;
    if (!std::numeric_limits<T>::is_signed && s.find_first_not_of("0123456789")!=std::string::npos) return false;
    return number(s,value);
  }
  template<class T,std::size_t N> static bool csv(const Fields& f,const std::string& name,std::array<T,N>& out) {
    std::string value;if(!text(f,name,value))return false;
    std::istringstream parts(value);std::string part;
    for(auto& item:out)if(!std::getline(parts,part,',') || !number(part,item))return false;
    return parts.eof();
  }
  static bool readKey(const Fields& f,Key& k,unsigned& n) {
    return field(f,"request_id",k.request) && k.request && field(f,"mode_epoch",k.epoch) &&
        field(f,"query_stamp_ns",k.query) && k.query && field(f,"obligation_id",k.obligation) &&
        k.obligation>=0 && text(f,"observation_token",k.token) && csv(f,"cell",k.cell) &&
        field(f,"step",n) && n>=1 && n<=6;
  }
  static bool readStep(const Fields& f,unsigned n,Step& s) {
    s.number=n;unsigned full=0;
    if(!field(f,"sensor_id",s.sensor) || !csv(f,"q_target",s.target) || !csv(f,"seed_q",s.seed) ||
       !csv(f,"mask",s.mask) || !field(f,"seed_stamp_ns",s.seed_stamp) ||
       !field(f,"start_margin_m",s.start) || !field(f,"target_margin_m",s.target_margin) ||
       !field(f,"fov_checked",full) || full>1)return false;
    s.full_fov=full;return s.valid();
  }
  static bool readRays(const Fields& f,Rays& r) {
    return field(f,"source_rays",r.all) && field(f,"source_hits",r.hits) &&
        field(f,"selected_rays",r.selected) && field(f,"selected_hits",r.selected_hits) &&
        (!f.count("free_traversals") || field(f,"free_traversals",r.free)) &&
        (!f.count("selected_free_traversals") || field(f,"selected_free_traversals",r.selected_free)) && r.valid();
  }
};

} // namespace egocentric_arm_planner

