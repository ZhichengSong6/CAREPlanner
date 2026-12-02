#pragma once
#include <cstdlib>
#include <string>
#include <map>
#include <deque>
#include <set>
#include <vector>
#include <cstdint>
#include <limits>

namespace egocentric_arm_planner {
inline bool livenessV2Enabled(){const char* v=std::getenv("CARE_LIVENESS_FIX_V2");return v && std::string(v)=="true";}
// Source-audit annotations are observational. Functional packet identity uses
// the original ROS header and complete original semantic payload, so toggling
// audit recording cannot change request deduplication decisions.
inline std::string semanticTrackingBytes(const std::vector<uint8_t>& data,
    size_t point_step,size_t annotation_offset=std::numeric_limits<size_t>::max()) {
  if(annotation_offset==std::numeric_limits<size_t>::max() ||
      point_step!=annotation_offset+8 || !point_step || data.size()%point_step)
    return std::string(data.begin(),data.end());
  std::string result;result.reserve(data.size()/point_step*annotation_offset);
  for(size_t start=0;start<data.size();start+=point_step)
    result.append(reinterpret_cast<const char*>(data.data()+start),annotation_offset);
  return result;
}
struct ExactSolveMemo {
  std::deque<std::string> order;
  std::set<std::string> keys;
  bool claim(const std::string& key){
    if(keys.count(key))return false;
    if(order.size()==256){keys.erase(order.front());order.pop_front();}
    keys.insert(key);order.push_back(key);return true;
  }
};
inline bool livenessFixEnabled() {
  const char* v=std::getenv("CARE_LIVENESS_FIX");
  return v && std::string(v)=="true";
}
// A scheduling decision is NOT a certificate. No safety ledger or geometric
// threshold is held here. Only a real task-reference generation acknowledges it.
struct LivenessTaskPolicy {
  double still_since=-1.,last_attempt=-1.,last_request=-1.;
  bool pending=false;
  bool tick(double now,bool near_static,bool outside) {
    if(last_request>now || last_attempt>now || still_since>now)*this=LivenessTaskPolicy{};
    if(!outside || !near_static){still_since=-1.;return false;}
    if(still_since<0.)still_since=now;
    if(now-still_since<1.-1e-9 || (last_attempt>=0. && now-last_attempt<1.-1e-9) ||
        (last_request>=0. && now-last_request<1.-1e-9))return false;
    last_request=now;pending=true;return true;
  }
  void attempted(double now){last_attempt=now;pending=false;}
};
struct RepairViewProgress {
  std::string key;
  double since=-1.,best_distance=-1.;
  std::map<std::string,unsigned> failures;
  std::map<std::string,double> blacklist;
  bool tick(double now,const std::string& target,double distance,bool relevant_free_gain) {
    if(target.empty()){key.clear();since=-1.;return false;}
    if(key!=target || since<0. || since>now){key=target;since=now;best_distance=distance;return false;}
    if(relevant_free_gain || (distance>=0. && best_distance>=0. && distance<best_distance-.001)) {
      since=now;best_distance=distance;failures[target]=0;return false;
    }
    if(now-since<3.-1e-9)return false;
    since=now;
    if(++failures[target]>=2){blacklist[target]=now+10.;failures[target]=0;}
    return true;
  }
  bool blocked(double now,const std::string& target)const {
    auto i=blacklist.find(target);return i!=blacklist.end() && now<i->second;
  }
};
}
