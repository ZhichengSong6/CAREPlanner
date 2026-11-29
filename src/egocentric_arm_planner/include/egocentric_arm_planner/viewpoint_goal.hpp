#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <set>
#include <string>

namespace egocentric_arm_planner {
// Native candidate receipts and active UNKNOWN rows on the calibrated 50 mm map.
struct ViewpointFrontiers {
  using Cell=std::array<int,3>;
  using Cells=std::set<Cell>;
  struct Entry { uint64_t stamp; Cells vbc, soft; };
  std::deque<Entry> plans;
  static Cell key(const Eigen::Vector3d& p) {
    return {{int(std::floor(p.x()/.05+.5))+19,int(std::floor(p.y()/.05+.5))+19,
             int(std::floor(p.z()/.05+.5))}};
  }
  void record(uint64_t stamp,const Cells& cells,bool vbc) {
    if (!stamp) return;
    auto it=std::find_if(plans.begin(),plans.end(),[stamp](const Entry& e){return e.stamp==stamp;});
    if(it==plans.end()) {
      plans.push_back({stamp,{},{}});if(plans.size()>8)plans.pop_front();
      it=plans.end()-1;
    }
    (vbc?it->vbc:it->soft)=cells;
  }
  bool contains(uint64_t stamp,const Cell& cell) const {
    for(const auto& e:plans)
      if(e.stamp==stamp)return e.vbc.count(cell)||e.soft.count(cell);
    return false;
  }
  static std::string token(uint64_t epoch,uint64_t stamp,uint64_t id) {
    return "care_viewpoint_v1_"+std::to_string(epoch)+"_"+std::to_string(stamp)+"_"+std::to_string(id);
  }
};

struct ViewpointGoal {
  uint64_t id=0,epoch=0,token_epoch=0,source_stamp=0;
  bool waiting_normal=false,reached=false;
  std::string token;
  Eigen::VectorXd q;
  double start=0.,last_progress=0.,best=0.,timeout_s=8.;
  void startAt(double now,double distance) { start=last_progress=now;best=distance; }
  std::string update(double now,double distance,bool token_current) {
    if(!token_current) return "token_invalid";
    if(now-start>=timeout_s) return "timeout";
    if(distance<best-.0001) { best=distance; last_progress=now; }
    if(now-last_progress>=2.) return "no_progress";
    return {};
  }
};
} // namespace egocentric_arm_planner
