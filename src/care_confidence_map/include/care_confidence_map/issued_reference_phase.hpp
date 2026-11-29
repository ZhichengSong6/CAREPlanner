#pragma once

#include <care_confidence_map/reference_phase.hpp>
#include <Eigen/Core>
#include <deque>
#include <iomanip>
#include <sstream>

namespace care_confidence_map {
constexpr const char* issuedPhaseService="/care_planner/execution/issued_phase_history";

struct IssuedReferencePhase {
  uint64_t stamp=0,owner=0;
  unsigned phases=allReferencePhases;
  Eigen::VectorXd q;
};

// Records actual tracker outputs. A pending candidate cannot create or erase
// its predecessor's phase. The physical source and decision must both be in
// a continuous, already issued interval with the original 50 ms age limit.
class IssuedReferenceHistory {
  static constexpr uint64_t freshness=50000000;
  std::deque<IssuedReferencePhase> records_;
  uint64_t fixed_since_=0;
  bool unknown_before_fixed_=true;
  static bool same(const Eigen::VectorXd& a,const Eigen::VectorXd& b) {
    return a.size()==7 && b.size()==7 && (a.array()==b.array()).all();
  }
public:
  void record(uint64_t stamp,uint64_t owner,unsigned phases,const Eigen::VectorXd& q,
              bool issued_fixed_zero,double settle_s) {
    if(!stamp || q.size()!=7 || !q.allFinite() || !phases || (phases & ~allReferencePhases)) {
      records_.clear();fixed_since_=0;return;
    }
    if(!records_.empty() && (stamp<=records_.back().stamp || stamp-records_.back().stamp>freshness)) {
      records_.clear();fixed_since_=0;
    }
    if(issued_fixed_zero) {
      if(!fixed_since_ || records_.empty() || !same(records_.back().q,q)) {
        fixed_since_=stamp;
        unknown_before_fixed_=records_.empty() || records_.back().phases==allReferencePhases;
      }
      if(phases==(Decel|Hold) || phases==Hold)
        phases=stamp-fixed_since_>=static_cast<uint64_t>(std::llround(settle_s*1e9))?Hold:
               (unknown_before_fixed_?allReferencePhases:static_cast<unsigned>(Decel));
    } else {
      fixed_since_=0;
      if(phases==Hold) phases=allReferencePhases;
    }
    records_.push_back({stamp,owner,phases,q});
    while(records_.size()>1 && stamp-records_[1].stamp>3*freshness) records_.pop_front();
  }

  IssuedReferencePhase covering(uint64_t source,uint64_t decision,uint64_t witnessed_until) const {
    IssuedReferencePhase result;
    if(!source || source>decision || decision>witnessed_until || decision-source>freshness || records_.empty())
      return result;
    auto first=std::upper_bound(records_.begin(),records_.end(),source,
          [](uint64_t t,const IssuedReferencePhase& p){return t<p.stamp;});
    if(first==records_.begin()) return result;
    --first;
    if(source-first->stamp>freshness) return result;
    result=*first;
    for(auto i=std::next(first);i!=records_.end() && i->stamp<=decision;++i) {
      if(i->stamp-result.stamp>freshness || (result.phases==Hold && i->phases==Hold && !same(result.q,i->q)))
        return {};
      result.phases|=i->phases;result.stamp=i->stamp;result.owner=i->owner;result.q=i->q;
    }
    return decision-result.stamp<=freshness?result:IssuedReferencePhase{};
  }

  std::string snapshot(uint64_t now,const std::string& sha) const {
    std::ostringstream out;out<<"issued_phase_v1 "<<sha<<' '<<now<<' '<<records_.size()<<'\n'<<std::setprecision(17);
    for(const auto& p:records_) {
      out<<p.stamp<<' '<<p.owner<<' '<<p.phases;
      for(int j=0;j<7;++j) out<<' '<<p.q[j];
      out<<'\n';
    }
    return out.str();
  }

  static IssuedReferencePhase fromSnapshot(const std::string& data,const std::string& expected,
                                           uint64_t source,uint64_t decision) {
    std::istringstream in(data);std::string version,sha;uint64_t until=0;size_t n=0;
    if(!(in>>version>>sha>>until>>n) || version!="issued_phase_v1" || sha!=expected || n>1000) return {};
    IssuedReferenceHistory history;
    for(size_t k=0;k<n;++k) {
      IssuedReferencePhase p;p.q.resize(7);
      if(!(in>>p.stamp>>p.owner>>p.phases) || !p.stamp || p.stamp>until || !p.phases ||
         (p.phases & ~allReferencePhases) || (k && p.stamp<=history.records_.back().stamp)) return {};
      for(int j=0;j<7;++j) if(!(in>>p.q[j]) || !std::isfinite(p.q[j])) return {};
      history.records_.push_back(p);
    }
    if(in>>version) return {};
    return history.covering(source,decision,until);
  }
};
} // namespace care_confidence_map
