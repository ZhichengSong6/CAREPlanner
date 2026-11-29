#pragma once
#include <care_confidence_map/trajectory_motion.hpp>
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace care_confidence_map {
enum ReferencePhase : unsigned { Hold=1, Start=2, Cruise=4, Decel=8, Brake=16 };
constexpr unsigned allReferencePhases = Hold|Start|Cruise|Decel|Brake;
inline const char* referencePhaseName(unsigned p) {
  switch(p) {
    case Hold:return "hold";
    case Start:return "start";
    case Cruise:return "cruise";
    case Decel:return "decel";
    case Brake:return "brake";
    default:throw std::invalid_argument("a single phase is required");
  }
}
struct ReferenceSpan {double lo,hi;unsigned mask;};

// A controller segment has affine joint velocity. Split at every sign crossing
// so acceleration/deceleration is known per joint on the open subinterval.
// Multiple simultaneous phase roles take the componentwise larger reserves.
class ReferencePhaseSchedule {
  std::vector<ReferenceSpan> spans_;
  double terminal_settle_=0.;
public:
  const std::vector<ReferenceSpan>& spans() const {return spans_;}
  void reset(const trajectory_msgs::JointTrajectory& t,const std::vector<int>& map,
             double settle,double start) {
    constexpr double eps=1e-10;
    if(t.points.empty() || map.size()!=7 || !(settle>0. && start>0.))
      throw std::invalid_argument("incomplete signed phase sequence");
    spans_.clear();
    const double origin=t.points.front().time_from_start.toSec();
    double motion_at=origin, zero_at=origin;
    bool last_moving=false;
    auto append=[&](double lo,double hi,unsigned mask) {
      if(hi<lo) throw std::runtime_error("invalid signed phase interval");
      if(!spans_.empty() && spans_.back().mask==mask && spans_.back().hi==lo)
        spans_.back().hi=hi;
      else spans_.push_back({lo,hi,mask});
    };
    for(size_t i=1;i<t.points.size();++i) {
      const auto& a=t.points[i-1]; const auto& b=t.points[i];
      double ta=a.time_from_start.toSec(), tb=b.time_from_start.toSec(), h=tb-ta;
      if(!(h>0.)) throw std::invalid_argument("non-increasing signed phase times");
      Eigen::VectorXd delta(7);
      for(int j=0;j<7;++j) delta[j]=b.positions.at(map[j])-a.positions.at(map[j]);
      const Eigen::VectorXd c=trajectoryCurvature(a,b,map);
      const Eigen::VectorXd u=(delta+4.*c)/h, v=(delta-4.*c)/h, d=v-u;
      if(!u.allFinite() || !v.allFinite()) throw std::invalid_argument("nonfinite signed phase");
      std::vector<double> boundaries={0.,1.};
      for(int j=0;j<7;++j) if(d[j]!=0.) {
        const double crossing=-u[j]/d[j];
        if(crossing>0. && crossing<1.) boundaries.push_back(crossing);
      }
      std::sort(boundaries.begin(),boundaries.end());
      boundaries.erase(std::unique(boundaries.begin(),boundaries.end()),boundaries.end());
      for(size_t k=1;k<boundaries.size();++k) {
        const double left=boundaries[k-1],right=boundaries[k];
        const double lo=left==0.?ta:ta+h*left,hi=right==1.?tb:ta+h*right;
        const Eigen::VectorXd x=u+left*d, y=u+right*d;
        const bool moving=x.cwiseAbs().maxCoeff()>eps || y.cwiseAbs().maxCoeff()>eps;
        if(!moving) {
          if(last_moving) zero_at=lo;
          const double change=zero_at+settle;
          if(lo<change) append(lo,std::min(hi,change),Decel);
          if(hi>=change) append(std::max(lo,change),hi,Hold);
        } else {
          if(!last_moving) motion_at=lo;
          const auto diff=(y.cwiseAbs()-x.cwiseAbs()).eval();
          unsigned roles=0;
          if(diff.maxCoeff()>eps) roles|=Start;
          if(diff.minCoeff()<-eps) roles|=Decel;
          if(roles) append(lo,hi,roles);
          else {
            const double change=motion_at+start;
            if(lo<change) append(lo,std::min(hi,change),Start);
            if(hi>=change) append(std::max(lo,change),hi,Cruise);
          }
        }
        last_moving=moving;
      }
    }
    if(spans_.empty()) append(origin,origin,Decel);
    terminal_settle_=(last_moving?spans_.back().hi:zero_at)+settle;
  }
  unsigned covering(double lo,double hi) const {
    if(!std::isfinite(lo) || !std::isfinite(hi) || hi<lo || spans_.empty())
      throw std::invalid_argument("invalid phase coverage");
    unsigned mask=0;
    for(const auto& r:spans_) {
      // A single crossing belongs to both neighbouring closed certificates.
      if(r.lo<=hi+1e-12 && r.hi>=lo-1e-12) mask|=r.mask;
    }
    if(!mask || lo<spans_.front().lo-1e-9 || hi>spans_.back().hi+1e-9)
      return allReferencePhases;
    return mask;
  }
  unsigned coveringWithFinalHold(double lo,double hi) const {
    if(spans_.empty() || hi<=spans_.back().hi) return covering(lo,hi);
    if(!std::isfinite(lo) || !std::isfinite(hi) || hi<lo)
      throw std::invalid_argument("invalid held phase interval");
    const double end=spans_.back().hi;
    unsigned mask=lo<=end?covering(lo,end):0;
    if(std::max(lo,end)<=terminal_settle_+1e-12) mask|=Decel;
    if(hi>=terminal_settle_-1e-12) mask|=Hold;
    return mask;
  }
};
} // namespace care_confidence_map
