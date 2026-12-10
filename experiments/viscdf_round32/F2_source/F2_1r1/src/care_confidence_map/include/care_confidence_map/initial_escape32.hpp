#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace care_f2 {
inline bool escapeEnabled() {
  const char* v=std::getenv("CARE_F2_INITIAL_ESCAPE");
  return v && std::string(v)=="true";
}
inline bool initialEscapeEligible(double distance,double planning_floor,bool repair_binding,bool fresh_unknown) {
  return escapeEnabled() && repair_binding && fresh_unknown && std::isfinite(distance) &&
      std::isfinite(planning_floor) && planning_floor==.020 && distance>=.005 && distance<planning_floor;
}
inline bool noObservedRegression(double current,double previous,double floor) {
  return std::isfinite(current) && std::isfinite(previous) && std::isfinite(floor) &&
      floor>=.005 && floor<=.010 && previous>=floor && current>=previous;
}
struct MonotoneResult {
  bool accepted=false;
  std::string reason="not_checked";
  int evaluations=0;
  double first=0.,last=0.,floor=0.;
};

// A callback evaluates the ORIGINAL native convex primitive SDFs at q. This
// object cannot publish motion, query truth geometry or alter a map predicate.
// Distances are to UNKNOWN centers; ordinary cells retain their native floors.
class MonotoneProof {
 public:
  using Values=std::vector<double>;
  using Query=std::function<bool(const Eigen::VectorXd&,Values*)>;
  explicit MonotoneProof(Query query,double inverse_frame_radius,int budget=4096,
      std::vector<std::vector<bool>> active={})
    :query_(query),radius_(inverse_frame_radius),budget_(budget),active_(active) {}
  MonotoneResult prove(const std::vector<Eigen::VectorXd>& q,
      const std::vector<Eigen::VectorXd>& curves,bool require_progress=true,bool initial_band=true) {
    MonotoneResult r;
    if(q.empty() || (!curves.empty() && curves.size()+1!=q.size()) ||
        !std::isfinite(radius_) || radius_<=0. || budget_<1) {
      r.reason="invalid_shape_or_radius";return r;
    }
    dimension_=q.front().size();
    if(dimension_!=7) {r.reason="joint_dimension";return r;}
    for(const auto& p:q)if(p.size()!=dimension_ || !p.allFinite()) {
      r.reason="invalid_pose";return r;
    }
    for(const auto& c:curves)if(c.size()!=dimension_ || !c.allFinite()) {
      r.reason="invalid_curvature";return r;
    }
    const Values* first=sample(q.front());const Values* last=sample(q.back());
    if(!first || !last || first->size()!=last->size()) {
      r.reason=error_;r.evaluations=used_;return r;
    }
    r.first=*std::min_element(first->begin(),first->end())-error_m();
    r.last=*std::min_element(last->begin(),last->end())-error_m();
    r.floor=std::min(r.first,.010);
    if(r.first<.005 || (initial_band && r.first>=.020)) {
      r.reason="outside_initial_escape_band";r.evaluations=used_;return r;
    }
    if(require_progress && r.last<=r.first+1e-6) {
      r.reason="no_clearance_progress";r.evaluations=used_;return r;
    }
    for(std::size_t k=0;k+1<q.size();++k) {
      const Eigen::VectorXd c=curves.empty()?Eigen::VectorXd::Zero(dimension_):curves[k];
      const Eigen::VectorXd delta=q[k+1]-q[k];
      if(!interval(q[k],delta,c,0.,1.,0)) {
        r.reason=error_;r.evaluations=used_;return r;
      }
    }
    r.accepted=true;r.reason="native_convex_monotone_certificate";r.evaluations=used_;
    return r;
  }
  // Tightening for double-precision FK/SDF evaluation, never a clearance waiver.
  static constexpr double error_m() {return 1e-9;}
 private:
  const Values* sample(const Eigen::VectorXd& q) {
    std::vector<double> key(q.data(),q.data()+q.size());
    auto it=cache_.find(key);if(it!=cache_.end())return &it->second;
    if(used_>=budget_) {error_="monotone_fk_budget_exhausted";return nullptr;}
    ++used_;Values out;
    if(!query_(q,&out) || out.empty() ||
        std::any_of(out.begin(),out.end(),[](double x){return !std::isfinite(x);})) {
      error_="native_sdf_unavailable";return nullptr;
    }
    if(size_ && out.size()!=size_) {error_="native_primitive_count_changed";return nullptr;}
    size_=out.size();return &cache_.emplace(std::move(key),std::move(out)).first->second;
  }
  bool interval(const Eigen::VectorXd& origin,const Eigen::VectorXd& delta,
      const Eigen::VectorXd& curve,double a,double b,int depth) {
    if(depth>24) {error_="monotone_interval_unresolved";return false;}
    const double mid=.5*(a+b),half=.5*(b-a);
    const Eigen::VectorXd pose=origin+mid*delta+4.*mid*(1.-mid)*curve;
    const Values* center=sample(pose);if(!center)return false;
    if(delta.isZero(0.) && curve.isZero(0.))return true;
    const Eigen::VectorXd d_a=delta+4.*(1.-2.*a)*curve;
    const Eigen::VectorXd d_b=delta+4.*(1.-2.*b)*curve;
    const double travel=d_a.cwiseAbs().cwiseMax(d_b.cwiseAbs()).sum()*half;
    std::vector<Eigen::VectorXd> directions;
    for(const Eigen::VectorXd& t:std::vector<Eigen::VectorXd>{delta+4.*curve,delta-4.*curve}) {
      const double norm=t.lpNorm<1>();
      if(norm>0.) {
        Eigen::VectorXd unit=t/norm;
        if(directions.empty() || !unit.isApprox(directions.front(),0.))directions.push_back(unit);
      }
    }
    bool all=true;
    for(std::size_t body=0;body<center->size() && all;++body) {
      const double d=(*center)[body];
      // If this complete primitive stays beyond20mm it cannot spoil the
      // initial-point minimum before the ordinary planning floor is restored.
      if(d-radius_*travel-error_m()>=.020)continue;
      if(d<=0.) {all=false;break;}
      const double guess=radius_*radius_/std::max(d*.5,1e-12)+radius_;
      const double epsilon=std::min(std::sqrt(2.*error_m()/guess),d/(4.*radius_));
      const double rho=d-radius_*(travel+epsilon)-error_m();
      if(!std::isfinite(rho) || rho<=0. || epsilon<=0.) {all=false;break;}
      // For distance to a closed convex solid outside rho, |H|<=1/rho.
      // Inverse serial revolute FK gives mixed configuration Hessian bound
      // R^2/rho+R in the L1 norm. R is a URDF-derived global translation bound.
      const double lipschitz=radius_*radius_/rho+radius_;
      for(const auto& direction:directions) {
        if(active_.size()==center->size() && active_[body].size()==7) {
          bool affected=false;
          for(int j=0;j<7;++j)affected=affected || (active_[body][j] && direction[j]!=0.);
          if(!affected)continue; // exact URDF ancestry, never inferred from samples
        }
        const Values* plus=sample(pose+epsilon*direction);
        const Values* minus=sample(pose-epsilon*direction);
        if(!plus || !minus)return false;
        const double secant=((*plus)[body]-(*minus)[body])/(2.*epsilon);
        const double lower=secant-lipschitz*(travel+.5*epsilon)-error_m()/epsilon;
        if(!std::isfinite(lower) || lower<0.) {all=false;break;}
      }
    }
    if(all)return true;
    if(depth==24) {error_="monotone_direction_unproven";return false;}
    return interval(origin,delta,curve,a,mid,depth+1) &&
           interval(origin,delta,curve,mid,b,depth+1);
  }
  std::vector<std::vector<bool>> active_;
  Query query_;double radius_;int budget_,used_=0,dimension_=0;
  std::size_t size_=0;
  std::string error_="native_sdf_unavailable";
  std::map<std::vector<double>,Values> cache_;
};
} // namespace care_f2
