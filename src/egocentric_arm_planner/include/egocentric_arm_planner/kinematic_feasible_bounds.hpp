#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
namespace egocentric_arm_planner {
struct KinematicBrakeBounds {
  Eigen::MatrixXd q,u;
  bool valid=false;
  std::string reason;
};
// Fastest monotone deceleration on the QP's existing time/velocity grid.
// The last fractional stop uses the grid's constant-acceleration interval.
inline KinematicBrakeBounds kinematicBrakeBounds(const Eigen::VectorXd& q0,
    const Eigen::VectorXd& previous,const Eigen::VectorXd& acceleration,
    const Eigen::VectorXd& hard_velocity,const Eigen::VectorXd& lower,
    const Eigen::VectorXd& upper,double dt,int intervals,bool nodal) {
  KinematicBrakeBounds result;
  const int dof=q0.size();
  if(dof<=0 || previous.size()!=dof || acceleration.size()!=dof || hard_velocity.size()!=dof ||
      lower.size()!=dof || upper.size()!=dof || intervals<1 || !(dt>0.) ||
      !q0.allFinite() || !previous.allFinite() || !acceleration.allFinite() ||
      !hard_velocity.allFinite() || !lower.allFinite() || !upper.allFinite() ||
      (acceleration.array()<=0.).any() || (hard_velocity.array()<=0.).any() ||
      (lower.array()>=upper.array()).any()) {result.reason="invalid_brake_input";return result;}
  if((previous.cwiseAbs().array()>hard_velocity.array()+1e-10).any()) {
    result.reason="brake_initial_hardware_speed";return result;
  }
  if((q0.array()<lower.array()-1e-10).any() || (q0.array()>upper.array()+1e-10).any()) {
    result.reason="brake_joint_limit";return result;
  }
  result.q.resize(dof,intervals);result.u.resize(dof,intervals);
  Eigen::VectorXd q=q0,v=previous;
  const double stop_steps=(previous.cwiseAbs().array()/(acceleration.array()*dt)).maxCoeff();
  if(stop_steps>100000.){result.reason="brake_grid_budget";return result;}
  const int steps=std::max(intervals,static_cast<int>(std::ceil(stop_steps)));
  for(int k=0;k<steps;++k) {
    Eigen::VectorXd next(dof);
    for(int j=0;j<dof;++j)next[j]=std::copysign(std::max(0.,std::abs(v[j])-acceleration[j]*dt),v[j]);
    if(nodal)q+=.5*dt*(v+next);else q+=dt*next;
    if((q.array()<lower.array()-1e-10).any() || (q.array()>upper.array()+1e-10).any()) {
      result.reason="brake_joint_limit";return result;
    }
    if(k<intervals){result.q.col(k)=q;result.u.col(k)=next;}
    v=next;
  }
  result.valid=true;result.reason="brake_included";return result;
}
inline int includeKinematicBrake(const KinematicBrakeBounds& brake,int velocity_first,
    Eigen::VectorXd& lower,Eigen::VectorXd& upper,int terminal_first,
    Eigen::VectorXd& row_lower,Eigen::VectorXd& row_upper,bool enabled=true) {
  if(!enabled || !brake.valid)return 0;
  const int dof=brake.q.rows(),intervals=brake.q.cols();int changed=0;
  for(int k=0;k<intervals;++k)for(int j=0;j<dof;++j) {
    const int qi=k*dof+j,ui=velocity_first+k*dof+j;
    for(const auto& item : {std::make_pair(qi,brake.q(j,k)),std::make_pair(ui,brake.u(j,k))}) {
      const double lo=std::min(lower[item.first],item.second),hi=std::max(upper[item.first],item.second);
      changed+=(lo!=lower[item.first] || hi!=upper[item.first]);lower[item.first]=lo;upper[item.first]=hi;
    }
  }
  if(terminal_first>=0)for(int j=0;j<dof;++j) {
    const int row=terminal_first+j;const double value=brake.u(j,intervals-1);
    row_lower[row]=std::min(row_lower[row],value);row_upper[row]=std::max(row_upper[row],value);
  }
  return changed;
}
} // namespace egocentric_arm_planner
