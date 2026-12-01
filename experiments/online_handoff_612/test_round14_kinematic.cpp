#include <egocentric_arm_planner/kinematic_feasible_bounds.hpp>
#include <cassert>
#include <cstring>
#include <iostream>
using namespace egocentric_arm_planner;
int main() {
  Eigen::VectorXd q(2),v(2);q<<.1,-.2;v<<.4,-.4;
  Eigen::VectorXd a=Eigen::VectorXd::Constant(2,.8),speed=Eigen::VectorXd::Ones(2),lo=-speed,hi=speed;
  const auto B=kinematicBrakeBounds(q,v,a,speed,lo,hi,.1,3,true);
  assert(B.valid);
  Eigen::VectorXd lastq=q,lastv=v;
  for(int k=0;k<3;++k) {
    assert((B.q.col(k)-lastq-.05*(lastv+B.u.col(k))).norm()<1e-12);
    assert((B.u.col(k)-lastv).cwiseAbs().maxCoeff()<=.08000000001);
    lastq=B.q.col(k);lastv=B.u.col(k);
  }
  auto lower=Eigen::VectorXd::Zero(12).eval(),upper=lower,rl=Eigen::VectorXd::Zero(2).eval(),ru=rl;
  auto copy=lower;includeKinematicBrake(B,6,lower,upper,0,rl,ru,false);
  assert(std::memcmp(lower.data(),copy.data(),12*sizeof(double))==0);
  assert(std::memcmp(upper.data(),copy.data(),12*sizeof(double))==0);
  assert(includeKinematicBrake(B,6,lower,upper,0,rl,ru)>0);
  for(int k=0;k<3;++k)for(int j=0;j<2;++j) {
    assert(lower[k*2+j]<=B.q(j,k) && upper[k*2+j]>=B.q(j,k));
    assert(lower[6+k*2+j]<=B.u(j,k) && upper[6+k*2+j]>=B.u(j,k));
    assert(std::abs(B.u(j,k))<=speed[j]);
    assert(B.q(j,k)>=lo[j] && B.q(j,k)<=hi[j]);
  }
  q<<.99,0.;v<<.4,0.;a.setConstant(.2);
  const auto bad=kinematicBrakeBounds(q,v,a,speed,lo,hi,.1,20,true);
  assert(!bad.valid && bad.reason=="brake_joint_limit");
  assert(includeKinematicBrake(bad,6,lower,upper,0,rl,ru)==0);
  std::cout<<"E3 hardware limits, dynamic equality, brake inclusion and disabled byte identity passed\n";
}
