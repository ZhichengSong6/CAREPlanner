#include <care_confidence_map/initial_escape32.hpp>
#include <cassert>
#include <iostream>
using care_f2::MonotoneProof;
using V=Eigen::VectorXd;
int main() {
  V zero=V::Zero(7),end=zero;end[0]=.02;
  auto linear=[](const V& q,std::vector<double>* d){*d={.008+.5*q[0],.2};return true;};
  for(double bend:{0.,-.25,.25}) {
    MonotoneProof p(linear,1.);auto r=p.prove({zero,end},{bend*end});
    if(!r.accepted){std::cerr<<"rest/linear/brake rejected "<<bend<<' '<<r.reason<<' '<<r.evaluations<<'\n';return 1;}
    assert(r.floor>=.005 && r.floor<.010 && r.first<r.last);
  }
  // Endpoint progress cannot hide an interior excursion toward UNKNOWN.
  auto dipping=[](const V& q,std::vector<double>* d){double x=q[0];*d={.008+.5*x-.004*std::sin(3.141592653589793*x/.02)};return true;};
  MonotoneProof bad(dipping,3.);assert(!bad.prove({zero,end},{V::Zero(7)}).accepted);
  auto below=[](const V& q,std::vector<double>* d){*d={.004+.5*q[0]};return true;};
  MonotoneProof low(below,1.);assert(!low.prove({zero,end},{}).accepted);
  MonotoneProof constant(linear,1.);assert(!constant.prove({zero,zero},{}).accepted);
  MonotoneProof budget(linear,1.,1);assert(!budget.prove({zero,end},{}).accepted);
  auto nan=[](const V&,std::vector<double>* d){*d={std::numeric_limits<double>::quiet_NaN()};return true;};
  MonotoneProof invalid(nan,1.);assert(!invalid.prove({zero,end},{}).accepted);
  auto curved=[](const V& q,std::vector<double>* d){*d={std::sqrt(2.-2.*std::cos(q[0]))-.03,.0085};return true;};
  V a=zero,z=zero;a[0]=.038;z[0]=.05;
  std::vector<std::vector<bool>> active(2,std::vector<bool>(7,false));active[0][0]=true;
  MonotoneProof rotation(curved,1.,4096,active);auto rr=rotation.prove({a,z},{});
  assert(rr.accepted && rr.first>=.005 && rr.last>rr.first);
  MonotoneProof reversed(curved,1.,4096,active);assert(!reversed.prove({z,a},{}).accepted);
  std::cout<<"ESCAPE_MATH_COUNTEREXAMPLES_AND_REST_BRAKE_PASS\n";
}
