#include <care_confidence_map/brake_bound_b3.hpp>
#include <iostream>
#include <random>

int main() {
  using care_confidence_map::brakeBoxUpperB3;
  std::mt19937_64 rng(6223001);
  std::uniform_real_distribution<double> uniform(0.,1.);
  const std::array<double,7> a{{3,3,4,4,6,6,6}},vmax{{2,2,2,2,2,2,2}};
  double worst=0.;
  for(int case_id=0;case_id<10000;++case_id) {
    std::array<double,7> lever{},u{};
    double speed=0.,maximum=0.;
    for(int j=0;j<7;++j){lever[j]=(j<=case_id%7)?.01+uniform(rng):0.;u[j]=2*uniform(rng);speed+=lever[j]*u[j];maximum+=2*lever[j];}
    double budget=std::min(maximum,speed+uniform(rng)*.1),tau=uniform(rng)*.2;
    const auto bound=brakeBoxUpperB3(lever,budget,a,vmax,tau);
    double saturated=0.;
    for(int j=0;j<7;++j) {
      const double ramp=std::min(tau,(2.-u[j])/a[j]);
      const double after=std::min(2.,u[j]+a[j]*tau);
      saturated+=lever[j]*(u[j]*ramp+.5*a[j]*ramp*ramp+after*(tau-ramp)+after*after/(2*a[j]));
    }
    if(saturated>bound.total_m+1e-12){std::cerr<<"underbound "<<case_id<<std::endl;return 1;}
    if(bound.total_m>0.)worst=std::max(worst,saturated/bound.total_m);
  }
  // At tau=0 and only one active joint the exact maximum is attained.
  std::array<double,7> lever{{1,0,0,0,0,0,0}};
  auto zero=brakeBoxUpperB3(lever,0.,a,vmax,0.);
  auto one=brakeBoxUpperB3(lever,1.,a,vmax,0.);
  if(zero.total_m>1e-15||std::abs(one.total_m-1./6.)>1e-14)return 2;
  std::cout<<"10000 capped-motion samples covered; maximum sample/bound="<<worst
           <<"; exact single-axis and zero-speed cases passed"<<std::endl;
}
