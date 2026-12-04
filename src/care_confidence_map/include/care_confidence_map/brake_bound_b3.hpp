#pragma once
// Round22 shared B3 construction/monitor bound. Not enabled by inclusion.
// e(origin) is deliberately absent: r=h+e+s accounts for it exactly once.
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace care_confidence_map {
struct BrakeBoxBound {
  double delay_m = 0.;
  double braking_m = 0.;
  double total_m = 0.;
  std::array<double, 7> initial_abs_dq{};
};

inline BrakeBoxBound brakeBoxUpperB3(const std::array<double,7>& lever,
                                    double speed_upper_mps,
                                    const std::array<double,7>& acceleration,
                                    const std::array<double,7>& velocity_limit,
                                    double source_and_response_s) {
  if (!std::isfinite(speed_upper_mps) || speed_upper_mps < 0. ||
      !std::isfinite(source_and_response_s) || source_and_response_s < 0.)
    throw std::invalid_argument("Invalid B3 speed or source/response age");
  std::array<int,7> active{};
  int n=0;
  double maximum=0.;
  for (int j=0;j<7;++j) {
    if (!std::isfinite(lever[j]) || lever[j]<0. ||
        !std::isfinite(acceleration[j]) || acceleration[j]<=0. ||
        !std::isfinite(velocity_limit[j]) || velocity_limit[j]<=0.)
      throw std::invalid_argument("Invalid B3 joint domain");
    maximum+=lever[j]*velocity_limit[j];
    if (lever[j]>0.)active[n++]=j;
  }
  const double budget=std::min(speed_upper_mps,maximum);
  BrakeBoxBound best;
  best.total_m=-1.;
  const auto consider=[&](const std::array<double,7>& initial) {
    BrakeBoxBound value;
    value.initial_abs_dq=initial;
    for (int j=0;j<7;++j) {
      const double a=acceleration[j],u=initial[j],tau=source_and_response_s;
      // Permit worst-case acceleration throughout the source/response age.
      // Not clipping u+a*tau at the velocity cap is a conservative relaxation;
      // it keeps this objective convex. Saturating before vertex enumeration
      // would make parts concave and could miss an interior maximum.
      const double after=u+a*tau;
      value.delay_m+=lever[j]*(u*tau+.5*a*tau*tau);
      value.braking_m+=lever[j]*after*after/(2.*a);
    }
    value.total_m=value.delay_m+value.braking_m;
    if(value.total_m>best.total_m)best=value;
  };
  if(!n){best.total_m=0.;return best;}
  // A convex increasing objective over a joint box clipped by one weighted
  // speed constraint reaches its maximum at a vertex: all but at most one
  // active joint are at a box endpoint. Enumerate all those vertices.
  for(unsigned mask=0;mask<(1u<<n);++mask) {
    std::array<double,7> initial{};
    double used=0.;
    for(int k=0;k<n;++k){int j=active[k];initial[j]=(mask&(1u<<k))?velocity_limit[j]:0.;used+=initial[j]*lever[j];}
    if(used<=budget)consider(initial);
    for(int k=0;k<n;++k) {
      int j=active[k];double u=(budget-used+initial[j]*lever[j])/lever[j];
      if(u>=-1e-12 && u<=velocity_limit[j]+1e-12) {
        auto candidate=initial;candidate[j]=std::min(velocity_limit[j],std::max(0.,u));consider(candidate);
      }
    }
  }
  if(best.total_m<0.)throw std::runtime_error("Empty B3 joint box");
  // Outward rounding at the C++ interface, independent of table rounding.
  best.total_m=std::nextafter(best.total_m,std::numeric_limits<double>::infinity());
  return best;
}
} // namespace care_confidence_map
