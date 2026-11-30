#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <sys/stat.h>

namespace care_sim_brake {

using Joints = std::array<double, 7>;
constexpr double ramp_s = .050;

inline bool simulatorOnly(bool requested, bool simulated_clock, const char* running,
                          const char* installed="/usr/bin/gzserver") {
  struct stat actual{}, known{};
  return requested && simulated_clock && ::stat(running,&actual)==0 && ::stat(installed,&known)==0 &&
      S_ISREG(actual.st_mode) && actual.st_dev==known.st_dev && actual.st_ino==known.st_ino;
}

inline std::uint64_t parseOwner(const std::string& tag, const char* prefix) {
  const std::string head(prefix);
  if (tag.compare(0, head.size(), head) || tag.size() == head.size()) return 0;
  std::uint64_t result = 0;
  for (std::size_t i = head.size(); i < tag.size(); ++i) {
    const char c = tag[i];
    if (c < '0' || c > '9' || result > (UINT64_MAX - (c - '0')) / 10) return 0;
    result = result * 10 + (c - '0');
  }
  return result;
}

constexpr const char* stop_tag = "care_sim_hard_stop_v1/";
constexpr const char* motion_tag = "care_sim_motion_v1/";

inline bool receiptIdentity(const std::string& tag,std::uint64_t& owner,std::uint64_t& applied_ns) {
  const auto cut=tag.rfind('/');
  if(cut==std::string::npos) return false;
  owner=parseOwner(tag.substr(0,cut),"care_sim_hard_curve_v1/");
  applied_ns=parseOwner(tag.substr(cut+1),"");
  return owner && applied_ns;
}

struct Scalar {
  double q = 0., v = 0., a = 0.;
  Scalar after(double dt, double jerk) const {
    return {q + dt*(v + dt*(.5*a + dt*jerk/6.)),
            v + dt*(a + .5*dt*jerk), a + dt*jerk};
  }
};

// Four analytic pieces. First match the actually applied acceleration. If that
// acceleration cannot be unwound without reversing, retain the existing brake.
struct AxisStop {
  Scalar start;
  std::array<double, 4> durations{}, jerks{};
  bool make(Scalar initial, double bound, double speed_limit, double lower, double upper) {
    start = initial;
    if (!std::isfinite(start.q) || !std::isfinite(start.v) || !std::isfinite(start.a) ||
        !std::isfinite(bound) || !std::isfinite(speed_limit) || !std::isfinite(lower) ||
        !std::isfinite(upper) || !(bound > 0. && speed_limit > 0. && lower < upper) ||
        std::abs(start.a) > bound + 1e-9 || start.q < lower || start.q > upper) return false;
    const double jerk = bound / ramp_s;
    durations[0] = std::abs(start.a) / jerk;
    jerks[0] = start.a == 0. ? 0. : -std::copysign(jerk, start.a);
    const Scalar neutral = start.after(durations[0], jerks[0]);
    if (std::abs(start.v) > speed_limit || std::abs(neutral.v) > speed_limit ||
        neutral.v * start.v < -1e-16 || (std::abs(start.v) < 1e-12 && std::abs(start.a) > 1e-9)) return false;
    const double rise = std::min(ramp_s, std::sqrt(std::abs(neutral.v)/jerk));
    const double plateau = std::max(0., std::abs(neutral.v)/bound - rise);
    durations[1] = durations[3] = rise;
    durations[2] = plateau;
    jerks[1] = -std::copysign(jerk, neutral.v);
    jerks[2] = 0.;
    jerks[3] = -jerks[1];
    const Scalar last = at(durations[0]+2.*rise+plateau+1.e-9);
    return std::abs(last.v)<1e-8 && std::abs(last.a)<1e-8 && last.q>=lower && last.q<=upper;
  }
  Scalar at(double t) const {
    Scalar point = start;
    for (std::size_t i=0; i<durations.size(); ++i) {
      const double dt = std::min(std::max(0., t), durations[i]);
      point = point.after(dt, jerks[i]);
      t -= dt;
    }
    return point;
  }
};

struct Sample { Joints q{}, v{}, a{}; };
struct Knot { std::int64_t offset_ns=0; Sample state; };

// Motor update and supervisor both interpolate these same nanosecond knots.
// Encoding a knot rounds its switch by at most half a nanosecond.
struct Reference {
  static constexpr std::size_t capacity = 1 + 4*7;
  std::array<Knot, capacity> knots{};
  std::size_t count = 0;
  bool make(const Sample& initial, const Joints& configured_accel, double fraction,
            const Joints& limits, const Joints& lower, const Joints& upper) {
    count=0;
    if (fraction!=.5 && fraction!=.8) return false;
    std::array<AxisStop,7> axes{};
    std::array<std::int64_t,capacity> times{};
    std::size_t n = 1;
    for (std::size_t j=0; j<7; ++j) {
      if (!axes[j].make({initial.q[j],initial.v[j],initial.a[j]}, fraction*configured_accel[j],
                        limits[j], lower[j], upper[j])) return false;
      double t=0.;
      for (double duration:axes[j].durations) {
        t+=duration;
        times[n++]=std::llround(1.e9*t);
      }
    }
    std::sort(times.begin(), times.end());
    n=std::unique(times.begin(),times.end())-times.begin();
    for (std::size_t k=0; k<n; ++k) {
      Knot& knot=knots[k]; knot.offset_ns=times[k];
      for (std::size_t j=0; j<7; ++j) {
        const auto x=axes[j].at(times[k]*1e-9);
        knot.state.q[j]=x.q; knot.state.v[j]=k+1==n?0.:x.v; knot.state.a[j]=k+1==n?0.:x.a;
      }
    }
    count=n;
    return true;
  }
  Sample at(std::int64_t t) const {
    if (!count) return Sample{};
    if (t<=0) return knots[0].state;
    std::size_t k=1;
    while(k<count && t>=knots[k].offset_ns) ++k;
    if(k==count) return knots[count-1].state;
    const auto& lo=knots[k-1]; const auto& hi=knots[k];
    const double segment=(hi.offset_ns-lo.offset_ns)*1e-9, dt=(t-lo.offset_ns)*1e-9;
    Sample sample;
    for(std::size_t j=0; j<7; ++j) {
      const Scalar start{lo.state.q[j],lo.state.v[j],lo.state.a[j]};
      auto s=start.after(dt,(hi.state.a[j]-lo.state.a[j])/segment);
      sample.q[j]=s.q; sample.v[j]=s.v; sample.a[j]=s.a;
    }
    return sample;
  }
};
}  // namespace care_sim_brake
