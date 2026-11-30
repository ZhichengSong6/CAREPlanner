#pragma once

namespace care_confidence_map {

struct RayFreeProvenance {
  enum : unsigned char { finite = 1, no_return = 2 };
  double last_finite = -1.;
  bool only_no_return = false;

  void occupied() { *this = RayFreeProvenance{}; }

  void free(unsigned char evidence, double now, double lifetime) {
    if (evidence & finite) last_finite = now;
    only_no_return = (evidence & no_return) && !finiteAt(now, lifetime);
  }

  bool finiteAt(double now, double lifetime) const {
    return last_finite >= 0. && now >= last_finite && now - last_finite < lifetime;
  }

  bool dependsOnNoReturn(double now, double lifetime) const {
    return only_no_return || !finiteAt(now, lifetime);
  }
};

}  // namespace care_confidence_map
