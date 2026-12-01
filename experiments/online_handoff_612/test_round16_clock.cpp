#include <care_confidence_map/evidence_clock_barrier.hpp>
#include <cassert>
#include <cmath>
#include <initializer_list>
int main() {
  for(double rtf:{.5,1.}) {
    double wall=0.;
    auto t=care_confidence_map::orderedEvidenceClock(5000000,
      [&]{return std::uint64_t(wall*rtf*1e9);},[&]{return wall;},[&]{wall+=.0002;});
    assert(t>=5000000 && t<5210000 && wall<=.0201);
  }
  double wall=0.;
  auto t=care_confidence_map::orderedEvidenceClock(1,
      []{return std::uint64_t(0);},[&]{return wall;},[&]{wall+=.0002;});
  assert(t==0 && wall>=.020);
}
