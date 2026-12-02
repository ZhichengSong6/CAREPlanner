#include "care_confidence_map/snapshot_receipt.hpp"
#include <cassert>
#include <cmath>
int main(){
  std::string a,b;float first=.5f,second=std::nextafter(first,1.f);
  care_confidence_map::receiptScalar(a,first);care_confidence_map::receiptScalar(b,second);
  assert(a!=b);assert(care_confidence_map::receiptHash(a)!=care_confidence_map::receiptHash(b));
  assert(care_confidence_map::receiptHash(a).size()==64);
  // A diagnostic hash reads copies only, preserving the exact control inputs.
  assert(first==.5f);assert(second==std::nextafter(.5f,1.f));
}
