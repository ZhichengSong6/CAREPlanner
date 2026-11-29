#include "egocentric_arm_planner/replan_ladder.hpp"
#include "egocentric_arm_planner/replan_input_digest.hpp"
#include <cassert>
using namespace egocentric_arm_planner;

int main() {
  ReplanLadder r;r.bind(1);
  assert(r.refusal(4,10.,87,98,.125) && r.stage==ReplanLadder::LowerSpeed);
  assert(r.speedCap(1.)==.0625 && r.origin_raw==87 && r.origin_audit==98);
  r.plan=7;assert(!r.refusal(4,10.05,89,99,.1));
  assert(r.refusal(7,10.1,90,100,.1) && r.stage==ReplanLadder::ShortHorizon);
  r.plan=8;assert(r.refusal(8,10.2,91,101,.1) && r.stage==ReplanLadder::Observation);
  r.plan=9;assert(r.refusal(9,10.3,92,102,.1) && r.stage==ReplanLadder::Exhausted);
  assert(r.tick(11.299,true,true)==ReplanLadder::None);
  assert(r.tick(11.301,true,true)==ReplanLadder::Restart && r.cycle==2);
  r.served();
  assert(r.tick(12.,true,true)==ReplanLadder::None);
  assert(r.tick(12.999,true,true)==ReplanLadder::None);
  assert(r.tick(13.,true,true)==ReplanLadder::Name && r.stage==ReplanLadder::Idle);
  assert(r.tick(15.,true,true)==ReplanLadder::Escalate && r.stage==ReplanLadder::LowerSpeed);
  r.tick(15.2,false,true);
  assert(r.tick(17.,true,true)==ReplanLadder::None);
  r.bind(2);assert(r.stage==ReplanLadder::Idle && r.origin_raw==0);
  ReplanInputDigest original,changed,copy;
  const Eigen::Vector2d q(0.,.125);
  original.matrix(q);copy.matrix(q);changed.matrix((q*.5).eval());
  assert(original.digest()==copy.digest() && original.digest()!=changed.digest());
}
