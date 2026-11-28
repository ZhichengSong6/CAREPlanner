#include "egocentric_arm_planner/local_observation_chain.hpp"
#include "egocentric_arm_planner/replacement_commit_budget.hpp"
#include <cassert>
#include <iostream>

using namespace egocentric_arm_planner;
using Chain=LocalObservationChain;

namespace {
const ReplacementLeaseIdentity lease{4,7,19,"care_obs_v1_held","1/obligation/8",false};
const Chain::Key key{4,7,19,8,"care_obs_v1_held",{10,12,9}};

Chain::Step proposal(unsigned number) {
  Chain::Step s;s.number=number;s.sensor=6;s.mask.fill(1.);
  s.seed_stamp=20;s.target[2]=.049;s.start=-.100;s.target_margin=-.090;return s;
}

void eligibility() {
  auto s=proposal(1);assert(s.valid());
  s.target_margin=-.0951;assert(!s.valid());
  s.start=-.024;s.target_margin=-.020;assert(!s.valid());
  s.start=-.200;assert(!s.valid());
  s.full_fov=true;assert(s.valid());
  s.target[2]=.05001;assert(!s.valid());
  s.target[2]=.04;s.mask[2]=0;assert(!s.valid());
  s.mask[2]=1.;s.start=std::numeric_limits<double>::infinity();assert(!s.valid());
  Chain::Fields f{{"q","1,2,3,"},{"negative","-1"},{"cell","3,4,5"}};
  Chain::Cell idx;unsigned count=0;
  assert(!Chain::field(f,"negative",count));assert(!Chain::csv(f,"q",idx));assert(Chain::csv(f,"cell",idx));
}

void ownership() {
  Chain c;auto wrong=key;wrong.token="care_obs_v1_other";
  assert(!c.bind(wrong,lease,21));assert(c.bind(key,lease,21));
  wrong=key;wrong.obligation++;assert(!c.accept(wrong,proposal(1)));
  wrong=key;wrong.cell[0]++;assert(!c.accept(wrong,proposal(1)));
  assert(!c.accept(key,proposal(2)));assert(c.accept(key,proposal(1)));
  assert(!c.accept(key,proposal(1)));c.plan=31;
  assert(!c.publish(32,101));assert(c.publish(31,101));
  assert(!c.certified(100,150,201));assert(!c.delivered(200));
  assert(!c.certified(101,150,201));assert(c.delivered(201));
  assert(!c.delivered(201));assert(!c.finish(999,400));assert(!c.finish(201,199));
  assert(c.finish(201,241));assert(c.feedback(240,-.090,{}).empty());
  assert(c.feedback(243,-.090,{})=="ready");
  auto other=proposal(2);other.sensor=1;assert(!c.accept(key,other));
}

void oneDebit() {
  Chain c;ReplacementCommitBudget ledger;
  assert(c.bind(key,lease,20));
  assert(ledger.remaining(lease.lineage)==5);
  for(unsigned n=1;n<=6;++n) {
    assert(c.accept(key,proposal(n)));c.plan=30+n;
    assert(c.publish(30+n,100+n));
    unsigned long long raw=100+n,audit=150+n,execution=200+n;
    if(!c.first_committed)assert(ledger.publishedChainFirst(lease,c.plan,raw));
    assert(!ledger.certified(raw,audit,execution));assert(!c.certified(raw,audit,execution));
    assert(ledger.remaining(lease.lineage)==(n==1 ? 5:4));
    const auto debit=ledger.executedMessage(execution);assert(bool(debit)==(n==1));
    assert(c.delivered(execution));assert(ledger.remaining(lease.lineage)==4);
    assert(!ledger.certified(raw,audit,execution));assert(!ledger.executedMessage(execution));
    assert(!ledger.publishedChainFirst(lease,c.plan,1000+n));assert(c.finish(execution,250+n));
    assert(c.feedback(300+n,-.090,{})==(n==6?"step_limit":"ready"));
  }
  assert(!c.accept(key,proposal(7)));assert(ledger.remaining(lease.lineage)==4);
  ReplacementCommitBudget none;
  assert(none.publishedChainFirst(lease,31,101));assert(!none.executedMessage(301));
  none.rejected(101);assert(!none.certified(101,201,301));assert(none.remaining(lease.lineage)==5);
}

void actualSmallGains() {
  Chain c;assert(c.bind(key,lease,20));
  const double measured[]={-.097,-.090,-.098,-.097};
  for(unsigned n=1;n<=4;++n) {
    assert(c.accept(key,proposal(n)));c.plan=n;assert(c.publish(n,100+n));
    assert(!c.delivered(200+n));assert(c.certified(100+n,150+n,200+n));assert(c.finish(200+n,250+n));
    assert(c.feedback(251+n,measured[n-1],{})==(n==4?"two_small_gains":"ready"));
  }
}

void sourceEcho() {
  Chain c;assert(c.bind(key,lease,20));assert(c.accept(key,proposal(1)));
  Chain::Rays r;r.all=30;r.selected=15;r.free=2;r.selected_free=1;
  assert(!c.endpoint(30,31,r));r.hits=1;assert(c.endpoint(30,31,r));
  assert(!c.endpoint(19,31,r));assert(!c.endpoint(32,31,r));
  r.selected_hits=2;assert(!c.endpoint(30,31,r));
}
}

int main() {
  eligibility();ownership();oneDebit();actualSmallGains();sourceEcho();
  std::cout<<"PASS 5 D4 native chain cases\n";
}

