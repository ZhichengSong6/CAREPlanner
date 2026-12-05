#pragma once
// Single TB1 command-history/state-age/discrete-brake trajectory function.
// This is a candidate model. No fitted e or qualified latency is embedded.
// Production signoff/audit/monitor must call this same implementation.
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace care_tb1 {
using Joint=std::array<double,7>;
struct Command {std::int64_t effective_ns;Joint velocity;};
struct State {std::int64_t stamp_ns;Joint q,dq;};
struct Parameters {
  std::int64_t latency_ns=20000000; // UNIT-TEST CANDIDATE ONLY; replace from measured max+10ms.
  std::int64_t maximum_state_age_ns=50000000,limiter_period_ns=10000000,sample_period_ns=1000000,hold_ns=50000000;
  Joint acceleration{{3.,3.,4.,4.,6.,6.,6.}},velocity_limit{{2.,2.,2.,2.,2.5,2.5,2.5}};
};
struct Sample {std::int64_t stamp_ns;Joint q,command;};
struct Prediction {Joint decision_q{},decision_command{};std::int64_t state_age_ns=0,brake_start_ns=0,zero_command_ns=0;std::vector<Sample> samples;};

inline Prediction predict(const State& state,std::int64_t decision_ns,
    const std::vector<Command>& continuation,const Parameters& p) {
  if(p.latency_ns<0||p.maximum_state_age_ns<0||p.limiter_period_ns<=0||p.sample_period_ns<=0||p.hold_ns<0||
      state.stamp_ns<0||decision_ns<state.stamp_ns||decision_ns-state.stamp_ns>p.maximum_state_age_ns)
    throw std::runtime_error("TB1 absent/future/stale state or invalid periods");
  if(continuation.empty()||continuation.front().effective_ns>state.stamp_ns)
    throw std::runtime_error("TB1 missing issued-command history covering measured state");
  for(std::size_t j=0;j<7;++j)if(!std::isfinite(state.q[j])||!std::isfinite(state.dq[j])||
      !std::isfinite(p.acceleration[j])||p.acceleration[j]<=0||!std::isfinite(p.velocity_limit[j])||p.velocity_limit[j]<=0)
    throw std::runtime_error("TB1 invalid state/control domain");
  for(std::size_t i=0;i<continuation.size();++i){
    if(i&&continuation[i].effective_ns<=continuation[i-1].effective_ns)throw std::runtime_error("TB1 nonmonotone command history");
    for(std::size_t j=0;j<7;++j)if(!std::isfinite(continuation[i].velocity[j])||std::abs(continuation[i].velocity[j])>p.velocity_limit[j]+1e-12)
      throw std::runtime_error("TB1 command exceeds frozen velocity domain");
  }
  Prediction out;out.state_age_ns=decision_ns-state.stamp_ns;out.brake_start_ns=decision_ns+p.latency_ns;
  auto t=state.stamp_ns;Joint q=state.q,v{};std::size_t index=0;bool braking=false,captured=false;
  auto next_sample=decision_ns;std::int64_t next_tick=out.brake_start_ns,end=-1;
  const auto deadline=out.brake_start_ns+5000000000LL+p.hold_ns;
  while(t<=deadline){
    if(!braking){
      while(index+1<continuation.size()&&continuation[index+1].effective_ns<=t)++index;
      v=continuation[index].velocity;
      if(t>=decision_ns&&!captured){out.decision_q=q;out.decision_command=v;captured=true;}
      if(t>=out.brake_start_ns)braking=true;
    }
    if(braking&&t>=next_tick){
      bool stopped=true;
      for(std::size_t j=0;j<7;++j){
        v[j]=std::copysign(std::max(0.,std::abs(v[j])-p.acceleration[j]*double(p.limiter_period_ns)*1e-9),v[j]);
        stopped=stopped&&(v[j]==0.);
      }
      next_tick+=p.limiter_period_ns;
      if(stopped&&end<0){out.zero_command_ns=t;end=t+p.hold_ns;}
    }
    if(t>=decision_ns&&t==next_sample){out.samples.push_back(Sample{t,q,v});next_sample+=p.sample_period_ns;}
    if(end>=0&&t>=end){
      if(out.samples.empty()||out.samples.back().stamp_ns!=t)out.samples.push_back(Sample{t,q,v});
      return out;
    }
    auto next=t+p.sample_period_ns;
    if(t<decision_ns)next=std::min(next,decision_ns);
    else next=std::min(next,next_sample);
    if(!braking){next=std::min(next,out.brake_start_ns);if(index+1<continuation.size())next=std::min(next,continuation[index+1].effective_ns);}
    else next=std::min(next,next_tick);
    if(end>=0)next=std::min(next,end);
    if(next<=t)throw std::runtime_error("TB1 invalid integration event ordering");
    for(std::size_t j=0;j<7;++j)q[j]+=v[j]*double(next-t)*1e-9;
    t=next;
  }
  throw std::runtime_error("TB1 did not reach zero command within horizon");
}
}
