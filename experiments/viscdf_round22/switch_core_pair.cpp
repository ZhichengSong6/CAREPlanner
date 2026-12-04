// The two real native policies, differing only in their namespace here.
#define care_velocity_controller frozen_velocity_controller
#include CARE_F0_CORE
#undef care_velocity_controller
#include <care_velocity_controller/expiring_velocity_core.hpp>
#include <cstring>
extern "C" int replay_native_core_pair(const double* rows,int n,double* out) {
  frozen_velocity_controller::ExpiringVelocityCore a;
  care_velocity_controller::ExpiringVelocityCore b;
  if(n<1)return -1;a.start(rows[0]);b.start(rows[0]);int mismatches=0;
  for(int i=0;i<n;++i){const auto* x=rows+21*i;
    frozen_velocity_controller::ExpiringVelocityCore::Command ca;
    care_velocity_controller::ExpiringVelocityCore::Command cb;
    ca.stamp=cb.stamp=x[2];ca.sequence=cb.sequence=x[3];ca.ingress=cb.ingress=x[4];ca.valid=cb.valid=x[5]!=0.;
    std::array<double,7> measured{};
    for(int j=0;j<7;++j){ca.velocity[j]=cb.velocity[j]=x[6+j];measured[j]=x[13+j];}
    a.update(x[0],x[1],ca,x[20]!=0.,measured);b.update(x[0],x[1],cb,x[20]!=0.,measured);
    bool equal=a.output==b.output && int(a.mode)==int(b.mode) && a.clock_fault==b.clock_fault &&
      a.command_stamp==b.command_stamp && a.fault_stamp==b.fault_stamp && a.stopped_stamp==b.stopped_stamp &&
      a.command_sequence==b.command_sequence && a.rejected==b.rejected && a.rearm_successes==b.rearm_successes && a.rearm_rejections==b.rearm_rejections;
    mismatches+=!equal;out[10*i]=equal;out[10*i+1]=int(a.mode);out[10*i+2]=a.rejected;
    for(int j=0;j<7;++j)out[10*i+3+j]=a.output[j];
  }return mismatches;
}
