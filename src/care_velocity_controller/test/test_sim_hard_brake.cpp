#include <care_velocity_controller/expiring_velocity_core.hpp>
#include <care_velocity_controller/sim_brake_transport.hpp>
#include <gtest/gtest.h>

using namespace care_sim_brake;

TEST(SimBrake, PositiveSimulatorIdentityAndOwner) {
  EXPECT_TRUE(simulatorOnly(true,true,"/proc/self/exe","/proc/self/exe"));
  EXPECT_FALSE(simulatorOnly(true,true,"/proc/self/exe","/bin/sh"));
  EXPECT_FALSE(simulatorOnly(true,true,"/usr/sbin/ros_control"));
  EXPECT_FALSE(simulatorOnly(true,false,"gzserver"));
  EXPECT_FALSE(simulatorOnly(false,true,"gzserver"));
  EXPECT_EQ(parseOwner("care_sim_hard_stop_v1/123",stop_tag),123u);
  EXPECT_EQ(parseOwner("care_sim_hard_stop_v1/18446744073709551616",stop_tag),0u);
  EXPECT_EQ(parseOwner("care_sim_motion_v1/123",stop_tag),0u);
}

TEST(SimBrake, FractionsAndContinuousJerkWithRealInitialAcceleration) {
  for(double f:{.5,.8}) for(double s:{-1.,1.}) for(double a0:{-.31,0.,.27}) {
    Sample seed;seed.v.fill(s*.37);seed.a.fill(a0);Joints A,V,L,U;
    A.fill(3.);V.fill(2.);L.fill(-3.);U.fill(3.); Reference r;
    ASSERT_TRUE(r.make(seed,A,f,V,L,U));
    trajectory_msgs::JointTrajectory msg;std::vector<std::string> names={"1","2","3","4","5","6","7"};
    writeReference(r,42,1000000000,1001000000,names,msg);Reference monitor;
    ASSERT_TRUE(readReference(msg,names,monitor));EXPECT_DOUBLE_EQ(r.at(0).a[0],a0);
    auto prior=r.at(0);
    for(std::int64_t t=100000;t<r.knots[r.count-1].offset_ns+1000000;t+=100000) {
      const auto m=monitor.at(t),v=r.at(t);
      EXPECT_EQ(m.q,v.q); EXPECT_EQ(m.v,v.v); EXPECT_EQ(m.a,v.a);
      EXPECT_LE(std::abs(v.a[0]),3.*f+1e-7);
      EXPECT_LE(std::abs(v.a[0]-prior.a[0]),.0001*3.*f/ramp_s+1e-6);
      EXPECT_GE(v.v[0]*s,-1e-8); prior=v;
    }
    EXPECT_DOUBLE_EQ(prior.v[0],0.);EXPECT_DOUBLE_EQ(prior.a[0],0.);
  }
}

TEST(SimBrake, NonreversingPositionAndModelLimits) {
  AxisStop a;EXPECT_FALSE(a.make({0.,.0001,-1.2},1.5,2.,-2.,2.));
  EXPECT_FALSE(a.make({.99,.3,0.},1.5,2.,-1.,1.));
  EXPECT_FALSE(a.make({0.,.3,3.},1.5,2.,-2.,2.));
  EXPECT_TRUE(a.make({0.,0.,0.},1.5,2.,-1.,1.));
}

TEST(SimBrake, ScopedStopWaitsForCompatibleAccelerationAndHonorsWatchdog) {
  using Core=care_velocity_controller::ExpiringVelocityCore;
  Core c; auto& g=c.simulated_brake;g.enabled=true;g.acceleration.fill(3.);
  g.speed.fill(2.);g.lower.fill(-2.);g.upper.fill(2.);c.start(1.);
  Core::Command cmd;cmd.valid=true;Joints q{},measured{};double t=1.;
  auto send=[&](std::uint64_t owner,double v,bool stop) {
    t+=.001;cmd.stamp=t;cmd.execution_owner=owner;cmd.monitored_stop=stop;cmd.velocity.fill(v);++cmd.ingress;
    c.update(t,.001,cmd,false,measured,&q);
  };
  for(int i=0;i<150;++i)send(31,.35,false);
  ASSERT_DOUBLE_EQ(c.output[0],.35); send(29,.3,true); EXPECT_EQ(g.owner,0u);
  send(31,.33,true);
  for(int i=0;i<10&&g.owner==0;++i)send(31,.33,true);
  ASSERT_EQ(g.owner,31u);
  for(int i=0;i<40;++i) {
    send(31,.33,true);
    EXPECT_NEAR(c.output[0],g.reference.at(std::llround(t*1e9)-g.start_ns).v[0],1e-12);
  }
  for(int i=0;i<500;++i){t+=.001;c.update(t,.001,cmd,false,measured,&q);}
  EXPECT_EQ(c.mode,Core::LATCHED);EXPECT_EQ(g.owner,0u);EXPECT_DOUBLE_EQ(c.output[0],0.);
  send(77,.35,false);EXPECT_DOUBLE_EQ(c.output[0],0.);
}

TEST(SimBrake, CompletedOwnerNeverResumesResidualLimitedCommands) {
  Governor g;g.enabled=true;g.acceleration.fill(3.);g.speed.fill(2.);
  g.lower.fill(-2.);g.upper.fill(2.);Sample x;x.v.fill(.2);Joints m{},out{};
  g.command(0,true,true,2,false,true,x,m,.001,out);
  ASSERT_TRUE(g.command(1,true,true,2,true,true,x,m,.001,out));
  EXPECT_TRUE(g.command(1000000000,true,true,2,false,true,x,m,.001,out));EXPECT_DOUBLE_EQ(out[0],0.);
  m[0]=.03;EXPECT_TRUE(g.command(1100000000,true,true,3,false,true,x,m,.001,out));
  m.fill(0.);EXPECT_FALSE(g.command(1200000000,true,true,3,false,true,x,m,.001,out));
  EXPECT_EQ(g.active_motion,3u);
}

TEST(SimBrake, PhysicalCommandsBoundJerkAcrossTriggerAndHold) {
  using Core=care_velocity_controller::ExpiringVelocityCore;
  Core c;auto& g=c.simulated_brake;g.enabled=true;g.acceleration.fill(3.);
  g.speed.fill(2.);g.lower.fill(-2.);g.upper.fill(2.);c.start(1.);
  Core::Command cmd;cmd.valid=true;cmd.execution_owner=91;
  Joints q{},measured{};double t=1.,old_v=0.,old_a=0.;
  for(int i=0;i<800;++i) {
    t+=.001;cmd.stamp=t;cmd.monitored_stop=i>=400;
    cmd.velocity.fill(i<400?(.3+.0004*(i-300)):.34);++cmd.ingress;
    c.update(t,.001,cmd,false,measured,&q);
    const auto v=c.output[0];const auto a=(v-old_v)/.001;
    if(i>=400) {
      ASSERT_EQ(g.owner,91u);
      EXPECT_LE(std::abs(a-old_a)/.001,30.+1e-4);
      EXPECT_LE(std::abs(a),1.5+1e-7);
    }
    old_v=v;old_a=a;
  }
  EXPECT_DOUBLE_EQ(c.output[0],0.);
  t+=.03;cmd.stamp=t;++cmd.ingress;c.update(t,.03,cmd,false,measured,&q);
  EXPECT_EQ(c.mode,Core::LATCHED);
}
