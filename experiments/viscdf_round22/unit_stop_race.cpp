// Component stress test only. Full ROS output-chain qualification is separate.
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <care_velocity_controller/expiring_velocity_core.hpp>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

extern "C" int run_s3_unit_trial(const char*path,void(*trip)(std::uint64_t),
                                std::int64_t offset_ns,int smoothing,int queued) {
  using Gate=care_velocity_controller::SharedStopLatch;
  using Core=care_velocity_controller::ExpiringVelocityCore;
  std::atomic<int> ready{0};std::atomic<std::uint64_t> start{0};std::atomic<int> errors{0};
  std::vector<std::thread> threads;
  for(int stage:{1,2,4})threads.emplace_back([&,stage](){
    try {
      Gate latch(path,true);Core core;core.velocity_limits.fill(2.);core.start(100.);
      core.output.fill(.2);++ready;
      while(!start.load())std::this_thread::yield();
      const std::uint64_t began=start.load();const int period=stage==4?1:10;
      for(int tick=0;tick<=60;tick+=period) {
        std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(began+tick*1000000ULL)));
        const double sim=100.+tick*.001;
        auto guard=latch.guard();Core::Command command;command.valid=true;
        command.ingress=tick+1;command.sequence=tick+1;command.stamp=sim;
        command.velocity.fill(smoothing?.4+.02*std::sin(tick*.2):.4);
        if(guard->latched()) {
          core.externalStop(sim);
          if(queued)guard->record(stage,Gate::SUPPRESSED,std::uint64_t(sim*1e9),command.velocity);
        }
        core.update(sim,period*.001,command,false,core.output);
        guard->record(stage,guard->latched()?Gate::BRAKE:Gate::NOMINAL,std::uint64_t(sim*1e9),core.output);
      }
    }catch(...){++errors;}
  });
  while(ready.load()!=3)std::this_thread::yield();
  const auto began=Gate::monotonicNs()+1000000ULL;start.store(began);
  const auto target=began+20000000ULL+offset_ns;
  std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(target)));
  trip(began);
  for(auto& t:threads)t.join();
  return errors.load();
}
