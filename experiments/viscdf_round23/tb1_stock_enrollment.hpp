#pragma once
// Formal runs bind one immutable latch path. Only the explicitly enabled
// calibration enrollment protocol can bind a fresh trial after physical rest.
// It never resets, rewrites or removes a previous trial's latch.
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <algorithm>
#include <array>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <cstdlib>
#include <vector>

namespace care_tb1 {
using StopLatch=care_velocity_controller::SharedStopLatch;
inline std::recursive_mutex& outputMutex(){static std::recursive_mutex value;return value;}
struct OutputEnrollment {
  std::unique_ptr<StopLatch> trial;
  std::string path;
  std::uint64_t physical_ns=0,rest_since_ns=0,brake_epoch=0;
  std::array<double,7> previous_brake{};
  void observe(std::uint64_t sim_ns,const std::vector<double>& velocity) {
    physical_ns=sim_ns;
    bool quiet=velocity.size()>=7;
    for(std::size_t j=0;j<velocity.size()&&j<7;++j)quiet=quiet&&std::isfinite(velocity[j])&&std::abs(velocity[j])<.0005;
    if(!quiet)rest_since_ns=0;else if(!rest_since_ns)rest_since_ns=sim_ns;
  }
  StopLatch& active() {
    const char* flag=std::getenv("CARE_STOP_OUTPUT_LATCH");
    if(!flag||std::string(flag)!="true")return StopLatch::instance();
    const char* pointer=std::getenv("CARE_TB1_BENCH_ENROLLMENT");
    if(!pointer||!*pointer){const char* p=std::getenv("CARE_STOP_LATCH_FILE");path=p?p:"";return StopLatch::instance();}
    const char* root=std::getenv("CARE_TB1_BENCH_ROOT");
    std::ifstream file(pointer);std::string target;std::getline(file,target);
    if(!root||target.rfind(std::string(root)+"/trials/",0)!=0||target.find("..")!=std::string::npos)
      throw std::runtime_error("Invalid private TB1 bench enrollment");
    if(target==path&&trial)return *trial;
    if(trial){
      auto old=trial->guard();
      if(!old->latched()||old->words()[24]||!rest_since_ns||physical_ns-rest_since_ns<50000000ULL)
        throw std::runtime_error("New TB1 trial requires preceding latch and50ms actual physical rest");
    }
    auto fresh=std::unique_ptr<StopLatch>(new StopLatch(target,true));
    {auto check=fresh->guard();
     if(check->latched()||check->words()[7]||check->words()[24])throw std::runtime_error("TB1 enrollment is not fresh");}
    trial=std::move(fresh);path=target;brake_epoch=0;
    std::ofstream receipt(target+".stock_enrolled",std::ios::out|std::ios::trunc);
    receipt<<physical_ns<<" "<<StopLatch::monotonicNs()<<"\n";receipt.flush();
    if(!receipt)throw std::runtime_error("Cannot acknowledge TB1 stock enrollment");
    return *trial;
  }
};
inline OutputEnrollment& outputEnrollment(){static OutputEnrollment value;return value;}
}
