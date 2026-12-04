#pragma once
// Passive producer-side timing. OFF means no clock read, file or serialization.
// Wire: eight little-endian uint64 (seq, begin, end, sim, stage, kind, owner,
// pid), then seven IEEE754 binary64 joint velocities. Exactly 120 bytes.
// Kinds1/2/3 identify native nominal/brake/hold branches; kind8 is forwarding
// with upstream provenance still to be correlated, never proof of safe origin.
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <array>
#include <cstdlib>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <unistd.h>

namespace care_velocity_controller {
class CommandAudit {
 public:
  static bool enabled(){static const bool on=[](){const char* v=std::getenv("CARE_COMMAND_AUDIT_LOG");return v&&std::string(v)=="true";}();return on;}
  static std::uint64_t begin(){return enabled()?SharedStopLatch::monotonicNs():0;}
  template<class Values>
  static void record(std::uint64_t began,std::uint64_t sim,std::uint64_t stage,
                     std::uint64_t kind,std::uint64_t owner,const Values& values){
    if(!began)return;
    const auto end=SharedStopLatch::monotonicNs();
    auto& log=instance();std::lock_guard<std::mutex> lock(log.mutex_);
    struct Row {std::uint64_t seq,begin,end,sim,stage,kind,owner,pid;double velocity[7];};
    static_assert(sizeof(Row)==120,"Command audit wire changed");
    Row row{++log.seq_,began,end,sim,stage,kind,owner,std::uint64_t(getpid()),{}};
    for(std::size_t i=0;i<7&&i<values.size();++i)row.velocity[i]=values[i];
    const char* p=reinterpret_cast<const char*>(&row);std::size_t remaining=sizeof(row);
    while(remaining){const auto n=write(log.fd_,p,remaining);if(n<0&&errno==EINTR)continue;
      if(n<=0)throw std::runtime_error("Emitter evidence write failed");
      p+=n;remaining-=n;}
  }
 private:
  static CommandAudit& instance(){static CommandAudit value;return value;}
  CommandAudit(){const char* folder=std::getenv("CARE_COMMAND_AUDIT_DIR");
    if(!folder||!*folder)throw std::runtime_error("Emitter audit requires enrolled directory");
    const auto name=std::string(folder)+"/commands_cpp_"+std::to_string(getpid())+".bin";
    fd_=open(name.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if(fd_<0)throw std::runtime_error("Cannot create emitter audit");}
  ~CommandAudit(){if(fd_>=0)close(fd_);}
  int fd_=-1;std::uint64_t seq_=0;std::mutex mutex_;
};
}
