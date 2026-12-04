#pragma once
// Cross-process stop linearization. Disabled unless CARE_STOP_OUTPUT_LATCH=true.
// There is intentionally no reset API. Each enrolled window owns a new file.
#include <array>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/file.h>
#include <time.h>
#include <unistd.h>

namespace care_velocity_controller {
class SharedStopLatch {
 public:
  enum Kind : std::uint64_t { NOMINAL=1, BRAKE=2, HOLD=3, SUPPRESSED=4, TRIP=5 };
  using Words=std::array<std::uint64_t,26>;
  static constexpr std::uint64_t MAGIC=0x4341524553545031ULL;
  static std::uint64_t monotonicNs() {
    timespec t{};if(clock_gettime(CLOCK_MONOTONIC,&t))throw std::runtime_error("Stop clock unavailable");
    return std::uint64_t(t.tv_sec)*1000000000ULL+t.tv_nsec;
  }
  class Guard {
   public:
    explicit Guard(SharedStopLatch& owner):owner_(owner),local_(owner.mutex_) {
      while(flock(owner_.fd_,LOCK_EX))if(errno!=EINTR)throw std::runtime_error("Stop lock unavailable");
      locked_=true;
      if(pread(owner_.fd_,words_.data(),sizeof(words_),0)!=ssize_t(sizeof(words_)) || words_[0]!=MAGIC || words_[1]!=1) {
        // Corruption is a stop, never permission to consume a queued command.
        words_.fill(0);words_[0]=MAGIC;words_[1]=1;words_[2]=1;words_[24]=1;
      }
    }
    ~Guard(){if(locked_)flock(owner_.fd_,LOCK_UN);}
    Guard(const Guard&)=delete;Guard& operator=(const Guard&)=delete;
    bool latched()const{return words_[2]!=0;}
    const Words& words()const{return words_;}
    // Compute the threshold predicate and write its latch in this SAME
    // critical section. Negative results may be published only after return.
    bool tripIfBelow(double predicted,double h,std::uint64_t sim_ns,std::uint64_t owner) {
      const auto decision=monotonicNs();
      const bool negative=!std::isfinite(predicted)||!std::isfinite(h)||predicted<h;
      if(negative&&!latched()) {
        words_[2]=1;words_[3]=owner;words_[4]=decision;words_[6]=sim_ns;persist();
        words_[5]=monotonicNs();persist();
        record(0,TRIP,sim_ns,{});
      }
      return negative;
    }
    void record(std::uint64_t stage,Kind kind,std::uint64_t sim_ns,const std::array<double,7>& velocity) {
      const auto now=monotonicNs();
      if(latched()&&kind==NOMINAL){++words_[24];words_[25]=sim_ns;}
      if(latched()&&(kind==BRAKE||kind==HOLD)&&stage<8&&!words_[8+stage]) {
        words_[8+stage]=now;words_[16+stage]=sim_ns;
      }
      struct Event {std::uint64_t seq,mono,sim,stage,kind,latched,owner,latch_mono;double velocity[7];};
      static_assert(sizeof(Event)==120,"Python/C++ stop event wire mismatch");
      Event event{++words_[7],now,sim_ns,stage,std::uint64_t(kind),words_[2],words_[3],words_[5],{}};
      std::copy(velocity.begin(),velocity.end(),event.velocity);persist();
      const char* bytes=reinterpret_cast<const char*>(&event);std::size_t left=sizeof(event);
      while(left){const auto n=write(owner_.trace_,bytes,left);if(n<0&&errno==EINTR)continue;
        if(n<=0)throw std::runtime_error("Stop event write failed");
        bytes+=n;left-=n;
      }
    }
   private:
    void persist(){if(pwrite(owner_.fd_,words_.data(),sizeof(words_),0)!=ssize_t(sizeof(words_)))
      throw std::runtime_error("Stop latch write failed");}
    SharedStopLatch& owner_;std::unique_lock<std::mutex> local_;Words words_{};bool locked_=false;
  };
  explicit SharedStopLatch(const std::string& path="",bool force=false) {
    const char* flag=std::getenv("CARE_STOP_OUTPUT_LATCH");
    enabled_=force||(flag&&std::string(flag)=="true");if(!enabled_)return;
    const char* env=std::getenv("CARE_STOP_LATCH_FILE");path_=path.empty()?(env?env:""):path;
    if(path_.empty())throw std::runtime_error("Enabled stop latch needs an enrolled file");
    fd_=open(path_.c_str(),O_RDWR|O_CLOEXEC);if(fd_<0)throw std::runtime_error("Cannot open enrolled stop latch");
    trace_=open((path_+".events.bin").c_str(),O_WRONLY|O_APPEND|O_CREAT|O_CLOEXEC,0600);
    if(trace_<0){close(fd_);throw std::runtime_error("Cannot open stop evidence stream");}
  }
  ~SharedStopLatch(){if(fd_>=0)close(fd_);if(trace_>=0)close(trace_);}
  bool enabled()const{return enabled_;}
  std::unique_ptr<Guard> guard(){return enabled_?std::unique_ptr<Guard>(new Guard(*this)):nullptr;}
  static SharedStopLatch& instance(){static SharedStopLatch value;return value;}
 private:
  bool enabled_=false;int fd_=-1,trace_=-1;std::string path_;std::mutex mutex_;
};
} // namespace care_velocity_controller
