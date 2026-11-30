#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <set>
#include <utility>

namespace care_collision_cdf {

// A request reserves its position before assembling pairs. Submitted GPU work
// cannot be interrupted; the next complete socket transaction follows this order.
class GcdfReviewPriority {
 public:
  enum Rank { FINAL = 0, EXECUTION = 1, LOCAL = 2, BULK = 3 };

  class Ticket {
   public:
    Ticket(GcdfReviewPriority& lane, Rank rank) : lane_(lane) {
      std::lock_guard<std::mutex> lock(lane_.mu_);
      key_ = {rank, ++lane_.sequence_};
      waiting_ahead = lane_.waiting_.size();
      gpu_active = lane_.busy_;
      lane_.waiting_.insert(key_);
    }
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    ~Ticket() { finish(); }

    void acquire() {
      std::unique_lock<std::mutex> lock(lane_.mu_);
      lane_.changed_.wait(lock, [&] {
        return !lane_.busy_ && !lane_.waiting_.empty() && *lane_.waiting_.begin() == key_;
      });
      lane_.waiting_.erase(key_);
      waiting_at_start = lane_.waiting_.size();
      lane_.busy_ = active_ = true;
    }

    void finish() {
      std::lock_guard<std::mutex> lock(lane_.mu_);
      if (ended_) return;
      if (active_) lane_.busy_ = false;
      else lane_.waiting_.erase(key_);
      ended_ = true;
      lane_.changed_.notify_all();
    }
    std::uint64_t id() const { return key_.second; }
    std::size_t waiting_ahead = 0, waiting_at_start = 0;
    bool gpu_active = false;

   private:
    GcdfReviewPriority& lane_;
    std::pair<Rank, std::uint64_t> key_;
    bool active_ = false, ended_ = false;
  };

 private:
  std::mutex mu_;
  std::condition_variable changed_;
  std::set<std::pair<Rank, std::uint64_t>> waiting_;
  std::uint64_t sequence_ = 0;
  bool busy_ = false;
};
}  // namespace care_collision_cdf
