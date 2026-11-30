#pragma once

#include <atomic>
#include <chrono>
#include <utility>
#include <ros/callback_queue.h>
#include <ros/time.h>

namespace care_collision_cdf {

// Read the middleware wait for the one private bulk-service callback queue.
// An in-flight GPU request and a callback waiting on this queue are distinct.
class GcdfBulkCallbackQueue : public ros::CallbackQueue {
 public:
  ~GcdfBulkCallbackQueue() override { disable(); clear(); }
  struct Arrival {
    std::chrono::steady_clock::time_point wall;
    ros::Time ros;
    std::size_t queued_before;
  };
  static const Arrival* current() { return active(); }
  void addCallback(const ros::CallbackInterfacePtr& cb, uint64_t owner = 0) override {
    ros::CallbackQueue::addCallback(ros::CallbackInterfacePtr(new Entry(*this, cb)), owner);
  }

 private:
  static const Arrival*& active() {
    static thread_local const Arrival* item = nullptr;
    return item;
  }
  class Entry : public ros::CallbackInterface {
   public:
    Entry(GcdfBulkCallbackQueue& q, ros::CallbackInterfacePtr source)
        : queue_(q), source_(std::move(source)),
          arrival_{std::chrono::steady_clock::now(), ros::Time::now(), q.pending_.fetch_add(1)} {}
    ~Entry() override { if (pending_) --queue_.pending_; }
    bool ready() override { return source_->ready(); }
    CallResult call() override {
      --queue_.pending_;
      pending_ = false;
      active() = &arrival_;
      struct Reset { ~Reset() { active() = nullptr; } } reset;
      const auto result = source_->call();
      if (result == TryAgain) {
        ++queue_.pending_;
        pending_ = true;
      }
      return result;
    }

   private:
    GcdfBulkCallbackQueue& queue_;
    ros::CallbackInterfacePtr source_;
    Arrival arrival_;
    bool pending_ = true;
  };
  std::atomic<std::size_t> pending_{0};
};
}  // namespace care_collision_cdf
