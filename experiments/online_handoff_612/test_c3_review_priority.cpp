#include "../../src/care_collision_cdf/src/gcdf_review_priority.hpp"
#include <atomic>
#include <cassert>
#include <mutex>
#include <thread>
#include <vector>

using Lane = care_collision_cdf::GcdfReviewPriority;

int main() {
  Lane q;
  Lane::Ticket in_flight(q, Lane::BULK);
  in_flight.acquire();
  Lane::Ticket next_bulk(q, Lane::BULK), first_final(q, Lane::FINAL);
  Lane::Ticket execution(q, Lane::EXECUTION), second_final(q, Lane::FINAL);
  assert(next_bulk.gpu_active && next_bulk.waiting_ahead == 0);
  assert(second_final.waiting_ahead == 3);
  std::mutex mu;
  std::vector<int> done;
  std::atomic<int> concurrency{0};
  auto run = [&](Lane::Ticket& job, int value) {
    job.acquire();
    assert(++concurrency == 1);
    { std::lock_guard<std::mutex> lock(mu); done.push_back(value); }
    --concurrency;
    job.finish();
  };
  std::thread b(run, std::ref(next_bulk), 4);
  std::thread e(run, std::ref(execution), 3);
  std::thread f2(run, std::ref(second_final), 2), f1(run, std::ref(first_final), 1);
  in_flight.finish();
  b.join(); e.join(); f2.join(); f1.join();
  assert((done == std::vector<int>{1,2,3,4}));
  assert(first_final.waiting_at_start == 3 && next_bulk.waiting_at_start == 0);
  Lane::Ticket dormant(q, Lane::FINAL), another(q, Lane::BULK);
  std::thread blocked(run, std::ref(another), 5);
  dormant.finish(); // an empty/failed final query cancels its reservation
  blocked.join();
  assert(done.back() == 5);
}
