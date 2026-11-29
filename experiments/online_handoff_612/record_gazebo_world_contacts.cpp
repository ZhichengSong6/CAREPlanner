// Passive Gazebo Classic transport subscriber for an already running world.
#include <chrono>
#include <csignal>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

#include <gazebo/gazebo_client.hh>
#include <gazebo/msgs/contacts.pb.h>
#include <gazebo/msgs/world_stats.pb.h>
#include <gazebo/transport/transport.hh>

namespace {
volatile std::sig_atomic_t running = 1;
std::ofstream packets, frames, stats;
std::mutex lock;

void stop(int) { running = 0; }

std::int64_t simNs(const gazebo::msgs::Time& time) {
  return static_cast<std::int64_t>(time.sec()) * 1000000000LL + time.nsec();
}

std::int64_t wallNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}

void onContacts(const boost::shared_ptr<const gazebo::msgs::Contacts>& msg) {
  std::string data;
  if (!msg->SerializeToString(&data)) {
    std::cerr << "Invalid Gazebo Contacts message" << std::endl;
    running = 0;
    return;
  }
  const auto size = static_cast<std::uint32_t>(data.size());
  const std::uint8_t prefix[] = {
      static_cast<std::uint8_t>(size), static_cast<std::uint8_t>(size >> 8),
      static_cast<std::uint8_t>(size >> 16), static_cast<std::uint8_t>(size >> 24)};
  std::lock_guard<std::mutex> guard(lock);
  packets.write(reinterpret_cast<const char*>(prefix), sizeof(prefix));
  packets.write(data.data(), data.size());
  frames << wallNs() << ',' << (msg->has_time() ? simNs(msg->time()) : -1)
         << ',' << msg->contact_size() << '\n';
}

void onStats(const boost::shared_ptr<const gazebo::msgs::WorldStatistics>& msg) {
  std::lock_guard<std::mutex> guard(lock);
  stats << wallNs() << ',' << simNs(msg->sim_time()) << ',' << msg->iterations() << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "Usage: record_gazebo_world_contacts WORLD NEW_OUTPUT_DIRECTORY\n";
    return 2;
  }
  const std::string world(argv[1]), output(argv[2]);
  packets.open(output + "/contacts.pbstream", std::ios::binary);
  frames.open(output + "/contacts.csv");
  stats.open(output + "/world_stats.csv");
  if (!packets || !frames || !stats) return 2;
  frames << "receive_wall_ns,sim_ns,pairs\n";
  stats << "receive_wall_ns,sim_ns,physics_iteration\n";
  if (!gazebo::client::setup()) return 3;
  gazebo::transport::NodePtr node(new gazebo::transport::Node());
  node->Init(world);
  const std::string topic = "/gazebo/" + world + "/physics/contacts";
  const std::string statsTopic = "/gazebo/" + world + "/world_stats";
  auto contacts = node->Subscribe(topic, onContacts);
  auto clock = node->Subscribe(statsTopic, onStats);
  std::cout << "Subscribed to " << contacts->GetTopic() << " and " << clock->GetTopic()
            << std::endl;
  std::signal(SIGTERM, stop);
  std::signal(SIGINT, stop);
  for (unsigned ticks = 0; running; ++ticks) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (ticks % 5 == 0) {
      std::lock_guard<std::mutex> guard(lock);
      packets.flush();
      frames.flush();
      stats.flush();
      if (!packets || !frames || !stats) return 4;
    }
  }
  node->Fini();
  gazebo::client::shutdown();
}
