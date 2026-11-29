// Read the native contact manager after each physics step, including empty steps.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/msgs/msgs.hh>
#include <gazebo/physics/Contact.hh>
#include <gazebo/physics/ContactManager.hh>
#include <gazebo/physics/PhysicsEngine.hh>
#include <gazebo/physics/World.hh>
#include <gazebo/physics/physics.hh>

namespace gazebo {
class NativeContactJournal : public SystemPlugin {
 public:
  void Load(int, char**) override {
    const char* dir = std::getenv("CARE_WORLD_CONTACT_DIRECTORY");
    if (!dir || !*dir) return;
    const std::string prefix = std::string(dir) + "/";
    packets_.open(prefix + "contacts.pbstream", std::ios::binary);
    frames_.open(prefix + "contacts.csv");
    stats_.open(prefix + "world_stats.csv");
    if (!packets_ || !frames_ || !stats_) {
      gzerr << "Cannot open CARE contact journal in " << prefix << "\n";
      return;
    }
    frames_ << "receive_wall_ns,sim_ns,pairs\n";
    stats_ << "receive_wall_ns,sim_ns,physics_iteration\n";
    update_ = event::Events::ConnectWorldUpdateEnd([this]() { record(); });
  }

 private:
  void record() {
    // The physics world is constructed after SystemPlugin::Load.
    if (!world_) {
      world_ = physics::get_world();
      if (!world_ || !world_->Physics()) return;
      manager_ = world_->Physics()->GetContactManager();
      // Only contact reporting is enabled. No force or collision filter is changed.
      manager_->SetNeverDropContacts(true);
      return;
    }
    const auto when = world_->SimTime();
    const auto iteration = world_->Iterations();
    msgs::Contacts contacts;
    msgs::Set(contacts.mutable_time(), when);
    for (unsigned int i = 0; i < manager_->GetContactCount(); ++i) {
      manager_->GetContact(i)->FillMsg(*contacts.add_contact());
    }
    std::string data;
    if (!contacts.SerializeToString(&data)) {
      gzerr << "Failed to serialize native contacts at " << when << "\n";
      return;
    }
    const auto size = static_cast<std::uint32_t>(data.size());
    const char prefix[] = {static_cast<char>(size), static_cast<char>(size >> 8),
                           static_cast<char>(size >> 16), static_cast<char>(size >> 24)};
    packets_.write(prefix, sizeof(prefix));
    packets_.write(data.data(), data.size());
    const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const auto sim = static_cast<std::int64_t>(when.sec) * 1000000000LL + when.nsec;
    frames_ << wall << ',' << sim << ',' << contacts.contact_size() << '\n';
    if (iteration % 100 == 0) {
      stats_ << wall << ',' << sim << ',' << iteration << '\n';
      frames_.flush();
      packets_.flush();
      stats_.flush();
    }
  }

  std::ofstream packets_, frames_, stats_;
  physics::WorldPtr world_;
  physics::ContactManager* manager_ = nullptr;
  event::ConnectionPtr update_;
};
GZ_REGISTER_SYSTEM_PLUGIN(NativeContactJournal)
}  // namespace gazebo
