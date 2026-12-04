// Read-only Gazebo instrumentation. Both sides of each real 1 ms ODE update
// are retained so the ordering of the ROS timer and physics update is explicit.
#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/ContactManager.hh>
#include <gazebo/physics/physics.hh>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace gazebo {
class BrakeStartPhysicsTrace : public ModelPlugin {
  using State = std::array<double, 14>;
  physics::ModelPtr model_;
  std::array<physics::JointPtr, 7> joints_;
  FILE *trace_ = nullptr;
  event::ConnectionPtr begin_, end_;
  State pre_{};
  std::uint64_t written_ = 0;
  State sample() const {
    State s{};
    for (std::size_t j=0; j<joints_.size(); ++j) {
      s[j] = joints_[j]->Position(0);
      s[7+j] = joints_[j]->GetVelocity(0);
    }
    return s;
  }
  static bool moving(const physics::Collision *body) {
    if (!body) return false;
    const auto name = body->GetLink()->GetName();
    return name=="link1"||name=="link2"||name=="link3"||name=="link4"||
           name=="wrist_link1"||name=="wrist_link2"||name=="wrist_link3";
  }
  void write() {
    const auto time=model_->GetWorld()->SimTime();
    const std::int64_t stamp=std::int64_t(time.sec)*1000000000LL+time.nsec;
    const auto post=sample();
    const auto contacts=model_->GetWorld()->Physics()->GetContactManager();
    std::uint32_t count=0;
    for (unsigned int i=0;i<contacts->GetContactCount();++i) {
      const auto *contact=contacts->GetContact(i);
      if (contact && (moving(contact->collision1)||moving(contact->collision2))) ++count;
    }
    std::fwrite(&stamp,sizeof(stamp),1,trace_);
    std::fwrite(pre_.data(),sizeof(double),pre_.size(),trace_);
    std::fwrite(post.data(),sizeof(double),post.size(),trace_);
    std::fwrite(&count,sizeof(count),1,trace_);
    if (++written_%64==0) std::fflush(trace_);
  }
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr config) override {
    model_=model;
    const std::array<std::string,7> names={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    for (std::size_t i=0;i<joints_.size();++i) {
      joints_[i]=model->GetJoint(names[i]);
      if (!joints_[i]) throw std::runtime_error("Missing Gazebo joint "+names[i]);
    }
    trace_=std::fopen(config->Get<std::string>("trace_file").c_str(),"wb");
    if (!trace_) throw std::runtime_error("Cannot open Gazebo physical trace");
    model_->GetWorld()->Physics()->GetContactManager()->SetNeverDropContacts(true);
    begin_=event::Events::ConnectWorldUpdateBegin([this](const common::UpdateInfo&){pre_=sample();});
    end_=event::Events::ConnectWorldUpdateEnd([this](){write();});
  }
  ~BrakeStartPhysicsTrace() override {
    begin_.reset();end_.reset();
    if (trace_) std::fclose(trace_);
  }
};
GZ_REGISTER_MODEL_PLUGIN(BrakeStartPhysicsTrace)
}  // namespace gazebo
