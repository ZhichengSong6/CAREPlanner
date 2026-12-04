// Read-only WORLD instrumentation. No robot/ToF/control source changes.
#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/physics/ContactManager.hh>
#include <array>
#include <cstdio>
#include <cstdint>
#include <stdexcept>

namespace gazebo {
class Round22Physics : public WorldPlugin {
  using State=std::array<double,14>;
  physics::WorldPtr world_;std::array<physics::JointPtr,7> joints_;FILE* file_=nullptr;
  event::ConnectionPtr begin_,end_;bool ready_=false,active_=false;State pre_{};std::uint64_t count_=0;
  State sample(){State q{};for(int j=0;j<7;++j){q[j]=joints_[j]->Position(0);q[7+j]=joints_[j]->GetVelocity(0);}return q;}
  void begin(){
    if(!ready_){const std::array<std::string,7> names={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
      for(const auto& model:world_->Models()){bool all=true;for(int j=0;j<7;++j){joints_[j]=model->GetJoint(names[j]);all=all&&bool(joints_[j]);}if(all){ready_=true;break;}}}
    active_=ready_;if(active_)pre_=sample();
  }
  static bool moving(const physics::Collision* c){if(!c)return false;const auto n=c->GetLink()->GetName();
    return n=="link1"||n=="link2"||n=="link3"||n=="link4"||n=="wrist_link1"||n=="wrist_link2"||n=="wrist_link3";}
  void end(){if(!active_)return;const auto t=world_->SimTime();std::int64_t ns=std::int64_t(t.sec)*1000000000LL+t.nsec;const auto post=sample();
    const auto manager=world_->Physics()->GetContactManager();std::uint32_t contacts=0;
    for(unsigned j=0;j<manager->GetContactCount();++j){auto c=manager->GetContact(j);if(c&&(moving(c->collision1)||moving(c->collision2)))++contacts;}
    std::fwrite(&ns,8,1,file_);std::fwrite(pre_.data(),8,14,file_);std::fwrite(post.data(),8,14,file_);std::fwrite(&contacts,4,1,file_);
    if(++count_%8==0)std::fflush(file_);
  }
 public:
  void Load(physics::WorldPtr world,sdf::ElementPtr config)override{
    world_=world;file_=std::fopen(config->Get<std::string>("trace_file").c_str(),"wb");if(!file_)throw std::runtime_error("Round22 physics trace unavailable");
    world_->Physics()->GetContactManager()->SetNeverDropContacts(true);
    begin_=event::Events::ConnectWorldUpdateBegin([this](const common::UpdateInfo&){begin();});
    end_=event::Events::ConnectWorldUpdateEnd([this]{end();});
  }
  ~Round22Physics()override{begin_.reset();end_.reset();if(file_)std::fclose(file_);}
};
GZ_REGISTER_WORLD_PLUGIN(Round22Physics)
}
