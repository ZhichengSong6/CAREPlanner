#include <care_confidence_map/brake_safety_b3.hpp>
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <sensor_msgs/JointState.h>
#include <std_msgs/Bool.h>
#include <std_msgs/String.h>
#include <deque>
#include <fstream>
#include <fcntl.h>
#include <unistd.h>

namespace {
using namespace care_confidence_map;
class Monitor {
 public:
  Monitor():nh_(),latch_(care_velocity_controller::SharedStopLatch::instance()) {
    s2_=b3Flag("CARE_BRAKE_AWARE_MONITOR");s4_=b3Flag("CARE_REALTIME_GLOBAL_STOP");
    if(!s2_&&!s4_)return;
    if(!latch_.enabled())throw std::runtime_error("B3 monitor requires output-chain stop latch");
    engine_.initialize();
    hold_=nh_.advertise<std_msgs::Bool>("/care_planner/execution_gcdf/hard_hold",1,true);
    summary_=nh_.advertise<std_msgs::String>("/care_planner/execution/b3_monitor_summary",10,true);
    grid_=nh_.subscribe<sensor_msgs::PointCloud2>("/care_planner/diagnostics/tracking_evidence",20,
      [this](const sensor_msgs::PointCloud2ConstPtr& p){
        engine_.grid(p);std::lock_guard<std::mutex> lock(input_mutex_);grids_.push_back(p);
        while(grids_.size()>400)grids_.pop_front();});
    state_=nh_.subscribe<sensor_msgs::JointState>("/care_arm/joint_states",1,
      [this](const sensor_msgs::JointStateConstPtr& p){std::lock_guard<std::mutex> lock(input_mutex_);joint_=p;});
    if(s4_){physical_=open(b3Env("CARE_PHYSICS_TRACE_FILE").c_str(),O_RDONLY|O_CLOEXEC);
      if(physical_<0)throw std::runtime_error("Missing realtime physics trace");global_file_=b3Env("CARE_GLOBAL_STOP_FILE");}
    timer_=nh_.createTimer(ros::Duration(.01),&Monitor::tick,this);
  }
  ~Monitor(){if(physical_>=0)close(physical_);}
 private:
  void global(const char* reason,std::uint64_t event_ns) {
    const auto now=ros::Time::now().toNSec();
    {auto gate=latch_.guard();gate->tripIfBelow(-1.,.005,now,event_ns);}
    const int fd=open(global_file_.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if(fd>=0){std::ostringstream text;text<<"{\"reason\":\""<<reason<<"\",\"event_sim_ns\":"<<event_ns
      <<",\"detected_sim_ns\":"<<now<<",\"latency_sim_s\":"<<double(now-event_ns)*1e-9<<"}\n";
      const auto str=text.str();if(write(fd,str.data(),str.size())!=ssize_t(str.size())){close(fd);throw std::runtime_error("Global stop persistence failed");}fsync(fd);close(fd);}
    else if(errno!=EEXIST)throw std::runtime_error("Global stop file unavailable");
    global_=true;std_msgs::Bool b;b.data=true;hold_.publish(b);
    ROS_ERROR_STREAM("[B3_GLOBAL_STOP] "<<reason<<" event_ns="<<event_ns<<" latency_sim_s="<<double(now-event_ns)*1e-9);
  }
  void physics() {
    // Wire is exactly int64 stamp, pre(q,dq), post(q,dq), uint32 contacts.
    // Read a complete frame only. The readonly plugin flushes at most64ms.
    constexpr std::size_t bytes=8+28*8+4;unsigned char data[bytes];
    for(;;){ssize_t n=pread(physical_,data,bytes,physical_offset_);if(n<0)throw std::runtime_error("Physical trace read failed");if(n!=ssize_t(bytes))break;
      physical_offset_+=bytes;std::int64_t stamp;double x[28];std::uint32_t contacts;
      std::memcpy(&stamp,data,8);std::memcpy(x,data+8,224);std::memcpy(&contacts,data+232,4);
      if(std::uint64_t(stamp)>ros::Time::now().toNSec()){physical_offset_-=bytes;break;}
      if(!armed_ || stamp<armed_ns_)continue;
      last_physics_ns_=stamp;
      if(contacts){global("contact",stamp);return;}
      sensor_msgs::PointCloud2ConstPtr wire;{std::lock_guard<std::mutex> lock(input_mutex_);
        for(auto it=grids_.rbegin();it!=grids_.rend();++it)if((*it)->header.stamp.toNSec()<=std::uint64_t(stamp)){wire=*it;break;}}
      if(!wire || stamp-wire->header.stamp.toNSec()>100000000ULL){tripMissing("physical_grid_missing_or_stale");continue;}
      BrakeGridB3 grid=engine_.snapshot(ros::Time::now().toSec());grid.read(wire);
      for(int side: {0,14}){Eigen::VectorXd q(7);for(int j=0;j<7;++j)q[j]=x[side+j];
        if(engine_.physicalFloor(q,grid)<.005){global("d_min_below_h",stamp);return;}}
    }
  }
  void tripMissing(const std::string& reason) {
    auto gate=latch_.guard();gate->tripIfBelow(std::numeric_limits<double>::quiet_NaN(),.005,ros::Time::now().toNSec(),0);
    std_msgs::Bool b;b.data=true;hold_.publish(b);ROS_ERROR_STREAM_THROTTLE(.1,"[B3_STATE_STOP] "<<reason);
  }
  void tick(const ros::TimerEvent&) {
    std::unique_lock<std::mutex> serialized(tick_mutex_,std::try_to_lock);if(!serialized)return;
    if(global_)return;
    try {
      sensor_msgs::JointStateConstPtr state;{std::lock_guard<std::mutex> lock(input_mutex_);state=joint_;}
      const double now=ros::Time::now().toSec();
      if(!armed_) {
        // Launcher must wait for ready before granting any trajectory authority.
        const char* authority=std::getenv("CARE_B3_ARM_FILE");
        if(authority&&*authority&&access(authority,F_OK)!=0)return;
        if(!state || now-state->header.stamp.toSec()<0 || now-state->header.stamp.toSec()>.05)return;
        engine_.snapshot(now);armed_=true;armed_ns_=ros::Time::now().toNSec();
        std_msgs::String ready;ready.data="B3 ready=1 table="+engine_.table().sha();summary_.publish(ready);
      }
      if(s2_) {
        if(!state || now-state->header.stamp.toSec()<0 || now-state->header.stamp.toSec()>.05)throw std::runtime_error("Measured state missing or stale");
        Eigen::VectorXd q(7),dq(7);
        for(int j=0;j<7;++j){auto it=std::find(state->name.begin(),state->name.end(),engine_.joints()[j]);
          auto k=std::size_t(it-state->name.begin());if(it==state->name.end() || k>=state->position.size() || k>=state->velocity.size())throw std::runtime_error("Incomplete measured state");
          q[j]=state->position[k];dq[j]=state->velocity[k];}
        double map_stamp=0.;double predicted=engine_.predict(q,dq,now,&map_stamp);
        const auto numeric_ready=care_velocity_controller::SharedStopLatch::monotonicNs();bool negative;
        {auto gate=latch_.guard();const double at=ros::Time::now().toSec();
          if(at-state->header.stamp.toSec()>.05 || at-map_stamp>.10)predicted=std::numeric_limits<double>::quiet_NaN();
          negative=gate->tripIfBelow(predicted,.005,ros::Time::now().toNSec(),state->header.stamp.toNSec());}
        // Publishing negative results follows the already-persisted latch.
        if(negative){std_msgs::Bool b;b.data=true;hold_.publish(b);}
        std_msgs::String report;std::ostringstream text;text<<"B3 ready=1 negative="<<negative<<" predicted_lower_m="<<predicted
          <<" numeric_ready_mono_ns="<<numeric_ready<<" table="<<engine_.table().sha();report.data=text.str();summary_.publish(report);
      }
      if(s4_) {
        {auto gate=latch_.guard();if(gate->words()[24]){const auto event=gate->words()[25]?gate->words()[25]:gate->words()[6];gate.reset();global("nominal_output_after_predicted_h",event);return;}}
        physics();
        if(last_physics_ns_) {
          const auto now_ns=ros::Time::now().toNSec();const double backlog=double(now_ns-last_physics_ns_)*1e-9;
          std_msgs::String heartbeat;heartbeat.data="B3_global_check checked_physics_ns="+std::to_string(last_physics_ns_)+
              " simulation_time_ns="+std::to_string(now_ns)+" backlog_sim_s="+std::to_string(backlog);summary_.publish(heartbeat);
          if(backlog>.2)tripMissing("S4_physical_stream_stale");
        }
      }
    }catch(const std::exception& e){if(armed_)tripMissing(e.what());}
  }
  ros::NodeHandle nh_;BrakeSafetyB3 engine_;care_velocity_controller::SharedStopLatch& latch_;
  ros::Subscriber grid_,state_;ros::Publisher hold_,summary_;ros::Timer timer_;
  std::mutex input_mutex_,tick_mutex_;sensor_msgs::JointStateConstPtr joint_;std::deque<sensor_msgs::PointCloud2ConstPtr> grids_;
  bool s2_=false,s4_=false,armed_=false,global_=false;std::uint64_t armed_ns_=0,last_physics_ns_=0;
  int physical_=-1;off_t physical_offset_=0;std::string global_file_;
};
}

int main(int argc,char** argv){ros::init(argc,argv,"brake_safety_monitor_b3");try{Monitor monitor;ros::AsyncSpinner spinner(2);spinner.start();ros::waitForShutdown();}
  catch(const std::exception& e){ROS_FATAL_STREAM("B3 monitor startup: "<<e.what());return 1;}return 0;}
