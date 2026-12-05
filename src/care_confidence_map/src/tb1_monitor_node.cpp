#include <care_confidence_map/tb1_signoff.hpp>
#include <care_velocity_controller/tb1_brake_channel.hpp>
#include <care_velocity_controller/tb2_epoch.hpp>
#include <sensor_msgs/JointState.h>
#include <std_msgs/Bool.h>
#include <std_msgs/String.h>
#include <atomic>
#include <chrono>
#include <deque>
#include <thread>

namespace {
using namespace care_tb1;
using Latch=care_velocity_controller::SharedStopLatch;
class Monitor {
 public:
  Monitor():latch_(Latch::instance()) {
    inline_=flag("CARE_TB2_INLINE_MONITOR");renewal_=flag("CARE_TB2_MONITOR_RENEWAL");
    if(renewal_&&!inline_)throw std::runtime_error("TB2 renewal requires inline next-frame guard");
    if(flag("CARE_BRAKE_AWARE_MONITOR")&&!inline_)throw std::runtime_error("TB2-M requires the inline output-chain monitor");
    s2_=false;s4_=flag("CARE_REALTIME_GLOBAL_STOP");
    if(!s2_&&!s4_)return;
    if(!latch_.enabled())throw std::runtime_error("TB1 monitor needs the production output latch");
    initializeTB2(engine_,"M");latch_path_=environment("CARE_STOP_LATCH_FILE");
    // S4's mandatory1ms observations must not wait behind a whole stopping
    // sweep on the same mutable FK workspace. Geometry and thresholds are
    // identical; only the worker-owned kinematics/cache are separate.
    if(s4_)initializeTB2(physical_engine_,"M");
    journal_.open(environment("CARE_TB1_AUDIT_DIR")+"/monitor.jsonl",std::ios::app);
    if(!journal_)throw std::runtime_error("TB1 monitor ledger unavailable");
    hold_=node_.advertise<std_msgs::Bool>("/care_planner/execution_gcdf/hard_hold",1,true);
    report_=node_.advertise<std_msgs::String>("/care_planner/execution/tb1_monitor_summary",10,true);
    grid_sub_=node_.subscribe<sensor_msgs::PointCloud2>("/care_planner/diagnostics/tracking_evidence",100,
      [this](const sensor_msgs::PointCloud2ConstPtr& p){engine_.grid(p);if(s4_)physical_engine_.grid(p);std::lock_guard<std::mutex> lock(inputs_);
        grids_.push_back(p);while(grids_.size()>500)grids_.pop_front();});
    state_sub_=node_.subscribe<sensor_msgs::JointState>("/care_arm/joint_states",100,
      [this](const sensor_msgs::JointStateConstPtr& p){std::lock_guard<std::mutex> lock(inputs_);
        states_.push_back(p);while(states_.size()>200)states_.pop_front();});
    if(s4_){physical_=open(environment("CARE_PHYSICS_TRACE_FILE").c_str(),O_RDONLY|O_CLOEXEC);
      if(physical_<0)throw std::runtime_error("TB1 physical trace unavailable");
      global_file_=environment("CARE_GLOBAL_STOP_FILE");}
    if(!inline_)sampler_=std::thread([this]{sampleCommands();});
    if(s4_)physics_worker_=std::thread([this]{checkPhysics();});
    timer_=node_.createTimer(ros::Duration(renewal_?.005:.01),&Monitor::tick,this);
    if(flag("CARE_TB2_WAIT_DIAGNOSTICS"))heartbeat_=node_.createWallTimer(ros::WallDuration(.2),&Monitor::diagnostic,this);
    const char* subscribed=std::getenv("CARE_TB2_SUBSCRIBED_FILE");
    if(subscribed&&*subscribed){std::ofstream out(subscribed);out<<"{\"subscriptions_installed\":true}\n";
      if(!out||!out.flush())throw std::runtime_error("TB2 subscription receipt failed");}

  }
  ~Monitor(){quit_=true;if(sampler_.joinable())sampler_.join();if(physics_worker_.joinable())physics_worker_.join();if(physical_>=0)close(physical_);}
 private:
  void sampleCommands(){
    while(!quit_){try{
      auto gate=latch_.guard();const auto frame=readLimiterFrame(latch_path_);
      std::lock_guard<std::mutex> lock(inputs_);
      if(!have_frame_||frame.sequence!=last_frame_.sequence||frame.pid!=last_frame_.pid){
        // A skipped sequence means an issued command could be missing. It is
        // never silently reconstructed from equal received velocities.
        if(have_frame_&&(frame.pid!=last_frame_.pid||frame.sequence!=last_frame_.sequence+1))history_error_="Trusted command sequence gap";
        if(have_frame_&&frame.sim_ns<last_frame_.sim_ns)history_error_="Trusted command time reversed";
        Command command;command.effective_ns=frame.sim_ns;std::copy_n(frame.velocity,7,command.velocity.begin());
        if(!commands_.empty()&&commands_.back().effective_ns==command.effective_ns)commands_.back()=command;
        else commands_.push_back(command);
        while(commands_.size()>500)commands_.pop_front();last_frame_=frame;have_frame_=true;
      }
    }catch(const std::exception& e){{std::lock_guard<std::mutex> lock(inputs_);sample_error_=e.what();}if(active_)missing(e.what());}
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  void hold(){std_msgs::Bool message;message.data=true;hold_.publish(message);}
  void missing(const std::string& why){
    {auto gate=latch_.guard();const bool was=gate->latched();const auto began=care_velocity_controller::CommandAudit::begin();
      const auto now=ros::Time::now().toNSec();gate->tripIfBelow(std::numeric_limits<double>::quiet_NaN(),.005,now,0);
      if(!was)care_velocity_controller::CommandAudit::record(began,now,9,4,0,Joint{});}
    hold();ROS_ERROR_STREAM_THROTTLE(.1,"TB1 state/input brake: "<<why);
  }
  void global(const char* why,std::uint64_t event){
    const auto now=ros::Time::now().toNSec();
    {auto gate=latch_.guard();gate->tripIfBelow(-1.,.005,now,event);}
    std::lock_guard<std::mutex> serialized(global_mutex_);
    const int fd=open(global_file_.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC,0600);
    if(fd>=0){std::ostringstream text;text<<"{\"reason\":\""<<why<<"\",\"event_sim_ns\":"<<event
        <<",\"detected_sim_ns\":"<<now<<",\"latency_sim_s\":"<<double(now>=event?now-event:0)*1e-9<<"}\n";
      const auto bytes=text.str();const auto n=write(fd,bytes.data(),bytes.size());const int synced=fsync(fd);close(fd);
      if(n!=ssize_t(bytes.size())||synced)throw std::runtime_error("TB1 global stop persistence failed");
    }else if(errno!=EEXIST)throw std::runtime_error("TB1 global stop file unavailable");
    global_=true;hold();ROS_ERROR_STREAM("TB1 GLOBAL STOP "<<why<<" event="<<event<<" detected="<<now);
  }
  sensor_msgs::PointCloud2ConstPtr historicalGrid(std::uint64_t time){
    std::lock_guard<std::mutex> lock(inputs_);sensor_msgs::PointCloud2ConstPtr best;
    for(const auto& p:grids_)if(p->header.stamp.toNSec()<=time&&(!best||p->header.stamp>=best->header.stamp))best=p;
    return best;
  }
  void checkPhysics(){
    constexpr std::size_t bytes=236;unsigned char data[bytes];Grid historical;
    while(!quit_){try{
      if(!active_||global_){std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
      {auto gate=latch_.guard();if(gate->words()[24]){const auto event=gate->words()[25]?gate->words()[25]:gate->words()[6];
        gate.reset();global("original_output_after_stop",event);continue;}}
      const auto n=pread(physical_,data,bytes,physical_offset_);if(n<0)throw std::runtime_error("Physical read failed");
      if(n!=ssize_t(bytes)){std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
      std::uint64_t stamp;double state[28];std::uint32_t contacts;
      std::memcpy(&stamp,data,8);std::memcpy(state,data+8,224);std::memcpy(&contacts,data+232,4);
      if(stamp>ros::Time::now().toNSec()){std::this_thread::sleep_for(std::chrono::milliseconds(1));continue;}
      physical_offset_+=bytes;if(stamp<active_ns_)continue;
      if(contacts){global("contact",stamp);continue;}
      if(last_physics_ns_&&stamp!=last_physics_ns_+1000000ULL)throw std::runtime_error("Physical stream1ms gap");
      for(int side:{0,14}){
        const auto at=side?stamp:stamp-1000000ULL;const auto wire=historicalGrid(at);
        if(!wire||at-wire->header.stamp.toNSec()>100000000ULL)throw std::runtime_error("Physical preceding map absent/stale");
        // Immutable wire identity includes updates sharing one ROS stamp.
        // Reuse only its validated decode, never a later map for an old pose.
        if(historical.wire!=wire){historical=physical_engine_.snapshot(ros::Time::now().toSec());historical.read(wire);}
        Vector q=Eigen::Map<Vector>(state+side,7);
        if(physical_engine_.physicalFloor(q,historical)<.005){global("d_min_below_h",at);break;}
      }
      if(inline_) {
        bool quiet=true;for(int j=21;j<28;++j)quiet=quiet&&std::isfinite(state[j])&&std::abs(state[j])<=1e-5;
        if(quiet){if(!rest_begin_ns_)rest_begin_ns_=stamp;}else rest_begin_ns_=0;
      }
      last_physics_ns_=stamp;
      if(ros::Time::now().toNSec()>stamp+200000000ULL)throw std::runtime_error("Physical check backlog exceeds0.2sim seconds");
    }catch(const std::exception& e){if(active_&&!global_)missing(e.what());std::this_thread::sleep_for(std::chrono::milliseconds(1));}}
  }
  void ready(std::uint64_t now,bool stopped_safe=false){
    const std::string path=environment("CARE_TB1_READY_FILE"),temporary=path+".new";
    std::ofstream file(temporary);file<<"{\"ready\":true,\"safe_stopped\":"<<(stopped_safe?"true":"false")<<",\"sim_ns\":"<<now<<",\"parameter_sha256\":\""<<engine_.errors().sha()<<"\"}\n";
    if(!file||!file.flush())throw std::runtime_error("TB1 ready persistence failed");file.close();
    const int fd=open(temporary.c_str(),O_RDONLY|O_CLOEXEC);
    if(fd<0)throw std::runtime_error("TB1 ready sync open failed");const int synced=fsync(fd);close(fd);
    if(synced)throw std::runtime_error("TB1 ready sync failed");
    if(rename(temporary.c_str(),path.c_str()))throw std::runtime_error("TB1 ready atomic rename failed");
    std_msgs::String message;message.data="TB1 ready=1 parameters="+engine_.errors().sha();report_.publish(message);
    ready_sent_=true;
  }
  void maybeReady(std::uint64_t now,bool stopped_safe=false){
    if(ready_sent_||!forecast_ok_||global_)return;
    if(inline_){auto gate=latch_.guard();if(!gate||(gate->latched()&&!stopped_safe))return;}
    if(s4_&&(!last_physics_ns_||last_physics_ns_+200000000ULL<now))return;
    ready(now,stopped_safe);
  }
  bool inlineCertificate(std::uint64_t now){
    try{boost::property_tree::ptree row;boost::property_tree::read_json(latch_path_+".tb2_certificate.json",row);
      const auto at=row.get<std::uint64_t>("decision_ns");
      return row.get<bool>("safe")&&row.get<std::string>("e_M_sha256")==engine_.errors().sha()&&now>=at&&now-at<=20000000ULL;
    }catch(...){return false;}
  }
  void renewInline(const sensor_msgs::JointStateConstPtr& measured){
    if(!renewal_||!armed())return;
    wait_stage_=8;auto gate=latch_.guard();if(!gate||gate->latched())return;
    const auto began=Latch::monotonicNs();const auto now=ros::Time::now().toNSec();
    double prediction=std::numeric_limits<double>::quiet_NaN();std::string error;State state;std::vector<Command> history;bool have_input=false;
    sensor_msgs::PointCloud2ConstPtr used_map;std::uint64_t map_version=0,exact_map_stamp=0;double map_stamp=0.;const auto sequence=++renewal_sequence_;
    try{
      if(!measured||measured->header.stamp.toNSec()>now||now-measured->header.stamp.toNSec()>50000000ULL)
        throw std::runtime_error("TB2 renewal state missing/stale/future");
      state.stamp_ns=measured->header.stamp.toNSec();
      for(int j=0;j<7;++j){const auto it=std::find(measured->name.begin(),measured->name.end(),engine_.jointNames()[j]);
        const auto k=std::size_t(it-measured->name.begin());
        if(it==measured->name.end()||k>=measured->position.size()||k>=measured->velocity.size())throw std::runtime_error("TB2 renewal state dimensions");
        state.q[j]=measured->position[k];state.dq[j]=measured->velocity[k];}
      boost::property_tree::ptree recorded;boost::property_tree::read_json(environment("CARE_TB1_AUDIT_DIR")+"/issued_history.json",recorded);
      if(recorded.get<std::string>("e_M_sha256")!=engine_.errors().sha())throw std::runtime_error("TB2 renewal issued-history role mismatch");
      for(const auto& row:recorded.get_child("commands")){std::vector<double> v;for(const auto& x:row.second)v.push_back(x.second.get_value<double>());
        if(v.size()!=8)throw std::runtime_error("TB2 renewal history dimensions");if(v[0]>double(now))continue;
        Command c;c.effective_ns=std::int64_t(v[0]);std::copy_n(v.data()+1,7,c.velocity.begin());history.push_back(c);}
      have_input=true;wait_stage_=9;prediction=engine_.predictClearance(state,now,history,double(now)*1e-9,&map_stamp,&map_version,&exact_map_stamp,&used_map);wait_stage_=10;
      if(!std::isfinite(prediction)||prediction<.005)throw std::runtime_error("TB2 renewal prediction below h");
      // This check is between100Hz releases. It certifies ONLY the currently
      // issued command; every new frame still passes the inline M guard first.
      // Keeping the original21ms forecast is conservative for this5ms renewal.
      struct Certificate{std::uint64_t magic,version,sequence,decision,expiry,epoch,safe,reserved;double proposed[7];};
      static_assert(sizeof(Certificate)==120,"TB2 renewal certificate ABI");
      const auto e=care_velocity_controller::tb2::epoch();Certificate cert{0x5442324345525431ULL,1,sequence,now,now+11000000ULL,e[2],1,0,{}};
      std::copy(history.back().velocity.begin(),history.back().velocity.end(),cert.proposed);
      const auto base=latch_path_+".tb2_certificate.json";
      auto persist=[](const std::string& path,const void* data,std::size_t bytes){const auto temporary=path+".new";
        const int fd=open(temporary.c_str(),O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC,0600);if(fd<0)throw std::runtime_error("TB2 renewal persistence open");
        const auto n=write(fd,data,bytes);const int synced=fsync(fd);close(fd);
        if(n!=ssize_t(bytes)||synced||rename(temporary.c_str(),path.c_str()))throw std::runtime_error("TB2 renewal persistence failed");};
      persist(base+".bin",&cert,sizeof(cert));
      std::ostringstream text;text<<std::setprecision(17)<<"{\"safe\":true,\"decision_ns\":"<<now<<",\"valid_until_ns\":"<<cert.expiry
        <<",\"e_M_sha256\":\""<<engine_.errors().sha()<<"\",\"prediction_m\":"<<prediction<<",\"source\":\"measured_renewal\"}\n";
      const auto bytes=text.str();persist(base,bytes.data(),bytes.size());
    }catch(const std::exception& e){error=e.what();const auto at=care_velocity_controller::CommandAudit::begin();
      gate->tripIfBelow(prediction,.005,now,0);if(!gate->latched())gate->tripIfBelow(std::numeric_limits<double>::quiet_NaN(),.005,now,0);
      care_velocity_controller::CommandAudit::record(at,now,9,4,0,Joint{});}
    boost::property_tree::ptree row;row.put("stage","measured_renewal");row.put("sequence",sequence);row.put("begin_mono_ns",began);row.put("decision_ns",now);row.put("safe",error.empty());
    row.put("e_M_sha256",engine_.errors().sha());row.put("compute_us",double(Latch::monotonicNs()-began)/1000.);row.put("reason",error);
    if(std::isfinite(prediction))row.put("prediction_m",prediction);
    if(flag("CARE_TB2_INPUT_AUDIT_LOG")&&have_input){
      boost::property_tree::ptree q,dq,commands;
      for(int j=0;j<7;++j){boost::property_tree::ptree x,y;x.put("",state.q[j]);y.put("",state.dq[j]);q.push_back({"",x});dq.push_back({"",y});}
      for(const auto& c:history){boost::property_tree::ptree values,t;t.put("",c.effective_ns);values.push_back({"",t});
        for(double value:c.velocity){boost::property_tree::ptree x;x.put("",value);values.push_back({"",x});}commands.push_back({"",values});}
      row.put("input.state_ns",state.stamp_ns);row.add_child("input.q",q);row.add_child("input.dq",dq);row.add_child("input.commands",commands);
      if(used_map){row.put("map_version",map_version);row.put("map_stamp_ns",exact_map_stamp);
        const auto size=ros::serialization::serializationLength(*used_map);std::vector<std::uint8_t> wire(size);ros::serialization::OStream stream(wire.data(),size);ros::serialization::serialize(stream,*used_map);
        unsigned char bytes[32];SHA256(wire.data(),wire.size(),bytes);std::ostringstream hash;for(auto byte:bytes)hash<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(byte);row.put("input.map_message_sha256",hash.str());}
    }
    boost::property_tree::write_json(journal_,row,false);journal_.flush();
  }
  bool restReady(std::uint64_t now,const sensor_msgs::JointStateConstPtr& measured){
    const auto began=rest_begin_ns_.load(),checked=last_physics_ns_.load();
    if(!inline_||!began||checked<began+50000000ULL||checked>now||now-checked>200000000ULL||!measured)return false;
    try{
      auto gate=latch_.guard();if(!gate->latched()||gate->words()[24]||access(global_file_.c_str(),F_OK)==0)return false;
      if(measured->header.stamp.toNSec()>now||now-measured->header.stamp.toNSec()>50000000ULL)return false;
      const auto frame=readLimiterFrame(latch_path_);for(double v:frame.velocity)if(v!=0.)return false;
      State state;state.stamp_ns=measured->header.stamp.toNSec();
      for(int j=0;j<7;++j){const auto it=std::find(measured->name.begin(),measured->name.end(),engine_.jointNames()[j]);const auto k=std::size_t(it-measured->name.begin());
        if(it==measured->name.end()||k>=measured->position.size()||k>=measured->velocity.size())throw std::runtime_error("TB2 recovery measured state incomplete");
        state.q[j]=measured->position[k];state.dq[j]=measured->velocity[k];}
      boost::property_tree::ptree source;boost::property_tree::read_json(environment("CARE_TB1_AUDIT_DIR")+"/issued_history.json",source);
      if(source.get<std::string>("e_M_sha256")!=engine_.errors().sha())throw std::runtime_error("TB2 recovery role differs");
      std::vector<Command> commands;
      for(const auto& row:source.get_child("commands")){std::vector<double> v;for(const auto& x:row.second)v.push_back(x.second.get_value<double>());
        if(v.size()!=8)throw std::runtime_error("TB2 recovery command history dimensions");if(v[0]>double(now))continue;
        Command c;c.effective_ns=std::int64_t(v[0]);std::copy_n(v.data()+1,7,c.velocity.begin());commands.push_back(c);}
      const double prediction=engine_.predictClearance(state,now,commands,double(now)*1e-9);
      const std::string path=environment("CARE_TB1_AUDIT_DIR")+"/local_rest_ready.json",temporary=path+".new";
      std::ofstream file(temporary);file<<std::setprecision(17)<<"{\"safe\":"<<(prediction>=.005?"true":"false")<<",\"physical_rest\":true,\"e_M_sha256\":\""<<engine_.errors().sha()
        <<"\",\"latch_mono_ns\":"<<gate->words()[5]<<",\"decision_ns\":"<<now<<",\"state_age_ns\":"<<now-state.stamp_ns
        <<",\"physical_rest_dwell_ns\":"<<checked-began<<",\"physics_checked_ns\":"<<checked<<",\"prediction_m\":"<<prediction<<"}\n";
      if(!file||!file.flush())throw std::runtime_error("TB2 rest ready persistence failed");file.close();
      const int fd=open(temporary.c_str(),O_RDONLY|O_CLOEXEC);if(fd<0||fsync(fd)){if(fd>=0)close(fd);throw std::runtime_error("TB2 rest ready sync failed");}close(fd);
      if(rename(temporary.c_str(),path.c_str()))throw std::runtime_error("TB2 rest ready rename failed");
      return std::isfinite(prediction)&&prediction>=.005;
    }catch(const std::exception& e){ROS_WARN_STREAM_THROTTLE(1.,"TB2 local recovery remains locked: "<<e.what());return false;}
  }
  void diagnostic(const ros::WallTimerEvent&){
    const char* path=std::getenv("CARE_TB2_SUBSCRIBED_FILE");if(!path||!*path)return;
    std::int64_t states=-1,grids=-1;std::uint64_t state_ns=0,grid_ns=0;
    {std::unique_lock<std::mutex> lock(inputs_,std::try_to_lock);if(lock){states=states_.size();grids=grids_.size();
      if(!states_.empty())state_ns=states_.back()->header.stamp.toNSec();if(!grids_.empty())grid_ns=grids_.back()->header.stamp.toNSec();}}
    std::ofstream out(std::string(path)+".state.json");out<<"{\"sim_ns\":"<<ros::Time::now().toNSec()<<",\"tick_entries\":"<<tick_entries_.load()
      <<",\"stage\":"<<wait_stage_.load()<<",\"active\":"<<active_.load()<<",\"armed\":"<<armed()<<",\"inline\":"<<inline_
      <<",\"renewal\":"<<renewal_<<",\"s4\":"<<s4_<<",\"states\":"<<states<<",\"grids\":"<<grids
      <<",\"last_state_ns\":"<<state_ns<<",\"last_grid_ns\":"<<grid_ns<<",\"physics_checked_ns\":"<<last_physics_ns_.load()<<"}\n";
  }
  void tick(const ros::TimerEvent&){
    ++tick_entries_;wait_stage_=1;
    std::unique_lock<std::mutex> serialized(ticks_,std::try_to_lock);if(!serialized||global_)return;
    try{
      const auto began=Latch::monotonicNs();const auto decision=ros::Time::now().toNSec();
      sensor_msgs::JointStateConstPtr measured;std::vector<Command> history;std::string error;std::uint64_t latest=0;
      {std::lock_guard<std::mutex> lock(inputs_);
        for(const auto& p:states_)if(p->header.stamp.toNSec()<=decision&&(!measured||p->header.stamp>=measured->header.stamp))measured=p;
        history.assign(commands_.begin(),commands_.end());error=history_error_;if(have_frame_)latest=last_frame_.sim_ns;
      }
      wait_stage_=2;
      if(!active_){
        if(!armed()){wait_stage_=20;return;}
        if(!measured||decision-measured->header.stamp.toNSec()>50000000ULL){wait_stage_=21;return;}
        if(!inline_&&history.empty()){wait_stage_=22;return;}
        if(!error.empty())throw std::runtime_error(error);
        if(!historicalGrid(decision>1000000ULL?decision-1000000ULL:0)){wait_stage_=23;return;}
        wait_stage_=5;engine_.snapshot(double(decision)*1e-9);active_ns_=decision;active_=true;wait_stage_=6;
      }
      if(!s2_){wait_stage_=7;renewInline(measured);wait_stage_=12;forecast_ok_=!inline_||inlineCertificate(decision);const bool stopped_safe=restReady(decision,measured);forecast_ok_=forecast_ok_||stopped_safe;maybeReady(decision,stopped_safe);return;}
      {auto gate=latch_.guard();if(gate->latched())return;}
      if(!error.empty())throw std::runtime_error(error);
      if(!measured||decision-measured->header.stamp.toNSec()>50000000ULL||latest+20000000ULL<decision||latest>decision+1000000ULL)
        throw std::runtime_error("Measured state/issued command missing, stale or future");
      State state;state.stamp_ns=measured->header.stamp.toNSec();
      for(int j=0;j<7;++j){const auto it=std::find(measured->name.begin(),measured->name.end(),engine_.jointNames()[j]);const auto k=std::size_t(it-measured->name.begin());
        if(it==measured->name.end()||k>=measured->position.size()||k>=measured->velocity.size())throw std::runtime_error("Incomplete TB1 measured state");
        state.q[j]=measured->position[k];state.dq[j]=measured->velocity[k];}
      auto first=std::upper_bound(history.begin(),history.end(),state.stamp_ns,[](std::int64_t stamp,const Command& command){return stamp<command.effective_ns;});
      if(first!=history.begin()){--first;history.erase(history.begin(),first);}
      double map_stamp=0.;std::uint64_t map_version=0,exact_map_stamp=0;
      double prediction=engine_.predictClearance(state,decision,history,double(decision)*1e-9,&map_stamp,&map_version,&exact_map_stamp);
      const auto numeric_ready=Latch::monotonicNs();bool negative;
      {auto gate=latch_.guard();const auto at=ros::Time::now().toNSec();
        if(at>decision+10000000ULL||at>std::uint64_t(map_stamp*1e9)+100000000ULL)prediction=std::numeric_limits<double>::quiet_NaN();
        negative=gate->tripIfBelow(prediction,.005,at,state.stamp_ns);
        if(negative)care_velocity_controller::CommandAudit::record(began,at,9,4,state.stamp_ns,Joint{});
      }
      if(negative)hold();
      forecast_ok_=!negative&&std::isfinite(prediction);maybeReady(ros::Time::now().toNSec());
      journal_<<"{\"decision_ns\":"<<decision<<",\"checked_ns\":"<<ros::Time::now().toNSec()<<",\"numeric_ready_mono_ns\":"<<numeric_ready
        <<",\"compute_us\":"<<double(numeric_ready-began)/1000.<<",\"prediction_m\":";
      if(std::isfinite(prediction))journal_<<std::setprecision(17)<<prediction;else journal_<<"null";
      journal_<<",\"negative\":"<<(negative?"true":"false")<<",\"state_ns\":"<<state.stamp_ns
        <<",\"input_begin_mono_ns\":"<<began<<",\"map_stamp_ns\":"<<exact_map_stamp<<",\"map_version\":"<<map_version
        <<",\"command_count\":"<<history.size()<<",\"q\":[";
      for(int j=0;j<7;++j){if(j)journal_<<',';journal_<<std::setprecision(17)<<state.q[j];}journal_<<"],\"dq\":[";
      for(int j=0;j<7;++j){if(j)journal_<<',';journal_<<state.dq[j];}journal_<<"],\"history\":[";
      for(std::size_t i=0;i<history.size();++i){if(i)journal_<<',';journal_<<"["<<history[i].effective_ns;
        for(double value:history[i].velocity)journal_<<','<<value;journal_<<']';}
      journal_<<"]}\n";
      if(!journal_.flush())throw std::runtime_error("TB1 monitor evidence write failed");
    }catch(const std::exception& e){if(active_)missing(e.what());else ROS_WARN_STREAM_THROTTLE(1.,"TB1 waiting: "<<e.what());}
  }
  ros::NodeHandle node_;Safety engine_,physical_engine_;Latch& latch_;ros::Subscriber grid_sub_,state_sub_;ros::Publisher hold_,report_;ros::Timer timer_;ros::WallTimer heartbeat_;
  std::mutex inputs_,ticks_,global_mutex_;std::deque<sensor_msgs::PointCloud2ConstPtr> grids_;std::deque<sensor_msgs::JointStateConstPtr> states_;
  std::deque<Command> commands_;LimiterFrame last_frame_{};bool have_frame_=false;std::string history_error_,sample_error_,latch_path_,global_file_;
  std::thread sampler_,physics_worker_;std::atomic<bool> quit_{false},active_{false},global_{false};bool s2_=false,s4_=false,inline_=false,renewal_=false,ready_sent_=false,forecast_ok_=false;std::uint64_t renewal_sequence_=0;std::atomic<std::uint64_t> tick_entries_{0},wait_stage_{0};
  std::atomic<std::uint64_t> active_ns_{0},last_physics_ns_{0},rest_begin_ns_{0};int physical_=-1;off_t physical_offset_=0;std::ofstream journal_;
};
}
int main(int argc,char** argv){ros::init(argc,argv,"tb1_monitor");try{Monitor monitor;ros::AsyncSpinner spinner(2);spinner.start();ros::waitForShutdown();}
  catch(const std::exception& e){ROS_FATAL_STREAM("TB1 monitor startup: "<<e.what());return 1;}return 0;}
