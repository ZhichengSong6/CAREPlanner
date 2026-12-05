#pragma once
#include <care_confidence_map/tb1_safety.hpp>
#include <ros/ros.h>
#include <care_velocity_controller/shared_stop_latch.hpp>
#include <care_velocity_controller/command_audit.hpp>
#include <ros/callback_queue.h>
#include <ros/serialization.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <sensor_msgs/JointState.h>
#include <deque>

namespace care_tb1 {
inline bool flag(const char* name){const char* value=std::getenv(name);return value&&std::string(value)=="true";}
inline std::string environment(const char* name){const char* value=std::getenv(name);if(!value||!*value)throw std::runtime_error(std::string("Missing ")+name);return value;}
inline bool armed(){const char* path=std::getenv("CARE_TB1_ARM_FILE");return path&&*path&&access(path,F_OK)==0;}
inline void initialize(Safety& engine){engine.initialize(environment("CARE_TB1_PARAMETERS"),environment("CARE_TB1_SHA256"),
    environment("CARE_TB1_FK_URDF"),environment("CARE_TB1_PRIMITIVE_URDF"),environment("CARE_TB1_FIXED_MASK"));}
inline void initializeTB2(Safety& engine,const std::string& role){
  if(role!="M"&&role!="S")throw std::runtime_error("Explicit TB2 role required");
  const std::string prefix="CARE_TB2_"+role;
  engine.initialize(environment((prefix+"_PARAMETERS").c_str()),environment((prefix+"_SHA256").c_str()),
    environment("CARE_TB1_FK_URDF"),environment("CARE_TB1_PRIMITIVE_URDF"),environment("CARE_TB1_FIXED_MASK"),role);
}

class Signoff {
 public:
  static Signoff& instance(){static Signoff value;return value;}
  void start(){
    if(!flag("CARE_BRAKE_AWARE_SIGNOFF")&&!flag("CARE_BRAKE_AWARE_MONITOR"))return;
    std::call_once(started_,[this]{
      signoff_ready_=flag("CARE_BRAKE_AWARE_SIGNOFF");measured_ready_=flag("CARE_BRAKE_AWARE_MONITOR");
      if(signoff_ready_)initializeTB2(engine_,"S");
      if(measured_ready_)initializeTB2(measured_,"M");
      node_.reset(new ros::NodeHandle);node_->setCallbackQueue(&queue_);
      grid_=node_->subscribe<sensor_msgs::PointCloud2>("/care_planner/diagnostics/tracking_evidence",100,
        [this](const sensor_msgs::PointCloud2ConstPtr& wire){if(signoff_ready_)engine_.grid(wire);if(measured_ready_)measured_.grid(wire);});
      if(measured_ready_)state_=node_->subscribe<sensor_msgs::JointState>("/care_arm/joint_states",100,
        [this](const sensor_msgs::JointStateConstPtr& message){std::lock_guard<std::mutex> lock(input_mutex_);states_.push_back(message);while(states_.size()>200)states_.pop_front();});
      spinner_.reset(new ros::AsyncSpinner(1,&queue_));spinner_->start();
    });
  }
  Audit check(const trajectory_msgs::JointTrajectory& message,const char* stage){
    const bool measured=std::string(stage)=="execution_audit";
    const bool enabled=measured?flag("CARE_BRAKE_AWARE_MONITOR"):flag("CARE_BRAKE_AWARE_SIGNOFF");
    if(!enabled){Audit r;r.safe=true;r.reason="disabled_identity";return r;}
    start();Audit result;
    if(!armed()){result.reason="TB1_authority_not_enrolled";return result;}
    result=measured?measuredCheck(message):engine_.audit(message,ros::Time::now().toSec());
    // Proposal rejection does not retire another already-certified motion.
    // Executed-forecast rejection is a stop decision, linearized BEFORE any
    // negative publication/evidence I/O, through the production output latch.
    if(std::string(stage)=="execution_audit"&&!result.safe&&!measured)trip(message,result);
    try{
      const bool geometry_safe=result.safe;
      result.safe=record(message,stage,result,measured?measured_.errors().sha():engine_.errors().sha());
      if(std::string(stage)=="execution_audit"&&!result.safe&&(!measured||geometry_safe))trip(message,result);
    }catch(const std::exception& e){result.safe=false;result.reason=e.what();if(std::string(stage)=="execution_audit")trip(message,result);}
    return result;
  }
 private:
  Audit measuredCheck(const trajectory_msgs::JointTrajectory& message){
    Audit out;
    try{
      auto gate=care_velocity_controller::SharedStopLatch::instance().guard();
      if(!gate)throw std::runtime_error("TB2 execution audit requires output guard");
      const auto now=ros::Time::now().toNSec();sensor_msgs::JointStateConstPtr state;
      {std::lock_guard<std::mutex> lock(input_mutex_);for(const auto& p:states_)if(p->header.stamp.toNSec()<=now&&(!state||p->header.stamp>=state->header.stamp))state=p;}
      if(!state)throw std::runtime_error("TB2 execution measured state missing");
      State origin;origin.stamp_ns=state->header.stamp.toNSec();
      for(int j=0;j<7;++j){const auto it=std::find(state->name.begin(),state->name.end(),measured_.jointNames()[j]);
        const auto k=std::size_t(it-state->name.begin());if(it==state->name.end()||k>=state->position.size()||k>=state->velocity.size())throw std::runtime_error("TB2 execution measured dimensions");
        origin.q[j]=state->position[k];origin.dq[j]=state->velocity[k];}
      boost::property_tree::ptree recorded;boost::property_tree::read_json(environment("CARE_TB1_AUDIT_DIR")+"/issued_history.json",recorded);
      if(recorded.get<std::string>("e_M_sha256")!=measured_.errors().sha())throw std::runtime_error("TB2 issued history role differs");
      std::vector<Command> history;
      for(const auto& row:recorded.get_child("commands")){
        std::vector<double> v;for(const auto& x:row.second)v.push_back(x.second.get_value<double>());
        if(v.size()!=8)throw std::runtime_error("TB2 issued history dimensions");
        if(v[0]>double(now))continue;Command c;c.effective_ns=std::int64_t(v[0]);std::copy_n(v.data()+1,7,c.velocity.begin());history.push_back(c);
      }
      double stamp=0.;std::uint64_t version=0,exact=0;
      if(flag("CARE_TB2_INPUT_AUDIT_LOG")){
        out.has_measured_input=true;out.measured_state=origin;out.measured_decision_ns=now;out.measured_history=history;
      }
      const double prediction=measured_.predictClearance(origin,now,history,double(now)*1e-9,&stamp,&version,&exact,&out.snapshot);
      out.snapshot_version=version;out.minimum_slack=prediction-.005;out.safe=std::isfinite(prediction)&&prediction>=.005;
      out.reason="TB2_M_measured_execution_stop";
      if(!out.safe){const auto began=care_velocity_controller::CommandAudit::begin();
        gate->tripIfBelow(prediction,.005,now,message.header.stamp.toNSec());
        care_velocity_controller::CommandAudit::record(began,now,9,4,message.header.stamp.toNSec(),std::array<double,7>{});}
    }catch(const std::exception& e){out.safe=false;out.reason=e.what();
      auto gate=care_velocity_controller::SharedStopLatch::instance().guard();
      if(!gate)throw;const auto began=care_velocity_controller::CommandAudit::begin(),now=ros::Time::now().toNSec();
      gate->tripIfBelow(std::numeric_limits<double>::quiet_NaN(),.005,now,message.header.stamp.toNSec());
      care_velocity_controller::CommandAudit::record(began,now,9,4,message.header.stamp.toNSec(),std::array<double,7>{});}
    return out;
  }
  void trip(const trajectory_msgs::JointTrajectory& message,const Audit& result){
    auto stop=care_velocity_controller::SharedStopLatch::instance().guard();
    if(!stop)throw std::runtime_error("TB1 execution audit requires S3 output latch");
    const auto began=care_velocity_controller::CommandAudit::begin();
    const double predicted=result.has_blocker&&std::isfinite(result.minimum_slack)?
        .005+result.minimum_slack:std::numeric_limits<double>::quiet_NaN();
    const bool negative=stop->tripIfBelow(predicted,.005,ros::Time::now().toNSec(),message.header.stamp.toNSec());
    if(negative)care_velocity_controller::CommandAudit::record(began,ros::Time::now().toNSec(),9,4,message.header.stamp.toNSec(),std::array<double,7>{});
  }
  template<class Message> std::string retain(const Message& message,const std::string& kind){
    const auto n=ros::serialization::serializationLength(message);std::vector<std::uint8_t> bytes(n);
    ros::serialization::OStream stream(bytes.data(),n);ros::serialization::serialize(stream,message);
    unsigned char hash[32];SHA256(bytes.data(),bytes.size(),hash);std::ostringstream text;
    for(auto byte:hash)text<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(byte);const auto key=text.str();
    const auto path=environment("CARE_TB1_AUDIT_DIR")+"/snapshots/"+kind+"_"+key+".rosmsg";
    const int fd=open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
    if(fd>=0){const char* p=reinterpret_cast<const char*>(bytes.data());std::size_t left=bytes.size();
      while(left){const auto done=write(fd,p,left);if(done<0&&errno==EINTR)continue;
        if(done<=0){close(fd);throw std::runtime_error("TB1 signed snapshot write failed");}p+=done;left-=done;}
      if(close(fd))throw std::runtime_error("TB1 signed snapshot close failed");
    }else if(errno!=EEXIST||fileSha256(path)!=key)throw std::runtime_error("TB1 signed snapshot missing/corrupt");
    return key;
  }
  bool record(const trajectory_msgs::JointTrajectory& message,const char* stage,const Audit& result,const std::string& parameter_sha){
    std::lock_guard<std::mutex> serialized(record_mutex_);boost::property_tree::ptree row;
    row.put("stage",stage);row.put("audit_sequence",++sequence_);row.put("candidate_stamp_ns",message.header.stamp.toNSec());row.put("candidate_wire_sequence",message.header.seq);
    row.put("parameter_sha256",parameter_sha);row.put("trajectory_sha256",retain(message,"trajectory"));
    row.put("geometry_safe",result.safe);row.put("reason",result.reason);row.put("intervals",result.intervals);row.put("stop_origin_intervals",result.stop_origins);
    row.put("checked_centers",result.checked_centers);row.put("proof_budget_remaining",result.proof_budget_remaining);
    if(std::string(stage)=="execution_audit"&&flag("CARE_TB2_INPUT_AUDIT_LOG")){
      row.put("measured_input_available",result.has_measured_input);
      if(result.has_measured_input){boost::property_tree::ptree input,q,dq,commands;
        input.put("state_ns",result.measured_state.stamp_ns);input.put("decision_ns",result.measured_decision_ns);
        for(int j=0;j<7;++j){boost::property_tree::ptree a,b;a.put_value(result.measured_state.q[j]);b.put_value(result.measured_state.dq[j]);q.push_back({"",a});dq.push_back({"",b});}
        for(const auto& command:result.measured_history){boost::property_tree::ptree frame,t;t.put_value(command.effective_ns);frame.push_back({"",t});
          for(double v:command.velocity){boost::property_tree::ptree value;value.put_value(v);frame.push_back({"",value});}commands.push_back({"",frame});}
        input.add_child("q",q);input.add_child("dq",dq);input.add_child("commands",commands);row.add_child("measured_input",input);
      }
    }
    if(result.snapshot){row.put("grid_sha256",retain(*result.snapshot,"grid"));row.put("map_version",result.snapshot_version);row.put("map_stamp_ns",result.snapshot->header.stamp.toNSec());}
    const auto now=ros::Time::now();const double age=result.snapshot?(now-result.snapshot->header.stamp).toSec():-1.;
    const bool safe=result.safe&&age>=0.&&age<=.10;row.put("safe",safe);row.put("checked_at_ns",now.toNSec());row.put("map_age_s",age);
    if(result.has_blocker){row.put("blocker_link",result.link);row.put("blocker_time_s",result.time_s);row.put("distance_lower_m",result.distance_m);
      row.put("required_h_plus_e_m",result.required_m);row.put("origin_interval_pad_m",result.origin_interval_pad_m);
      row.put("blocker_x",result.point.x());row.put("blocker_y",result.point.y());row.put("blocker_z",result.point.z());}
    std::ostringstream line;boost::property_tree::write_json(line,row,false);
    std::ofstream file(environment("CARE_TB1_AUDIT_DIR")+"/signoff_"+std::to_string(getpid())+".jsonl",std::ios::app);
    if(!file||!(file<<line.str())||!file.flush())throw std::runtime_error("TB1 signed evidence ledger write failed");
    return safe;
  }
  Safety engine_,measured_;bool signoff_ready_=false,measured_ready_=false;std::mutex input_mutex_;std::deque<sensor_msgs::JointStateConstPtr> states_;std::once_flag started_;ros::CallbackQueue queue_;std::unique_ptr<ros::NodeHandle> node_;
  ros::Subscriber grid_,state_;std::unique_ptr<ros::AsyncSpinner> spinner_;std::mutex record_mutex_;std::uint64_t sequence_=0;
};
}
