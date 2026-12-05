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

namespace care_tb1 {
inline bool flag(const char* name){const char* value=std::getenv(name);return value&&std::string(value)=="true";}
inline std::string environment(const char* name){const char* value=std::getenv(name);if(!value||!*value)throw std::runtime_error(std::string("Missing ")+name);return value;}
inline bool armed(){const char* path=std::getenv("CARE_TB1_ARM_FILE");return path&&*path&&access(path,F_OK)==0;}
inline void initialize(Safety& engine){engine.initialize(environment("CARE_TB1_PARAMETERS"),environment("CARE_TB1_SHA256"),
    environment("CARE_TB1_FK_URDF"),environment("CARE_TB1_PRIMITIVE_URDF"),environment("CARE_TB1_FIXED_MASK"));}

class Signoff {
 public:
  static Signoff& instance(){static Signoff value;return value;}
  void start(){if(!flag("CARE_BRAKE_AWARE_SIGNOFF"))return;std::call_once(started_,[this]{
    initialize(engine_);node_.reset(new ros::NodeHandle);node_->setCallbackQueue(&queue_);
    grid_=node_->subscribe<sensor_msgs::PointCloud2>("/care_planner/diagnostics/tracking_evidence",1,
        [this](const sensor_msgs::PointCloud2ConstPtr& wire){engine_.grid(wire);});
    spinner_.reset(new ros::AsyncSpinner(1,&queue_));spinner_->start();});}
  Audit check(const trajectory_msgs::JointTrajectory& message,const char* stage){
    if(!flag("CARE_BRAKE_AWARE_SIGNOFF")){Audit r;r.safe=true;r.reason="disabled_identity";return r;}
    start();Audit result;
    if(!armed()){result.reason="TB1_authority_not_enrolled";return result;}
    result=engine_.audit(message,ros::Time::now().toSec());
    // Proposal rejection does not retire another already-certified motion.
    // Executed-forecast rejection is a stop decision, linearized BEFORE any
    // negative publication/evidence I/O, through the production output latch.
    if(std::string(stage)=="execution_audit"&&!result.safe)trip(message,result);
    try{
      result.safe=record(message,stage,result);
      if(std::string(stage)=="execution_audit"&&!result.safe)trip(message,result);
    }catch(const std::exception& e){result.safe=false;result.reason=e.what();if(std::string(stage)=="execution_audit")trip(message,result);}
    return result;
  }
 private:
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
  bool record(const trajectory_msgs::JointTrajectory& message,const char* stage,const Audit& result){
    std::lock_guard<std::mutex> serialized(record_mutex_);boost::property_tree::ptree row;
    row.put("stage",stage);row.put("audit_sequence",++sequence_);row.put("candidate_stamp_ns",message.header.stamp.toNSec());row.put("candidate_wire_sequence",message.header.seq);
    row.put("parameter_sha256",engine_.errors().sha());row.put("trajectory_sha256",retain(message,"trajectory"));
    row.put("geometry_safe",result.safe);row.put("reason",result.reason);row.put("intervals",result.intervals);row.put("stop_origin_intervals",result.stop_origins);
    row.put("checked_centers",result.checked_centers);row.put("proof_budget_remaining",result.proof_budget_remaining);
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
  Safety engine_;std::once_flag started_;ros::CallbackQueue queue_;std::unique_ptr<ros::NodeHandle> node_;
  ros::Subscriber grid_;std::unique_ptr<ros::AsyncSpinner> spinner_;std::mutex record_mutex_;std::uint64_t sequence_=0;
};
}
