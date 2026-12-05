#pragma once
// Passive client receipt: no map query, safety decision or service field changes.
#include <openssl/sha.h>
#include <ros/ros.h>
#include <ros/serialization.h>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <sstream>
#include <iomanip>
#include <unistd.h>

namespace care_confidence_map {
class MapUseAudit {
 public:
  static std::string digest(const std::vector<std::uint8_t>& bytes) {
    unsigned char hash[SHA256_DIGEST_LENGTH];SHA256(bytes.data(),bytes.size(),hash);
    std::ostringstream text;for(auto byte:hash)text<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(byte);return text.str();
  }
  static bool enabled() { static const bool on=[] {
    const char* v=std::getenv("CARE_MAP_USE_AUDIT_LOG");return v&&std::string(v)=="true";}();return on; }
  static void beginEvaluation(std::uint64_t candidate) {
    if(!enabled())return;auto& log=instance();std::lock_guard<std::mutex> lock(log.mutex_);
    log.current_candidate_=candidate;log.current_query_=0;++log.evaluation_;
  }
  static void finishEvaluation(std::uint64_t candidate,const char* outcome) {
    if(!enabled())return;auto& log=instance();std::lock_guard<std::mutex> lock(log.mutex_);
    log.links_<<"{\"pid\":"<<getpid()<<",\"evaluation\":"<<log.evaluation_<<",\"candidate_stamp_ns\":"<<candidate
      <<",\"query_sequence\":"<<(candidate==log.current_candidate_?log.current_query_:0)
      <<",\"node\":\""<<ros::this_node::getName()<<"\",\"outcome\":\""<<outcome
      <<"\",\"monotonic_ns\":"<<ros::SteadyTime::now().toNSec()<<"}\n";
    if(!log.links_.flush())throw std::runtime_error("Map evaluation link write failed");
  }
  static std::string identityFields(std::uint64_t candidate) {
    if(!enabled())return "";auto& log=instance();std::lock_guard<std::mutex> lock(log.mutex_);
    if(candidate!=log.current_candidate_)throw std::runtime_error("Map evaluation identity mismatch");
    return " map_audit_pid="+std::to_string(getpid())+" map_audit_evaluation="+std::to_string(log.evaluation_)
      +" map_audit_query="+std::to_string(log.current_query_);
  }
  template<class Service> static void record(const Service& srv,std::uint64_t candidate,
      const std::string& role,std::uint64_t received_sim_ns,std::uint64_t received_wall_ns) {
    if(!enabled())return;
    std::vector<std::uint8_t> in(ros::serialization::serializationLength(srv.request)),out(ros::serialization::serializationLength(srv.response));
    ros::serialization::OStream si(in.data(),in.size()),so(out.data(),out.size());
    ros::serialization::serialize(si,srv.request);ros::serialization::serialize(so,srv.response);
    auto& log=instance();std::lock_guard<std::mutex> lock(log.mutex_);
    log.current_query_=log.sequence_+1;
    log.stream_<<"{\"pid\":"<<getpid()<<",\"sequence\":"<<++log.sequence_<<",\"candidate_stamp_ns\":"<<candidate
      <<",\"node\":\""<<ros::this_node::getName()<<"\",\"role\":\""<<role
      <<"\",\"instance\":\""<<srv.response.evidence_instance<<"\",\"revision\":"<<srv.response.evidence_revision
      <<",\"query_sim_ns\":"<<srv.response.evidence_stamp.toNSec()<<",\"received_sim_ns\":"<<received_sim_ns
      <<",\"received_wall_ns\":"<<received_wall_ns<<",\"request_sha256\":\""<<digest(in)
      <<"\",\"response_sha256\":\""<<digest(out)<<"\"}\n";
    log.stream_.flush();if(!log.stream_)throw std::runtime_error("Map consumption audit write failed");
  }
 private:
  static MapUseAudit& instance(){static MapUseAudit value;return value;}
  MapUseAudit(){const char* p=std::getenv("CARE_MAP_USE_AUDIT_DIR");
    if(!p||!*p)throw std::runtime_error("Map audit requires enrolled directory");
    const std::string name=std::string(p)+"/map_use_"+std::to_string(getpid())+".jsonl";
    if(access(name.c_str(),F_OK)==0)throw std::runtime_error("Never reuse map audit file");
    stream_.open(name);if(!stream_)throw std::runtime_error("Cannot open map consumption audit");
    const std::string link=std::string(p)+"/evaluation_links_"+std::to_string(getpid())+".events";
    if(access(link.c_str(),F_OK)==0)throw std::runtime_error("Never reuse map evaluation link file");
    links_.open(link);if(!links_)throw std::runtime_error("Cannot open map evaluation link audit");}
  std::ofstream stream_,links_;std::mutex mutex_;std::uint64_t sequence_=0,evaluation_=0,current_candidate_=0,current_query_=0;
};
}
