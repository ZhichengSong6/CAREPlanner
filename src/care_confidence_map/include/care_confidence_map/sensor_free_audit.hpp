#pragma once
// Passive accepted-FREE provenance, after the map's occupied-endpoint veto.
// Numeric map cells and packet traversal are never changed by this journal.
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
namespace care_confidence_map {
class SensorFreeAudit {
 public:
  static bool enabled(){static const bool value=[](){const char* v=std::getenv("CARE_SENSOR_WRITE_AUDIT_LOG");return v&&std::string(v)=="true";}();return value;}
  static void packet(std::uint64_t ns,const std::vector<std::pair<std::uint32_t,std::uint32_t>>& cells){
    if(!enabled())return;static SensorFreeAudit log;std::lock_guard<std::mutex> guard(log.mutex_);
    for(const auto& cell:cells){log.stream_.write(reinterpret_cast<const char*>(&ns),8);
      log.stream_.write(reinterpret_cast<const char*>(&cell.first),4);log.stream_.write(reinterpret_cast<const char*>(&cell.second),4);}
    log.stream_.flush();if(!log.stream_)throw std::runtime_error("FREE provenance journal write failed");
  }
 private:
  SensorFreeAudit(){const char* directory=std::getenv("CARE_SENSOR_WRITE_AUDIT_DIR");
    if(!directory||!*directory)throw std::runtime_error("Missing FREE provenance directory");
    std::string name=std::string(directory)+"/sensor_free_"+std::to_string(getpid())+".bin";
    if(access(name.c_str(),F_OK)==0)throw std::runtime_error("Never reuse FREE provenance journal");
    stream_.open(name,std::ios::binary);if(!stream_)throw std::runtime_error("Cannot open FREE provenance journal");}
  std::ofstream stream_;std::mutex mutex_;
};
}
