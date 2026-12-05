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
  struct Record {std::uint64_t source_ns,write_ns,revision;std::uint32_t cell,sensors;};
  static_assert(sizeof(Record)==32,"FREE journal wire must be32bytes");
  static bool enabled(){static const bool value=[](){const char* v=std::getenv("CARE_SENSOR_WRITE_AUDIT_LOG");return v&&std::string(v)=="true";}();return value;}
  static void packet(const std::vector<Record>& cells){
    if(!enabled())return;static SensorFreeAudit log;std::lock_guard<std::mutex> guard(log.mutex_);
    if(!cells.empty())log.stream_.write(reinterpret_cast<const char*>(cells.data()),cells.size()*sizeof(Record));
    log.stream_.flush();if(!log.stream_)throw std::runtime_error("FREE provenance journal write failed");
  }
 private:
  SensorFreeAudit(){const char* directory=std::getenv("CARE_SENSOR_WRITE_AUDIT_DIR");
    if(!directory||!*directory)throw std::runtime_error("Missing FREE provenance directory");
    std::string name=std::string(directory)+"/sensor_free_"+std::to_string(getpid())+".bin";
    if(access(name.c_str(),F_OK)==0)throw std::runtime_error("Never reuse FREE provenance journal");
    stream_.open(name,std::ios::binary);if(!stream_)throw std::runtime_error("Cannot open FREE provenance journal");
    std::ofstream schema(name+".schema.json");
    schema<<"{\"schema\":2,\"record_bytes\":32,\"endianness\":\"little\",\"columns\":[\"source_ns:u64\",\"write_ns:u64\",\"revision:u64\",\"cell:u32\",\"sensors:u32\"]}\n";
    if(!schema.flush())throw std::runtime_error("Cannot persist FREE journal schema");}
  std::ofstream stream_;std::mutex mutex_;
};
}
