#pragma once
#include <openssl/sha.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <type_traits>

namespace care_confidence_map {
inline bool snapshotReceiptEnabled(){const auto* p=std::getenv("CARE_AUDIT_SNAPSHOT_RECORD");return p && std::string(p)=="true";}
// Canonical host little-endian scalar bytes, no C++ object padding. Schema and
// endianness are recorded by the producer. Floating values retain every bit.
template<class T> inline void receiptScalar(std::string& bytes,const T& value){
  static_assert(std::is_arithmetic<T>::value,"scalar required");
  bytes.append(reinterpret_cast<const char*>(&value),sizeof(T));
}
inline std::string receiptHash(const std::string& bytes){
  unsigned char hash[SHA256_DIGEST_LENGTH];SHA256(reinterpret_cast<const unsigned char*>(bytes.data()),bytes.size(),hash);
  std::ostringstream out;out<<std::hex<<std::setfill('0');for(auto b:hash)out<<std::setw(2)<<unsigned(b);return out.str();
}
template<class Vector> inline void receiptVector(std::string& bytes,const Vector& values){
  receiptScalar(bytes,std::uint64_t(values.size()));for(const auto& v:values)receiptScalar(bytes,v);
}
}
