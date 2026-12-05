#pragma once
#include <care_confidence_map/tb1_motion.hpp>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <openssl/sha.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <limits>

namespace care_tb1 {
inline const std::array<std::string,7>& movingLinks(){
  static const std::array<std::string,7> value{{"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"}};return value;
}
inline std::string fileSha256(const std::string& path){
  std::ifstream stream(path,std::ios::binary);if(!stream)throw std::runtime_error("TB1 parameter file unavailable");
  SHA256_CTX state;SHA256_Init(&state);char data[65536];
  while(stream){stream.read(data,sizeof(data));SHA256_Update(&state,data,stream.gcount());}
  unsigned char digest[32];SHA256_Final(digest,&state);std::ostringstream text;
  for(auto byte:digest)text<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(byte);return text.str();
}
class ErrorEnvelope {
 public:
  struct Link {Joint lever{};std::vector<double> error;};
  void load(const std::string& path,const std::string& expected,const std::string& expected_role="TB1"){
    upper_.clear();links_.clear();
    sha_=fileSha256(path);if(sha_!=expected)throw std::runtime_error("TB1 parameter SHA mismatch");
    boost::property_tree::ptree root;boost::property_tree::read_json(path,root);
    const bool legacy=expected_role=="TB1";
    const bool split=expected_role=="M"||expected_role=="S";
    if(root.get<double>("hard_floor_m")!=.005 || (!legacy&&!split) ||
        (legacy && root.get<std::string>("schema")!="care_tb1_v1_candidate") ||
        (split && (root.get<std::string>("schema")!="care_tb2_split_v1" ||
                    root.get<std::string>("role")!=expected_role)))
      throw std::runtime_error("Braking parameter schema/h/role mismatch");
    role_=expected_role;
    parameters_.latency_ns=root.get<std::int64_t>("latency_ns");
    if(split && parameters_.latency_ns!=21000000)throw std::runtime_error("TB2 requires frozen21ms latency");
    parameters_.maximum_state_age_ns=root.get<std::int64_t>("maximum_state_age_ns");
    parameters_.limiter_period_ns=root.get<std::int64_t>("limiter_period_ns");
    if(parameters_.latency_ns<10000000||parameters_.maximum_state_age_ns!=50000000||parameters_.limiter_period_ns!=10000000)
      throw std::runtime_error("TB1 timing contract differs from frozen chain");
    std::size_t j=0;for(const auto& entry:root.get_child("acceleration_rad_s2")){
      if(j>=7||entry.second.get_value<double>()!=parameters_.acceleration[j++])throw std::runtime_error("TB1 acceleration mismatch");}
    if(j!=7)throw std::runtime_error("TB1 acceleration dimensions");
    for(const auto& entry:root.get_child("speed_upper_mps"))upper_.push_back(entry.second.get_value<double>());
    if(upper_.empty()||upper_[0]!=0.)throw std::runtime_error("TB1 missing zero-speed bin");
    for(std::size_t i=1;i<upper_.size();++i)if(!std::isfinite(upper_[i])||upper_[i]<=upper_[i-1])throw std::runtime_error("Invalid TB1 speed bins");
    for(const auto& name:movingLinks()){
      Link link;std::size_t axis=0;
      for(const auto& entry:root.get_child("lever_m."+name)){
        const auto value=entry.second.get_value<double>();if(axis>=7||!std::isfinite(value)||value<0.)throw std::runtime_error("Invalid TB1 lever");link.lever[axis++]=value;}
      if(axis!=7)throw std::runtime_error("TB1 lever dimensions");
      for(const auto& entry:root.get_child("e_m."+name)){
        if(entry.second.data()=="null")link.error.push_back(std::numeric_limits<double>::quiet_NaN());
        else{const auto value=entry.second.get_value<double>();if(!std::isfinite(value)||value<0.)throw std::runtime_error("Invalid TB1 tracking error");link.error.push_back(value);}}
      if(link.error.size()!=upper_.size())throw std::runtime_error("TB1 error-bin dimensions");links_[name]=std::move(link);
    }
  }
  double speed(const std::string& name,const Joint& velocity)const{
    const auto& l=links_.at(name);double result=0.;for(std::size_t j=0;j<7;++j)result+=l.lever[j]*std::abs(velocity[j]);return result;
  }
  double error(const std::string& name,double speed)const{
    if(!std::isfinite(speed)||speed<0.)throw std::runtime_error("Invalid TB1 source speed");
    if(speed<=1e-9)speed=0.;const auto found=std::lower_bound(upper_.begin(),upper_.end(),speed);
    if(found==upper_.end())throw std::runtime_error("TB1 speed outside measured error domain");
    const double e=links_.at(name).error[found-upper_.begin()];
    if(!std::isfinite(e))throw std::runtime_error("TB1 unsupported error bin: "+name);return e;
  }
  double materialPad(const std::string& name,const Joint& joint_pad)const{
    double result=0.;for(std::size_t j=0;j<7;++j)result+=links_.at(name).lever[j]*std::abs(joint_pad[j]);return result;
  }
  const std::string& role()const{return role_;}
  const Parameters& parameters()const{return parameters_;}
  const std::string& sha()const{return sha_;}
 private:
  Parameters parameters_;std::vector<double> upper_;std::map<std::string,Link> links_;std::string sha_,role_;
};
}
