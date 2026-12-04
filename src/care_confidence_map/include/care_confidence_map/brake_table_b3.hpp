#pragma once
#include <care_confidence_map/brake_bound_b3.hpp>
#include <Eigen/Core>
#include <boost/property_tree/json_parser.hpp>
#include <openssl/sha.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <map>
#include <vector>

namespace care_confidence_map {
// One immutable B3 document. Both signoff and prediction call this API.
class BrakeTableB3 {
 public:
  struct Link {std::array<double,7> lever{};std::vector<double> e,s,r;};
  struct Value {double e,s,r,speed_upper;std::size_t bin;};
  static std::string digest(const std::string& file) {
    std::ifstream in(file,std::ios::binary);if(!in)throw std::runtime_error("Missing B3 document");
    SHA256_CTX ctx;SHA256_Init(&ctx);char data[65536];
    while(in){in.read(data,sizeof(data));SHA256_Update(&ctx,data,in.gcount());}
    unsigned char out[SHA256_DIGEST_LENGTH];SHA256_Final(out,&ctx);std::ostringstream text;
    for(auto c:out)text<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);
    return text.str();
  }
  void load(const std::string& file,const std::string& expected_sha) {
    if(expected_sha.size()!=64 || digest(file)!=expected_sha)throw std::runtime_error("B3 SHA256 mismatch");
    boost::property_tree::ptree root;boost::property_tree::read_json(file,root);
    if(root.get<std::string>("name")!="B3" || root.get<double>("hard_floor_m")!=.005)
      throw std::runtime_error("B3 contract mismatch");
    auto values=[](const boost::property_tree::ptree& p){std::vector<double> v;for(const auto& x:p)v.push_back(x.second.get_value<double>());return v;};
    nodes_=values(root.get_child("speed_upper_mps"));auto a=values(root.get_child("acceleration_rad_s2"));
    auto v=values(root.get_child("velocity_limits_rad_s"));
    if(a!=std::vector<double>({3,3,4,4,6,6,6}) || v.size()!=7 || nodes_.empty() || nodes_.front()!=0.)
      throw std::runtime_error("Invalid B3 domain");
    std::copy(a.begin(),a.end(),accel_.begin());std::copy(v.begin(),v.end(),velocity_.begin());
    age_=root.get<double>("guard.latency_s");k_=root.get<double>("k");sha_=expected_sha;
    if(age_<.05 || k_<1.)throw std::runtime_error("Invalid B3 age/coefficient");
    for(const auto& item:root.get_child("links")) {
      Link l;auto lever=values(item.second.get_child("lever_m"));if(lever.size()!=7)throw std::runtime_error("Invalid B3 lever");
      std::copy(lever.begin(),lever.end(),l.lever.begin());l.e=values(item.second.get_child("e_m"));
      l.s=values(item.second.get_child("s_m"));l.r=values(item.second.get_child("r_m"));
      if(l.e.size()!=nodes_.size() || l.s.size()!=nodes_.size() || l.r.size()!=nodes_.size())throw std::runtime_error("Incomplete B3 bins");
      for(std::size_t i=0;i<nodes_.size();++i) {
        if(!std::isfinite(l.r[i]) || l.e[i]<0 || l.s[i]<0 || std::abs(l.r[i]-.005-l.e[i]-l.s[i])>1e-10 ||
           (i && (nodes_[i]<=nodes_[i-1] || l.r[i]<l.r[i-1])))throw std::runtime_error("Invalid B3 r accounting");
      }
      links_[item.first]=l;
    }
    if(links_.size()!=7)throw std::runtime_error("B3 must include all seven moving links");
  }
  Value at(const std::string& link,double speed) const {
    if(!std::isfinite(speed) || speed<0 || speed>nodes_.back()+1e-12)throw std::runtime_error("B3 material speed outside domain");
    const auto& l=links_.at(link);auto it=std::lower_bound(nodes_.begin(),nodes_.end(),speed);
    const auto b=std::min(std::size_t(it-nodes_.begin()),nodes_.size()-1);
    // Direct call to the very function used to generate B3. No duplicate
    // stopping formula, and no second tracking-error term in s.
    double raw=k_*brakeBoxUpperB3(l.lever,nodes_[b],accel_,velocity_,age_).total_m;
    double s=std::max(l.s[b],raw);return {l.e[b],s,.005+l.e[b]+s,nodes_[b],b};
  }
  double speed(const std::string& link,const Eigen::VectorXd& dq) const {
    if(dq.size()!=7 || !dq.allFinite())throw std::runtime_error("Invalid B3 dq");
    const auto& l=links_.at(link);double result=0.;for(int j=0;j<7;++j){
      if(std::abs(dq[j])>velocity_[j]+1e-6)throw std::runtime_error("B3 physical joint domain exceeded");
      result+=l.lever[j]*std::abs(dq[j]);
    }return result;
  }
  const std::map<std::string,Link>& links()const{return links_;}
  const std::string& sha()const{return sha_;}
 private:
  std::map<std::string,Link> links_;std::vector<double> nodes_;std::array<double,7> accel_{},velocity_{};
  double age_=0.,k_=0.;std::string sha_;
};
} // namespace care_confidence_map
