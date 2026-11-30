#pragma once

#include <care_confidence_map/tracking_evidence_grid.hpp>
#include <sensor_msgs/JointState.h>
#include <boost/property_tree/json_parser.hpp>
#include <openssl/sha.h>
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace egocentric_arm_planner {

// An offline G4 target is an offer of a task objective, never a motion or map certificate.
class OracleStep {
 public:
  using Cell = std::array<int,3>;
  using Stamp = uint64_t;
  bool enabled() const { return !sha_.empty(); }
  const std::string& sha() const { return sha_; }
  const Cell& index() const { return index_; }
  Stamp latestMap() const { return maps_.empty() ? 0 : maps_.back().first; }

  static std::string digest(const std::string& bytes) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(bytes.data()),bytes.size(),hash);
    std::ostringstream result; result<<std::hex<<std::setfill('0');
    for (unsigned char v:hash) result<<std::setw(2)<<unsigned(v);
    return result.str();
  }

  template<class T,std::size_t N>
  static std::array<T,N> array(const boost::property_tree::ptree& tree) {
    if (tree.size()!=N || !tree.data().empty()) throw std::runtime_error("oracle_array_size");
    std::array<T,N> out{}; std::size_t i=0;
    for (const auto& entry:tree) {
      if (!entry.first.empty() || !entry.second.empty()) throw std::runtime_error("oracle_array_shape");
      out[i++]=entry.second.get_value<T>();
    }
    return out;
  }

  void load(const std::string& path,const std::string& expected,bool handoff_only=false) {
    std::ifstream input(path,std::ios::binary);
    if (!input || expected.size()!=64) throw std::runtime_error("missing_oracle_step_identity");
    const std::string bytes{std::istreambuf_iterator<char>(input),std::istreambuf_iterator<char>()};
    if (digest(bytes)!=expected) throw std::runtime_error("oracle_step_hash_mismatch");
    std::istringstream stream(bytes);boost::property_tree::ptree doc;read_json(stream,doc);
    const auto q=array<double,7>(doc.get_child("q1_star"));
    const auto cell=array<int,3>(doc.get_child("suggested_cell.index"));
    const auto center=array<double,3>(doc.get_child("suggested_cell.center_m"));
    if (std::any_of(q.begin(),q.end(),[](double x){return !std::isfinite(x);}))
      throw std::runtime_error("oracle_step_nonfinite");
    for (int j=0;j<3;++j) {
      if (cell[j]<0 || !std::isfinite(center[j])) throw std::runtime_error("oracle_step_cell");
    }
    index_=cell;center_=center;q_=q;sha_=expected;handoff_only_=handoff_only;maps_.clear();
  }

  // Retain the state of this single pinned cell, with its authentic full-grid stamp.
  void map(const sensor_msgs::PointCloud2& cloud) {
    using care_confidence_map::TrackingEvidenceGrid;
    const Stamp stamp=cloud.header.stamp.toNSec();
    if (!enabled() || !stamp || (!maps_.empty() && stamp<latestMap())) return;
    const auto x=index_[0],y=index_[1],z=index_[2];
    bool admissible=false;
    if (cloud.header.frame_id=="base_link" && TrackingEvidenceGrid::valid(cloud) &&
        unsigned(x)<cloud.height && unsigned(y)<cloud.width && unsigned(z)<cloud.fields[4].count) {
      std::array<double,4> column{};
      std::memcpy(column.data(),cloud.data.data()+std::size_t(x)*cloud.row_step+std::size_t(y)*cloud.point_step,sizeof(column));
      const double res=column[3];column[2]+=z*res;
      bool lattice=std::isfinite(res) && std::abs(res-.05)<1e-10;
      for (int j=0;j<3;++j) lattice=lattice && std::isfinite(column[j]) && std::abs(column[j]-center_[j])<1e-8;
      const auto state=TrackingEvidenceGrid::state(cloud,x,y,z);
      admissible=lattice && (state==0 || (handoff_only_ && state==1));
    }
    // If the same stamp has conflicting native evidence it cannot certify UNKNOWN.
    if (!maps_.empty() && maps_.back().first==stamp) {maps_.back().second &= admissible;return;}
    maps_.emplace_back(stamp,admissible);
    while (maps_.size()>32 || stamp-maps_.front().first>100000000ULL) maps_.pop_front();
  }

  std::string rejection(const std::string& sha,const Cell& index,const Eigen::Vector3d& center,
                        const Eigen::VectorXd& q,Stamp source,Stamp now,const sensor_msgs::JointState& measured,
                        const std::vector<std::string>& order) const {
    if (!enabled() || sha!=sha_) return "oracle_sha_mismatch";
    if (index!=index_ || !std::equal(center_.begin(),center_.end(),center.data())) return "oracle_cell_mismatch";
    if (q.size()!=7 || !std::equal(q_.begin(),q_.end(),q.data())) return "oracle_q_mismatch";
    if (!source || source>now || now-source>100000000ULL || latestMap()>now) return "oracle_map_age";
    const auto i=std::find_if(maps_.begin(),maps_.end(),[source](const auto& p){return p.first==source;});
    if (i==maps_.end()) return "oracle_map_source_unseen";
    if (!std::all_of(i,maps_.end(),[](const auto& p){return p.second;})) return "oracle_cell_not_unknown";
    const Stamp m=measured.header.stamp.toNSec();
    if (!m || m>now || now-m>150000000ULL || order.size()!=7) return "oracle_measured_state";
    for (const auto& name:order) {
      auto pos=std::find(measured.name.begin(),measured.name.end(),name);
      if (pos==measured.name.end() || std::find(std::next(pos),measured.name.end(),name)!=measured.name.end())
        return "oracle_measured_state";
      auto j=static_cast<std::size_t>(pos-measured.name.begin());
      if (j>=measured.velocity.size() || !std::isfinite(measured.velocity[j])) return "oracle_measured_state";
      if (std::abs(measured.velocity[j])>.01) return "oracle_not_stopped";
    }
    return {};
  }

 private:
  bool handoff_only_ = false;
  std::string sha_;
  Cell index_{};
  std::array<double,3> center_{};
  std::array<double,7> q_{};
  std::deque<std::pair<Stamp,bool>> maps_;
};
} // namespace egocentric_arm_planner
