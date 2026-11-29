// Drive the production temporal selector's G2 hook with timestamped archived inputs.
#define main temporal_selector_original_main
#include "../../src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp"
#undef main
#include <boost/make_shared.hpp>
#include <fstream>
#include <iomanip>

struct VbcPrimitiveReplay {
  using Tree = boost::property_tree::ptree;
  TrajectoryVbcTemporalClusterNode node;

  static std::vector<double> values(const Tree& src, const char* name) {
    std::vector<double> out;
    for (const auto& v : src.get_child(name)) out.push_back(v.second.get_value<double>());
    if (out.size()!=7) throw std::runtime_error("Seven joints required");
    return out;
  }

  void run(const Tree& config) {
    using namespace care_confidence_map;
    std::string error;
    const auto urdf=config.get<std::string>("primitive");
    if (!node.evaluator_.initializeKinematics(config.get<std::string>("robot"),"base_link",&error)
        || !node.speed_geometry_.load(urdf,{"base_link"},&error)) throw std::runtime_error(error);
    node.unified_.load(config.get<std::string>("table"),urdf,node.evaluator_.activeJointNames(),.005);
    node.tracking_margins_=loadTrackingMargins(urdf);
    const std::vector<int> mapping{0,1,2,3,4,5,6};
    const auto& shape=config.get_child("shape");
    std::vector<int> dims;
    for (const auto& i:shape) dims.push_back(i.second.get_value<int>());
    std::array<double,3> origin;
    size_t c=0;
    for (const auto& x:config.get_child("origin")) origin.at(c++)=x.second.get_value<double>();
    if (c!=3 || dims.size()!=3) throw std::runtime_error("Invalid map");
    for (const auto& item:config.get_child("trials")) {
      const Tree& t=item.second;
      auto grid=boost::make_shared<sensor_msgs::PointCloud2>(
          TrackingEvidenceGrid::make(dims[0],dims[1],dims[2],origin,config.get<double>("res")));
      grid->header.frame_id="base_link";grid->header.stamp.fromNSec(t.get<uint64_t>("map_ns"));
      std::ifstream cells(t.get<std::string>("grid"),std::ios::binary);
      for (int a=0;a<dims[0];++a) for (int b=0;b<dims[1];++b)
        cells.read(reinterpret_cast<char*>(grid->data.data()+TrackingEvidenceGrid::offset(*grid,a,b,0)),dims[2]);
      if (!cells || cells.peek()!=EOF) throw std::runtime_error("Incomplete native grid");
      auto state=boost::make_shared<sensor_msgs::JointState>();
      state->name=node.evaluator_.activeJointNames();
      state->header.stamp.fromNSec(t.get<uint64_t>("joint_ns"));
      state->position=values(t,"q");state->velocity=values(t,"v");
      node.latest_measured_=state;node.unified_grid_=grid;
      ros::Time now;now.fromNSec(t.get<uint64_t>("now_ns"));ros::Time::setNow(now);
      trajectory_msgs::JointTrajectory path;
      path.joint_names=state->name;
      std::vector<Eigen::VectorXd> q;
      std::vector<int> indices;
      std::vector<double> times;
      for (const auto& row:t.get_child("knots")) {
        trajectory_msgs::JointTrajectoryPoint point;
        point.positions=values(row.second,"q");point.velocities=values(row.second,"v");
        point.time_from_start.fromNSec(row.second.get<int64_t>("t_ns"));
        q.push_back(Eigen::Map<const Eigen::VectorXd>(point.positions.data(),7));
        indices.push_back(path.points.size());times.push_back(point.time_from_start.toSec());
        path.points.push_back(point);
      }
      auto curves=trajectoryCurvatures(path,mapping);
      node.unified_witness_=UnifiedWitness();node.unified_witness_.result="state_evidence";
      node.certifyUnifiedPath(path,mapping,q,indices,times,curves);
      const auto& w=node.unified_witness_;
      std::cout<<std::setprecision(17)<<"offline_decision "<<t.get<std::string>("id")<<" "<<w.result<<" "
               <<w.blocker<<" "<<(w.link.empty()?"none":w.link)<<" "<<w.cell.x()<<" "<<w.cell.y()<<" "
               <<w.cell.z()<<" "<<w.phase<<" "<<w.raw<<" "<<w.predicted<<" "<<w.reserve<<"\n";
    }
  }
};

int main(int argc,char** argv) {
  if (argc!=2) return 2;
  ros::init(argc,argv,"round7_archived_selector",ros::init_options::AnonymousName|ros::init_options::NoRosout);
  try {
    boost::property_tree::ptree config;boost::property_tree::read_json(argv[1],config);
    VbcPrimitiveReplay test;test.run(config);
    return 0;
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";return 1;
  }
}
