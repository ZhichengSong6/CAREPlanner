#include <egocentric_arm_planner/oracle_step.hpp>
#include <cassert>
#include <iostream>

using egocentric_arm_planner::OracleStep;

int main(int argc,char** argv) {
  if (argc!=3) return 2;
  const std::string path=argv[1],sha=argv[2];
  OracleStep step;
  assert(!step.enabled());
  bool refused_file=false;
  try {step.load(path,std::string(64,'0'));} catch(const std::runtime_error&) {refused_file=true;}
  assert(refused_file && !step.enabled());
  step.load(path,sha);
  boost::property_tree::ptree original;read_json(path,original);
  const auto q_data=OracleStep::array<double,7>(original.get_child("q1_star"));
  const auto cell=OracleStep::array<int,3>(original.get_child("suggested_cell.index"));
  const auto p_data=OracleStep::array<double,3>(original.get_child("suggested_cell.center_m"));
  Eigen::VectorXd q=Eigen::Map<const Eigen::VectorXd>(q_data.data(),7);
  Eigen::Vector3d center=Eigen::Map<const Eigen::Vector3d>(p_data.data());
  const std::vector<std::string> joints={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  sensor_msgs::JointState measured;
  measured.name=joints;std::reverse(measured.name.begin(),measured.name.end());
  measured.header.stamp.fromNSec(1000000000);
  measured.velocity={.01,-.01,.0,.002,.0,.0,.0};
  using care_confidence_map::TrackingEvidenceGrid;
  auto grid=TrackingEvidenceGrid::make(39,39,35,{{-.95,-.95,0.}},.05);
  grid.header.frame_id="base_link";grid.header.stamp.fromNSec(1000000000);
  auto index=cell;std::string owner=sha;
  const auto test=[&](uint64_t src,uint64_t now) {return step.rejection(owner,index,center,q,src,now,measured,joints);};
  assert(test(1000000000,1050000000)=="oracle_map_source_unseen");
  step.map(grid);
  assert(test(1000000000,1050000000).empty());
  owner=std::string(64,'1');assert(test(1000000000,1050000000)=="oracle_sha_mismatch");owner=sha;
  ++index[0];assert(test(1000000000,1050000000)=="oracle_cell_mismatch");index=cell;
  center[0]=std::nextafter(center[0],center[0]+1.);assert(test(1000000000,1050000000)=="oracle_cell_mismatch");center[0]=p_data[0];
  q[2]=std::nextafter(q[2],q[2]+1.);assert(test(1000000000,1050000000)=="oracle_q_mismatch");q[2]=q_data[2];
  measured.velocity[5]=.01001;assert(test(1000000000,1050000000)=="oracle_not_stopped");
  measured.velocity[5]=NAN;assert(test(1000000000,1050000000)=="oracle_measured_state");measured.velocity[5]=0.;
  measured.name.back()=measured.name.front();assert(test(1000000000,1050000000)=="oracle_measured_state");
  measured.name.back()=joints.front();assert(test(1000000000,1100000000).empty());
  assert(test(1000000000,1100000001)=="oracle_map_age");
  assert(test(1000000000,999999999)=="oracle_map_age");
  measured.header.stamp.fromNSec(800000000);assert(test(1000000000,1050000000)=="oracle_measured_state");
  measured.header.stamp.fromNSec(1000000000);
  const auto offset=TrackingEvidenceGrid::offset(grid,cell[0],cell[1],cell[2]);
  grid.header.stamp.fromNSec(1020000000);step.map(grid);
  assert(test(1000000000,1050000000).empty());
  grid.header.stamp.fromNSec(1030000000);grid.data[offset]=2;step.map(grid);
  assert(test(1000000000,1050000000)=="oracle_cell_not_unknown");
  grid.header.stamp.fromNSec(1040000000);grid.data[offset]=0;step.map(grid);
  assert(test(1000000000,1050000000)=="oracle_cell_not_unknown");
  assert(test(1040000000,1050000000).empty());
  grid.header.frame_id="unbound";step.map(grid);
  assert(test(1040000000,1050000000)=="oracle_cell_not_unknown");
  step.load(path,sha,true);
  grid.header.frame_id="base_link";
  grid.header.stamp.fromNSec(1000000000);
  grid.data[offset]=1;
  step.map(grid);
  assert(test(1000000000,1050000000).empty());
  grid.data[offset]=2;
  step.map(grid);
  assert(test(1000000000,1050000000)=="oracle_cell_not_unknown");
  std::cout<<"Pinned G4 offer verified for "<<cell[0]<<','<<cell[1]<<','<<cell[2]<<" sha256="<<sha<<'\n';
}
