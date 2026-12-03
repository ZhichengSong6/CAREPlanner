#include <care_confidence_map/anti_trap.hpp>
// Offline: the exact production path-margin function, with recorded inputs.
#include <care_confidence_map/unified_reference_audit.hpp>
#include <boost/property_tree/json_parser.hpp>
#include <iostream>
#include <iomanip>
using namespace care_confidence_map;
int main(int argc,char** argv) {
 if(argc!=4)return 2;
 try {
  TrajectoryRiskEvaluator fk;VbcPrimitiveModel geom;UnifiedMargin table;std::string error;
  if(!fk.initializeKinematics(argv[1],"base_link",&error)||!geom.load(argv[2],{"base_link"},&error))throw std::runtime_error(error);
  table.load(argv[3],argv[2],fk.activeJointNames(),.005);auto occupied=loadTrackingMargins(argv[2]);
  std::string line;const std::vector<int> mapping{0,1,2,3,4,5,6};
  while(std::getline(std::cin,line)) {
   if(line.empty())continue;
   boost::property_tree::ptree j;std::istringstream stream(line);boost::property_tree::read_json(stream,j);
   auto cloud=TrackingEvidenceGrid::make(38,38,23,{{-.95,-.95,0.}},.05);cloud.header.frame_id="base_link";cloud.header.stamp.fromNSec(1);
   std::ifstream file(j.get<std::string>("grid"),std::ios::binary);
   for(int x=0;x<38;++x)for(int y=0;y<38;++y)file.read(reinterpret_cast<char*>(cloud.data.data()+TrackingEvidenceGrid::offset(cloud,x,y,0)),23);
   if(!file||file.peek()!=EOF)throw std::runtime_error("Invalid complete grid");
   VbcGrid grid;if(!unifiedGrid(cloud,grid))throw std::runtime_error("Invalid grid layout");
   trajectory_msgs::JointTrajectory trajectory;trajectory.joint_names=fk.activeJointNames();std::vector<Eigen::VectorXd> q;std::vector<int> indices;std::vector<double> times;
   for(const auto& r:j.get_child("knots")) {
    trajectory_msgs::JointTrajectoryPoint point;point.time_from_start=ros::Duration(r.second.get<double>("t"));
    for(const auto& v:r.second.get_child("q"))point.positions.push_back(v.second.get_value<double>());
    for(const auto& v:r.second.get_child("v"))point.velocities.push_back(v.second.get_value<double>());
    if(point.positions.size()!=7||point.velocities.size()!=7)throw std::runtime_error("Invalid trajectory dimensions");
    q.push_back(Eigen::Map<Eigen::VectorXd>(point.positions.data(),7));indices.push_back(indices.size());times.push_back(point.time_from_start.toSec());trajectory.points.push_back(point);
   }
   UnifiedWitness w;std::string result;ReferencePhaseSchedule schedule;
   try {
    if(j.get<bool>("measured_check",false)) {
     Eigen::VectorXd qm(7),vm(7);int k=0;for(const auto& v:j.get_child("measured_q"))qm[k++]=v.second.get_value<double>();k=0;for(const auto& v:j.get_child("measured_v"))vm[k++]=v.second.get_value<double>();
     std::vector<VbcPrimitiveFrame> frames;if(!geom.computeTrajectory(fk,{qm},&frames,&error))throw std::runtime_error(error);
     if(!unifiedFrame(table,frames[0],vm,cloud,grid,occupied,false,0.,w))result="measured_frame_check";
    }
    if(result.empty())result=auditUnifiedReference(table,geom,fk,trajectory,mapping,q,indices,times,trajectoryCurvatures(trajectory,mapping),cloud,grid,occupied,schedule,w);
   } catch(const UnsupportedUnifiedSpeed&){result="unsupported_speed";}
   if(result=="pass" && j.get<bool>("anti_trap",false)) {
    Eigen::Vector3d goal;int k=0;for(const auto& v:j.get_child("goal_xyz"))goal[k++]=v.second.get_value<double>();
    int active;double gap;if(!antiTrapAudit(table,geom,fk,q,times,cloud,grid,&goal,w,active,gap))result="anti_trap_approach";
   }
   double speed=0.;
   if(!w.link.empty() && result!="measured_frame_check") {
    std::vector<VbcPrimitiveFrame> frames;std::vector<int> steps;std::vector<double> starts;
    auto curves=trajectoryCurvatures(trajectory,mapping);
    if(geom.computeContinuousTrajectory(fk,q,indices,times,&frames,&steps,&starts,&error,true,curves)) {
     auto bounds=referenceIntervalSpeedBounds(trajectory,mapping,q,times,curves,starts,frames);
     for(size_t f=0;f<starts.size();++f)if(std::abs(starts[f]-w.phase)<1e-10){speed=table.speed(w.link,bounds[f]);break;}
    }
   }
   std::cout<<std::setprecision(17)<<"{\"result\":\""<<result<<"\",\"pass\":"<<(result=="pass"?"true":"false")<<",\"link\":\""<<w.link<<"\",\"cell\":"<<(w.has_cell?(w.cell.x()*38+w.cell.y())*23+w.cell.z():-1)<<",\"phase_s\":"<<w.phase<<",\"d_m\":"<<w.raw<<",\"predicted_m\":"<<w.predicted<<",\"r_m\":"<<w.reserve<<",\"speed_proxy_mps\":"<<speed<<"}"<<std::endl;
  }
 }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
