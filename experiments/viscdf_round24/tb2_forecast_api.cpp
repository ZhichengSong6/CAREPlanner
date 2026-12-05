// Offline adapter only. All motion and continuous UNKNOWN checks are the
// same header functions linked into the actual selector and monitor.
#include <care_confidence_map/tb1_safety.hpp>
#include <memory>
namespace {std::unique_ptr<care_tb1::Safety> engine;std::set<std::size_t> mask;std::string error;}
extern "C" const char* tb1_forecast_error(){return error.c_str();}
extern "C" int tb1_forecast_init(const char* parameters,const char* sha,const char* fk,const char* primitives,const char* maskfile,const char* role){
  try{if(engine && engine->errors().role()!=role)throw std::runtime_error("Cannot replace a loaded TB2 role in this process");engine.reset(new care_tb1::Safety);engine->initialize(parameters,sha,fk,primitives,maskfile,role);
    boost::property_tree::ptree tree;boost::property_tree::read_json(maskfile,tree);mask.clear();
    for(const auto& row:tree.get_child("voxels")){std::vector<int> index;
      for(const auto& value:row.second.get_child("index"))index.push_back(value.second.get_value<int>());
      mask.insert((index[0]*38+index[1])*23+index[2]);}
    return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}

namespace {
care_tb1::Grid makeGrid(const unsigned char* states){
    sensor_msgs::PointCloud2Ptr wire(new sensor_msgs::PointCloud2);wire->height=38;wire->width=38;wire->point_step=55;wire->row_step=38*55;wire->data.resize(38*wire->row_step);wire->fields.resize(5);
    for(int j=0;j<4;++j){auto& field=wire->fields[j];field.name=std::vector<std::string>{"x","y","z","resolution"}[j];field.offset=8*j;field.datatype=sensor_msgs::PointField::FLOAT64;field.count=1;}
    wire->fields[4].name="state";wire->fields[4].offset=32;wire->fields[4].datatype=sensor_msgs::PointField::UINT8;wire->fields[4].count=23;
    for(int x=0;x<38;++x)for(int y=0;y<38;++y){const double metadata[4]={-.95+.05*x,-.95+.05*y,0.,.05};
      auto* column=wire->data.data()+x*wire->row_step+y*55;std::memcpy(column,metadata,32);std::memcpy(column+32,states+(x*38+y)*23,23);}
    care_tb1::Grid grid;grid.mask=mask;grid.read(wire);return grid;
}
}
extern "C" int tb1_forecast(const double* q,const double* dq,std::int64_t state_stamp,std::int64_t decision,
    const std::int64_t* command_stamps,const double* commands,int command_count,const unsigned char* states,double* result){
  try{
    if(!engine||command_count<1)throw std::runtime_error("TB1 forecast not initialized or empty history");
    care_tb1::State state;state.stamp_ns=state_stamp;std::copy_n(q,7,state.q.begin());std::copy_n(dq,7,state.dq.begin());
    std::vector<care_tb1::Command> history(command_count);for(int i=0;i<command_count;++i){history[i].effective_ns=command_stamps[i];std::copy_n(commands+7*i,7,history[i].velocity.begin());}
    const auto grid=makeGrid(states);const auto forecast=engine->counterfactual(state,decision,history,grid);
    result[0]=forecast.raw_lower_m;result[1]=forecast.tube_lower_m;
    const auto names=care_tb1::movingLinks();const auto it=std::find(names.begin(),names.end(),forecast.raw.link);
    result[2]=it==names.end()?-1.:double(it-names.begin());
    result[3]=forecast.raw.point.x();result[4]=forecast.raw.point.y();result[5]=forecast.raw.point.z();
    result[6]=forecast.raw.proof_budget_remaining;result[7]=forecast.tube.proof_budget_remaining;
    for(int j=0;j<7;++j)result[8+j]=engine->errors().speed(names[j],forecast.prediction.decision_command);
    const auto tube_link=std::find(names.begin(),names.end(),forecast.tube.link);
    result[15]=tube_link==names.end()?-1.:double(tube_link-names.begin());
    for(int j=0;j<3;++j)result[16+j]=forecast.tube.point[j];
    result[19]=forecast.tube.distance_m;result[20]=forecast.tube.required_m;
    result[21]=forecast.tube.origin_interval_pad_m;result[22]=forecast.tube.time_s;
    return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}

extern "C" int tb1_boundary(const double* q,const double* dq,std::int64_t state_stamp,std::int64_t decision,
    const std::int64_t* command_stamps,const double* commands,int command_count,std::uint64_t seed,double* result){
  try{
    if(!engine||command_count<1)throw std::runtime_error("TB1 boundary not initialized or empty history");
    care_tb1::State state;state.stamp_ns=state_stamp;std::copy_n(q,7,state.q.begin());std::copy_n(dq,7,state.dq.begin());
    std::vector<care_tb1::Command> history(command_count);for(int i=0;i<command_count;++i){history[i].effective_ns=command_stamps[i];std::copy_n(commands+7*i,7,history[i].velocity.begin());}
    std::vector<unsigned char> unknown(38*38*23,0);const auto grid=makeGrid(unknown.data());Eigen::Vector3d point;std::size_t cell;
    if(!engine->boundaryPoint(state,decision,history,grid,seed,&point,&cell))return 2;
    for(int j=0;j<3;++j)result[j]=point[j];result[3]=cell;return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}

extern "C" int tb1_reference_audit(const std::int64_t* relative_ns,const double* q,const double* v,int count,
    const unsigned char* states,std::int64_t now,double* result){
  try{
    if(!engine||count<1)throw std::runtime_error("TB1 reference audit not initialized or empty");
    const auto grid=makeGrid(states);sensor_msgs::PointCloud2Ptr wire(new sensor_msgs::PointCloud2(*grid.wire));wire->header.stamp.fromNSec(now);engine->grid(wire);
    ros::Time::init();ros::Time stamp;stamp.fromNSec(now);ros::Time::setNow(stamp);
    trajectory_msgs::JointTrajectory trajectory;trajectory.joint_names=engine->jointNames();trajectory.header.stamp=stamp;
    for(int i=0;i<count;++i){trajectory_msgs::JointTrajectoryPoint point;point.time_from_start.fromNSec(relative_ns[i]);
      point.positions.assign(q+7*i,q+7*(i+1));point.velocities.assign(v+7*i,v+7*(i+1));trajectory.points.push_back(point);}
    const auto audit=engine->audit(trajectory,double(now)*1e-9);
    result[0]=audit.safe?1.:0.;result[1]=audit.stop_origins;result[2]=audit.intervals;result[3]=audit.proof_budget_remaining;
    result[4]=audit.minimum_slack;result[5]=audit.has_blocker?1.:0.;
    const auto names=care_tb1::movingLinks();const auto found=std::find(names.begin(),names.end(),audit.link);
    result[6]=found==names.end()?-1.:double(found-names.begin());
    for(int j=0;j<3;++j)result[7+j]=audit.point[j];
    result[10]=audit.time_s;result[11]=audit.distance_m;result[12]=audit.required_m;
    error=audit.reason;return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}
