// Offline ABI into the SAME production geometry, table and monitor predictor.
#include <care_confidence_map/brake_safety_b3.hpp>
#include <memory>
using namespace care_confidence_map;
namespace {std::unique_ptr<BrakeSafetyB3> engine;std::string error;}
extern "C" const char* b3_probe_error(){return error.c_str();}
extern "C" int b3_signoff_off_replay(const double* knots,int n){
  try{trajectory_msgs::JointTrajectory msg;msg.joint_names={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    for(int i=0;i<n;++i){trajectory_msgs::JointTrajectoryPoint p;const double* row=knots+22*i;
      p.positions.assign(row,row+7);p.velocities.assign(row+7,row+14);p.accelerations.assign(row+14,row+21);p.time_from_start.fromNSec(row[21]);msg.points.push_back(p);}
    if(!acceptBrakeSignoffB3(msg,"planner_signoff") || !acceptBrakeSignoffB3(msg,"execution_audit"))return 1;
    return 0;
  }catch(const std::exception& e){error=e.what();return 2;}}
extern "C" int b3_probe_init(const char* table,const char* sha,const char* fk,const char* primitive,const char* mask){
  try{setenv("CARE_B3_TABLE",table,1);setenv("CARE_B3_SHA256",sha,1);setenv("CARE_B3_FK_URDF",fk,1);
    setenv("CARE_B3_PRIMITIVE_URDF",primitive,1);setenv("CARE_B3_FIXED_MASK",mask,1);
    ros::Time::init();ros::Time::setNow(ros::Time(100,0));engine.reset(new BrakeSafetyB3);engine->initialize();return 0;
  }catch(const std::exception& e){error=e.what();return 1;}}
extern "C" int b3_probe_distances(const double* qs,int n,const double* points,int np,double* out){
  try{std::vector<Eigen::Vector3d> p;for(int j=0;j<np;++j)p.emplace_back(points[3*j],points[3*j+1],points[3*j+2]);
    for(int i=0;i<n;++i){Eigen::Map<const Eigen::VectorXd> q(qs+7*i,7);auto v=engine->pointDistancesBatch(q,p);std::copy(v.begin(),v.end(),out+7*i*np);}return 0;
  }catch(const std::exception& e){error=e.what();return 1;}}
extern "C" int b3_probe_predict(const double* q,const double* dq,const int* ids,int count,double* out){
  try{sensor_msgs::PointCloud2Ptr p(new sensor_msgs::PointCloud2);p->header.stamp=ros::Time(100,0);p->height=38;p->width=38;
    p->point_step=55;p->row_step=38*55;p->data.resize(38*p->row_step);
    for(int i=0;i<5;++i){sensor_msgs::PointField f;f.name=i==4?"state":std::vector<std::string>{"x","y","z","resolution"}[i];f.offset=i*8;
      f.datatype=i==4?sensor_msgs::PointField::UINT8:sensor_msgs::PointField::FLOAT64;f.count=i==4?23:1;p->fields.push_back(f);}
    for(int x=0;x<38;++x)for(int y=0;y<38;++y){double meta[4]={-.95+x*.05,-.95+y*.05,0.,.05};auto offset=x*p->row_step+y*p->point_step;
      std::memcpy(&p->data[offset],meta,32);std::fill(p->data.begin()+offset+32,p->data.begin()+offset+55,1);}
    for(int i=0;i<count;++i){int id=ids[i];if(id<0 || id>=38*38*23)throw std::runtime_error("Probe grid index outside map");
      p->data[(id/(38*23))*p->row_step+((id/23)%38)*p->point_step+32+id%23]=0;}
    engine->grid(p);*out=engine->predict(Eigen::Map<const Eigen::VectorXd>(q,7),Eigen::Map<const Eigen::VectorXd>(dq,7),100.);return 0;
  }catch(const std::exception& e){error=e.what();return 1;}}
extern "C" int b3_probe_audit(const double* knots,int n,const int* ids,int count,double* out){
  try{double lower=0.;std::array<double,7> zero{};
    if(b3_probe_predict(knots,zero.data(),ids,count,&lower))return 1;
    trajectory_msgs::JointTrajectory msg;msg.joint_names=engine->joints();
    for(int i=0;i<n;++i){const auto* row=knots+22*i;trajectory_msgs::JointTrajectoryPoint p;
      p.positions.assign(row,row+7);p.velocities.assign(row+7,row+14);p.accelerations.assign(row+14,row+21);p.time_from_start.fromNSec(row[21]);msg.points.push_back(p);}
    const auto result=engine->audit(msg,100.);out[0]=result.safe;out[1]=result.intervals;out[2]=result.checked_centers;
    auto found=engine->table().links().find(result.link);out[3]=found==engine->table().links().end()?-1:std::distance(engine->table().links().begin(),found);
    out[4]=result.interval;out[5]=result.required_m;out[6]=result.distance_m;out[7]=result.time_s;
    for(int j=0;j<3;++j)out[8+j]=result.point[j];out[11]=result.has_blocker;error=result.reason;return 0;
  }catch(const std::exception& e){error=e.what();return 1;}}
