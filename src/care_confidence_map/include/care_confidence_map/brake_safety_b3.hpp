#pragma once
#include <pinocchio/fwd.hpp>
#include <care_confidence_map/brake_table_b3.hpp>
#include <care_confidence_map/vbc_primitive_model.hpp>
#include <care_confidence_map/trajectory_motion.hpp>
#include <sensor_msgs/PointCloud2.h>
#include <ros/ros.h>
#include <ros/callback_queue.h>
#include <mutex>
#include <set>
#include <cstring>
#include <cstdlib>
#include <ros/serialization.h>
#include <fcntl.h>
#include <unistd.h>

namespace care_confidence_map {
inline bool b3Flag(const char* name){const char* p=std::getenv(name);return p && std::string(p)=="true";}
inline std::string b3Env(const char* name){const char* p=std::getenv(name);if(!p || !*p)throw std::runtime_error(std::string("Missing ")+name);return p;}

// Reader of the frozen mapper's organized-column wire format. Grid dimensions
// come from the message, never from rounding the requested upper map bounds.
struct BrakeGridB3 {
  sensor_msgs::PointCloud2ConstPtr wire;
  Eigen::Vector3d origin;double resolution=0.;int nx=0,ny=0,nz=0;
  unsigned long long version=0;
  std::set<std::size_t> mask;
  void read(sensor_msgs::PointCloud2ConstPtr p) {
    if(!p || p->is_bigendian || (p->fields.size()!=5 && p->fields.size()!=6) || !p->height || !p->width ||
       p->fields[4].name!="state" || p->fields[4].offset!=32 || p->fields[4].datatype!=sensor_msgs::PointField::UINT8 ||
       !p->fields[4].count || p->data.size()!=std::size_t(p->height)*p->row_step ||
       p->row_step!=p->width*p->point_step || p->point_step!=32+p->fields[4].count+(p->fields.size()==6?8:0))
      throw std::runtime_error("Malformed B3 evidence grid");
    for(int j=0;j<4;++j)if(p->fields[j].datatype!=sensor_msgs::PointField::FLOAT64 || p->fields[j].offset!=8u*j || p->fields[j].count!=1)
      throw std::runtime_error("Invalid B3 grid metadata layout");
    nx=p->height;ny=p->width;nz=p->fields[4].count;double meta[4];std::memcpy(meta,p->data.data(),32);
    origin=Eigen::Vector3d(meta[0],meta[1],meta[2]);resolution=meta[3];
    if(!origin.allFinite() || !std::isfinite(resolution) || std::abs(resolution-.05)>1e-12 || nx!=38 || ny!=38 || nz!=23)
      throw std::runtime_error("Unexpected B3 grid geometry");
    for(int x=0;x<nx;++x)for(int y=0;y<ny;++y){
      std::memcpy(meta,&p->data[x*p->row_step+y*p->point_step],32);
      if(std::abs(meta[0]-origin.x()-x*resolution)>1e-10 || std::abs(meta[1]-origin.y()-y*resolution)>1e-10 ||
         std::abs(meta[2]-origin.z())>1e-10 || meta[3]!=resolution)throw std::runtime_error("Nonuniform B3 grid");
      for(int z=0;z<nz;++z)if(p->data[x*p->row_step+y*p->point_step+32+z]>2)throw std::runtime_error("Invalid B3 evidence state");
    }
    version=0;if(p->fields.size()==6) {
      const auto& f=p->fields[5];if(f.name!="care_snapshot_version" || f.datatype!=sensor_msgs::PointField::UINT32 || f.count!=2 || f.offset!=32u+nz)
        throw std::runtime_error("Invalid B3 snapshot identity");
      std::uint32_t v[2];std::memcpy(v,&p->data[f.offset],8);version=(std::uint64_t(v[1])<<32)|v[0];
    }
    wire=std::move(p);
  }
  template<class F> void near(const VbcPrimitive& p,double margin,F f)const {
    const auto extent=p.aabbHalfExtent(margin+1e-12);
    Eigen::Array3i lo=((p.center-extent-origin)/resolution).array().ceil().cast<int>();
    Eigen::Array3i hi=((p.center+extent-origin)/resolution).array().floor().cast<int>();
    lo=lo.max(Eigen::Array3i::Zero());hi=hi.min(Eigen::Array3i(nx-1,ny-1,nz-1));
    for(int x=lo.x();x<=hi.x();++x)for(int y=lo.y();y<=hi.y();++y)for(int z=lo.z();z<=hi.z();++z) {
      const std::size_t id=(x*ny+y)*nz+z;
      if(!mask.count(id) && wire->data[x*wire->row_step+y*wire->point_step+32+z]==0)
        f(origin+resolution*Eigen::Vector3d(x,y,z),id);
    }
  }
};

struct BrakeAuditB3 {bool safe=false;std::string reason;double minimum_slack=0.;int intervals=0,checked_centers=0;
  sensor_msgs::PointCloud2ConstPtr snapshot;unsigned long long snapshot_version=0;
  bool has_blocker=false;Eigen::Vector3d point=Eigen::Vector3d::Zero(),body_center=Eigen::Vector3d::Zero();
  std::string link,source_type,collision_name;int collision_index=-1,interval=-1;double time_s=0.,distance_m=0.,required_m=0.;};
class BrakeSafetyB3 {
 public:
  void initialize() {
    table_.load(b3Env("CARE_B3_TABLE"),b3Env("CARE_B3_SHA256"));std::string error;
    if(!fk_.initializeKinematics(b3Env("CARE_B3_FK_URDF"),"base_link",&error) || fk_.activeJointNames().size()!=7 ||
       !model_.load(b3Env("CARE_B3_PRIMITIVE_URDF"),{"base_link","world"},&error))throw std::runtime_error("B3 geometry: "+error);
    std::vector<std::string> links;for(const auto& l:table_.links())links.push_back(l.first);
    for(const auto& l:links){auto ignored=links;ignored.erase(std::find(ignored.begin(),ignored.end(),l));ignored.push_back("base_link");ignored.push_back("world");
      if(!per_link_[l].load(b3Env("CARE_B3_PRIMITIVE_URDF"),ignored,&error))throw std::runtime_error(error);}
    boost::property_tree::ptree mask;boost::property_tree::read_json(b3Env("CARE_B3_FIXED_MASK"),mask);
    for(const auto& voxel:mask.get_child("voxels")){std::vector<int> ix;for(const auto& x:voxel.second.get_child("index"))ix.push_back(x.second.get_value<int>());
      if(ix.size()!=3)throw std::runtime_error("Malformed mount mask");mask_.insert((ix[0]*38+ix[1])*23+ix[2]);}
    if(mask_.size()!=22)throw std::runtime_error("B3 requires exactly22 mount cells");
  }
  void grid(sensor_msgs::PointCloud2ConstPtr p){std::lock_guard<std::mutex> lock(grid_mutex_);latest_=std::move(p);}
  BrakeGridB3 snapshot(double now)const {
    sensor_msgs::PointCloud2ConstPtr p;{std::lock_guard<std::mutex> lock(grid_mutex_);p=latest_;}
    if(!p || now-p->header.stamp.toSec()<0 || now-p->header.stamp.toSec()>.10)throw std::runtime_error("B3 missing/stale grid");
    BrakeGridB3 grid;grid.mask=mask_;grid.read(p);return grid;
  }
  BrakeAuditB3 audit(const trajectory_msgs::JointTrajectory& msg,double now) {
    std::lock_guard<std::mutex> lock(geometry_mutex_);BrakeAuditB3 result;result.minimum_slack=std::numeric_limits<double>::infinity();
    try {
      const auto grid=snapshot(now);result.snapshot=grid.wire;result.snapshot_version=grid.version;std::vector<int> mapping;
      for(const auto& name:fk_.activeJointNames()) {auto it=std::find(msg.joint_names.begin(),msg.joint_names.end(),name);
        if(it==msg.joint_names.end())throw std::runtime_error("B3 trajectory missing joint");mapping.push_back(it-msg.joint_names.begin());}
      if(msg.points.empty())throw std::runtime_error("Empty B3 trajectory");
      std::vector<Eigen::VectorXd> q;std::vector<double> times;
      for(const auto& p:msg.points){Eigen::VectorXd row(7);for(int j=0;j<7;++j){if(std::size_t(mapping[j])>=p.positions.size())throw std::runtime_error("B3 trajectory dimensions");row[j]=p.positions[mapping[j]];}
        if(!row.allFinite() || !std::isfinite(p.time_from_start.toSec()))throw std::runtime_error("Nonfinite B3 trajectory");q.push_back(row);times.push_back(p.time_from_start.toSec());}
      const auto curves=trajectoryCurvatures(msg,mapping);int budget=10000;
      // Every supplied interval is audited, including appended brake/hold tails.
      // q(s) velocity is affine: the endpoint maximum bounds the WHOLE interval.
      const std::size_t count=std::max<std::size_t>(1,q.size()-1);
      for(std::size_t i=0;i<count;++i) {
        std::vector<Eigen::VectorXd> path{q[i]},curve;std::vector<double> t{times[i]};std::vector<int> ids{int(i)};
        Eigen::VectorXd va=Eigen::VectorXd::Zero(7),vb=va;
        if(q.size()>1){double dt=times[i+1]-times[i];if(!(dt>0))throw std::runtime_error("B3 unordered trajectory time");
          va=(q[i+1]-q[i]+4.*curves[i])/dt;vb=(q[i+1]-q[i]-4.*curves[i])/dt;
          path.push_back(q[i+1]);curve.push_back(curves[i]);t.push_back(times[i+1]);ids.push_back(i+1);}
        std::vector<VbcPrimitiveFrame> frames;std::vector<int> oi;std::vector<double> ot;std::string error;
        if(!model_.computeContinuousTrajectory(fk_,path,ids,t,&frames,&oi,&ot,&error,true,curve))throw std::runtime_error(error);
        std::set<std::pair<std::string,std::size_t>> proved;
        for(const auto& frame:frames)for(std::size_t pi=0;pi<frame.primitives.size();++pi) {
          const auto& p=frame.primitives[pi];double speed=std::max(table_.speed(p.link_name,va),table_.speed(p.link_name,vb));
          const auto value=table_.at(p.link_name,speed);double motion=frame.motion_bounds.empty()?0.:frame.motion_bounds.at(pi);
          grid.near(p,value.r+motion,[&](const Eigen::Vector3d& point,std::size_t id){
            ++result.checked_centers;const double slack=p.signedDistance(point)-motion-value.r;
            if(slack>=0.){result.minimum_slack=std::min(result.minimum_slack,slack);return;}
            const auto key=std::make_pair(p.link_name,id);if(proved.count(key))return;
            double clearance=0.;if(!per_link_.at(p.link_name).provePointOutsideContinuousTrajectory(fk_,path,point,value.r,&budget,curve,&clearance)) {
              result.has_blocker=true;result.point=point;result.body_center=p.center;result.link=p.link_name;result.source_type=p.sourceType();
              result.collision_name=p.collision_name;result.collision_index=p.collision_index;result.interval=i;
              result.time_s=times[i];result.distance_m=p.signedDistance(point)-motion;result.required_m=value.r;
              throw std::runtime_error("B3 UNKNOWN interval margin: "+p.link_name+" cell="+std::to_string(id));
            }
            proved.insert(key);result.minimum_slack=std::min(result.minimum_slack,clearance-value.r);
          });
        }++result.intervals;
      }
      // A snapshot that aged out during a long proof cannot sign motion.
      if((ros::Time::now()-grid.wire->header.stamp).toSec()>.10)throw std::runtime_error("B3 audit snapshot expired");
      result.safe=true;result.reason="B3_all_intervals_including_brake_and_hold";
    }catch(const std::exception& e){result.reason=e.what();}
    return result;
  }
  // Lower bound about the MEASURED source pose: e is already represented by
  // using actual q. Subtract only s, which includes source/response age I1.
  double predict(const Eigen::VectorXd& q,const Eigen::VectorXd& dq,double now,double* map_stamp=nullptr) {
    std::lock_guard<std::mutex> lock(geometry_mutex_);const auto grid=snapshot(now);
    if(map_stamp)*map_stamp=grid.wire->header.stamp.toSec();
    std::vector<VbcPrimitiveFrame> frames;std::string error;
    if(!model_.computeTrajectory(fk_,{q},&frames,&error))throw std::runtime_error(error);
    double lower=.005;
    for(const auto& p:frames.at(0).primitives){const auto value=table_.at(p.link_name,table_.speed(p.link_name,dq));
      grid.near(p,.005+value.s,[&](const Eigen::Vector3d& point,std::size_t){lower=std::min(lower,p.signedDistance(point)-value.s);});}
    return lower;
  }
  double physicalFloor(const Eigen::VectorXd& q,const BrakeGridB3& grid) {
    std::lock_guard<std::mutex> lock(geometry_mutex_);std::vector<VbcPrimitiveFrame> frames;std::string error;
    if(!model_.computeTrajectory(fk_,{q},&frames,&error))throw std::runtime_error(error);
    double lower=.005;
    for(const auto& p:frames.at(0).primitives)grid.near(p,.005,[&](const Eigen::Vector3d& point,std::size_t){lower=std::min(lower,p.signedDistance(point));});
    return lower;
  }
  const BrakeTableB3& table()const{return table_;}
  const std::vector<std::string>& joints()const{return fk_.activeJointNames();}
  std::vector<double> pointDistances(const Eigen::VectorXd& q,const Eigen::Vector3d& point) {
    return pointDistancesBatch(q,{point});
  }
  std::vector<double> pointDistancesBatch(const Eigen::VectorXd& q,const std::vector<Eigen::Vector3d>& points) {
    std::lock_guard<std::mutex> lock(geometry_mutex_);std::vector<VbcPrimitiveFrame> frames;std::string error;
    if(!model_.computeTrajectory(fk_,{q},&frames,&error))throw std::runtime_error(error);
    std::vector<double> values(7*points.size(),std::numeric_limits<double>::infinity());
    for(const auto& p:frames.at(0).primitives){auto it=table_.links().find(p.link_name);const auto j=std::distance(table_.links().begin(),it);
      for(std::size_t k=0;k<points.size();++k)values.at(7*k+j)=std::min(values.at(7*k+j),p.signedDistance(points[k]));}return values;
  }
 private:
  BrakeTableB3 table_;TrajectoryRiskEvaluator fk_;VbcPrimitiveModel model_;std::map<std::string,VbcPrimitiveModel> per_link_;
  mutable std::mutex grid_mutex_;std::mutex geometry_mutex_;sensor_msgs::PointCloud2ConstPtr latest_;std::set<std::size_t> mask_;
};

// Each existing verifier/planner owns its own F0 geometry evaluator. Dedicated
// grid reception remains live while an interval proof executes.
class BrakeSignoffB3 {
 public:
  static BrakeSignoffB3& instance(){static BrakeSignoffB3 value;return value;}
  void start(){if(!b3Flag("CARE_BRAKE_AWARE_SIGNOFF"))return;std::call_once(started_,[this]{
    engine_.initialize();nh_.reset(new ros::NodeHandle);nh_->setCallbackQueue(&queue_);
    sub_=nh_->subscribe<sensor_msgs::PointCloud2>("/care_planner/diagnostics/tracking_evidence",1,
      [this](const sensor_msgs::PointCloud2ConstPtr& p){engine_.grid(p);});
    spinner_.reset(new ros::AsyncSpinner(1,&queue_));spinner_->start();});}
  bool accept(const trajectory_msgs::JointTrajectory& msg,const char* stage) {
    return check(msg,stage).safe;
  }
  BrakeAuditB3 check(const trajectory_msgs::JointTrajectory& msg,const char* stage) {
    if(!b3Flag("CARE_BRAKE_AWARE_SIGNOFF")){BrakeAuditB3 r;r.safe=true;r.reason="disabled_identity";return r;}
    start();auto result=engine_.audit(msg,ros::Time::now().toSec());
    bool approved=false;
    try{approved=record(msg,stage,result);}catch(const std::exception& e){ROS_ERROR_STREAM("B3 audit evidence failure: "<<e.what());result.reason=e.what();result.safe=false;return result;}
    ROS_INFO_STREAM("[B3_SIGNOFF] stage="<<stage<<" stamp_ns="<<msg.header.stamp.toNSec()<<" table="<<engine_.table().sha()
      <<" safe="<<approved<<" intervals="<<result.intervals<<" centers="<<result.checked_centers<<" reason="<<result.reason);
    result.safe=approved;return result;
  }
  double minimumRadius(){start();double r=std::numeric_limits<double>::infinity();for(const auto& l:engine_.table().links())r=std::min(r,engine_.table().at(l.first,0.).r);return r;}
 private:
  template<class Message> std::string retain(const Message& message,const std::string& kind) {
    const auto n=ros::serialization::serializationLength(message);std::vector<std::uint8_t> bytes(n);
    ros::serialization::OStream stream(bytes.data(),n);ros::serialization::serialize(stream,message);
    unsigned char hash[SHA256_DIGEST_LENGTH];SHA256(bytes.data(),bytes.size(),hash);std::ostringstream hex;
    for(auto c:hash)hex<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);const auto key=hex.str();
    const auto path=b3Env("CARE_B3_AUDIT_DIR")+"/snapshots/"+kind+"_"+key+".rosmsg";
    int fd=open(path.c_str(),O_CREAT|O_EXCL|O_WRONLY|O_CLOEXEC,0600);
    if(fd>=0){const auto* p=bytes.data();std::size_t left=bytes.size();while(left){ssize_t done=write(fd,p,left);
      if(done<0&&errno==EINTR)continue;if(done<=0){close(fd);throw std::runtime_error("B3 snapshot write failed");}p+=done;left-=done;}close(fd);}
    else if(errno!=EEXIST)throw std::runtime_error("B3 snapshot path unavailable");return key;
  }
  bool record(const trajectory_msgs::JointTrajectory& msg,const char* stage,const BrakeAuditB3& result) {
    std::lock_guard<std::mutex> lock(record_mutex_);boost::property_tree::ptree row;
    row.put("stage",stage);row.put("audit_sequence",++sequence_);row.put("candidate_stamp_ns",msg.header.stamp.toNSec());
    row.put("table_sha256",engine_.table().sha());row.put("geometry_safe",result.safe);
    row.put("reason",result.reason);row.put("intervals",result.intervals);row.put("checked_centers",result.checked_centers);
    if(result.has_blocker){row.put("blocker_link",result.link);row.put("blocker_time_s",result.time_s);row.put("required_m",result.required_m);row.put("distance_lower_m",result.distance_m);
      row.put("blocker_x",result.point.x());row.put("blocker_y",result.point.y());row.put("blocker_z",result.point.z());}
    row.put("trajectory_sha256",retain(msg,"trajectory"));row.put("knots",msg.points.size());
    if(result.snapshot){row.put("grid_sha256",retain(*result.snapshot,"grid"));row.put("map_stamp_ns",result.snapshot->header.stamp.toNSec());row.put("map_version",result.snapshot_version);}
    const auto now=ros::Time::now();const double age=result.snapshot?(now-result.snapshot->header.stamp).toSec():-1.;
    const bool approved=result.safe&&age>=0.&&age<=.10;row.put("safe",approved);row.put("checked_at_ns",now.toNSec());row.put("map_age_s",age);
    row.put("minimum_slack_lower_m",std::isfinite(result.minimum_slack)?result.minimum_slack:0.);
    if(result.safe&&!approved)row.put("reason","snapshot_expired_during_evidence_write");
    std::ostringstream line;boost::property_tree::write_json(line,row,false);
    std::ofstream log(b3Env("CARE_B3_AUDIT_DIR")+"/signoff_"+std::to_string(getpid())+".jsonl",std::ios::app);
    if(!log || !(log<<line.str()))throw std::runtime_error("B3 signoff ledger write failed");
    return approved;
  }
  BrakeSafetyB3 engine_;std::once_flag started_;ros::CallbackQueue queue_;std::unique_ptr<ros::NodeHandle> nh_;
  ros::Subscriber sub_;std::unique_ptr<ros::AsyncSpinner> spinner_;
  std::mutex record_mutex_;std::uint64_t sequence_=0;
};
inline void startBrakeSignoffB3(){if(b3Flag("CARE_BRAKE_AWARE_SIGNOFF"))BrakeSignoffB3::instance().start();}
inline bool acceptBrakeSignoffB3(const trajectory_msgs::JointTrajectory& msg,const char* stage){
  return !b3Flag("CARE_BRAKE_AWARE_SIGNOFF") || BrakeSignoffB3::instance().accept(msg,stage);
}
} // namespace care_confidence_map
