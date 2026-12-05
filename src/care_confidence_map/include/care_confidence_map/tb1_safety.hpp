#pragma once
#include <care_confidence_map/tb1_grid.hpp>
#include <care_confidence_map/tb1_parameters.hpp>
#include <care_confidence_map/trajectory_motion.hpp>
#include <mutex>
#include <map>
#include <deque>

namespace care_tb1 {
using Vector=Eigen::VectorXd;
using care_confidence_map::VbcPrimitiveModel;
using care_confidence_map::VbcPrimitiveFrame;
using care_confidence_map::TrajectoryRiskEvaluator;

struct Audit {
  bool safe=false,has_blocker=false;std::string reason;
  double minimum_slack=std::numeric_limits<double>::infinity();
  int intervals=0,checked_centers=0,stop_origins=0,proof_budget_remaining=0;
  sensor_msgs::PointCloud2ConstPtr snapshot;std::uint64_t snapshot_version=0;
  Eigen::Vector3d point=Eigen::Vector3d::Zero(),body_center=Eigen::Vector3d::Zero();
  std::string link,source_type,collision_name;int collision_index=-1,interval=-1;
  double time_s=0.,distance_m=0.,required_m=0.,origin_interval_pad_m=0.;
  // Optional exact measured-role evidence. It is populated only by the
  // default-off input logger; no reference state substitutes for this input.
  bool has_measured_input=false;State measured_state{};std::int64_t measured_decision_ns=0;
  std::vector<Command> measured_history;
};
struct StopForecast {Audit tube,raw;Prediction prediction;Joint error_velocity_upper{};double tube_lower_m=.005,raw_lower_m=.005;};

inline Joint joints(const Vector& vector){Joint value{};if(vector.size()!=7)throw std::runtime_error("TB1 joint dimensions");std::copy_n(vector.data(),7,value.begin());return value;}
inline Vector eigen(const Joint& joint){return Eigen::Map<const Vector>(joint.data(),7);}

// M error lookup must cover measured motion and the commands still in flight,
// including a proposed next release. A proposed zero is not physical rest.
// This only raises the selected observed error bin; the canonical motion
// predictor,21ms latency, role tables and h are unchanged.
inline Joint monitorVelocityEnvelope(const State& state,std::int64_t decision,
    const std::vector<Command>& history,const Parameters& parameters,const Joint* extra=nullptr){
  Joint upper{};for(int j=0;j<7;++j){if(!std::isfinite(state.dq[j]))throw std::runtime_error("TB2 measured velocity invalid");upper[j]=std::abs(state.dq[j]);}
  if(history.empty())throw std::runtime_error("TB2 pending command history missing");
  std::size_t first=0;const auto cutoff=decision-parameters.latency_ns;
  while(first+1<history.size()&&history[first+1].effective_ns<=cutoff)++first;
  for(std::size_t i=first;i<history.size();++i){if(history[i].effective_ns>decision+parameters.limiter_period_ns)break;
    for(int j=0;j<7;++j){if(!std::isfinite(history[i].velocity[j]))throw std::runtime_error("TB2 pending velocity invalid");upper[j]=std::max(upper[j],std::abs(history[i].velocity[j]));}}
  if(extra)for(int j=0;j<7;++j){if(!std::isfinite((*extra)[j]))throw std::runtime_error("TB2 extra pending velocity invalid");upper[j]=std::max(upper[j],std::abs((*extra)[j]));}
  return upper;
}


class Reference {
 public:
  struct Span {Vector q_lo,q_hi,v_lo,v_hi;std::map<std::string,double> speed_upper;};
  std::vector<Vector> q,v,curve;std::vector<double> time;
  Reference(const trajectory_msgs::JointTrajectory& message,const std::vector<std::string>& names){
    if(message.points.empty())throw std::runtime_error("Empty TB1 trajectory");std::vector<int> mapping;
    for(const auto& name:names){auto it=std::find(message.joint_names.begin(),message.joint_names.end(),name);
      if(it==message.joint_names.end())throw std::runtime_error("TB1 trajectory missing joint");mapping.push_back(it-message.joint_names.begin());}
    for(const auto& point:message.points){Vector position(7),velocity(7);
      for(int j=0;j<7;++j){if(std::size_t(mapping[j])>=point.positions.size()||std::size_t(mapping[j])>=point.velocities.size())throw std::runtime_error("Incomplete TB1 reference");
        position[j]=point.positions[mapping[j]];velocity[j]=point.velocities[mapping[j]];}
      const double t=point.time_from_start.toSec();
      if(!position.allFinite()||!velocity.allFinite()||!std::isfinite(t)||t<0.||(!time.empty()&&t<=time.back()))throw std::runtime_error("Invalid TB1 reference time/state");
      q.push_back(position);v.push_back(velocity);time.push_back(t);
    }
    if(time.front()!=0.)throw std::runtime_error("TB1 reference missing start");
    curve=care_confidence_map::trajectoryCurvatures(message,mapping);
  }
  std::size_t segment(double t)const{
    if(q.size()<2)return 0;auto it=std::upper_bound(time.begin(),time.end(),t);
    return std::min(q.size()-2,std::size_t(std::max<std::ptrdiff_t>(0,it-time.begin()-1)));
  }
  std::pair<Vector,Vector> at(double t)const{
    if(q.size()==1||t>=time.back())return {q.back(),v.back()};
    const auto i=segment(t);return on(i,t);
  }
  std::pair<Vector,Vector> on(std::size_t i,double t)const{
    const double dt=time[i+1]-time[i],s=std::max(0.,std::min(1.,(t-time[i])/dt));const Vector delta=q[i+1]-q[i];
    return {q[i]+s*delta+4.*s*(1.-s)*curve[i],(delta+4.*(1.-2.*s)*curve[i])/dt};
  }
  Span span(double a,double b,const ErrorEnvelope& errors)const{
    const auto first=at(a);Span out{first.first,first.first,first.second,first.second,{}};
    for(const auto& link:movingLinks())out.speed_upper[link]=errors.speed(link,joints(first.second));
    if(q.size()==1)return out;
    for(std::size_t i=segment(a);i<q.size()-1&&time[i]<=b;++i){
      const double lo=std::max(a,time[i]),hi=std::min(b,time[i+1]);if(lo>hi)continue;
      const auto left=on(i,lo),right=on(i,hi);
      out.q_lo=out.q_lo.cwiseMin(left.first).cwiseMin(right.first);out.q_hi=out.q_hi.cwiseMax(left.first).cwiseMax(right.first);
      out.v_lo=out.v_lo.cwiseMin(left.second).cwiseMin(right.second);out.v_hi=out.v_hi.cwiseMax(left.second).cwiseMax(right.second);
      for(const auto& link:movingLinks())out.speed_upper[link]=std::max(out.speed_upper[link],std::max(errors.speed(link,joints(left.second)),errors.speed(link,joints(right.second))));
      for(int j=0;j<7;++j)if(curve[i][j]!=0.){
        const double s=(q[i+1][j]-q[i][j]+4.*curve[i][j])/(8.*curve[i][j]);
        const double t=time[i]+s*(time[i+1]-time[i]);
        if(s>0.&&s<1.&&t>=lo&&t<=hi){const double value=on(i,t).first[j];out.q_lo[j]=std::min(out.q_lo[j],value);out.q_hi[j]=std::max(out.q_hi[j],value);}
      }
    }
    return out;
  }
};

class Safety {
 public:
  void initialize(const std::string& parameter,const std::string& sha,const std::string& fk_file,const std::string& primitive_file,const std::string& mask_file,const std::string& expected_role="TB1"){
    errors_.load(parameter,sha,expected_role);std::string error;
    if(!fk_.initializeKinematics(fk_file,"base_link",&error)||fk_.activeJointNames().size()!=7||!model_.load(primitive_file,{"base_link","world"},&error))throw std::runtime_error("TB1 geometry: "+error);
    const std::vector<std::string> expected{"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    if(fk_.activeJointNames()!=expected)throw std::runtime_error("TB1 frozen joint order differs");
    for(const auto& link:movingLinks()){
      std::vector<std::string> ignored{"base_link","world"};for(const auto& other:movingLinks())if(other!=link)ignored.push_back(other);
      if(!per_link_[link].load(primitive_file,ignored,&error))throw std::runtime_error(error);
    }
    boost::property_tree::ptree mask;boost::property_tree::read_json(mask_file,mask);
    for(const auto& row:mask.get_child("voxels")){
      std::vector<int> index;for(const auto& x:row.second.get_child("index"))index.push_back(x.second.get_value<int>());
      if(index.size()!=3||index[0]<0||index[0]>=38||index[1]<0||index[1]>=38||index[2]<0||index[2]>=23)throw std::runtime_error("Invalid TB1 mount mask");
      mask_.insert((index[0]*38+index[1])*23+index[2]);
    }
    if(mask_.size()!=22)throw std::runtime_error("TB1 requires exactly22 mount cells");
  }
  void grid(sensor_msgs::PointCloud2ConstPtr wire){std::lock_guard<std::mutex> lock(grid_mutex_);grids_.push_back(std::move(wire));while(grids_.size()>200)grids_.pop_front();}
  Grid snapshot(double now)const{
    sensor_msgs::PointCloud2ConstPtr wire;{std::lock_guard<std::mutex> lock(grid_mutex_);
      // A different ROS process can receive /clock before this one. Retain
      // the latest actually received NONFUTURE grid, never a future view and
      // never an artificial timestamp rewrite of the latest message. Equal
      // ROS timestamps retain the last actually received message: distinct
      // immutable map versions can legitimately share one1ms clock tick.
      for(const auto& candidate:grids_)if(candidate->header.stamp.toSec()<=now&&(!wire||candidate->header.stamp>=wire->header.stamp))wire=candidate;}
    if(!wire||now-wire->header.stamp.toSec()<0.||now-wire->header.stamp.toSec()>.10)throw std::runtime_error("TB1 missing/stale map");
    Grid result;result.mask=mask_;result.read(wire);return result;
  }
  const ErrorEnvelope& errors()const{return errors_;}
  const std::vector<std::string>& jointNames()const{return fk_.activeJointNames();}
  double physicalFloor(const Vector& q,const Grid& grid){
    std::lock_guard<std::mutex> serialized(geometry_mutex_);std::vector<VbcPrimitiveFrame> frames;std::string error;
    if(!model_.computeTrajectory(fk_,{q},&frames,&error))throw std::runtime_error(error);
    double lower=.005;for(const auto& body:frames.at(0).primitives)grid.near(body,.005,[&](const Eigen::Vector3d& point,std::size_t){lower=std::min(lower,body.signedDistance(point));});
    return lower;
  }

  Audit audit(const trajectory_msgs::JointTrajectory& message,double now){
    if(errors_.role()=="M")throw std::runtime_error("Reference signoff must use TB2-S, never TB2-M");
    std::lock_guard<std::mutex> serialized(geometry_mutex_);Audit result;int budget=100000;
    try{
      const auto grid=snapshot(now);result.snapshot=grid.wire;result.snapshot_version=grid.version;
      const Reference reference(message,fk_.activeJointNames());
      // Preserve every original interval, including supplied brake and hold
      // tails. Original F0 VBC20mm and GCDF10mm run in addition to this check.
      for(std::size_t i=0;i<std::max<std::size_t>(1,reference.q.size()-1);++i){
        std::vector<Vector> path{reference.q[i]},curves;std::map<std::string,double> margin;
        if(reference.q.size()>1){path.push_back(reference.q[i+1]);curves.push_back(reference.curve[i]);}
        const auto span=reference.span(reference.time[i],reference.time[std::min(i+1,reference.time.size()-1)],errors_);
        for(const auto& link:movingLinks())margin[link]=.005+errors_.error(link,span.speed_upper.at(link));
        if(!checkPath(grid,path,curves,margin,Joint{},reference.time[i],int(i),budget,result))throw std::runtime_error("TB1_reference_unknown_margin");
      }
      // Each10ms ORIGIN INTERVAL is bounded, not merely its two nodes.
      // Velocity-bin selection uses the full interval maximum.
      const double finish=reference.time.back();
      for(double begin=0.;begin<=finish+1e-12;begin+=.01){
        const double end=std::min(finish,begin+.01),center=.5*(begin+end);const auto origin=reference.at(center);
        const auto span=reference.span(begin,end,errors_);Joint pad{};
        for(int j=0;j<7;++j){
          const double position=std::max(std::abs(span.q_hi[j]-origin.first[j]),std::abs(span.q_lo[j]-origin.first[j]));
          const double velocity=std::max(std::abs(span.v_hi[j]-origin.second[j]),std::abs(span.v_lo[j]-origin.second[j]));
          const double vmax=std::max(std::abs(span.v_hi[j]),std::abs(span.v_lo[j]));const double tick=.01,a=errors_.parameters().acceleration[j];
          const double lipschitz=double(errors_.parameters().latency_ns)*1e-9+(std::ceil(vmax/(a*tick))+1.)*tick;
          pad[j]=position+lipschitz*velocity;
        }
        State state{0,joints(origin.first),joints(origin.second)};
        const auto stop=care_tb1::predict(state,0,{Command{0,state.dq}},errors_.parameters());
        std::map<std::string,double> margin;for(const auto& link:movingLinks())margin[link]=.005+errors_.error(link,span.speed_upper.at(link));
        if(!checkPrediction(grid,stop,margin,pad,center,int(result.stop_origins),budget,result))throw std::runtime_error("TB1_stop_origin_interval_unknown_margin");
        ++result.stop_origins;if(end>=finish)break;
      }
      if((ros::Time::now()-grid.wire->header.stamp).toSec()>.10)throw std::runtime_error("TB1 snapshot expired during signoff");
      result.safe=true;result.reason="TB1_all_trajectory_and_stop_origin_intervals";
    }catch(const std::exception& e){result.reason=e.what();}
    result.proof_budget_remaining=budget;return result;
  }

  // Capped conservative lower bound on clearance AFTER the measured e tube.
  // No threshold predicate/latch decision is evaluated here; the caller
  // performs that comparison in the output-chain stop-file critical section.
  double predictClearance(const State& state,std::int64_t decision,const std::vector<Command>& history,double now,double* map_stamp=nullptr,
      std::uint64_t* map_version=nullptr,std::uint64_t* exact_map_stamp=nullptr,sensor_msgs::PointCloud2ConstPtr* used_map=nullptr,const Joint* pending_upper=nullptr){
    if(errors_.role()=="S")throw std::runtime_error("Execution audit/monitor must use TB2-M");
    std::lock_guard<std::mutex> serialized(geometry_mutex_);const auto grid=snapshot(now);
    if(map_stamp)*map_stamp=grid.wire->header.stamp.toSec();if(map_version)*map_version=grid.version;
    if(exact_map_stamp)*exact_map_stamp=grid.wire->header.stamp.toNSec();
    if(used_map)*used_map=grid.wire;
    const auto stop=care_tb1::predict(state,decision,history,errors_.parameters());
    const auto error_velocity=monitorVelocityEnvelope(state,decision,history,errors_.parameters(),pending_upper);
    std::map<std::string,double> margin;for(const auto& link:movingLinks())margin[link]=.005+errors_.error(link,errors_.speed(link,error_velocity));
    Audit result;int budget=100000;checkPrediction(grid,stop,margin,Joint{},0.,0,budget,result,true);
    return .005+std::min(0.,result.minimum_slack);
  }

  // Offline CF uses the identical stop function and continuous geometry proof,
  // once for the geometric sweep and once for the measured error tube. Safe
  // distances are explicitly capped at h, never presented as an exact larger
  // separation. Unsafe values are conservative enclosure lower bounds.
  StopForecast counterfactual(const State& state,std::int64_t decision,const std::vector<Command>& history,const Grid& grid){
    if(errors_.role()=="S")throw std::runtime_error("Measured-state forecast must use TB2-M, never TB2-S");
    std::lock_guard<std::mutex> serialized(geometry_mutex_);StopForecast result;
    result.prediction=care_tb1::predict(state,decision,history,errors_.parameters());
    result.error_velocity_upper=monitorVelocityEnvelope(state,decision,history,errors_.parameters());
    std::map<std::string,double> tube,raw;
    for(const auto& link:movingLinks()){
      raw[link]=.005;tube[link]=.005+errors_.error(link,errors_.speed(link,result.error_velocity_upper));
    }
    int raw_budget=100000,tube_budget=100000;
    checkPrediction(grid,result.prediction,raw,Joint{},0.,0,raw_budget,result.raw,true);
    checkPrediction(grid,result.prediction,tube,Joint{},0.,0,tube_budget,result.tube,true);
    result.raw_lower_m=.005+std::min(0.,result.raw.minimum_slack);
    result.tube_lower_m=.005+std::min(0.,result.tube.minimum_slack);
    result.raw.proof_budget_remaining=raw_budget;result.tube.proof_budget_remaining=tube_budget;
    return result;
  }

  // Bench stimulus construction only: locate a lattice center whose minimum
  // normalized stopping-sweep gap is in[1,1.05]. No online view search calls
  // this method. Candidates use nodes only to propose; the full continuous
  // sweep proof must certify every body before the point is returned.
  bool boundaryPoint(const State& state,std::int64_t decision,const std::vector<Command>& history,
      Grid all_unknown,std::uint64_t seed,Eigen::Vector3d* point,std::size_t* cell){
    std::lock_guard<std::mutex> serialized(geometry_mutex_);
    const auto stop=care_tb1::predict(state,decision,history,errors_.parameters());std::map<std::string,double> margin;
    for(const auto& link:movingLinks())margin[link]=.005+errors_.error(link,errors_.speed(link,stop.decision_command));
    std::vector<Vector> path;for(std::size_t i=0;i<stop.samples.size();i+=10)path.push_back(eigen(stop.samples[i].q));
    path.push_back(eigen(stop.samples.back().q));std::vector<VbcPrimitiveFrame> frames;std::string error;
    if(!model_.computeTrajectory(fk_,path,&frames,&error))throw std::runtime_error(error);
    std::map<std::size_t,double> ratio;
    for(const auto& frame:frames)for(const auto& body:frame.primitives){const double required=margin.at(body.link_name);
      all_unknown.near(body,1.05*required,[&](const Eigen::Vector3d& p,std::size_t id){
        const double value=body.signedDistance(p)/required;const auto it=ratio.find(id);
        if(it==ratio.end())ratio[id]=value;else it->second=std::min(it->second,value);
      });}
    std::vector<std::size_t> candidates;for(const auto& value:ratio)if(value.second>=1.015&&value.second<=1.045)candidates.push_back(value.first);
    if(candidates.empty())return false;
    std::rotate(candidates.begin(),candidates.begin()+seed%candidates.size(),candidates.end());
    sensor_msgs::PointCloud2Ptr wire(new sensor_msgs::PointCloud2(*all_unknown.wire));
    for(int x=0;x<38;++x)for(int y=0;y<38;++y)std::fill_n(wire->data.data()+x*wire->row_step+y*wire->point_step+32,23,1);
    for(auto id:candidates){const int x=id/(38*23),y=(id/23)%38,z=id%23;
      auto& value=wire->data[x*wire->row_step+y*wire->point_step+32+z];value=0;
      Grid grid;grid.mask=all_unknown.mask;grid.read(wire);Audit result;int budget=100000;
      const bool passed=checkPrediction(grid,stop,margin,Joint{},0.,0,budget,result,true);value=1;
      if(passed){*cell=id;*point=all_unknown.origin+.05*Eigen::Vector3d(x,y,z);return true;}
    }
    return false;
  }

 private:
  bool checkPrediction(const Grid& grid,const Prediction& prediction,const std::map<std::string,double>& margin,const Joint& pad,double time,int origin,int& budget,Audit& result,bool collect_minimum=false){
    std::vector<Vector> path;
    for(std::size_t i=0;i<prediction.samples.size();++i){
      // ZOH joint motion is exactly linear between command-change nodes.
      if(i==0||i+1==prediction.samples.size()||prediction.samples[i].command!=prediction.samples[i-1].command)path.push_back(eigen(prediction.samples[i].q));
    }
    bool all_safe=true;
    for(std::size_t i=0;i<std::max<std::size_t>(1,path.size()-1);++i){
      std::vector<Vector> segment{path[i]};if(path.size()>1)segment.push_back(path[i+1]);
      if(!checkPath(grid,segment,{},margin,pad,time,origin,budget,result,collect_minimum)){all_safe=false;if(!collect_minimum)return false;}
    }
    return all_safe;
  }
  bool checkPath(const Grid& grid,const std::vector<Vector>& path,const std::vector<Vector>& curves,const std::map<std::string,double>& margin,const Joint& origin_pad,double time,int interval,int& budget,Audit& result,bool collect_minimum=false){
    std::vector<VbcPrimitiveFrame> frames;std::vector<int> indices;std::vector<double> times;std::string error;
    if(path.size()==1){if(!model_.computeTrajectory(fk_,path,&frames,&error))throw std::runtime_error(error);}
    else if(!model_.computeContinuousTrajectory(fk_,path,{0,1},{0.,1.},&frames,&indices,&times,&error,true,curves))throw std::runtime_error(error);
    std::set<std::pair<std::string,std::size_t>> proved;
    bool safe=true;
    for(const auto& frame:frames)for(std::size_t pi=0;pi<frame.primitives.size();++pi){
      if(!safe&&!collect_minimum)break;const auto& body=frame.primitives[pi];const double required=margin.at(body.link_name);
      const double pad=errors_.materialPad(body.link_name,origin_pad);
      const double motion=frame.motion_bounds.empty()?0.:frame.motion_bounds.at(pi);
      grid.near(body,required+pad+motion,[&](const Eigen::Vector3d& point,std::size_t id){
        if(!safe&&!collect_minimum)return;++result.checked_centers;const double lower=body.signedDistance(point)-motion-pad;
        if(lower>=required){result.minimum_slack=std::min(result.minimum_slack,lower-required);return;}
        const auto key=std::make_pair(body.link_name,id);if(proved.count(key))return;
        double clearance=0.;
        if(path.size()>1&&per_link_.at(body.link_name).provePointOutsideContinuousTrajectory(fk_,path,point,required+pad,&budget,curves,&clearance)){
          // The native proof API returns certified SLACK ABOVE its passed
          // margin (required+pad), not an absolute distance. Subtracting that
          // margin again would manufacture a negative monitor prediction.
          proved.insert(key);result.minimum_slack=std::min(result.minimum_slack,clearance);return;
        }
        const bool worst=!result.has_blocker||lower-required<result.minimum_slack;
        result.minimum_slack=std::min(result.minimum_slack,lower-required);
        if(worst){result.has_blocker=true;result.point=point;result.body_center=body.center;
          result.link=body.link_name;result.source_type=body.sourceType();result.collision_name=body.collision_name;result.collision_index=body.collision_index;
          result.interval=interval;result.time_s=time;result.distance_m=lower;result.required_m=required;result.origin_interval_pad_m=pad;}
        safe=false;
      });
    }
    ++result.intervals;return safe;
  }
  ErrorEnvelope errors_;TrajectoryRiskEvaluator fk_;VbcPrimitiveModel model_;std::map<std::string,VbcPrimitiveModel> per_link_;
  std::set<std::size_t> mask_;std::deque<sensor_msgs::PointCloud2ConstPtr> grids_;mutable std::mutex grid_mutex_;std::mutex geometry_mutex_;
};
}
