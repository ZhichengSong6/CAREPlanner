// Exact row comparison and adversarial polynomial coverage using the real implementations.
#include <pinocchio/fwd.hpp>
#include <care_confidence_map/envelope_speed_cap.hpp>
#include <iostream>
#include <random>
using namespace care_confidence_map;

void phaseGeometryChecks(UnifiedMargin& table,const std::string& urdf) {
  TrajectoryRiskEvaluator fk;
  VbcPrimitiveModel model;
  std::string error;
  if(!fk.initializeKinematics(urdf,"base_link",&error) || !model.load(urdf,{"base_link"},&error))
    throw std::runtime_error(error);
  const auto occupied=loadTrackingMargins(urdf);
  auto cloud=TrackingEvidenceGrid::make(61,61,61,{{-1.5,-1.5,-1.5}},.05);
  cloud.header.frame_id="base_link";cloud.header.stamp.fromNSec(1);
  VbcGrid grid;
  if(!unifiedGrid(cloud,grid)) throw std::runtime_error("fixture map");
  for(int x=0;x<61;++x)for(int y=0;y<61;++y)
    std::fill_n(cloud.data.begin()+TrackingEvidenceGrid::offset(cloud,x,y,0),61,1);
  std::mt19937_64 rng(61897);
  std::uniform_real_distribution<double> angle(-.5,.5),dir(-1.,1.);
  auto clear=TrackingEvidenceGrid::make(111,111,111,{{-2.75,-2.75,-2.75}},.05);
  clear.header=cloud.header;
  VbcGrid full;
  if(!unifiedGrid(clear,full)) throw std::runtime_error("open reference grid");
  for(int x=0;x<111;++x) for(int y=0;y<111;++y)
    std::fill_n(clear.data.begin()+TrackingEvidenceGrid::offset(clear,x,y,0),111,1);
  clear.data[TrackingEvidenceGrid::offset(clear,1,1,1)]=0;
  clear.data[TrackingEvidenceGrid::offset(clear,109,109,109)]=2;
  Eigen::VectorXd settled=Eigen::VectorXd::Zero(7);
  std::vector<VbcPrimitiveFrame> actual;
  if(!model.computeTrajectory(fk,{settled},&actual,&error)) throw std::runtime_error(error);
  IssuedReferenceHistory issued;
  uint64_t observed=1000000000ULL;
  for(int i=0;i<120;++i,observed+=10000000) issued.record(observed,17,Decel|Hold,settled,true,table.settleTime());
  auto eligible=issued.covering(observed-20000000,observed-10000000,observed-10000000);
  auto copy=IssuedReferenceHistory::fromSnapshot(issued.snapshot(observed,table.phaseSha()),table.phaseSha(),
                                                observed-20000000,observed-10000000);
  std::string condition;UnifiedWitness actual_receipt;
  auto allowed=[&](const IssuedReferencePhase& p){return measuredIssuedFrame(table,actual.front(),settled,clear,
                                                    full,occupied,p,model,fk,actual_receipt,condition);};
  if(eligible.phases!=Hold || copy.phases!=Hold || eligible.owner!=17 || !allowed(eligible) || !allowed(copy))
    throw std::runtime_error("measured settled source did not clear both native gates");
  auto wrong=eligible;wrong.q[0]+=.02;
  if(allowed(wrong) || condition.find("phase_hold_tracking_error")!=0) throw std::runtime_error("wrong fixed reference accepted");
  auto later=issued.covering(observed+100000000,observed+100000000,observed+100000000);
  if(later.stamp || later.phases!=allReferencePhases) throw std::runtime_error("stale reference inferred a phase");
  std::cout<<"issued_controls 2 1 1\n";
  for(unsigned phase:{Hold,Start,Cruise,Decel,Brake}) {
    int eligible=0,veto=0,unsupported=0,mismatch=0;
    for(unsigned n=0;n<250;++n) {
      Eigen::VectorXd q(7),v(7);
      for(int j=0;j<7;++j){q[j]=angle(rng);v[j]=phase==Hold?0.:.04*dir(rng);}
      std::vector<VbcPrimitiveFrame> frames;
      if(!model.computeTrajectory(fk,{q},&frames,&error)) throw std::runtime_error(error);
      const auto& frame=frames[0];
      const auto& body=frame.primitives[rng()%frame.primitives.size()];
      Eigen::Vector3d ray(dir(rng),dir(rng),dir(rng));
      const double offset=n%3 ? .06+.08*std::abs(dir(rng)) : 0.;
      const Eigen::Vector3d world=body.center+offset*ray.normalized();
      Eigen::Vector3i cell=((world-grid.min)/.05).array().round().cast<int>();
      auto by=TrackingEvidenceGrid::offset(cloud,cell.x(),cell.y(),cell.z());
      cloud.data[by]=n%2?2:0;UnifiedWitness witness;
      try {
        bool signed_path=unifiedFrame(table,frame,v,cloud,grid,occupied,true,0.,witness,phase);
        bool monitored=unifiedFrame(table,frame,v,cloud,grid,occupied,false,0.,witness,phase);
        eligible+=signed_path;veto+=!monitored;mismatch+=signed_path && !monitored;
      } catch(const UnsupportedUnifiedSpeed&) {++unsupported;}
      cloud.data[by]=1;
    }
    Eigen::VectorXd rest=Eigen::VectorXd::Zero(7),v=phase==Hold?rest:Eigen::VectorXd::Constant(7,.016);
    std::vector<VbcPrimitiveFrame> fixed;
    if(!model.computeTrajectory(fk,{rest},&fixed,&error)) throw std::runtime_error(error);
    UnifiedWitness witness;
    bool can_sign=unifiedFrame(table,fixed.front(),v,clear,full,occupied,true,0.,witness,phase);
    bool can_start=unifiedFrame(table,fixed.front(),v,clear,full,occupied,false,0.,witness,phase);
    std::cout<<"phase_geometry "<<phase<<" "<<eligible<<" "<<veto<<" "<<unsupported<<" "<<mismatch
             <<" "<<can_sign<<" "<<can_start<<"\n";
    if(mismatch || !can_sign || !can_start || !veto)
      throw std::runtime_error("signer-monitor implication or its paired geometry controls failed");
  }
}

int main(int argc,char**argv) {
  if(argc!=4) return 2;
  std::vector<std::string> joints={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  UnifiedMargin table;
  table.load(argv[2],argv[1],joints,.005);
  table.loadPhase(argv[3],argv[1],joints);
  const std::vector<int> map={0,1,2,3,4,5,6};
  std::string request;
  while(std::cin>>request) {
    if(request=="geometry") {
      phaseGeometryChecks(table,argv[1]);
    } else if(request=="lookup") {
      std::string link;unsigned p;double v;std::cin>>link>>p>>v;
      try{auto r=table.atPhaseSpeed(link,v,p);std::cout<<"row "<<std::hexfloat<<r.e<<" "<<r.s<<" "<<r.r<<" "<<r.tau<<"\n";}
      catch(const UnsupportedUnifiedSpeed&){std::cout<<"outside\n";}
    } else if(request=="trajectory") {
      std::size_t n;std::cin>>n;
      trajectory_msgs::JointTrajectory t;t.joint_names=joints;
      for(std::size_t i=0;i<n;++i){
        trajectory_msgs::JointTrajectoryPoint p;double stamp;std::cin>>stamp;
        p.time_from_start.fromSec(stamp);p.positions.resize(7);p.velocities.resize(7);
        for(double& x:p.positions)std::cin>>x;
        for(double& x:p.velocities)std::cin>>x;
        t.points.push_back(p);
      }
      ReferencePhaseSchedule s;s.reset(t,map,table.settleTime(),table.startTime());
      std::string reason;std::cout<<"schedule "<<s.spans().size()<<" "<<insideEnvelopeSpeedCap(table,t,map,reason)<<"\n";
      for(const auto& p:s.spans())std::cout<<"span "<<std::hexfloat<<p.lo<<" "<<p.hi<<" "<<p.mask<<"\n";
      const double end=t.points.back().time_from_start.toSec(),late=end+2.*table.settleTime();
      std::cout<<"terminal "<<s.coveringWithFinalHold(end-.0001,end+.0001)<<" "
               <<s.coveringWithFinalHold(late,late+.001)<<"\n";
    } else return 3;
  }
}
