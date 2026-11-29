// Cross-language lookup, native signing/dispatch property, and historical snapshot replay.
#include <care_confidence_map/unified_margin.hpp>
#include <iostream>
#include <random>

using namespace care_confidence_map;

struct Auditor {
  VbcPrimitiveModel model;
  TrajectoryRiskEvaluator fk;
  TrackingMargins occupied;
  UnifiedMargin table;
  std::string error;

  Auditor(const std::string& urdf,const std::string& path) {
    if (!fk.initializeKinematics(urdf,"base_link",&error) || !model.load(urdf,{"base_link"},&error))
      throw std::runtime_error(error);
    table.load(path,urdf,fk.activeJointNames(),.005);
    occupied=loadTrackingMargins(urdf);
  }

  VbcPrimitiveFrame instant(const Eigen::VectorXd& q) {
    std::vector<VbcPrimitiveFrame> frames;
    if (!model.computeTrajectory(fk,{q},&frames,&error)) throw std::runtime_error(error);
    return frames.at(0);
  }
};

void checkStarts(Auditor& a) {
  const int n=61;
  auto cloud=TrackingEvidenceGrid::make(n,n,n,{{-1.5,-1.5,-1.5}},.05);
  cloud.header.frame_id="base_link"; cloud.header.stamp.fromNSec(1);
  VbcGrid grid;
  if (!unifiedGrid(cloud,grid)) throw std::runtime_error("property map invalid");
  for (int x=0;x<n;++x) for (int y=0;y<n;++y)
    std::fill_n(cloud.data.begin()+TrackingEvidenceGrid::offset(cloud,x,y,0),n,1);
  std::mt19937_64 rng(611617);
  std::uniform_real_distribution<double> angle(-.6,.6), direction(-1.,1.);
  const Eigen::VectorXd zero=Eigen::VectorXd::Zero(7);
  int attempts=0,passed=0,negative=0,mismatched=0;
  while (passed<1000 && ++attempts<=6000) {
    Eigen::VectorXd q(7),delta(7);
    for (int i=0;i<7;++i) {q[i]=angle(rng);delta[i]=direction(rng)*.001;}
    const auto start=a.instant(q);
    // Pick a surface neighbourhood of a random moving solid. Its grid will
    // contain both free and unknown centres even on the accepted examples.
    const auto& solid=start.primitives.at(rng()%start.primitives.size());
    Eigen::Vector3d ray(direction(rng),direction(rng),direction(rng));
    if (ray.norm()<1e-6) continue;
    Eigen::Vector3d witness=solid.center+ray.normalized()*(.07+.08*std::abs(direction(rng)));
    const Eigen::Vector3i id=((witness-grid.min)/.05).array().round().cast<int>();
    auto i=TrackingEvidenceGrid::offset(cloud,id.x(),id.y(),id.z());
    cloud.data[i]=0;
    std::vector<VbcPrimitiveFrame> frames;
    std::vector<int> indices;std::vector<double> times;
    // Quadratic acceleration from zero, followed by a deceleration to rest.
    std::vector<Eigen::VectorXd> path{q,q+.5*delta,q+delta};
    std::vector<Eigen::VectorXd> curves{-.125*delta,.125*delta};
    if (!a.model.computeContinuousTrajectory(a.fk,path,{0,1,2},{0.,.2,.4},
            &frames,&indices,&times,&a.error,true,curves)) throw std::runtime_error(a.error);
    UnifiedWitness w;
    bool sign=unifiedFrame(a.table,start,zero,cloud,grid,a.occupied,true,0.,w);
    for (const auto& f:frames) if (sign)
      sign=unifiedFrame(a.table,f,delta.cwiseAbs()/.2,cloud,grid,a.occupied,true,0.,w);
    if (sign) {
      ++passed;
      if (!unifiedFrame(a.table,start,zero,cloud,grid,a.occupied,false,0.,w)) ++mismatched;
    }
    cloud.data[i]=1;
    // A cell centred inside an actual URDF collision solid must stop both.
    const Eigen::Vector3i inner=((solid.center-grid.min)/.05).array().round().cast<int>();
    const auto inner_id=TrackingEvidenceGrid::offset(cloud,inner.x(),inner.y(),inner.z());
    cloud.data[inner_id]=0;
    if (!unifiedFrame(a.table,start,zero,cloud,grid,a.occupied,false,0.,w)) {
      if (unifiedFrame(a.table,start,zero,cloud,grid,a.occupied,true,0.,w)) ++mismatched;
      ++negative;
    }
    cloud.data[inner_id]=1;
  }
  std::cout<<"property "<<passed<<" "<<attempts<<" "<<negative<<" "<<mismatched<<"\n";
  if (passed!=1000 || !negative || mismatched) throw std::runtime_error("sign/start property failed");
}

int main(int argc,char** argv) {
  if (argc<4) return 2;
  try {
    Auditor a(argv[2],argv[3]);std::string mode=argv[1];
    if (mode=="property") {checkStarts(a);return 0;}
    if (mode=="lookup") {
      std::string link;
      while (std::cin>>link) {
        Eigen::VectorXd dq(7);
        for (int i=0;i<7;++i) if (!(std::cin>>dq[i])) throw std::runtime_error("partial query");
        try {
          const auto& b=a.table.at(link,dq);
          std::cout<<"value "<<std::hexfloat<<b.e<<" "<<b.s<<" "<<b.r<<" "<<b.tau<<"\n";
        } catch (const UnsupportedUnifiedSpeed&) {std::cout<<"outside\n";}
      }
      return 0;
    }
    if (mode!="replay" || argc!=5) return 2;
    int nx,ny,nz;std::array<double,3> origin;double res;
    std::cin>>nx>>ny>>nz>>origin[0]>>origin[1]>>origin[2]>>res;
    if (!std::cin || nx<1 || ny<1 || nz<1) throw std::runtime_error("missing grid");
    auto grid=TrackingEvidenceGrid::make(nx,ny,nz,origin,res);
    grid.header.stamp.fromNSec(1);grid.header.frame_id="base_link";
    std::ifstream cells(argv[4],std::ios::binary);
    for(int x=0;x<nx;++x) for(int y=0;y<ny;++y)
      cells.read(reinterpret_cast<char*>(grid.data.data()+TrackingEvidenceGrid::offset(grid,x,y,0)),nz);
    VbcGrid region;
    if (!cells || cells.peek()!=EOF || !unifiedGrid(grid,region)) throw std::runtime_error("grid length mismatch");
    std::string which;double phase;
    while (std::cin>>which>>phase) {
      Eigen::VectorXd q(7),v(7);
      for (auto* vec:{&q,&v}) for(int j=0;j<7;++j)
        if (!(std::cin>>(*vec)[j])) throw std::runtime_error("partial measured state");
      UnifiedWitness w;
      try {unifiedFrame(a.table,a.instant(q),v,grid,region,a.occupied,which=="sign",phase,w);}
      catch(const UnsupportedUnifiedSpeed&) {w.result="unsupported_speed";}
      std::cout<<std::setprecision(17)<<"decision "<<which<<" "<<phase<<" "<<w.result<<" "
        <<w.blocker<<" "<<(w.link.empty()?"none":w.link)<<" "<<w.raw<<" "<<w.predicted<<" "<<w.reserve<<"\n";
    }
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
}
