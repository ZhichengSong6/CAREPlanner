#include <care_confidence_map/speed_tracking_margin.hpp>
#include <kdl/chainjnttojacsolver.hpp>
#include <kdl_parser/kdl_parser.hpp>
#include <cassert>
#include <random>

int main(int argc,char** argv) {
  using namespace care_confidence_map;
  assert(argc==4);
  const std::vector<std::string> names{"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  setenv("CARE_SPEED_ENVELOPE_FILE",argv[3],1);
  setenv("CARE_SPEED_KINEMATIC_URDF",argv[2],1);
  TrackingMargins old;
  for (auto n:{"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"}) old[n]=.014606;
  SpeedTrackingSchedule table;
  table.load(argv[1],names,old);
  KDL::Tree tree;
  assert(kdl_parser::treeFromFile(argv[2],tree));
  KDL::Chain chain;
  assert(tree.getChain("base_link","EE_link",chain));
  KDL::ChainJntToJacSolver jacobian(chain);
  std::mt19937 rng(616);
  std::uniform_real_distribution<double> random(-1.,1.);
  for (int i=0;i<80;++i) {
    KDL::JntArray joints(7);
    Eigen::VectorXd q(7),v(7),c(7),delta(7);
    for (int j=0;j<7;++j) { joints(j)=q[j]=random(rng); v[j]=random(rng);c[j]=.001*random(rng);delta[j]=.03*random(rng); }
    KDL::Jacobian jac(7);
    assert(jacobian.JntToJac(joints,jac)==0);
    assert(std::abs(table.kinematics.at(q,v)-(jac.data.topRows(3)*v).norm())<1e-10);
    constexpr double duration=.13;
    const auto envelope=table.interval(q,q+delta,c,duration,.1,.79);
    for (int k=0;k<=100;++k) {
      const double s=.1+.69*k/100.;
      const double speed=table.kinematics.at(q+s*delta+4.*s*(1.-s)*c,(delta+(4.-8.*s)*c)/duration);
      const auto floor=table.range(speed,speed);
      for (const auto& link:floor) assert(envelope.at(link.first)>=link.second);
    }
  }
  const auto rest=table.range(0.,0.);
  assert(rest.at("link1")<.003 && old.at("link1")>.003);
  assert(rest.at("link4")>.003);
  assert(table.range(.02,.02)==table.bands[1]);
  assert(table.range(.02,.020001).at("link4")>=table.bands[2].at("link4"));
  assert(table.range(NAN,.001)==table.fallback);
  assert(cubePenetrationBound(.05,.05)==0.);
  assert(std::abs(cubePenetrationBound(.05,.003)-(.025-.003/std::sqrt(3.)))<1e-14);
}
