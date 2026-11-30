#include <pinocchio/fwd.hpp>
// Offline cross-check of the actual C4 proposal geometry against production
// care_reference_distances on a saved grid and measured joint poses.
#include "egocentric_arm_planner/primitive_observation_guard.hpp"
#include "egocentric_arm_planner/solver_margin_bounds.hpp"
#include <care_confidence_map/unified_margin.hpp>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc,char** argv) {
  using namespace egocentric_arm_planner;
  using namespace care_confidence_map;
  if(argc!=5) return 2;
  PrimitiveObservationGuard guard;
  std::string err;
  const std::vector<std::string> joints={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
  if(!guard.initialize(argv[1],argv[2],"base_link",joints,{"base_link"},&err))
    throw std::runtime_error(err);
  UnifiedMargin table;table.loadEnvironment(argv[2],joints);
  const auto occupied=loadTrackingMargins(argv[2]);
  std::ifstream in(argv[3],std::ios::binary);
  int dim[3],n;double xyzr[4];
  in.read(reinterpret_cast<char*>(dim),sizeof(dim));in.read(reinterpret_cast<char*>(xyzr),sizeof(xyzr));
  in.read(reinterpret_cast<char*>(&n),sizeof(n));
  if(n<1 || n>10000 || dim[0]<1 || dim[0]>128 || dim[1]<1 || dim[1]>128 || dim[2]<1 || dim[2]>128)return 2;
  auto cloud=TrackingEvidenceGrid::make(dim[0],dim[1],dim[2],{xyzr[0],xyzr[1],xyzr[2]},xyzr[3]);
  cloud.header.frame_id="base_link";cloud.header.stamp.fromNSec(1000000000);
  for(int i=0;i<dim[0];++i)for(int j=0;j<dim[1];++j)
    in.read(reinterpret_cast<char*>(&cloud.data[TrackingEvidenceGrid::offset(cloud,i,j,0)]),dim[2]);
  Eigen::MatrixXd q(7,n),expected(7,n),actual;
  in.read(reinterpret_cast<char*>(q.data()),sizeof(double)*7*n);
  in.read(reinterpret_cast<char*>(expected.data()),sizeof(double)*7*n);
  if(!in || !guard.physicalSpeedClearances(q,cloud,occupied,actual,err))throw std::runtime_error(err);
  const double error=(actual-expected).cwiseAbs().maxCoeff();
  if(error>1e-9)throw std::runtime_error("proposal geometry differs from frozen native reference: "+std::to_string(error));
  auto names=solverMarginLinks();
  Eigen::MatrixXd lever(7,7),caps(7,n);
  int statically_blocked=0;
  for(int i=0;i<7;++i) {
    auto& l=names[i];
    for(int j=0;j<7;++j)lever(i,j)=table.levers(l)[j];
    for(int k=0;k<n;++k) {
      const double d=actual(i,k),v=table.solverSpeedLimit(l,d,.025);
      caps(i,k)=v;
      Eigen::VectorXd dq=Eigen::VectorXd::Zero(7);
      if(d<table.at(l,dq).r) {if(v!=0.)return 3;++statically_blocked;continue;}
      int axis=0;while(axis<7 && lever(i,axis)==0.)++axis;
      for(int sub=0;axis<7 && sub<=100;++sub) {
        dq[axis]=(v*.999999999)*sub/(100.*lever(i,axis));
        if(table.at(l,dq).r+.025*table.speed(l,dq)>d+1e-12)return 4;
      }
    }
  }
  // One auxiliary magnitude per joint, all mixed signs and speeds share it.
  std::vector<Eigen::Triplet<double>> entries;
  Eigen::VectorXd upper=Eigen::VectorXd::Constant(21*n,1e9);
  Eigen::VectorXd lower=Eigen::VectorXd::Constant(14*n,-1e9);
  appendSolverMarginBounds(lever,caps,0,7*n,0,entries,upper,lower);
  Eigen::SparseMatrix<double> G(21*n,14*n);G.setFromTriplets(entries.begin(),entries.end());
  Eigen::VectorXd speeds(14*n);
  for(int trial=0;trial<20;++trial) {
    for(int i=0;i<7*n;++i){speeds[i]=.031*std::sin(trial+i*.71);speeds[7*n+i]=std::abs(speeds[i]);}
    Eigen::VectorXd checked=G*speeds-upper;
    for(int k=0;k<n;++k){
      if(checked.segment(21*k,14).maxCoeff()>1e-12)return 5;
      Eigen::VectorXd margin=lever*speeds.segment(7*k,7).cwiseAbs()-caps.col(k);
      if((checked.segment(21*k+14,7)-margin).cwiseAbs().maxCoeff()>1e-12)return 6;
    }
  }
  // Signed intervals take a componentwise maximum before the material sum.
  // The two endpoints are each valid by themselves but their shared interval
  // reaches the next bin. Exercise the measured initial velocity and an
  // interior pair, including opposite signs at the two knots.
  Eigen::MatrixXd mixed_lever=Eigen::MatrixXd::Zero(7,7);
  mixed_lever(0,0)=mixed_lever(0,1)=1.;
  Eigen::MatrixXd mixed_caps=Eigen::MatrixXd::Constant(7,2,.08);
  Eigen::VectorXd initial=Eigen::VectorXd::Zero(7); initial[0]=.06;
  constexpr int variables=28;
  const int num_rows=solverMarginRowCount(2,true);
  Eigen::VectorXd mixed_upper=Eigen::VectorXd::Constant(num_rows,1e9);
  Eigen::VectorXd mixed_lower=Eigen::VectorXd::Constant(variables,-1e9);
  std::vector<Eigen::Triplet<double>> mixed_entries;
  appendSolverMarginBounds(mixed_lever,mixed_caps,0,14,0,mixed_entries,mixed_upper,mixed_lower,&initial);
  Eigen::SparseMatrix<double> interval(num_rows,variables);
  interval.setFromTriplets(mixed_entries.begin(),mixed_entries.end());
  Eigen::VectorXd x=Eigen::VectorXd::Zero(variables);
  x[1]=-.07;x[7]=-.06;
  x.segment(14,7)=initial.cwiseAbs().cwiseMax(x.head(7).cwiseAbs());
  x.tail(7)=x.head(7).cwiseAbs().cwiseMax(x.segment(7,7).cwiseAbs());
  const Eigen::VectorXd bad=interval*x-mixed_upper;
  if(std::abs(bad[14]-.05)>1e-12 || std::abs(bad[35]-.05)>1e-12)return 7;
  x[14]=0.;x[22]=0.;
  if(mixed_lower[14]<=x[14] || (interval*x-mixed_upper).maxCoeff()<.068)return 8;
  x.setZero();x[1]=-.01;x[7]=.04;
  x.segment(14,7)=initial.cwiseAbs().cwiseMax(x.head(7).cwiseAbs());
  x.tail(7)=x.head(7).cwiseAbs().cwiseMax(x.segment(7,7).cwiseAbs());
  if((interval*x-mixed_upper).maxCoeff()>1e-12 || (mixed_lower-x).maxCoeff()>1e-12)return 9;
  std::ofstream result(argv[4]);
  result<<std::setprecision(17)<<"{\"max_production_distance_error_m\":"<<error<<",\"measured_poses\":"<<n
        <<",\"link_poses\":"<<7*n<<",\"statically_blocked_link_poses\":"<<statically_blocked
        <<",\"velocity_fractions_checked_per_static_feasible_link_pose\":101,\"mixed_sign_QP_vectors\":20"
        <<",\"signed_interval_initial_and_interior_crossing\":true}\n";
  return 0;
}
