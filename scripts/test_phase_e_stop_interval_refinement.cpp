#include <care_confidence_map/stop_interval_refinement.hpp>
#include <cassert>
#include <iostream>
#include <set>

// Actual F2 decision at 31.121 ROS s, c616f2clutter1, map sequence 2266.
int main(int argc, char** argv) {
  using namespace care_confidence_map;
  assert(argc == 2);
  VbcPrimitiveModel geometry;
  TrajectoryRiskEvaluator fk;
  std::string error;
  assert(geometry.load(argv[1], {"base_link"}, &error));
  assert(fk.initializeKinematics(argv[1], "base_link", &error));
  Eigen::VectorXd q(7), dq(7);
  q << .0399210605832119,.039928792964516,-.0399269351458598,.039925973244098,
       -.0244718133508401,.0399234156504633,-.0399219514060256;
  dq << .0719325308925043,.0720137567882927,-.0720227128484401,.0720486125812067,
        -.0411839364894677,.0719845907582025,-.0719368665189341;
  const Eigen::VectorXd acceleration=Eigen::VectorXd::Constant(7,.5);
  const Eigen::Vector3d cell(.1,0.,.7);
  const double reaction=.04, margin=.02307198;
  std::set<double> events{0.,reaction};
  for (Eigen::Index j=0;j<dq.size();++j) events.insert(reaction+std::abs(dq[j])/acceleration[j]);
  std::vector<double> knots(events.begin(),events.end()), times;
  std::vector<Eigen::VectorXd> poses,curvature;
  std::vector<int> indices,frame_indices;
  for(size_t k=0;k<knots.size();++k) {
    poses.push_back(stoppingPose(q,dq,acceleration,reaction,knots[k]));
    indices.push_back(k);
    if(k) curvature.push_back(stoppingPose(q,dq,acceleration,reaction,.5*(knots[k-1]+knots[k]))-
                              .5*(poses[k-1]+poses[k]));
  }
  std::vector<VbcPrimitiveFrame> frames;
  assert(geometry.computeContinuousTrajectory(fk,poses,indices,knots,&frames,&frame_indices,&times,
                                              &error,true,curvature));
  bool reproduced=false;
  for(size_t k=0;k<frames.size();++k) {
    if(std::abs(times[k]-.122368)>1e-5) continue;
    const double right=(k+1<times.size())?times[k+1]:knots.back();
    const auto& frame=frames[k];
    for(size_t p=0;p<frame.primitives.size();++p) {
      const auto& solid=frame.primitives[p];
      if(solid.link_name!="link4") continue;
      const double coarse=solid.signedDistance(cell)-frame.motion_bounds[p];
      if(std::abs(coarse-.0226513)>1e-6) continue;
      int budget=24;
      double clearance=0.;
      assert(coarse<margin);
      assert(proveStopInterval(geometry,fk,q,dq,acceleration,reaction,times[k],right,
                               cell,margin,&budget,&clearance));
      assert(clearance>0. && budget<24);
      std::cout<<"coarse_sdf_m="<<coarse<<" margin_m="<<margin<<" proved_gap_m="<<clearance
               <<" fk="<<24-budget<<'\n';
      budget=0;
      assert(!proveStopInterval(geometry,fk,q,dq,acceleration,reaction,times[k],right,
                                cell,margin,&budget,&clearance));
      budget=24;
      assert(!proveStopInterval(geometry,fk,q,dq,acceleration,reaction,times[k],right,
                                solid.center,margin,&budget,&clearance));
      reproduced=true;
    }
  }
  assert(reproduced);
  int budget=24;
  double clearance=0.;
  assert(!proveStopInterval(geometry,fk,q,dq,acceleration,reaction,0.,knots.back(),
                            cell,margin,&budget,&clearance));
  std::cout<<"CHECKS passed for a certified complete subinterval, an exhausted budget, a true collision and a brake transition\n";
}
