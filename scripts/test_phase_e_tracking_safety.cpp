#include <care_confidence_map/tracking_safety.hpp>
#include <care_confidence_map/tracking_evidence_grid.hpp>
#include <cassert>
// The recorded closest center and separation are reproduced with a normal
// section of the link4 surface; the companion incident replay uses its full URDF.
int main() {
  using namespace care_confidence_map;
  VbcGrid grid{Eigen::Vector3d(-.9,-.95,0),Eigen::Vector3d(.9,.95,1.5),.05};
  VbcPrimitiveFrame frame;
  VbcPrimitive p; p.kind=PrimitiveKind::Box; p.link_name="link4";
  p.center=Eigen::Vector3d(.1-.01-.002784,0,.7); p.half_size.setConstant(.01);
  frame.primitives.push_back(p);
  TrackingMargins margins{{"link4",.014606}};
  auto clears=[&](double old) {
    return visitTrackingTube(frame,grid,margins,old,
        [](int,int,int,const Eigen::Vector3d& point,const VbcPrimitive&,double,double) {
          return (point-Eigen::Vector3d(.1,0,.7)).norm()>1e-9;
        });
  };
  assert(!clears(.00075));
  frame.primitives[0].center.x()-=.06; assert(clears(.00075));
  assert(!clears(.08));  // A larger pre-existing floor still applies.
  const Eigen::VectorXd q=Eigen::VectorXd::Zero(2);
  Eigen::VectorXd v(2),a(2);v<<.15,-.10;a<<.5,.5;
  auto stop=stoppingPose(q,v,a,.017,1.);
  assert(std::abs(stop[0]-(.017*.15+.0225))<1e-12);
  assert(std::abs(stop[1]-(-.017*.1-.01))<1e-12);
  auto cloud=TrackingEvidenceGrid::make(3,2,4,{{-.9,-.95,0}},.05);
  assert(TrackingEvidenceGrid::valid(cloud));
  cloud.data[TrackingEvidenceGrid::offset(cloud,2,1,3)]=1;
  assert(TrackingEvidenceGrid::state(cloud,2,1,3)==1);
  assert(TrackingEvidenceGrid::state(cloud,2,1,4)==0);
}
