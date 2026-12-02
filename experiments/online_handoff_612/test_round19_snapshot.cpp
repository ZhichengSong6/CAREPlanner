#include <care_confidence_map/tracking_evidence_grid.hpp>
#include <cassert>
#include <iostream>
int main(){
 using namespace care_confidence_map;
 auto c=TrackingEvidenceGrid::make(3,4,5,{{-.2,-.1,0.}},.05);
 for(int x=0;x<3;++x)for(int y=0;y<4;++y)for(int z=0;z<5;++z)c.data[TrackingEvidenceGrid::offset(c,x,y,z)]=(x+y+z)%3;
 auto old=c;unsetenv("CARE_AUDIT_SNAPSHOT_VERSIONS");stampSnapshotVersion(c,17);
 assert(c.data==old.data && c.fields.size()==old.fields.size() && c.point_step==old.point_step);
 setenv("CARE_AUDIT_SNAPSHOT_VERSIONS","true",1);
 auto missing=old;stampSnapshotVersion(missing,0);assert(missing.data==old.data && missing.fields.size()==old.fields.size());
 stampSnapshotVersion(c,17);
 assert(TrackingEvidenceGrid::valid(c) && snapshotVersion(c)==17);
 for(int x=0;x<3;++x)for(int y=0;y<4;++y){
  assert(std::memcmp(c.data.data()+x*c.row_step+y*c.point_step,old.data.data()+x*old.row_step+y*old.point_step,old.point_step)==0);
  for(int z=0;z<5;++z)assert(TrackingEvidenceGrid::state(c,x,y,z)==TrackingEvidenceGrid::state(old,x,y,z));
 }
 auto stride=c.point_step;stampSnapshotVersion(c,18);assert(c.point_step==stride && snapshotVersion(c)==18);
 c.fields.back().count=1;assert(!TrackingEvidenceGrid::valid(c) && snapshotVersion(c)==0);
 std::cout<<"R19 version metadata: default bytes identical, all cell decisions identical, versions17/18 exact\n";
}
