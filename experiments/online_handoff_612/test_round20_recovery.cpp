#include <care_confidence_map/unified_margin.hpp>
#include <cassert>
#include <iostream>
int main(int argc,char**argv) {
 using namespace care_confidence_map;assert(argc==3);
 const std::vector<std::string> joints{"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
 UnifiedMargin table;table.load(argv[1],argv[2],joints,.005);
 auto cloud=TrackingEvidenceGrid::make(41,41,41,{{-1,-1,-1}},.05);
 for(int x=0;x<41;++x)for(int y=0;y<41;++y)for(int z=0;z<41;++z)cloud.data[TrackingEvidenceGrid::offset(cloud,x,y,z)]=1;
 cloud.data[TrackingEvidenceGrid::offset(cloud,24,20,20)]=0;
 VbcGrid grid{{-1,-1,-1},{1,1,1},.05};TrackingMargins occupied{{"link1",.005}};
 VbcPrimitive body;body.kind=PrimitiveKind::Box;body.link_name="link1";body.center=Eigen::Vector3d(.0113,0,0);body.rotation=Eigen::Matrix3d::Identity();body.half_size=Eigen::Vector3d::Constant(.1);
 VbcPrimitiveFrame frame;frame.primitives={body};Eigen::VectorXd u=Eigen::VectorXd::Zero(7);u[0]=.1/table.levers("link1")[0];
 StartRecovery recovery;recovery.initial=frame;recovery.velocity=u;UnifiedWitness w;
 unsetenv("CARE_START_RECOVERY");setenv("CARE_DIAGNOSTIC_RUN","true",1);
 for(int k=0;k<1000;++k) {
   const double old=table.solverSpeedLimit("link1",.005+.0003*k,.025);
   const double current=recovery.solverLimit(table,"link1",old,.0887,.001*k);
   assert(std::memcmp(&old,&current,sizeof(double))==0);
 }
 assert(!unifiedFrame(table,frame,u,cloud,grid,occupied,true,0.,w,allReferencePhases,&recovery));
 assert(w.result=="tracking_clearance");
 setenv("CARE_START_RECOVERY","true",1);
 const double cap=table.solverSpeedLimit("link1",.0887,0.);
 assert(recovery.solverLimit(table,"link1",cap,.0887,0.)>=.1-1e-12);
 assert(recovery.solverLimit(table,"link1",cap,.0887,1.)==cap);
 assert(unifiedFrame(table,frame,u,cloud,grid,occupied,true,0.,w,allReferencePhases,&recovery));
 assert(!unifiedFrame(table,frame,u,cloud,grid,occupied,true,1.,w,allReferencePhases,&recovery));
 assert(!unifiedFrame(table,frame,1.01*u,cloud,grid,occupied,true,0.,w,allReferencePhases,&recovery));
 frame.primitives[0].center.x()=.0130;
 assert(!unifiedFrame(table,frame,u,cloud,grid,occupied,true,0.,w,allReferencePhases,&recovery));
 assert(w.result=="monitor_infeasible");
 frame.primitives[0]=body;cloud.data[TrackingEvidenceGrid::offset(cloud,24,20,20)]=2;
 assert(!unifiedFrame(table,frame,u,cloud,grid,occupied,true,0.,w,allReferencePhases,&recovery));
 std::cout<<"R20 recovery: initial r deficit only, no faster than B, no worsening, h+s and OCCUPIED unchanged: PASS\n";
}
