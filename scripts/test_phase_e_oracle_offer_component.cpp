#include "egocentric_arm_planner/local_sparse_scp_planner.hpp"
#include <boost/make_shared.hpp>
#include <cstdlib>
#include <iostream>

namespace egocentric_arm_planner {
struct KnownGroundFixture {
  LocalSparseSCPPlanner p;
  ros::NodeHandle n;
  void expect(bool ok,const std::string& reason) {if(!ok)throw std::runtime_error(reason);}
  void run() {
    p.dof_=7;p.viewpoint_enabled_=true;p.unified_monitor_enabled_=true;p.replacement_budget_v3_=true;
    p.terminal_goal_valid_=true;p.terminal_goal_revision_=3;p.mode_epoch_=4;p.terminal_ee_frame_="EE_link";
    p.joint_names_={"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
    p.q_min_=Eigen::VectorXd::Constant(7,-3.);p.q_max_=Eigen::VectorXd::Constant(7,3.);
    p.has_joint_state_=true;
    p.latest_joint_state_.name=p.joint_names_;p.latest_joint_state_.position.assign(7,0.);
    p.latest_joint_state_.velocity.assign(7,0.);
    std::string error,geom=std::getenv("CARE_G3_GEOMETRY");
    expect(p.primitive_observation_guard_.initialize(geom+"/Arm.urdf",geom+"/Arm_with_self_filter_collision.urdf",
           "base_link",p.joint_names_,{"base_link","link1"},&error),"real FK initialization: "+error);
    p.viewpoint_event_pub_=n.advertise<std_msgs::String>("events",8);
    const char* input=std::getenv("CARE_ORACLE_STEP_FILE");
    std::string sha=std::getenv("CARE_ORACLE_STEP_SHA256");
    boost::property_tree::ptree doc;read_json(input,doc);
    p.oracle_step_.load(input,sha);
    const auto q=OracleStep::array<double,7>(doc.get_child("q1_star"));
    const auto pos=OracleStep::array<double,3>(doc.get_child("suggested_cell.center_m"));const auto key=p.oracle_step_.index();
    auto grid=care_confidence_map::TrackingEvidenceGrid::make(39,39,30,{{-.95,-.95,0.}},.05);
    ros::Time now(63,120000000);ros::Time::setNow(now);
    grid.header.stamp=now-ros::Duration(.02);grid.header.frame_id="base_link";p.oracle_step_.map(grid);
    p.latest_joint_state_.header.stamp=now-ros::Duration(.01);
    const auto source=grid.header.stamp.toNSec(),id=now.toNSec();const auto token=ViewpointFrontiers::token(4,source,id);
    const auto lineage=p.replacementLineageLocked();const auto budget=p.replacement_budget_.remaining(lineage);
    auto request=boost::make_shared<std_msgs::String>();
    auto offer=[&](const std::string& witness) {
      std::ostringstream out;out<<std::setprecision(17)<<"{\"action\":\"offer\",\"id\":"<<id<<",\"token\":\""<<token
        <<"\",\"epoch\":4,\"q\":[";
      for(std::size_t j=0;j<q.size();++j)out<<(j?",":"")<<q[j];
      out<<"],\"center\":["<<pos[0]<<','<<pos[1]<<','<<pos[2]<<"],\"cell\":["<<key[0]<<','<<key[1]<<','<<key[2]
        <<"],\"frontier_stamp_ns\":"<<source<<",\"oracle_sha\":\""<<witness<<"\"}";
      request->data=out.str();p.viewpointCallback(request);
    };
    // No E4 frontier, no signed trajectory and no live simulator are introduced.
    expect(p.viewpoint_frontiers_.plans.empty(),"fixture must have no previous frontier");
    offer(std::string(64,'1'));
    p.latest_joint_state_.velocity[2]=.1;offer(sha);
    expect(!p.viewpoint_.id && p.replacement_budget_.remaining(lineage)==budget,"rejected offer consumed a lease");
    p.latest_joint_state_.velocity[2]=0.;offer(sha);
    expect(p.viewpoint_.id==id && p.viewpoint_.token==token && p.viewpoint_.source_stamp==source &&
           p.viewpoint_.epoch==4 && p.viewpoint_.token_epoch==4 && p.plan_requested_ &&
           p.plan_request_reason_=="viewpoint_goal" && p.replacement_budget_.remaining(lineage)==budget-1,
           "exact G4 offer did not route to the ordinary viewpoint planner");
    offer(sha);expect(p.replacement_budget_.remaining(lineage)==budget-1,"repeated offer double charged");
    const double start=p.viewpoint_.start;
    expect(p.viewpoint_.update(start+2.,p.viewpoint_.best,true)=="no_progress","two-second no-progress limit lost");
    expect(p.viewpoint_.update(start+8.,0.,true)=="timeout","eight-second cap lost");
    request->data="{\"action\":\"end\",\"id\":"+std::to_string(id)+",\"token\":\"wrong\",\"reason\":\"observed\"}";
    p.viewpointCallback(request);expect(p.viewpoint_.id==id,"stale token ended the session");
    request->data="{\"action\":\"end\",\"id\":"+std::to_string(id)+",\"token\":\""+token+"\",\"reason\":\"token_invalid\"}";
    p.viewpointCallback(request);
    expect(!p.viewpoint_.id && p.plan_requested_ && p.plan_request_reason_=="restore_task_after_viewpoint","ordinary task not restored");
    std::cout<<"OBSERVED state=accepted source="<<source<<" token="<<token
             <<" prior_frontiers=0 actual_signature=0 remaining="<<p.replacement_budget_.remaining(lineage)
             <<" after=restore_task_after_viewpoint"<<std::endl;
  }
};
}
int main(int argc,char** argv) {
  const char* private_master=std::getenv("CARE_COMPONENT_MASTER"),*uri=std::getenv("ROS_MASTER_URI");
  if(!private_master || !uri || std::string(private_master)!=uri || std::string(uri).find("http://127.0.0.1:")!=0)return 2;
  ros::init(argc,argv,"oracle_offer_component");egocentric_arm_planner::KnownGroundFixture{}.run();
}
