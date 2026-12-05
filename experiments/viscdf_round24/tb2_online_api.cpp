// TB2 production adapter: exact incoming ROS grid, not a synthesized fresh map.
// Both online execution review and inline limiter monitor call predictClearance.
#include "tb2_forecast_api.cpp"
#include <ros/serialization.h>
extern "C" int tb2_measured_clearance(const double* q,const double* dq,
    std::int64_t state_stamp,std::int64_t decision,const std::int64_t* command_stamps,
    const double* commands,int command_count,const unsigned char* serialized_grid,
    std::uint32_t bytes,double* result){
  try{
    if(!engine||engine->errors().role()!="M"||command_count<1||!bytes)
      throw std::runtime_error("TB2 measured monitor needs M, history and original map");
    sensor_msgs::PointCloud2Ptr wire(new sensor_msgs::PointCloud2);
    ros::serialization::IStream stream(const_cast<unsigned char*>(serialized_grid),bytes);
    ros::serialization::deserialize(stream,*wire);
    if(stream.getLength()!=0)throw std::runtime_error("TB2 map trailing bytes");
    care_tb1::Grid checked;checked.mask=mask;checked.read(wire);
    if(wire->header.stamp.toNSec()>std::uint64_t(decision)||decision-std::int64_t(wire->header.stamp.toNSec())>100000000)
      throw std::runtime_error("TB2 future or stale original map");
    engine->grid(wire);care_tb1::State state;state.stamp_ns=state_stamp;
    std::copy_n(q,7,state.q.begin());std::copy_n(dq,7,state.dq.begin());
    std::vector<care_tb1::Command> history(command_count);
    for(int i=0;i<command_count;++i){history[i].effective_ns=command_stamps[i];std::copy_n(commands+7*i,7,history[i].velocity.begin());}
    ros::Time::init();ros::Time now;now.fromNSec(decision);ros::Time::setNow(now);
    double stamp=0.;std::uint64_t version=0,exact=0;
    result[0]=engine->predictClearance(state,decision,history,double(decision)*1e-9,&stamp,&version,&exact);
    result[1]=double(exact);result[2]=double(version);
    return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}
