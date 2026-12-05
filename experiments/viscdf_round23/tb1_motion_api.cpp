#include "tb1_motion.hpp"
#include <string>
namespace {thread_local std::string error;}
extern "C" const char* tb1_error(){return error.c_str();}
extern "C" int tb1_predict(const double* q,const double* dq,std::int64_t stamp,std::int64_t decision,
    const std::int64_t* times,const double* commands,int count,std::int64_t latency,std::int64_t age,
    double* output,std::int64_t* output_times,int capacity,std::int64_t* metadata){
  try{
    if(count<1||capacity<1)throw std::runtime_error("TB1 empty ABI input/output");
    care_tb1::State state;state.stamp_ns=stamp;
    std::copy_n(q,7,state.q.begin());std::copy_n(dq,7,state.dq.begin());
    std::vector<care_tb1::Command> history;
    for(int i=0;i<count;++i){care_tb1::Command c;c.effective_ns=times[i];std::copy_n(commands+7*i,7,c.velocity.begin());history.push_back(c);}
    care_tb1::Parameters p;p.latency_ns=latency;p.maximum_state_age_ns=age;
    const auto result=care_tb1::predict(state,decision,history,p);
    if(int(result.samples.size())>capacity)throw std::runtime_error("TB1 output capacity too small");
    for(std::size_t i=0;i<result.samples.size();++i){output_times[i]=result.samples[i].stamp_ns;
      std::copy(result.samples[i].q.begin(),result.samples[i].q.end(),output+14*i);
      std::copy(result.samples[i].command.begin(),result.samples[i].command.end(),output+14*i+7);}
    metadata[0]=result.state_age_ns;metadata[1]=result.brake_start_ns;metadata[2]=result.zero_command_ns;
    error.clear();return int(result.samples.size());
  }catch(const std::exception& exception){error=exception.what();return -1;}
}
