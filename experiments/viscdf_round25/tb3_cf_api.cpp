// OFFLINE ONLY: numerical error families evaluated from frozen parameter files
// by the serial Python reader. No ROS node, publisher, controller or task entry.
// Geometry, causal velocity envelope and21ms motion remain the shared functions.
#include "../viscdf_round24/tb2_forecast_api.cpp"
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT const char* tb3_error(){return error.c_str();}
EXPORT int tb3_init(const char* parameters,const char* sha,const char* fk,const char* primitives,const char* maskfile){
  return tb1_forecast_init(parameters,sha,fk,primitives,maskfile,"M");
}
EXPORT int tb3_velocity(const double* dq,const std::int64_t* stamps,const double* commands,int count,std::int64_t decision,double* out){
  try{
    if(!engine||count<1)throw std::runtime_error("TB3 offline velocity input missing");
    care_tb1::State state;std::copy_n(dq,7,state.dq.begin());std::vector<care_tb1::Command> history(count);
    for(int i=0;i<count;++i){history[i].effective_ns=stamps[i];std::copy_n(commands+7*i,7,history[i].velocity.begin());}
    const auto bound=care_tb1::monitorVelocityEnvelope(state,decision,history,engine->errors().parameters());
    for(int j=0;j<7;++j){out[j]=bound[j];out[7+j]=engine->errors().speed(care_tb1::movingLinks()[j],bound);}
    return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}
EXPORT int tb3_forecast(const double* q,const double* dq,std::int64_t stamp,std::int64_t decision,const std::int64_t* times,
                       const double* commands,int count,const unsigned char* states,const double* errors,double* out){
  try{
    if(!engine)throw std::runtime_error("TB3 offline engine uninitialized");
    // The underlying object is non-const. Its public API normally exposes
    // only immutable parameters; this isolated diagnostic owns the sole writer.
    auto& table=const_cast<care_tb1::ErrorEnvelope&>(engine->errors());care_tb1::Joint values;std::copy_n(errors,7,values.begin());
    table.setDiagnosticErrors(values);
    const int code=tb1_forecast(q,dq,stamp,decision,times,commands,count,states,out);
    table.clearDiagnosticErrors();return code;
  }catch(const std::exception& e){error=e.what();return 1;}
}
