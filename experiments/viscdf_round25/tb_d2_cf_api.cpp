// OFFLINE DIAGNOSTIC ONLY. No node, publisher, production parameter change.
#include "tb3_cf_api.cpp"
EXPORT int tbd2_forecast(const double* q,const double* dq,std::int64_t stamp,std::int64_t decision,
    const std::int64_t* times,const double* commands,int count,const unsigned char* states,
    const double* errors,const std::int64_t* delays,int delay_count,double* out){
  if(!engine||delay_count<1){error="Uninitialized delay-family diagnostic";return 1;}
  auto& params=const_cast<care_tb1::Parameters&>(engine->errors().parameters());
  const auto original=params.latency_ns;
  try{
    double raw[23],tube[23];bool first=true;
    for(int i=0;i<delay_count;++i){
      if(delays[i]<0||delays[i]>21000000)throw std::runtime_error("Unregistered diagnostic delay");
      params.latency_ns=delays[i];double current[23];
      const int code=tb3_forecast(q,dq,stamp,decision,times,commands,count,states,errors,current);
      if(code)throw std::runtime_error(error);
      if(first||current[0]<raw[0])std::copy_n(current,23,raw);
      if(first||current[1]<tube[1])std::copy_n(current,23,tube);
      first=false;
    }
    params.latency_ns=original;std::copy_n(raw,23,out);
    out[1]=tube[1];out[7]=tube[7];std::copy_n(tube+15,8,out+15);
    // Error lookup stays on the unchanged21ms command-velocity envelope.
    double velocity[14];const int code=tb3_velocity(dq,times,commands,count,decision,velocity);
    if(code)throw std::runtime_error(error);std::copy_n(velocity+7,7,out+8);
    return 0;
  }catch(const std::exception& e){params.latency_ns=original;
    const_cast<care_tb1::ErrorEnvelope&>(engine->errors()).clearDiagnosticErrors();error=e.what();return 1;}
}
