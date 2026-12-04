#include <care_confidence_map/brake_bound_b3.hpp>
#include <string>
namespace {thread_local std::string error;}
extern "C" const char* b3_error(){return error.c_str();}
extern "C" int b3_box(const double*lever,double speed,const double*accel,
                       const double*vmax,double age,double*out){
  try {
    std::array<double,7> l,a,v;
    for(int j=0;j<7;++j){l[j]=lever[j];a[j]=accel[j];v[j]=vmax[j];}
    const auto result=care_confidence_map::brakeBoxUpperB3(l,speed,a,v,age);
    out[0]=result.delay_m;out[1]=result.braking_m;out[2]=result.total_m;
    for(int j=0;j<7;++j)out[3+j]=result.initial_abs_dq[j];
    return 0;
  }catch(const std::exception& e){error=e.what();return 1;}
}
