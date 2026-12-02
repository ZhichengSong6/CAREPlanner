#include "egocentric_arm_planner/liveness_task_policy.hpp"
#include <iostream>
#include <iomanip>
using namespace egocentric_arm_planner;
int main(){LivenessTaskPolicy policy;double t;int quiet,attempt;
  while(std::cin>>t>>quiet>>attempt){
    if(attempt)policy.attempted(t);
    if(policy.tick(t,quiet,true))std::cout<<std::setprecision(17)<<t<<'\n';
  }
}
