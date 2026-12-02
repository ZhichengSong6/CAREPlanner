#include "egocentric_arm_planner/hold_reentry.hpp"
#include <iostream>
int main(){egocentric_arm_planner::HoldReentry state; double t;unsigned long long goal,evidence;int held,fresh;
 while(std::cin>>t>>goal>>held>>fresh>>evidence){if(state.tick(t,goal,held,fresh,evidence,"recorded_hold"))std::cout.precision(17),std::cout<<t<<" "<<state.attempt<<"\n";}
}
