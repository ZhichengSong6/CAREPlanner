#include <egocentric_arm_planner/numerical_box_recovery.hpp>
#include <cassert>
#include <cmath>
int main(){
 using egocentric_arm_planner::includeNumericalBrake;
 double lo=-.02,hi=-.008768;
 assert(includeNumericalBrake(0.,-.1,.1,lo,hi));assert(lo==-.02&&hi==0.);
 lo=-.02;hi=-.008768;assert(!includeNumericalBrake(.2,-.1,.1,lo,hi));assert(hi==-.008768);
 lo=hi=0.;assert(!includeNumericalBrake(.1,0.,0.,lo,hi));assert(lo==0.&&hi==0.);
 lo=-.02;hi=.01;assert(!includeNumericalBrake(0.,-.1,.1,lo,hi));assert(lo==-.02&&hi==.01);
 lo=-.02;hi=-.01;assert(!includeNumericalBrake(NAN,-.1,.1,lo,hi));assert(hi==-.01);
 lo=-.086;hi=.086;assert(includeNumericalBrake(.125,-2.,2.,lo,hi));assert(hi==.125);
 lo=-.02;hi=-.008768;assert(includeNumericalBrake(0.,-.1,.1,lo,hi,.01));assert(hi==.01);
}
