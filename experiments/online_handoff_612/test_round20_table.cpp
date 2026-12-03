#include <care_confidence_map/unified_margin.hpp>
#include <cassert>
#include <iostream>
int main(int argc,char** argv) {
 assert(argc==4);
 using namespace care_confidence_map;
 const std::vector<std::string> joints{"joint1","joint2","joint3","joint4","wrist_joint1","wrist_joint2","wrist_joint3"};
 UnifiedMargin m; m.load(argv[1],argv[2],joints,.005);
 Eigen::VectorXd q=Eigen::VectorXd::Zero(7);
 assert(m.sha()=="77d983bfbdcbcecf5f72c8be97666a6e0e602b6dc75782628e53a8d08a616193");
 assert(std::abs(m.at("link1",q).r-.00988694801630027)<1e-12);
 unsetenv("CARE_DIAG_OLD_BRAKE_TABLE");unsetenv("CARE_DIAGNOSTIC_RUN");
 setenv("CARE_BRAKE_START_ENVELOPE_FILE",argv[3],1);
 bool rejected=false;try{m.loadEnvironment(argv[2],joints);}catch(const std::runtime_error&){rejected=true;}
 assert(rejected);
 setenv("CARE_DIAG_OLD_BRAKE_TABLE","true",1);setenv("CARE_DIAGNOSTIC_RUN","true",1);
 m.loadEnvironment(argv[2],joints);assert(std::abs(m.at("link1",q).r-.006651248688107458)<1e-12);
 std::cout<<"R20 native dense R1 and explicit legacy diagnostic: PASS\n";
}
