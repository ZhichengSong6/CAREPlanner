#include "egocentric_arm_planner/final_failure_recovery.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

using egocentric_arm_planner::FinalFailureRecovery;
using Fields = FinalFailureRecovery::Fields;

void require(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}

void testReceipts() {
  FinalFailureRecovery f;
  FinalFailureRecovery::Failure e;
  Fields message={{"seq","3"},{"result","timeout"},{"committed","0"},{"safety_gate","start_continuity"},
                  {"raw_candidate_stamp_ns","40651000000"},{"audited_trajectory_stamp_ns","40708000000"},
                  {"execution_stamp_ns","0"},{"failure_kind","none"}};
  require(f.consume(message,1,1.,&e)=="unowned_raw","a different planner's raw was accepted");
  for (const auto& branch: std::vector<std::pair<std::string,std::string>>{
           {"timeout","start_continuity"},{"unsafe","gcdf"},{"unsafe","gcdf_mixed"},
           {"timeout","gcdf"},{"unsafe","vbc"},{"timeout","vbc"},{"protocol_invalid","vbc_protocol"},
           {"protocol_invalid","certificate_protocol"},{"timeout","state_evidence"}}) {
    f.offer(40651000000,12,1,0);
    message["result"]=branch.first; message["safety_gate"]=branch.second;
    message["seq"]=std::to_string(1+f.handled.size());
    require(f.consume(message,1,1.,&e)=="accepted","final candidate dropped: "+branch.second);
    require(e.owner.plan==12 && e.owner.goal==1 && e.owner.epoch==0,"wrong identity");
    require(f.consume(message,1,1.01,&e)=="duplicate","replayed rejection requested another plan");
  }
  message["result"]="safe";message["committed"]="1";message["execution_stamp_ns"]="900";
  require(f.consume(message,1,1.1,&e)=="committed","positive candidate missing");
  message["result"]="unsafe";message["committed"]="0";
  require(f.consume(message,1,2.,&e)=="not_final_failure","unsafe execution receipt became a new candidate");
  message["execution_stamp_ns"]="0";message["seq"]="999";
  require(f.consume(message,1,2.,&e)=="retired_committed_raw","retired candidate resurrected");
  f.offer(123,10,2,4);message["raw_candidate_stamp_ns"]="123";
  require(f.consume(message,1,2.,&e)=="retired_goal","different task session was treated as current");
  message.erase("audited_trajectory_stamp_ns");
  require(f.consume(message,1,2.,&e)=="not_candidate_identity","no stamp should fail closed");
}

void testHeldProgress() {
  FinalFailureRecovery f;
  require(f.holding("STOPPING","stopping_hold") && f.holding("STOPPED_HOLD","hold") &&
          !f.holding("EXECUTING","trajectory"),"incorrect tracker ownership");
  require(f.startAge(5.,true)==0. && f.startAge(7.1,true)>2.,"startup silence hidden");
  f.started(18,8.);  // A queue, replacement or outstanding evidence does not call started().
  for(int i=0; i<5; ++i) {
    const double now=8.+.5*i;
    const auto age=f.startAge(now,true);
    require((age>2.)==false,"premature stall");
  }
  require(f.startAge(10.1,true)>2.,"stuck pending/running flags hid a stall");
  require(f.startAge(10.1,false)==0.,"moving/terminal classified as silent");
  require(f.demandDue(10.1,2.1) && !f.demandDue(10.2,2.2),"watchdog rate limit");
  f.started(19,10.3);
  require(f.startAge(10.4,true)<.11,"real next plan failed to reset silence");
}

// Each input line is the real execution-side VBC String payload from an
// archived window, with no new candidate fields invented for the test.
std::size_t replayExecution(const char* path) {
  std::ifstream input(path);
  require(input.good(),"cannot open execution-audit replay");
  std::string line;
  std::size_t count=0;
  FinalFailureRecovery f;
  while (std::getline(input,line)) {
    Fields fields;
    std::istringstream tokens(line);std::string token;
    while(tokens>>token) {
      auto eq=token.find('=');
      if(eq!=std::string::npos)fields.emplace(token.substr(0,eq),token.substr(eq+1));
    }
    require(fields["has_violation"]=="1","not a real negative audit");
    FinalFailureRecovery::Failure ignored;
    require(f.consume(fields,1,0.,&ignored)=="not_candidate_identity","stopped execution misrouted");
    ++count;
  }
  require(count>0,"empty retired-execution test");
  return count;
}
int main(int argc,char** argv) {
  try {
    testReceipts();testHeldProgress();
    if(argc==2)std::cout<<"retired_execution_negative_count="<<replayExecution(argv[1])<<" ";
    std::cout<<"PASS final-candidate identities, failure branches, held progress and stale execution"<<std::endl;
  } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
