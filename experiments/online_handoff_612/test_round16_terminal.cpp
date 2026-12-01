#include <egocentric_arm_planner/named_failure_terminal.hpp>
#include <cassert>
using namespace egocentric_arm_planner;
int main() {
  unsetenv("CARE_NAMED_FAILURE_TERMINAL");assert(!namedFailureTerminalEnabled());
  setenv("CARE_NAMED_FAILURE_TERMINAL","false",1);assert(!namedFailureTerminalEnabled());
  setenv("CARE_NAMED_FAILURE_TERMINAL","true",1);assert(namedFailureTerminalEnabled());
  assert(namedFailureTerminal("replan_exhausted")=="task_terminal_replan_exhausted");
  assert(namedFailureTerminal("normal_executable_limit_model_error")=="task_terminal_executable_model_error");
  assert(namedFailureTerminal("qp_failed").empty());
  assert(isNamedFailureTerminal(namedFailureTerminal("replan_exhausted")));
}
