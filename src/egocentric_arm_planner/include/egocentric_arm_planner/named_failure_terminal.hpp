#pragma once
#include <cstdlib>
#include <string>
namespace egocentric_arm_planner {
inline bool namedFailureTerminalEnabled() {
  const char* value=std::getenv("CARE_NAMED_FAILURE_TERMINAL");
  return value && std::string(value)=="true";
}
inline std::string namedFailureTerminal(const std::string& cause) {
  if(cause=="replan_exhausted")return "task_terminal_replan_exhausted";
  if(cause=="normal_executable_limit_model_error")return "task_terminal_executable_model_error";
  return {};
}
inline bool isNamedFailureTerminal(const std::string& reason) {
  return reason=="task_terminal_replan_exhausted" || reason=="task_terminal_executable_model_error";
}
}
