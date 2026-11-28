#pragma once

#include <map>
#include <string>

namespace egocentric_arm_planner {

struct ReplacementLeaseIdentity {
  using Stamp = unsigned long long;
  Stamp id = 0, epoch = 0, query = 0;
  std::string old_token, lineage;
  bool owner = false;

  bool matches(Stamp request, Stamp mode, Stamp stamp, const std::string& token) const {
    return !owner && id && request == id && epoch == mode && query && query == stamp &&
        !old_token.empty() && token == old_token;
  }
};

struct ReplacementContractState {
  struct Failures { unsigned count = 0; double retry_after = 0.; };
  std::map<std::string, Failures> failures;
  unsigned task_count = 0;
  std::string terminal;

  unsigned fail(const std::string& lineage, double steady) {
    auto& f = failures[lineage];
    f.retry_after = steady + .5;
    ++f.count;
    if (++task_count > 3) terminal = "task_terminal_software_fault";
    return f.count;
  }
  bool cooling(const std::string& lineage, double steady) const {
    const auto it = failures.find(lineage);
    return it != failures.end() && steady < it->second.retry_after;
  }
};

} // namespace egocentric_arm_planner
