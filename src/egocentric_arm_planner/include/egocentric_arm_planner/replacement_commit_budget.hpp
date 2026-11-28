#pragma once

#include "egocentric_arm_planner/replacement_contract_state.hpp"
#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string>

namespace egocentric_arm_planner {

// Scheduling only. Authority to execute stays with the original authenticated
// trajectory and final audit publishers. All methods run under the node mutex.
class ReplacementCommitBudget {
 public:
  using Stamp = ReplacementLeaseIdentity::Stamp;
  using Points = std::set<std::array<long long,3>>;
  static constexpr int base_limit = 5;
  struct Raw {
    ReplacementLeaseIdentity lease;
    std::string token;
    Stamp plan = 0, raw = 0;
  };
  struct Debit {
    Raw source;
    Stamp audit = 0, execution = 0;
    int before = 0, after = 0, remaining = 0;
    explicit operator bool() const { return source.raw!=0; }
  };
  struct Evidence { bool eligible=false, credited=false; std::string reason; };
  struct Account {
    std::set<Stamp> committed, viewpoints;
    bool bonus=false, evidence_seen=false;
    Stamp exhaustion_epoch=0, last_signed=0;
    Points blockers_at_exhaustion;
    double invalid_retry_after=0.;
    int remaining() const { return base_limit+int(bonus)-static_cast<int>(committed.size()+viewpoints.size()); }
  };

  int remaining(const std::string& lineage) const {
    const auto it=accounts_.find(lineage);
    return it==accounts_.end() ? base_limit : it->second.remaining();
  }
  bool beginViewpoint(const std::string& lineage,Stamp id) {
    if (!id || lineage.empty() || !hasGrantCapacity(lineage)) return false;
    return accounts_[lineage].viewpoints.insert(id).second;
  }
  bool cooling(const std::string& lineage,double now) const {
    const auto it=accounts_.find(lineage);
    return it!=accounts_.end() && now<it->second.invalid_retry_after;
  }
  void invalid(const std::string& lineage,double now) { accounts_[lineage].invalid_retry_after=now+.5; }
  bool hasGrantCapacity(const std::string& lineage) const {
    // Several published proposals can still receive a signed successor.
    // Reserve capacity for each outstanding request without debiting it.
    std::set<Stamp> waiting;
    for (const auto& r : raw_) if (r.second.lease.lineage==lineage) waiting.insert(r.second.lease.id);
    return remaining(lineage)>static_cast<int>(waiting.size());
  }
  Stamp lastSigned(const std::string& lineage) const {
    const auto it=accounts_.find(lineage);
    return it==accounts_.end() ? 0 : it->second.last_signed;
  }
  bool applied(const ReplacementLeaseIdentity& lease,const std::string& token,Stamp plan_floor) {
    if (lease.owner || !lease.id || !lease.query || lease.lineage.empty() ||
        lease.old_token==token || token.find("care_obs_v1_")!=0) return false;
    current_=Raw{lease,token,plan_floor,0};
    return true;
  }
  void tokenChanged(const std::string& token,Stamp epoch) {
    if (current_.lease.epoch!=epoch || current_.token!=token) current_=Raw();
  }
  bool published(Stamp plan,Stamp raw,Stamp epoch,const std::string& plan_token,
                 const std::string& wire_token,const std::string& live_token,
                 const std::string& lineage) {
    if (!current_.lease.id || !raw || plan<=current_.plan || current_.lease.epoch!=epoch ||
        plan_token!=current_.token || wire_token!=plan_token || live_token!=plan_token ||
        lineage!=current_.lease.lineage || accounts_[lineage].committed.count(current_.lease.id))
      return false;
    return raw_.emplace(raw,Raw{current_.lease,current_.token,plan,raw}).second;
  }
  void rejected(Stamp raw) { raw_.erase(raw); }
  // A bounded local chain keeps its original physical observation token.
  // Only its first owned proposal can open a debit. The same two wire
  // receipts and per-request ledger as every replacement complete the debit.
  bool publishedChainFirst(const ReplacementLeaseIdentity& lease,Stamp plan,Stamp raw) {
    if (lease.owner || !lease.id || !lease.query || !plan || !raw || lease.lineage.empty() ||
        lease.old_token.find("care_obs_v1_")!=0 || remaining(lease.lineage)<=0 ||
        accounts_[lease.lineage].committed.count(lease.id)) return false;
    return raw_.emplace(raw,Raw{lease,lease.old_token,plan,raw}).second;
  }
  Debit certified(Stamp raw,Stamp audit,Stamp execution) {
    if (!raw || !audit || !execution || !raw_.count(raw)) return {};
    const auto inserted=signed_.emplace(execution,std::make_pair(raw,audit));
    if (!inserted.second && inserted.first->second!=std::make_pair(raw,audit)) return {};
    return join(execution);
  }
  Debit executedMessage(Stamp execution) {
    if (!execution) return {};
    // Only genuinely unpaired actual wire stamps are retained here. Outstanding
    // signed receipts are separately kept until they arrive in either order.
    if (actual_.size()>=256) actual_.erase(actual_.begin());
    actual_.insert(execution);
    return join(execution);
  }
  void noteExhaustion(const std::string& lineage,Stamp epoch,const Points& points) {
    auto& a=accounts_[lineage];
    if (a.remaining()==0 && !a.exhaustion_epoch && epoch) {
      a.exhaustion_epoch=epoch; a.blockers_at_exhaustion=points;
    }
  }
  Evidence newEvidence(const std::string& lineage,Stamp epoch,const Points& now,bool enable) {
    auto it=accounts_.find(lineage);
    if (it==accounts_.end() || !it->second.exhaustion_epoch) return {};
    auto& a=it->second;
    if (a.evidence_seen || a.bonus || !epoch) return {};
    const auto& old=a.blockers_at_exhaustion;
    const bool shrunk=!now.empty() && now.size()<old.size() &&
        std::includes(old.begin(),old.end(),now.begin(),now.end());
    if (epoch==a.exhaustion_epoch && !shrunk) return {};
    a.evidence_seen=true; a.bonus=enable;
    return {true,enable,epoch!=a.exhaustion_epoch ? "mode_epoch_changed" : "blocking_set_strict_subset"};
  }

 private:
  Debit join(Stamp exec) {
    const auto receipt=signed_.find(exec);
    if (!actual_.count(exec) || receipt==signed_.end()) return {};
    const auto raw=raw_.find(receipt->second.first);
    if (raw==raw_.end()) { signed_.erase(receipt);actual_.erase(exec);return {}; }
    const auto source=raw->second;
    auto& a=accounts_[source.lease.lineage];
    if (a.remaining()<=0 || !a.committed.insert(source.lease.id).second) return {};
    a.last_signed=exec;
    const int after=static_cast<int>(a.committed.size());
    Debit debit{source,receipt->second.second,exec,after-1,after,a.remaining()};
    // More than one raw and more than one signed header may have come from
    // this request. All consume the same single slot.
    for (auto r=raw_.begin();r!=raw_.end();) {
      if (r->second.lease.id==source.lease.id) r=raw_.erase(r); else ++r;
    }
    for (auto s=signed_.begin();s!=signed_.end();) {
      if (!raw_.count(s->second.first)) s=signed_.erase(s); else ++s;
    }
    actual_.erase(exec);
    return debit;
  }

  Raw current_;
  std::map<std::string,Account> accounts_;
  std::map<Stamp,Raw> raw_;
  std::map<Stamp,std::pair<Stamp,Stamp>> signed_;
  std::set<Stamp> actual_;
};

// A blocked continuation can retry only after a newly accepted reference,
// a changed goal/mode/observing target, or new evidence for the blocker.
struct ReplacementContinuationWake {
  struct Snapshot {
    unsigned long long goal=0, epoch=0, reference=0;
    std::string lineage, token;
    ReplacementCommitBudget::Points points;
    long long seen_fraction=-1;
    bool matches(const Snapshot& other) const {
      return goal==other.goal && epoch==other.epoch && reference==other.reference &&
          lineage==other.lineage && token==other.token && points==other.points &&
          seen_fraction==other.seen_fraction;
    }
  };
  bool waiting=false;
  Snapshot previous;
  void arm(const Snapshot& current) { waiting=true;previous=current; }
  bool consume(const Snapshot& current) {
    if (!waiting) return false;
    const bool changed_context=current.goal!=previous.goal || current.epoch!=previous.epoch ||
        current.lineage!=previous.lineage || current.token!=previous.token || current.points!=previous.points;
    const bool fresh_evidence=current.reference>previous.reference || current.seen_fraction>previous.seen_fraction;
    if (!changed_context && !fresh_evidence) return false;
    waiting=false;return true;
  }
};

} // namespace egocentric_arm_planner
