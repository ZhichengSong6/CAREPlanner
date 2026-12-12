// Round 37 P2 Offline Verification & Latency Benchmark Kernel.
// Exact production PIQP sparse solver, Pinocchio FK/Jacobians,
// VbcPrimitiveModel (21 primitives from Arm_with_self_filter_collision.urdf),
// executableTaskTargets (CARE_PREFIX_TASK_OBJECTIVE), repairExecutableSamples,
// and normalExecutableCurve (CARE_ROLLING_TASK_OBSERVATION).
// No ROS initialization, no publishers, read-only against frozen AVX_final headers.

#include <care_confidence_map/vbc_primitive_model.hpp>
#include "egocentric_arm_planner/normal_executable_curve.hpp"
#include "egocentric_arm_planner/repair_executable_view.hpp"

#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/joint-configuration.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <piqp/piqp.hpp>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/Sparse>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct KernelState {
  pinocchio::Model model;
  pinocchio::Data data;
  care_confidence_map::VbcPrimitiveModel primitives;
  std::vector<int> q_indices;
  std::vector<int> v_indices;
  std::vector<pinocchio::FrameIndex> frame_ids;
  pinocchio::FrameIndex base_id = 0;
  pinocchio::FrameIndex ee_id = 0;
  bool ready = false;
  std::string last_error;
};

KernelState g_state;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool ee_pose(const Eigen::VectorXd& q, Eigen::Isometry3d* pose) {
  pinocchio::Data scratch(g_state.model);
  Eigen::VectorXd full = pinocchio::neutral(g_state.model);
  for (int j = 0; j < 7; ++j) full[g_state.q_indices[j]] = q[j];
  pinocchio::framesForwardKinematics(g_state.model, scratch, full);
  const auto rel = scratch.oMf[g_state.base_id].inverse() * scratch.oMf[g_state.ee_id];
  pose->matrix() = rel.toHomogeneousMatrix();
  return pose->matrix().allFinite();
}

bool task_pose_residual(
    const Eigen::VectorXd& q, const Eigen::Isometry3d& goal,
    Eigen::Matrix<double, 6, 1>* error) {
  Eigen::Isometry3d pose;
  if (!ee_pose(q, &pose)) return false;
  error->head<3>() = (pose.translation() - goal.translation()) / 0.1;
  const Eigen::AngleAxisd rotation(goal.linear().transpose() * pose.linear());
  error->tail<3>() = rotation.axis() * rotation.angle();
  return error->allFinite();
}

void eval_knot_primitives(
    const Eigen::VectorXd& q,
    std::vector<care_confidence_map::VbcPrimitive>* world,
    std::vector<Eigen::Matrix<double, 6, 7>>* jacobians,
    std::vector<Eigen::Vector3d>* origins,
    bool need_jacobian) {
  const auto& local = g_state.primitives.primitives();
  const std::size_t np = local.size();
  world->resize(np);
  Eigen::VectorXd full = pinocchio::neutral(g_state.model);
  for (int j = 0; j < 7; ++j) full[g_state.q_indices[j]] = q[j];
  if (need_jacobian) {
    pinocchio::computeJointJacobians(g_state.model, g_state.data, full);
  } else {
    pinocchio::forwardKinematics(g_state.model, g_state.data, full);
  }
  pinocchio::updateFramePlacements(g_state.model, g_state.data);
  const auto base_inv = g_state.data.oMf[g_state.base_id].inverse();
  if (need_jacobian) {
    jacobians->resize(np);
    origins->resize(np);
  }
  for (std::size_t i = 0; i < np; ++i) {
    const auto pose = base_inv * g_state.data.oMf[g_state.frame_ids[i]];
    (*world)[i] = local[i];
    (*world)[i].center = pose.translation() + pose.rotation() * local[i].center;
    (*world)[i].rotation = pose.rotation() * local[i].rotation;
    if (need_jacobian) {
      (*origins)[i] = pose.translation();
      Eigen::Matrix<double, 6, Eigen::Dynamic> J(6, g_state.model.nv);
      J.setZero();
      pinocchio::getFrameJacobian(
          g_state.model, g_state.data, g_state.frame_ids[i],
          pinocchio::LOCAL_WORLD_ALIGNED, J);
      for (int j = 0; j < 7; ++j) {
        (*jacobians)[i].col(j).head<3>() =
            base_inv.rotation() * J.col(g_state.v_indices[j]).head<3>();
        (*jacobians)[i].col(j).tail<3>() =
            base_inv.rotation() * J.col(g_state.v_indices[j]).tail<3>();
      }
    }
  }
}

void primitive_grad(
    const care_confidence_map::VbcPrimitive& prim,
    const Eigen::Matrix<double, 6, 7>& J,
    const Eigen::Vector3d& origin,
    const Eigen::Vector3d& point,
    Eigen::Matrix<double, 7, 1>* grad_out) {
  constexpr double h = 1e-6;
  Eigen::Vector3d normal;
  for (int axis = 0; axis < 3; ++axis) {
    Eigen::Vector3d plus = point, minus = point;
    plus[axis] += h;
    minus[axis] -= h;
    normal[axis] = (prim.signedDistance(plus) - prim.signedDistance(minus)) / (2.0 * h);
  }
  for (int j = 0; j < 7; ++j) {
    const Eigen::Vector3d vel =
        J.col(j).head<3>() + J.col(j).tail<3>().cross(point - origin);
    (*grad_out)[j] = -normal.dot(vel);
  }
}

}  // namespace

extern "C" {

const char* p2_last_error() { return g_state.last_error.c_str(); }

int p2_init(const char* fk_urdf, const char* prim_urdf) {
  try {
    g_state.ready = false;
    g_state.q_indices.clear();
    g_state.v_indices.clear();
    g_state.frame_ids.clear();
    pinocchio::urdf::buildModel(fk_urdf, g_state.model);
    g_state.data = pinocchio::Data(g_state.model);
    if (!g_state.model.existFrame("base_link") || !g_state.model.existFrame("EE_link")) {
      g_state.last_error = "Missing base_link or EE_link";
      return -1;
    }
    g_state.base_id = g_state.model.getFrameId("base_link");
    g_state.ee_id = g_state.model.getFrameId("EE_link");
    const std::vector<std::string> joints = {
        "joint1", "joint2", "joint3", "joint4",
        "wrist_joint1", "wrist_joint2", "wrist_joint3"};
    for (const auto& name : joints) {
      if (!g_state.model.existJointName(name)) {
        g_state.last_error = "Missing joint: " + name;
        return -1;
      }
      const auto id = g_state.model.getJointId(name);
      g_state.q_indices.push_back(g_state.model.idx_qs[id]);
      g_state.v_indices.push_back(g_state.model.idx_vs[id]);
    }
    std::string err;
    if (!g_state.primitives.load(prim_urdf, {"base_link", "link1"}, &err)) {
      g_state.last_error = err;
      return -1;
    }
    for (const auto& body : g_state.primitives.primitives()) {
      if (!g_state.model.existFrame(body.link_name)) {
        g_state.last_error = "Missing link frame: " + body.link_name;
        return -1;
      }
      g_state.frame_ids.push_back(g_state.model.getFrameId(body.link_name));
    }
    g_state.ready = true;
    return static_cast<int>(g_state.primitives.primitives().size());
  } catch (const std::exception& e) {
    g_state.last_error = e.what();
    return -1;
  }
}

int p2_eval_min_occ_vol(
    const double* q_flat,
    int n_knots,
    const double* occ_xyz,
    int n_occ,
    double voxel_radius_m,
    double* out_min_vol_m,
    int* out_worst_knot,
    int* out_worst_occ_idx,
    int* out_worst_prim_idx,
    double* out_elapsed_ms) {
  if (!g_state.ready) return -1;
  const auto t0 = Clock::now();
  std::vector<care_confidence_map::VbcPrimitive> world;
  std::vector<Eigen::Matrix<double, 6, 7>> jacs;
  std::vector<Eigen::Vector3d> origs;
  double best = std::numeric_limits<double>::infinity();
  int bk = -1, bi = -1, bp = -1;
  for (int k = 0; k < n_knots; ++k) {
    Eigen::Map<const Eigen::VectorXd> qk(q_flat + 7 * k, 7);
    eval_knot_primitives(qk, &world, &jacs, &origs, false);
    const std::size_t np = world.size();
    for (int i = 0; i < n_occ; ++i) {
      const double px = occ_xyz[3 * i];
      const double py = occ_xyz[3 * i + 1];
      const double pz = occ_xyz[3 * i + 2];
      for (std::size_t b = 0; b < np; ++b) {
        const double d = world[b].signedDistanceXYZ(px, py, pz) - voxel_radius_m;
        if (d < best) {
          best = d;
          bk = k;
          bi = i;
          bp = static_cast<int>(b);
        }
      }
    }
  }
  *out_min_vol_m = best;
  if (out_worst_knot) *out_worst_knot = bk;
  if (out_worst_occ_idx) *out_worst_occ_idx = bi;
  if (out_worst_prim_idx) *out_worst_prim_idx = bp;
  if (out_elapsed_ms) *out_elapsed_ms = ms_since(t0);
  return 0;
}

int p2_normal_executable_curve(
    const double* q_flat,
    const double* u_flat,
    int K,
    double dt,
    const double* v0,
    double* out_q_flat,
    int max_out_knots) {
  try {
    Eigen::MatrixXd q(7, K + 1), u(7, K);
    for (int k = 0; k <= K; ++k)
      for (int j = 0; j < 7; ++j) q(j, k) = q_flat[7 * k + j];
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < 7; ++j) u(j, k) = u_flat[7 * k + j];
    Eigen::VectorXd adv_v(7);
    for (int j = 0; j < 7; ++j) adv_v[j] = v0[j];
    egocentric_arm_planner::RepairExecutableSettings settings;
    settings.prefixes = {0.25};
    settings.acceleration = (Eigen::VectorXd(7) << 3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0).finished();
    settings.brake_dt = 0.05;
    settings.max_brake_steps = 20;
    settings.initial_velocity = adv_v;
    std::vector<egocentric_arm_planner::NormalCurveKnot> knots;
    std::string err;
    if (!egocentric_arm_planner::normalExecutableCurve(
            q, u, dt, settings, adv_v, q.col(0), adv_v, &knots, &err)) {
      g_state.last_error = err;
      return -1;
    }
    const int n_out = std::min(max_out_knots, static_cast<int>(knots.size()));
    for (int k = 0; k < n_out; ++k)
      for (int j = 0; j < 7; ++j) out_q_flat[7 * k + j] = knots[k].q[j];
    return n_out;
  } catch (const std::exception& e) {
    g_state.last_error = e.what();
    return -1;
  }
}

// Solve ONE exact LocalSparseSCPPlanner NORMAL-mode sparse PIQP subproblem
// including CARE_PREFIX_TASK_OBJECTIVE (ee_goal_pose7 = [x,y,z,qx,qy,qz,qw]).
int p2_solve_scp_step(
    const double* q_bar_flat,     // (K+1)*7
    const double* u_bar_flat,     // K*7
    const double* q_ref_flat,     // (K+1)*7
    const double* v0,             // 7
    const double* ee_goal_pose7,  // 7: [x,y,z,qx,qy,qz,qw], or nullptr if disabled
    int K,
    double dt,
    double trust_radius,
    int n_gcdf,
    const int* gcdf_k,
    const double* gcdf_d,
    const double* gcdf_g_flat,
    double gcdf_margin,
    int enable_metric_occ,
    const double* occ_xyz,
    int n_occ,
    double occ_voxel_radius_m,
    double occ_hard_margin_m,
    double occ_pad_m,
    int include_exec_brake_occ,
    double* out_q_flat,
    double* out_u_flat,
    double* out_step_inf,
    int* out_n_gcdf_rows,
    int* out_n_occ_rows,
    int* out_box_conflicts,
    double* out_lin_ms,
    double* out_piqp_ms) {
  if (!g_state.ready) return -1;
  try {
    const int dof = 7;
    Eigen::MatrixXd q_bar(dof, K + 1), u_bar(dof, K), q_ref(dof, K + 1);
    for (int k = 0; k <= K; ++k)
      for (int j = 0; j < dof; ++j) {
        q_bar(j, k) = q_bar_flat[k * dof + j];
        q_ref(j, k) = q_ref_flat[k * dof + j];
      }
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < dof; ++j) u_bar(j, k) = u_bar_flat[k * dof + j];
    Eigen::VectorXd prev_cmd(dof);
    for (int j = 0; j < dof; ++j) prev_cmd[j] = v0[j];

    const Eigen::VectorXd q_min = (Eigen::VectorXd(7) << -3.14, -2.30, -3.14, -2.65, -3.14, -3.14, -1.20).finished();
    const Eigen::VectorXd q_max = (Eigen::VectorXd(7) <<  3.14,  2.30,  3.14,  2.65,  3.14,  3.14,  1.20).finished();
    const Eigen::VectorXd v_lim = Eigen::VectorXd::Constant(7, 2.0);
    const Eigen::VectorXd a_lim = (Eigen::VectorXd(7) << 3.0, 3.0, 4.0, 4.0, 6.0, 6.0, 6.0).finished();
    const double q_pos_margin = 0.01;
    const double q_track_w = 0.1;
    const double term_q_track_w = 9.9;
    const double u_track_w = 0.01;
    const double u_smooth_w = 1.0;
    const double handoff_v_w = 1.0;

    auto qIndex = [&](int k, int j) { return (k - 1) * dof + j; };
    auto uIndex = [&](int k, int j) { return K * dof + k * dof + j; };

    // 1. Screen GCDF rows
    struct GcdfRow { int k; double d; Eigen::Matrix<double, 7, 1> g; };
    std::vector<GcdfRow> sel_gcdf;
    sel_gcdf.reserve(static_cast<std::size_t>(n_gcdf));
    for (int i = 0; i < n_gcdf; ++i) {
      const int k = gcdf_k[i];
      if (k < 1 || k > K) continue;
      Eigen::Matrix<double, 7, 1> g;
      for (int j = 0; j < dof; ++j) g[j] = gcdf_g_flat[i * dof + j];
      const double d = gcdf_d[i];
      if (!std::isfinite(d) || !g.allFinite()) continue;
      if (d - trust_radius * g.lpNorm<1>() >= gcdf_margin) continue;
      sel_gcdf.push_back({k, d, g});
    }

    // 2. Linearize exact metric OCCUPIED rows
    const auto lin_t0 = Clock::now();
    struct OccRow {
      int k;
      int exec_idx;
      double d_vol;
      Eigen::Matrix<double, 7, 1> g;
    };
    std::vector<OccRow> sel_occ;
    std::vector<egocentric_arm_planner::RepairExecutableSample> exec_samples;

    if (enable_metric_occ && n_occ > 0) {
      if (include_exec_brake_occ) {
        egocentric_arm_planner::RepairExecutableSettings settings;
        settings.prefixes = {0.25};
        settings.acceleration = a_lim;
        settings.brake_dt = 0.05;
        settings.max_brake_steps = 20;
        settings.initial_velocity = prev_cmd;
        std::string err;
        std::vector<egocentric_arm_planner::RepairExecutableSample> all_s;
        if (egocentric_arm_planner::repairExecutableSamples(q_bar, u_bar, dt, settings, &all_s, &err)) {
          for (const auto& s : all_s) {
            if (s.time_s > 1e-9 && s.brake) exec_samples.push_back(s);
          }
        }
      }

      std::vector<care_confidence_map::VbcPrimitive> world;
      std::vector<Eigen::Matrix<double, 6, 7>> jacs;
      std::vector<Eigen::Vector3d> origs;
      const double screen_band = occ_hard_margin_m + occ_pad_m + 0.002;
      const double coarse_cutoff = occ_voxel_radius_m + 0.16;

      auto process_pose = [&](const Eigen::VectorXd& qk, int k_raw, int exec_i) {
        eval_knot_primitives(qk, &world, &jacs, &origs, true);
        const std::size_t np = world.size();
        for (int i = 0; i < n_occ; ++i) {
          const Eigen::Vector3d pt(occ_xyz[3 * i], occ_xyz[3 * i + 1], occ_xyz[3 * i + 2]);
          double best_d = std::numeric_limits<double>::infinity();
          int best_b = -1;
          double second_d = std::numeric_limits<double>::infinity();
          int second_b = -1;
          for (std::size_t b = 0; b < np; ++b) {
            const double d = world[b].signedDistanceXYZ(pt.x(), pt.y(), pt.z());
            if (d < best_d) {
              second_d = best_d; second_b = best_b;
              best_d = d; best_b = static_cast<int>(b);
            } else if (d < second_d) {
              second_d = d; second_b = static_cast<int>(b);
            }
          }
          if (best_b < 0 || best_d > coarse_cutoff) continue;
          const int prims[2] = {best_b, (second_b >= 0 && (second_d - best_d) <= 0.008) ? second_b : -1};
          const double dists[2] = {best_d, second_d};
          for (int slot = 0; slot < 2; ++slot) {
            const int b = prims[slot];
            if (b < 0) continue;
            const double d_vol = dists[slot] - occ_voxel_radius_m;
            Eigen::Matrix<double, 7, 1> g;
            primitive_grad(world[b], jacs[b], origs[b], pt, &g);
            if (!g.allFinite()) continue;
            const double worst_lin = d_vol - trust_radius * g.lpNorm<1>();
            if (worst_lin >= screen_band) continue;
            sel_occ.push_back({k_raw, exec_i, d_vol, g});
          }
        }
      };

      for (int k = 1; k <= K; ++k) process_pose(q_bar.col(k), k, -1);
      for (std::size_t ei = 0; ei < exec_samples.size(); ++ei) {
        process_pose(exec_samples[ei].q, K + 1 + static_cast<int>(ei), static_cast<int>(ei));
      }
    }
    if (out_lin_ms) *out_lin_ms = ms_since(lin_t0);
    if (out_n_gcdf_rows) *out_n_gcdf_rows = static_cast<int>(sel_gcdf.size());
    if (out_n_occ_rows) *out_n_occ_rows = static_cast<int>(sel_occ.size());

    // 3. Assemble sparse PIQP matrices (exact match to local_sparse_scp_planner.cpp)
    const int n_q = K * dof;
    const int n_u = K * dof;
    const int n = n_q + n_u;
    const int n_eq = K * dof;
    const int n_acc = K * dof;
    const int n_gcdf_rows = static_cast<int>(sel_gcdf.size());
    const int n_occ_rows = static_cast<int>(sel_occ.size());
    const int n_ineq = n_acc + n_gcdf_rows + n_occ_rows;

    using Triplet = Eigen::Triplet<double>;
    std::vector<Triplet> p_t, a_t, g_t;
    p_t.reserve(n * 16);
    a_t.reserve(n_eq * 4);
    g_t.reserve(n_acc * 2 + (n_gcdf_rows + n_occ_rows) * 14);

    Eigen::VectorXd c = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(n_eq);
    Eigen::VectorXd h_l = Eigen::VectorXd::Constant(n_ineq, -PIQP_INF);
    Eigen::VectorXd h_u = Eigen::VectorXd::Constant(n_ineq, PIQP_INF);
    Eigen::VectorXd x_l = Eigen::VectorXd::Constant(n, -PIQP_INF);
    Eigen::VectorXd x_u = Eigen::VectorXd::Constant(n, PIQP_INF);

    auto addQuad = [&](int idx, double w, double target) {
      if (w <= 0.0) return;
      p_t.emplace_back(idx, idx, 2.0 * w);
      c[idx] += -2.0 * w * target;
    };

    for (int k = 1; k <= K; ++k) {
      const double w = q_track_w + (k == K ? term_q_track_w * K : 0.0);
      for (int j = 0; j < dof; ++j) {
        const int qi = qIndex(k, j);
        addQuad(qi, w, q_ref(j, k));
        const double lo = std::max(q_min[j] + q_pos_margin, q_bar(j, k) - trust_radius);
        const double hi = std::min(q_max[j] - q_pos_margin, q_bar(j, k) + trust_radius);
        if (lo > hi) {
          g_state.last_error = "trust_region_joint_limit_empty";
          return 1;
        }
        x_l[qi] = lo;
        x_u[qi] = hi;
      }
    }

    // Exact CARE_PREFIX_TASK_OBJECTIVE (local_sparse_scp_planner.cpp L6338-6375)
    if (ee_goal_pose7 != nullptr) {
      Eigen::Isometry3d goal = Eigen::Isometry3d::Identity();
      goal.translation() = Eigen::Vector3d(ee_goal_pose7[0], ee_goal_pose7[1], ee_goal_pose7[2]);
      Eigen::Quaterniond quat(ee_goal_pose7[6], ee_goal_pose7[3], ee_goal_pose7[4], ee_goal_pose7[5]);
      quat.normalize();
      goal.linear() = quat.toRotationMatrix();

      egocentric_arm_planner::RepairExecutableSettings psettings;
      psettings.prefixes = {0.1, 0.15, 0.25, 0.5};
      psettings.acceleration = a_lim;
      psettings.brake_dt = 0.05;
      psettings.max_brake_steps = 20;
      psettings.initial_velocity = prev_cmd;
      std::vector<egocentric_arm_planner::RepairExecutableSample> psamples;
      std::string perr;
      if (egocentric_arm_planner::repairExecutableSamples(q_bar, u_bar, dt, psettings, &psamples, &perr)) {
        const double mass = (q_track_w + term_q_track_w) * K;
        const double weight = mass / psettings.prefixes.size();
        for (double prefix : psettings.prefixes) {
          const auto it = std::find_if(psamples.rbegin(), psamples.rend(), [&](const egocentric_arm_planner::RepairExecutableSample& s) {
            return std::abs(s.prefix_s - std::min(prefix, K * dt)) < 1e-9;
          });
          if (it == psamples.rend()) continue;
          Eigen::Matrix<double, 6, 1> err6;
          if (!task_pose_residual(it->q, goal, &err6)) continue;
          Eigen::Matrix<double, 6, 7> jac;
          bool ok = true;
          for (int j = 0; j < dof; ++j) {
            Eigen::VectorXd plus = it->q, minus = it->q;
            plus[j] += 1e-5; minus[j] -= 1e-5;
            Eigen::Matrix<double, 6, 1> ep, em;
            if (!task_pose_residual(plus, goal, &ep) || !task_pose_residual(minus, goal, &em)) {
              ok = false; break;
            }
            jac.col(j) = (ep - em) / 2e-5;
          }
          if (!ok || !jac.allFinite()) continue;

          std::map<int, Eigen::Matrix<double, 6, 1>> cols;
          auto addCol = [&](int idx, const Eigen::Matrix<double, 6, 1>& col) {
            auto f = cols.find(idx);
            if (f == cols.end()) cols.emplace(idx, col);
            else f->second += col;
          };
          for (const auto& term : it->q_weights)
            if (term.first > 0)
              for (int j = 0; j < dof; ++j) addCol(qIndex(term.first, j), term.second * jac.col(j));
          for (const auto& term : it->u_weights)
            for (int j = 0; j < dof; ++j) addCol(uIndex(term.first, j), term.second[j] * jac.col(j));

          Eigen::Matrix<double, 6, 1> offset = err6;
          for (const auto& term : cols) {
            const int idx = term.first;
            const double nom = idx < n_q ? q_bar(idx % dof, idx / dof + 1)
                                         : u_bar((idx - n_q) % dof, (idx - n_q) / dof);
            offset -= term.second * nom;
          }
          for (const auto& a : cols) {
            c[a.first] += 2.0 * weight * a.second.dot(offset);
            for (const auto& bb : cols)
              p_t.emplace_back(a.first, bb.first, 2.0 * weight * a.second.dot(bb.second));
          }
        }
      }
    }

    std::set<int> exec_v_knots;
    for (const auto& s : exec_samples)
      for (const auto& term : s.u_weights)
        if (term.second.cwiseAbs().maxCoeff() > 1e-12) exec_v_knots.insert(term.first);

    for (int k = 0; k < K; ++k) {
      for (int j = 0; j < dof; ++j) {
        const int ui = uIndex(k, j);
        addQuad(ui, u_track_w, 0.0);
        x_l[ui] = -v_lim[j];
        x_u[ui] = v_lim[j];
        if (k == K - 1) x_l[ui] = x_u[ui] = 0.0;
        if (exec_v_knots.count(k)) {
          const double rad = a_lim[j] * 0.05;
          x_l[ui] = std::max(x_l[ui], u_bar(j, k) - rad);
          x_u[ui] = std::min(x_u[ui], u_bar(j, k) + rad);
        }
      }
    }

    const double bv_w = u_smooth_w + handoff_v_w;
    for (int j = 0; j < dof; ++j) {
      const int u0 = uIndex(0, j);
      p_t.emplace_back(u0, u0, 2.0 * bv_w);
      c[u0] += -2.0 * bv_w * prev_cmd[j];
    }
    for (int k = 1; k < K; ++k) {
      for (int j = 0; j < dof; ++j) {
        const int ua = uIndex(k - 1, j), ub = uIndex(k, j);
        p_t.emplace_back(ua, ua, 2.0 * u_smooth_w);
        p_t.emplace_back(ub, ub, 2.0 * u_smooth_w);
        p_t.emplace_back(ua, ub, -2.0 * u_smooth_w);
        p_t.emplace_back(ub, ua, -2.0 * u_smooth_w);
      }
    }
    for (int i = 0; i < n; ++i) p_t.emplace_back(i, i, 1e-8);

    // Nodal trapezoidal dynamics
    for (int k = 0; k < K; ++k) {
      for (int j = 0; j < dof; ++j) {
        const int row = k * dof + j;
        a_t.emplace_back(row, qIndex(k + 1, j), 1.0);
        a_t.emplace_back(row, uIndex(k, j), -0.5 * dt);
        if (k == 0) {
          b[row] = q_bar(j, 0) + 0.5 * dt * prev_cmd[j];
        } else {
          a_t.emplace_back(row, qIndex(k, j), -1.0);
          a_t.emplace_back(row, uIndex(k - 1, j), -0.5 * dt);
        }
      }
    }

    // Acceleration envelope
    for (int k = 0; k < K; ++k) {
      for (int j = 0; j < dof; ++j) {
        const int row = k * dof + j;
        const double du = a_lim[j] * dt;
        g_t.emplace_back(row, uIndex(k, j), 1.0);
        if (k == 0) {
          h_l[row] = prev_cmd[j] - du;
          h_u[row] = prev_cmd[j] + du;
        } else {
          g_t.emplace_back(row, uIndex(k - 1, j), -1.0);
          h_l[row] = -du;
          h_u[row] = du;
        }
      }
    }

    // Linearized GCDF rows
    for (int r = 0; r < n_gcdf_rows; ++r) {
      const auto& row_d = sel_gcdf[r];
      const int row = n_acc + r;
      for (int j = 0; j < dof; ++j) g_t.emplace_back(row, qIndex(row_d.k, j), row_d.g[j]);
      h_l[row] = gcdf_margin - row_d.d + row_d.g.dot(q_bar.col(row_d.k));
    }

    // Linearized exact metric OCCUPIED rows
    for (int r = 0; r < n_occ_rows; ++r) {
      const auto& row_d = sel_occ[r];
      const int row = n_acc + n_gcdf_rows + r;
      double rhs = (occ_hard_margin_m + occ_pad_m) - row_d.d_vol;
      if (row_d.exec_idx < 0) {
        for (int j = 0; j < dof; ++j) g_t.emplace_back(row, qIndex(row_d.k, j), row_d.g[j]);
        rhs += row_d.g.dot(q_bar.col(row_d.k));
      } else {
        const auto& s = exec_samples[row_d.exec_idx];
        for (const auto& term : s.q_weights) {
          if (term.first > 0) {
            for (int j = 0; j < dof; ++j)
              g_t.emplace_back(row, qIndex(term.first, j), term.second * row_d.g[j]);
            rhs += term.second * row_d.g.dot(q_bar.col(term.first));
          }
        }
        for (const auto& term : s.u_weights) {
          for (int j = 0; j < dof; ++j)
            g_t.emplace_back(row, uIndex(term.first, j), term.second[j] * row_d.g[j]);
          rhs += (term.second.array() * row_d.g.array() * u_bar.col(term.first).array()).sum();
        }
      }
      h_l[row] = rhs;
    }

    Eigen::SparseMatrix<double> P(n, n), A(n_eq, n), G(n_ineq, n);
    P.setFromTriplets(p_t.begin(), p_t.end());
    A.setFromTriplets(a_t.begin(), a_t.end());
    G.setFromTriplets(g_t.begin(), g_t.end());
    P.makeCompressed();
    A.makeCompressed();
    G.makeCompressed();

    int box_conflicts = 0;
    for (int r = n_acc; r < n_ineq; ++r) {
      double upper = 0.0;
      for (int col = 0; col < G.outerSize(); ++col) {
        for (Eigen::SparseMatrix<double>::InnerIterator it(G, col); it; ++it) {
          if (it.row() == r) upper += (it.value() >= 0.0 ? it.value() * x_u[col] : it.value() * x_l[col]);
        }
      }
      if (h_l[r] - upper > 1e-8) ++box_conflicts;
    }
    if (out_box_conflicts) *out_box_conflicts = box_conflicts;

    const auto qp_t0 = Clock::now();
    piqp::SparseSolver<double> solver;
    solver.settings().max_iter = 300;
    solver.settings().eps_abs = 1e-5;
    solver.settings().eps_rel = 1e-5;
    solver.settings().verbose = false;
    solver.settings().kkt_solver = piqp::KKTSolver::sparse_ldlt;
    solver.setup(P, c, A, b, G, h_l, h_u, x_l, x_u);
    const auto status = solver.solve();
    if (out_piqp_ms) *out_piqp_ms = ms_since(qp_t0);

    if (status != piqp::PIQP_SOLVED) {
      g_state.last_error = piqp::status_to_string(status);
      return 1;
    }
    const auto& x = solver.result().x;
    Eigen::MatrixXd q_sol(dof, K + 1), u_sol(dof, K);
    q_sol.col(0) = q_bar.col(0);
    for (int k = 1; k <= K; ++k)
      for (int j = 0; j < dof; ++j) q_sol(j, k) = x[qIndex(k, j)];
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < dof; ++j) u_sol(j, k) = x[uIndex(k, j)];
    for (int k = 0; k <= K; ++k)
      for (int j = 0; j < dof; ++j) out_q_flat[k * dof + j] = q_sol(j, k);
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < dof; ++j) out_u_flat[k * dof + j] = u_sol(j, k);
    if (out_step_inf) *out_step_inf = (q_sol - q_bar).cwiseAbs().maxCoeff();
    return 0;
  } catch (const std::exception& e) {
    g_state.last_error = e.what();
    return -1;
  }
}

}  // extern "C"
