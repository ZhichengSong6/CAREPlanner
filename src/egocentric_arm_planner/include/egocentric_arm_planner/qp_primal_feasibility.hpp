#pragma once

#include <Eigen/SparseCore>

#include <cmath>

namespace egocentric_arm_planner {

// An iteration-cap candidate must satisfy the original QP rows and boxes.
// This check is only an admission to the ordinary nonlinear and final audits.
inline bool qpPrimalFeasible(const Eigen::SparseMatrix<double>& equality,
                            const Eigen::VectorXd& target,
                            const Eigen::SparseMatrix<double>& constraints,
                            const Eigen::VectorXd& lower,
                            const Eigen::VectorXd& upper,
                            const Eigen::VectorXd& box_lower,
                            const Eigen::VectorXd& box_upper,
                            const Eigen::VectorXd& x, double tolerance) {
  if (!std::isfinite(tolerance) || tolerance < 0. || !x.allFinite()) return false;
  if (!(x.array() >= box_lower.array() - tolerance).all() ||
      !(x.array() <= box_upper.array() + tolerance).all()) return false;
  const Eigen::VectorXd equality_error = equality * x - target;
  if (!equality_error.allFinite() ||
      !(equality_error.array().abs() <= tolerance).all()) return false;
  const Eigen::VectorXd row_values = constraints * x;
  return row_values.allFinite() &&
      (row_values.array() >= lower.array() - tolerance).all() &&
      (row_values.array() <= upper.array() + tolerance).all();
}

}  // namespace egocentric_arm_planner
