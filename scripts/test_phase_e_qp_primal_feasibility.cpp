#include <egocentric_arm_planner/qp_primal_feasibility.hpp>

#include <cassert>
#include <limits>

using egocentric_arm_planner::qpPrimalFeasible;

int main() {
  Eigen::SparseMatrix<double> equality(1, 2), constraints(1, 2);
  equality.insert(0, 0) = 1.;
  equality.insert(0, 1) = 1.;
  constraints.insert(0, 1) = 1.;
  const Eigen::VectorXd target = Eigen::VectorXd::Constant(1, .5);
  const Eigen::VectorXd lower = Eigen::VectorXd::Constant(1, .2);
  const Eigen::VectorXd upper = Eigen::VectorXd::Constant(1, .4);
  const Eigen::Vector2d box_lower(.0, .0), box_upper(.2, .4);
  constexpr double tolerance = 1e-5;
  const auto candidate = [&](double first, double second) {
    return qpPrimalFeasible(equality, target, constraints, lower, upper,
                            box_lower, box_upper, Eigen::Vector2d(first, second), tolerance);
  };
  assert(candidate(.15, .35));
  assert(!candidate(.21, .29));
  assert(!candidate(.10, .35));
  assert(!candidate(.05, .45));
  assert(!candidate(.15, std::numeric_limits<double>::quiet_NaN()));
  assert(candidate(.15, .350001));
}
