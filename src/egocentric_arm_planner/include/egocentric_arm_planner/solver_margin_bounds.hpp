#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace egocentric_arm_planner {
inline const std::array<std::string,7>& solverMarginLinks() {
  static const std::array<std::string,7> names{{"link1","link2","link3","link4","wrist_link1","wrist_link2","wrist_link3"}};
  return names;
}

// Exact polyhedral representation of sum_j lever_ij * abs(u_kj) <= vl_i(q_bar).
// All links share a single set of seven absolute-value variables for each time knot.
inline void appendSolverMarginBounds(const Eigen::MatrixXd& lever, const Eigen::MatrixXd& caps,
    int velocity_first, int magnitude_first, int row_first,
    std::vector<Eigen::Triplet<double>>& entries, Eigen::VectorXd& upper, Eigen::VectorXd& lower_x) {
  if (lever.rows()!=7 || lever.cols()!=7 || caps.rows()!=7 || !lever.allFinite() || !caps.allFinite() ||
      (lever.array()<0.).any() || (caps.array()<0.).any())
    throw std::invalid_argument("invalid physical solver speed bounds");
  for(int k=0;k<caps.cols();++k) {
    const int first = row_first+21*k;
    for(int j=0;j<7;++j) {
      int z=magnitude_first+7*k+j,u=velocity_first+7*k+j;
      lower_x[z]=0.;
      entries.emplace_back(first+2*j,u,1.);
      entries.emplace_back(first+2*j,z,-1.);
      entries.emplace_back(first+2*j+1,u,-1.);
      entries.emplace_back(first+2*j+1,z,-1.);
      upper[first+2*j]=upper[first+2*j+1]=0.;
      for(int l=0;l<7;++l) if(lever(l,j)>0.) entries.emplace_back(first+14+l,z,lever(l,j));
    }
    for(int l=0;l<7;++l) upper[first+14+l]=caps(l,k);
  }
}
}  // namespace egocentric_arm_planner
