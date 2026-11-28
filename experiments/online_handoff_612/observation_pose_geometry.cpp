// Offline D3 search: evaluate the deployed VBC signed-distance primitive against
// every forbidden grid center within the requested clearance, for each pose.
#include <care_confidence_map/primitive_geometry.hpp>
#include <algorithm>
#include <cmath>

extern "C" void evaluate_pose_centers(int samples, int count, const double* transforms,
    const double* shapes, const unsigned char* grid, const int* dims, const double* origin,
    double resolution, double margin, double cap, double* result) {
  using care_confidence_map::PrimitiveKind;
  using care_confidence_map::VbcPrimitive;
  for (int n = 0; n < samples; ++n) {
    double* row = result + 7 * n;
    row[0] = row[1] = cap; // UNKNOWN and occupied minima, capped above the requested band.
    row[2] = row[3] = 0.; // counts are primitive/center pairs.
    row[4] = row[5] = -1.; // worst UNKNOWN witnesses.
    row[6] = 0.; // conservative out-of-grid extent, separate from signed-distance tests.
    for (int j = 0; j < count; ++j) {
      const double* a = shapes + 4 * j;
      const double* pose = transforms + 16 * (n * count + j);
      VbcPrimitive primitive;
      primitive.kind = static_cast<PrimitiveKind>(static_cast<int>(a[0]));
      primitive.half_size = Eigen::Vector3d(a[1], a[2], a[3]);
      primitive.radius = a[1];
      primitive.half_length = a[2];
      for (int axis = 0; axis < 3; ++axis) {
        primitive.center[axis] = pose[4 * axis + 3];
        for (int k = 0; k < 3; ++k) primitive.rotation(axis, k) = pose[4 * axis + k];
      }
      const auto half = primitive.aabbHalfExtent(cap);
      Eigen::Vector3i lo, hi;
      for (int axis = 0; axis < 3; ++axis) {
        double c = (primitive.center[axis] - origin[axis]) / resolution;
        lo[axis] = std::max(0, static_cast<int>(std::ceil(c - half[axis] / resolution - 1e-9)));
        hi[axis] = std::min(dims[axis] - 1, static_cast<int>(std::floor(c + half[axis] / resolution + 1e-9)));
        if (c - (half[axis] - cap + margin) / resolution < -0.5 ||
            c + (half[axis] - cap + margin) / resolution > dims[axis] - 0.5) row[6] = 1.;
      }
      for (int x = lo[0]; x <= hi[0]; ++x) for (int y = lo[1]; y <= hi[1]; ++y)
        for (int z = lo[2]; z <= hi[2]; ++z) {
          int id = (x * dims[1] + y) * dims[2] + z;
          int kind = grid[id]; // 0 free, 1 UNKNOWN, 2 occupied.
          if (!kind) continue;
          const double d = primitive.signedDistanceXYZ(origin[0] + x * resolution,
              origin[1] + y * resolution, origin[2] + z * resolution);
          if (d < row[kind - 1]) {
            row[kind - 1] = d;
            if (kind == 1) { row[4] = id; row[5] = j; }
          }
          if (d <= margin) row[kind + 1] += 1.;
        }
    }
  }
}
