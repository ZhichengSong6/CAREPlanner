// Read-only Round33 replay geometry. The archived physical joint states supply FK.
#include <care_confidence_map/vbc_primitive_model.hpp>
#include <hpp/fcl/distance.h>
#include <hpp/fcl/shape/geometric_shapes.h>
#include <Eigen/Core>
#include <cmath>
#include <memory>
#include <stdexcept>

using namespace care_confidence_map;
namespace {
TrajectoryRiskEvaluator fk;
VbcPrimitiveModel model;
std::vector<std::unique_ptr<hpp::fcl::ShapeBase>> solids;
std::string error;
}
extern "C" const char* clearance33_error() { return error.c_str(); }
extern "C" const char* clearance33_link(int i) { return model.primitives().at(i).link_name.c_str(); }
extern "C" int clearance33_init(const char* urdf) {
  try {
    if (!fk.initializeKinematics(urdf, "base_link", &error) ||
        !model.load(urdf, {"base_link"}, &error)) return -1;
    solids.clear();
    for (const auto& shape : model.primitives()) {
      switch (static_cast<int>(shape.kind)) {
        case 0: solids.emplace_back(new hpp::fcl::Box(2 * shape.half_size)); break;
        case 1: solids.emplace_back(new hpp::fcl::Cylinder(shape.radius, 2 * shape.half_length)); break;
        case 2: solids.emplace_back(new hpp::fcl::Sphere(shape.radius)); break;
        default: throw std::runtime_error("Unsupported collision primitive");
      }
    }
    return solids.size();
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
extern "C" int clearance33_batch(const double* q, int samples, const double* boxes, int box_count,
                                  const double ground, double* out, int* witness) {
  try {
    std::vector<hpp::fcl::Box> targets;
    std::vector<hpp::fcl::Transform3f> target_poses;
    for (int j = 0; j < box_count; ++j) {
      const double* box = boxes + 6*j;
      targets.emplace_back(box[3], box[4], box[5]);
      target_poses.emplace_back(Eigen::Matrix3d::Identity(), Eigen::Map<const Eigen::Vector3d>(box));
    }
    const bool floor_present = std::isfinite(ground);
    const int count = box_count + static_cast<int>(floor_present);
    hpp::fcl::DistanceRequest request(false);
    request.gjk_tolerance = 1e-9;
    std::vector<VbcPrimitiveFrame> frames;
    for (int s = 0; s < samples; ++s) {
      double* distances = out+s*count;
      int* links = witness+s*count;
      if (s > 0 && Eigen::Map<const Eigen::VectorXd>(q+7*s,7) ==
                   Eigen::Map<const Eigen::VectorXd>(q+7*(s-1),7)) {
        std::copy(distances-count, distances, distances);
        std::copy(links-count, links, links);
        continue;
      }
      std::fill(distances, distances+count, std::numeric_limits<double>::infinity());
      std::fill(links, links+count, -1);
      if (!model.computeTrajectory(fk, {Eigen::Map<const Eigen::VectorXd>(q+7*s,7)}, &frames, &error))
        return -1;
      for (std::size_t i = 0; i < frames[0].primitives.size(); ++i) {
        const auto& shape = frames[0].primitives[i];
        Eigen::Vector3d extent;
        const auto kind = static_cast<int>(shape.kind);
        if (kind == 0) extent = shape.rotation.cwiseAbs() * shape.half_size;
        else if (kind == 1) {
          const auto axis = shape.rotation.col(2);
          extent = shape.half_length*axis.cwiseAbs()
              + shape.radius*(1.-axis.array().square()).max(0.).sqrt().matrix();
        } else extent.setConstant(shape.radius);
        if (floor_present) {
          const double d = shape.center.z() - extent.z() - ground;
          if (d < distances[box_count]) { distances[box_count] = d; links[box_count] = i; }
        }
        for (int j = 0; j < box_count; ++j) {
          const double* box = boxes + 6*j;
          const Eigen::Vector3d gap = (shape.center - Eigen::Map<const Eigen::Vector3d>(box)).cwiseAbs()
              - extent - 0.5*Eigen::Map<const Eigen::Vector3d>(box+3);
          // Disjoint bounding boxes give a lower bound on body separation.
          if (gap.maxCoeff() > 1e-10 && gap.cwiseMax(0.).norm() > distances[j]+1e-10) continue;
          hpp::fcl::DistanceResult result;
          const double d = hpp::fcl::distance(solids[i].get(),
              hpp::fcl::Transform3f(shape.rotation, shape.center), &targets[j], target_poses[j], request, result);
          if (!std::isfinite(d)) throw std::runtime_error("Nonfinite physical distance");
          if (d < distances[j]) { distances[j] = d; links[j] = i; }
        }
      }
    }
    return 0;
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
