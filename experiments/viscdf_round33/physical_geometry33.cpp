// Read-only Round33 replay geometry. The archived physical joint states supply FK.
#include <care_confidence_map/vbc_primitive_model.hpp>
#include <fcl/fcl.h>
#include <Eigen/Core>
#include <cmath>
#include <memory>
#include <stdexcept>

using namespace care_confidence_map;
namespace {
TrajectoryRiskEvaluator fk;
VbcPrimitiveModel model;
std::vector<std::shared_ptr<fcl::CollisionGeometryd>> solids;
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
        case 0: solids.emplace_back(new fcl::Boxd(2 * shape.half_size)); break;
        case 1: solids.emplace_back(new fcl::Cylinderd(shape.radius, 2 * shape.half_length)); break;
        case 2: solids.emplace_back(new fcl::Sphered(shape.radius)); break;
        default: throw std::runtime_error("Unsupported collision primitive");
      }
    }
    return solids.size();
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
extern "C" int clearance33_batch(const double* q, int samples, const double* boxes, int box_count,
                                  const double ground, double* out, int* witness) {
  try {
    std::vector<std::unique_ptr<fcl::CollisionObjectd>> targets;
    for (int j = 0; j < box_count; ++j) {
      const double* box = boxes + 6*j;
      fcl::Transform3d pose = fcl::Transform3d::Identity();
      pose.translation() = Eigen::Map<const Eigen::Vector3d>(box);
      targets.emplace_back(new fcl::CollisionObjectd(std::make_shared<fcl::Boxd>(box[3],box[4],box[5]), pose));
    }
    const bool floor_present = std::isfinite(ground);
    const int count = box_count + static_cast<int>(floor_present);
    fcl::DistanceRequestd request;
    request.enable_signed_distance = false;
    request.enable_nearest_points = true;
    request.distance_tolerance = 1e-9;
    fcl::CollisionRequestd collision_request;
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
          fcl::Transform3d pose = fcl::Transform3d::Identity();
          pose.linear() = shape.rotation;
          pose.translation() = shape.center;
          fcl::CollisionObjectd body(solids[i], pose);
          fcl::CollisionResultd hit;
          fcl::collide(&body, targets[j].get(), collision_request, hit);
          fcl::DistanceResultd result;
          const double d = hit.isCollision() ? 0. :
              fcl::distance(&body, targets[j].get(), request, result);
          if (!std::isfinite(d)) throw std::runtime_error("Nonfinite physical distance");
          if (d < distances[j]) { distances[j] = d; links[j] = i; }
        }
      }
    }
    return 0;
  } catch (const std::exception& e) { error = e.what(); return -1; }
}
