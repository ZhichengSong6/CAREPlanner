// Counterfactual of the native F3 geometry for an immutable F2 grid and actual joint state.
// Wall scheduling, later map revisions and physical brake dynamics are outside this replay.
#include <care_confidence_map/stop_interval_refinement.hpp>
#include <care_confidence_map/speed_tracking_margin.hpp>
#include <chrono>
#include <iostream>
#include <set>

using namespace care_confidence_map;

int main(int argc, char** argv) {
  if (argc != 5) return 2;
  try {
    const bool physical = std::string(argv[4]) == "response";
    if (!physical && std::string(argv[4]) != "ideal") return 2;
    const std::string model = argv[1];
    std::ifstream inputs(argv[2]);
    std::ifstream file(argv[3], std::ios::binary);
    std::vector<unsigned char> states{std::istreambuf_iterator<char>(file), {}};
    Eigen::Array3i shape;
    Eigen::Vector3d origin;
    double res, reaction;
    Eigen::VectorXd q(7), dq(7), accel(7);
    for (int j = 0; j < 3; ++j) inputs >> shape[j];
    for (int j = 0; j < 3; ++j) inputs >> origin[j];
    inputs >> res >> reaction;
    for (auto* v : {&q, &dq, &accel}) for (int j = 0; j < 7; ++j) inputs >> (*v)[j];
    if (!inputs || (shape <= 0).any() || static_cast<int>(states.size()) != shape.prod() ||
        !(res > 0.) || !(reaction > 0.)) throw std::runtime_error("Invalid replay inputs");
    VbcPrimitiveModel geometry;
    TrajectoryRiskEvaluator fk;
    std::string err;
    if (!geometry.load(model, {"base_link"}, &err) || !fk.initializeKinematics(model, "base_link", &err))
      throw std::runtime_error(err);
    const auto fixed = loadTrackingMargins(model);
    SpeedTrackingSchedule schedule;
    schedule.load(model, fk.activeJointNames(), fixed);
    BrakingResponse response;
    if (physical) response.load(model, fixed);
    const bool calibrated = !physical || response.covers(dq, reaction);
    const VbcGrid grid{origin, origin + res * (shape - 1).cast<double>().matrix(), res};
    const auto begun = std::chrono::steady_clock::now();
    std::set<double> times{0., reaction};
    for (int j = 0; j < dq.size(); ++j) times.insert(reaction + std::abs(dq[j]) / accel[j]);
    std::vector<double> knots(times.begin(), times.end()), frames_t;
    std::vector<Eigen::VectorXd> poses, curves;
    std::vector<int> indices, frame_i;
    for (size_t k = 0; k < knots.size(); ++k) {
      poses.push_back(stoppingPose(q, dq, accel, reaction, knots[k]));
      indices.push_back(k);
      if (k) curves.push_back(stoppingPose(q, dq, accel, reaction, .5 * (knots[k-1] + knots[k])) -
                              .5 * (poses[k-1] + poses[k]));
    }
    std::vector<VbcPrimitiveFrame> frames;
    if (!geometry.computeContinuousTrajectory(fk, poses, indices, knots, &frames, &frame_i, &frames_t,
                                               &err, true, curves)) throw std::runtime_error(err);
    auto swept = schedule.swept(poses, knots, curves, frames, frames_t);
    const double speed = schedule.kinematics.at(q, dq);
    const auto current = schedule.range(speed, speed);
    for (auto& link : swept.front()) link.second = std::max(link.second, current.at(link.first));
    int remaining = 24;
    int tests = 0;
    bool all_clear = true;
    std::cout << std::setprecision(17);
    for (size_t k = 0; k < frames.size() && all_clear; ++k) {
      const double right = k+1 < frames_t.size() ? frames_t[k+1] : knots.back();
      auto effective = swept[k];
      if (physical) {
        effective = calibrated ? physicalBrakingFloors(schedule, q, dq, accel, reaction, frames_t[k], right,
                                                     response.speed_error) : schedule.fallback;
        for (auto& m : effective) {
          double reserve = response.reserve.at(m.first);
          if (!calibrated) reserve = std::max(reserve, schedule.fallback.at(m.first));
          m.second = std::max(m.second, swept[k].at(m.first)) + reserve;
        }
      }
      auto both = swept[k];
      for (auto& m : both) m.second = std::max({m.second, fixed.at(m.first), effective.at(m.first)});
      all_clear = visitTrackingTube(frames[k], grid, both, 0.,
          [&](int x, int y, int z, const Eigen::Vector3d& p, const VbcPrimitive& solid, double lower, double floor) {
        const bool mapped = x >= 0 && y >= 0 && z >= 0 && x < shape[0] && y < shape[1] && z < shape[2];
        const int state = mapped ? states[(x * shape[1] + y) * shape[2] + z] : 0;
        if (state == 1) return true;
        const double f2 = state == 2 ? std::max(fixed.at(solid.link_name), swept[k].at(solid.link_name))
                                     : swept[k].at(solid.link_name);
        floor = state == 2 ? f2 : effective.at(solid.link_name);
        if (lower > floor + 1e-12) return true;
        double slack = 0.;
        const bool proved = calibrated && state == 0 && mapped && remaining > 0 &&
          proveStopInterval(geometry, fk, q, dq, accel, reaction, frames_t[k], right, p, floor, &remaining, &slack) && slack > 1e-12;
        std::cout << "test " << ++tests << ' ' << solid.link_name << ' ' << x << ' ' << y << ' ' << z << ' '
                  << state << ' ' << lower << ' ' << floor << ' ' << frames_t[k] << ' ' << right << ' '
                  << proved << ' ' << slack << ' ' << 24 - remaining << ' ' << f2 << '\n';
        return proved;
      });
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - begun;
    std::cout << "decision " << all_clear << ' ' << tests << ' ' << 24 - remaining << ' ' << elapsed.count() << '\n';
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
