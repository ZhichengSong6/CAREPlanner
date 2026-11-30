cmake_minimum_required(VERSION 3.0.2)
project(egocentric_arm_planner)

add_compile_options(-std=c++14 -Wall -Wextra -Wpedantic)
# Keep the selected Eigen headers ahead of the older PCL-exported include.
# Imported Pinocchio must not demote them to -isystem behind Eigen 3.3.
set(CMAKE_NO_SYSTEM_FROM_IMPORTED ON)

find_package(catkin REQUIRED COMPONENTS
  message_generation
  roscpp
  std_msgs
  std_srvs
  sensor_msgs
  geometry_msgs
  trajectory_msgs
  visualization_msgs
  interactive_markers
  tf2_ros
  tf2_geometry_msgs
  arm_model
  arm_trajectory
  care_collision_cdf
  care_velocity_controller
  care_confidence_map
)

find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)

add_message_files(FILES CandidateTransfer.msg RepairPrefixSelection.msg VisibilityGuidance.msg)
add_service_files(FILES CertifyPath.srv)
generate_messages(DEPENDENCIES trajectory_msgs)

set(PIQP_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/piqp/include")
if(NOT EXISTS "${PIQP_INCLUDE_DIR}/piqp/piqp.hpp")
  message(FATAL_ERROR
    "PIQP headers are missing. Run: git submodule update --init --recursive")
endif()

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES egocentric_arm_planner
  CATKIN_DEPENDS
    message_runtime
    roscpp
    std_msgs
    std_srvs
    sensor_msgs
    geometry_msgs
    trajectory_msgs
    visualization_msgs
    interactive_markers
    tf2_ros
    tf2_geometry_msgs
    arm_model
    arm_trajectory
    care_collision_cdf
    care_confidence_map
  DEPENDS EIGEN3
)

include_directories(
  ${EIGEN3_INCLUDE_DIRS}
  include
  ${catkin_INCLUDE_DIRS}
)

add_library(egocentric_arm_planner
  src/task_trajectory_generator.cpp
  src/dummy_trajectory_evaluator.cpp
  src/intervention_manager.cpp
  src/receding_horizon_planner.cpp
  src/trajectory_visualizer.cpp
  src/trajectory_execution_manager.cpp
)

add_dependencies(egocentric_arm_planner
  ${catkin_EXPORTED_TARGETS}
)

target_link_libraries(egocentric_arm_planner
  ${catkin_LIBRARIES}
)

add_executable(receding_horizon_planner_node
  src/receding_horizon_planner_node.cpp
)
add_dependencies(receding_horizon_planner_node
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(receding_horizon_planner_node
  egocentric_arm_planner
  ${catkin_LIBRARIES}
)

add_executable(trajectory_visualizer_node
  src/trajectory_visualizer_node.cpp
)
add_dependencies(trajectory_visualizer_node
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(trajectory_visualizer_node
  egocentric_arm_planner
  ${catkin_LIBRARIES}
)

add_executable(trajectory_execution_manager_node
  src/trajectory_execution_manager_node.cpp
)
add_dependencies(trajectory_execution_manager_node
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(trajectory_execution_manager_node
  egocentric_arm_planner
  ${catkin_LIBRARIES}
)

add_executable(velocity_qp_mpc_node
  src/velocity_qp_mpc_node.cpp
  src/velocity_qp_mpc.cpp
)
add_dependencies(velocity_qp_mpc_node
  ${catkin_EXPORTED_TARGETS}
)
target_include_directories(velocity_qp_mpc_node PRIVATE
  ${PIQP_INCLUDE_DIR}
)
target_compile_options(velocity_qp_mpc_node PRIVATE
  -O3
)
target_compile_definitions(velocity_qp_mpc_node PRIVATE
  NDEBUG
)
target_link_libraries(velocity_qp_mpc_node
  ${catkin_LIBRARIES}
)

# Experimental Visibility-Before-Contact deadline-waypoint MPC. In the
# planner/controller split the executable also listens to the final actuator
# command so the first-step acceleration and smoothness boundary is anchored to
# what was ACTUALLY executed, not to a possibly rejected raw candidate.
add_executable(velocity_qp_mpc_waypoint_node
  src/velocity_qp_mpc_waypoint_execution_anchored_node.cpp
  src/velocity_qp_mpc_waypoint.cpp
)
add_dependencies(velocity_qp_mpc_waypoint_node
  ${catkin_EXPORTED_TARGETS}
)
target_include_directories(velocity_qp_mpc_waypoint_node PRIVATE
  ${PIQP_INCLUDE_DIR}
)
target_compile_options(velocity_qp_mpc_waypoint_node PRIVATE
  -O3
)
target_compile_definitions(velocity_qp_mpc_waypoint_node PRIVATE
  NDEBUG
)
target_link_libraries(velocity_qp_mpc_waypoint_node
  ${catkin_LIBRARIES}
  ${CMAKE_THREAD_LIBS_INIT}
)

# C5.4 event-triggered local trajectory optimizer. This is the new planning
# backend: explicit q/u multiple shooting, sparse PIQP, slackened CDF constraints,
# and a short sequential-convex inner loop. It never publishes actuator commands.
add_executable(local_sparse_scp_planner_node
  src/local_sparse_scp_planner_node.cpp
  src/local_sparse_scp_planner.cpp
  src/primitive_observation_guard.cpp
)
add_dependencies(local_sparse_scp_planner_node
  ${${PROJECT_NAME}_EXPORTED_TARGETS}
  ${catkin_EXPORTED_TARGETS}
)
target_include_directories(local_sparse_scp_planner_node PRIVATE
  ${PIQP_INCLUDE_DIR}
)
target_compile_options(local_sparse_scp_planner_node PRIVATE
  -O3
)
target_compile_definitions(local_sparse_scp_planner_node PRIVATE
  NDEBUG
)
target_link_libraries(local_sparse_scp_planner_node
  ${catkin_LIBRARIES}
  ${CMAKE_THREAD_LIBS_INIT}
)

# One-shot C4.4 diagnostic: freeze the first actual REPAIR snapshot and solve
# the exact repair-QP form at several horizons. The generated trajectories are
# published only on a diagnostic topic and never enter the commit/execution path.
add_executable(frozen_snapshot_repair_diagnostic_node
  src/frozen_snapshot_repair_diagnostic_node.cpp
)
add_dependencies(frozen_snapshot_repair_diagnostic_node
  ${catkin_EXPORTED_TARGETS}
)
target_include_directories(frozen_snapshot_repair_diagnostic_node PRIVATE
  ${PIQP_INCLUDE_DIR}
)
target_compile_options(frozen_snapshot_repair_diagnostic_node PRIVATE
  -O3
)
target_compile_definitions(frozen_snapshot_repair_diagnostic_node PRIVATE
  NDEBUG
)
target_link_libraries(frozen_snapshot_repair_diagnostic_node
  ${catkin_LIBRARIES}
)

add_executable(ee_interactive_marker_node
  src/ee_interactive_marker_node.cpp
)
add_dependencies(ee_interactive_marker_node
  ${catkin_EXPORTED_TARGETS}
)
target_link_libraries(ee_interactive_marker_node
  egocentric_arm_planner
  ${catkin_LIBRARIES}
)

install(FILES scripts/request_invariant.py scripts/known_ground.py scripts/task_deadlines.py DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(FILES scripts/certified_path_runtime.py scripts/certified_path_contract.py
  scripts/certified_path_search.py scripts/certified_speed_profile.py scripts/certified_handoff_groups.py scripts/unified_margin.py scripts/phase_envelope.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
set(CERTIFIED_GEOMETRY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../experiments/online_handoff_612")
install(FILES
  ${CERTIFIED_GEOMETRY_DIR}/oracle_path.py ${CERTIFIED_GEOMETRY_DIR}/oracle_ray_model.py
  ${CERTIFIED_GEOMETRY_DIR}/oracle_clearance.cpp ${CERTIFIED_GEOMETRY_DIR}/monitor_grid_replay.py
  ${CERTIFIED_GEOMETRY_DIR}/compute_fixed_mount_mask.py ${CERTIFIED_GEOMETRY_DIR}/audit_mount_envelope.py
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/certified_geometry/experiments/online_handoff_612)
install(FILES ../../scripts/path_seed_geometry.py DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/certified_geometry/scripts)
install(FILES ../care_visibility_cdf/scripts/validate_visibility_oracle.py
  ../care_visibility_cdf/scripts/check_visibility_self_occlusion.py
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/certified_geometry/src/care_visibility_cdf/scripts)

catkin_install_python(PROGRAMS
  scripts/request_invariant_node.py
  scripts/phase_b2_controlled_trial_node.py
  scripts/phase_c4_3_continuous_trial_node.py
  scripts/c4_3_planner_regime_handoff_node.py
  scripts/c4_4_verified_regime_manager_node.py
  scripts/observation_release_identity.py
  scripts/optimized_trajectory_continuity_node.py
  scripts/gcdf_rejection_feedback.py
  scripts/occupied_clearance.py
  scripts/initial_shell_recovery.py
  scripts/recovery_motion.py
  scripts/execution_motion_limits.py
  scripts/handoff_schedule.py
  scripts/geometric_restore.py
  scripts/candidate_admission.py
  scripts/repair_prefix_contract.py
  scripts/probe_single_flight_gate_node.py
  scripts/joint_velocity_rate_limiter_node.py
  scripts/sim_brake_owner.py
  scripts/execution_gcdf_measured_state_trajectory_node.py
  scripts/execution_gcdf_safety_monitor_node.py
  scripts/phase_b2_visibility_acquisition_adapter_node.py
  scripts/phase_b2_ab_logger_node.py
  scripts/phase_b2_steering_logger_node.py
  scripts/phase_b2_vbc_waypoint_logger_node.py
  scripts/vbc_execution_reference_gate_node.py
  scripts/vbc_progress_reference_gate_node.py
  scripts/vbc_robustness_prescreen_node.py
  scripts/predictive_recovery_guard_node.py
  scripts/predicted_vbc_recovery_guard_node.py
  scripts/compare_phase_b2_ab_runs.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(TARGETS egocentric_arm_planner receding_horizon_planner_node
  trajectory_visualizer_node trajectory_execution_manager_node
  velocity_qp_mpc_node velocity_qp_mpc_waypoint_node local_sparse_scp_planner_node
  frozen_snapshot_repair_diagnostic_node ee_interactive_marker_node
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY include/${PROJECT_NAME}/
  DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION})
install(DIRECTORY launch config DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})

# Publication build integration for sources previously compiled independently.
find_package(OpenSSL REQUIRED)
find_package(hpp-fcl REQUIRED)
target_link_libraries(local_sparse_scp_planner_node OpenSSL::Crypto hpp-fcl::hpp-fcl)
add_library(known_ground SHARED src/known_ground_kernel.cpp)
set_target_properties(known_ground PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CATKIN_DEVEL_PREFIX}/${CATKIN_PACKAGE_BIN_DESTINATION}")
install(TARGETS known_ground LIBRARY DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})

target_link_libraries(egocentric_arm_planner OpenSSL::Crypto)
