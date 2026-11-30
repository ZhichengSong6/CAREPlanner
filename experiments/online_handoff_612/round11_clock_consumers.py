"""Apply the same robot-clock policy to optional consumers in each frozen release."""


def regime(s):
    return s.replace("import time\n", "from task_deadlines import task_now\n").replace("time.monotonic()", "task_now()")


def route(s):
    # Every use of monotonic here gates route refresh, publication or retry.
    return s.replace("import rospy\n", "import rospy\nfrom task_deadlines import task_now\n").replace("time.monotonic()", "task_now()")


def prepared(s):
    return s.replace('#pragma once', '#pragma once\n#include "egocentric_arm_planner/task_deadlines.hpp"').replace(
        'ns>=expires || std::chrono::steady_clock::now()>=wall_until',
        'ns>=expires || (!task_deadlines::simulationEnabled() && std::chrono::steady_clock::now()>=wall_until)')


def replace_timer(s, member, handle, klass, callback, period):
    import re
    pattern = (r'(?m)^([ ]*)' + member + r'\s*=\s*' + handle + r'\.createWallTimer\(ros::WallDuration\(' +
               re.escape(period) + r'\),\s*&' + klass + '::' + callback + r',\s*this\);')
    def change(m):
        pad = m[1]
        return (pad + 'if (care_confidence_map::behavior_clock::simulationEnabled()) {\n' +
                pad + '  ' + member + 'sim = ' + handle + '.createTimer(ros::Duration(' + period +
                '), [this](const ros::TimerEvent&) { ' + callback + '(); });\n' + pad + '} else {\n' +
                pad + '  ' + member + ' = ' + handle + '.createWallTimer(ros::WallDuration(' + period +
                '), [this](const ros::WallTimerEvent&) { ' + callback + '(); });\n' + pad + '}')
    s, n = re.subn(pattern, change, s)
    if n != 1: raise ValueError('Unknown clock timer source: ' + callback)
    return s.replace('void '+callback+'(const ros::WallTimerEvent&)', 'void '+callback+'()').replace(
        'ros::WallTimer '+member+';', 'ros::WallTimer '+member+';\n  ros::Timer '+member+'sim;')


def map_node(s):
    if 'tracking_nh_.createWallTimer' not in s: return s  # predates the execution tracking grid
    s = s.replace('#include <ros/ros.h>', '#include <ros/ros.h>\n#include "care_confidence_map/behavior_clock.hpp"')
    return replace_timer(s, 'tracking_timer_', 'tracking_nh_', 'ConfidenceMapNode', 'publishTrackingGrid', '.015')


def selector(s):
    s = s.replace('#include <ros/ros.h>', '#include <ros/ros.h>\n#include "care_confidence_map/behavior_clock.hpp"')
    if 'context_clock_timer_ = nh_.createWallTimer' in s:
        s = replace_timer(s, 'context_clock_timer_', 'nh_', 'TrajectoryVbcTemporalClusterNode', 'contextClockCallback', '.001')
    return (s.replace('ros::WallTime last_predicted_full_eval_wall_;', 'ros::Time last_predicted_full_eval_clock_;')
             .replace('last_predicted_full_eval_wall_ = ros::WallTime::now()', 'last_predicted_full_eval_clock_ = care_confidence_map::behavior_clock::now()')
             .replace('const ros::WallTime wall_now = ros::WallTime::now()', 'const ros::Time refresh_now = care_confidence_map::behavior_clock::now()')
             .replace('wall_now - last_predicted_full_eval_wall_', 'refresh_now - last_predicted_full_eval_clock_')
             .replace('last_predicted_full_eval_wall_.toSec()', 'last_predicted_full_eval_clock_.toSec()'))


TRANSFORMS = {
    'src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py': regime,
    'src/care_visibility_cdf/scripts/occlusion_reroute_runtime.py': route,
    'src/egocentric_arm_planner/include/egocentric_arm_planner/prepared_execution_state.hpp': prepared,
    'src/care_confidence_map/src/confidence_map_node.cpp': map_node,
    'src/care_confidence_map/src/trajectory_vbc_selector_temporal_cluster_node.cpp': selector,
}
CLOCK_HEADER = 'src/care_confidence_map/include/care_confidence_map/behavior_clock.hpp'


def trace_window(s):
    s = s.replace("import math\n", "import math\nfrom task_deadlines import simulation_deadlines, task_now\n")
    s = s.replace("    path = Path(filename)\n    temporary", """    if simulation_deadlines():
        value.update(clock_domain='sim', deadline_ros_ns=ros_ns + round(timeout_s * 1e9),
                     budget_sim_s=timeout_s)
        del value['deadline_monotonic_s'], value['budget_wall_s']
    path = Path(filename)
    temporary""")
    start = s.index('def completion_context(')
    helper = '''def completion_clock(window, now):
    if simulation_deadlines():
        if window.get('clock_domain') != 'sim':
            raise ValueError('task window clock mismatch')
        start, deadline = window['start_ros_ns'] * 1e-9, window['deadline_ros_ns'] * 1e-9
        now = task_now() if now is None else now
        fields = dict(start_ros_s=start, deadline_ros_s=deadline, measured_ros_s=now)
    else:
        start, deadline = float(window['start_monotonic_s']), float(window['deadline_monotonic_s'])
        now = time.monotonic() if now is None else now
        fields = dict(start_monotonic_s=start, deadline_monotonic_s=deadline, measured_monotonic_s=now)
    if not all(math.isfinite(v) for v in (start, deadline, now)) or not start <= now < deadline:
        raise ValueError('task window expired')
    return fields


'''
    return (s[:start]+helper+s[start:]
            .replace("""            now = time.monotonic() if now is None else now
            deadline = float(window['deadline_monotonic_s'])
            if not float(window['start_monotonic_s']) <= now < deadline:
                return None""", """            clocks = completion_clock(window, now)""")
            .replace("""                start_monotonic_s=float(window['start_monotonic_s']),
                deadline_monotonic_s=deadline, measured_monotonic_s=now,
                profile_id=""", """                **clocks, profile_id=""")
            .replace("        now = time.monotonic() if now is None else now\n", "        clocks = completion_clock(window, now)\n")
            .replace("""        start, deadline = float(window['start_monotonic_s']), float(window['deadline_monotonic_s'])
        if not all(math.isfinite(v) for v in (start, deadline, now)) or not start <= now < deadline:
            return None
""", "")
            .replace("return dict(values, start_monotonic_s=start, deadline_monotonic_s=deadline, measured_monotonic_s=now,",
                     "return dict(values, **clocks,"))


def rejoin(s):
    s = s.replace('import time\n', '''import time
from task_deadlines import task_now


def remaining_wall_budget(completion, ros_per_wall, wall_now=None):
    """Compare predicted wall computation and travel costs against a live robot deadline."""
    if 'deadline_ros_s' in completion:
        return (completion['deadline_ros_s'] - task_now()) / ros_per_wall
    now = time.monotonic() if wall_now is None else wall_now
    return completion['deadline_monotonic_s'] - now
''')
    return (s.replace("        self.deadline = self.started + limit_s", """        self.deadline = self.started + limit_s
        self.robot_deadline = (context.get('completion') or {}).get('deadline_ros_s')
        self.clock_rate = context.get('ros_per_wall_s', 1.)""")
            .replace('return max(0., self.deadline-time.monotonic())', '''remaining = self.deadline - time.monotonic()
        if self.robot_deadline is not None:
            remaining = min(remaining, (self.robot_deadline - task_now()) / self.clock_rate)
        return max(0., remaining)''')
            .replace("if (time.monotonic() if now is None else now) >= self.deadline:",
                     "if ((time.monotonic() if now is None else now) >= self.deadline or\n                (self.robot_deadline is not None and task_now() >= self.robot_deadline)):")
            .replace("if self.deadline-now <= required:", "if self.deadline-now <= required or (self.robot_deadline is not None and self.remaining() <= required):")
            .replace("deadline_monotonic_s=completion['deadline_monotonic_s'],",
                     "**{k: completion[k] for k in ('deadline_monotonic_s', 'deadline_ros_s') if k in completion},")
            .replace("remaining = completion['deadline_monotonic_s'] - (time.monotonic() if now is None else now)",
                     "remaining = remaining_wall_budget(completion, rate, now)")
            .replace("('deadline_monotonic_s', 'profile_id', 'arm_token')",
                     "('deadline_monotonic_s', 'deadline_ros_s', 'profile_id', 'arm_token')")
            .replace("c.get('deadline_monotonic_s'))", "c.get('deadline_ros_s', c.get('deadline_monotonic_s')))")
            .replace("remaining = c['deadline_monotonic_s'] - time.monotonic()",
                     "remaining = remaining_wall_budget(c, candidate.get('ros_per_wall_s', 1.))"))


TRANSFORMS.update({
    'src/care_visibility_cdf/scripts/observation_research_trace.py': trace_window,
    'src/care_visibility_cdf/scripts/observation_task_rejoin.py': rejoin,
})

def metric_runtime(s):
    return s.replace('import rospy', 'from task_deadlines import simulation_deadlines\nimport rospy').replace(
        'def check(self,candidate,deadline=None):',
        'def check(self,candidate,deadline=None):\n        if simulation_deadlines():\n            deadline = None  # Continuity rechecks the ROS lease after the bounded CPU query.')

TRANSFORMS['src/egocentric_arm_planner/scripts/metric_curve_runtime.py'] = metric_runtime
