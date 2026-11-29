"""Pre-goal receiver and calibrated Gazebo actuator readiness."""
from collections import deque
import os
import math
import threading
import time
import xmlrpc.client


class TimedTransport(xmlrpc.client.Transport):
    def __init__(self, timeout):
        super().__init__(); self.timeout = timeout

    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = self.timeout
        return connection


def bus_stats_payload(value):
    """Validate the subscriber table used for receipt evidence."""
    array = lambda x: isinstance(x, (list, tuple))
    integer = lambda x: type(x) is int and x >= 0
    if not array(value) or len(value) not in (2, 3):
        return False
    if not array(value[0]) or not array(value[1]):
        return False
    if len(value) == 3 and value[2] is not None and not array(value[2]):
        return False
    for row in value[0]:
        # roscpp: [topic, connections]; rospy: [topic, bytes, connections].
        if not array(row) or len(row) not in (2, 3) or not isinstance(row[0], str):
            return False
        if not array(row[-1]) or (len(row) == 3 and not integer(row[1])):
            return False
    for row in value[1]:
        if not array(row) or len(row) != 2 or not isinstance(row[0], str) or not array(row[1]):
            return False
        for connection in row[1]:
            if not array(connection) or len(connection) != 5:
                return False
            if not all(integer(x) for x in connection[:3]):
                return False
            if type(connection[3]) not in (int, float) or not math.isfinite(connection[3]):
                return False
            if type(connection[4]) is not bool and not (type(connection[4]) is int and connection[4] == 0):
                return False
    return True


def rpc(uri, method, deadline, *args):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('actuator readiness deadline')
    with xmlrpc.client.ServerProxy(uri, transport=TimedTransport(min(.15, remaining))) as proxy:
        result = getattr(proxy, method)(*args)
    wrapped = (isinstance(result, (list, tuple)) and len(result) == 3 and
               type(result[0]) is int and result[0] == 1 and isinstance(result[1], str))
    if wrapped and (method != 'getBusStats' or bus_stats_payload(result[2])):
        return result[2]
    # Noetic roscpp getBusStatsCallback writes the tables into result itself,
    # overwriting its status envelope. The unset service entry can be omitted
    # by XMLRPC, yielding [publish_stats, subscribe_stats]. Accept that shape
    # only for this method and only after validating the receipt table.
    # https://github.com/ros/ros_comm/blob/noetic-devel/clients/roscpp/src/libros/topic_manager.cpp
    if method == 'getBusStats' and bus_stats_payload(result):
        return result
    raise RuntimeError('actuator readiness RPC failed: ' + method)


def received_count(info, stats, topic, sender, sender_uri):
    """Match receiver-side incoming connection ID to its received-message count."""
    incoming = [row for row in info if len(row) >= 6 and row[2] == 'i' and
                row[3] == 'TCPROS' and row[4] == topic and row[5] and
                row[1] in (sender, sender_uri)]
    if len(incoming) != 1:
        return None
    connection = incoming[0][0]
    # rospy provides a boolean connected flag. roscpp Subscription::getStats
    # writes integer 0 as an unimplemented placeholder in that slot:
    # https://github.com/ros/ros_comm/blob/noetic-devel/clients/roscpp/src/libros/subscription.cpp
    # Connection identity comes from getBusInfo and readiness still requires
    # advancing receiver counters; the placeholder cannot act as a gate.
    matches = [c for row in stats[1] if len(row) == 2 and row[0] == topic
               for c in row[1] if len(c) >= 5 and c[0] == connection and
               (c[4] is True or (type(c[4]) is int and c[4] == 0))]
    if len(matches) != 1:
        return None
    count = matches[0][2]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return None
    return connection, count


class ActuatorReadiness:
    def __init__(self, config, rospy, master_uri):
        from std_msgs.msg import Float64MultiArray
        from sensor_msgs.msg import JointState
        self.config = dict(config)
        for key in ('tracker_node', 'limiter_node', 'controller_node', 'desired_topic', 'command_topic'):
            if not isinstance(config.get(key), str) or not config[key].startswith('/'):
                raise ValueError('missing actuator readiness configuration: ' + key)
        self.rospy = rospy; self.master_uri = master_uri
        self.lock = threading.Lock(); self.zero_time = -math.inf
        self.previous = None; self.last = {'ready': False, 'reason': 'waiting_receivers'}
        self.coherent_zero = bool(os.getenv('CARE_CALIBRATION_CONTROLLER') == 'true' and config.get('command_stamped'))
        self.zero_history = deque(maxlen=32)
        self.command_count = 0
        self.last_command = None
        self.state_sub = None
        if self.coherent_zero:
            from std_srvs.srv import Trigger
            prefix = config['command_topic'].rsplit('/', 1)[0]
            self.state_topic = prefix + '/state'
            self.status_type = None
            self.state_history = deque(maxlen=32)
            self.state_failure = None
            self.rearm_attempts = []
            self.rearm = rospy.ServiceProxy(prefix + '/rearm', Trigger)
            self.state_sub = rospy.Subscriber(self.state_topic, rospy.AnyMsg, self.state,
                                              queue_size=10, tcp_nodelay=True)
        self.command_sub = rospy.Subscriber(config['command_topic'],
                                            JointState if config.get('command_stamped', False) else Float64MultiArray,
                                            self.command, queue_size=1, tcp_nodelay=True)

    def command(self, msg):
        values = msg.velocity if self.config.get('command_stamped', False) else msg.data
        valid = len(values) == 7 and all(math.isfinite(x) and abs(x) <= 1e-6 for x in values)
        if getattr(self, 'coherent_zero', False):
            source = msg.header.stamp.to_nsec()
            wall = time.monotonic()
            valid = len(values) == 7 and all(math.isfinite(x) and abs(x) <= 1e-12 for x in values)
            with self.lock:
                self.command_count += 1
                self.last_command = (source, wall, max(map(abs, values)) if len(values) == 7 else None)
                if not valid or not source:
                    self.zero_history.clear()
                else:
                    self.zero_history.append((source, wall))
            return
        if self.config.get('command_stamped', False):
            age = (self.rospy.Time.now()-msg.header.stamp).to_sec()
            valid = valid and 0 <= age <= .1
        with self.lock:
            self.zero_time = time.monotonic() if valid else -math.inf

    def state(self, raw):
        from genpy.dynamic import generate_dynamic
        try:
            h = raw._connection_header
            if h['type'] != 'care_velocity_controller/CommandStatus' or h['callerid'] != self.config['controller_node']:
                raise ValueError('wrong_controller_status_publisher_or_type')
            if self.status_type is None:
                self.status_type = generate_dynamic(h['type'], h['message_definition'])[h['type']]
            if self.status_type._md5sum != h['md5sum']:
                raise ValueError('controller_status_wire_identity_changed')
            m = self.status_type().deserialize(raw._buff)
            def peak(values):
                if len(values) != 7 or not all(math.isfinite(x) for x in values):
                    raise ValueError('invalid_controller_joint_vector')
                return max(map(abs, values))
            row = dict(topic=self.state_topic, caller=h['callerid'], wire_type=h['type'],
                       wire_md5=h['md5sum'], stamp_ns=m.header.stamp.to_nsec(), mode=int(m.mode),
                       clock_fault=bool(m.clock_fault), command_stamp_ns=m.command_stamp.to_nsec(),
                       command_sequence=int(m.command_sequence), fault_stamp_ns=m.fault_stamp.to_nsec(),
                       stopped_stamp_ns=m.stopped_stamp.to_nsec(), rearm_successes=int(m.rearm_successes),
                       rearm_rejections=int(m.rearm_rejections), applied_max_rad_s=peak(m.applied_velocity),
                       measured_max_rad_s=peak(m.measured_velocity))
            with self.lock:
                self.state_history.append((time.monotonic(), row))
                self.state_failure = None
        except Exception as error:
            with self.lock:
                self.state_history.clear()
                self.state_failure = str(error)

    def calibrated_status(self, clock, wall):
        with self.lock:
            frames = list(self.state_history)
            zero = [source for source, arrival in self.zero_history
                    if 0 <= clock-source <= 100000000 and 0 <= wall-arrival <= .2]
            error = self.state_failure
        base = dict(ready=False, check_ros_ns=clock, rearm_attempts=self.rearm_attempts.copy())
        if not frames or error:
            return dict(base, reason=error or 'awaiting_controller_state')
        current = next((row for time_seen, row in reversed(frames)
                        if 0 < row['stamp_ns'] <= clock and clock-row['stamp_ns'] <= 100000000
                        and 0 <= wall-time_seen <= .2), None)
        if current is None:
            return dict(base, reason='waiting_fresh_controller_state', latest=frames[-1][1])
        base.update(current)
        base['source_zero_ns'] = max(zero, default=0)
        latest = frames[-1][1]
        if (not zero or latest['mode'] != current['mode'] or current['clock_fault'] or latest['clock_fault']
                or current['measured_max_rad_s'] > 1e-6 or current['applied_max_rad_s'] > 1e-12
                or latest['measured_max_rad_s'] > 1e-6 or latest['applied_max_rad_s'] > 1e-12):
            return dict(base, reason='awaiting_fresh_command_and_physical_rest')
        previous = self.rearm_attempts[-1] if self.rearm_attempts else None
        if current['mode'] == 1:
            source = current['command_stamp_ns']
            if (source in zero and source <= current['stamp_ns'] and
                    (not previous or current['rearm_successes'] > previous['successes_before'])):
                return dict(base, ready=True, reason='native_tracking_acknowledged_zero')
            return dict(base, reason='awaiting_applied_zero_source_acknowledgement')
        if current['mode'] != 3 or current['stopped_stamp_ns'] <= 0 or max(zero) <= current['stopped_stamp_ns']:
            return dict(base, reason='awaiting_native_post_stop_zero')
        if previous and (max(zero) <= previous['post_stop_zero_ns'] or
                         (previous['queued'] and current['rearm_rejections'] <= previous['rejections_before']
                          and current['rearm_successes'] <= previous['successes_before'])):
            return dict(base, reason='awaiting_native_rearm_decision')
        # Only reachable inside prepare_arm, before the benchmark token/goal. The
        # controller rechecks its own lease, post-stop zero and measured rest.
        attempt = dict(status_ns=current['stamp_ns'], post_stop_zero_ns=max(zero),
                       successes_before=current['rearm_successes'], rejections_before=current['rearm_rejections'])
        try:
            attempt['queued'] = bool(self.rearm().success)
        except Exception as exc:
            attempt.update(queued=False, error=str(exc))
        self.rearm_attempts.append(attempt)
        return dict(base, reason='pre_goal_rearm_requested', rearm_attempts=self.rearm_attempts.copy())

    def check(self, deadline):
        c = self.config; caller = self.rospy.get_name()
        try:
            uris = {node: rpc(self.master_uri, 'lookupNode', deadline, caller, node)
                    for node in [c['tracker_node'], c['limiter_node'], c['controller_node']]}
            counts = []
            for receiver, sender, topic in [
                    (c['limiter_node'], c['tracker_node'], c['desired_topic']),
                    (c['controller_node'], c['limiter_node'], c['command_topic'])]:
                info = rpc(uris[receiver], 'getBusInfo', deadline, caller)
                stats = rpc(uris[receiver], 'getBusStats', deadline, caller)
                count = received_count(info, stats, topic, sender, uris[sender])
                if count is None:
                    raise RuntimeError('receiver_not_connected:' + receiver)
                counts.append((receiver, uris[receiver], sender, uris[sender], topic, *count))
            now = time.monotonic()
            with self.lock:
                zero_fresh = 0 <= now-self.zero_time <= .2
                detail = {}
                if getattr(self, 'coherent_zero', False):
                    # /clock and the stamped receiver stream are on separate connections.
                    # A future header may become current between its callback and this check.
                    clock = self.rospy.Time.now().to_nsec()
                    zero_fresh = any(0 <= clock - stamp <= 100000000 and 0 <= now - wall <= .2
                                     for stamp, wall in self.zero_history)
                    detail = dict(stamped_samples=self.command_count, check_ros_ns=clock,
                                  latest_stamped_command=self.last_command,
                                  recent_consecutive_zero=len(self.zero_history))
            prior = self.previous; self.previous = (now, counts)
            # An old counter or a restarted receiver cannot acknowledge new traffic.
            advancing = prior is not None and 0 < now-prior[0] <= .5 and all(
                current[:-1] == old[:-1] and current[-1] > old[-1]
                for current, old in zip(counts, prior[1]))
            if getattr(self, 'coherent_zero', False):
                native = self.calibrated_status(clock, now)
                detail['controller_application'] = native
                zero_fresh = zero_fresh and native['ready']
            self.last = dict(ready=bool(advancing and zero_fresh),
                reason='received_zero_stream' if advancing and zero_fresh else 'waiting_fresh_zero_and_receiver_counts',
                checked_monotonic_s=now, zero_stream_fresh=zero_fresh,
                receiver_counts=[dict(receiver=row[0], receiver_uri=row[1], sender=row[2],
                    sender_uri=row[3], topic=row[4], connection_id=row[5], received_messages=row[6]) for row in counts],
                qualification='Receiver transport receipt of the pre-goal zero stream; not controller application or mechanical response.', **detail)
        except Exception as exc:
            self.previous = None
            if time.monotonic()>=deadline:
                self.last.update(ready=False, deadline_exhausted=True)
            else:
                self.last = dict(ready=False, reason=str(exc))
        return self.last['ready']

    def close(self):
        self.command_sub.unregister()
        if getattr(self, 'state_sub', None) is not None:
            self.state_sub.unregister()
