from threading import RLock
import unittest
from unittest.mock import Mock, patch

import numpy as np
import rospy
from std_msgs.msg import Bool, Header

from request_invariant import NS, RequestDeadline, Successors
from request_invariant_node import Node


class RecoveryTransport(unittest.TestCase):
    def test_deadline_decisions_match_and_stamped_request_advances(self):
        records = []
        for enabled in (False, True):
            node = Node.__new__(Node)
            node.recovery_enabled = enabled
            node.lock = RLock()
            node.goal = np.eye(4)
            node.goal[0, 3] = .3
            node.revision = 1
            node.deadline = RequestDeadline()
            node.signed = Successors()
            node.request = Mock()
            node.record = Mock()
            node.last_state = None
            node.last_event_ns = 0
            node.event_sequence = 0
            stamps = (NS, NS + 100_000_000)
            for now in stamps:
                node.controller = now, 1, False
                node.tracker = now, {"execution_state": "STOPPED_HOLD"}
                node.pose = now, np.eye(4)
                node.planner = now, False
                with patch("rospy.Time.now", return_value=rospy.Time(now // NS, now % NS)):
                    node.tick(None)
            records.append([call.args[0].data for call in node.record.publish.call_args_list])
            requests = [call.args[0] for call in node.request.publish.call_args_list]
            self.assertEqual(len(requests), 2)
            if enabled:
                self.assertTrue(all(isinstance(request, Header) for request in requests))
                self.assertEqual([request.stamp.to_nsec() for request in requests], list(stamps))
                self.assertEqual([request.seq for request in requests], [1, 2])
            else:
                self.assertTrue(all(isinstance(request, Bool) and request.data for request in requests))
        self.assertEqual(*records)


if __name__ == "__main__":
    unittest.main()
