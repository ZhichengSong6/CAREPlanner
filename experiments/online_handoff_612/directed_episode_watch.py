"""Stop the H5 recording on its directed outcome without latching a task-goal success."""

import json
import os
import threading
import time
from task_deadlines import task_now, simulation_deadlines
from pathlib import Path

import rospy
from std_msgs.msg import String


class DirectedWindow:
    def __init__(self):
        spec = json.loads(Path(os.environ["CARE_ORACLE_STEP_FILE"]).read_text())
        self.budget = (
            20.0
            if spec.get("experiment") == "target_sequence"
            or os.getenv("CARE_CERTIFIED_SPEED_PROFILE") == "true"
            else 8.0
        )
        self.total_budget = os.getenv("CARE_CERTIFIED_SPEED_PROFILE") == "true"
        self.requests = (
            rospy.Publisher("/care_planner/viewpoint/request", String, queue_size=2)
            if self.total_budget
            else None
        )
        self.owner_id = None
        self.token = None
        self.start = None
        self.end = None
        self.reason = None
        self.lock = threading.Lock()
        self.sub = rospy.Subscriber(
            "/care_planner/viewpoint/event", String, self.native, queue_size=16
        )
        self.events = rospy.Subscriber(
            "/care_planner/certified_path/events", String, self.path, queue_size=24
        )

    def native(self, m):
        f = dict(x.split("=", 1) for x in m.data.split() if "=" in x)
        with self.lock:
            token = f.get("observation_token")
            if (
                token
                and f.get("event") in ("started", "request_normal")
                and not self.token
            ):
                self.token = token
                self.owner_id = f.get("id")
                self.start = task_now()
            elif (
                token
                and token == self.token
                and self.end is None
                and f.get("event") not in ("started", "request_normal", "at_view")
            ):
                self.end = task_now()
                self.reason = f.get("event")

    def path(self, m):
        try:
            f = json.loads(m.data)
        except ValueError:
            return
        if f.get("event") != "returned_to_normal":
            return
        with self.lock:
            if self.token and self.token == f.get("token") and self.end is None:
                self.end = task_now()
                self.reason = f.get("reason")

    def finished(self, window):
        if not window.get("valid"):
            return False
        with self.lock:
            now = task_now()
            start = (
                (window["start_ros_ns"] * 1e-9 if simulation_deadlines() else window["start_monotonic_s"])
                if self.total_budget or self.start is None
                else self.start
            )
            if self.end is None and now - start >= self.budget:
                self.end = now
                self.reason = "directed_timeout" if self.token else "no_accepted_offer"
                if self.requests is not None and self.token and self.owner_id:
                    self.requests.publish(
                        String(
                            data=json.dumps(
                                dict(
                                    action="end",
                                    token=self.token,
                                    id=int(self.owner_id),
                                    reason="certified_path_invalidated",
                                    subcondition="directed_total_timeout",
                                )
                            )
                        )
                    )
            if self.total_budget:
                key = "directed_deadline_ros_s" if simulation_deadlines() else "directed_deadline_monotonic_s"
                window[key] = start + self.budget
            # Capture the normal-owner restoration acknowledgement, last map update and physics receipt.
            if self.end is None or now - self.end < 0.3:
                return False
            window.update(
                recording_scope="H5_directed",
                directed_termination=self.reason,
                observation_token=self.token,
                directed_budget_s=self.budget,
            )
            return True
