"""Stop the H5 recording on its directed outcome without latching a task-goal success."""

import json
import os
import threading
import time
from pathlib import Path

import rospy
from std_msgs.msg import String


class DirectedWindow:
    def __init__(self):
        spec = json.loads(Path(os.environ["CARE_ORACLE_STEP_FILE"]).read_text())
        self.budget = 20.0 if spec.get("experiment") == "target_sequence" or os.getenv("CARE_CERTIFIED_SPEED_PROFILE") == "true" else 8.0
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
                self.start = time.monotonic()
            elif (
                token
                and token == self.token
                and self.end is None
                and f.get("event") not in ("started", "request_normal", "at_view")
            ):
                self.end = time.monotonic()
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
                self.end = time.monotonic()
                self.reason = f.get("reason")

    def finished(self, window):
        if not window.get("valid"):
            return False
        with self.lock:
            now = time.monotonic()
            if (
                self.end is None
                and now
                - (
                    self.start
                    if self.start is not None
                    else window["start_monotonic_s"]
                )
                >= self.budget
            ):
                self.end = now
                self.reason = "directed_timeout" if self.token else "no_accepted_offer"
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
