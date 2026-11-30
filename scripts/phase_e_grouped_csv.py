#!/usr/bin/env python3
"""Record the original ROS CSV topics using shared passive nodes and the stock formatter."""
import argparse
import csv
import json
import os
from pathlib import Path
import threading
import time


class TopicCsv:
    def __init__(self, topic, path):
        self.topic = topic
        self.path = Path(path)
        self.output = self.path.open('w', buffering=1)
        self.lock = threading.Lock()
        self.message_class = None
        self.count = 0
        self.errors = []
        self.first_stamp_ns = None
        self.last_stamp_ns = None

    def receive(self, raw):
        import genpy.dynamic
        import roslib.message
        import rospy
        from rostopic import _str_plot, _str_plot_fields

        with self.lock:
            try:
                header = raw._connection_header
                if self.message_class is None:
                    cls = roslib.message.get_message_class(header['type'])
                    if cls is None or cls._md5sum != header['md5sum']:
                        cls = genpy.dynamic.generate_dynamic(header['type'], header['message_definition'])[header['type']]
                    if cls._md5sum != header['md5sum']:
                        raise ValueError('ROS connection message identity changed')
                    self.message_class = cls
                if self.message_class._md5sum != header['md5sum']:
                    raise ValueError('Conflicting topic message definitions')
                msg = self.message_class().deserialize(raw._buff)
                if not self.count:
                    self.output.write('%' + _str_plot_fields(msg, 'field', None) + '\n')
                receipt = None if getattr(msg, '_has_header', False) else rospy.get_rostime()
                self.output.write(_str_plot(msg, current_time=receipt) + '\n')
                stamp = (msg.header.stamp if receipt is None else receipt).to_nsec()
                if self.first_stamp_ns is None:
                    self.first_stamp_ns = stamp
                self.last_stamp_ns = stamp
                self.count += 1
            except Exception as exc:
                self.errors.append({'wall_ns': time.time_ns(), 'error': str(exc)})
                rospy.logerr('CSV capture failed for %s: %s', self.topic, exc)
                rospy.signal_shutdown('A required observation could not be recorded')

    def finish(self):
        with self.lock:
            self.output.close()
            return {'topic': self.topic, 'path': str(self.path), 'messages': self.count,
                    'first_stamp_ns': self.first_stamp_ns, 'last_stamp_ns': self.last_stamp_ns,
                    'type': getattr(self.message_class, '_type', None), 'errors': self.errors}


def run(manifest, shard, shard_count, receipts):
    import rospy
    with manifest.open() as stream:
        entries = list(csv.reader(stream, delimiter='\t'))
    if not entries or any(len(row) != 2 for row in entries):
        raise ValueError('A complete topic-to-CSV manifest is required')
    selected = [TopicCsv(topic, path) for topic, path in entries[shard::shard_count]]
    if not selected:
        raise ValueError('Recorder shard has no topics')
    rospy.init_node('phase_e_record_csv_' + str(shard), disable_rosout=True)
    # TCPROS with no in-process subscriber queue truncation, matching rostopic echo.
    subscriptions = [rospy.Subscriber(s.topic, rospy.AnyMsg, s.receive) for s in selected]
    try:
        rospy.spin()
    finally:
        for subscription in subscriptions:
            subscription.unregister()
        receipt = [s.finish() for s in selected]
        receipts.mkdir(parents=True, exist_ok=True)
        (receipts / ('csv_shard_%d.json' % shard)).write_text(json.dumps(receipt, indent=2))
    return int(any(s.errors for s in selected))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest', type=Path)
    p.add_argument('shard', type=int)
    p.add_argument('shard_count', type=int)
    p.add_argument('receipts', type=Path)
    args = p.parse_args()
    raise SystemExit(run(args.manifest, args.shard, args.shard_count, args.receipts))
