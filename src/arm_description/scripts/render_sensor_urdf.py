#!/usr/bin/env python3
"""Select optional Gazebo sensors while preserving the supplied URDF bytes elsewhere."""
import argparse
from pathlib import Path
import re
import sys
from xml.etree import ElementTree


SENSOR = re.compile(rb"<sensor\b[^>]*>.*?</sensor\s*>", re.DOTALL)


def render(data, enable_rgb=True, enable_depth=True):
    root=ElementTree.fromstring(data)
    remove={s.get("name") for s in root.findall("./gazebo/sensor") if
            (not enable_rgb and s.get("type")=="camera" and s.get("name","").endswith("_rgb_sensor")) or
            (not enable_depth and s.get("type")=="depth" and s.get("name","").endswith("_tof_sensor"))}
    if not remove:return data
    def selected(m):
        node=ElementTree.fromstring(m.group())
        return b"" if node.get("name") in remove else m.group()
    filtered=SENSOR.sub(selected,data)
    if len(ElementTree.fromstring(filtered).findall("./gazebo/sensor"))!=len(root.findall("./gazebo/sensor"))-len(remove):
        raise ValueError("Unexpected URDF sensor scope")
    return filtered


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("urdf",type=Path)
    p.add_argument("--without-rgb",action="store_true")
    args=p.parse_args();sys.stdout.buffer.write(render(args.urdf.read_bytes(),not args.without_rgb))
