#!/usr/bin/env python3
"""Select optional Gazebo sensors while preserving the supplied URDF bytes elsewhere."""
import argparse
from pathlib import Path
import re
import sys
from xml.etree import ElementTree


SENSOR = re.compile(rb"<sensor\b[^>]*>.*?</sensor\s*>", re.DOTALL)


def render(data, enable_rgb=True, enable_depth=True, tof_render_near=.15):
    if tof_render_near not in (.15, .02):
        raise ValueError('ToF render near must be 0.15 or 0.02 m')
    if tof_render_near != .15:
        def change_near(match):
            sensor = ElementTree.fromstring(match.group())
            if sensor.get('type') != 'depth' or not sensor.get('name', '').endswith('_tof_sensor'):
                return match.group()
            near = sensor.find('./camera/clip/near')
            cutoff = sensor.find('./plugin/pointCloudCutoff')
            if near is None or cutoff is None or float(near.text) != .15 or float(cutoff.text) != .15:
                raise ValueError('Unexpected original sensor near clip')
            near.text = cutoff.text = str(tof_render_near)
            return ElementTree.tostring(sensor)
        data = SENSOR.sub(change_near, data)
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
    p.add_argument('--tof-render-near', type=float, default=.15)
    args=p.parse_args();sys.stdout.buffer.write(render(args.urdf.read_bytes(),not args.without_rgb,
                                                                      tof_render_near=args.tof_render_near))
