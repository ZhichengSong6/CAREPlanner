#!/usr/bin/env python3
"""Forward an explicit simulator stop or execution owner with its numeric command."""


def tracker_tag(message, dof):
    if len(message.layout.dim) != 1 or message.layout.data_offset != 0:
        return ""
    dim = message.layout.dim[0]
    prefix, separator, digits = dim.label.partition("/")
    if (dim.size != dof or dim.stride != dof or not separator or
            prefix not in ("care_sim_hard_stop_v1", "care_sim_motion_v1") or
            not digits.isascii() or not digits.isdecimal() or len(digits) > 20):
        return ""
    if not 0 < int(digits) <= 2**64 - 1:
        return ""
    if prefix == "care_sim_hard_stop_v1" and any(v != 0 for v in message.data):
        return ""
    return dim.label
