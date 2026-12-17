#!/usr/bin/env python3
"""Exact moving-link Gazebo contact detector reading libc618_contact_journal.so outputs
(contacts.csv + contacts.pbstream) with zero protobuf dependency.

Matches brake_start_physics.cpp::moving():
  link1, link2, link3, link4, wrist_link1, wrist_link2, wrist_link3, EE_link.
Ignores static world contacts (e.g., base_link or boxes resting on ground_plane).
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional, Tuple

MOVING_LINK_TOKENS = (
    b"::link1::",
    b"::link2::",
    b"::link3::",
    b"::link4::",
    b"::wrist_link1::",
    b"::wrist_link2::",
    b"::wrist_link3::",
    b"::EE_link::",
)


def _packet_has_moving_contact(payload: bytes) -> bool:
    for tok in MOVING_LINK_TOKENS:
        if tok in payload:
            return True
    return False


class RealtimeMovingContactWatcher:
    """Incremental reader for contacts.csv + contacts.pbstream (1-to-1 per 1 ms physics tick)."""

    def __init__(self, contact_dir: Path) -> None:
        self.csv_path = Path(contact_dir) / "contacts.csv"
        self.pb_path = Path(contact_dir) / "contacts.pbstream"
        self._csv_fh = None
        self._pb_fh = None

    def poll(self, arm_ns: int) -> Optional[int]:
        """Advance through complete paired (csv line, pbstream packet) records.
        Returns first sim_ns >= arm_ns where a moving arm link is in contact, else None.
        """
        if not self.csv_path.is_file() or not self.pb_path.is_file():
            return None
        if self._csv_fh is None:
            self._csv_fh = self.csv_path.open("r", encoding="utf-8", errors="replace")
        if self._pb_fh is None:
            self._pb_fh = self.pb_path.open("rb")

        while True:
            pb_pos = self._pb_fh.tell()
            hdr = self._pb_fh.read(4)
            if len(hdr) < 4:
                self._pb_fh.seek(pb_pos)
                return None
            (sz,) = struct.unpack("<I", hdr)
            if sz > 16 * 1024 * 1024:
                self._pb_fh.seek(pb_pos)
                return None
            payload = self._pb_fh.read(sz)
            if len(payload) < sz:
                self._pb_fh.seek(pb_pos)
                return None

            csv_pos = self._csv_fh.tell()
            line = self._csv_fh.readline()
            if not line or not line.endswith("\n"):
                self._csv_fh.seek(csv_pos)
                self._pb_fh.seek(pb_pos)
                return None

            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            try:
                sim_ns = int(parts[1])
                cnt = int(parts[2])
            except ValueError:
                continue
            if sim_ns >= arm_ns and cnt > 0 and _packet_has_moving_contact(payload):
                return sim_ns

    def close(self) -> None:
        for fh in (self._csv_fh, self._pb_fh):
            if fh is not None:
                try:
                    fh.close()
                except Exception:
                    pass
        self._csv_fh = None
        self._pb_fh = None


def scan_moving_contacts(contact_dir: Path, arm_ns: int, cutoff_ns: int) -> Tuple[int, Optional[int]]:
    """Offline exact count of moving-link Gazebo contact frames in [arm_ns, cutoff_ns]."""
    csv_path = Path(contact_dir) / "contacts.csv"
    pb_path = Path(contact_dir) / "contacts.pbstream"
    if not csv_path.is_file() or not pb_path.is_file():
        return 0, None
    frames = 0
    first_ns: Optional[int] = None
    with csv_path.open("r", encoding="utf-8", errors="replace") as cfh, pb_path.open("rb") as pfh:
        while True:
            hdr = pfh.read(4)
            if len(hdr) < 4:
                break
            (sz,) = struct.unpack("<I", hdr)
            if sz > 16 * 1024 * 1024:
                break
            payload = pfh.read(sz)
            if len(payload) < sz:
                break
            line = cfh.readline()
            if not line:
                break
            parts = line.strip().split(",")
            if len(parts) < 3:
                continue
            try:
                sim_ns = int(parts[1])
                cnt = int(parts[2])
            except ValueError:
                continue
            if arm_ns <= sim_ns <= cutoff_ns and cnt > 0 and _packet_has_moving_contact(payload):
                frames += 1
                if first_ns is None:
                    first_ns = sim_ns
    return frames, first_ns
