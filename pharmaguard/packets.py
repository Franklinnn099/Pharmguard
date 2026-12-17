"""
Alert packets for the GenAI reasoning stage.

A packet is a folder a vision-language model can read without the pipeline:

    <packet>/frames_4/01.jpg .. 04.jpg    4 evenly spaced frames from the clip around the trigger
    <packet>/frames_8/01.jpg .. 08.jpg    8 evenly spaced frames (same window)
    <packet>/history.json                 structured facts: role, score, verdict level, events with times and zones

Frames are RAW camera frames by default (``packets.frame_source: annotated`` uses the clip's overlays instead).
``write_packet`` is shared by the live pipeline (alerts) and tools/build_packets.py (labelled video segments).
Nothing here touches detection, behaviour or scoring: it only reads what they produced.
"""

import json
import logging
import os
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pharmaguard.config import PacketConfig

logger = logging.getLogger(__name__)

LABELS = ("theft", "normal", "unknown")


def select_even(items: Sequence[Any], n: int) -> List[Any]:
    """``n`` evenly spaced items, first and last included; fewer if there are not enough (never repeats one)."""
    if not items:
        return []
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in dict.fromkeys(idx.tolist())]


def events_json(history: Sequence[Any], zone_types: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """``PersonEvent`` list -> structured events. t_abs = pipeline time (video time for recorded video).
    ``zone`` is the zone's name; ``zone_type`` its type (shelf, counter, staff_area, ...) from ``zone_types``."""
    t0 = history[0].t if history else 0.0
    zt = zone_types or {}
    return [{"t_abs": round(e.t, 3), "t_rel": round(e.t - t0, 3), "kind": e.kind, "zone": e.zone,
             "zone_type": zt.get(e.zone) if e.zone else None, "points": e.points, "detail": e.detail} for e in history]


def build_history(*, packet_id: str, source: str, label: str, frame_source: str, role: str, tracker_id: int,
                  verdict_level: Optional[str], total_score: float, history: Sequence[Any],
                  alert: Optional[Dict[str, Any]], zone_types: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    by_kind: Dict[str, float] = {}
    for e in history:
        by_kind[e.kind] = round(by_kind.get(e.kind, 0.0) + e.points, 3)
    return {"packet_id": packet_id, "source": source, "label": label, "frame_source": frame_source,
            "person": {"tracker_id": tracker_id, "role": role or None},
            "verdict_level": verdict_level, "total_score": round(float(total_score), 3),
            "score_breakdown": by_kind, "events": events_json(history, zone_types), "alert": alert, "frames": {}}


def write_packet(out_dir: str, frames: Sequence[Tuple[float, np.ndarray]], hist: Dict[str, Any],
                 cfg: PacketConfig) -> str:
    """Write ``frames`` (ts, RGB) as frames_<n>/ folders next to history.json. Returns ``out_dir``."""
    hist["frame_count"] = len(frames)                       # frames the window offered (before picking 4 / 8)
    hist["short_segment"] = len(frames) < max(cfg.frame_counts)   # fewer than 8: the 8-frame folder is not full
    for n in cfg.frame_counts:
        picked = select_even(frames, n)
        d = os.path.join(out_dir, f"frames_{n}")
        os.makedirs(d, exist_ok=True)
        hist["frames"][str(n)] = []
        for i, (ts, rgb) in enumerate(picked, 1):
            h, w = rgb.shape[:2]
            if w != cfg.width:
                rgb = cv2.resize(rgb, (cfg.width, max(1, round(h * cfg.width / w))), interpolation=cv2.INTER_AREA)
            name = f"{i:02d}.jpg"
            cv2.imwrite(os.path.join(d, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
            hist["frames"][str(n)].append({"file": f"frames_{n}/{name}", "t": round(ts, 3)})
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    return out_dir


def purge_packets(packets_dir: str, retention_days: float, now: Optional[float] = None) -> int:
    """Delete packet folders whose history.json is older than ``retention_days``. Returns how many were removed."""
    if not os.path.isdir(packets_dir):
        return 0
    cutoff = (time.time() if now is None else now) - retention_days * 86400
    n = 0
    for name in os.listdir(packets_dir):
        d = os.path.join(packets_dir, name)
        h = os.path.join(d, "history.json")
        if os.path.isfile(h) and os.path.getmtime(h) < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


class PacketWriter:
    """Live pipeline side: snapshot the person's facts when the alert is recorded, write the packet when the
    evidence window has closed (worker thread, off the real-time path)."""

    def __init__(self, cfg: PacketConfig, packets_dir: str, source: str = "live",
                 label_for: Optional[Callable[[float], str]] = None, zone_types: Optional[Dict[str, str]] = None):
        self.cfg, self.dir, self.source, self.label_for = cfg, packets_dir, source, label_for
        self.zone_types = zone_types or {}
        self._pending: Dict[str, Dict[str, Any]] = {}

    def snapshot(self, alert: Any, role: str, verdict: Any, ts: float) -> None:
        """Called when the alert is recorded: the ledger may forget the person before the clip window closes."""
        level = verdict.level if verdict is not None else {"ALERT": "ALARM", "WARNING": "REVIEW"}.get(alert.severity)
        hist = build_history(
            packet_id=alert.alert_id, source=self.source,
            label=self.label_for(ts) if self.label_for else "", frame_source=self.cfg.frame_source, role=role,
            tracker_id=alert.tracker_id, verdict_level=level,
            total_score=verdict.score if verdict is not None else alert.score,
            history=verdict.history if verdict is not None else [], zone_types=self.zone_types,
            alert={"alert_id": alert.alert_id, "epoch": alert.epoch_timestamp, "t": round(ts, 3),
                   "severity": alert.severity, "event_type": alert.event_type, "zone": alert.zone_name or None,
                   "title": alert.title, "reason": alert.message, "reasons": list(alert.reasons)})
        self._pending[alert.alert_id] = hist

    def on_frames(self, uid: str, trigger_ts: float, frames: List[Tuple[float, np.ndarray, Optional[bytes]]]) -> None:
        hist = self._pending.pop(uid, None)
        if hist is None:
            return
        use_raw = self.cfg.frame_source == "raw" and all(f[2] is not None for f in frames)
        if self.cfg.frame_source == "raw" and not use_raw:
            logger.warning("Packet %s: raw frames missing, using annotated frames", uid)
        hist["frame_source"] = "raw" if use_raw else "annotated"
        chosen = [(f[0], f[1]) for f in frames]
        if use_raw:   # decode only what is needed
            want = {f[0] for n in self.cfg.frame_counts for f in select_even(frames, n)}
            chosen = [(f[0], cv2.cvtColor(cv2.imdecode(np.frombuffer(f[2], np.uint8), cv2.IMREAD_COLOR),
                                          cv2.COLOR_BGR2RGB) if f[0] in want else f[1]) for f in frames]
        write_packet(os.path.join(self.dir, uid), chosen, hist, self.cfg)
