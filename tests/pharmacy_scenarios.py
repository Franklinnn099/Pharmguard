"""
Scripted multi-person scenes for the pharmacy rules (640x480 frame, any frame rate).

Each actor is a skeleton standing at a horizontal position ``cx`` whose wrists can be put anywhere. A script is a list
of ``Seg`` (duration in SECONDS, so the same script runs at 5, 9 or 15 fps). Actors can be absent (not yet arrived,
or gone: then the tracker reports them lost).

Standing skeleton at (cx, top=80): shoulders (cx±35, 150), elbows (cx±42, 245), hips (cx±25, 290),
knees (cx±22, 370), ankles (cx±22, 450); resting wrists (cx±45, 355). Box = keypoint extent padded.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pharmaguard.behavior import BehaviorEvent, BehaviorEventType, PharmacyBehaviorAnalyzer
from pharmaguard.config import BehaviorConfig, PersonScoreConfig, PharmacyConfig, ShelfZone
from pharmaguard.person_score import PersonScoreEngine
from pharmaguard.pharmacy import PharmacyRules
from pharmaguard.tracker import TrackedPerson, TrackingResult

W, H = 640, 480
Pt = Tuple[float, float]


def zone(name: str, ztype: str, x1: float, y1: float, x2: float, y2: float) -> ShelfZone:
    """Rectangular zone from PIXEL corners (converted to normalised)."""
    return ShelfZone(name=name, zone_type=ztype, polygon_normalized=[
        [x1 / W, y1 / H], [x2 / W, y1 / H], [x2 / W, y2 / H], [x1 / W, y2 / H]])


def skeleton(cx: float, lw: Optional[Pt] = None, rw: Optional[Pt] = None, crouch: bool = False,
             lying: bool = False) -> np.ndarray:
    kp = np.zeros((17, 3), np.float32)
    if lying:   # body along the floor, head to the left
        kp[0] = (cx - 160, 430, 0.9)
        kp[5], kp[6] = (cx - 110, 420, 0.9), (cx - 110, 440, 0.9)
        kp[11], kp[12] = (cx + 30, 420, 0.9), (cx + 30, 440, 0.9)
        kp[13], kp[14] = (cx + 110, 420, 0.9), (cx + 110, 440, 0.9)
        kp[15], kp[16] = (cx + 180, 420, 0.9), (cx + 180, 440, 0.9)
        kp[9], kp[10] = (cx - 40, 415, 0.9), (cx - 40, 445, 0.9)
        return kp
    dy = 110 if crouch else 0          # crouching: torso drops, knees stay low
    kp[0] = (cx, 100 + dy, 0.9)
    kp[5], kp[6] = (cx - 35, 150 + dy, 0.95), (cx + 35, 150 + dy, 0.95)
    kp[7], kp[8] = (cx - 42, 245 + dy, 0.9), (cx + 42, 245 + dy, 0.9)
    kp[11], kp[12] = (cx - 25, 290 + dy, 0.9), (cx + 25, 290 + dy, 0.9)
    kp[13], kp[14] = (cx - 22, 370 + (60 if crouch else 0), 0.9), (cx + 22, 370 + (60 if crouch else 0), 0.9)
    kp[15], kp[16] = (cx - 22, 450, 0.9), (cx + 22, 450, 0.9)
    kp[9] = (*(lw or (cx - 45, 355 + dy)), 0.9)
    kp[10] = (*(rw or (cx + 45, 355 + dy)), 0.9)
    return kp


def box_of(kp: np.ndarray) -> np.ndarray:
    vis = kp[kp[:, 2] > 0.3][:, :2]
    return np.array([vis[:, 0].min() - 15, vis[:, 1].min() - 25, vis[:, 0].max() + 15,
                     min(H - 1, vis[:, 1].max() + 10)], np.float32)


@dataclass
class Seg:
    dur: float                       # seconds
    to: Optional[float] = None       # walk to this cx during the segment (None = stay)
    lw: Optional[Pt] = None          # absolute left wrist (None = resting)
    rw: Optional[Pt] = None          # absolute right wrist
    present: bool = True             # False = not in view
    crouch: bool = False
    lying: bool = False
    rel: bool = False                # lw / rw are offsets from the body centre (x) instead of absolute points


@dataclass
class Actor:
    tid: int
    cx: float
    script: List[Seg]
    bag: bool = False                # carries a bag at (cx+60..cx+150, 250..360)

    def states(self, fps: float) -> List[Optional[Tuple[np.ndarray, np.ndarray, float]]]:
        """Per frame: (keypoints, box, cx) or None when absent."""
        out, cx = [], self.cx
        for s in self.script:
            n = max(1, int(round(s.dur * fps)))
            start = cx
            for i in range(n):
                if s.to is not None:
                    cx = start + (s.to - start) * (i + 1) / n
                if not s.present:
                    out.append(None)
                    continue
                lw, rw = s.lw, s.rw
                if s.rel:
                    lw = (cx + lw[0], lw[1]) if lw else None
                    rw = (cx + rw[0], rw[1]) if rw else None
                kp = skeleton(cx, lw, rw, s.crouch, s.lying)
                out.append((kp, box_of(kp), cx))
        return out


def bag_at(cx: float) -> np.ndarray:
    return np.array([cx + 60, 250, cx + 150, 360], np.float32)


@dataclass
class Scene:
    events: List[BehaviorEvent] = field(default_factory=list)
    roles: Dict[int, List[Tuple[float, str]]] = field(default_factory=dict)   # tid -> [(t, role)] changes
    analyzer: Optional[PharmacyBehaviorAnalyzer] = None
    rules: Optional[PharmacyRules] = None
    scored: List[BehaviorEvent] = field(default_factory=list)   # what the per-person score engine passed on
    engine: Optional[PersonScoreEngine] = None

    def verdicts(self, tid: Optional[int] = None) -> List[BehaviorEvent]:
        """REVIEW / ALARM raised by the per-person score (what reaches the AlertManager)."""
        return [e for e in self.scored if e.event_type in (BehaviorEventType.SUSPICION_REVIEW,
                BehaviorEventType.SUSPICION_ALERT) and (tid is None or e.tracker_id == tid)]

    def of(self, etype: BehaviorEventType, tid: Optional[int] = None) -> List[BehaviorEvent]:
        return [e for e in self.events if e.event_type == etype and (tid is None or e.tracker_id == tid)]

    def alerts(self, tid: Optional[int] = None) -> List[BehaviorEvent]:
        return [e for e in self.events if e.severity in ("WARNING", "ALERT") and (tid is None or e.tracker_id == tid)]

    def role_at(self, tid: int, t: float) -> str:
        role = ""
        for when, r in self.roles.get(tid, []):
            if when <= t + 1e-9:
                role = r
        return role


def run_scene(actors: Sequence[Actor], zones: List[ShelfZone], fps: float = 9.0,
              pharmacy: Optional[PharmacyConfig] = None, behavior: Optional[BehaviorConfig] = None,
              static_bags: Sequence[np.ndarray] = (), tail: float = 2.0,
              on_frame: Optional[Callable[[float, "Scene"], None]] = None,
              score: Optional[PersonScoreConfig] = None) -> Scene:
    """Drive the behaviour engine + pharmacy rules frame by frame, like the pipeline does. With ``score``, the
    per-person score engine also runs (no image: appearance re-link is off) and its output goes to ``scene.scored``."""
    analyzer = PharmacyBehaviorAnalyzer(zones, behavior or BehaviorConfig())
    rules = PharmacyRules(zones, pharmacy or PharmacyConfig())
    analyzer.paid_at = rules.paid_within_grace
    scene = Scene(analyzer=analyzer, rules=rules)
    if score is not None:
        scene.engine = PersonScoreEngine(zones, score)
    plans = {a.tid: (a, a.states(fps)) for a in actors}
    n = max(len(p) for _, p in plans.values()) + int(tail * fps)
    persons: Dict[int, TrackedPerson] = {}
    for i in range(n):
        t = i / fps
        bags, lost = list(static_bags), []
        for tid, (actor, states) in plans.items():
            st = states[i] if i < len(states) else None
            if st is None:
                if tid in persons:
                    lost.append(tid)
                    del persons[tid]
                continue
            kp, box, cx = st
            p = persons.get(tid) or TrackedPerson(tracker_id=tid, current_box=box, confidence=0.9, centroid=(0, 0))
            p.current_box, p.keypoints, p.frames_lost = box, kp, 0
            persons[tid] = p
            if actor.bag:
                bags.append(bag_at(cx))
        res = TrackingResult(tracked_persons=dict(persons), active_ids=list(persons), new_ids=[], lost_ids=lost)
        beh = analyzer.analyze(res, W, H, timestamp=t, bag_boxes=bags)
        scene.events += beh
        rule_ev = rules.update(res, W, H, t, analyzer=analyzer, behavior_events=beh, bag_boxes=bags)
        scene.events += rule_ev
        if scene.engine is not None:
            scene.scored += scene.engine.update(res, None, W, H, t, list(beh) + list(rule_ev))
        for tid in persons:
            r = rules.role(tid)
            hist = scene.roles.setdefault(tid, [])
            if not hist or hist[-1][1] != r:
                hist.append((t, r))
        if on_frame:
            on_frame(t, scene)
    return scene
