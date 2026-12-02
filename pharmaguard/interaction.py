"""
Per-frame interaction geometry for PharmaGuard (stateless).

Turns a tracked person's pose keypoints into hand observations:
  * which shelf zone (if any) each wrist is inside,
  * whether a wrist is in the person's waist/pocket region (disc around a hip keypoint),
  * whether a wrist is inside a bag carried by / next to this person.

Temporal reasoning (debouncing, sequences, scoring) lives in ``behavior.py``.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from pharmaguard.config import BehaviorConfig, ShelfZone, ZoneTestConfig
from pharmaguard.detector import (KP_L_ANKLE, KP_L_ELBOW, KP_L_HIP, KP_L_KNEE, KP_L_SHOULDER, KP_L_WRIST,
                                  KP_R_ANKLE, KP_R_ELBOW, KP_R_HIP, KP_R_KNEE, KP_R_SHOULDER, KP_R_WRIST)
from pharmaguard.tracker import TrackedPerson

Point = Tuple[float, float]


@dataclass
class HandObservation:
    side: str                       # "L" or "R" (person's own left/right, COCO convention)
    point: Optional[Point]          # None if the wrist keypoint is not confidently visible
    confidence: float
    shelf_zone: Optional[str] = None
    in_zone_raw: Optional[str] = None   # zone containing the wrist before torso exclusion (diagnostics)
    in_pocket: bool = False
    in_bag: bool = False
    # Wrist position accepted for the pocket/bag test only (lower confidence: a hand going INTO a pocket
    # or bag is partly hidden, so the pose model's wrist confidence drops). None if below even that.
    reach_point: Optional[Point] = None

    @property
    def visible(self) -> bool:
        return self.point is not None


@dataclass
class PersonObservation:
    tracker_id: int
    box: np.ndarray
    has_pose: bool
    hands: List[HandObservation] = field(default_factory=list)
    # Shelves the person is AT (presence, not contact): the foot point is in front of the shelf (under its
    # horizontal span, at or below its top edge) or inside it, or a wrist is in it. Never the whole box.
    # Contact itself is per hand (HandObservation.shelf_zone, wrists only).
    near_zones: List[str] = field(default_factory=list)
    foot: Optional[Point] = None                          # presence point (ankles, else box bottom-centre)
    ignored: bool = False                                 # foot point in an 'ignore' zone: no zone events at all
    foot_source: str = ""                                 # "ankles" | "box" (debug overlay)
    pocket_centers: List[Point] = field(default_factory=list)
    pocket_radius: float = 0.0
    # Pocket regions as boxes [x1, y1, x2, y2] in pixels (one per visible hip), for the test and the overlay.
    pocket_boxes: List[np.ndarray] = field(default_factory=list)
    torso_box: Optional[np.ndarray] = None
    bag_boxes: List[np.ndarray] = field(default_factory=list)
    hips_visible: bool = False


def zone_polygons_px(zones: Sequence[ShelfZone], width: int, height: int) -> Dict[str, np.ndarray]:
    return {
        z.name: np.array([[p[0] * width, p[1] * height] for p in z.polygon_normalized], dtype=np.float32)
        for z in zones
    }


def point_in_polygon(pt: Point, poly: np.ndarray) -> bool:
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


def box_overlap_fraction_with_polygon(box: np.ndarray, poly: np.ndarray, samples: int = 7) -> float:
    """Fraction of a grid of points inside ``box`` that fall in ``poly`` (cheap area-overlap estimate)."""
    xs = np.linspace(box[0], box[2], samples)
    ys = np.linspace(box[1], box[3], samples)
    inside = sum(point_in_polygon((x, y), poly) for x in xs for y in ys)
    return inside / float(samples * samples)


def foot_point(box: np.ndarray, kps: Optional[np.ndarray], min_conf: float) -> Tuple[Point, str]:
    """Where the person stands: midpoint of the visible ankles, else the bottom-centre of their box."""
    if kps is not None:
        ankles = [(float(kps[i][0]), float(kps[i][1])) for i in (KP_L_ANKLE, KP_R_ANKLE) if kps[i][2] >= min_conf]
        if ankles:
            return (sum(a[0] for a in ankles) / len(ankles), sum(a[1] for a in ankles) / len(ankles)), "ankles"
    return (float(box[0] + box[2]) / 2.0, float(box[3])), "box"


def ignore_polygons(zones: Sequence[ShelfZone], width: int, height: int) -> List[np.ndarray]:
    """'ignore' (walkway) zones: no events at all for a hand or foot inside them (TECHNICAL_DECISIONS §28)."""
    return list(zone_polygons_px([z for z in zones if z.zone_type == "ignore"], width, height).values())


def in_any(pt: Optional[Point], polys: Sequence[np.ndarray]) -> bool:
    return pt is not None and any(point_in_polygon(pt, p) for p in polys)


def in_front_of(foot: Point, poly: np.ndarray) -> bool:
    """Standing at a shelf: the foot point is inside it, or on the floor in front of it (under its horizontal span,
    at or below its top edge). A camera facing the shelf sees the shopper's feet below the shelf front."""
    if point_in_polygon(foot, poly):
        return True
    return float(poly[:, 0].min()) <= foot[0] <= float(poly[:, 0].max()) and foot[1] >= float(poly[:, 1].min())


def _kp(kps: np.ndarray, idx: int, min_conf: float) -> Optional[Point]:
    x, y, c = kps[idx]
    return (float(x), float(y)) if c >= min_conf else None


def _expand(box: np.ndarray, frac: float) -> np.ndarray:
    w, h = box[2] - box[0], box[3] - box[1]
    return np.array([box[0] - w * frac, box[1] - h * frac, box[2] + w * frac, box[3] + h * frac], np.float32)


def _in_box(pt: Point, box: np.ndarray) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def _arm_straight(kps: np.ndarray, s_idx: int, e_idx: int, wrist: Point, min_conf: float,
                  straight_deg: float) -> bool:
    """True if shoulder-elbow-wrist is (nearly) a straight line: a hanging arm, not a hand in a pocket.
    False when the shoulder or elbow is not visible (then the arm shape is unknown and not used)."""
    sh, el = _kp(kps, s_idx, min_conf), _kp(kps, e_idx, min_conf)
    if sh is None or el is None:
        return False
    a = np.array(sh) - np.array(el)
    b = np.array(wrist) - np.array(el)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1.0 or nb < 1.0:
        return False
    ang = float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))
    return ang >= straight_deg


def bags_for_person(person_box: np.ndarray, bag_boxes: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Bags overlapping the person's box (expanded 25%): carried or set down right beside them."""
    region = _expand(person_box, 0.25)
    out = []
    for b in bag_boxes:
        if b[0] < region[2] and b[2] > region[0] and b[1] < region[3] and b[3] > region[1]:
            out.append(b)
    return out


def observe_person(person: TrackedPerson, zone_polys: Dict[str, np.ndarray],
                   bag_boxes: Sequence[np.ndarray], cfg: BehaviorConfig,
                   zt: Optional[ZoneTestConfig] = None,
                   ignore: Sequence[np.ndarray] = ()) -> PersonObservation:
    """``zone_polys`` are CONTACT zones (shelves): only wrists can touch them. Being 'near' one means a wrist or the
    foot point is inside it - never the whole person box (a large zone would otherwise catch everyone)."""
    zt = zt or ZoneTestConfig()
    box = person.current_box
    obs = PersonObservation(tracker_id=person.tracker_id, box=box, has_pose=person.keypoints is not None)
    obs.foot, obs.foot_source = foot_point(box, person.keypoints, zt.foot_keypoint_min_conf)
    if in_any(obs.foot, ignore):                 # standing in a walkway / ignore zone: hands and feet count for nothing
        obs.ignored = True
        obs.hands = [HandObservation(side=s, point=None, confidence=0.0) for s in ("L", "R")]
        return obs
    obs.near_zones = [name for name, poly in zone_polys.items() if in_front_of(obs.foot, poly)]
    if person.keypoints is None:
        return obs

    kps = person.keypoints
    mc = cfg.keypoint_min_conf
    # Torso length for scale: shoulder midpoint to hip midpoint; fall back to box height.
    shoulders = [p for p in (_kp(kps, KP_L_SHOULDER, mc), _kp(kps, KP_R_SHOULDER, mc)) if p]
    hips = [p for p in (_kp(kps, KP_L_HIP, mc), _kp(kps, KP_R_HIP, mc)) if p]
    if shoulders and hips:
        sm = np.mean(shoulders, axis=0)
        hm = np.mean(hips, axis=0)
        torso = float(np.linalg.norm(sm - hm))
    else:
        torso = 0.0
    if torso < 1.0:
        torso = 0.35 * float(box[3] - box[1])
    # Torso exclusion box: hands held in front of the body are not "in the shelf" behind it.
    body = shoulders + hips
    if body:
        bx = [p[0] for p in body]
        by = [p[1] for p in body]
        m = cfg.torso_exclusion_torso * torso
        # The column reaches down to the knees (or 0.8 torso below the hips): a hand hanging relaxed at the side is
        # never shelf contact, however large the shelf zone is drawn (TECHNICAL_DECISIONS §27).
        knees = [p for p in (_kp(kps, KP_L_KNEE, mc), _kp(kps, KP_R_KNEE, mc)) if p]
        bottom = max(p[1] for p in knees) if knees else (max(p[1] for p in hips) + 0.8 * torso if hips
                                                          else max(by) + 0.5 * m)
        obs.torso_box = np.array([min(bx) - m, min(by) - 0.5 * m, max(bx) + m, max(bottom, max(by) + 0.5 * m)],
                                 np.float32)
    # Pocket regions only where hips are actually detected (never invented). The hip threshold is a little
    # lower than for other joints: hips are often partly covered by clothing / a hand going into a pocket.
    pocket_hips = [p for p in (_kp(kps, KP_L_HIP, cfg.hip_min_conf), _kp(kps, KP_R_HIP, cfg.hip_min_conf)) if p]
    obs.pocket_centers = pocket_hips
    obs.hips_visible = bool(pocket_hips)
    obs.pocket_radius = cfg.pocket_radius_torso * torso
    obs.pocket_boxes = [np.array([c[0] - obs.pocket_radius, c[1] - cfg.pocket_max_above_hip_torso * torso,
                                  c[0] + obs.pocket_radius, c[1] + cfg.pocket_max_below_hip_torso * torso], np.float32)
                        for c in pocket_hips]
    obs.bag_boxes = [_expand(b, cfg.bag_box_expand) for b in bags_for_person(box, bag_boxes)]

    for side, idx, e_idx, s_idx in (("L", KP_L_WRIST, KP_L_ELBOW, KP_L_SHOULDER),
                                    ("R", KP_R_WRIST, KP_R_ELBOW, KP_R_SHOULDER)):
        conf = float(kps[idx][2])
        pt = _kp(kps, idx, zt.contact_keypoint_min_conf)
        reach = pt or _kp(kps, idx, cfg.pocket_wrist_min_conf)
        if in_any(reach, ignore):                # a hand inside an ignore zone counts for nothing
            pt = reach = None
        hand = HandObservation(side=side, point=pt, confidence=conf, reach_point=reach)
        if pt is not None:
            for name, poly in zone_polys.items():
                if point_in_polygon(pt, poly):
                    hand.in_zone_raw = name
                    if name not in obs.near_zones:
                        obs.near_zones.append(name)
                    if obs.torso_box is None or not _in_box(pt, obs.torso_box):
                        hand.shelf_zone = name
                    break
        if reach is not None:
            in_region = any(_in_box(reach, b) for b in obs.pocket_boxes)
            hand.in_pocket = in_region and not _arm_straight(kps, s_idx, e_idx, reach, mc, cfg.pocket_straight_arm_deg)
            hand.in_bag = any(_in_box(reach, b) for b in obs.bag_boxes)
        obs.hands.append(hand)
    return obs
