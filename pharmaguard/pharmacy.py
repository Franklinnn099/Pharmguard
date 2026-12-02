"""
Pharmacy layout rules for PharmaGuard: roles (staff / customer) from typed zones.

Runs after ``PharmacyBehaviorAnalyzer`` on every frame and reuses its per-person hand observations. Shelf contact and
grab-and-conceal stay in ``behavior.py``; this module handles the areas a pharmacy adds (counter, staff area, cash
drawer, controlled cabinet, exit).

Roles
  * A person becomes STAFF after ``staff_after_sec`` in a staff_area zone, unless they were seen as a customer first
    (anywhere outside the staff area). Staff keep the role for the life of the track.
  * Everyone seen outside the staff area is a CUSTOMER. A new track that has only ever been in the staff area, for
    less than ``staff_after_sec``, is PENDING (shown as "staff?").

All timing uses the FRAME timestamp (live clock or video time), never frame counts.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from pharmaguard.config import PharmacyConfig, ShelfZone
from pharmaguard.interaction import box_overlap_fraction_with_polygon
from pharmaguard.tracker import TrackingResult

ROLE_PENDING, ROLE_CUSTOMER, ROLE_STAFF = "pending", "customer", "staff"
ROLE_LABELS = {ROLE_PENDING: "staff?", ROLE_CUSTOMER: "customer", ROLE_STAFF: "staff"}


@dataclass
class TrackRole:
    role: str = ROLE_PENDING
    staff_area_since: Optional[float] = None


class PharmacyRules:
    """Per-track roles over typed zones (later steps add transactions and the staff / customer rules)."""

    def __init__(self, zones: List[ShelfZone], config: Optional[PharmacyConfig] = None):
        self.zones = zones
        self.config = config or PharmacyConfig()
        self.tracks: Dict[int, TrackRole] = {}

    def reset(self) -> None:
        self.tracks.clear()

    def role(self, tid: int) -> str:
        """'staff', 'customer', 'pending' or '' (unknown track / no staff area drawn)."""
        tr = self.tracks.get(tid)
        return tr.role if tr is not None else ""

    def role_label(self, tid: int) -> str:
        return ROLE_LABELS.get(self.role(tid), "")

    def _polys(self, zone_type: str, w: int, h: int) -> List[np.ndarray]:
        return [np.array([[p[0] * w, p[1] * h] for p in z.polygon_normalized], np.float32)
                for z in self.zones if z.zone_type == zone_type]

    def _in_area(self, box: np.ndarray, polys: List[np.ndarray]) -> bool:
        return any(box_overlap_fraction_with_polygon(box, p) >= self.config.area_min_overlap for p in polys)

    def update(self, tracking_result: TrackingResult, frame_width: int, frame_height: int,
               timestamp: float) -> list:
        """Advance every track by one frame. Returns rule events (none yet: roles only)."""
        now = float(timestamp)
        staff_polys = self._polys("staff_area", frame_width, frame_height)
        for tid, person in tracking_result.tracked_persons.items():
            tr = self.tracks.setdefault(tid, TrackRole())
            if person.frames_lost > 0 or tr.role == ROLE_STAFF:
                continue                                   # unseen: no new evidence; staff is kept for life
            if not staff_polys:
                tr.role = ROLE_CUSTOMER                    # no staff area drawn: nobody can be staff
                continue
            if self._in_area(person.current_box, staff_polys):
                if tr.role == ROLE_PENDING:
                    if tr.staff_area_since is None:
                        tr.staff_area_since = now
                    if now - tr.staff_area_since >= self.config.staff_after_sec:
                        tr.role = ROLE_STAFF
            else:
                tr.role, tr.staff_area_since = ROLE_CUSTOMER, None   # seen on the customer side: customer for life
        for tid in tracking_result.lost_ids:
            self.tracks.pop(tid, None)
        return []
