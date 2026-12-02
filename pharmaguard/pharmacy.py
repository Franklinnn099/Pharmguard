"""
Pharmacy layout rules for PharmaGuard: roles (staff / customer) and counter transactions from typed zones.

Runs after ``PharmacyBehaviorAnalyzer`` on every frame and reuses its per-person hand observations. Shelf contact and
grab-and-conceal stay in ``behavior.py``; this module handles the areas a pharmacy adds (counter, staff area, cash
drawer, controlled cabinet, exit).

Roles
  * A person becomes STAFF after ``staff_after_sec`` in a staff_area zone, unless they were seen as a customer first
    (anywhere outside the staff area). Staff keep the role for the life of the track.
  * Everyone seen outside the staff area is a CUSTOMER. A new track that has only ever been in the staff area, for
    less than ``staff_after_sec``, is PENDING (shown as "staff?").

Transactions (one state machine per customer; information only, they never raise alerts)
    customer at the counter + staff in the staff area
      -> HANDOVER  a customer wrist and a staff wrist meet over the counter (``handover_max_dist`` of the frame width,
                   held ``handover_hold_sec``)
      -> PAYMENT   that staff member's wrist enters the cash drawer within ``payment_window_sec``
      -> CHANGE    (optional) the staff wrist comes back to the counter within ``change_window_sec``
    The transaction completes at CHANGE, when the change window runs out, or when the customer leaves the counter after
    PAYMENT; the customer is then PAID. A handover with no drawer step in time is ABANDONED (e.g. a card payment).

All timing uses the FRAME timestamp (live clock or video time), never frame counts.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pharmaguard.behavior import BehaviorEvent, BehaviorEventType as E, PharmacyBehaviorAnalyzer
from pharmaguard.config import PharmacyConfig, ShelfZone
from pharmaguard.interaction import box_overlap_fraction_with_polygon, point_in_polygon
from pharmaguard.tracker import TrackingResult

ROLE_PENDING, ROLE_CUSTOMER, ROLE_STAFF = "pending", "customer", "staff"
ROLE_LABELS = {ROLE_PENDING: "staff?", ROLE_CUSTOMER: "customer", ROLE_STAFF: "staff"}
HANDOVER, PAYMENT, CHANGE, PAID = "HANDOVER", "PAYMENT", "CHANGE", "PAID"

Point = Tuple[float, float]


@dataclass
class Held:
    """A debounced yes/no: the raw value must hold for ``sec`` before it flips. ``update`` returns 'enter' / 'exit'
    on the frame it flips, else None."""
    on: bool = False
    since: Optional[float] = None

    def update(self, raw: bool, now: float, sec: float) -> Optional[str]:
        if raw == self.on:
            self.since = None
            return None
        if self.since is None:
            self.since = now
        if now - self.since >= sec:
            self.on, self.since = raw, None
            return "enter" if raw else "exit"
        return None


@dataclass
class Transaction:
    staff: int
    stage: str
    handover_t: float
    zone: str
    payment_t: Optional[float] = None


@dataclass
class TrackState:
    role: str = ROLE_PENDING
    staff_area_since: Optional[float] = None
    at_counter: Held = field(default_factory=Held)          # customer: body at the counter (customer side)
    hand_in_drawer: Held = field(default_factory=Held)      # staff: a wrist in the cash drawer
    hand_on_counter: Held = field(default_factory=Held)     # staff: a wrist over the counter
    handover_since: Dict[int, float] = field(default_factory=dict)   # customer: staff tid -> wrists close since
    txn: Optional[Transaction] = None                       # customer's transaction in progress
    paid_at: Optional[float] = None                          # customer: when their last transaction completed


class PharmacyRules:
    """Per-track roles and counter transactions over typed zones."""

    def __init__(self, zones: List[ShelfZone], config: Optional[PharmacyConfig] = None):
        self.zones = zones
        self.config = config or PharmacyConfig()
        self.tracks: Dict[int, TrackState] = {}

    def reset(self) -> None:
        self.tracks.clear()

    # ------------------------------------------------------------------ views
    def role(self, tid: int) -> str:
        """'staff', 'customer', 'pending' or '' (unknown track)."""
        tr = self.tracks.get(tid)
        return tr.role if tr is not None else ""

    def role_label(self, tid: int) -> str:
        return ROLE_LABELS.get(self.role(tid), "")

    def transaction_stage(self, tid: int) -> str:
        """Customer: their stage, or PAID after a completed sale. Staff: the stage of the sale they are serving."""
        tr = self.tracks.get(tid)
        if tr is None:
            return ""
        if tr.txn is not None:
            return tr.txn.stage
        for other in self.tracks.values():
            if other.txn is not None and other.txn.staff == tid:
                return other.txn.stage
        return PAID if tr.paid_at is not None else ""

    def transactions(self) -> List[Tuple[int, int, str]]:
        """Sales in progress: (customer tid, staff tid, stage)."""
        return [(tid, tr.txn.staff, tr.txn.stage) for tid, tr in self.tracks.items() if tr.txn is not None]

    def is_paid(self, tid: int) -> bool:
        tr = self.tracks.get(tid)
        return tr is not None and tr.paid_at is not None

    # ------------------------------------------------------------------ geometry
    def _polys(self, zone_type: str, w: int, h: int) -> List[Tuple[str, np.ndarray]]:
        return [(z.name, np.array([[p[0] * w, p[1] * h] for p in z.polygon_normalized], np.float32))
                for z in self.zones if z.zone_type == zone_type]

    def _in_area(self, box: np.ndarray, polys: Sequence[Tuple[str, np.ndarray]]) -> Optional[str]:
        for name, p in polys:
            if box_overlap_fraction_with_polygon(box, p) >= self.config.area_min_overlap:
                return name
        return None

    @staticmethod
    def _point_in(pt: Point, polys: Sequence[Tuple[str, np.ndarray]]) -> Optional[str]:
        for name, p in polys:
            if point_in_polygon(pt, p):
                return name
        return None

    # ------------------------------------------------------------------ main
    def update(self, tracking_result: TrackingResult, frame_width: int, frame_height: int, timestamp: float,
               analyzer: Optional[PharmacyBehaviorAnalyzer] = None) -> List[BehaviorEvent]:
        """Advance every track by one frame. ``analyzer`` supplies the wrists it observed this frame."""
        now = float(timestamp)
        cfg = self.config
        events: List[BehaviorEvent] = []
        staff_polys = self._polys("staff_area", frame_width, frame_height)
        counter_polys = self._polys("counter", frame_width, frame_height)
        drawer_polys = self._polys("cash_drawer", frame_width, frame_height)

        wrists: Dict[int, List[Point]] = {}
        in_staff_area: Dict[int, bool] = {}
        for tid, person in tracking_result.tracked_persons.items():
            tr = self.tracks.setdefault(tid, TrackState())
            if person.frames_lost > 0:
                continue                                   # unseen: no new evidence
            in_staff_area[tid] = bool(staff_polys) and self._in_area(person.current_box, staff_polys) is not None
            self._update_role(tr, in_staff_area[tid], bool(staff_polys), now)
            view = analyzer.person_view(tid) if analyzer is not None else None
            wrists[tid] = [h.point for h in (view.hands if view else []) if h.point is not None]
            if tr.role == ROLE_CUSTOMER:
                at = counter_polys and self._in_area(person.current_box, counter_polys) is not None
                tr.at_counter.update(bool(at), now, cfg.counter_leave_sec if tr.at_counter.on else cfg.wrist_debounce_sec)

        staff_ids = [t for t in wrists if self.tracks[t].role == ROLE_STAFF and in_staff_area.get(t)]
        customer_ids = [t for t in wrists if self.tracks[t].role == ROLE_CUSTOMER]

        self._detect_handovers(customer_ids, staff_ids, wrists, counter_polys, frame_width, now, events)
        for sid in (t for t in wrists if self.tracks[t].role == ROLE_STAFF):
            st = self.tracks[sid]
            in_drawer = self._point_in_any(wrists[sid], drawer_polys)
            if st.hand_in_drawer.update(in_drawer is not None, now, cfg.wrist_debounce_sec) == "enter":
                self._on_drawer(sid, in_drawer, now, events)
            on_counter = self._point_in_any(wrists[sid], counter_polys)
            if st.hand_on_counter.update(on_counter is not None, now, cfg.wrist_debounce_sec) == "enter":
                self._on_counter_return(sid, now, events)
        self._expire(now, events)

        for tid in tracking_result.lost_ids:
            tr = self.tracks.pop(tid, None)
            if tr is not None and tr.txn is not None:
                self._finish(tid, tr, now, events, left=True)
        return events

    def _point_in_any(self, pts: List[Point], polys) -> Optional[str]:
        for pt in pts:
            name = self._point_in(pt, polys)
            if name:
                return name
        return None

    # ------------------------------------------------------------------ roles
    def _update_role(self, tr: TrackState, in_staff_area: bool, has_staff_area: bool, now: float) -> None:
        if tr.role == ROLE_STAFF:
            return                                         # staff is kept for the life of the track
        if not has_staff_area:
            tr.role = ROLE_CUSTOMER                        # no staff area drawn: nobody can be staff
        elif in_staff_area:
            if tr.role == ROLE_PENDING:
                if tr.staff_area_since is None:
                    tr.staff_area_since = now
                if now - tr.staff_area_since >= self.config.staff_after_sec:
                    tr.role = ROLE_STAFF
        else:
            tr.role, tr.staff_area_since = ROLE_CUSTOMER, None   # seen on the customer side: customer for life

    # ------------------------------------------------------------------ transactions
    def _event(self, etype: E, tid: int, zone: str, now: float, text: str) -> BehaviorEvent:
        return BehaviorEvent(etype, tid, zone, now, description=text, severity="INFO")

    def _detect_handovers(self, customers, staff, wrists, counter_polys, width, now, events) -> None:
        cfg = self.config
        limit = cfg.handover_max_dist * width
        for cid in customers:
            ct = self.tracks[cid]
            if not ct.at_counter.on or (ct.txn is not None):
                ct.handover_since.clear()
                continue
            for sid in staff:
                meet = None
                for a in wrists[cid]:
                    for b in wrists[sid]:
                        if np.hypot(a[0] - b[0], a[1] - b[1]) <= limit:
                            zone = self._point_in(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), counter_polys)
                            if zone:
                                meet = zone
                if meet is None:
                    ct.handover_since.pop(sid, None)
                    continue
                since = ct.handover_since.setdefault(sid, now)
                if now - since >= cfg.handover_hold_sec:
                    ct.handover_since.clear()
                    ct.txn = Transaction(staff=sid, stage=HANDOVER, handover_t=now, zone=meet)
                    events.append(self._event(E.TRANSACTION_HANDOVER, cid, meet, now,
                                              f"Transaction: customer #{cid} and staff #{sid} hands met over {meet}."))
                    break

    def _on_drawer(self, sid: int, drawer: str, now: float, events) -> None:
        # The staff member's most recent handover still waiting for payment.
        waiting = [(tr.txn.handover_t, cid, tr) for cid, tr in self.tracks.items()
                   if tr.txn is not None and tr.txn.staff == sid and tr.txn.stage == HANDOVER
                   and now - tr.txn.handover_t <= self.config.payment_window_sec]
        if not waiting:
            return
        _, cid, tr = max(waiting, key=lambda w: w[0])
        tr.txn.stage, tr.txn.payment_t = PAYMENT, now
        events.append(self._event(E.TRANSACTION_PAYMENT, cid, drawer, now,
                                  f"Transaction: staff #{sid} hand in {drawer} "
                                  f"{now - tr.txn.handover_t:.1f}s after the handover with customer #{cid}."))

    def _on_counter_return(self, sid: int, now: float, events) -> None:
        for cid, tr in self.tracks.items():
            if tr.txn is not None and tr.txn.staff == sid and tr.txn.stage == PAYMENT:
                tr.txn.stage = CHANGE
                events.append(self._event(E.TRANSACTION_CHANGE, cid, tr.txn.zone, now,
                                          f"Transaction: staff #{sid} hand back at the counter (change)."))
                self._finish(cid, tr, now, events)
                return

    def _expire(self, now: float, events) -> None:
        cfg = self.config
        for cid, tr in self.tracks.items():
            t = tr.txn
            if t is None:
                continue
            if t.stage == HANDOVER and now - t.handover_t > cfg.payment_window_sec:
                events.append(self._event(E.TRANSACTION_ABANDONED, cid, t.zone, now,
                                          f"Transaction: handover between customer #{cid} and staff #{t.staff}, "
                                          f"but no cash drawer step within {cfg.payment_window_sec:.0f}s."))
                tr.txn = None
            elif t.stage == PAYMENT and (now - t.payment_t > cfg.change_window_sec or not tr.at_counter.on):
                self._finish(cid, tr, now, events)

    def _finish(self, cid: int, tr: TrackState, now: float, events, left: bool = False) -> None:
        t = tr.txn
        tr.txn = None
        if t.stage == HANDOVER:          # customer left before any payment step
            events.append(self._event(E.TRANSACTION_ABANDONED, cid, t.zone, now,
                                      f"Transaction: customer #{cid} left after the handover, before any cash "
                                      f"drawer step."))
            return
        tr.paid_at = now
        how = "with change" if t.stage == CHANGE else ("customer left the counter" if left or not tr.at_counter.on
                                                        else "no change given")
        events.append(self._event(E.TRANSACTION_COMPLETED, cid, t.zone, now,
                                  f"Transaction completed: customer #{cid} paid (staff #{t.staff}, {how})."))
