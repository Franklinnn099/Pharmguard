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

Customer rules (each fires ONCE per person at its configured level: "off" / "REVIEW" / "ALARM")
  * exit without paying: shelf -> bag/pocket movement, then the exit zone, with no completed transaction since
  * customer in the staff area; customer wrist in the cash drawer or the controlled cabinet
  * loitering: at the shelves for ``loiter_sec`` (added up) with no counter visit
Staff rules
  * cash drawer -> bag / pocket within ``staff_conceal_window_sec``, no sale in progress
  * cash drawer opened while no customer is at the counter
  * controlled cabinet -> bag / pocket within ``staff_conceal_window_sec``
  * handover with no drawer step afterwards (possible sweethearting; off by default: card payments)
  A rule can fire again for the same person after ``rule_rearm_sec`` (staff are in view all day).
Area rules (whole view, reported as person #0 = "camera")
  * customers in view but nobody in the staff area; a bag in the staff area; too many people in the staff area
More customer rules: repeated touches of the same shelf with no counter visit (off by default); crouching at a shelf.
  Rule events go straight to the alert manager at their level; they are not added to the suspicion score, so two
  REVIEW-level rules never add up to an ALARM. Wording is for staff review: never theft or intent.

All timing uses the FRAME timestamp (live clock or video time), never frame counts.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pharmaguard.behavior import BehaviorEvent, BehaviorEventType as E, PharmacyBehaviorAnalyzer
from pharmaguard.config import PharmacyConfig, ShelfZone, ZoneTestConfig
from pharmaguard.interaction import bags_for_person, foot_point, ignore_polygons, in_any, point_in_polygon
from pharmaguard.tracker import TrackingResult

ROLE_PENDING, ROLE_CUSTOMER, ROLE_STAFF = "pending", "customer", "staff"
ROLE_LABELS = {ROLE_PENDING: "staff?", ROLE_CUSTOMER: "customer", ROLE_STAFF: "staff"}
HANDOVER, PAYMENT, CHANGE, PAID = "HANDOVER", "PAYMENT", "CHANGE", "PAID"
LEVEL_REVIEW, LEVEL_ALERT = 1, 2      # same numbers as behavior.py (box colours)
RULE_TITLES = {
    E.EXIT_WITHOUT_PAYING: "EXIT WITHOUT A COMPLETED SALE",
    E.CUSTOMER_IN_STAFF_AREA: "CUSTOMER IN STAFF AREA",
    E.CUSTOMER_HAND_IN_DRAWER: "CUSTOMER HAND IN CASH DRAWER",
    E.CUSTOMER_HAND_IN_CABINET: "CUSTOMER HAND IN CONTROLLED CABINET",
    E.LOITERING: "LONG STAY AT SHELVES",
    E.STAFF_DRAWER_TO_BAG: "STAFF HAND: CASH DRAWER TO BAG",
    E.STAFF_DRAWER_TO_POCKET: "STAFF HAND: CASH DRAWER TO POCKET",
    E.DRAWER_WITHOUT_CUSTOMER: "CASH DRAWER OPENED WITH NO CUSTOMER",
    E.STAFF_CABINET_TO_BAG: "STAFF HAND: CONTROLLED CABINET TO BAG",
    E.STAFF_CABINET_TO_POCKET: "STAFF HAND: CONTROLLED CABINET TO POCKET",
    E.HANDOVER_WITHOUT_DRAWER: "HANDOVER WITH NO CASH DRAWER STEP",
    E.NO_STAFF_PRESENT: "NO STAFF BEHIND THE COUNTER",
    E.BAG_IN_STAFF_AREA: "BAG IN STAFF AREA",
    E.STAFF_AREA_CROWDED: "TOO MANY PEOPLE IN STAFF AREA",
    E.REPEATED_SHELF_TOUCHES: "REPEATED SHELF TOUCHES",
    E.CROUCHING_AT_SHELF: "CROUCHING AT SHELF",
}
SALE_STAGES = (HANDOVER, PAYMENT, CHANGE)

Point = Tuple[float, float]


def bags_for_person_any(bag: np.ndarray, person_boxes: Sequence[np.ndarray]) -> bool:
    """True if the bag overlaps any of these people (same test the concealment rule uses for 'their' bag)."""
    return any(bags_for_person(p, [bag]) for p in person_boxes)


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
    # Customer rules
    fired: Dict[E, float] = field(default_factory=dict)     # rule -> when it last fired for this person
    level: int = 0                                           # highest rule level raised (box colour)
    last_shelf: Optional[Tuple[float, str]] = None           # (t, shelf) of the last shelf contact
    last_conceal: Optional[Tuple[float, str, str]] = None    # (t, shelf, "bag"/"pocket"); cleared when put back
    in_exit: Held = field(default_factory=Held)
    in_staff_area_as_customer: Held = field(default_factory=Held)
    hand_in_drawer_as_customer: Held = field(default_factory=Held)
    hand_in_cabinet: Held = field(default_factory=Held)
    shelf_time: float = 0.0                                  # seconds at the shelves since the last counter visit
    last_t: Optional[float] = None
    # Staff rules
    drawer_in_sale: bool = False                             # a sale was in progress when the hand went in
    last_drawer: Optional[Tuple[float, str, bool]] = None    # (hand left at, drawer, sale in progress)
    hand_in_cabinet_staff: Held = field(default_factory=Held)
    cabinet_name: str = ""
    last_cabinet: Optional[Tuple[float, str]] = None         # (hand left at, cabinet)
    hand_in_bag: Held = field(default_factory=Held)
    hand_in_pocket: Held = field(default_factory=Held)
    # 7b customer rules
    touches: Dict[str, List[float]] = field(default_factory=dict)   # shelf -> contact times since the counter
    crouch: Held = field(default_factory=Held)
    # 7b area rules (only used on the camera-wide state)
    no_staff: Held = field(default_factory=Held)
    crowded: Held = field(default_factory=Held)
    bag_in_staff: Held = field(default_factory=Held)


class PharmacyRules:
    """Per-track roles and counter transactions over typed zones."""

    def __init__(self, zones: List[ShelfZone], config: Optional[PharmacyConfig] = None,
                 zone_tests: Optional[ZoneTestConfig] = None):
        self.zones = zones
        self.config = config or PharmacyConfig()
        self.zone_tests = zone_tests or ZoneTestConfig()
        self.tracks: Dict[int, TrackState] = {}
        self.area = TrackState()                 # camera-wide rules (no staff, crowded, bag in staff area)

    def reset(self) -> None:
        self.tracks.clear()
        self.area = TrackState()

    def bag_scan_interval(self) -> Optional[float]:
        """How often the bag detector must run regardless of hand activity (bag-in-staff-area rule), or None."""
        has_area = any(z.zone_type == "staff_area" for z in self.zones)
        return self.config.bag_scan_sec if has_area and self.config.bag_in_staff_area != "off" else None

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

    def level(self, tid: int) -> int:
        tr = self.tracks.get(tid)
        return tr.level if tr is not None else 0

    def paid_within_grace(self, tid: int, now: float) -> Optional[float]:
        """When this customer's sale completed, if within ``paid_grace_sec``; else None (behaviour-engine hook)."""
        tr = self.tracks.get(tid)
        if tr is None or tr.paid_at is None or now - tr.paid_at > self.config.paid_grace_sec:
            return None
        return tr.paid_at

    def is_paid(self, tid: int) -> bool:
        tr = self.tracks.get(tid)
        return tr is not None and tr.paid_at is not None

    # ------------------------------------------------------------------ geometry
    def _polys(self, zone_type: str, w: int, h: int) -> List[Tuple[str, np.ndarray]]:
        return [(z.name, np.array([[p[0] * w, p[1] * h] for p in z.polygon_normalized], np.float32))
                for z in self.zones if z.zone_type == zone_type]

    def _contact_sec(self, held: Held) -> float:
        """Contact zones (drawer, cabinet): zone_tests.contact_min_sec to go in, wrist_debounce_sec to come out."""
        return self.config.wrist_debounce_sec if held.on else self.zone_tests.contact_min_sec

    @staticmethod
    def _in_area(foot: Point, polys: Sequence[Tuple[str, np.ndarray]]) -> Optional[str]:
        """Presence zones (staff area, counter, exit) are tested with the person's foot point only."""
        for name, p in polys:
            if point_in_polygon(foot, p):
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
               analyzer: Optional[PharmacyBehaviorAnalyzer] = None,
               behavior_events: Sequence[BehaviorEvent] = (),
               bag_boxes: Sequence[np.ndarray] = ()) -> List[BehaviorEvent]:
        """Advance every track by one frame. ``analyzer`` supplies the wrists it observed this frame and
        ``behavior_events`` its shelf / concealment events (for the exit rule)."""
        now = float(timestamp)
        cfg = self.config
        events: List[BehaviorEvent] = []
        staff_polys = self._polys("staff_area", frame_width, frame_height)
        counter_polys = self._polys("counter", frame_width, frame_height)
        drawer_polys = self._polys("cash_drawer", frame_width, frame_height)
        cabinet_polys = self._polys("controlled_cabinet", frame_width, frame_height)
        exit_polys = self._polys("exit", frame_width, frame_height)
        ignore = ignore_polygons(self.zones, frame_width, frame_height)
        self._note_shelf_events(behavior_events)

        wrists: Dict[int, List[Point]] = {}
        in_staff_area: Dict[int, bool] = {}
        for tid, person in tracking_result.tracked_persons.items():
            tr = self.tracks.setdefault(tid, TrackState())
            if person.frames_lost > 0:
                continue                                   # unseen: no new evidence
            foot = foot_point(person.current_box, person.keypoints, self.zone_tests.foot_keypoint_min_conf)[0]
            if in_any(foot, ignore):
                tr.last_t = now
                continue                                   # in a walkway / ignore zone: no role change, no rules
            in_staff_area[tid] = bool(staff_polys) and self._in_area(foot, staff_polys) is not None
            self._update_role(tr, in_staff_area[tid], bool(staff_polys), now)
            view = analyzer.person_view(tid) if analyzer is not None else None
            wrists[tid] = [h.point for h in (view.hands if view else []) if h.point is not None]
            if tr.role == ROLE_CUSTOMER:
                at = counter_polys and self._in_area(foot, counter_polys) is not None
                tr.at_counter.update(bool(at), now, cfg.counter_leave_sec if tr.at_counter.on else self.zone_tests.presence_min_sec)
                obs = view.observation if view else None
                self._customer_rules(tid, tr, foot, wrists[tid], obs, in_staff_area[tid],
                                     staff_polys, drawer_polys, cabinet_polys, exit_polys, now, events)
                self._more_customer_rules(tid, tr, person.keypoints, obs, now, events)
            tr.last_t = now

        staff_ids = [t for t in wrists if self.tracks[t].role == ROLE_STAFF and in_staff_area.get(t)]
        customer_ids = [t for t in wrists if self.tracks[t].role == ROLE_CUSTOMER]

        self._detect_handovers(customer_ids, staff_ids, wrists, counter_polys, frame_width, now, events)
        for sid in (t for t in wrists if self.tracks[t].role == ROLE_STAFF):
            st = self.tracks[sid]
            in_drawer = self._point_in_any(wrists[sid], drawer_polys)
            edge = st.hand_in_drawer.update(in_drawer is not None, now, self._contact_sec(st.hand_in_drawer))
            if edge == "enter":
                st.drawer_in_sale = self.transaction_stage(sid) in SALE_STAGES
                self._on_drawer(sid, in_drawer, now, events)
                if not any(t.at_counter.on for t in self.tracks.values() if t.role == ROLE_CUSTOMER):
                    self._fire(sid, st, E.DRAWER_WITHOUT_CUSTOMER, cfg.drawer_without_customer, in_drawer, now,
                               f"Staff #{sid} hand went into the cash drawer ({in_drawer}) while no customer was "
                               f"at the counter", events)
                st.last_drawer = (now, in_drawer, st.drawer_in_sale)
            elif edge == "exit" and st.last_drawer is not None:
                st.last_drawer = (now, st.last_drawer[1], st.last_drawer[2])    # window starts when the hand leaves
            view = analyzer.person_view(sid) if analyzer is not None else None
            self._staff_rules(sid, st, wrists[sid], view, tracking_result.tracked_persons[sid], cabinet_polys,
                              bag_boxes, analyzer, now, events)
            on_counter = self._point_in_any(wrists[sid], counter_polys)
            if st.hand_on_counter.update(on_counter is not None, now, cfg.wrist_debounce_sec) == "enter":
                self._on_counter_return(sid, now, events)
        self._expire(now, events)
        self._area_rules(tracking_result, in_staff_area, staff_polys, bag_boxes, now, events)

        for tid in tracking_result.lost_ids:
            tr = self.tracks.pop(tid, None)
            if tr is not None and tr.txn is not None:
                self._finish(tid, tr, now, events, left=True)
            if tr is not None and tr.role == ROLE_CUSTOMER and (tr.in_exit.on or tr.in_exit.since is not None):
                self._check_exit(tid, tr, "the exit", now, events)    # left view through the exit
        return events

    # ------------------------------------------------------------------ staff rules
    def needs_bag_context(self, now: float) -> bool:
        """True while bag positions matter for a staff rule: a staff hand is in / just left the drawer or cabinet."""
        win = self.config.staff_conceal_window_sec
        for tr in self.tracks.values():
            if tr.role != ROLE_STAFF:
                continue
            if tr.hand_in_drawer.on or tr.hand_in_cabinet_staff.on:
                return True
            for last in (tr.last_drawer, tr.last_cabinet):
                if last is not None and now - last[0] <= win:
                    return True
        return False

    def _staff_rules(self, sid, st, wrists, view, person, cabinet_polys, bag_boxes, analyzer, now, events) -> None:
        cfg = self.config
        obs = view.observation if view else None
        torso = getattr(obs, "torso_box", None)
        reach = [p for p in wrists if torso is None or not (torso[0] <= p[0] <= torso[2] and torso[1] <= p[1] <= torso[3])]
        cabinet = self._point_in_any(reach, cabinet_polys)
        edge = st.hand_in_cabinet_staff.update(cabinet is not None, now, self._contact_sec(st.hand_in_cabinet_staff))
        if edge == "enter":
            st.cabinet_name = cabinet
        elif edge == "exit":
            st.last_cabinet = (now, st.cabinet_name)

        # Bag: a wrist (also a partly hidden one) inside any handbag/backpack box - the staff member's bag may sit
        # on a shelf behind them, not overlapping their own box.
        expand = analyzer.config.bag_box_expand if analyzer is not None else 0.10
        pts = [h.point or h.reach_point for h in (view.hands if view else [])]
        in_bag = any(self._in_box(p, b, expand) for p in pts if p is not None for b in bag_boxes)
        # Pocket: stricter than for customers (decision 6) - the elbow must be visible (and bent: in_pocket already
        # rejects a straight arm when the elbow is seen) and the hand held there staff_pocket_hold_sec.
        kps = person.keypoints
        min_conf = analyzer.config.keypoint_min_conf if analyzer is not None else 0.35
        in_pocket = any(h.in_pocket and kps is not None and kps[7 if h.side == "L" else 8][2] >= min_conf
                        for h in (view.hands if view else []))
        if st.hand_in_bag.update(in_bag, now, analyzer.config.bag_hold_sec if analyzer else 0.3) == "enter":
            self._staff_transfer(sid, st, "bag", now, events)
        if st.hand_in_pocket.update(in_pocket and not in_bag, now, cfg.staff_pocket_hold_sec) == "enter":
            self._staff_transfer(sid, st, "pocket", now, events)

    @staticmethod
    def _in_box(p: Point, b: np.ndarray, expand: float) -> bool:
        w, h = b[2] - b[0], b[3] - b[1]
        return b[0] - w * expand <= p[0] <= b[2] + w * expand and b[1] - h * expand <= p[1] <= b[3] + h * expand

    def _staff_transfer(self, sid, st, target: str, now: float, events) -> None:
        cfg = self.config
        win = cfg.staff_conceal_window_sec
        what = "a handbag/backpack" if target == "bag" else "the hip/pocket"
        if st.last_drawer is not None and not st.hand_in_drawer.on and now - st.last_drawer[0] <= win:
            _, drawer, in_sale = st.last_drawer
            if not in_sale and self.transaction_stage(sid) not in SALE_STAGES:
                rule, level = ((E.STAFF_DRAWER_TO_BAG, cfg.drawer_to_bag) if target == "bag"
                               else (E.STAFF_DRAWER_TO_POCKET, cfg.drawer_to_pocket))
                self._fire(sid, st, rule, level, drawer, now,
                           f"Staff #{sid} hand went from the cash drawer ({drawer}) to {what} "
                           f"{now - st.last_drawer[0]:.1f}s later, no transaction in progress", events)
        if st.last_cabinet is not None and not st.hand_in_cabinet_staff.on and now - st.last_cabinet[0] <= win:
            cabinet = st.last_cabinet[1]
            rule, level = ((E.STAFF_CABINET_TO_BAG, cfg.cabinet_to_bag) if target == "bag"
                           else (E.STAFF_CABINET_TO_POCKET, cfg.cabinet_to_pocket))
            self._fire(sid, st, rule, level, cabinet, now,
                       f"Staff #{sid} hand went from the controlled cabinet ({cabinet}) to {what} "
                       f"{now - st.last_cabinet[0]:.1f}s later", events)

    def _handover_without_drawer(self, cid: int, t: "Transaction", now: float, events) -> None:
        st = self.tracks.get(t.staff)
        if st is None:
            return
        self._fire(t.staff, st, E.HANDOVER_WITHOUT_DRAWER, self.config.handover_without_drawer, t.zone, now,
                   f"Staff #{t.staff} handed something to customer #{cid} over {t.zone} and did not go to the cash "
                   f"drawer within {self.config.payment_window_sec:.0f}s", events)

    # ------------------------------------------------------------------ 7b: area rules and more customer rules
    def _area_rules(self, tracking_result, in_staff_area, staff_polys, bag_boxes, now, events) -> None:
        if not staff_polys:
            return
        cfg, area = self.config, self.area
        seen = [t for t, p in tracking_result.tracked_persons.items() if p.frames_lost == 0]
        customers = [t for t in seen if self.tracks[t].role == ROLE_CUSTOMER]
        inside = [t for t in seen if in_staff_area.get(t)]
        staff_in = [t for t in inside if self.tracks[t].role == ROLE_STAFF]
        name = staff_polys[0][0]
        if area.no_staff.update(bool(customers) and not staff_in, now, cfg.no_staff_sec) == "enter":
            self._fire(0, area, E.NO_STAFF_PRESENT, cfg.no_staff_present, name, now,
                       f"{len(customers)} customer(s) in view and nobody in {name} for "
                       f"{cfg.no_staff_sec:.0f}s", events)
        crowded = len(inside) > cfg.max_people_in_staff_area
        if area.crowded.update(crowded, now, cfg.crowded_sec) == "enter":
            self._fire(0, area, E.STAFF_AREA_CROWDED, cfg.staff_area_crowded, name, now,
                       f"{len(inside)} people in {name} (allowed: {cfg.max_people_in_staff_area})", events)
        # A bag carried by a customer at the counter hangs over the staff area in the picture: only bags NOT on a
        # customer count (left behind the counter, or carried there by staff).
        customer_boxes = [tracking_result.tracked_persons[t].current_box for t in customers]
        bag_zone = None
        for b in bag_boxes:
            if bags_for_person_any(b, customer_boxes):
                continue
            bag_zone = bag_zone or self._point_in(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), staff_polys)
        if area.bag_in_staff.update(bag_zone is not None, now, cfg.bag_in_staff_sec) == "enter":
            self._fire(0, area, E.BAG_IN_STAFF_AREA, cfg.bag_in_staff_area, bag_zone, now,
                       f"A handbag/backpack has been in {bag_zone} for {cfg.bag_in_staff_sec:.0f}s", events)

    def _more_customer_rules(self, tid, tr, kps, obs, now, events) -> None:
        cfg = self.config
        if tr.at_counter.on:
            tr.touches.clear()                             # a counter visit resets the repeated-touch count
        for shelf, times in tr.touches.items():
            times[:] = [t for t in times if now - t <= cfg.repeat_window_sec]
            if len(times) >= cfg.repeat_touches:
                self._fire(tid, tr, E.REPEATED_SHELF_TOUCHES, cfg.repeated_shelf_touches, shelf, now,
                           f"Customer #{tid} touched {shelf} {len(times)} times in {cfg.repeat_window_sec / 60:.0f} "
                           f"min without going to the counter", events)
                times.clear()
        crouched = bool(obs is not None and obs.near_zones and self._crouched(kps))
        if tr.crouch.update(crouched, now, cfg.crouch_sec) == "enter":
            self._fire(tid, tr, E.CROUCHING_AT_SHELF, cfg.crouching, obs.near_zones[0], now,
                       f"Customer #{tid} crouched low at {obs.near_zones[0]} for {cfg.crouch_sec:.0f}s or more",
                       events)

    def _crouched(self, kps, min_conf: float = 0.35) -> bool:
        """Hips dropped close to the knees: knee-to-hip height under crouch_knee_hip_torso torso lengths."""
        if kps is None or min(kps[i][2] for i in (5, 6, 11, 12, 13, 14)) < min_conf:
            return False                                   # knees or hips not visible: unknown, never crouching
        shoulder_y, hip_y, knee_y = kps[[5, 6], 1].mean(), kps[[11, 12], 1].mean(), kps[[13, 14], 1].mean()
        torso = hip_y - shoulder_y
        return torso > 1.0 and (knee_y - hip_y) < self.config.crouch_knee_hip_torso * torso

    # ------------------------------------------------------------------ customer rules
    def _note_shelf_events(self, behavior_events: Sequence[BehaviorEvent]) -> None:
        for e in behavior_events:
            tr = self.tracks.get(e.tracker_id)
            if tr is None:
                continue
            if e.event_type == E.SHELF_CONTACT:
                tr.last_shelf = (e.timestamp, e.zone_name)
                tr.touches.setdefault(e.zone_name, []).append(e.timestamp)
            elif e.event_type in (E.HAND_TO_BAG, E.HAND_TO_POCKET):
                tr.last_conceal = (e.timestamp, e.zone_name, "bag" if e.event_type == E.HAND_TO_BAG else "pocket")
            elif e.event_type == E.RETURNED_TO_SHELF:
                tr.last_conceal = None                     # the item went back to the shelf

    def _customer_rules(self, tid, tr, foot, wrists, obs, in_staff_area, staff_polys, drawer_polys, cabinet_polys,
                        exit_polys, now, events) -> None:
        cfg = self.config
        exit_zone = self._in_area(foot, exit_polys) if exit_polys else None
        if tr.in_exit.update(exit_zone is not None, now, self.zone_tests.presence_min_sec) == "enter":
            self._check_exit(tid, tr, exit_zone, now, events)

        if tr.in_staff_area_as_customer.update(in_staff_area, now, cfg.customer_staff_area_sec) == "enter":
            area = self._in_area(foot, staff_polys) or "the staff area"
            self._fire(tid, tr, E.CUSTOMER_IN_STAFF_AREA, cfg.customer_in_staff_area, area, now,
                       f"Customer #{tid} (first seen on the shop floor) has been in {area} for "
                       f"{cfg.customer_staff_area_sec:.0f}s or more", events)

        drawer = self._point_in_any(wrists, drawer_polys)
        if tr.hand_in_drawer_as_customer.update(drawer is not None, now,
                                                 self._contact_sec(tr.hand_in_drawer_as_customer)) == "enter":
            self._fire(tid, tr, E.CUSTOMER_HAND_IN_DRAWER, cfg.customer_hand_in_drawer, drawer, now,
                       f"Customer #{tid} hand went into the cash drawer ({drawer})", events)

        # Cabinet: same torso rule as shelves - a hand held in front of the body is not "in" a cabinet behind it.
        torso = getattr(obs, "torso_box", None)
        reach = [p for p in wrists if torso is None or not (torso[0] <= p[0] <= torso[2] and torso[1] <= p[1] <= torso[3])]
        cabinet = self._point_in_any(reach, cabinet_polys)
        if tr.hand_in_cabinet.update(cabinet is not None, now, self._contact_sec(tr.hand_in_cabinet)) == "enter":
            self._fire(tid, tr, E.CUSTOMER_HAND_IN_CABINET, cfg.customer_hand_in_cabinet, cabinet, now,
                       f"Customer #{tid} hand went into the controlled cabinet ({cabinet})", events)

        dt = min(1.0, now - tr.last_t) if tr.last_t is not None else 0.0    # cap: a long gap is not loitering
        if tr.at_counter.on:
            tr.shelf_time = 0.0
        elif obs is not None and obs.near_zones:
            tr.shelf_time += dt
            if tr.shelf_time >= cfg.loiter_sec:
                self._fire(tid, tr, E.LOITERING, cfg.loitering, obs.near_zones[0], now,
                           f"Customer #{tid} has been at the shelves for {tr.shelf_time / 60:.0f} min "
                           f"without going to the counter", events)
                tr.shelf_time = 0.0

    def _check_exit(self, tid, tr, exit_zone, now, events) -> None:
        cfg = self.config
        took = tr.last_conceal if cfg.exit_requires_concealment else tr.last_shelf
        if took is None or (tr.paid_at is not None and tr.paid_at >= took[0]):
            return
        what = (f"moved an item from {took[1]} to a {took[2]} {now - took[0]:.0f}s earlier"
                if cfg.exit_requires_concealment else f"touched {took[1]} {now - took[0]:.0f}s earlier")
        self._fire(tid, tr, E.EXIT_WITHOUT_PAYING, cfg.exit_without_paying, exit_zone, now,
                   f"Customer #{tid} {what} and reached {exit_zone} with no completed transaction", events)

    def _fire(self, tid, tr, rule, level: str, zone: str, now: float, reason: str, events) -> None:
        """Raise a rule once per person at its configured level (off / REVIEW / ALARM)."""
        last = tr.fired.get(rule)
        if level == "off" or (last is not None and now - last < self.config.rule_rearm_sec):
            return
        tr.fired[rule] = now
        alarm = level == "ALARM"
        tr.level = max(tr.level, LEVEL_ALERT if alarm else LEVEL_REVIEW)
        who = f"person #{tid}" if tid else "camera"
        events.append(BehaviorEvent(
            rule, tid, zone or "", now, severity="ALERT" if alarm else "WARNING", reasons=[reason],
            title=f"{RULE_TITLES[rule]} - {'ALARM' if alarm else 'for staff review'}: {zone} ({who})",
            description=f"{'ALARM' if alarm else 'For staff review'}: {reason}."))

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
                self._handover_without_drawer(cid, t, now, events)
            elif t.stage == PAYMENT and (now - t.payment_t > cfg.change_window_sec or not tr.at_counter.on):
                self._finish(cid, tr, now, events)

    def _finish(self, cid: int, tr: TrackState, now: float, events, left: bool = False) -> None:
        t = tr.txn
        tr.txn = None
        if t.stage == HANDOVER:          # customer left before any payment step
            events.append(self._event(E.TRANSACTION_ABANDONED, cid, t.zone, now,
                                      f"Transaction: customer #{cid} left after the handover, before any cash "
                                      f"drawer step."))
            self._handover_without_drawer(cid, t, now, events)
            return
        tr.paid_at = now
        how = "with change" if t.stage == CHANGE else ("customer left the counter" if left or not tr.at_counter.on
                                                        else "no change given")
        events.append(self._event(E.TRANSACTION_COMPLETED, cid, t.zone, now,
                                  f"Transaction completed: customer #{cid} paid (staff #{t.staff}, {how})."))
