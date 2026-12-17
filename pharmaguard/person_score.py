"""
Cross-zone reasoning: per-person event history and score, wired into the pipeline.

Each frame, ``PersonScoreEngine.update``
1. turns the behaviour engine's and pharmacy rules' per-person events into history entries in the ``PersonLedger``
   (shelf contact, item returned, hand to pocket / bag, handover, drawer, transaction completed, the pharmacy rules);
2. records zone entered / left for PRESENCE zones (counter, staff area, exit: foot point, held
   ``zone_tests.presence_min_sec``);
   contact zones (shelf, drawer, cabinet) arrive as their own events (shelf contact, drawer, rules);
3. decides exits: entering an ``exit`` zone = exit now; the tracker dropping a person = exit after
   ``relink_window_sec`` unless a new ID re-links to them first (ReID: appearance similarity);
4. turns ledger verdicts into ``SUSPICION_REVIEW`` / ``SUSPICION_ALERT`` events whose reasons are the history.

The per-person events it consumes are taken out of the stream that goes to the AlertManager, so a person raises at
most one REVIEW and one ALARM per visit. Camera-wide events (person #0: tampering, after hours, staff-area rules)
pass through unchanged. Single camera only.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import logging
import threading

import cv2
import numpy as np

from pharmaguard.behavior import BehaviorEvent, BehaviorEventType as E
from pharmaguard.config import PersonScoreConfig, ShelfZone, ZoneTestConfig, zone_kind
from pharmaguard.interaction import foot_point, ignore_polygons, in_any, point_in_polygon
from pharmaguard.ledger import ALARM, OK, REVIEW, PersonLedger, Verdict
from pharmaguard.tracker import TrackingResult

# Behaviour / pharmacy events that become history entries (kind = ledger event name).
KINDS = {
    E.SHELF_CONTACT: "shelf_contact", E.RETURNED_TO_SHELF: "item_returned",
    E.HAND_TO_POCKET: "hand_to_pocket", E.HAND_TO_BAG: "hand_to_bag",
    E.TRANSACTION_HANDOVER: "handover", E.TRANSACTION_PAYMENT: "drawer",
    E.TRANSACTION_COMPLETED: "transaction_completed", E.TRANSACTION_ABANDONED: "transaction_abandoned",
}
# Per-person pharmacy rules: recorded at their configured level (see PersonScoreConfig).
RULES = {
    E.CUSTOMER_IN_STAFF_AREA, E.CUSTOMER_HAND_IN_DRAWER, E.CUSTOMER_HAND_IN_CABINET, E.LOITERING,
    E.STAFF_DRAWER_TO_BAG, E.STAFF_DRAWER_TO_POCKET, E.DRAWER_WITHOUT_CUSTOMER, E.STAFF_CABINET_TO_BAG,
    E.STAFF_CABINET_TO_POCKET, E.HANDOVER_WITHOUT_DRAWER, E.REPEATED_SHELF_TOUCHES, E.CROUCHING_AT_SHELF,
}
# Replaced by the visit score (the behaviour engine's own latch and the separate exit rule); dropped.
REPLACED = {E.SUSPICION_REVIEW, E.SUSPICION_ALERT, E.EXIT_WITHOUT_PAYING, E.LEFT_AFTER_CONCEALMENT,
            E.ITEM_NOT_RETURNED, E.INCIDENT_CLOSED}

logger = logging.getLogger(__name__)

Encoder = Callable[[np.ndarray, np.ndarray], List[Optional[np.ndarray]]]   # (bgr image, xywh boxes) -> embeddings


def colour_embedding(img: np.ndarray, boxes_xywh: np.ndarray) -> List[Optional[np.ndarray]]:
    """Fallback appearance: hue-saturation histogram of the upper and lower body (clothing colour)."""
    out: List[Optional[np.ndarray]] = []
    h, w = img.shape[:2]
    for cx, cy, bw, bh in boxes_xywh[:, :4]:
        x1, y1 = int(max(0, cx - bw / 2)), int(max(0, cy - bh / 2))
        x2, y2 = int(min(w, cx + bw / 2)), int(min(h, cy + bh / 2))
        crop = img[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 4:
            out.append(None)
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mid = hsv.shape[0] // 2
        parts = [cv2.calcHist([part], [0, 1], None, [12, 6], [0, 180, 0, 256]).flatten() for part in (hsv[:mid], hsv[mid:])]
        out.append(np.concatenate(parts).astype(np.float32))
    return out


def load_reid_encoder(model: str, device: Optional[str] = None) -> Optional[Encoder]:
    """BoT-SORT's ReID encoder (Ultralytics), or None if the model file is missing or fails to load."""
    import os
    if not model or not os.path.exists(model):
        logger.warning("ReID model %r not found: re-link uses clothing colour instead", model)
        return None
    try:
        import torch
        from ultralytics.trackers.utils.reid import ReID
        if not device or device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        return ReID(model, device=device)
    except Exception as e:  # noqa: BLE001 - fall back to colour; never break the pipeline over the re-link
        logger.warning("ReID model %r failed to load (%s): re-link uses clothing colour instead", model, e)
        return None


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na and nb else 0.0


@dataclass
class _Track:
    zones: Dict[str, Tuple[bool, float]] = field(default_factory=dict)   # zone -> (in, since candidate change)
    in_zones: set = field(default_factory=set)
    embedding: Optional[np.ndarray] = None
    embedded_at: float = -1e9
    last_zone: str = ""
    incident: int = 0
    seen_new: bool = False           # a new ID that appeared while someone was missing: try to re-link it


@dataclass
class _Gone:
    t: float                         # when the tracker dropped them
    embedding: Optional[np.ndarray]
    last_zone: str
    incident: int


class PersonScoreEngine:
    def __init__(self, zones: Sequence[ShelfZone], config: Optional[PersonScoreConfig] = None,
                 zone_tests: Optional[ZoneTestConfig] = None, encoder: Optional[Encoder] = None,
                 device: Optional[str] = None):
        self.config = config or PersonScoreConfig()
        self.zones = list(zones)
        self.zone_tests = zone_tests or ZoneTestConfig()
        self.ledger = PersonLedger(self.config)
        self._encoder = encoder
        self._encoder_loaded = encoder is not None
        self._device = device
        self._tracks: Dict[int, _Track] = {}
        self._gone: Dict[int, _Gone] = {}
        self._relinked: Dict[int, int] = {}      # old id -> new id (the old id's later removal is not an exit)
        self._incidents = 0
        self.relinks = 0
        self.verdicts: Dict[int, Verdict] = {}   # incident id -> verdict as raised (ledger forgets exited people)

    # ------------------------------------------------------------------ public
    def reset(self) -> None:
        self.ledger = PersonLedger(self.config)
        self._tracks.clear()
        self._gone.clear()
        self._relinked.clear()
        self.verdicts.clear()

    def level(self, tid: int) -> int:
        """0 / 1 (REVIEW) / 2 (ALARM) already raised in this visit, for the box colour."""
        return {OK: 0, REVIEW: 1, ALARM: 2}[self.ledger.raised(tid)]

    def update(self, tracking_result: TrackingResult, frame_bgr: Optional[np.ndarray], w: int, h: int, now: float,
               events: Sequence[BehaviorEvent]) -> List[BehaviorEvent]:
        """Feed this frame; return the events for the AlertManager / timeline (consumed per-person events removed,
        visit verdicts added)."""
        out: List[BehaviorEvent] = []
        visible = {tid: p for tid, p in tracking_result.tracked_persons.items() if p.frames_lost == 0}
        missing = bool(self._candidates(visible))     # someone could come back under a new ID
        for tid in visible:
            if tid not in self._tracks:
                self._tracks[tid] = _Track(seen_new=missing)


        for e in events:
            kind = KINDS.get(e.event_type)
            if e.event_type in REPLACED:
                continue
            pts = None
            if kind is None and e.event_type in RULES:
                kind = e.event_type.value.lower()
                if kind not in self.config.points:   # the rule's configured level decides its points
                    pts = self.config.alarm_threshold if e.severity == "ALERT" else self.config.review_threshold
            if kind is None or e.tracker_id <= 0:
                out.append(e)                        # camera-wide or not a history event: unchanged
                continue
            tid = self._relinked.get(e.tracker_id, e.tracker_id)
            detail = (e.reasons[0] if e.event_type in RULES and e.reasons else e.zone_name) or ""
            if e.trigger:
                detail += f" [{e.trigger}]"
            if e.zone_name:
                self._tracks.setdefault(tid, _Track()).last_zone = e.zone_name
            self._verdict(self.ledger.add(tid, kind, now, detail, points=pts, zone=e.zone_name or None), out)
            if e.severity == "INFO":
                out.append(e)                        # timeline keeps the plain information events

        self._zones(visible, w, h, now, out)
        # Appearance after this frame's events, so someone whose history started now is measured too.
        self._measure_appearance(frame_bgr, visible, now)
        self._try_relinks(visible, tracking_result, now, out)
        for tid in tracking_result.lost_ids:
            # Tracker dropped them: decide the verdict now (the clip's pre-roll still shows them), but keep the
            # visit open for relink_window_sec in case they come back under a new ID.
            if self._relinked.pop(tid, None) is not None:
                continue
            tr = self._tracks.get(tid)
            if tr is not None and self.ledger.is_open(tid):
                self._exit(tid, now, "left the camera view", tr.last_zone, out, close=False)
                self._gone[tid] = _Gone(now, tr.embedding, tr.last_zone, tr.incident)
            self._tracks.pop(tid, None)
        for tid, g in list(self._gone.items()):
            if now - g.t >= self.config.relink_window_sec:
                del self._gone[tid]
                self.ledger.forget(tid)
        return out

    # ------------------------------------------------------------------ zones and exits
    def _zones(self, visible, w: int, h: int, now: float, out: List[BehaviorEvent]) -> None:
        hold = self.zone_tests.presence_min_sec
        polys = [(z.name, z.zone_type, np.array([[p[0] * w, p[1] * h] for p in z.polygon_normalized], np.float32))
                 for z in self.zones if zone_kind(z.zone_type) == "presence"]
        ignore = ignore_polygons(self.zones, w, h)
        for tid, person in visible.items():
            tr = self._tracks[tid]
            foot, src = foot_point(person.current_box, person.keypoints, self.zone_tests.foot_keypoint_min_conf)
            if in_any(foot, ignore):
                continue                                 # walkway / ignore zone: no zone entered / left
            trig = f"foot ({src})"
            for name, ztype, poly in polys:
                inside = point_in_polygon(foot, poly)
                cand, since = tr.zones.get(name, (inside, now))
                if cand != inside:
                    tr.zones[name] = (inside, now)
                    continue
                tr.zones[name] = (cand, since)
                was = name in tr.in_zones
                if inside != was and now - since >= hold:
                    out.append(BehaviorEvent(E.ZONE_ENTERED if inside else E.ZONE_LEFT, tid, name, now, trigger=trig,
                                             description=f"Person #{tid} {'entered' if inside else 'left'} {name} "
                                                         f"(foot point from {src})."))
                    if inside:
                        tr.in_zones.add(name)
                        tr.last_zone = name
                        self._verdict(self.ledger.add(tid, "zone_entered", now, f"{name} [{trig}]", zone=name), out)
                        if ztype == "exit":
                            self._exit(tid, now, f"reached {name}", name, out)
                            break
                    else:
                        tr.in_zones.discard(name)
                        self._verdict(self.ledger.add(tid, "zone_left", now, f"{name} [{trig}]", zone=name), out)

    def _exit(self, tid: int, now: float, how: str, zone: str, out: List[BehaviorEvent], close: bool = True) -> None:
        if not self.ledger.is_open(tid):
            return
        v = self.ledger.exit(tid, now, how, close=close, zone=zone or None)
        if PersonLedger.needs_alert(v):
            self._verdict(v, out, zone)
        else:
            out.append(BehaviorEvent(E.INCIDENT_CLOSED, tid, zone, now, severity="INFO", score=v.score,
                                     description=f"Person #{tid} {how}: visit verdict {v.level} (score {v.score:g})."))
        tr = self._tracks.get(tid)
        if tr is not None:                     # still in view (exit zone): a later visit starts afresh
            tr.in_zones.clear()

    # ------------------------------------------------------------------ verdicts
    def _verdict(self, v: Optional[Verdict], out: List[BehaviorEvent], zone: str = "") -> None:
        if v is None or v.level == OK:
            return
        tr = self._tracks.setdefault(v.track_id, _Track())
        if not tr.incident:
            self._incidents += 1
            tr.incident = self._incidents
        alarm = v.level == ALARM
        where = zone or tr.last_zone or "shop"
        when = "at exit" if v.final else "during the visit"
        self.verdicts[tr.incident] = v      # the ledger deletes the history at exit; packets need it
        out.append(BehaviorEvent(
            E.SUSPICION_ALERT if alarm else E.SUSPICION_REVIEW, v.track_id, where, v.history[-1].t if v.history else 0.0,
            severity="ALERT" if alarm else "WARNING", score=v.score, reasons=v.reasons(), incident_id=tr.incident,
            title=(f"{'ALARM - review now' if alarm else 'For staff review'}: person #{v.track_id}, "
                   f"visit score {v.score:g} {when}"),
            description=(f"{'ALARM' if alarm else 'For staff review'}: person #{v.track_id} visit score {v.score:g} "
                         f"({when}). History: " + "; ".join(v.reasons()[-6:]))))

    # ------------------------------------------------------------------ ReID re-link
    def _load_encoder(self) -> None:
        self._encoder = load_reid_encoder(self.config.reid_model, self._device) or colour_embedding

    def _encode(self, frame_bgr: np.ndarray, boxes: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        if not self._encoder_loaded:
            # Load the ReID model off the frame path (it takes ~0.5 s); clothing colour until it is ready.
            # The two kinds of embedding have different sizes, so they are never compared with each other.
            self._encoder_loaded = True
            threading.Thread(target=self._load_encoder, name="reid-load", daemon=True).start()
        xywh = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]] for b in boxes], np.float32)
        return list((self._encoder or colour_embedding)(frame_bgr, xywh))

    def _measure_appearance(self, frame_bgr, visible, now: float) -> None:
        """Refresh the appearance of people with a history, and of new IDs while someone could re-link to them."""
        if frame_bgr is None:
            return
        # New IDs that might be a returning person: always. Refreshes: at most one per frame, the stalest first
        # (ReID measured ~33 ms per person on the laptop CPU, 2026-12-02).
        want = [tid for tid in visible if self._tracks[tid].seen_new and self._tracks[tid].embedding is None]
        due = sorted((self._tracks[tid].embedded_at, tid) for tid in visible if tid not in want
                     and self.ledger.is_open(tid) and now - self._tracks[tid].embedded_at >= self.config.reid_refresh_sec)
        want += [tid for _, tid in due[:1]]
        if not want:
            return
        for tid, emb in zip(want, self._encode(frame_bgr, [visible[t].current_box for t in want])):
            if emb is not None:
                self._tracks[tid].embedding = np.asarray(emb, np.float32).ravel()
                self._tracks[tid].embedded_at = now

    def _candidates(self, visible) -> Dict[int, Optional[np.ndarray]]:
        """People who could come back under a new ID: dropped (waiting) or currently unseen by the tracker."""
        c = {tid: g.embedding for tid, g in self._gone.items()}
        c.update({tid: tr.embedding for tid, tr in self._tracks.items()
                  if tid not in visible and self.ledger.is_open(tid)})
        return c

    def _try_relinks(self, visible, tracking_result, now: float, out: List[BehaviorEvent]) -> None:
        cands = {k: v for k, v in self._candidates(visible).items() if v is not None}
        for tid in visible:
            tr = self._tracks[tid]
            if not tr.seen_new or tr.embedding is None:
                continue
            tr.seen_new = False                          # one attempt per new ID, on its first appearance
            best, sim = None, self.config.relink_min_similarity
            for old, emb in cands.items():
                if old == tid or emb.shape != tr.embedding.shape:
                    continue
                s = _cos(emb, tr.embedding)
                if s >= sim:
                    best, sim = old, s
            if best is None:
                continue
            g = self._gone.pop(best, None)
            old_tr = self._tracks.pop(best, None)
            if g is None:
                self._relinked[best] = tid               # still in the tracker: its later removal is not an exit
            self.ledger.relink(best, tid)
            tr.last_zone = (g.last_zone if g else old_tr.last_zone if old_tr else "") or tr.last_zone
            tr.incident = (g.incident if g else old_tr.incident if old_tr else 0) or tr.incident
            self.relinks += 1
            cands.pop(best, None)
            self.ledger.add(tid, "relinked", now, f"was person #{best} (appearance match {sim:.2f})")
            out.append(BehaviorEvent(E.INCIDENT_CLOSED, tid, tr.last_zone, now, severity="INFO",
                                     description=f"Person #{tid} re-identified as person #{best} (match {sim:.2f}); "
                                                 f"history kept."))
