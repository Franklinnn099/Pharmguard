"""
Whole-camera and safety rules for PharmaGuard: camera tampering, after-hours presence, knife, person on the floor.

Each rule fires at its configured level ("off" / "REVIEW" / "ALARM") through the same alert path as the behaviour
engine, with a plain-English reason, once per episode (again only after the condition clears, at most every
``rearm_sec``). Wording is for staff review / attention, never theft or intent.

Tampering compares a small grey copy of the frame (160x120) with a reference view: started ``tamper_settle_sec``
after start-up and after zones are saved, then slowly updated (``tamper_adapt_sec``) while the view looks normal, so
people who come and go blur out of it (found on the phone e2e run: with a snapshot reference of a plain wall, a person
walking out of view dropped the sharpness enough to look like a smeared lens).
  * dark      - average brightness under ``dark_mean``
  * covered   - almost no detail (brightness spread under ``covered_std``)
  * blurred   - in the grid cells whose brightness is unchanged (nobody moved there), at least ``blur_cells_frac`` lost
                their detail (sharpness under ``blur_ratio`` x the reference). A smeared lens blurs every cell but
                keeps each cell's brightness; a person walking out changes brightness only where they were.
  * moved     - the picture shifted by more than ``move_shift_frac`` of its width, or no longer resembles the
                reference (similarity under ``move_min_corr``)
After hours uses this PC's wall clock (``opening_hours``); it does not apply to recorded video.
All other timing uses the FRAME timestamp, never frame counts.
"""

from collections import deque
from datetime import datetime
from typing import Callable, Deque, Dict, List, Optional, Sequence

import cv2
import numpy as np

from pharmaguard.behavior import BehaviorEvent, BehaviorEventType as E
from pharmaguard.config import SceneConfig, parse_hours
from pharmaguard.pharmacy import ROLE_CUSTOMER, ROLE_STAFF, Held
from pharmaguard.tracker import TrackingResult

TITLES = {
    E.CAMERA_TAMPERING: "CAMERA VIEW PROBLEM",
    E.AFTER_HOURS_PRESENCE: "PERSON IN VIEW AFTER HOURS",
    E.KNIFE_SEEN: "POSSIBLE KNIFE SEEN",
    E.PERSON_ON_FLOOR: "PERSON ON THE FLOOR",
}
SMALL = (160, 120)


class SceneMonitor:
    """Camera tampering, after hours, knife and person-on-the-floor rules."""

    def __init__(self, config: Optional[SceneConfig] = None, clock: Callable[[], datetime] = datetime.now):
        self.config = config or SceneConfig()
        self.clock = clock
        self._fired: Dict[tuple, float] = {}
        self._tamper = Held()
        self._tamper_kind = ""
        self._tamper_checked: Optional[float] = None
        self._ref: Optional[np.ndarray] = None
        self._paused_until: Optional[float] = None
        self._knife_seen: Deque[float] = deque()
        self._knife_scan: Optional[float] = None
        self._lying: Dict[int, Held] = {}

    def reset(self) -> None:
        self.__init__(self.config, self.clock)

    def pause_tampering(self, now: float) -> None:
        """Zones were saved (or the camera restarted): wait, then take a new reference view (owner decision 11)."""
        self._paused_until = now + self.config.tamper_settle_sec
        self._ref = None
        self._tamper = Held()

    def scan_interval(self) -> Optional[float]:
        """How often the object detector must run for the knife rule, or None."""
        return self.config.knife_scan_sec if self.config.knife != "off" else None

    # ------------------------------------------------------------------ firing
    def _fire(self, key: tuple, rule: E, level: str, tid: int, zone: str, now: float, reason: str,
              events: List[BehaviorEvent]) -> None:
        last = self._fired.get(key)
        if level == "off" or (last is not None and now - last < self.config.rearm_sec):
            return
        self._fired[key] = now
        alarm = level == "ALARM"
        who = f"person #{tid}" if tid else "camera"
        events.append(BehaviorEvent(
            rule, tid, zone, now, severity="ALERT" if alarm else "WARNING", reasons=[reason],
            title=f"{TITLES[rule]} - {'ALARM' if alarm else 'for staff review'}: {zone} ({who})",
            description=f"{'ALARM' if alarm else 'For staff review'}: {reason}."))

    # ------------------------------------------------------------------ tampering
    def check_frame(self, frame_bgr: np.ndarray, now: float,
                    people: Sequence[np.ndarray] = ()) -> List[BehaviorEvent]:
        """Tampering check on the raw frame, at most every ``tamper_check_sec``. ``people`` = detected person boxes
        (pixels): those areas are filled from the reference before comparing, so someone standing close to the camera
        is not 'camera moved' (owner run 2026-12-02: a person near the phone raised 'pointed elsewhere')."""
        cfg = self.config
        events: List[BehaviorEvent] = []
        if cfg.tampering == "off":
            return events
        if self._paused_until is None:
            self._paused_until = now + cfg.tamper_settle_sec        # first frame: settle before the reference
        if self._tamper_checked is not None and now - self._tamper_checked < cfg.tamper_check_sec and now >= self._tamper_checked:
            return events
        self._tamper_checked = now
        if now < self._paused_until:
            return events
        grey = cv2.cvtColor(cv2.resize(frame_bgr, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        grey = grey.astype(np.float32)
        if self._ref is None:
            # Prefer a reference without people in it; if someone never leaves, take it anyway after another settle.
            if not people or now >= self._paused_until + cfg.tamper_settle_sec:
                self._ref = grey
            else:
                kind = self._absolute_problem(grey)    # dark / blank need no reference
                return self._hold(kind, now, events)
            return events
        raw = grey
        mask = self._people_mask(people, frame_bgr.shape[1], frame_bgr.shape[0])
        if mask.any():
            grey = np.where(mask, self._ref, grey)
        kind = self._tamper_problem(raw, grey, visible=1.0 - float(mask.mean()))
        if kind is None:   # adapt only while the view looks normal, so a covered lens never becomes the reference
            a = min(1.0, cfg.tamper_check_sec / cfg.tamper_adapt_sec)
            self._ref = cv2.addWeighted(self._ref, 1.0 - a, grey, a, 0.0)
        return self._hold(kind, now, events)

    def _hold(self, kind: Optional[str], now: float, events: List[BehaviorEvent]) -> List[BehaviorEvent]:
        cfg = self.config
        if kind is not None:
            self._tamper_kind = kind
        if self._tamper.update(kind is not None, now, cfg.tamper_hold_sec) == "enter":
            self._fire(("tamper",), E.CAMERA_TAMPERING, cfg.tampering, 0, "camera", now,
                       f"The camera picture has been {self._tamper_kind} for {cfg.tamper_hold_sec:.0f}s", events)
        return events

    def _absolute_problem(self, raw: np.ndarray) -> Optional[str]:
        mean, std = float(raw.mean()), float(raw.std())
        if mean < self.config.dark_mean:
            return "dark (lens covered or lights off)"
        if std < self.config.covered_std:
            return "almost blank (lens covered)"
        return None

    def _blurred(self, grey: np.ndarray, cell: int = 20, min_detail: float = 20.0) -> bool:
        cfg = self.config
        lap_ref, lap_cur = cv2.Laplacian(self._ref, cv2.CV_32F), cv2.Laplacian(grey, cv2.CV_32F)
        lost = []
        for y in range(0, SMALL[1], cell):
            for x in range(0, SMALL[0], cell):
                r, c = self._ref[y:y + cell, x:x + cell], grey[y:y + cell, x:x + cell]
                if abs(float(r.mean()) - float(c.mean())) > cfg.blur_cell_mean_tol:
                    continue                           # content changed here (someone came or went): not comparable
                detail = float(lap_ref[y:y + cell, x:x + cell].var())
                if detail < min_detail:
                    continue                           # plain wall: nothing to lose
                lost.append(float(lap_cur[y:y + cell, x:x + cell].var()) < cfg.blur_ratio * detail)
        return len(lost) >= 4 and sum(lost) >= cfg.blur_cells_frac * len(lost)

    @staticmethod
    def _people_mask(people: Sequence[np.ndarray], w: int, h: int) -> np.ndarray:
        mask = np.zeros((SMALL[1], SMALL[0]), bool)
        sx, sy = SMALL[0] / float(w), SMALL[1] / float(h)
        for b in people:
            bw, bh = (b[2] - b[0]) * 0.1, (b[3] - b[1]) * 0.1      # 10% margin: arms and hair outside the box
            x1, y1 = max(0, int((b[0] - bw) * sx)), max(0, int((b[1] - bh) * sy))
            x2, y2 = min(SMALL[0], int(np.ceil((b[2] + bw) * sx))), min(SMALL[1], int(np.ceil((b[3] + bh) * sy)))
            mask[y1:y2, x1:x2] = True
        return mask

    def _tamper_problem(self, raw: np.ndarray, grey: np.ndarray, visible: float = 1.0) -> Optional[str]:
        """``raw`` = the picture as seen (dark / blank: a hand over the lens is not a detected person);
        ``grey`` = the picture with people replaced by the reference (blur / moved). ``visible`` = share not hidden
        by people; below ``tamper_min_visible`` the blur and moved checks wait (cannot tell)."""
        cfg = self.config
        absolute = self._absolute_problem(raw)
        if absolute:
            return absolute
        if visible < cfg.tamper_min_visible:
            return None
        if self._blurred(grey):
            return "much less sharp than when it was set up (lens smeared or out of focus)"
        win = cv2.createHanningWindow(SMALL, cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(self._ref, grey, win)
        # A real shift matches confidently (measured 0.84-0.94); an unrelated view gives a random peak (0.04-0.11).
        if np.hypot(dx, dy) > cfg.move_shift_frac * SMALL[0] and response >= cfg.move_min_response:
            return f"shifted by {100 * np.hypot(dx, dy) / SMALL[0]:.0f}% of its width (camera moved)"
        a = cv2.resize(self._ref, (32, 24)).ravel()
        b = cv2.resize(grey, (32, 24)).ravel()
        if a.std() > 1.0 and b.std() > 1.0 and float(np.corrcoef(a, b)[0, 1]) < cfg.move_min_corr:
            return "different from the set-up view (camera pointed elsewhere)"
        return None

    # ------------------------------------------------------------------ people: after hours, knife, lying
    def update(self, tracking_result: TrackingResult, frame_width: int, timestamp: float,
               role: Callable[[int], str] = lambda tid: "", hands: Callable[[int], list] = lambda tid: [],
               knife_boxes: Sequence[np.ndarray] = (), knife_confs: Sequence[float] = (),
               knife_scan_t: Optional[float] = None) -> List[BehaviorEvent]:
        now = float(timestamp)
        events: List[BehaviorEvent] = []
        seen = {t: p for t, p in tracking_result.tracked_persons.items() if p.frames_lost == 0}
        self._after_hours(seen, role, now, events)
        self._knife(seen, hands, knife_boxes, knife_confs, knife_scan_t, now, events)
        self._on_floor(seen, now, events)
        for tid in tracking_result.lost_ids:
            self._lying.pop(tid, None)
        return events

    def _after_hours(self, seen, role, now, events) -> None:
        cfg = self.config
        if cfg.after_hours == "off" or not cfg.opening_hours or not seen:
            return
        open_m, close_m = parse_hours(cfg.opening_hours)
        wall = self.clock()
        m = wall.hour * 60 + wall.minute
        is_open = open_m <= m < close_m if open_m <= close_m else (m >= open_m or m < close_m)
        if is_open:
            return
        g = cfg.staff_grace_min
        near_open = (open_m - m) % 1440 <= g          # minutes until opening
        near_close = (m - close_m) % 1440 <= g        # minutes since closing
        for tid in seen:
            r = role(tid)
            if r not in (ROLE_STAFF, ROLE_CUSTOMER, ""):
                continue                               # pending: wait until we know if it is staff
            if r == ROLE_STAFF and (near_open or near_close):
                continue                               # staff opening up / closing down (decision 10)
            who = "Staff member" if r == ROLE_STAFF else "Person"
            self._fire(("after_hours", tid), E.AFTER_HOURS_PRESENCE, cfg.after_hours, tid, "camera", now,
                       f"{who} #{tid} is in view at {wall:%H:%M}, outside opening hours ({cfg.opening_hours})",
                       events)

    def _knife(self, seen, hands, boxes, confs, scan_t, now, events) -> None:
        cfg = self.config
        if cfg.knife == "off":
            return
        while self._knife_seen and now - self._knife_seen[0] > cfg.knife_window_sec:
            self._knife_seen.popleft()
        if scan_t is None or scan_t == self._knife_scan:
            return                                     # count each detector scan once, not every frame it is reused
        self._knife_scan = scan_t
        holder = None
        for b, c in zip(boxes, confs):
            if c < cfg.knife_conf:
                continue
            w, h = b[2] - b[0], b[3] - b[1]
            g = cfg.knife_wrist_expand
            grown = (b[0] - w * g, b[1] - h * g, b[2] + w * g, b[3] + h * g)
            for tid in seen:
                for hand in hands(tid):
                    pt = hand.point or hand.reach_point
                    if pt is not None and grown[0] <= pt[0] <= grown[2] and grown[1] <= pt[1] <= grown[3]:
                        holder = tid
        if holder is None:
            return
        self._knife_seen.append(scan_t)
        if len(self._knife_seen) >= cfg.knife_sightings:
            self._fire(("knife",), E.KNIFE_SEEN, cfg.knife, holder, "camera", now,
                       f"The detector saw what looks like a knife near person #{holder}'s hand "
                       f"{len(self._knife_seen)} times in {cfg.knife_window_sec:.1f}s (check the picture: "
                       f"the small model can mistake phones or pens for knives)", events)
            self._knife_seen.clear()

    def _on_floor(self, seen, now, events) -> None:
        cfg = self.config
        if cfg.lying == "off":
            return
        for tid, p in seen.items():
            held = self._lying.setdefault(tid, Held())
            if held.update(self._is_lying(p), now, cfg.lying_sec) == "enter":
                self._fire(("lying", tid), E.PERSON_ON_FLOOR, cfg.lying, tid, "camera", now,
                           f"Person #{tid} has been lying on the floor for {cfg.lying_sec:.0f}s or more", events)

    def _is_lying(self, p) -> bool:
        x1, y1, x2, y2 = [float(v) for v in p.current_box]
        if (x2 - x1) < self.config.lying_aspect * (y2 - y1):
            return False
        k = p.keypoints
        if k is None or min(k[i][2] for i in (5, 6, 11, 12)) < 0.35:
            return True                                # wide box, body line unknown: trust the box
        dx = abs(k[[11, 12], 0].mean() - k[[5, 6], 0].mean())
        dy = abs(k[[11, 12], 1].mean() - k[[5, 6], 1].mean())
        return np.degrees(np.arctan2(dy, max(dx, 1e-6))) <= 35.0
