"""Step 7b (pharmacy rules): extra rules. Each has a case that must fire and one that must NOT.

Scene rules (pharmaguard/scene.py): camera tampering, after hours, knife, person on the floor.
Area / customer rules (pharmaguard/pharmacy.py): no staff present, bag in staff area, staff area crowded,
repeated shelf touches, crouching at a shelf.
"""

from datetime import datetime

import cv2
import numpy as np
import pytest

from pharmacy_scenarios import Actor, H, Seg, W, box_of, run_scene, skeleton, zone
from pharmaguard.behavior import BehaviorEventType as E
from pharmaguard.config import PharmaGuardConfig, PharmacyConfig, SceneConfig
from pharmaguard.interaction import HandObservation
from pharmaguard.scene import SceneMonitor
from pharmaguard.tracker import TrackedPerson, TrackingResult


def fired(events, rule):
    return [e for e in events if e.event_type == rule and e.severity in ("WARNING", "ALERT")]


# --------------------------------------------------------------------------- camera tampering
def textured(seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 110, np.uint8)
    for _ in range(40):                                    # shelves, boxes, edges
        x, y = int(rng.integers(0, W - 60)), int(rng.integers(0, H - 60))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 120)), y + int(rng.integers(20, 90))),
                      tuple(int(c) for c in rng.integers(20, 235, 3)), -1)
    return img


FAST_SETTLE = SceneConfig(tamper_settle_sec=1.0)


def watch(frames, fps=9.0, cfg=FAST_SETTLE, pause_at=None):
    """[(seconds, image)] -> tampering events."""
    mon, events, t = SceneMonitor(cfg), [], 0.0
    for dur, img in frames:
        for _ in range(int(round(dur * fps))):
            if pause_at is not None and abs(t - pause_at) < 0.5 / fps:
                mon.pause_tampering(t)
            events += mon.check_frame(img, t)
            t += 1.0 / fps
    return fired(events, E.CAMERA_TAMPERING)


BASE = textured()


@pytest.mark.parametrize("fps", (5.0, 9.0, 15.0))
@pytest.mark.parametrize("bad, words", [
    (np.zeros((H, W, 3), np.uint8), "dark"),
    (np.full((H, W, 3), 128, np.uint8), "almost blank"),
    (cv2.GaussianBlur(BASE, (31, 31), 0), "less sharp"),
    (np.roll(BASE, 120, axis=1), "camera moved"),
    (textured(seed=7), "pointed elsewhere"),
])
def test_tampering_alarms(bad, words, fps):
    ev = watch([(3.0, BASE), (5.0, bad)], fps=fps)
    assert len(ev) == 1 and ev[0].severity == "ALERT" and words in ev[0].reasons[0], [e.reasons for e in ev]


def test_short_dark_or_person_passing_close_does_not_alarm():
    passing = BASE.copy()
    cv2.rectangle(passing, (200, 0), (360, H), (60, 50, 40), -1)     # someone walks right past the lens
    assert watch([(3.0, BASE), (1.5, np.zeros_like(BASE)), (2.0, BASE), (2.0, passing), (3.0, BASE)]) == []


def test_no_tampering_check_while_settling_and_new_reference_after_zones_saved():
    moved = np.roll(BASE, 120, axis=1)
    assert watch([(0.5, BASE), (0.4, np.zeros_like(BASE)), (3.0, BASE)]) == []     # inside the settle time
    # Zones saved at t=4 (camera re-aimed on purpose): the moved view becomes the new reference.
    assert watch([(3.0, BASE), (0.9, BASE), (6.0, moved)], pause_at=3.9) == []


# --------------------------------------------------------------------------- after hours
def _person(tid=1, cx=300.0, **kw):
    kp = skeleton(cx, **kw)
    return TrackedPerson(tracker_id=tid, current_box=box_of(kp), confidence=0.9, centroid=(0, 0), keypoints=kp)


def _after_hours(clock_hm, role, hours="08:00-20:00", seconds=2.0):
    cfg = SceneConfig(opening_hours=hours)
    mon = SceneMonitor(cfg, clock=lambda: datetime(2026, 12, 2, *clock_hm))
    res = TrackingResult({1: _person()}, [1], [], [])
    out = []
    for i in range(int(seconds * 9)):
        out += mon.update(res, W, i / 9, role=lambda tid: role)
    return fired(out, E.AFTER_HOURS_PRESENCE)


def test_person_in_view_after_hours_alarms_once():
    ev = _after_hours((23, 0), "customer")
    assert len(ev) == 1 and ev[0].severity == "ALERT" and "23:00, outside opening hours (08:00-20:00)" in ev[0].reasons[0]


@pytest.mark.parametrize("clock_hm, role, hours", [
    ((14, 0), "customer", "08:00-20:00"),     # open
    ((20, 15), "staff", "08:00-20:00"),       # staff closing down (within 30 min)
    ((7, 40), "staff", "08:00-20:00"),        # staff opening up
    ((23, 0), "customer", "22:00-06:00"),     # overnight opening hours
    ((23, 0), "customer", None),              # no opening hours set: rule not active
    ((23, 0), "pending", "08:00-20:00"),      # not yet known to be staff: wait
])
def test_no_after_hours_alarm(clock_hm, role, hours):
    assert _after_hours(clock_hm, role, hours) == []


def test_staff_outside_the_grace_and_customer_inside_it_are_flagged():
    assert _after_hours((21, 0), "staff") and _after_hours((20, 15), "customer")


# --------------------------------------------------------------------------- knife
def _knife_run(conf=0.6, near=True, scan_every=0.4, seconds=2.0, same_scan=False):
    cfg = SceneConfig(knife="ALARM")
    mon = SceneMonitor(cfg)
    p = _person(rw=(345.0, 200.0))
    hand = HandObservation(side="R", point=(345.0, 200.0), confidence=0.9)
    knife = np.array([330, 185, 370, 215], np.float32) if near else np.array([40, 40, 80, 70], np.float32)
    res = TrackingResult({1: p}, [1], [], [])
    out, last_scan = [], None
    for i in range(int(seconds * 10)):
        t = i / 10
        if last_scan is None or (not same_scan and t - last_scan >= scan_every - 1e-9):
            last_scan = t
        out += mon.update(res, W, t, hands=lambda tid: [hand], knife_boxes=[knife], knife_confs=[conf],
                          knife_scan_t=last_scan)
    return fired(out, E.KNIFE_SEEN)


def test_knife_near_a_hand_three_times_in_1_5_s_alarms():
    ev = _knife_run()
    assert len(ev) == 1 and ev[0].tracker_id == 1 and "near person #1's hand 3 times" in ev[0].reasons[0]


@pytest.mark.parametrize("kw", [dict(conf=0.4), dict(near=False), dict(scan_every=1.0), dict(same_scan=True)])
def test_weak_far_rare_or_repeated_knife_sightings_do_not_alarm(kw):
    assert _knife_run(**kw) == []


def test_knife_rule_off_by_default_and_adds_the_class_only_when_on():
    assert SceneConfig().knife == "off" and 43 not in PharmaGuardConfig().objects.target_classes
    assert 43 in PharmaGuardConfig(scene={"knife": "ALARM"}).objects.target_classes


# --------------------------------------------------------------------------- person on the floor
def _floor(seconds, **pose):
    mon = SceneMonitor(SceneConfig())
    res = TrackingResult({1: _person(**pose)}, [1], [], [])
    out = []
    for i in range(int(seconds * 9)):
        out += mon.update(res, W, i / 9)
    return fired(out, E.PERSON_ON_FLOOR)


def test_person_lying_for_10_s_alarms():
    ev = _floor(12.0, lying=True)
    assert len(ev) == 1 and ev[0].severity == "ALERT" and "lying on the floor for 10s" in ev[0].reasons[0]


@pytest.mark.parametrize("seconds, pose", [(6.0, dict(lying=True)), (15.0, {}), (15.0, dict(crouch=True))])
def test_short_lie_standing_or_crouching_is_not_on_the_floor(seconds, pose):
    assert _floor(seconds, **pose) == []


# --------------------------------------------------------------------------- area rules (staff area)
COUNTER = zone("Counter", "counter", 230, 0, 420, 480)
STAFF_AREA = zone("Behind_counter", "staff_area", 380, 0, 640, 480)
SHELF = zone("Shelf_A", "shelf", 60, 40, 260, 260)
LAYOUT = [SHELF, COUNTER, STAFF_AREA]


def test_customers_with_nobody_behind_the_counter_is_review():
    s = run_scene([Actor(2, 300, [Seg(14.0)])], LAYOUT, pharmacy=PharmacyConfig(no_staff_sec=10.0))
    ev = fired(s.events, E.NO_STAFF_PRESENT)
    assert [e.severity for e in ev] == ["WARNING"] and "nobody in Behind_counter for 10s" in ev[0].reasons[0]


def test_staff_behind_the_counter_means_no_no_staff_review():
    s = run_scene([Actor(1, 510, [Seg(14.0)]), Actor(2, 300, [Seg(14.0)])], LAYOUT,
                  pharmacy=PharmacyConfig(no_staff_sec=10.0))
    assert not fired(s.events, E.NO_STAFF_PRESENT)


LEFT_BAG = np.array([560, 300, 620, 380], np.float32)


def test_bag_left_in_staff_area_is_review():
    s = run_scene([Actor(1, 470, [Seg(8.0)])], LAYOUT, static_bags=[LEFT_BAG])
    ev = fired(s.events, E.BAG_IN_STAFF_AREA)
    assert [e.severity for e in ev] == ["WARNING"] and "handbag/backpack has been in Behind_counter" in ev[0].reasons[0]


def test_customer_carrying_a_bag_at_the_counter_is_not_a_bag_in_staff_area():
    s = run_scene([Actor(2, 300, [Seg(10.0)], bag=True)], LAYOUT)       # bag hangs over the staff area edge
    assert not fired(s.events, E.BAG_IN_STAFF_AREA)


def test_bag_in_staff_area_briefly_is_not_flagged():
    s = run_scene([Actor(1, 470, [Seg(3.0)])], LAYOUT, static_bags=[LEFT_BAG], tail=0.0)
    assert not fired(s.events, E.BAG_IN_STAFF_AREA)


WIDE_STAFF = zone("Behind_counter", "staff_area", 200, 0, 640, 480)


def test_three_people_in_staff_area_alarms_two_do_not():
    three = [Actor(i, cx, [Seg(6.0)]) for i, cx in ((1, 270), (2, 420), (3, 570))]
    ev = fired(run_scene(three, [WIDE_STAFF]).events, E.STAFF_AREA_CROWDED)
    assert [e.severity for e in ev] == ["ALERT"] and "3 people in Behind_counter (allowed: 2)" in ev[0].reasons[0]
    assert not fired(run_scene(three[:2], [WIDE_STAFF]).events, E.STAFF_AREA_CROWDED)


# --------------------------------------------------------------------------- repeated touches, crouching
REACH = (230.0, 110.0)


def _touches(between=None, **cfg):
    script = [Seg(1.0)]
    for k in range(3):
        script += [Seg(1.0, rw=REACH), Seg(1.0)]
        if k == 1 and between:
            script += between
    return run_scene([Actor(2, 170, script)], LAYOUT, pharmacy=PharmacyConfig(**cfg)).events


def test_repeated_shelf_touches_off_by_default():
    assert not fired(_touches(), E.REPEATED_SHELF_TOUCHES)


def test_repeated_shelf_touches_review_when_turned_on():
    ev = fired(_touches(repeated_shelf_touches="REVIEW"), E.REPEATED_SHELF_TOUCHES)
    assert [e.severity for e in ev] == ["WARNING"] and "touched Shelf_A 3 times" in ev[0].reasons[0]


def test_counter_visit_resets_repeated_touches():
    visit = [Seg(1.0, to=300), Seg(1.5), Seg(1.0, to=170)]
    assert not fired(_touches(between=visit, repeated_shelf_touches="REVIEW"), E.REPEATED_SHELF_TOUCHES)


@pytest.mark.parametrize("fps", (5.0, 9.0, 15.0))
def test_crouching_at_a_shelf_is_review(fps):
    s = run_scene([Actor(2, 170, [Seg(1.0), Seg(3.0, crouch=True), Seg(1.0)])], LAYOUT, fps=fps,
                  pharmacy=PharmacyConfig(crouching="REVIEW"))
    ev = fired(s.events, E.CROUCHING_AT_SHELF)
    assert [e.severity for e in ev] == ["WARNING"] and "crouched low at Shelf_A" in ev[0].reasons[0]


@pytest.mark.parametrize("script, zones", [
    ([Seg(5.0)], LAYOUT),                                                     # standing at the shelf
    ([Seg(1.0), Seg(1.0, crouch=True), Seg(2.0)], LAYOUT),                    # quick crouch (tie a shoe)
    ([Seg(1.0), Seg(3.0, crouch=True), Seg(1.0)], [COUNTER, STAFF_AREA]),     # crouching, but not at a shelf
])
def test_no_crouching_review(script, zones):
    s = run_scene([Actor(2, 170, script)], zones, pharmacy=PharmacyConfig(crouching="REVIEW"))
    assert not fired(s.events, E.CROUCHING_AT_SHELF)


# --------------------------------------------------------------------------- through the real pipeline
class _Stand:
    def __init__(self, kp):
        self.kp = kp

    def detect(self, frame):
        from pharmaguard.detector import DetectionResult
        return DetectionResult(xyxy=box_of(self.kp)[None], confidence=np.array([0.9], np.float32),
                               class_id=np.zeros(1, np.int32), class_name=["person"], keypoints=self.kp[None])

    def get_model_info(self):
        return {"device": "cpu", "model_name": "stand", "has_keypoints": True}


class _CountObjects(_Stand):
    calls = 0

    def detect(self, frame):
        from pharmaguard.detector import DetectionResult
        _CountObjects.calls += 1
        return DetectionResult()


def _pipeline(zones, frames, **scene):
    from pharmaguard.pipeline import PharmaGuardPipeline
    cfg = PharmaGuardConfig(scene=scene)
    cfg.objects.enabled = cfg.recording.enabled = False
    cfg.zones = zones
    p = PharmaGuardPipeline(cfg, detector=_Stand(skeleton(150.0)))
    _CountObjects.calls = 0
    p.object_detector = _CountObjects(None)
    for i, img in enumerate(frames):
        p.process_frame(img, timestamp=i / 10)
    return p


def test_pipeline_reports_a_covered_camera():
    p = _pipeline([SHELF], [BASE] * 120 + [np.zeros_like(BASE)] * 50)
    alerts = [a for a in p.alert_manager.alert_history if a.event_type == "CAMERA_TAMPERING"]
    assert len(alerts) == 1 and "dark" in alerts[0].message and p.alarm.snapshot().sounding


@pytest.mark.parametrize("zones, scene, lo, hi", [
    ([SHELF], {}, 0, 0),                                   # nothing needs bags: detector never runs
    ([SHELF, STAFF_AREA], {}, 4, 6),                       # bag-in-staff-area timer: every 2 s over 10 s
    ([SHELF], {"knife": "ALARM"}, 24, 26),                 # knife rule: every 0.4 s over 10 s
])
def test_object_detector_runs_only_as_often_as_the_rules_need(zones, scene, lo, hi):
    _pipeline(zones, [BASE] * 100, **scene)
    assert lo <= _CountObjects.calls <= hi


def test_person_leaving_a_plain_scene_is_not_a_blurred_lens():
    """Phone e2e finding: a plain wall whose only detail is a person; when they walk out the view must not count as
    'less sharp'. The reference follows the scene slowly, so the person is never all of its detail."""
    wall = np.full((H, W, 3), 70, np.uint8)
    cv2.rectangle(wall, (96, 48), (544, 264), (90, 110, 130), -1)
    person = wall.copy()
    for x in range(200, 440, 12):
        cv2.line(person, (x, 60), (x + 40, 460), (230, 230, 230), 3)     # lots of sharp edges
    assert watch([(25.0, person), (10.0, wall)]) == []
    assert len(watch([(25.0, person), (10.0, cv2.GaussianBlur(person, (41, 41), 0))])) == 1   # a real smear still is


def test_crouching_is_off_by_default_because_sitting_looks_the_same():
    """Owner run 2026-12-02: someone sitting down was flagged as crouching."""
    s = run_scene([Actor(2, 170, [Seg(1.0), Seg(5.0, crouch=True), Seg(1.0)])], LAYOUT)
    assert PharmacyConfig().crouching == "off" and not fired(s.events, E.CROUCHING_AT_SHELF)


def test_person_close_to_the_camera_is_not_camera_moved():
    """Owner run 2026-12-02: a person near the phone raised 'pointed elsewhere'. Their area is left out."""
    close = textured(seed=7).copy()
    close[:, :160] = BASE[:, :160]                              # 75% of the picture hidden by a person close up
    box = np.array([160, 0, 640, 480], np.float32)
    mon, events = SceneMonitor(FAST_SETTLE), []
    for i in range(90):                                         # 10 s at 9 fps: 3 s normal, then the person
        t = i / 9
        img, people = (BASE, []) if t < 3 else (close, [box])
        events += mon.check_frame(img, t, people=people)
    assert fired(events, E.CAMERA_TAMPERING) == []


def test_camera_moved_is_still_caught_with_a_person_in_one_corner():
    moved = np.roll(BASE, 120, axis=1)
    corner = np.array([0, 0, 120, 160], np.float32)
    mon, events = SceneMonitor(FAST_SETTLE), []
    for i in range(90):
        t = i / 9
        events += mon.check_frame(BASE if t < 3 else moved, t, people=[] if t < 3 else [corner])
    assert len(fired(events, E.CAMERA_TAMPERING)) == 1


def test_reference_is_not_taken_while_someone_is_in_view():
    mon = SceneMonitor(FAST_SETTLE)
    box = [np.array([100, 0, 300, 480], np.float32)]
    for i in range(17):                                         # 1.9 s: settle (1 s) + under one more settle
        mon.check_frame(BASE, i / 9, people=box)
    assert mon._ref is None                                     # still waiting for a view without people
    mon.check_frame(BASE, 31 / 9)
    assert mon._ref is not None


def test_covered_lens_is_caught_even_when_someone_never_leaves_the_view():
    box = [np.array([100, 0, 300, 480], np.float32)]
    mon, events = SceneMonitor(FAST_SETTLE), []
    for i in range(60):
        t = i / 9
        events += mon.check_frame(BASE if t < 2 else np.zeros_like(BASE), t, people=box)
    assert len(fired(events, E.CAMERA_TAMPERING)) == 1 and "dark" in fired(events, E.CAMERA_TAMPERING)[0].reasons[0]
