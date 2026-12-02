"""Zone accuracy (TECHNICAL_DECISIONS §27): CONTACT zones by wrist only, PRESENCE zones by the foot point only."""

import numpy as np
import pytest

from pharmacy_scenarios import H, W, Actor, Seg, box_of, run_scene, skeleton, zone
from pharmaguard.behavior import BehaviorEventType as E
from pharmaguard.config import BehaviorConfig, ZoneTestConfig, zone_kind
from pharmaguard.interaction import foot_point, observe_person, zone_polygons_px
from pharmaguard.tracker import TrackedPerson

WHOLE_FRAME_SHELF = zone("Big_shelf", "shelf", 0, 0, W, H)
SHELF = zone("Shelf_A", "shelf", 60, 40, 260, 260)


def person(kp):
    return TrackedPerson(tracker_id=1, current_box=box_of(kp), confidence=0.9, centroid=(0, 0), keypoints=kp)


def test_zone_kinds():
    assert [zone_kind(t) for t in ("shelf", "cash_drawer", "controlled_cabinet")] == ["contact"] * 3
    assert [zone_kind(t) for t in ("counter", "staff_area", "exit")] == ["presence"] * 3


def test_contact_never_uses_the_person_box():
    """Body fully inside a huge shelf zone, hands resting at the sides: no hand is in contact."""
    obs = observe_person(person(skeleton(320)), zone_polygons_px([WHOLE_FRAME_SHELF], W, H), [], BehaviorConfig())
    assert all(h.shelf_zone is None for h in obs.hands)        # resting wrists are inside the torso box


def test_whole_frame_shelf_standing_still_raises_no_contact():
    s = run_scene([Actor(2, 320, [Seg(6.0)])], [WHOLE_FRAME_SHELF])
    assert not s.of(E.SHELF_CONTACT)


def test_low_confidence_wrist_is_not_contact():
    kp = skeleton(170, rw=(230.0, 110.0))
    polys = zone_polygons_px([SHELF], W, H)
    assert observe_person(person(kp), polys, [], BehaviorConfig()).hands[1].shelf_zone == "Shelf_A"
    kp[10, 2] = 0.30                                            # below contact_keypoint_min_conf 0.35
    assert observe_person(person(kp), polys, [], BehaviorConfig()).hands[1].shelf_zone is None
    strict = ZoneTestConfig(contact_keypoint_min_conf=0.95)
    kp[10, 2] = 0.9
    assert observe_person(person(kp), polys, [], BehaviorConfig(), strict).hands[1].shelf_zone is None


def test_foot_point_is_ankles_else_box_bottom():
    kp = skeleton(300)
    (x, y), src = foot_point(box_of(kp), kp, 0.35)
    assert src == "ankles" and (x, y) == pytest.approx((300.0, 450.0))
    kp[15, 2] = kp[16, 2] = 0.1                                 # ankles hidden (behind a counter)
    box = box_of(kp)
    (x, y), src = foot_point(box, kp, 0.35)
    assert src == "box" and (x, y) == pytest.approx(((box[0] + box[2]) / 2, box[3]))
    assert foot_point(box, None, 0.35)[1] == "box"


def test_presence_zone_uses_the_foot_point_not_the_box():
    """Counter drawn on the floor at the far right: a person whose BOX mostly covers it but whose FEET are outside
    is not at the counter; a person standing in it is."""
    from pharmaguard.pharmacy import PharmacyRules
    counter = zone("Counter", "counter", 330, 380, 640, 480)
    polys = PharmacyRules([counter])._polys("counter", W, H)
    near = skeleton(300)                                        # feet at x 278-322: left of the counter
    feet_out = foot_point(box_of(near), near, 0.35)[0]
    assert PharmacyRules._in_area(feet_out, polys) is None
    on = skeleton(450)
    assert PharmacyRules._in_area(foot_point(box_of(on), on, 0.35)[0], polys) == "Counter"


def test_score_history_records_presence_zones_only():
    """zone entered/left = presence zones by foot point; a shelf (contact zone) never appears as 'zone entered'."""
    from pharmaguard.config import PersonScoreConfig
    exit_ = zone("Door", "exit", 0, 380, 120, 480)
    s = run_scene([Actor(2, 170, [Seg(2.0), Seg(2.0, to=50), Seg(2.0)])], [WHOLE_FRAME_SHELF, exit_],
                  score=PersonScoreConfig())
    closed = [e for e in s.scored if e.event_type == E.INCIDENT_CLOSED and "reached Door" in e.description]
    assert closed
    hist = s.engine.ledger.history(2)          # visit closed at the exit: nothing left open for #2
    assert hist == []


# --------------------------------------------------------------------------- step 2: debounce
REACH = (230.0, 110.0)                         # right wrist in Shelf_A, above the torso
FPS = (5.0, 9.0, 15.0)


@pytest.mark.parametrize("fps", FPS)
def test_hand_reaching_into_shelf_for_1s_is_contact(fps):
    s = run_scene([Actor(2, 170, [Seg(1.0), Seg(1.0, rw=REACH), Seg(1.0)])], [SHELF], fps=fps)
    assert len(s.of(E.SHELF_CONTACT, 2)) == 1


@pytest.mark.parametrize("fps", FPS)
def test_hand_flicking_through_shelf_is_not_contact(fps):
    s = run_scene([Actor(2, 170, [Seg(1.0), Seg(0.3, rw=REACH), Seg(1.0)])], [SHELF], fps=fps)
    assert not s.of(E.SHELF_CONTACT)


def test_contact_time_is_configurable():
    from pharmaguard.behavior import PharmacyBehaviorAnalyzer
    from pharmaguard.config import BehaviorConfig as BC
    import pharmacy_scenarios as ps
    real = ps.PharmacyBehaviorAnalyzer
    ps.PharmacyBehaviorAnalyzer = lambda zones, cfg: real(zones, cfg, ZoneTestConfig(contact_min_sec=1.5))
    try:
        s = run_scene([Actor(2, 170, [Seg(1.0), Seg(1.0, rw=REACH), Seg(1.0)])], [SHELF])
    finally:
        ps.PharmacyBehaviorAnalyzer = real
    assert not s.of(E.SHELF_CONTACT)


@pytest.mark.parametrize("fps", FPS)
def test_customer_hand_in_drawer_needs_the_contact_time(fps):
    from pharmaguard.config import PharmacyConfig
    drawer = zone("Till", "cash_drawer", 560, 300, 640, 380)   # actor at x 470: resting hands (x 425 / 515) outside
    cfg = PharmacyConfig(customer_hand_in_drawer="ALARM")
    flick = run_scene([Actor(2, 470, [Seg(1.0), Seg(0.3, rw=(600.0, 330.0)), Seg(1.0)])], [drawer], fps=fps,
                      pharmacy=cfg)
    held = run_scene([Actor(2, 470, [Seg(1.0), Seg(1.0, rw=(600.0, 330.0)), Seg(1.0)])], [drawer], fps=fps,
                     pharmacy=cfg)
    assert not flick.of(E.CUSTOMER_HAND_IN_DRAWER) and held.of(E.CUSTOMER_HAND_IN_DRAWER)


@pytest.mark.parametrize("fps", FPS)
def test_presence_needs_one_second(fps):
    """Stepping into the exit zone for half a second is not an exit; staying 1.5 s is."""
    from pharmaguard.config import PersonScoreConfig
    exit_ = zone("Door", "exit", 0, 380, 120, 480)
    brief = run_scene([Actor(2, 200, [Seg(1.0), Seg(0.01, to=60), Seg(0.5), Seg(0.01, to=200), Seg(2.0)])],
                      [SHELF, exit_], fps=fps, score=PersonScoreConfig())
    stay = run_scene([Actor(2, 200, [Seg(1.0), Seg(0.01, to=60), Seg(1.5), Seg(0.01, to=200), Seg(2.0)])],
                     [SHELF, exit_], fps=fps, score=PersonScoreConfig())

    def reached(s):
        return [e for e in s.scored if e.event_type == E.INCIDENT_CLOSED and "reached Door" in e.description]
    assert not reached(brief) and reached(stay)


# --------------------------------------------------------------------------- step 3: pass-through filter
WIDE_SHELF = zone("Long_shelf", "shelf", 0, 40, W, 260)
ARM_IN = (60.0, 110.0)          # right wrist raised to shelf height, 60 px in front of the body (rel)


@pytest.mark.parametrize("fps", FPS)
def test_person_walking_past_a_shelf_is_no_contact(fps):
    """Walking past (~1 body height/s) with an arm inside the shelf zone the whole way: no contact."""
    walk = Actor(2, 40, [Seg(0.5), Seg(1.5, to=600, rw=ARM_IN, rel=True), Seg(0.5)])
    assert not run_scene([walk], [WIDE_SHELF], fps=fps).of(E.SHELF_CONTACT)


@pytest.mark.parametrize("fps", FPS)
def test_walking_past_a_huge_shelf_with_hands_down_is_no_contact(fps):
    walk = Actor(2, 40, [Seg(0.5), Seg(1.5, to=600), Seg(0.5)])
    assert not run_scene([walk], [WHOLE_FRAME_SHELF], fps=fps).of(E.SHELF_CONTACT)


@pytest.mark.parametrize("fps", FPS)
def test_slow_browse_along_a_shelf_is_contact(fps):
    """Same arm, moving slowly along the shelf (browsing): contact."""
    browse = Actor(2, 100, [Seg(0.5), Seg(3.0, to=160, rw=ARM_IN, rel=True), Seg(0.5)])
    assert run_scene([browse], [WIDE_SHELF], fps=fps).of(E.SHELF_CONTACT)


@pytest.mark.parametrize("fps", FPS)
def test_stop_then_reach_is_contact(fps):
    s = run_scene([Actor(2, 40, [Seg(1.0, to=320), Seg(1.2), Seg(1.0, rw=ARM_IN, rel=True), Seg(0.5)])],
                  [WIDE_SHELF], fps=fps)
    assert len(s.of(E.SHELF_CONTACT)) == 1


@pytest.mark.parametrize("fps", FPS)
def test_dwell_then_move_off_quickly_still_counts(fps):
    """Stood at the shelf, then turned away fast with the hand still in it (grab and go): not filtered."""
    s = run_scene([Actor(2, 300, [Seg(1.5), Seg(0.15, rw=ARM_IN, rel=True),
                                  Seg(0.6, to=560, rw=ARM_IN, rel=True), Seg(0.5)])], [WIDE_SHELF], fps=fps)
    assert s.of(E.SHELF_CONTACT)


def test_pass_through_filter_can_be_switched_off():
    import pharmacy_scenarios as ps
    real = ps.PharmacyBehaviorAnalyzer
    ps.PharmacyBehaviorAnalyzer = lambda zones, cfg: real(zones, cfg, ZoneTestConfig(pass_through_speed=0))
    try:
        walk = Actor(2, 40, [Seg(0.5), Seg(1.5, to=600, rw=ARM_IN, rel=True), Seg(0.5)])
        assert run_scene([walk], [WIDE_SHELF]).of(E.SHELF_CONTACT)
    finally:
        ps.PharmacyBehaviorAnalyzer = real
