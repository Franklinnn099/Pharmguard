"""Step 6 (pharmacy rules): staff rules. Each has a case that must fire and one that must NOT.

Layout (640x480): counter x 230-420 (customer at cx 300) | staff area x 380-640 (staff at cx 510).
Cash drawer x 560-640, y 300-380 (staff right hand at 600,330). Controlled cabinet x 560-640, y 40-130 (600,90).
The staff member's own handbag sits beside them at x 390-430, y 300-380 (left hand at 410,340), clear of the
resting left hand (465,355).
"""

import numpy as np
import pytest

from pharmacy_scenarios import Actor, Seg, run_scene, zone
from pharmaguard.behavior import BehaviorEventType as E
from pharmaguard.config import PharmacyConfig

COUNTER = zone("Counter", "counter", 230, 0, 420, 480)
STAFF_AREA = zone("Behind_counter", "staff_area", 380, 0, 640, 480)
DRAWER = zone("Till", "cash_drawer", 560, 300, 640, 380)
CABINET = zone("Cabinet", "controlled_cabinet", 560, 40, 640, 130)
LAYOUT = [COUNTER, STAFF_AREA, DRAWER, CABINET]
STAFF_BAG = np.array([390, 300, 430, 380], np.float32)
IN_DRAWER, IN_CABINET, IN_BAG = (600.0, 330.0), (600.0, 90.0), (410.0, 340.0)
AT_HIP = (532.0, 298.0)                               # right wrist at the right hip, elbow bent
CUST_HAND, STAFF_HAND = (400.0, 200.0), (410.0, 200.0)
FPS = (5.0, 9.0, 15.0)


def staff(script, wait=4.0):
    return Actor(1, 510, [Seg(wait)] + script)        # staff from t=3


def fired(scene, rule):
    return [e for e in scene.of(rule) if e.severity in ("WARNING", "ALERT")]


def run(actors, pharmacy=None, **kw):
    # The staff member's own bag stands in the staff area here; 'bag in staff area' (step 7b, tested separately)
    # would rightly flag it, so it is off for these drawer/cabinet tests.
    cfg = (pharmacy or PharmacyConfig()).model_copy(update={"bag_in_staff_area": "off"})
    return run_scene(actors, LAYOUT, static_bags=[STAFF_BAG], pharmacy=cfg, **kw)


# --------------------------------------------------------------------------- drawer -> bag / pocket
@pytest.mark.parametrize("fps", FPS)
def test_drawer_to_bag_with_no_sale_alarms(fps):
    s = run([staff([Seg(1.0, rw=IN_DRAWER), Seg(0.5), Seg(1.0, lw=IN_BAG), Seg(1.0)])], fps=fps)
    ev = fired(s, E.STAFF_DRAWER_TO_BAG)
    assert [e.severity for e in ev] == ["ALERT"]
    assert "from the cash drawer (Till) to a handbag/backpack" in ev[0].reasons[0]
    assert "no transaction in progress" in ev[0].reasons[0]


def test_drawer_to_bag_after_the_window_is_not_flagged():
    s = run([staff([Seg(1.0, rw=IN_DRAWER), Seg(5.0), Seg(1.0, lw=IN_BAG), Seg(1.0)])])
    assert not fired(s, E.STAFF_DRAWER_TO_BAG)


def _sale(staff_after_drawer):
    st = staff([Seg(1.0, lw=STAFF_HAND), Seg(1.0), Seg(1.0, rw=IN_DRAWER)] + staff_after_drawer + [Seg(4.0)])
    cu = Actor(2, 100, [Seg(2.0, to=300), Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(9.0)])
    return run([st, cu])


@pytest.mark.parametrize("fps", FPS)
def test_drawer_opened_during_a_sale_raises_nothing(fps):
    st = staff([Seg(1.0, lw=STAFF_HAND), Seg(1.0), Seg(1.0, rw=IN_DRAWER), Seg(1.0), Seg(1.0, lw=STAFF_HAND),
                Seg(3.0)])
    cu = Actor(2, 100, [Seg(2.0, to=300), Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(9.0)])
    s = run([st, cu], fps=fps)
    assert s.of(E.TRANSACTION_PAYMENT) and s.alerts() == []


def test_drawer_then_bag_during_a_sale_is_not_drawer_to_bag():
    s = _sale([Seg(0.5), Seg(1.0, lw=IN_BAG)])
    assert s.of(E.TRANSACTION_PAYMENT) and not fired(s, E.STAFF_DRAWER_TO_BAG)


def test_drawer_to_pocket_is_review():
    s = run([staff([Seg(1.0, rw=IN_DRAWER), Seg(0.3), Seg(1.0, rw=AT_HIP), Seg(1.0)])])
    ev = fired(s, E.STAFF_DRAWER_TO_POCKET)
    assert [e.severity for e in ev] == ["WARNING"] and "to the hip/pocket" in ev[0].reasons[0]


def test_brief_hand_at_hip_after_drawer_is_not_pocket():
    """Closing the drawer brushes the hip: under staff_pocket_hold_sec (0.6 s) it does not count."""
    s = run([staff([Seg(1.0, rw=IN_DRAWER), Seg(0.3), Seg(0.3, rw=AT_HIP), Seg(2.0)])], fps=10.0)
    assert not fired(s, E.STAFF_DRAWER_TO_POCKET)


# --------------------------------------------------------------------------- drawer with no customer
def test_drawer_opened_with_no_customer_at_counter_is_review():
    s = run([staff([Seg(1.0, rw=IN_DRAWER), Seg(2.0)])])
    ev = fired(s, E.DRAWER_WITHOUT_CUSTOMER)
    assert [e.severity for e in ev] == ["WARNING"] and "no customer was at the counter" in ev[0].reasons[0]


def test_drawer_opened_with_customer_at_counter_is_not_flagged():
    cu = Actor(2, 300, [Seg(8.0)])
    s = run([staff([Seg(1.0, rw=IN_DRAWER), Seg(2.0)]), cu])
    assert not fired(s, E.DRAWER_WITHOUT_CUSTOMER)


# --------------------------------------------------------------------------- controlled cabinet
@pytest.mark.parametrize("target, rule", [(dict(lw=IN_BAG), E.STAFF_CABINET_TO_BAG),
                                          (dict(rw=AT_HIP), E.STAFF_CABINET_TO_POCKET)])
def test_cabinet_to_bag_or_pocket_alarms(target, rule):
    s = run([staff([Seg(1.0, rw=IN_CABINET), Seg(0.5), Seg(1.0, **target), Seg(1.0)])])
    ev = fired(s, rule)
    assert [e.severity for e in ev] == ["ALERT"] and "controlled cabinet (Cabinet)" in ev[0].reasons[0]


def test_cabinet_without_bag_or_pocket_is_not_flagged():
    s = run([staff([Seg(1.0, rw=IN_CABINET), Seg(3.0)])])
    assert s.alerts() == []


# --------------------------------------------------------------------------- handover with no drawer step
def _handover_only(**cfg):
    st = staff([Seg(1.0, lw=STAFF_HAND), Seg(8.0)])
    cu = Actor(2, 100, [Seg(2.0, to=300), Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(8.0)])
    return run([st, cu], pharmacy=PharmacyConfig(payment_window_sec=5.0, **cfg))


def test_handover_without_drawer_is_off_by_default():
    assert not fired(_handover_only(), E.HANDOVER_WITHOUT_DRAWER)


def test_handover_without_drawer_flags_staff_when_turned_on():
    ev = fired(_handover_only(handover_without_drawer="REVIEW"), E.HANDOVER_WITHOUT_DRAWER)
    assert [(e.tracker_id, e.severity) for e in ev] == [(1, "WARNING")]


def test_handover_with_drawer_step_is_not_flagged_even_when_on():
    st = staff([Seg(1.0, lw=STAFF_HAND), Seg(1.0), Seg(1.0, rw=IN_DRAWER), Seg(6.0)])
    cu = Actor(2, 100, [Seg(2.0, to=300), Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(8.0)])
    s = run([st, cu], pharmacy=PharmacyConfig(handover_without_drawer="REVIEW"))
    assert not fired(s, E.HANDOVER_WITHOUT_DRAWER)


# --------------------------------------------------------------------------- re-arm and bag detector demand
def test_same_staff_rule_fires_again_after_rearm_time():
    once = [Seg(1.0, rw=IN_DRAWER), Seg(0.5), Seg(1.0, lw=IN_BAG), Seg(1.0)]
    s = run([staff(once + [Seg(4.0)] + once)], pharmacy=PharmacyConfig(rule_rearm_sec=60.0))
    assert len(fired(s, E.STAFF_DRAWER_TO_BAG)) == 1
    s = run([staff(once + [Seg(4.0)] + once)], pharmacy=PharmacyConfig(rule_rearm_sec=5.0))
    assert len(fired(s, E.STAFF_DRAWER_TO_BAG)) == 2


def test_bag_detector_is_wanted_after_a_drawer_visit():
    seen = []
    run([staff([Seg(1.0, rw=IN_DRAWER), Seg(5.0)])], fps=10.0,
        on_frame=lambda t, sc: seen.append((round(t, 1), sc.rules.needs_bag_context(t))))
    want = dict(seen)
    assert not want[3.0] and want[4.5] and want[6.0] and not want[9.0]
