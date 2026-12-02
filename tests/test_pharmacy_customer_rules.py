"""Step 5 (pharmacy rules): customer rules. Each has a case that must fire and one that must NOT.

Layout (640x480, left to right): exit x 0-120 | shelf x 60-260, y 40-260 | counter x 230-420 | staff area x 380-640.
Customer at the shelf stands at cx 170, at the counter cx 300, at the exit cx 50. Staff stand at cx 510.
"""

import pytest

from pharmacy_scenarios import Actor, Seg, run_scene, zone
from pharmaguard.behavior import BehaviorEventType as E
from pharmaguard.config import BehaviorConfig, PharmacyConfig

EXIT = zone("Door", "exit", 0, 0, 120, 480)
SHELF = zone("Shelf_A", "shelf", 60, 40, 260, 260)
COUNTER = zone("Counter", "counter", 230, 0, 420, 480)
STAFF_AREA = zone("Behind_counter", "staff_area", 380, 0, 640, 480)
DRAWER = zone("Till", "cash_drawer", 560, 300, 640, 380)
LAYOUT = [EXIT, SHELF, COUNTER, STAFF_AREA, DRAWER]
AT_SHELF, AT_COUNTER, AT_EXIT, BEHIND = 170.0, 300.0, 50.0, 510.0
REACH = (AT_SHELF + 60, 110.0)                         # right wrist in the shelf, above the torso box
BAG_HAND = (AT_SHELF + 105, 310.0)                     # right wrist in the carried bag
CUST_HAND, STAFF_HAND = (400.0, 200.0), (410.0, 200.0)  # hands meet over the counter, above the bag
IN_DRAWER = (600.0, 330.0)
FPS = (5.0, 9.0, 15.0)


def staff(script):
    return Actor(1, BEHIND, [Seg(4.0)] + script)


def conceal():
    return [Seg(1.0), Seg(1.5, rw=REACH), Seg(0.3), Seg(1.2, rw=BAG_HAND), Seg(1.0)]


def to_exit():
    return [Seg(2.0, to=AT_EXIT), Seg(2.0), Seg(1.0, present=False)]


def sale_at_counter():
    """Customer walks to the counter and buys (handover, drawer, change); returns (customer segs, staff segs)."""
    cu = [Seg(2.0, to=AT_COUNTER), Seg(1.0, rw=CUST_HAND), Seg(5.0)]
    st = [Seg(1.0, lw=STAFF_HAND), Seg(1.0), Seg(1.0, rw=IN_DRAWER), Seg(1.0), Seg(1.0, lw=STAFF_HAND), Seg(1.0)]
    return cu, st


def rule_events(scene, rule):
    return [e for e in scene.of(rule) if e.severity in ("WARNING", "ALERT")]


# --------------------------------------------------------------------------- exit without paying
@pytest.mark.parametrize("fps", FPS)
def test_conceal_then_exit_without_paying_fires_review(fps):
    cu = Actor(2, AT_SHELF, conceal() + to_exit(), bag=True)
    s = run_scene([cu], LAYOUT, fps=fps)
    ev = rule_events(s, E.EXIT_WITHOUT_PAYING)
    assert len(ev) == 1 and ev[0].severity == "WARNING"
    assert "from Shelf_A to a bag" in ev[0].reasons[0] and "no completed transaction" in ev[0].reasons[0]


@pytest.mark.parametrize("fps", FPS)
def test_normal_purchase_then_exit_raises_nothing(fps):
    """Browse (shelf contact, no concealment), buy at the counter, leave: no alert of any kind."""
    cu_sale, st_sale = sale_at_counter()
    cu = Actor(2, AT_SHELF, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0)] + cu_sale + to_exit(), bag=True)
    st = Actor(1, BEHIND, [Seg(5.5)] + st_sale + [Seg(8.0)])      # hands meet at t 5.5-6.5
    s = run_scene([st, cu], LAYOUT, fps=fps)
    assert s.of(E.SHELF_CONTACT, 2) and s.of(E.TRANSACTION_COMPLETED, 2)
    assert s.alerts() == []


def test_paying_after_concealment_means_exit_is_not_flagged():
    cu_sale, st_sale = sale_at_counter()
    cu = Actor(2, AT_SHELF, conceal() + cu_sale + to_exit(), bag=True)
    st = Actor(1, BEHIND, [Seg(7.0)] + st_sale + [Seg(8.0)])      # hands meet at t 7-8
    s = run_scene([st, cu], LAYOUT)
    assert s.of(E.TRANSACTION_COMPLETED, 2) and not rule_events(s, E.EXIT_WITHOUT_PAYING)


def test_browse_then_exit_is_not_flagged_unless_literal_option_is_on():
    cu = Actor(2, AT_SHELF, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0)] + to_exit())
    assert not rule_events(run_scene([cu], LAYOUT), E.EXIT_WITHOUT_PAYING)
    literal = PharmacyConfig(exit_requires_concealment=False)
    cu = Actor(2, AT_SHELF, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0)] + to_exit())
    ev = rule_events(run_scene([cu], LAYOUT, pharmacy=literal), E.EXIT_WITHOUT_PAYING)
    assert len(ev) == 1 and "touched Shelf_A" in ev[0].reasons[0]


def test_exit_rule_level_is_configurable():
    cu = Actor(2, AT_SHELF, conceal() + to_exit(), bag=True)
    ev = rule_events(run_scene([cu], LAYOUT, pharmacy=PharmacyConfig(exit_without_paying="ALARM")),
                     E.EXIT_WITHOUT_PAYING)
    assert [e.severity for e in ev] == ["ALERT"] and ev[0].title.startswith("EXIT WITHOUT A COMPLETED SALE - ALARM")
    cu = Actor(2, AT_SHELF, conceal() + to_exit(), bag=True)
    assert not rule_events(run_scene([cu], LAYOUT, pharmacy=PharmacyConfig(exit_without_paying="off")),
                           E.EXIT_WITHOUT_PAYING)


# --------------------------------------------------------------------------- paid customer bags an item
LONG_CARRY = BehaviorConfig(carry_window_sec=30.0)     # so the shelf contact is still "being carried" after paying


def _shelf_then_buy_then_bag(pay: bool, reach_again: bool = False):
    cu_sale, st_sale = sale_at_counter()
    after = [Seg(1.0)]
    if reach_again:
        after += [Seg(2.0, to=AT_SHELF), Seg(1.5, rw=REACH), Seg(0.3)]
    else:
        after += [Seg(0.01)]
    cu = Actor(2, AT_SHELF, [Seg(1.0), Seg(1.5, rw=REACH), Seg(0.3)] + cu_sale + after, bag=True)
    cx = AT_SHELF if reach_again else AT_COUNTER
    cu.script += [Seg(1.2, rw=(cx + 105, 310.0)), Seg(4.0)]
    st_script = st_sale if pay else [Seg(1.0, lw=STAFF_HAND), Seg(5.0)]
    st = Actor(1, BEHIND, [Seg(4.8)] + st_script + [Seg(15.0)])   # hands meet at t 4.8-5.8
    return run_scene([st, cu], LAYOUT, behavior=LONG_CARRY)


def test_paid_customer_putting_item_in_bag_does_not_alarm():
    s = _shelf_then_buy_then_bag(pay=True)
    assert s.of(E.TRANSACTION_COMPLETED, 2)
    assert not s.of(E.HAND_TO_BAG, 2) and s.alerts(2) == []
    assert any("after paying" in e.description for e in s.of(E.BAG_REACH, 2))


def test_same_movement_without_paying_still_alarms():
    s = _shelf_then_buy_then_bag(pay=False)
    assert s.of(E.HAND_TO_BAG, 2) and "ALERT" in [e.severity for e in s.alerts(2)]


def test_new_shelf_contact_after_paying_rearms_grab_and_conceal():
    s = _shelf_then_buy_then_bag(pay=True, reach_again=True)
    assert s.of(E.TRANSACTION_COMPLETED, 2) and s.of(E.HAND_TO_BAG, 2)


# --------------------------------------------------------------------------- staff area, drawer, cabinet
@pytest.mark.parametrize("fps", FPS)
def test_customer_entering_staff_area_alarms_once(fps):
    cu = Actor(2, AT_COUNTER, [Seg(1.0), Seg(1.0, to=BEHIND), Seg(5.0)])
    ev = rule_events(run_scene([cu], LAYOUT, fps=fps), E.CUSTOMER_IN_STAFF_AREA)
    assert [e.severity for e in ev] == ["ALERT"] and "first seen on the shop floor" in ev[0].reasons[0]


def test_staff_in_staff_area_and_brief_customer_lean_do_not_alarm():
    st = staff([Seg(5.0)])
    lean = Actor(2, AT_COUNTER, [Seg(1.0), Seg(0.3, to=460), Seg(0.4), Seg(0.3, to=AT_COUNTER), Seg(2.0)])
    s = run_scene([st, lean], LAYOUT)
    assert not rule_events(s, E.CUSTOMER_IN_STAFF_AREA)


NEAR_DRAWER = zone("Till", "cash_drawer", 420, 280, 480, 360)
CABINET = zone("Cabinet", "controlled_cabinet", 420, 40, 500, 120)


def test_customer_hand_in_drawer_alarms_but_staff_hand_does_not():
    cu = Actor(2, AT_COUNTER, [Seg(1.0), Seg(1.0, rw=(440.0, 320.0)), Seg(1.0)])
    ev = rule_events(run_scene([cu], [COUNTER, STAFF_AREA, NEAR_DRAWER]), E.CUSTOMER_HAND_IN_DRAWER)
    assert [e.severity for e in ev] == ["ALERT"] and "cash drawer" in ev[0].reasons[0]
    st = Actor(1, BEHIND, [Seg(4.0), Seg(1.0, lw=(440.0, 320.0)), Seg(1.0)])
    assert not rule_events(run_scene([st], [COUNTER, STAFF_AREA, NEAR_DRAWER]), E.CUSTOMER_HAND_IN_DRAWER)


def test_customer_hand_in_cabinet_alarms():
    cu = Actor(2, AT_COUNTER, [Seg(1.0), Seg(1.0, rw=(450.0, 80.0)), Seg(1.0)])
    ev = rule_events(run_scene([cu], [COUNTER, STAFF_AREA, CABINET]), E.CUSTOMER_HAND_IN_CABINET)
    assert [e.severity for e in ev] == ["ALERT"]


def test_hands_held_in_front_of_body_are_not_in_a_cabinet_behind_it():
    behind_body = zone("Cabinet", "controlled_cabinet", 250, 180, 350, 260)
    cu = Actor(2, AT_COUNTER, [Seg(1.0), Seg(2.0, lw=(290.0, 225.0), rw=(310.0, 225.0)), Seg(1.0)])
    assert run_scene([cu], [COUNTER, behind_body]).alerts() == []


# --------------------------------------------------------------------------- loitering
LOITER = PharmacyConfig(loiter_sec=20.0)


@pytest.mark.parametrize("fps", FPS)
def test_long_stay_at_shelves_without_counter_visit_is_review(fps):
    cu = Actor(2, AT_SHELF, [Seg(25.0)])
    ev = rule_events(run_scene([cu], LAYOUT, fps=fps, pharmacy=LOITER), E.LOITERING)
    assert [e.severity for e in ev] == ["WARNING"] and "without going to the counter" in ev[0].reasons[0]


def test_counter_visit_resets_the_shelf_time():
    cu = Actor(2, AT_SHELF, [Seg(15.0), Seg(1.5, to=AT_COUNTER), Seg(2.0), Seg(1.5, to=AT_SHELF), Seg(15.0)])
    assert not rule_events(run_scene([cu], LAYOUT, pharmacy=LOITER), E.LOITERING)


# --------------------------------------------------------------------------- through the real pipeline
def test_rule_alarm_reaches_the_siren_with_its_own_title():
    import numpy as np
    from pharmacy_scenarios import H, W
    from pharmaguard.config import PharmaGuardConfig
    from pharmaguard.detector import BaseDetector, DetectionResult
    from pharmaguard.pipeline import PharmaGuardPipeline

    frames = Actor(2, AT_COUNTER, [Seg(1.0), Seg(1.0, to=BEHIND), Seg(3.0)]).states(10.0)

    class Replay(BaseDetector):
        i = 0

        def detect(self, frame):
            kp, box, _ = frames[min(self.i, len(frames) - 1)]
            self.i += 1
            return DetectionResult(xyxy=box[None], confidence=np.array([0.9], np.float32),
                                   class_id=np.zeros(1, np.int32), class_name=["person"], keypoints=kp[None])

        def get_model_info(self):
            return {"device": "cpu", "model_name": "replay", "has_keypoints": True}

    cfg = PharmaGuardConfig()
    cfg.objects.enabled = cfg.recording.enabled = False
    cfg.zones = LAYOUT
    p = PharmaGuardPipeline(cfg, detector=Replay())
    for i in range(len(frames)):
        out = p.process_frame(np.zeros((H, W, 3), np.uint8), timestamp=i / 10)
    alerts = p.alert_manager.alert_history
    # Per-person score (TECHNICAL_DECISIONS §26): the rule is an event worth the ALARM threshold, so the visit alarms
    # at once and the rule shows in the person's history.
    assert [a.event_type for a in alerts] == ["SUSPICION_ALERT"]
    assert alerts[0].title.startswith("ALARM - review now: person #") and alerts[0].severity == "ALERT"
    assert any("customer in staff area: Customer #" in r for r in alerts[0].reasons)
    assert p.alarm.snapshot().sounding
    tid = out.metadata["overlay"]["persons"][0]["id"]
    assert p.person_view(tid).level == 2                     # red box
