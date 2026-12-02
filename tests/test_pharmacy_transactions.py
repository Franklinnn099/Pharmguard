"""Step 4 (pharmacy rules): counter transactions. Information only: a transaction must never raise an alert.

Layout (640x480): staff area x 380-640 (staff stand at cx 510); counter (customer side + counter top) x 230-420
(customer stands at cx 300); cash drawer x 560-640, y 300-380 (staff right hand). Hands meet at x ~405 over the counter.
"""

import numpy as np
import pytest

from pharmacy_scenarios import Actor, H, Seg, W, run_scene, zone
from pharmaguard.annotator import SecurityAnnotator
from pharmaguard.behavior import BehaviorEventType as E
from pharmaguard.config import DisplayConfig, PharmacyConfig

STAFF_AREA = zone("Behind_counter", "staff_area", 380, 0, 640, 480)
COUNTER = zone("Counter", "counter", 230, 0, 420, 480)
DRAWER = zone("Till", "cash_drawer", 560, 300, 640, 380)
LAYOUT = [STAFF_AREA, COUNTER, DRAWER]
CUST_HAND, STAFF_HAND = (400.0, 250.0), (410.0, 250.0)       # 10 px apart, midpoint over the counter
IN_DRAWER = (600.0, 330.0)
FPS = (5.0, 9.0, 15.0)


def staff(script):
    return Actor(1, 510, [Seg(4.0)] + script)                  # staff from t=0 (staff at t=3)


def customer(script, arrive=2.0):
    return Actor(2, 100, [Seg(arrive, to=300)] + script)       # walks up to the counter


def sale(change=True):
    """Handover at t 4-5, drawer at 6-7, (change at 8-9). Customer waits at the counter until t 11."""
    st = [Seg(1.0, lw=STAFF_HAND), Seg(1.0), Seg(1.0, rw=IN_DRAWER), Seg(1.0)]
    st += [Seg(1.0, lw=STAFF_HAND), Seg(4.0)] if change else [Seg(5.0)]
    cu = [Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(6.0)]
    return staff(st), customer(cu)


def kinds(scene):
    return [e.event_type for e in scene.events if e.event_type.value.startswith("TRANSACTION")]


@pytest.mark.parametrize("fps", FPS)
def test_purchase_with_change_completes_and_marks_customer_paid(fps):
    seen = {}

    def watch(t, s):
        for c, _, stage in s.rules.transactions():
            seen.setdefault(stage, t)

    s = run_scene(list(sale(change=True)), LAYOUT, fps=fps, on_frame=watch)
    assert kinds(s) == [E.TRANSACTION_HANDOVER, E.TRANSACTION_PAYMENT, E.TRANSACTION_CHANGE,
                        E.TRANSACTION_COMPLETED]
    assert set(seen) == {"HANDOVER", "PAYMENT"} and 4.0 <= seen["HANDOVER"] < 5.0 and 6.0 <= seen["PAYMENT"] < 7.0
    assert "with change" in s.of(E.TRANSACTION_COMPLETED)[0].description
    assert s.alerts() == []                                   # transactions never raise alerts


@pytest.mark.parametrize("fps", FPS)
def test_purchase_without_change_completes_when_customer_leaves(fps):
    st, _ = sale(change=False)
    cu = customer([Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(2.5), Seg(1.5, to=100), Seg(3.0)])
    paid = {}
    s = run_scene([st, cu], LAYOUT, fps=fps, on_frame=lambda t, sc: paid.setdefault(t, sc.rules.is_paid(2)))
    assert kinds(s)[-1] == E.TRANSACTION_COMPLETED and "left the counter" in s.of(E.TRANSACTION_COMPLETED)[0].description
    assert paid[min(t for t in paid if t >= 9.5)] and s.alerts() == []      # paid while still in view


def test_purchase_without_change_completes_when_change_window_ends():
    st, _ = sale(change=False)
    cu = customer([Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(12.0)])          # stays at the counter
    s = run_scene([st, cu], LAYOUT, pharmacy=PharmacyConfig(change_window_sec=4.0))
    assert kinds(s)[-1] == E.TRANSACTION_COMPLETED and "no change given" in s.of(E.TRANSACTION_COMPLETED)[0].description


def test_handover_without_drawer_step_is_abandoned_and_customer_not_paid():
    st = staff([Seg(1.0, lw=STAFF_HAND), Seg(10.0)])
    cu = customer([Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(10.0)])
    s = run_scene([st, cu], LAYOUT, pharmacy=PharmacyConfig(payment_window_sec=5.0))
    assert kinds(s) == [E.TRANSACTION_HANDOVER, E.TRANSACTION_ABANDONED]
    assert not s.rules.is_paid(2) and s.alerts() == []


def test_drawer_after_the_payment_window_is_not_payment():
    st = staff([Seg(1.0, lw=STAFF_HAND), Seg(6.0), Seg(1.0, rw=IN_DRAWER), Seg(2.0)])
    cu = customer([Seg(2.0), Seg(1.0, rw=CUST_HAND), Seg(9.0)])
    s = run_scene([st, cu], LAYOUT, pharmacy=PharmacyConfig(payment_window_sec=4.0))
    assert E.TRANSACTION_PAYMENT not in kinds(s) and not s.rules.is_paid(2)


@pytest.mark.parametrize("cust, staff_hand", [
    ((430.0, 250.0), (440.0, 250.0)),       # close, but they meet over the staff area, not the counter
    ((370.0, 250.0), (430.0, 250.0)),       # over the counter, but 60 px apart (limit 38 px at 640 wide)
])
def test_no_handover_unless_wrists_meet_over_the_counter(cust, staff_hand):
    st = staff([Seg(2.0, lw=staff_hand), Seg(2.0)])
    cu = customer([Seg(2.0), Seg(2.0, rw=cust), Seg(1.0)])
    assert kinds(run_scene([st, cu], LAYOUT)) == []


def test_no_handover_with_someone_not_yet_staff():
    st = Actor(1, 510, [Seg(1.0), Seg(1.5, lw=STAFF_HAND), Seg(1.0)])     # only 2.5 s in the staff area
    cu = Actor(2, 300, [Seg(1.0), Seg(1.5, rw=CUST_HAND), Seg(1.0)])
    assert kinds(run_scene([st, cu], LAYOUT)) == []


def test_brief_touch_is_not_a_handover():
    st = staff([Seg(0.15, lw=STAFF_HAND), Seg(2.0)])
    cu = customer([Seg(2.0), Seg(0.15, rw=CUST_HAND), Seg(2.0)])
    assert kinds(run_scene([st, cu], LAYOUT, fps=10.0)) == []


def test_transaction_strip_is_drawn():
    ann = SecurityAnnotator(DisplayConfig())
    blank = np.zeros((H, W, 3), np.uint8)
    assert not ann.draw_transactions(blank.copy(), []).any()
    assert ann.draw_transactions(blank.copy(), [(2, 1, "PAYMENT")]).any()
