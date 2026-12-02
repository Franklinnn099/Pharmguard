"""Per-person event history and score (pharmaguard/ledger.py): normal purchase OK, walk-out ALARM, mixed REVIEW."""
import pytest

from pharmaguard.config import PersonScoreConfig
from pharmaguard.ledger import ALARM, OK, REVIEW, PersonLedger


def test_normal_purchase_is_ok():
    led2 = PersonLedger()                         # browse, pay at the counter, then bag the item and leave
    for t, k in [(0, "zone_entered"), (2, "shelf_contact"), (8, "handover"), (12, "transaction_completed"),
                 (15, "hand_to_bag"), (20, "exit")]:
        if k == "exit":
            v = led2.exit(1, t)
        else:
            assert led2.add(1, k, t) is None, k
    assert v.level == OK and v.final and not PersonLedger.needs_alert(v)
    assert v.score == pytest.approx(1 - 4 + 3)


def test_walk_out_after_bagging_is_alarm_with_history_as_reason():
    led = PersonLedger()
    led.add(7, "zone_entered", 0.0, "Shelf A")
    led.add(7, "shelf_contact", 1.0, "Shelf A")
    early = led.add(7, "hand_to_bag", 2.5, "Shelf A")
    assert early is not None and early.level == REVIEW                     # 1 + 3 = 4 during the visit
    v = led.exit(7, 6.0, "Exit")
    assert v.level == ALARM and PersonLedger.needs_alert(v)                # + exit unpaid 3 = 7
    reasons = v.reasons()
    assert reasons[0].startswith("t+0.0s zone entered: Shelf A")
    assert any("hand to bag: Shelf A (+3)" in r for r in reasons)
    assert reasons[-1].startswith("t+6.0s exit after concealment unpaid")
    assert all(w not in " ".join(reasons).lower() for w in ("theft", "steal", "shoplift"))


def test_mixed_case_pays_for_something_but_pockets_after_is_review():
    led = PersonLedger()
    for t, k in [(0, "shelf_contact"), (3, "hand_to_pocket"), (10, "handover"), (14, "transaction_completed"),
                 (16, "shelf_contact")]:
        led.add(3, k, t)
    v = led.exit(3, 30)                                                    # 1 + 2 - 4 + 1 = 0, paid after pocket
    assert v.level == OK
    led = PersonLedger()
    for t, k in [(0, "shelf_contact"), (8, "handover"), (12, "transaction_completed"), (16, "shelf_contact"),
                 (17, "hand_to_pocket")]:
        led.add(3, k, t)
    v = led.exit(3, 25)                                                    # 1 - 4 + 1 + 2 + 3 = 3: pocket after paying
    assert v.level == REVIEW and PersonLedger.needs_alert(v)


def test_browsing_alone_never_reaches_review():
    led = PersonLedger()
    for i in range(30):
        assert led.add(2, "shelf_contact", float(i)) is None
    assert led.score(2) == pytest.approx(PersonScoreConfig().browsing_cap)
    assert led.exit(2, 40).level == OK


def test_former_instant_rule_still_alarms_at_once():
    v = PersonLedger().add(4, "customer_hand_in_drawer", 1.0, "Till")
    assert v is not None and v.level == ALARM and not v.final


def test_alarm_raised_once_per_visit():
    led = PersonLedger()
    assert led.add(5, "customer_in_staff_area", 0).level == ALARM
    assert led.add(5, "hand_to_bag", 1) is None
    assert not PersonLedger.needs_alert(led.exit(5, 2))


def test_relink_keeps_history_through_id_loss():
    led = PersonLedger()
    led.add(10, "shelf_contact", 0)
    led.add(10, "hand_to_bag", 1)                                          # REVIEW raised on ID 10
    assert led.relink(10, 11) and led.history(10) == []
    assert [e.kind for e in led.history(11)] == ["shelf_contact", "hand_to_bag"]
    v = led.exit(11, 5)
    assert v.level == ALARM and PersonLedger.needs_alert(v)
    assert not led.relink(99, 100)


def test_thresholds_are_validated():
    with pytest.raises(ValueError):
        PersonScoreConfig(review_threshold=5, alarm_threshold=4)
    with pytest.raises(ValueError):
        PersonScoreConfig(browsing_cap=3, review_threshold=3)
