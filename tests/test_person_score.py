"""Cross-zone reasoning (TECHNICAL_DECISIONS §26): per-person visit history + score through the behaviour engine and
pharmacy rules. Normal purchase = OK, walk-out = ALARM, mixed case = REVIEW; history is the reason; the history
survives a short ID loss (ReID re-link)."""

import os

import numpy as np
import pytest

from pharmacy_scenarios import H, W, Actor, Seg, run_scene
from test_pharmacy_customer_rules import (AT_COUNTER, AT_SHELF, BEHIND, LAYOUT, REACH, conceal, sale_at_counter,
                                          to_exit)
from pharmaguard.behavior import BehaviorEvent, BehaviorEventType as E
from pharmaguard.config import BehaviorConfig, PersonScoreConfig
from pharmaguard.person_score import PersonScoreEngine, colour_embedding, load_reid_encoder
from pharmaguard.tracker import TrackedPerson, TrackingResult

FPS = (5.0, 9.0, 15.0)
SCORE = PersonScoreConfig()
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def closed(scene, tid):
    """INFO events closing a visit for this person (verdict OK)."""
    return [e for e in scene.scored if e.event_type == E.INCIDENT_CLOSED and e.tracker_id == tid
            and "visit verdict" in e.description]


@pytest.mark.parametrize("fps", FPS)
def test_normal_purchase_is_ok(fps):
    """Browse, buy at the counter, leave through the door: verdict OK, nothing for staff."""
    cu_sale, st_sale = sale_at_counter()
    cu = Actor(2, AT_SHELF, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0)] + cu_sale + to_exit(), bag=True)
    st = Actor(1, BEHIND, [Seg(5.5)] + st_sale + [Seg(8.0)])
    s = run_scene([st, cu], LAYOUT, fps=fps, score=SCORE)
    assert s.of(E.TRANSACTION_COMPLETED, 2)
    assert s.verdicts() == []
    end = closed(s, 2)
    assert end and "verdict OK" in end[0].description and "reached Door" in end[0].description


@pytest.mark.parametrize("fps", FPS)
def test_walk_out_is_alarm_with_history_as_reason(fps):
    """Shelf -> bag -> out through the door, no sale: REVIEW during the visit, ALARM at the exit."""
    cu = Actor(2, AT_SHELF, conceal() + to_exit(), bag=True)
    s = run_scene([cu], LAYOUT, fps=fps, score=SCORE)
    v = s.verdicts(2)
    assert [e.severity for e in v] == ["WARNING", "ALERT"]
    alarm = v[1]
    assert alarm.incident_id == v[0].incident_id and alarm.score >= SCORE.alarm_threshold
    text = " | ".join(alarm.reasons)
    for step in ("shelf contact: Shelf_A", "hand to bag", "zone entered: Door", "exit after concealment unpaid"):
        assert step in text, (step, text)
    assert "at exit" in alarm.title and "theft" not in text.lower()


@pytest.mark.parametrize("fps", FPS)
def test_mixed_case_buys_one_item_then_bags_another_is_review(fps):
    """Pays at the counter, then goes back to the shelf, puts a second item in the bag and leaves: REVIEW only."""
    cu_sale, st_sale = sale_at_counter()
    cu = Actor(2, AT_SHELF, [Seg(1.0), Seg(1.5, rw=REACH), Seg(0.3)] + cu_sale
               + [Seg(2.0, to=AT_SHELF), Seg(1.5, rw=REACH), Seg(0.3), Seg(1.2, rw=(AT_SHELF + 105, 310.0)), Seg(1.0)]
               + to_exit(), bag=True)
    st = Actor(1, BEHIND, [Seg(4.8)] + st_sale + [Seg(20.0)])
    s = run_scene([st, cu], LAYOUT, fps=fps, score=SCORE, behavior=BehaviorConfig(carry_window_sec=30.0))
    assert s.of(E.TRANSACTION_COMPLETED, 2) and s.of(E.HAND_TO_BAG, 2)
    v = s.verdicts(2)
    assert [e.severity for e in v] == ["WARNING"]
    text = " | ".join(v[0].reasons)
    assert "transaction completed" in text and "(-4)" in text and "exit after concealment unpaid" in text


def test_browsing_never_reaches_review_through_the_score():
    cu = Actor(2, AT_SHELF, [Seg(1.0)] + [Seg(1.0, rw=REACH), Seg(1.0)] * 8 + to_exit())
    s = run_scene([cu], LAYOUT, score=SCORE)
    assert len(s.of(E.SHELF_CONTACT, 2)) >= 5 and s.verdicts() == []


def test_staff_area_rule_alarms_at_once_and_is_in_the_history():
    cu = Actor(2, AT_SHELF, [Seg(1.0), Seg(2.0, to=BEHIND), Seg(3.0)])
    s = run_scene([cu], LAYOUT, score=SCORE)
    v = s.verdicts(2)
    assert [e.severity for e in v] == ["ALERT"] and "during the visit" in v[0].title
    assert any("customer in staff area" in r for r in v[0].reasons)
    assert not [e for e in s.scored if e.event_type == E.CUSTOMER_IN_STAFF_AREA]     # not a separate alert


def test_leaving_view_without_exit_zone_decides_at_tracker_drop():
    layout = [z for z in LAYOUT if z.zone_type != "exit"]
    cu = Actor(2, AT_SHELF, conceal() + [Seg(1.0, present=False)], bag=True)
    s = run_scene([cu], layout, score=SCORE)
    v = s.verdicts(2)
    assert [e.severity for e in v] == ["WARNING", "ALERT"]
    assert any("left the camera view" in r for r in v[1].reasons)


# --------------------------------------------------------------------------- ReID re-link
def _result(people, lost=()):
    persons = {tid: TrackedPerson(tracker_id=tid, current_box=np.array(box, np.float32), confidence=0.9,
                                  centroid=(0, 0)) for tid, box in people.items()}
    return TrackingResult(tracked_persons=persons, active_ids=list(persons), new_ids=[], lost_ids=list(lost))


def _frame(colour_left, colour_right=(0, 0, 0)):
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :320] = colour_left
    img[:, 320:] = colour_right
    return img


def test_history_survives_id_loss_via_appearance():
    eng = PersonScoreEngine(LAYOUT, SCORE, encoder=colour_embedding)
    red, blue = (0, 0, 200), (200, 0, 0)
    box = [100, 80, 240, 460]
    eng.update(_result({5: box}), _frame(red), W, H, 0.0,
               [BehaviorEvent(E.SHELF_CONTACT, 5, "Shelf_A", 0.0), BehaviorEvent(E.HAND_TO_BAG, 5, "Shelf_A", 1.0)])
    out = eng.update(_result({}, lost=[5]), _frame(red), W, H, 3.0, [])           # tracker dropped #5
    assert [e.severity for e in out if e.severity != "INFO"] == ["ALERT"]           # verdict decided at once
    out = eng.update(_result({9: [400, 80, 540, 460]}), _frame((0, 0, 0), blue), W, H, 4.0, [])
    assert eng.relinks == 0                                                         # different clothes: new person
    out = eng.update(_result({9: [400, 80, 540, 460], 6: box}), _frame(red, blue), W, H, 5.0, [])
    assert eng.relinks == 1 and any("re-identified as person #5" in e.description for e in out)
    kinds = [e.kind for e in eng.ledger.history(6)]
    assert kinds[:2] == ["shelf_contact", "hand_to_bag"] and "relinked" in kinds
    # Coming back does not raise the same alarm again; their exit later is decided once, not twice.
    out = eng.update(_result({9: [400, 80, 540, 460]}, lost=[6]), _frame((0, 0, 0), blue), W, H, 8.0, [])
    assert not [e for e in out if e.severity == "ALERT"]


def test_relink_window_expires():
    eng = PersonScoreEngine(LAYOUT, PersonScoreConfig(relink_window_sec=2.0), encoder=colour_embedding)
    red = (0, 0, 200)
    eng.update(_result({5: [100, 80, 240, 460]}), _frame(red), W, H, 0.0,
               [BehaviorEvent(E.SHELF_CONTACT, 5, "Shelf_A", 0.0)])
    eng.update(_result({}, lost=[5]), _frame(red), W, H, 1.0, [])
    eng.update(_result({}), _frame(red), W, H, 3.5, [])                             # window over: visit closed
    eng.update(_result({6: [100, 80, 240, 460]}), _frame(red), W, H, 4.0, [])
    assert eng.relinks == 0 and not eng.ledger.is_open(5)


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, "yolo11n-cls.pt")), reason="ReID weights not present")
def test_reid_encoder_prefers_the_same_person():
    import cv2
    import ultralytics
    from pharmaguard.person_score import _cos
    img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "zidane.jpg"))
    enc = load_reid_encoder(os.path.join(REPO, "yolo11n-cls.pt"), "auto")   # the detector default device
    assert enc is not None and not callable(getattr(enc, "__wrapped__", None))
    a = np.array([[310, 400, 380, 640]], np.float32)       # left person (xywh)
    b = np.array([[1000, 400, 400, 640]], np.float32)      # right person
    shifted = a + np.array([[12, 8, 0, 0]], np.float32)    # same person, box moved a little
    ea, eb, es = (np.asarray(enc(img, x)[0]).ravel() for x in (a, b, shifted))
    assert _cos(ea, es) > _cos(ea, eb)


def test_demo_config_score_section_matches_defaults():
    from pharmaguard.config import PharmaGuardConfig
    assert PharmaGuardConfig.load_from_yaml(os.path.join(REPO, "configs", "demo_shelf.yaml")).score == SCORE


def test_camera_server_finds_the_reid_model(monkeypatch):
    import sys
    server = os.path.join(REPO, "pharmguard-camera", "server")
    monkeypatch.syspath_prepend(server)
    monkeypatch.chdir(server)                       # the camera server runs from its own folder
    sys.modules.pop("pg_bridge", None)
    import pg_bridge
    cfg = pg_bridge.PharmaGuardBridge("none")._make_config("c")
    if os.path.exists(os.path.join(REPO, "yolo11n-cls.pt")):
        assert os.path.isabs(cfg.score.reid_model) and os.path.exists(cfg.score.reid_model)
