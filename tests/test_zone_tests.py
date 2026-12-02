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


# --------------------------------------------------------------------------- step 4: zone editor size warning + split
def test_area_fraction_and_oversize_warning_for_contact_zones_only():
    from pharmaguard.zone_tools import area_fraction, oversized_contact_zones
    big = [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]
    small = [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]]
    assert area_fraction(big) == pytest.approx(0.5) and area_fraction(small) == pytest.approx(0.04)
    zones = [{"name": "Wall", "zone_type": "shelf", "polygon_normalized": big},
             {"name": "Till", "zone_type": "cash_drawer", "polygon_normalized": small},
             {"name": "Floor", "zone_type": "staff_area", "polygon_normalized": big}]   # presence zones may be big
    w = oversized_contact_zones(zones, 0.30)
    assert len(w) == 1 and "'Wall' covers 50%" in w[0] and "split" in w[0]


def test_split_follows_the_outline_and_keeps_the_area():
    from pharmaguard.zone_tools import area_fraction, split_polygon, split_zone
    slanted = [[0.1, 0.2], [0.9, 0.1], [0.9, 0.4], [0.1, 0.5]]           # a shelf seen at an angle
    pieces = split_polygon(slanted, 4)
    assert len(pieces) == 4
    assert sum(area_fraction(p) for p in pieces) == pytest.approx(area_fraction(slanted), abs=1e-3)
    for p in pieces:
        assert all(0.1 - 1e-6 <= x <= 0.9 + 1e-6 and 0.1 - 1e-6 <= y <= 0.5 + 1e-6 for x, y in p)
    z = {"name": "Shelf_A", "zone_type": "shelf", "polygon_normalized": slanted, "prolonged_presence_sec": 20}
    parts = split_zone(z, 3)
    assert [p["name"] for p in parts] == ["Shelf_A_1", "Shelf_A_2", "Shelf_A_3"]
    assert all(p["zone_type"] == "shelf" and p["prolonged_presence_sec"] == 20 for p in parts)
    assert split_zone(z, 1) == [z]


def _camera_server(monkeypatch, tmp_path):
    import sys
    from test_phone_cameras import _load_server
    srv = _load_server(monkeypatch, "none")
    monkeypatch.setattr(sys.modules["pg_bridge"], "ZONES_DIR", tmp_path)   # never touch the real zone files
    return srv


def test_camera_server_split_endpoint_and_size_warnings(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    srv = _camera_server(monkeypatch, tmp_path)
    c = TestClient(srv.app)
    shelf = {"name": "Wall", "zone_type": "shelf", "polygon_normalized": [[0, 0], [1, 0], [1, 0.6], [0, 0.6]]}
    r = c.post("/api/zones/split", json={"zone": shelf, "parts": 3}).json()
    assert r["ok"] and [z["name"] for z in r["zones"]] == ["Wall_1", "Wall_2", "Wall_3"]
    assert c.post("/api/zones/split", json={"zone": shelf, "parts": 9}).status_code == 400
    j = c.put("/api/cameras/cam1/zones", json={"zones": [shelf]}).json()
    assert j["max_contact_zone_frac"] == pytest.approx(0.30) and "'Wall' covers 60%" in j["warnings"][0]
    assert c.put("/api/cameras/cam1/zones", json={"zones": r["zones"]}).json()["warnings"] == []   # 20% each


def test_zone_editors_show_size_and_split():
    import os
    from pharmaguard.ui_zones import zones_summary
    page = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pharmguard-camera",
                             "server", "templates", "zones.html"), encoding="utf-8").read()
    for part in ("/api/zones/split", "max_contact_zone_frac", "% of picture", "too large to judge hands"):
        assert part in page, part
    zones = [{"name": "Wall", "zone_type": "shelf", "prolonged_presence_sec": 20,
              "polygon_normalized": [[0, 0], [1, 0], [1, 0.6], [0, 0.6]]}]
    md = zones_summary(zones, [], 0.30)
    assert "| Wall | shelf | hands | 60% |" in md and "too large to judge hands" in md


# --------------------------------------------------------------------------- step 5: debug overlay
def _replay_pipeline(actor, zones, fps=9.0, debug=True):
    from pharmaguard.config import PharmaGuardConfig
    from pharmaguard.detector import DetectionResult
    from pharmaguard.pipeline import PharmaGuardPipeline
    states = actor.states(fps)

    class Replay:
        i = 0

        def detect(self, frame):
            st = states[min(self.i, len(states) - 1)]
            self.i += 1
            kp, box, _ = st
            return DetectionResult(xyxy=box[None], confidence=np.array([0.9], np.float32),
                                   class_id=np.zeros(1, np.int32), class_name=["person"], keypoints=kp[None])

        def get_model_info(self):
            return {"device": "cpu", "model_name": "replay", "has_keypoints": True}

    cfg = PharmaGuardConfig()
    cfg.objects.enabled = cfg.recording.enabled = False
    cfg.scene.tampering = "off"
    cfg.zones = zones
    cfg.zone_tests.debug_overlay = debug
    return PharmaGuardPipeline(cfg, detector=Replay()), len(states)


def test_debug_overlay_labels_zone_events_with_their_trigger_point():
    counter = zone("Counter", "counter", 380, 400, 640, 480)
    actor = Actor(1, 170, [Seg(1.0), Seg(1.2, rw=REACH), Seg(1.0), Seg(1.0, to=500), Seg(2.0)])
    p, n = _replay_pipeline(actor, [SHELF, counter])
    seen = set()
    for i in range(n):
        p.process_frame(np.zeros((H, W, 3), np.uint8), timestamp=i / 9.0)
        for texts in p._debug_labels().values():
            seen.update(texts)
    assert "Shelf_A <- R wrist" in seen and "Counter <- foot (ankles)" in seen, seen
    hist = " | ".join(f"{e.kind}: {e.detail}" for e in p.person_score.ledger.history(1))
    assert "shelf_contact: Shelf_A [R wrist]" in hist and "zone_entered: Counter [foot (ankles)]" in hist


def test_debug_overlay_draws_foot_and_wrist_points_only_when_on():
    actor = Actor(1, 320, [Seg(2.0)])
    frames = {}
    for debug in (False, True):
        p, n = _replay_pipeline(actor, [SHELF], debug=debug)
        for i in range(n):
            out = p.process_frame(np.zeros((H, W, 3), np.uint8), timestamp=i / 9.0)
        frames[debug] = out.annotated_frame_rgb
    foot = (320, 450)                                               # ankles midpoint of the standing skeleton
    patch_on = frames[True][foot[1] - 8:foot[1] + 8, foot[0] - 8:foot[0] + 8].astype(int)
    patch_off = frames[False][foot[1] - 8:foot[1] + 8, foot[0] - 8:foot[0] + 8].astype(int)
    assert np.abs(patch_on - patch_off).sum() > 0                   # the foot cross is drawn
    assert not np.array_equal(frames[True], frames[False])


def test_debug_switch_on_camera_server_reaches_every_camera(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from pharmaguard.config import PharmaGuardConfig
    from pharmaguard.pipeline import PharmaGuardPipeline
    srv = _camera_server(monkeypatch, tmp_path)
    c = TestClient(srv.app)
    cfg = PharmaGuardConfig()
    cfg.recording.enabled = False
    p = PharmaGuardPipeline(cfg)
    srv.bridge._pipelines["cam1"] = p
    assert c.get("/api/cameras").json()["debug_on"] is False
    assert c.post("/api/debug", json={"on": True}).json()["debug_on"] is True
    assert p.config.zone_tests.debug_overlay is True and c.get("/api/cameras").json()["debug_on"] is True
    c.post("/api/debug", json={"on": False})
    assert p.config.zone_tests.debug_overlay is False
    assert c.post("/api/debug", content=b"nope").status_code == 400


def test_dashboard_debug_checkbox_sets_the_option():
    from pharmaguard.config import PharmaGuardConfig
    from pharmaguard.pipeline import PharmaGuardPipeline
    from pharmaguard.ui import create_pharmaguard_ui
    cfg = PharmaGuardConfig()
    cfg.recording.enabled = cfg.objects.enabled = False
    p = PharmaGuardPipeline(cfg)
    fns = {getattr(f.fn, "__name__", ""): f.fn for f in create_pharmaguard_ui(p).fns.values()}
    fns["set_debug_overlay"](True)
    assert p.config.zone_tests.debug_overlay is True


def test_demo_config_zone_tests_section_matches_defaults():
    import os
    from pharmaguard.config import PharmaGuardConfig
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "demo_shelf.yaml")
    assert PharmaGuardConfig.load_from_yaml(path).zone_tests == ZoneTestConfig()
