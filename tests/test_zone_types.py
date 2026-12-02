"""Zone types (TECHNICAL_DECISIONS §28): rules read the TYPE, never the name; one type table drives labels, colours,
the editor and the monitor legend; 'ignore' silences everything inside it; old zone files get guessed types."""

import json
import sys

import numpy as np
import pytest

from pharmacy_scenarios import H, W, Actor, Seg, box_of, run_scene, skeleton, zone
from pharmaguard.behavior import BehaviorEventType as E
from pharmaguard.config import (ZONE_STYLES, ZONE_TYPES, PersonScoreConfig, ShelfZone, guess_zone_type, zone_kind,
                                zone_label)
from pharmaguard.zone_tools import layout_warnings, zone_type_table

REACH = (230.0, 110.0)                                       # right wrist in a shelf at x 60-260, y 40-260


# --------------------------------------------------------------------------- the type table
def test_every_type_has_label_colour_kind_and_help():
    assert set(ZONE_STYLES) == set(ZONE_TYPES)
    for t, s in ZONE_STYLES.items():
        assert s["label"] and s["color"].startswith("#") and len(s["color"]) == 7 and s["help"]
        assert zone_kind(t) == s["kind"] in ("contact", "presence", "ignore")
    assert [zone_kind(t) for t in ("shelf", "cash_drawer", "controlled_cabinet")] == ["contact"] * 3
    assert [zone_kind(t) for t in ("counter", "staff_area", "exit")] == ["presence"] * 3
    assert zone_kind("ignore") == "ignore"
    assert len({s["color"] for s in ZONE_STYLES.values()}) == len(ZONE_STYLES)     # one colour per type
    assert [t["type"] for t in zone_type_table()] == list(ZONE_STYLES)


@pytest.mark.parametrize("name, ztype, label", [
    ("Shelf_A", "shelf", "SHELF A"), ("Painkillers", "shelf", "SHELF PAINKILLERS"), ("Counter_1", "counter", "CASHIER 1"),
    ("Staff_area_1", "staff_area", "STAFF SIDE 1"), ("Behind_counter", "staff_area", "STAFF SIDE"),
    ("Till", "cash_drawer", "DRAWER"), ("Cabinet", "controlled_cabinet", "CONTROLLED"), ("Door", "exit", "EXIT"),
    ("Walkway", "ignore", "IGNORE")])
def test_live_view_labels(name, ztype, label):
    assert zone_label(name, ztype) == label


@pytest.mark.parametrize("name, ztype", [
    ("Shelf_A", "shelf"), ("Painkillers", "shelf"), ("Counter_1", "counter"), ("Cashier", "counter"),
    ("Behind_counter", "staff_area"), ("Staff side", "staff_area"), ("Till", "cash_drawer"), ("Cash_drawer_1", "cash_drawer"),
    ("Controlled_cabinet", "controlled_cabinet"), ("Front door", "exit"), ("Exit_1", "exit"), ("Walkway", "ignore")])
def test_type_is_guessed_from_old_names(name, ztype):
    assert guess_zone_type(name) == ztype
    assert ShelfZone(name=name).zone_type == ztype              # a zone loaded without a type gets the guess
    assert ShelfZone(name=name, zone_type="shelf").zone_type == "shelf"   # an explicit type always wins


# --------------------------------------------------------------------------- rules read the type, not the name
def test_rules_use_the_type_not_the_name():
    """A zone NAMED 'Exit' but typed shelf is a shelf; a zone NAMED 'Shelf_B' but typed exit is the exit."""
    shelf_named_exit = zone("Exit", "shelf", 60, 40, 260, 260)
    exit_named_shelf = zone("Shelf_B", "exit", 0, 380, 120, 480)
    cu = Actor(2, 170, [Seg(1.0), Seg(1.2, rw=REACH), Seg(1.0), Seg(2.0, to=50), Seg(2.0)])
    s = run_scene([cu], [shelf_named_exit, exit_named_shelf], score=PersonScoreConfig())
    assert s.of(E.SHELF_CONTACT, 2)[0].zone_name == "Exit"                     # contact, by type 'shelf'
    closed = [e for e in s.scored if e.event_type == E.INCIDENT_CLOSED and "reached Shelf_B" in e.description]
    assert closed                                                               # exit, by type 'exit'


# --------------------------------------------------------------------------- ignore / walkway
WALKWAY = zone("Walkway", "ignore", 0, 380, W, 480)            # the floor strip where people's feet are
SHELF = zone("Shelf_A", "shelf", 60, 40, 260, 260)


def test_person_standing_in_a_walkway_raises_no_zone_events():
    s = run_scene([Actor(2, 170, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0)])], [SHELF, WALKWAY], score=PersonScoreConfig())
    assert not s.of(E.SHELF_CONTACT) and not s.verdicts()
    s = run_scene([Actor(2, 170, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0)])], [SHELF], score=PersonScoreConfig())
    assert s.of(E.SHELF_CONTACT)                                                # same reach, no walkway: contact


def test_hand_inside_an_ignore_zone_counts_for_nothing():
    over_shelf = zone("Ignore_top", "ignore", 200, 80, 260, 140)               # covers the reaching hand only
    s = run_scene([Actor(2, 170, [Seg(1.0), Seg(1.5, rw=REACH), Seg(1.0)])], [SHELF, over_shelf])
    assert not s.of(E.SHELF_CONTACT)


def test_walkway_does_not_change_roles_or_record_zones():
    staff_side = zone("Staff_side", "staff_area", 380, 380, W, 480)
    walk = zone("Walkway", "ignore", 120, 380, 380, 480)
    # Staff member established behind the counter, then crosses the walkway and comes back: still staff.
    st = Actor(1, 510, [Seg(4.0), Seg(1.0, to=250), Seg(2.0), Seg(1.0, to=510), Seg(2.0)])
    s = run_scene([st], [staff_side, walk], score=PersonScoreConfig())
    assert s.role_at(1, 7.5) == "staff"
    hist = [e.detail for e in s.engine.ledger.history(1)]
    assert not any("Walkway" in d for d in hist)


# --------------------------------------------------------------------------- missing-zone warnings
def _z(name, t):
    return {"name": name, "zone_type": t, "polygon_normalized": [[0.1, 0.1], [0.2, 0.1], [0.2, 0.2]]}


def test_missing_zone_warnings_say_what_breaks():
    full = [_z(n, t) for n, t in (("S", "shelf"), ("C", "counter"), ("St", "staff_area"), ("D", "cash_drawer"),
                                   ("Cab", "controlled_cabinet"), ("E", "exit"))]
    assert layout_warnings(full) == []
    no_exit = layout_warnings([z for z in full if z["zone_type"] != "exit"])
    assert len(no_exit) == 1 and "walk-out rule can't work without an exit zone" in no_exit[0]["breaks"]
    cashier_only = layout_warnings([_z("S", "shelf"), _z("C", "counter"), _z("E", "exit")])
    assert [w["problem"] for w in cashier_only] == ["Cashier zone without a staff side."]
    assert "Nobody can become staff" in cashier_only[0]["breaks"]
    cab = layout_warnings([_z("S", "shelf"), _z("Cab", "controlled_cabinet"), _z("E", "exit")])
    assert any("including the pharmacist's" in w["breaks"] for w in cab)
    assert layout_warnings([])[0]["problem"] == "No zones drawn."


# --------------------------------------------------------------------------- camera server: old files, checks, types
def _server(monkeypatch, tmp_path):
    from test_phone_cameras import _load_server
    srv = _load_server(monkeypatch, "none")
    monkeypatch.setattr(sys.modules["pg_bridge"], "ZONES_DIR", tmp_path)
    return srv


def test_old_zone_file_without_types_loads_with_guesses_and_asks_to_confirm(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    srv = _server(monkeypatch, tmp_path)
    poly = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.3], [0.1, 0.3]]
    (tmp_path / "old.json").write_text(json.dumps({"camera_id": "old", "zones": [
        {"name": "Front door", "polygon_normalized": poly}, {"name": "Shelf_A", "polygon_normalized": poly}]}))
    c = TestClient(srv.app)
    j = c.get("/api/cameras/old/zones").json()
    assert {z["name"]: z["zone_type"] for z in j["zones"]} == {"Front door": "exit", "Shelf_A": "shelf"}
    assert sorted(j["guessed"]) == ["Front door", "Shelf_A"]
    saved = c.put("/api/cameras/old/zones", json={"zones": j["zones"]}).json()
    assert saved["guessed"] == []                                               # saving writes the types
    on_disk = json.loads((tmp_path / "old.json").read_text())["zones"]
    assert [z["zone_type"] for z in on_disk] == ["exit", "shelf"]


def test_check_and_types_endpoints(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    srv = _server(monkeypatch, tmp_path)
    c = TestClient(srv.app)
    types = c.get("/api/zone-types").json()["types"]
    assert [t["type"] for t in types] == list(ZONE_TYPES) and types[-1]["label"] == "IGNORE"
    j = c.post("/api/zones/check", json={"zones": [_z("S", "shelf"), _z("C", "counter")]}).json()
    assert j["ok"] and [w["problem"] for w in j["layout_warnings"]] == ["No exit zone.",
                                                                         "Cashier zone without a staff side."]
    assert c.post("/api/zones/check", json={"zones": [{"name": "x"}]}).status_code == 400


# --------------------------------------------------------------------------- views use the type table
def test_video_overlay_and_browser_payload_use_type_colours_and_labels():
    from pharmaguard.annotator import TYPE_COLORS, SecurityAnnotator
    from pharmaguard.config import DisplayConfig
    from pharmaguard.pipeline import PharmaGuardPipeline
    from pharmaguard.config import PharmaGuardConfig
    zones = [ShelfZone(name="Counter_1", zone_type="counter", polygon_normalized=[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]])]
    out = SecurityAnnotator(DisplayConfig()).draw_shelf_zones(np.zeros((H, W, 3), np.uint8), zones, {})
    border = out[int(0.1 * H), int(0.3 * W)]                                    # a pixel on the top edge
    assert np.allclose(border.astype(int), TYPE_COLORS["counter"], atol=25)   # anti-aliased edge of the type colour
    cfg = PharmaGuardConfig()
    cfg.recording.enabled = cfg.objects.enabled = False
    cfg.zones = zones
    payload = PharmaGuardPipeline(cfg).process_frame(np.zeros((H, W, 3), np.uint8), timestamp=0.0).metadata["overlay"]
    z = payload["zones"][0]
    assert (z["type"], z["label"], z["color"]) == ("counter", "CASHIER 1", ZONE_STYLES["counter"]["color"])


def test_editor_and_monitor_pages_use_the_type_table():
    import os
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pharmguard-camera", "server",
                        "templates")
    editor = open(os.path.join(root, "zones.html"), encoding="utf-8").read()
    for part in ("/api/zone-types", "/api/zones/check", "Confirm type", "Move corners", "layout_warnings", "guessed",
                 "setPointerCapture"):
        assert part in editor, part
    monitor = open(os.path.join(root, "monitor.html"), encoding="utf-8").read()
    assert "/api/zone-types" in monitor and 'id="legend"' in monitor
