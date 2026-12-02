"""Step 2 (pharmacy rules): zone types. Old zone files (no type) must keep working as shelves."""

import json
import sys

import numpy as np
import pytest

from behavior_scenarios import Actor, H, W, run_actors
from pharmaguard.annotator import SecurityAnnotator
from pharmaguard.behavior import BehaviorEventType as E
from pharmaguard.config import ZONE_TYPES, DisplayConfig, ShelfZone
from pharmaguard.ui_zones import draft_to_zone, new_draft, add_point

SHELF = [[0.15, 0.10], [0.85, 0.10], [0.85, 0.55], [0.15, 0.55]]   # behaviour_scenarios' shelf geometry
SERVER_DIR = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "pharmguard-camera" / "server")


def test_zone_types_are_the_pharmacy_layout():
    from pharmaguard.config import ZONE_STYLES
    assert ZONE_TYPES == ("shelf", "counter", "staff_area", "cash_drawer", "controlled_cabinet", "exit", "ignore")
    assert set(ZONE_STYLES) == set(ZONE_TYPES)                 # every type has a label, colour and kind


def test_zone_without_type_is_a_shelf_and_bad_type_is_rejected():
    assert ShelfZone(name="old", polygon_normalized=SHELF).zone_type == "shelf"
    assert ShelfZone(name="c", polygon_normalized=SHELF, zone_type="counter").zone_type == "counter"
    with pytest.raises(ValueError):
        ShelfZone(name="x", polygon_normalized=SHELF, zone_type="till")


def test_camera_zone_validation_keeps_type_and_old_files_load(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(SERVER_DIR)
    sys.modules.pop("pg_bridge", None)
    import pg_bridge
    ok, err = pg_bridge.validate_zones([{"name": "Till", "polygon_normalized": SHELF, "zone_type": "cash_drawer"},
                                        {"name": "Old", "polygon_normalized": SHELF}])
    assert err == "" and [z["zone_type"] for z in ok] == ["cash_drawer", "shelf"]
    assert "unknown type" in pg_bridge.validate_zones([{"name": "a", "polygon_normalized": SHELF,
                                                         "zone_type": "till"}])[1]
    twelve = [{"name": f"z{i}", "polygon_normalized": SHELF} for i in range(12)]
    assert pg_bridge.validate_zones(twelve)[1] == ""
    # A zone file written before zone types existed loads unchanged, as shelves.
    monkeypatch.setattr(pg_bridge, "ZONES_DIR", tmp_path)
    (tmp_path / "phone1.json").write_text(json.dumps({"camera_id": "phone1", "zones": [
        {"name": "Shelf_2", "polygon_normalized": SHELF}]}), encoding="utf-8")
    zones = pg_bridge.load_saved_zones("phone1")
    assert zones == [{"name": "Shelf_2", "polygon_normalized": SHELF, "zone_type": "shelf"}]
    assert ShelfZone(**zones[0]).zone_type == "shelf"


def test_dashboard_editor_assigns_type():
    d = new_draft(np.zeros((480, 640, 3), np.uint8))
    for x, y in ((64, 48), (576, 48), (576, 264), (64, 264)):
        d = add_point(d, x, y)
    zone, err = draft_to_zone(d, "Front_counter", 20, [], "counter")
    assert err == "" and zone.zone_type == "counter"
    assert draft_to_zone(d, "x", 20, [], "till")[0] is None
    assert draft_to_zone(d, "y", 20, [])[0].zone_type == "shelf"          # default unchanged


def _reach_script():
    return [Actor(1, 320, [(1.0, "rest", None), (1.5, "reach_R", None), (1.0, "rest", None)])]


def test_hand_in_a_non_shelf_zone_is_not_shelf_contact():
    """Only shelves feed the shelf-contact / concealment engine: reaching over a counter or into a drawer
    drawn in the same place must produce no shelf contact."""
    shelf = run_actors(_reach_script(), zones=[ShelfZone(name="S", polygon_normalized=SHELF)])
    assert shelf.of(E.SHELF_CONTACT)
    for ztype in ZONE_TYPES[1:]:
        run = run_actors(_reach_script(), zones=[ShelfZone(name="Z", polygon_normalized=SHELF, zone_type=ztype)])
        assert not run.of(E.SHELF_CONTACT), ztype


def test_overlay_draws_every_zone_type():
    ann = SecurityAnnotator(DisplayConfig())
    zones = [ShelfZone(name=t, polygon_normalized=SHELF, zone_type=t) for t in ZONE_TYPES]
    out = ann.draw_shelf_zones(np.zeros((H, W, 3), np.uint8), zones, {})
    assert out.shape == (H, W, 3) and out.any()
