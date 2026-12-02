"""Step 7 (pharmacy rules): every threshold is in the config file with a plain-English comment, and every alert says
WHY in plain words, for staff review (never theft or intent)."""

import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from pharmacy_scenarios import Actor, Seg, run_scene, zone
from pharmaguard.alerts import AlertManager
from pharmaguard.config import AlertConfig, PharmaGuardConfig, PharmacyConfig, SceneConfig
from pharmaguard.pharmacy import RULE_TITLES

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "demo_shelf.yaml"
ACCUSING = re.compile(r"\b(theft|thief|thieves|steal\w*|stole\w*|shoplift\w*|criminal|guilty)\b", re.I)


@pytest.mark.parametrize("key, model", [("pharmacy", PharmacyConfig), ("scene", SceneConfig)])
def test_every_rule_setting_is_in_the_config_file_with_a_comment(key, model):
    text = CONFIG.read_text(encoding="utf-8")
    assert set(yaml.safe_load(text)[key]) == set(model.model_fields)
    lines = text.splitlines()
    start = lines.index(f"{key}:")
    for name in model.model_fields:
        i = next(k for k, l in enumerate(lines) if k > start and l.startswith(f"  {name}:"))
        assert lines[i - 1].strip().startswith("#"), f"{name} has no comment above it"
    loaded = getattr(PharmaGuardConfig.load_from_yaml(str(CONFIG)), key)
    assert loaded == model()                          # the file documents the defaults


@pytest.mark.parametrize("raw, level", [(False, "off"), ("off", "off"), ("Off", "off"), ("review", "REVIEW"),
                                        ("ALARM", "ALARM")])
def test_rule_levels_accept_what_people_type_in_yaml(raw, level):
    assert PharmacyConfig(drawer_to_bag=raw).drawer_to_bag == level


def test_unknown_rule_level_is_rejected():
    with pytest.raises(ValueError):
        PharmacyConfig(drawer_to_bag="LOUD")


# One scene that sets off a customer rule, a staff rule and the existing grab-and-conceal engine.
LAYOUT = [zone("Door", "exit", 0, 0, 120, 480), zone("Shelf_A", "shelf", 60, 40, 260, 260),
          zone("Counter", "counter", 230, 0, 420, 480), zone("Behind_counter", "staff_area", 380, 0, 640, 480),
          zone("Till", "cash_drawer", 560, 300, 640, 380)]


def _alerts():
    customer = Actor(2, 170, [Seg(1.0), Seg(1.5, rw=(230.0, 110.0)), Seg(0.3), Seg(1.2, rw=(275.0, 310.0)),
                              Seg(1.0), Seg(2.0, to=50), Seg(2.0), Seg(1.0, present=False)], bag=True)
    intruder = Actor(3, 300, [Seg(1.0), Seg(1.0, to=510), Seg(3.0)])
    staff = Actor(1, 510, [Seg(4.0), Seg(1.0, rw=(600.0, 330.0)), Seg(0.5), Seg(1.0, lw=(410.0, 340.0)), Seg(1.0)])
    s = run_scene([customer, intruder, staff], LAYOUT, static_bags=[np.array([390, 300, 430, 380], np.float32)])
    return s.alerts()


def test_every_alert_says_why_in_plain_words_and_never_accuses():
    alerts = _alerts()
    kinds = {a.event_type.value for a in alerts}
    assert {"SUSPICION_ALERT", "EXIT_WITHOUT_PAYING", "CUSTOMER_IN_STAFF_AREA", "STAFF_DRAWER_TO_BAG"} <= kinds
    for a in alerts:
        assert a.reasons and all(len(r.split()) >= 4 for r in a.reasons), a      # a sentence, not a code
        assert a.description and not ACCUSING.search(a.description + " ".join(a.reasons) + a.title), a
    drawer = next(a for a in alerts if a.event_type.value == "STAFF_DRAWER_TO_BAG")
    assert re.search(r"Staff #1 hand went from the cash drawer \(Till\) to a handbag/backpack .* later, "
                     r"no transaction in progress", drawer.reasons[0])


def test_alert_records_carry_title_and_reason_to_the_operator():
    records = AlertManager(AlertConfig(alert_log_file=None)).process_behavior_events(_alerts())
    rule = next(r for r in records if r.event_type == "CUSTOMER_IN_STAFF_AREA")
    assert rule.title.startswith("CUSTOMER IN STAFF AREA - ALARM") and "person #3" in rule.title
    assert rule.reasons and "first seen on the shop floor" in rule.message


def test_every_rule_has_a_neutral_title():
    from pharmaguard.scene import TITLES
    for title in list(RULE_TITLES.values()) + list(TITLES.values()):
        assert title and not ACCUSING.search(title)
