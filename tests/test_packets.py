"""GenAI alert packets: frame selection, files, history.json fields, raw vs annotated, live pipeline integration."""

import json
import os
import sys

import cv2
import numpy as np
import pytest

from pharmaguard.config import PacketConfig, PharmaGuardConfig
from pharmaguard.ledger import PersonEvent
from pharmaguard.packets import build_history, select_even, write_packet

FIELDS = {"t_abs", "t_rel", "kind", "zone", "zone_type", "points", "detail"}


def test_select_even_spreads_and_never_repeats():
    assert select_even(list(range(11)), 4) == [0, 3, 7, 10]
    assert select_even(list(range(11)), 8)[0] == 0 and select_even(list(range(11)), 8)[-1] == 10
    assert select_even([1, 2], 8) == [1, 2] and select_even([], 4) == []


def test_write_packet_files_and_structured_history(tmp_path):
    frames = [(i * 0.5, np.full((360, 1280, 3), i, np.uint8)) for i in range(20)]
    hist = build_history(packet_id="P1", source="video:x.mp4", label="normal", frame_source="raw", role="customer",
                         tracker_id=3, verdict_level=None, total_score=1.5,
                         history=[PersonEvent(10.0, "zone_entered", "shelf_A", 0.0, "shelf_A"),
                                  PersonEvent(12.5, "shelf_contact", "", 1.5)], alert=None,
                         zone_types={"shelf_A": "shelf"})
    d = write_packet(str(tmp_path / "P1"), frames, hist, PacketConfig())
    for n in (4, 8):
        files = sorted(os.listdir(os.path.join(d, f"frames_{n}")))
        assert len(files) == n
        assert cv2.imread(os.path.join(d, f"frames_{n}", files[0])).shape[:2] == (180, 640)   # resized to 640 wide
    h = json.load(open(os.path.join(d, "history.json")))
    assert h["label"] == "normal" and h["person"] == {"tracker_id": 3, "role": "customer"}
    assert h["total_score"] == 1.5 and h["verdict_level"] is None and h["alert"] is None
    assert set(h["events"][0]) == FIELDS and h["events"][0]["zone"] == "shelf_A" and h["events"][1]["zone"] is None
    assert h["events"][0]["zone_type"] == "shelf" and h["events"][1]["zone_type"] is None
    assert h["events"][1]["t_rel"] == 2.5 and h["events"][1]["t_abs"] == 12.5
    assert h["score_breakdown"] == {"zone_entered": 0.0, "shelf_contact": 1.5}
    assert [f["t"] for f in h["frames"]["4"]] == [0.0, 3.0, 6.5, 9.5]


@pytest.mark.parametrize("source", ["raw", "annotated"])
def test_pipeline_writes_packet_per_alert(tmp_path, source):
    from behavior_scenarios import Actor, FPS
    from test_live_streaming_integration import FixedBagDetector, ScriptedPoseDetector
    from pharmaguard.pipeline import PharmaGuardPipeline

    actor = Actor(1, 320, [(1.0, "rest", None), (1.5, "reach_R", None), (0.3, "rest", None),
                           (1.2, "bag_R", None), (2.0, "rest", None)], bag=True)
    frames = actor.frames()
    cfg = PharmaGuardConfig()
    cfg.objects.enabled = False
    cfg.recording.data_dir = str(tmp_path)
    cfg.scene.tampering = "off"
    cfg.packets.frame_source = source
    pipeline = PharmaGuardPipeline(cfg, detector=ScriptedPoseDetector(frames, cfg))
    pipeline.object_detector = FixedBagDetector(actor)
    blank = np.zeros((480, 640, 3), np.uint8)
    for i in range(len(frames) + int(12 * FPS)):
        pipeline.process_frame(blank, timestamp=i / FPS)
    pipeline.evidence.wait_idle(120)
    ids = {e.event_uid: e for e in pipeline.store.list_events()}
    pipeline.close()
    assert sorted(e.severity for e in ids.values()) == ["ALERT", "WARNING"]
    assert sorted(os.listdir(tmp_path / "packets")) == sorted(ids)
    for uid, ev in ids.items():
        pdir = tmp_path / "packets" / uid
        h = json.load(open(pdir / "history.json"))
        assert h["verdict_level"] == ("ALARM" if ev.severity == "ALERT" else "REVIEW") and h["label"] == ""
        assert h["source"] == "live" and h["frame_source"] == source and h["alert"]["epoch"] > 0
        assert h["person"]["tracker_id"] == 1 and h["person"]["role"] in ("customer", "staff", "pending", None)
        assert h["total_score"] == pytest.approx(ev.score) and h["events"] and set(h["events"][0]) == FIELDS
        assert len(os.listdir(pdir / "frames_4")) == 4 and len(os.listdir(pdir / "frames_8")) == 8
        # raw frames are the untouched (black) input; annotated ones carry the HUD and boxes
        mean = cv2.imread(str(pdir / "frames_4" / "01.jpg")).mean()
        assert (mean < 1.0) == (source == "raw")


def test_cli_rejects_bad_label(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    from build_packets import load_segments
    p = tmp_path / "l.json"
    p.write_text(json.dumps([{"start": 1, "end": 5, "label": "stolen"}]))
    with pytest.raises(SystemExit):
        load_segments(str(p), None, 10)
    assert load_segments(None, "normal", 10)[0]["label"] == "normal"


@pytest.mark.parametrize("purge", [True, False])
def test_pipeline_start_purges_old_live_packets_only_when_enabled(tmp_path, purge):
    import time
    from test_live_streaming_integration import ScriptedPoseDetector
    from pharmaguard.pipeline import PharmaGuardPipeline

    old = tmp_path / "packets" / "PG-old"
    old.mkdir(parents=True)
    (old / "history.json").write_text("{}")
    t = time.time() - 8 * 86400
    os.utime(old / "history.json", (t, t))
    cfg = PharmaGuardConfig()
    cfg.recording.data_dir = str(tmp_path)
    cfg.packets.purge_old = purge
    PharmaGuardPipeline(cfg, detector=ScriptedPoseDetector([], cfg)).close()
    assert old.exists() == (not purge)
