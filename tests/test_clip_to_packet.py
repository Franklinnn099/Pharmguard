"""tools/clip_to_packet.py (frames-only packets from downloaded clips) and prompt set v2."""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from genai import vlm  # noqa: E402


def _video(path, secs=10, fps=30):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(secs * fps):
        w.write(np.full((120, 160, 3), i % 255, np.uint8))
    w.release()


def _run(tmp_path, clips):
    (tmp_path / "vids").mkdir()
    _video(str(tmp_path / "vids" / "a.mp4"))
    (tmp_path / "clips.json").write_text(json.dumps(clips))
    return subprocess.run([sys.executable, os.path.join(ROOT, "tools", "clip_to_packet.py"), "--clips",
                           str(tmp_path / "clips.json"), "--video-dir", str(tmp_path / "vids"), "--out",
                           str(tmp_path / "packets")], cwd=ROOT, capture_output=True, text=True)


def test_window_and_whole_video_packets(tmp_path):
    r = _run(tmp_path, [{"file": "a.mp4", "start": 2, "end": 6, "label": "theft"}, {"file": "a.mp4", "label": "normal"}])
    assert r.returncode == 0, r.stderr
    names = sorted(os.listdir(tmp_path / "packets"))
    assert names == ["a_0-10", "a_2-6"]
    h = json.loads((tmp_path / "packets" / "a_2-6" / "history.json").read_text())
    assert h["label"] == "theft" and h["events"] == [] and h["segment"]["start"] == 2.0
    assert len(h["frames"]["8"]) == 8 and len(h["frames"]["4"]) == 4
    assert 2.0 <= h["frames"]["8"][0]["t"] and h["frames"]["8"][-1]["t"] <= 6.0


def test_bad_label_is_refused(tmp_path):
    r = _run(tmp_path, [{"file": "a.mp4", "label": "shoplifting"}])
    assert r.returncode != 0 and "Bad label" in r.stderr


def test_prompt_v2_formats_and_parses(tmp_path):
    _run(tmp_path, [{"file": "a.mp4", "start": 0, "end": 4, "label": "theft"}])

    class Fake:
        def generate(self, images, system, user):
            assert "theft_score" in system and "{n}" not in system
            return vlm.GenResult('{"verdict":"normal","theft_score":0.2,"confidence":0.7,'
                                 '"explanation":"Ordinary browsing.","key_frames":[1]}', 10, 5)

    v = vlm.VLM(vlm.VLMConfig(prompt_version="v2"), backend=Fake())
    for mode in ("vlm_only", "rules_vlm"):
        row = v.judge(str(tmp_path / "packets" / "a_0-4"), mode, 8)
        assert row["verdict"] == "normal" and row["prompt_version"] == "v2" and row["error"] is None
        assert json.loads(row["raw_text"])["theft_score"] == 0.2
