"""
Live end-to-end check of the PHONE path with a SCRIPTED pose detector (no person needs to be in front of a camera).

Starts the real phone-camera server app (pharmguard-camera/server/main.py) on a real port and streams fake phone frames to
it over a real WebSocket at the scenario's frame rate. Only the pose detector is replaced: it replays a scripted skeleton
(tests/behavior_scenarios.py) instead of running YOLO on the pixels. Tracker, behaviour engine, AlertManager, alarm,
event store and evidence clips are the real ones, so the laptop dashboard (Phone cameras tab, Event review) shows exactly
what a real phone would produce for the same skeleton. A detector stand-in: this is NOT evidence of pose accuracy.

Scenarios (camera names):
    browse    5 x reach into the shelf, examine at chest height, hands down (tests S4)       -> expect NO review/alarm
    conceal   reach into the shelf, hand into the carried bag, walk away (tests S7, staged)  -> expect REVIEW then ALARM

    set PHARMAGUARD_DATA_DIR=<scratch dir>       (same value for the dashboard: never the operational data/)
    python tools/e2e_scripted_phone.py --cams browse conceal --hold 600
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SERVER = REPO / "pharmguard-camera" / "server"
for p in (str(SERVER), str(REPO / "tests"), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

# The webcam demo's shelf zone, in this scenario's geometry (behavior_scenarios: shelf x 96-544, y 48-264 of 640x480).
SHELF = [[0.15, 0.10], [0.85, 0.10], [0.85, 0.55], [0.15, 0.55]]


def scenarios():
    from behavior_scenarios import Actor
    browse = [(1.0, "rest", None)]
    for _ in range(5):
        browse += [(1.5, "reach_R", None), (2.0, "examine", None), (1.0, "rest", None)]
    out = {
        "browse": Actor(1, 320, browse + [(2.0, "rest", 700)]),
        "conceal": Actor(1, 320, [(1.0, "rest", None), (1.5, "reach_R", None), (0.3, "rest", None),
                                  (1.2, "bag_R", None), (1.0, "rest", None), (3.0, "rest", 750)], bag=True),
    }
    for a in out.values():
        a.script_frames = a.frames()     # Actor.frames() moves the actor: call it once, share the result
    return out


class ScriptedPose:
    """Replays an actor's skeleton, one entry per processed frame; nothing once the actor has left."""

    def __init__(self, frames):
        self.frames, self.i = frames, 0

    def detect(self, frame):
        from pharmaguard.detector import DetectionResult
        self.i += 1
        if self.i > len(self.frames):
            return DetectionResult()
        _, kp, box = self.frames[self.i - 1]
        return DetectionResult(xyxy=box[None], confidence=np.array([0.9], np.float32),
                               class_id=np.zeros(1, np.int32), class_name=["person"], keypoints=kp[None])

    def get_model_info(self):
        return {"device": "cpu", "model_name": "SCRIPTED skeleton (test only)", "has_keypoints": True}


class ScriptedBag:
    def __init__(self, actor):
        self.actor = actor

    def detect(self, frame):
        from pharmaguard.detector import DetectionResult
        return DetectionResult(xyxy=self.actor.bag_box(320.0)[None], confidence=np.array([0.8], np.float32),
                               class_id=np.array([26], np.int32), class_name=["handbag"])

    def get_model_info(self):
        return {"device": "cpu", "model_name": "scripted-bag"}


def render(kp, box, bag_box=None) -> bytes:
    """What the fake phone 'films': a stick figure where the scripted skeleton is (so /view looks like something)."""
    img = np.full((480, 640, 3), 70, np.uint8)
    cv2.rectangle(img, (96, 48), (544, 264), (90, 110, 130), -1)                  # the shelf
    if bag_box is not None:
        x1, y1, x2, y2 = map(int, bag_box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 60, 150), -1)
    if kp is not None:
        pts = {i: (int(kp[i][0]), int(kp[i][1])) for i in range(17) if kp[i][2] > 0.1}
        for a, b in ((5, 6), (5, 11), (6, 12), (11, 12), (5, 9), (6, 10)):
            if a in pts and b in pts:
                cv2.line(img, pts[a], pts[b], (220, 220, 220), 6)
        for q in pts.values():
            cv2.circle(img, q, 8, (240, 240, 240), -1)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def load_server():
    os.environ["PG_DETECTOR"] = "none"         # no YOLO load; the scripted detectors are injected below
    spec = importlib.util.spec_from_file_location("pg_camera_server", SERVER / "main.py")
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    return srv


def install_scripted(srv, scen) -> None:
    b = srv.bridge
    b.mode, b.model_name = "pharmaguard", "SCRIPTED skeleton (test only)"
    b._shared_detector = ScriptedPose([])      # placeholder so a pipeline never loads YOLO
    orig = b.pipeline_for

    def pipeline_for(cam):
        fresh = cam not in b._pipelines
        p = orig(cam)
        if fresh and cam in scen:
            a = scen[cam]
            p.detector = ScriptedPose(a.script_frames)
            p.object_detector = ScriptedBag(a) if a.bag else None
            p.config.objects.enabled = a.bag
        return p
    b.pipeline_for = pipeline_for


async def fake_phone(url: str, cam: str, actor, fps: float, tail_sec: float) -> dict:
    import websockets
    frames = getattr(actor, "script_frames", None) or actor.frames()
    blank = render(None, None, actor.bag_box(320.0) if actor.bag else None)
    out = {"cam": cam, "levels": [], "first_review_s": None, "first_alarm_s": None, "sound_seqs": set(),
           "replies": 0, "no_zones_seen": False, "max_score": 0.0}
    async with websockets.connect(f"{url}/ws/camera?cam={cam}", max_size=None) as ws:
        json.loads(await ws.recv())                                               # hello
        t0 = time.monotonic()
        total = len(frames) + int(tail_sec * fps)
        for i in range(total):
            due = t0 + i / fps
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            if i < len(frames):
                _, kp, box = frames[i]
                jpg = render(kp, box, actor.bag_box(320.0) if actor.bag else None)
            else:
                jpg = blank
            await ws.send(jpg)
            m = json.loads(await ws.recv())
            if m.get("type") != "detections":
                continue
            out["replies"] += 1
            out["no_zones_seen"] |= bool(m.get("no_zones"))
            t = round(time.monotonic() - t0, 2)
            out["max_score"] = max([out["max_score"]] + [float(d.get("score", 0.0)) for d in m["detections"]])
            lv = max([d.get("level", "NORMAL") for d in m["detections"] if d["label"].startswith("person")]
                     or ["NORMAL"], key=["NORMAL", "REVIEW", "ALERT"].index)
            if m["alarm"] == "ACTIVE" and out["first_alarm_s"] is None:
                out["first_alarm_s"] = t
            if lv in ("REVIEW", "ALERT") and out["first_review_s"] is None:
                out["first_review_s"] = t
            if m.get("sounding"):
                out["sound_seqs"].add(m["sound_seq"])
            state = (lv, m["alarm"])
            if not out["levels"] or out["levels"][-1][1:] != state:
                out["levels"].append((t, *state))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cams", nargs="+", default=["browse", "conceal"])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--fps", type=float, default=10.0, help="frames per second sent (scenario time base is 10)")
    ap.add_argument("--tail", type=float, default=8.0, help="empty-scene seconds after each scenario (clip post-roll)")
    ap.add_argument("--hold", type=float, default=0.0, help="keep the server up this long afterwards (dashboard check)")
    ap.add_argument("--start-delay", type=float, default=0.0, help="seconds to wait before streaming")
    args = ap.parse_args()
    if not os.environ.get("PHARMAGUARD_DATA_DIR"):
        os.environ["PHARMAGUARD_DATA_DIR"] = tempfile.mkdtemp(prefix="pg_e2e_data_")
    os.environ.setdefault("PHARMAGUARD_ALERT_LOG", os.path.join(os.environ["PHARMAGUARD_DATA_DIR"], "alerts.jsonl"))
    os.environ.setdefault("PG_ZONES_DIR", tempfile.mkdtemp(prefix="pg_e2e_zones_"))
    os.environ["PG_PORT"] = str(args.port)
    print(f"data dir (point the dashboard here): {os.environ['PHARMAGUARD_DATA_DIR']}", flush=True)

    srv = load_server()
    scen = scenarios()
    install_scripted(srv, scen)
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(srv.app, host="127.0.0.1", port=args.port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    url = f"http://127.0.0.1:{args.port}"
    print(f"camera server (scripted detector) up at {url}", flush=True)
    time.sleep(args.start_delay)

    import urllib.request
    ok = True
    for cam in args.cams:
        actor = scen[cam]
        # 1 s without a zone first: the warning must show; then the zone is drawn for THIS camera (zone editor API).
        from behavior_scenarios import Actor
        warn = asyncio.run(fake_phone(url.replace("http", "ws"), cam,
                                      Actor(1, 320, [(1.0, "rest", None)], leave_at_end=False), args.fps, 0.0))
        req = urllib.request.Request(f"{url}/api/cameras/{cam}/zones", method="PUT",
                                     data=json.dumps({"zones": [{"name": "Mock_Shelf", "polygon_normalized": SHELF}]}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req).read()
        srv.bridge._pipelines[cam].detector = ScriptedPose(actor.script_frames)   # scenario starts now, with the zone
        r = asyncio.run(fake_phone(url.replace("http", "ws"), cam, actor, args.fps, args.tail))
        print(f"\n[{cam}] replies={r['replies']} no-zone warning before drawing: {warn['no_zones_seen']}")
        for t, lv, alarm in r["levels"]:
            print(f"   t={t:6.2f}s  person level {lv:<7} alarm {alarm}")
        print(f"   first REVIEW at {r['first_review_s']} s, first ALARM at {r['first_alarm_s']} s, "
              f"siren sound_seq(s) {sorted(r['sound_seqs'])}, max score {r['max_score']:.2f}")
        if cam == "conceal":
            good = (warn["no_zones_seen"] and r["first_review_s"] is not None and r["first_alarm_s"] is not None
                    and r["first_review_s"] <= r["first_alarm_s"] and len(r["sound_seqs"]) == 1)
        else:
            # browsing must touch the shelf (score > 0) yet stay at or below the browsing cap
            good = (warn["no_zones_seen"] and r["first_review_s"] is None and r["first_alarm_s"] is None
                    and 0.0 < r["max_score"] <= srv.bridge._pipelines[cam].config.behavior.browsing_cap + 1e-6)
        print(f"   -> {'PASS' if good else 'FAIL'}", flush=True)
        ok &= good

    from pharmaguard.storage import EventStore
    time.sleep(3.0)                                                     # clip encoder finishes off-thread
    store = EventStore(os.environ["PHARMAGUARD_DATA_DIR"])
    evs = store.list_events(limit=50)
    print("\nevent store:")
    for e in evs:
        exists = bool(e.clip_path and os.path.exists(e.clip_path))
        print(f"   {e.created_at} camera={e.camera_id} {e.severity:<7} #{e.tracker_id} clip={e.clip_status} "
              f"file={'yes' if exists else 'no'}")
    clips_ok = any(e.severity == "ALERT" and e.camera_id == "conceal" and (e.clip_status or "").startswith("saved") for e in evs)
    no_browse = not any(e.camera_id == "browse" for e in evs)
    print(f"   ALERT clip saved for 'conceal': {clips_ok};  no events for 'browse': {no_browse}")
    ok &= clips_ok and no_browse
    print(f"\nOVERALL: {'PASS' if ok else 'FAIL'}", flush=True)
    if args.hold:
        print(f"holding the server for {args.hold:.0f} s (dashboard check)...", flush=True)
        time.sleep(args.hold)
    server.should_exit = True
    srv.bridge.close()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
