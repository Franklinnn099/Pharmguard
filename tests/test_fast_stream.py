"""
Fast stream transport (pharmaguard/fast_stream.py): ordering, newest-wins scheduling, error handling,
login enforcement, and a genuine HTTP round trip through a live server with the real detector.
"""

import os
import socket
import threading
import time

import cv2
import httpx
import numpy as np
import pytest

from pharmaguard.config import PharmaGuardConfig
from pharmaguard.fast_stream import FAST_STREAM_HEAD, FRAME_PATH, FastFrameService, install_fast_stream_route
from pharmaguard.pipeline import PharmaGuardPipeline


def _jpeg(value: int = 0) -> bytes:
    img = np.full((48, 64, 3), value, dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def _identity_service(order: list):
    def process(rgb: np.ndarray) -> np.ndarray:
        order.append(int(rgb[0, 0, 0]))
        return rgb
    return FastFrameService(process)


def test_processes_frames_and_returns_jpeg():
    order: list = []
    svc = _identity_service(order)
    res = svc.handle(_jpeg(10), seq=0)
    assert res.status == 200
    decoded = cv2.imdecode(np.frombuffer(res.body, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (48, 64, 3)
    assert svc.processed == 1


def test_out_of_order_frame_is_skipped_never_processed_backwards():
    order: list = []
    svc = _identity_service(order)
    assert svc.handle(_jpeg(0), seq=0).status == 200
    assert svc.handle(_jpeg(50), seq=5).status == 200
    assert svc.handle(_jpeg(40), seq=4).status == 204      # arrived late: tracker must not go back in time
    assert svc.skipped == 1 and len(order) == 2


def test_concurrent_frames_are_processed_in_increasing_order():
    """Frame 1 is being processed while 2 and 3 queue behind it: whatever the lock order, the tracker
    only ever sees increasing frame numbers, and the newest frame is always processed."""
    started, release = threading.Event(), threading.Event()
    processed: list = []

    def slow(rgb):
        value = int(rgb[0, 0, 0])
        if value == 10:
            started.set()
            release.wait(5)
        processed.append(value)
        return rgb

    svc = FastFrameService(slow)
    results: dict = {}

    def send(seq, value):
        results[seq] = svc.handle(_jpeg(value), seq=seq).status

    svc.handle(_jpeg(0), seq=0)
    t1 = threading.Thread(target=send, args=(1, 10)); t1.start()
    assert started.wait(5)
    t2 = threading.Thread(target=send, args=(2, 20)); t2.start()
    t3 = threading.Thread(target=send, args=(3, 30)); t3.start()
    time.sleep(0.1)
    release.set()
    for t in (t1, t2, t3):
        t.join(5)
    values = [v for v in processed if v]
    assert values == sorted(values) and values[0] == 10 and values[-1] == 30
    assert results[1] == 200 and results[3] == 200 and results[2] in (200, 204)


def test_sequence_restart_after_page_reload():
    order: list = []
    svc = _identity_service(order)
    for seq in range(5):
        assert svc.handle(_jpeg(seq), seq=seq, session="a").status == 200
    assert svc.handle(_jpeg(0), seq=0, session="a").status == 204      # same session: stale
    assert svc.handle(_jpeg(0), seq=0, session="b").status == 200      # new camera session restarts at 0


def test_invalid_body_is_rejected():
    svc = _identity_service([])
    assert svc.handle(b"not a jpeg", seq=0).status == 400
    assert svc.handle(b"", seq=1).status == 400


def test_client_round_trip_is_recorded_in_telemetry():
    pipeline = PharmaGuardPipeline(PharmaGuardConfig())
    svc = FastFrameService(lambda rgb: rgb, on_client_rtt=pipeline.telemetry.record_client_rtt)
    for rtt in (100.0, 120.0, 140.0):
        svc.handle(_jpeg(), seq=0, client_rtt_ms=rtt)
    snap = pipeline.telemetry_snapshot()
    assert snap.client_rtt_p50_ms == pytest.approx(120.0)


def test_dashboard_head_contains_fast_client():
    from pharmaguard.ui import DASHBOARD_HEAD
    assert FAST_STREAM_HEAD in DASHBOARD_HEAD
    assert "pg/frame" in FAST_STREAM_HEAD
    # Rear camera first (phones), webcam fallback (laptops); frames are never mirrored.
    assert "cam({exact: 'environment'})" in FAST_STREAM_HEAD and "cam({ideal: 'environment'})" in FAST_STREAM_HEAD
    assert "scaleX(-1" not in FAST_STREAM_HEAD and "scale(-1" not in FAST_STREAM_HEAD


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_live_server_fast_stream_requires_login_and_returns_annotated_frame():
    """Real server + login + real YOLO: unauthenticated POST is refused, logged-in POST is processed."""
    import ultralytics
    from pharmaguard.ui import create_pharmaguard_ui

    bus = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
    frame = cv2.imencode(".jpg", cv2.resize(bus, (640, 480)))[1].tobytes()
    pipeline = PharmaGuardPipeline(PharmaGuardConfig())
    demo = create_pharmaguard_ui(pipeline)
    demo.queue()
    port = _free_port()
    try:
        demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
                    auth=("op", "pw"))
        svc = FastFrameService(lambda rgb: pipeline.process_frame(rgb).annotated_frame_rgb,
                               on_client_rtt=pipeline.telemetry.record_client_rtt)
        install_fast_stream_route(demo.server_app, svc, require_login=True)
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=60) as anon:
            assert anon.post(base + FRAME_PATH, content=frame).status_code == 401
        with httpx.Client(timeout=60) as c:
            assert c.post(base + "/login", data={"username": "op", "password": "pw"}).status_code < 400
            for seq in range(3):
                r = c.post(base + FRAME_PATH, content=frame,
                           headers={"X-PG-Seq": str(seq), "X-PG-RTT-Ms": "150"})
                assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
            img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            assert img is not None and img.shape[1] == 640
            assert c.get(base + "/").status_code == 200      # Gradio's own routes still served
        assert pipeline.frame_counter == 3
        assert pipeline.last_output.active_tracks_count >= 2
        assert pipeline.telemetry_snapshot().client_rtt_p50_ms == pytest.approx(150.0)
    finally:
        demo.close()


def test_overlay_mode_falls_back_to_jpeg_without_overlay_data():
    svc = _identity_service([])
    res = svc.handle(_jpeg(5), seq=0, mode="overlay")
    assert res.status == 200 and res.media_type == "image/jpeg"


def test_live_server_overlay_mode_returns_detections_as_json():
    """Smooth display mode: the server returns drawing data (normalized), not an image."""
    import json
    import ultralytics
    from pharmaguard.ui import create_pharmaguard_ui

    bus = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
    frame = cv2.imencode(".jpg", cv2.resize(bus, (640, 480)))[1].tobytes()
    pipeline = PharmaGuardPipeline(PharmaGuardConfig())
    demo = create_pharmaguard_ui(pipeline)
    demo.queue()
    port = _free_port()
    try:
        demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
        install_fast_stream_route(demo.server_app, FastFrameService(pipeline.process_frame), require_login=False)
        with httpx.Client(timeout=60) as c:
            for seq in range(3):
                r = c.post(f"http://127.0.0.1:{port}{FRAME_PATH}", content=frame,
                           headers={"X-PG-Seq": str(seq), "X-PG-Mode": "overlay", "X-PG-Session": "s"})
                assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
        o = json.loads(r.content)
        assert len(r.content) < 20000                       # vs ~40-80 KB for an annotated JPEG
        people = [p for p in o["persons"] if not p["occluded"]]
        assert len(people) >= 2
        for p in people:
            assert all(0.0 <= v <= 1.0 for v in p["box"])
            assert all(h["state"] in ("free", "shelf", "pocket") for h in p["hands"])
        assert o["zones"] and o["zones"][0]["state"] in ("CONTACT", "PRESENCE", "IDLE")
        assert o["alarm"] == "IDLE"
    finally:
        demo.close()


def test_overlay_carries_alarm_sound_state_and_dashboard_uses_it():
    from pharmaguard.ui import DASHBOARD_HEAD
    pipeline = PharmaGuardPipeline(PharmaGuardConfig())
    pipeline.process_frame(np.zeros((480, 640, 3), np.uint8))
    assert pipeline.last_output.metadata["overlay"]["sound"]["sounding"] is False
    assert pipeline.alarm.test("tester")
    pipeline.process_frame(np.zeros((480, 640, 3), np.uint8))
    snd = pipeline.last_output.metadata["overlay"]["sound"]
    assert snd["sounding"] is True and snd["kind"] == "TEST" and snd["seq"] >= 1
    assert "__pgAlarmFast" in DASHBOARD_HEAD


# ---- watch view (GET /pg/watch): another logged-in browser sees the stream a phone is sending

def test_watch_returns_newest_frame_and_times_out_without_a_camera():
    svc = _identity_service([])
    assert svc.wait_latest(-1, timeout=0.05) is None                 # nobody streaming yet
    svc.handle(_jpeg(10), seq=0)                                      # image mode: always published
    svc.handle(_jpeg(200), seq=1)
    frame_id, jpeg, age = svc.wait_latest(-1, timeout=0.05)
    assert frame_id == 2 and age < 1.0
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)[0, 0, 0] > 150   # the newest, not the first
    assert svc.wait_latest(frame_id, timeout=0.05) is None            # nothing newer


def test_watch_long_poll_wakes_on_the_next_frame():
    svc = _identity_service([])
    got: dict = {}
    t = threading.Thread(target=lambda: got.update(r=svc.wait_latest(-1, timeout=5)))
    t.start()
    time.sleep(0.1)
    t0 = time.monotonic()
    svc.handle(_jpeg(30), seq=0)
    t.join(5)
    assert got["r"] is not None and got["r"][0] == 1 and time.monotonic() - t0 < 1.0


class _OverlayResult:
    def __init__(self, rgb):
        self.annotated_frame_rgb = rgb
        self.metadata = {"overlay": {"persons": []}}


def test_overlay_mode_encodes_for_watchers_only_while_someone_watches():
    svc = FastFrameService(_OverlayResult)
    assert svc.handle(_jpeg(10), seq=0, mode="overlay").media_type == "application/json"
    assert svc._watch_id == 0                                          # no viewer: no extra JPEG encode
    assert svc.wait_latest(-1, timeout=0.01) is None                   # a viewer arrives
    res = svc.handle(_jpeg(20), seq=1, mode="overlay")
    assert res.media_type == "application/json"                        # the phone still gets its overlay
    frame_id, jpeg, _ = svc.wait_latest(-1, timeout=0.05)
    assert frame_id == 2 and cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) is not None


def test_watch_never_goes_back_to_an_older_frame():
    svc = _identity_service([])
    svc._publish(5, b"new")
    svc._publish(4, b"old")                                            # a slower encode finishing late
    assert svc.wait_latest(-1, timeout=0.01)[:2] == (5, b"new")


def test_dashboard_has_watch_button_and_client():
    from pharmaguard.fast_stream import FAST_STREAM_HTML
    assert "id='pg-fast-watch'" in FAST_STREAM_HTML
    assert "pg/watch?after=" in FAST_STREAM_HEAD


def test_live_server_watch_requires_login_and_shows_the_phone_stream():
    """Real server + login + real YOLO: the 'phone' client streams in overlay mode, a second logged-in client
    (the laptop) watches and receives the annotated JPEGs; an anonymous client is refused."""
    import ultralytics
    from pharmaguard.fast_stream import WATCH_PATH
    from pharmaguard.ui import create_pharmaguard_ui

    bus = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
    frame = cv2.imencode(".jpg", cv2.resize(bus, (640, 480)))[1].tobytes()
    pipeline = PharmaGuardPipeline(PharmaGuardConfig())
    demo = create_pharmaguard_ui(pipeline)
    demo.queue()
    port = _free_port()
    try:
        demo.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
                    auth=("op", "pw"))
        install_fast_stream_route(demo.server_app, FastFrameService(pipeline.process_frame), require_login=True)
        base = f"http://127.0.0.1:{port}"
        with httpx.Client(timeout=60) as anon:
            assert anon.get(base + WATCH_PATH).status_code == 401
        with httpx.Client(timeout=60) as phone, httpx.Client(timeout=60) as laptop:
            for c in (phone, laptop):
                assert c.post(base + "/login", data={"username": "op", "password": "pw"}).status_code < 400
            assert laptop.get(base + WATCH_PATH, params={"after": -1}).status_code == 204   # no camera yet
            got: dict = {}
            t = threading.Thread(target=lambda: got.update(r=laptop.get(base + WATCH_PATH, params={"after": -1})))
            t.start()
            time.sleep(0.2)
            for seq in range(3):
                r = phone.post(base + FRAME_PATH, content=frame,
                               headers={"X-PG-Seq": str(seq), "X-PG-Mode": "overlay", "X-PG-Session": "iphone"})
                assert r.status_code == 200 and r.headers["content-type"].startswith("application/json")
            t.join(30)
            w = got["r"]
            assert w.status_code == 200 and w.headers["content-type"] == "image/jpeg"
            assert int(w.headers["X-PG-Watch-Id"]) >= 1
            img = cv2.imdecode(np.frombuffer(w.content, np.uint8), cv2.IMREAD_COLOR)
            assert img is not None and img.shape[1] == 480                 # default watch size (phone sent 640)
            last = laptop.get(base + WATCH_PATH, params={"after": 0})
            assert last.status_code == 200 and int(last.headers["X-PG-Watch-Id"]) == 3   # newest of the 3
    finally:
        demo.close()


def test_watch_frames_are_downscaled_to_the_watchers_size():
    """The laptop's download, not the phone's, limits the watch view on a slow link: frames are smaller + lower quality."""
    import ultralytics
    from pharmaguard.fast_stream import WATCH_DEFAULT_WIDTH
    bus = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
    frame = cv2.imencode(".jpg", cv2.resize(bus, (640, 480)))[1].tobytes()
    svc = FastFrameService(lambda rgb: rgb)
    sizes = {}
    for seq, width in enumerate((None, 640, 320)):
        svc.wait_latest(10 ** 9, timeout=0, width=width)              # a watcher asks (sets the size)
        full = svc.handle(frame, seq=seq).body                        # the sender still gets its full frame
        frame_id, jpeg, _ = svc.wait_latest(-1, timeout=0.05)
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        expected_w = width or WATCH_DEFAULT_WIDTH
        assert img.shape[1] == expected_w and img.shape[0] == expected_w * 3 // 4
        assert cv2.imdecode(np.frombuffer(full, np.uint8), cv2.IMREAD_COLOR).shape[1] == 640
        sizes[expected_w] = len(jpeg)
    sizes["sender"] = len(full)
    assert sizes[320] < sizes[480] < sizes[640] < sizes["sender"]
    svc.wait_latest(10 ** 9, timeout=0, width=99999)
    assert svc._watch_width == 1280                                    # clamped
