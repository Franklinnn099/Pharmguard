"""
Low-latency frame transport for PharmaGuard ("fast stream").

Why this exists (measured problem, see TECHNICAL_DECISIONS §12):
Gradio's streaming webcam sends one frame, waits for the full round trip, and only then captures the
next. Each frame costs several HTTP exchanges, so over a ``gradio.live`` tunnel the frame rate is
bounded by network latency, not by the GPU.

This module adds one plain HTTP endpoint on the same server (same origin, same login cookie):

    POST /pg/frame   body = JPEG bytes, header X-PG-Seq = client frame number
                     -> 200 image/jpeg (annotated frame)   or   204 (frame skipped, a newer one is queued)

The browser client (``FAST_STREAM_HEAD``) keeps up to N requests in flight, so throughput is
``in_flight / round_trip`` up to the compute limit instead of ``1 / round_trip``.

Ordering: the tracker needs frames in time order. Frames are processed one at a time under a lock, and
a frame whose sequence number is not newer than the last processed frame (it arrived late, overtaken
by a newer one) is skipped, so processing order is always increasing. Queueing is bounded by the
client's in-flight limit (default 3), so a frame never waits behind more than one other frame.
Measured: an earlier "drop if anything newer was received" rule raced on fast links and discarded
about half the uploaded frames, so it was removed. Plain HTTP was chosen over WebSockets because it needs no extra
dependency and passes through any HTTPS tunnel.
"""

import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np
from fastapi import Request
from fastapi.responses import Response
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

FRAME_PATH = "/pg/frame"
WATCH_PATH = "/pg/watch"
MAX_BODY_BYTES = 4 * 1024 * 1024  # a 640x480 JPEG is ~40-80 KB
WATCH_WAIT_SEC = 2.0              # long-poll: a watcher waits this long for the next frame, then asks again
WATCH_IDLE_SEC = 5.0              # frames are encoded for watchers only while one asked within this time
WATCH_DEFAULT_WIDTH = 480         # watch frames are downscaled to this width (px) unless the watcher picks another
WATCH_MIN_WIDTH, WATCH_MAX_WIDTH = 160, 1280
WATCH_JPEG_QUALITY = 60           # vs 80 for the sender's own frames


@dataclass
class FrameResult:
    status: int                  # 200 processed, 204 skipped, 400 bad frame
    body: bytes = b""
    media_type: str = "image/jpeg"
    processing_ms: float = 0.0


class FastFrameService:
    """Decode -> pipeline.process_frame -> JPEG encode, strictly in sequence order."""

    def __init__(self, process_rgb: Callable[[np.ndarray], Any], jpeg_quality: int = 80,
                 on_client_rtt: Optional[Callable[[float], None]] = None):
        self._process_rgb = process_rgb
        self._quality = int(jpeg_quality)
        self._on_client_rtt = on_client_rtt
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._last_processed = -1
        self._session = ""
        self.processed = 0
        self.skipped = 0
        # Watch view: the newest annotated frame, for other logged-in browsers (e.g. the laptop watching the
        # iPhone's stream). Only encoded while someone watched within WATCH_IDLE_SEC, so it costs nothing otherwise.
        self._watch_cond = threading.Condition()
        self._watch_id = 0                  # increases with every published frame, across camera sessions
        self._watch_jpeg = b""
        self._watch_at = 0.0                # monotonic time of the published frame
        self._watch_seen = -1e9             # monotonic time a viewer last asked
        self._watch_width = WATCH_DEFAULT_WIDTH

    def watching(self) -> bool:
        return time.monotonic() - self._watch_seen < WATCH_IDLE_SEC

    def _publish(self, frame_no: int, jpeg: bytes) -> None:
        if not jpeg:
            return
        with self._watch_cond:
            if frame_no > self._watch_id:   # encodes run outside the processing lock; never publish an older frame
                self._watch_id, self._watch_jpeg, self._watch_at = frame_no, jpeg, time.monotonic()
                self._watch_cond.notify_all()

    def wait_latest(self, after: int, timeout: float = WATCH_WAIT_SEC,
                    width: Optional[int] = None) -> Optional[Tuple[int, bytes, float]]:
        """Newest annotated frame newer than ``after`` as (id, jpeg, age_sec), waiting up to ``timeout``; None if
        no new frame came (no camera streaming). ``width`` = the watcher's chosen frame width (applies from the
        next frame; the last watcher to ask sets it)."""
        if width is not None:
            self._watch_width = min(WATCH_MAX_WIDTH, max(WATCH_MIN_WIDTH, int(width)))
        self._watch_seen = time.monotonic()
        after = max(after, 0)                # id 0 = nothing published yet
        with self._watch_cond:
            if not self._watch_cond.wait_for(lambda: self._watch_id > after, timeout=timeout):
                return None
            return self._watch_id, self._watch_jpeg, time.monotonic() - self._watch_at

    def handle(self, jpeg: bytes, seq: int, client_rtt_ms: Optional[float] = None,
               session: str = "", mode: str = "image") -> FrameResult:
        """``session`` is a random id per camera start; a new id restarts sequence numbering.
        ``mode`` "image" returns the annotated JPEG; "overlay" returns only the drawing data as JSON
        (the browser draws it over its own live video, so nothing large is downloaded).

        ``process_rgb`` may return the annotated RGB array or a PipelineOutput (``annotated_frame_rgb`` +
        ``metadata["overlay"]``)."""
        if client_rtt_ms is not None and self._on_client_rtt is not None and 0 < client_rtt_ms < 60000:
            self._on_client_rtt(client_rtt_ms)
        with self._state_lock:
            if session != self._session:      # page reload / camera restarted: numbering starts again
                self._session = session
                self._last_processed = -1
        frame_bgr = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR) if jpeg else None
        if frame_bgr is None:
            return FrameResult(status=400)
        with self._lock:
            with self._state_lock:
                stale = seq <= self._last_processed
                if not stale:
                    self._last_processed = seq
            if stale:
                self.skipped += 1
                return FrameResult(status=204)
            result = self._process_rgb(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            self.processed += 1
            frame_no = self.processed
        annotated_rgb = getattr(result, "annotated_frame_rgb", result)
        if self.watching():
            self._publish(frame_no, self._encode_watch(annotated_rgb))
        overlay = (getattr(result, "metadata", None) or {}).get("overlay") if mode == "overlay" else None
        if overlay is not None:
            return FrameResult(status=200, body=json.dumps(overlay, separators=(",", ":")).encode(),
                               media_type="application/json")
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, self._quality])
        if not ok:
            return FrameResult(status=500)
        return FrameResult(status=200, body=buf.tobytes())

    def _encode_watch(self, annotated_rgb: np.ndarray) -> bytes:
        """Smaller, lower-quality JPEG for watchers: their download, not the phone's, is what a slow link limits."""
        h, w = annotated_rgb.shape[:2]
        img = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
        if w > self._watch_width:
            img = cv2.resize(img, (self._watch_width, max(1, round(h * self._watch_width / w))),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, WATCH_JPEG_QUALITY])
        return buf.tobytes() if ok else b""


def install_fast_stream_route(fastapi_app: Any, service: FastFrameService, require_login: bool) -> None:
    """Register POST /pg/frame and GET /pg/watch on Gradio's FastAPI app, ahead of Gradio's own routes.

    When the dashboard has a login, the request must carry Gradio's session cookie (the browser sends it
    automatically because the endpoint is same-origin); otherwise 401.
    """
    async def pg_frame(request: Request) -> Response:
        if require_login:
            user = await fastapi_app.get_current_user(request)
            if not user:
                return Response(status_code=401)
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return Response(status_code=413)
        try:
            seq = int(request.headers.get("x-pg-seq", "0"))
        except ValueError:
            seq = 0
        rtt: Optional[float]
        try:
            rtt = float(request.headers["x-pg-rtt-ms"]) if "x-pg-rtt-ms" in request.headers else None
        except ValueError:
            rtt = None
        session = request.headers.get("x-pg-session", "")[:64]
        mode = "overlay" if request.headers.get("x-pg-mode", "") == "overlay" else "image"
        result = await run_in_threadpool(service.handle, body, seq, rtt, session, mode)
        if result.status != 200:
            return Response(status_code=result.status)
        return Response(content=result.body, media_type=result.media_type,
                        headers={"Cache-Control": "no-store"})

    async def pg_watch(request: Request) -> Response:
        """Watch view: long-poll for the newest annotated frame (GET /pg/watch?after=<last id>&w=<width px>).
        200 image/jpeg + X-PG-Watch-Id / X-PG-Watch-Age-Ms, or 204 when no camera sent a new frame in time."""
        if require_login:
            user = await fastapi_app.get_current_user(request)
            if not user:
                return Response(status_code=401)
        try:
            after = int(request.query_params.get("after", "-1"))
        except ValueError:
            after = -1
        try:
            width: Optional[int] = int(request.query_params["w"]) if "w" in request.query_params else None
        except ValueError:
            width = None
        got = await run_in_threadpool(service.wait_latest, after, WATCH_WAIT_SEC, width)
        if got is None:
            return Response(status_code=204, headers={"Cache-Control": "no-store"})
        frame_id, jpeg, age = got
        return Response(content=jpeg, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-PG-Watch-Id": str(frame_id),
                                 "X-PG-Watch-Age-Ms": f"{age * 1000:.0f}"})

    fastapi_app.router.routes.insert(0, APIRoute(FRAME_PATH, pg_frame, methods=["POST"], include_in_schema=False))
    fastapi_app.router.routes.insert(0, APIRoute(WATCH_PATH, pg_watch, methods=["GET"], include_in_schema=False))


# Browser client. Wires up the elements rendered by FAST_STREAM_HTML (event delegation, because
# Gradio renders HTML blocks after the head scripts run). Display modes: 'synced' (default) shows the
# browser's own camera frames delayed by the measured detection lag with detections interpolated onto
# them (min of the measured lag and the operator's Max delay; the rest is extrapolated); 'image' shows
# server-annotated JPEGs.
FAST_STREAM_HEAD = """
<script>
(() => {
  const S = {session:'', running:false, stream:null, seq:0, inflight:0, maxInflight:3, lastPainted:-1,
             painted:0, updates:0, rtts:[], lastRtt:null, errors:0, timer:null, cap:null, capCtx:null,
             mode:'synced', overlay:null, overlayAt:0, lastVideoTime:-1, raf:null,
             frames:[], dets:[], lags:[], delay:0, maxDelay:300, uploadW:640, shownT:-1, framePending:false};
  // Display modes: 'synced' = browser video delayed by min(measured detection lag, maxDelay); detections
  // are interpolated onto each shown frame, and extrapolated (capped) for whatever part of the lag the
  // delay does not cover. maxDelay 0 = fully live video with predicted boxes. 'image' = server JPEGs.
  const OVERLAY_MODES = {synced: true};
  const BUFFER_MS = 2500, MAX_PREDICT_MS = 700, VELOCITY_BASE_MS = 300;
  const $ = (id) => document.getElementById(id);
  const say = (msg, color) => { const el = $('pg-fast-msg'); if (el) { el.textContent = msg; el.style.color = color || '#94a3b8'; } };
  const median = (a) => { if (!a.length) return 0; const s = [...a].sort((x,y)=>x-y); return s[Math.floor(s.length/2)]; };
  const p95 = (a) => { if (!a.length) return 0; const s = [...a].sort((x,y)=>x-y); return s[Math.min(s.length-1, Math.floor(s.length*0.95))]; };
  const base = () => { let p = window.location.pathname; if (!p.endsWith('/')) p = p.replace(/[^/]*$/, ''); return p; };
  const markPainted = () => { S.painted++; window.__pgFastPainted = (window.__pgFastPainted || 0) + 1; };

  // ---- overlay drawing (mirrors pharmaguard/annotator.py colours)
  const LEVEL = {0: 'rgb(40,180,255)', 1: 'rgb(255,190,0)', 2: 'rgb(255,0,0)'};
  const HAND = {free: 'rgb(80,220,80)', shelf: 'rgb(255,140,0)', pocket: 'rgb(255,0,255)'};
  function label(g, text, x, y, color, bg) {
    g.font = '12px sans-serif'; const w = g.measureText(text).width;
    g.fillStyle = bg || 'rgba(30,30,30,0.85)'; g.fillRect(x - 3, y - 13, w + 6, 17);
    g.fillStyle = color; g.fillText(text, x, y);
  }
  function drawOverlay(g, W, H, o, stale) {
    g.save(); if (stale) g.globalAlpha = 0.45;
    for (const z of o.zones || []) {
      // Colour and label come from the zone type table on the server (config.ZONE_STYLES), like the video overlay.
      const handIn = z.type === 'shelf' && z.state === 'CONTACT';
      const col = handIn ? 'rgb(255,50,50)' : (z.color || 'rgb(50,200,255)');
      g.beginPath();
      z.polygon.forEach((p, i) => i ? g.lineTo(p[0]*W, p[1]*H) : g.moveTo(p[0]*W, p[1]*H));
      g.closePath();
      if (z.type !== 'ignore') { g.globalAlpha = 0.18; g.fillStyle = col; g.fill(); g.globalAlpha = 1; }
      g.strokeStyle = col; g.lineWidth = handIn ? 3 : 1.5; g.stroke();
      const xs = z.polygon.map(p => p[0]), ys = z.polygon.map(p => p[1]);
      label(g, (z.label || z.name) + (handIn ? ' - HAND IN' : ''), Math.max(4, Math.min(...xs)*W + 4),
            Math.max(16, Math.min(...ys)*H + 16), col);
    }
    for (const b of o.bags || []) {
      g.strokeStyle = 'rgb(200,60,200)'; g.lineWidth = 1; g.strokeRect(b[0]*W, b[1]*H, (b[2]-b[0])*W, (b[3]-b[1])*H);
      label(g, 'bag', b[0]*W + 3, b[1]*H - 4, 'rgb(200,60,200)');
    }
    for (const p of o.persons || []) {
      const x1 = p.box[0]*W, y1 = p.box[1]*H, x2 = p.box[2]*W, y2 = p.box[3]*H;
      if (p.occluded) {
        g.setLineDash([8, 8]); g.strokeStyle = 'rgb(150,150,150)'; g.lineWidth = 1;
        g.strokeRect(x1, y1, x2-x1, y2-y1); g.setLineDash([]);
        label(g, 'ID #' + p.id + ' (occluded)', x1 + 4, y1 + 16, 'rgb(150,150,150)');
        continue;
      }
      const lvl = p.level || 0;
      const col = (lvl === 0 && p.in_shelf) ? 'rgb(255,140,0)' : LEVEL[lvl];
      g.strokeStyle = col; g.lineWidth = lvl === 2 ? 4 : 2; g.strokeRect(x1, y1, x2-x1, y2-y1);
      for (const c of p.pockets || []) {
        g.strokeStyle = 'rgb(200,0,200)'; g.lineWidth = 1; g.strokeRect(c[0]*W, c[1]*H, (c[2]-c[0])*W, (c[3]-c[1])*H);
      }
      if (p.hips_visible === false) label(g, 'hips not visible: pocket check off', x1 + 4, y2 - 6, 'rgb(255,200,0)');
      for (const h of p.hands || []) {
        g.beginPath(); g.arc(h.x*W, h.y*H, 6, 0, 2*Math.PI);
        if (h.weak) { g.strokeStyle = HAND[h.state]; g.lineWidth = 2; g.stroke(); }
        else { g.fillStyle = HAND[h.state]; g.fill(); g.strokeStyle = 'white'; g.lineWidth = 1; g.stroke(); }
      }
      const tag = ({1: ' REVIEW', 2: ' ALERT'})[lvl] || '';
      label(g, 'ID #' + p.id + ' | ' + (p.score || 0).toFixed(2) + tag, x1 + 4, Math.max(40, y1 - 4), 'white', lvl ? col : undefined);
    }
    g.restore();
    const flash = Math.floor(performance.now() / 400) % 2 === 0;
    const border = ({ACTIVE: flash ? 'rgb(255,0,0)' : null, ACKNOWLEDGED: 'rgb(160,0,0)',
                     TEST: flash ? 'rgb(200,60,220)' : null})[o.alarm];
    if (border) { g.strokeStyle = border; g.lineWidth = 12; g.strokeRect(6, 6, W - 12, H - 12); }
    g.fillStyle = 'rgba(15,23,42,0.8)'; g.fillRect(0, 0, W, 24);
    g.font = '12px sans-serif'; g.fillStyle = stale ? 'rgb(255,200,0)' : 'rgb(52,211,153)';
    const n = (o.persons || []).filter(p => !p.occluded).length;
    g.fillText(stale ? 'PHARMAGUARD [WAITING FOR DETECTIONS]'
                     : 'PHARMAGUARD [LIVE] | TRACKED: ' + n + ' | ALERTS: ' + (o.alerts || 0), 10, 16);
  }

  // ---- motion: blend (synced) or extrapolate (live) detections between server updates
  const lerp = (a, b, f) => a + (b - a) * f;
  // Detection overlay at time t from detections d0 (time t0) and d1 (t1). f in [0,1] interpolates,
  // f > 1 extrapolates. Persons, hands and pockets are matched by person id / hand side / index.
  function blend(d0, d1, f) {
    if (!d1 || d1 === d0) return d0.o;
    const prev = {}; for (const p of d0.o.persons || []) prev[p.id] = p;
    const persons = (d1.o.persons || []).map(p => {
      const q = prev[p.id];
      if (!q || q.occluded || p.occluded) return p;
      const out = Object.assign({}, p);
      out.box = p.box.map((v, i) => lerp(q.box[i], v, f));
      const qh = {}; for (const h of q.hands || []) qh[h.side] = h;
      out.hands = (p.hands || []).map(h => qh[h.side] ? Object.assign({}, h, {x: lerp(qh[h.side].x, h.x, f), y: lerp(qh[h.side].y, h.y, f)}) : h);
      out.pockets = (p.pockets || []).map((c, i) => (q.pockets || [])[i] ? c.map((v, k) => lerp(q.pockets[i][k], v, f)) : c);
      return out;
    });
    return Object.assign({}, d1.o, {persons});
  }
  function overlayAt(t) {
    const d = S.dets; if (!d.length) return null;
    let i = d.length - 1; while (i > 0 && d[i].t > t) i--;
    const a = d[i], b = d[i + 1];
    if (a.t > t) return a.o;                                          // older than every detection held
    if (b) return blend(a, b, (t - a.t) / Math.max(1, b.t - a.t));     // detections on both sides
    // Newer than the newest detection: extrapolate (capped, so a person who stops is not flung across
    // the screen). Velocity is taken over >= VELOCITY_BASE_MS of detections, not the last two: with fast
    // (GPU) detections 30 ms apart, normal keypoint jitter over the last pair looks like high speed and
    // was amplified ~10x (measured: a person standing still drew boxes jumping up to 58 px).
    let j = i - 1;
    while (j > 0 && a.t - d[j].t < VELOCITY_BASE_MS) j--;
    const p = j >= 0 ? d[j] : null;
    if (!p || a.t - p.t < 1) return a.o;
    return blend(p, a, 1 + Math.min(t - a.t, MAX_PREDICT_MS) / (a.t - p.t));
  }

  // Keep recent camera frames (synced mode shows them `delay` ms late).
  function bufferFrame(video, t) {
    if (S.framePending) return;
    S.framePending = true;
    createImageBitmap(video).then(bmp => {
      S.frames.push({t, bmp});
      while (S.frames.length && t - S.frames[0].t > BUFFER_MS) { const f = S.frames.shift(); f.bmp.close && f.bmp.close(); }
    }).catch(() => {}).finally(() => { S.framePending = false; });
  }
  function clearFrames() { for (const f of S.frames) f.bmp.close && f.bmp.close(); S.frames = []; S.shownT = -1; }

  function render() {
    if (!S.running || !OVERLAY_MODES[S.mode]) { S.raf = null; return; }
    const video = $('pg-fast-video'), out = $('pg-fast-out');
    const now = performance.now();
    if (video && out && video.readyState >= 2 && video.videoWidth) {
      if (out.width !== video.videoWidth || out.height !== video.videoHeight) {
        out.width = video.videoWidth; out.height = video.videoHeight;
      }
      const g = out.getContext('2d');
      const fresh = video.currentTime !== S.lastVideoTime;
      if (fresh) S.lastVideoTime = video.currentTime;
      const effDelay = Math.min(S.delay, S.maxDelay);
      if (effDelay < 16) {
        if (fresh) {
          g.drawImage(video, 0, 0, out.width, out.height);
          const o = overlayAt(now);
          if (o) { drawOverlay(g, out.width, out.height, o, now - S.overlayAt > 1500); window.__pgFastLastOverlay = o; }
          markPainted();
        }
      } else {
        if (fresh) bufferFrame(video, now);
        // Show the newest buffered frame that is at least `effDelay` old.
        const target = now - effDelay;
        let f = null;
        for (let i = S.frames.length - 1; i >= 0; i--) { if (S.frames[i].t <= target) { f = S.frames[i]; break; } }
        if (!f && S.frames.length) f = S.frames[0];
        if (f && f.t !== S.shownT) {
          S.shownT = f.t;
          g.drawImage(f.bmp, 0, 0, out.width, out.height);
          const o = overlayAt(f.t);
          if (o) { drawOverlay(g, out.width, out.height, o, now - S.overlayAt > 1500); window.__pgFastLastOverlay = o; }
          markPainted();
        }
      }
    }
    S.raf = requestAnimationFrame(render);
  }

  // ---- frame upload (several requests in flight)
  async function sendOne() {
    if (!S.running || S.inflight >= S.maxInflight) return;
    const video = $('pg-fast-video');
    if (!video || video.readyState < 2 || !video.videoWidth) return;
    if (!S.cap) { S.cap = document.createElement('canvas'); S.capCtx = S.cap.getContext('2d'); }
    // Upload size: smaller frames upload faster (a slow uplink otherwise queues frames and adds lag).
    const sc = Math.min(1, S.uploadW / video.videoWidth);
    S.cap.width = Math.round(video.videoWidth * sc); S.cap.height = Math.round(video.videoHeight * sc);
    S.capCtx.drawImage(video, 0, 0, S.cap.width, S.cap.height);
    const capturedAt = performance.now();
    const seq = S.seq++;
    const mode = OVERLAY_MODES[S.mode] ? 'overlay' : 'image';
    S.inflight++;
    const t0 = performance.now();
    try {
      // Synchronous toDataURL: measured 17 ms per 640x480 frame in Chrome, while the async
      // canvas.toBlob / OffscreenCanvas.convertToBlob encoders took ~930-1000 ms (scheduled at low priority).
      const b64 = S.cap.toDataURL('image/jpeg', S.uploadW >= 640 ? 0.7 : 0.6).split(',')[1];
      const bin = atob(b64); const bytes = new Uint8Array(bin.length);
      for (let k = 0; k < bin.length; k++) bytes[k] = bin.charCodeAt(k);
      const blob = new Blob([bytes], {type: 'image/jpeg'});
      const headers = {'Content-Type': 'image/jpeg', 'X-PG-Seq': String(seq), 'X-PG-Session': S.session, 'X-PG-Mode': mode};
      if (S.lastRtt !== null) headers['X-PG-RTT-Ms'] = S.lastRtt.toFixed(1);
      const res = await fetch(base() + 'pg/frame', {method:'POST', body: blob, headers, credentials:'same-origin', cache:'no-store'});
      const rtt = performance.now() - t0;
      if (res.status === 200) {
        S.lastRtt = rtt; S.rtts.push(rtt); if (S.rtts.length > 60) S.rtts.shift();
        if ((res.headers.get('content-type') || '').includes('json')) {
          const o = await res.json();
          if (seq > S.lastPainted) {
            S.lastPainted = seq; S.overlay = o; S.overlayAt = performance.now(); S.updates++;
            // Siren state straight from the detection result (no wait for the dashboard's 0.5 s poll).
            if (o.sound) window.__pgAlarmFast = Object.assign({at: performance.now()}, o.sound);
            S.dets.push({t: capturedAt, o});
            while (S.dets.length > 2 && capturedAt - S.dets[0].t > BUFFER_MS + 1000) S.dets.shift();
            // Auto delay = median capture->result lag of the last 15 detections, smoothed so the video does
            // not jump. Whatever part Max delay does not cover is extrapolated.
            S.lags.push(performance.now() - capturedAt); if (S.lags.length > 15) S.lags.shift();
            const want = Math.min(2000, median(S.lags));
            S.delay = S.delay ? S.delay * 0.9 + want * 0.1 : want;
          }
        } else {
          const img = await res.blob();
          if (seq > S.lastPainted && !OVERLAY_MODES[S.mode]) {
            S.lastPainted = seq;
            const bmp = await createImageBitmap(img);
            const out = $('pg-fast-out');
            if (out) {
              out.width = bmp.width; out.height = bmp.height; out.getContext('2d').drawImage(bmp, 0, 0);
              markPainted(); S.updates++;
            }
            if (bmp.close) bmp.close();
          }
        }
        S.errors = 0;
      } else if (res.status === 401) {
        say('Not logged in - reload the page and log in again.', '#f87171'); stop();
      } else if (res.status !== 204) {
        S.errors++;
      }
    } catch (e) {
      S.errors++;
      if (S.errors > 20) say('Connection problem: ' + e, '#f87171');
    } finally {
      S.inflight--;
    }
  }

  async function start() {
    if (S.running) return;
    try {
      // Rear camera on phones; a laptop has none, so 'exact' fails there and 'ideal' takes the webcam.
      const cam = (f) => navigator.mediaDevices.getUserMedia(
        {video: {facingMode: f, width: {ideal: 640}, height: {ideal: 480}}, audio: false});
      S.stream = await cam({exact: 'environment'}).catch((e) => {
        if (e.name !== 'OverconstrainedError' && e.name !== 'NotFoundError') throw e;
        return cam({ideal: 'environment'});
      });
    } catch (e) { say('Camera blocked: ' + e.message + ' (allow camera access, use the https link)', '#f87171'); return; }
    const video = $('pg-fast-video');
    video.srcObject = S.stream; await video.play().catch(() => {});
    const sel = $('pg-fast-inflight'); S.maxInflight = sel ? parseInt(sel.value, 10) || 3 : 3;
    const md = $('pg-fast-mode'); S.mode = md ? md.value : 'synced';
    const mx = $('pg-fast-maxdelay'); S.maxDelay = mx ? parseFloat(mx.value) : 300;
    const up = $('pg-fast-upload'); S.uploadW = up ? parseInt(up.value, 10) || 640 : 640;
    S.session = Math.random().toString(36).slice(2) + Date.now().toString(36);
    S.running = true; S.seq = 0; S.lastPainted = -1; S.rtts = []; S.lastRtt = null; S.errors = 0; S.overlay = null;
    S.dets = []; S.lags = []; S.delay = 0; clearFrames();
    S.timer = setInterval(sendOne, 15);
    if (OVERLAY_MODES[S.mode] && !S.raf) S.raf = requestAnimationFrame(render);
    say('Streaming - detection running on the server', '#34d399');
  }

  function stop() {
    S.running = false;
    if (S.timer) clearInterval(S.timer); S.timer = null;
    if (S.stream) S.stream.getTracks().forEach(t => t.stop()); S.stream = null;
    clearFrames(); S.dets = [];
    say('Stopped', '#94a3b8');
  }

  // ---- watch view: show the annotated stream another logged-in device (e.g. the iPhone) is sending.
  // Long-polls GET pg/watch; each reply is the newest processed frame, so a slow link skips frames, never lags.
  const W = {on:false, after:-1, frames:0, age:null, kb:0};
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));
  async function watchLoop() {
    while (W.on) {
      try {
        const ws = $('pg-watch-size');
        const res = await fetch(base() + 'pg/watch?after=' + W.after + '&w=' + (ws ? ws.value : '480'),
                                {credentials:'same-origin', cache:'no-store'});
        W.kb = parseInt(res.headers.get('Content-Length') || '0', 10) / 1024;
        if (!W.on) break;
        if (res.status === 200) {
          W.after = parseInt(res.headers.get('X-PG-Watch-Id') || '-1', 10);
          W.age = parseFloat(res.headers.get('X-PG-Watch-Age-Ms') || '0');
          const bmp = await createImageBitmap(await res.blob());
          if (!W.on) { if (bmp.close) bmp.close(); break; }      // stopped while this frame was downloading
          const out = $('pg-fast-out');
          if (out) {
            if (out.width !== bmp.width || out.height !== bmp.height) { out.width = bmp.width; out.height = bmp.height; }
            out.getContext('2d').drawImage(bmp, 0, 0); markPainted(); W.frames++;
          }
          if (bmp.close) bmp.close();
          say(W.age > 3000 ? 'Watching - last frame ' + (W.age / 1000).toFixed(0) + ' s old (camera stopped?)'
                           : 'Watching the camera stream', W.age > 3000 ? '#fbbf24' : '#34d399');
        } else if (res.status === 204) {
          if (W.on) say('Watching - waiting for a camera (open this link on the phone and tap Start camera)', '#fbbf24');
        } else if (res.status === 401) {
          say('Not logged in - reload the page and log in again.', '#f87171'); watchStop(); return;
        } else { await sleep(1000); }
      } catch (e) { say('Watch connection problem: ' + e, '#f87171'); await sleep(1000); }
    }
  }
  function watchStart() {
    if (S.running) { say('Stop this camera first: Watch shows another device\\'s camera.', '#fbbf24'); return; }
    if (W.on) return;
    W.on = true; W.after = -1; W.frames = 0; W.age = null;
    say('Watching - connecting...', '#94a3b8'); watchLoop();
  }
  function watchStop() { if (W.on) { W.on = false; say('Stopped', '#94a3b8'); } }

  document.addEventListener('click', (ev) => {
    const t = ev.target.closest && ev.target.closest('button');
    if (!t) return;
    if (t.id === 'pg-fast-start') { watchStop(); start(); }
    if (t.id === 'pg-fast-stop') { watchStop(); stop(); }
    if (t.id === 'pg-fast-watch') watchStart();
  });
  document.addEventListener('change', (ev) => {
    if (!ev.target) return;
    if (ev.target.id === 'pg-fast-inflight') S.maxInflight = parseInt(ev.target.value, 10) || 3;
    if (ev.target.id === 'pg-fast-maxdelay') S.maxDelay = parseFloat(ev.target.value);
    if (ev.target.id === 'pg-fast-upload') S.uploadW = parseInt(ev.target.value, 10) || 640;
    if (ev.target.id === 'pg-fast-mode') {
      S.mode = ev.target.value; S.overlay = null; S.dets = []; S.delay = 0; clearFrames();
      if (S.running && OVERLAY_MODES[S.mode] && !S.raf) S.raf = requestAnimationFrame(render);
    }
  });
  setInterval(() => {
    const el = $('pg-fast-stats');
    const what = OVERLAY_MODES[S.mode]
      ? 'Video ' + S.painted + ' FPS | detections ' + S.updates + '/s' +
        ' | video delay ' + Math.min(S.delay, S.maxDelay).toFixed(0) + ' ms (detection lag ' + S.delay.toFixed(0) + ' ms)'
      : 'Displayed ' + S.painted + ' FPS';
    if (el && S.running) el.textContent = what + ' | browser round trip p50 ' + median(S.rtts).toFixed(0) +
        ' / p95 ' + p95(S.rtts).toFixed(0) + ' ms | ' + S.maxInflight + ' in flight';
    if (el && W.on) el.textContent = 'Watching: ' + W.frames + ' FPS shown here' +
        (W.kb ? ' | ' + W.kb.toFixed(0) + ' KB/frame' : '') +
        (W.age !== null ? ' | frame age at the server ' + W.age.toFixed(0) + ' ms (excludes the trip to this browser)' : '');
    window.__pgFast = {running: S.running, seq: S.seq, rttP50: median(S.rtts), mode: S.mode,
                       painted: S.painted, updates: S.updates, delay: S.delay, buffered: S.frames.length,
                       watching: W.on, watchFrames: W.frames};  // automated checks
    S.painted = 0; S.updates = 0; W.frames = 0;
  }, 1000);
})();
</script>
"""

FAST_STREAM_HTML = """
<div style='border:1px solid #24272c;border-radius:4px;padding:10px;background:#141619;'>
  <div style='display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px;'>
    <button id='pg-fast-start' style='background:#3ddc84;color:#06140c;border:none;border-radius:4px;padding:7px 14px;font-weight:700;cursor:pointer;'>Start camera</button>
    <button id='pg-fast-stop' style='background:transparent;color:#e8e6e1;border:1px solid #3a3e45;border-radius:4px;padding:7px 14px;cursor:pointer;'>Stop</button>
    <button id='pg-fast-watch' title="Show the annotated stream another logged-in device (e.g. the iPhone) is sending. Do not Start camera here at the same time." style='background:transparent;color:#e8e6e1;border:1px solid #3a3e45;border-radius:4px;padding:7px 14px;font-weight:600;cursor:pointer;'>Watch other camera</button>
    <label style='font-size:12px;color:#94a3b8;' title='Size of the frames this laptop downloads while watching. Smaller = less lag on a slow connection'>Watch size
      <select id='pg-watch-size' style='background:#0f1113;color:#e8e6e1;border:1px solid #3a3e45;border-radius:3px;'>
        <option value='640'>640 px</option><option value='480' selected>480 px</option><option value='320'>320 px</option>
      </select></label>
    <label style='font-size:12px;color:#94a3b8;'>Display
      <select id='pg-fast-mode' style='background:#0f1113;color:#e8e6e1;border:1px solid #3a3e45;border-radius:3px;'>
        <option value='synced' selected>Smooth video + detections</option>
        <option value='image'>Server images (exact, choppier)</option>
      </select></label>
    <label style='font-size:12px;color:#94a3b8;' title='Lower = closer to real time; boxes are predicted for the rest of the lag'>Max delay
      <select id='pg-fast-maxdelay' style='background:#0f1113;color:#e8e6e1;border:1px solid #3a3e45;border-radius:3px;'>
        <option value='Infinity'>Auto (boxes exact)</option><option value='500'>500 ms</option>
        <option value='300' selected>300 ms</option><option value='150'>150 ms</option><option value='0'>0 (live, boxes predicted)</option>
      </select></label>
    <label style='font-size:12px;color:#94a3b8;' title='Smaller uploads reduce lag on slow connections'>Upload
      <select id='pg-fast-upload' style='background:#0f1113;color:#e8e6e1;border:1px solid #3a3e45;border-radius:3px;'>
        <option value='640' selected>640 px</option><option value='480'>480 px</option><option value='320'>320 px</option>
      </select></label>
    <label style='font-size:12px;color:#94a3b8;'>Frames in flight
      <select id='pg-fast-inflight' style='background:#0f1113;color:#e8e6e1;border:1px solid #3a3e45;border-radius:3px;'>
        <option value='1'>1</option><option value='2'>2</option><option value='3' selected>3</option><option value='4'>4</option>
      </select></label>
    <span id='pg-fast-msg' style='font-size:12px;color:#94a3b8;'>Click Start camera and allow camera access</span>
  </div>
  <canvas id='pg-fast-out' width='640' height='480' style='width:100%;max-height:74vh;object-fit:contain;background:#000;border-radius:4px;display:block;'></canvas>
  <div id='pg-fast-stats' style='font-size:12px;color:#94a3b8;margin-top:6px;font-family:monospace;'>-</div>
  <video id='pg-fast-video' muted playsinline style='display:none;'></video>
</div>
"""
