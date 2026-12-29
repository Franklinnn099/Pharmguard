# PharmaGuard — Technical Decisions & Architecture Rationale

## Document Purpose
This document records significant architectural decisions, technology selections, trade-off evaluations, model licensing assessments, and rejected alternatives for **PharmaGuard**.

---

## 1. Computer Vision Detection Backbone & Model Licensing Assessment

### Context
PharmaGuard requires real-time person detection from a live webcam feed. The target presentation deadline is December 1, 2026. Custom training is strictly ruled out for the initial milestone.

### Options Evaluated
1. **Ultralytics YOLO (YOLOv8 / YOLO11)**
   - *Pros*: SOTA accuracy, ultra-fast inference (TensorRT, ONNX, PyTorch), native integration with ByteTrack, automatic PyTorch device management, active community.
   - *Cons / Licensing*: Released under **AGPL-3.0**. Under AGPL-3.0, if PharmaGuard is offered as a network service (SaaS), the entire source code of the service must be made available to network users unless a commercial license is purchased from Ultralytics.
   - *Decision*: **Selected for initial research & December prototype**, with an architectural abstraction (`BaseDetector`) so the model backend can be decoupled.

2. **RT-DETR (Real-Time DEtection TRansformer / Baidu)**
   - *Pros*: **Apache 2.0 License** (permissive, enterprise-friendly, commercially clean). Eliminates NMS (Non-Maximum Suppression) bottlenecks, competitive accuracy. Supported natively via Ultralytics model loader (`YOLO("rtdetr-l.pt")`).
   - *Cons*: Slightly higher compute footprint on lower-tier GPUs compared to nano YOLO variants.
   - *Decision*: Designated as the primary commercial migration path.

3. **YOLOX (Megvii)**
   - *Pros*: **Apache 2.0 License**, anchor-free architecture.
   - *Cons*: Older codebase, more setup friction, slower development velocity in modern PyTorch ecosystems.

### Decision & Mitigations
We implement an abstract class `BaseDetector` in `pharmaguard/detector.py`. The initial implementation `YOLODetector` defaults to `yolov8n.pt` for maximum speed and simplicity in Colab, but allows swapping to Apache 2.0 `rtdetr-l.pt` without altering tracking, behavior analysis, or the user interface.

---

## 2. Multi-Object Tracking (MOT): ByteTrack Selection

### Context
We need to assign persistent IDs to people, maintain tracking through temporary occlusions, calculate dwell times, and avoid identity switching.

### Options Evaluated
1. **ByteTrack**
   - *Mechanism*: Associates almost every detection box (both high-confidence and low-confidence detections) using Kalman filtering and bipartite matching. Low-confidence detections recover occluded individuals without introducing false positives.
   - *Pros*: High FPS (runs purely on bounding box geometry without heavy deep appearance feature extraction), low latency, minimal identity switches. Available with MIT license via `supervision`.
   - *Decision*: **Selected as the default multi-object tracker.**
   - *History*: the prototype shipped a hand-written IoU tracker described as ByteTrack. It had no Kalman filter, its low-confidence stage could never run, and it switched IDs above ~55 px/frame of motion (audit F1-F4). Replaced on 2026-11-19, see §6.

2. **DeepSORT / BoT-SORT**
   - *Pros*: Uses deep ReID (Re-Identification) appearance embeddings.
   - *Cons*: ReID CNN feature extraction per bounding box adds 15–30 ms latency per frame on GPU and severely degrades Colab streaming throughput.
   - *Decision*: Rejected for the real-time prototype; may be revisited in future phases if cross-camera re-identification is required.

---

## 3. Streaming & Client-Server Architecture: Gradio Streaming

### Context
The client runs on a laptop with a webcam. The compute backend runs in Google Colab (with GPU). The browser must capture webcam frames, send them to Colab, and receive annotated frames with telemetry in real time.

### Options Evaluated
1. **Gradio with `gr.Image(sources=['webcam'], streaming=True)` + Public Live Tunnel**
   - *Mechanism*: Gradio runs a FastAPI/WebSocket server in Colab. `demo.launch(share=True)` provides an encrypted public HTTPS tunnel (`https://xxxx.gradio.live`). Modern browsers strictly require HTTPS to grant webcam access.
   - *Streaming Latency Optimization*: By default, Gradio throttles streaming to `stream_every=0.5` (2 FPS). We set `stream_every=0.04` (a minimum capture spacing, not a delivered rate - see §5), disabled per-frame progress micro-spinners (`show_progress="hidden"`), and enabled WebSocket connection queuing (`demo.queue(default_concurrency_limit=2)`).
   - *Tunnel Security*: Added secure session authentication via `demo.launch(auth=...)` resolving credentials from Colab Secrets, environment variables (`PHARMAGUARD_AUTH_USER`/`PHARMAGUARD_AUTH_PASS`), or ephemeral runtime tokens to ensure unauthorized web crawlers cannot access the live pharmacy surveillance stream. Hardcoded credentials are strictly prohibited.
   - *Pros*: Zero client installation required on the laptop—any browser can open the link, click "Allow Camera", and stream frames to Colab. Includes integrated UI components for telemetry and controls.
   - *Decision*: **Selected for the primary architecture.**

2. **Custom WebRTC (aiortc / Janus Gateway)**
   - *Pros*: Sub-100ms ultra-low latency UDP streaming.
   - *Cons*: High implementation complexity, ICE/STUN/TURN server requirements, fragile firewall traversal in Colab environments.
   - *Decision*: Deferred for future production iterations.

3. **Local-only OpenCV `cv2.VideoCapture(0)`**
   - *Pros*: Lowest latency.
   - *Cons*: Violates the cloud-assisted architecture requirement.
   - *Decision*: Implemented only as an optional local fallback/testing mode, not as the primary delivery vehicle.

---

## 4. Behavioral Sequence Analysis & Zone Representation

*Superseded on 2026-11-19 by §7.* The prototype's feet-in-floor-zone rules (dwell >= 8 s, "rapid retreat",
"congregation") were replaced. Measured in the audit (B1-B4): they could not fire for a webcam facing a shelf,
and they alerted on ordinary shoppers.

---

## 5. Real-Time Transport Decisions (2026-11-19, measured)

All figures measured on the dev laptop (CPU only, Python 3.13, gradio 6.32.0, ultralytics 8.4.215). Colab GPU and
real-tunnel figures are still **pending a live run**.

### 5.1 How Gradio actually paces webcam streaming
Read from the shipped frontend bundle: the webcam component runs
`setInterval(() => { if (!pending) capture() }, stream_every)`. A new frame is captured **only when the previous
one has completed**, so frames never queue on the server and latency cannot grow without bound. Consequences:
- `stream_every=0.04` is a minimum spacing, **not** "25 FPS". Delivered FPS = 1 / (round-trip time).
- The spacing of frame **arrivals at the server** equals the full browser->server->browser cycle. `pharmaguard/telemetry.py`
  measures end-to-end FPS and latency **on the server** without client clock sync (valid for one streaming client).

### 5.2 Return-frame encoding: JPEG, not Gradio's default WebP
Gradio's `gr.Image.postprocess` cost per annotated frame:

| Format | 1280x720 | 640x360 |
|---|---|---|
| WebP (Gradio default) | 527 ms | 112 ms |
| PNG | 219 ms | 55 ms |
| **JPEG (chosen)** | **13 ms** | **6 ms** |

### 5.3 Capture size: request 640x480 from the browser, downscale on the server
With no constraints, Gradio requests **1920x1440** from `getUserMedia` and uploads each frame as JPEG q0.8. We pass
`WebcamOptions(constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}})` and additionally
downscale anything wider than `stream.max_process_width` (default 640) server-side. Zones are normalised,
so behaviour logic is resolution-independent.

### 5.4 Image-only per-frame event; panels on a 1 Hz timer
The stream event previously returned 8 outputs including two HTML blobs every frame. It now returns only the
annotated image. Telemetry/alert panels refresh from a `gr.Timer(1.0)`, and unchanged HTML is skipped (`gr.skip()`).

### 5.5 Measured effect (localhost, CPU, real photo with 4 people, 1280x720 uploaded frames)

| Configuration | E2E p50 | E2E p95 | Sustained FPS |
|---|---|---|---|
| Previous path (WebP, no downscale) | 553 ms | 650 ms | 1.8 |
| New defaults (JPEG, downscale to 640) | **190 ms** | **215 ms** | **5.3** |

Measured with `tools/e2e_benchmark.py`, which reproduces the browser's four HTTP exchanges per frame
(upload, submit, result stream, download) on one persistent connection. `gradio_client` was **rejected** as a
measurement tool: it opens new connections per call, and each new `httpx` connection costs ~640 ms on the
dev laptop (pooled: 3 ms), which inflated round trips to ~2.6 s that no browser pays.

### 5.6 Privacy defaults
`GRADIO_ANALYTICS_ENABLED=False` is set before Gradio is imported: at startup Gradio was observed contacting
`huggingface.co` and `api.gradio.app`. The `gradio.live` share relay still carries video through third-party
infrastructure, so it is restricted to staged footage of consenting participants.

### 5.7 Dependency pins
`gradio==6.32.0` and `ultralytics==8.4.215` are pinned exactly to the tested set. The previous pins
(`gradio<=5.6.0`, `ultralytics<=8.3.40`) had never been installed or tested together. `supervision`/`lap` were
removed (unused) and `scipy` was added (imported directly). torch is left unpinned so Colab keeps its CUDA build.

---

## 6. Tracker Rewrite: ByteTrack + Kalman + Time-Aware Motion Gate (2026-11-19)

### Decision
`pharmaguard/tracker.py` was rewritten as a faithful ByteTrack, keeping the `TrackedPerson` / `TrackingResult` interface,
so behaviour, annotator and UI did not change.

### Why not Ultralytics' built-in `model.track()`?
- It fuses detection and tracking into one call, which breaks the `BaseDetector` abstraction needed for the Apache-2.0 detector swap.
- Its internals (`ultralytics.trackers.*`) have changed across releases; we pin Ultralytics exactly and still want a tracker we can test and reason about.
- We need two deviations it does not offer: time-scaled prediction and a motion fallback gate for low tunnel FPS.

### Algorithm (deviations from the paper in bold)
1. Constant-velocity Kalman filter on (cx, cy, aspect, h), with DeepSORT/ByteTrack noise weights. **The step is scaled by the real time between frames** (`dt * frame_rate`), because tunnel delivery is irregular (3-25 FPS).
2. Stage 1: tracked and lost tracks against detections with conf >= 0.45, Hungarian assignment on score-fused IoU, IoU >= 0.20.
3. Stage 2: still-unmatched tracked tracks against detections with conf in [0.10, 0.45), IoU >= 0.50. **The detector floor was lowered from 0.40 to 0.10 so this stage receives anything**; the operator slider now governs tracker thresholds instead.
4. Candidates need **2 consecutive detections before an ID is issued**, so one-frame false positives never consume IDs.
5. **Lost tracks expire after 2.0 s of real time** (previously 30 frames, i.e. anything from 1 s to 10 s depending on FPS). **Lost-track velocity decays by 0.85 per nominal frame**, so a person who stops behind an occluder is not extrapolated off-screen. Occluded tracks are drawn as a dashed grey box at the predicted position.
6. **Motion fallback gate** (stages 1 and 3 only): if IoU fails, a match is still accepted when the centre moved <= `2.0 body-heights/s * elapsed + 0.1` and box heights are within 1.35x. Fallback pairs always rank below IoU-qualified pairs. Reason: at 3 FPS a walking person (0.8 h/s) moves ~0.27 h per frame; a 0.4 h-wide box then has IoU ~0.2, so pure IoU gating loses them. This is verified by `test_motion_fallback_disabled_reproduces_pure_bytetrack_limit`.

### Measured on ground-truth scenarios (`tests/scenario_utils.py`), old vs new
"sw" = ID switches, "swap" = identities exchanged between people, "cov" = share of frames where a visible person carried an ID.

| Scenario | Old sw / swap / cov | New sw / swap / cov |
|---|---|---|
| walk 0.8 h/s @ 3 FPS | 11 / 0 / 100% | 0 / 0 / 92% |
| walk 1.2 h/s @ 5 FPS | 19 / 0 / 100% | 0 / 0 / 95% |
| walk 1.2 h/s @ 10 FPS | 0 / 0 / 100% | 0 / 0 / 98% |
| irregular 50-400 ms frame gaps | 0 / 0 / 100% | 0 / 0 / 96% |
| 2 crossing, hidden one at low conf | 2 / 1 / 98% | 0 / 0 / 98% |
| 2 crossing, hidden one undetected | 1 / 0 / 100% | 0 / 0 / 98% |
| side-by-side walkers @ 3 FPS | 16 / 8 / 100% | 0 / 0 / 83% |
| partial occlusion, conf 0.2 for 1.5 s | 1 / 0 / 62% | 0 / 0 / 98% |
| full occlusion 1 s | 1 / 0 / 100% | 0 / 0 / 98% |
| 5-person crowd | 0 / 0 / 100% | 0 / 0 / 98% |
| 1-frame false positive | 1 ID issued | 0 IDs issued |

The new tracker's lower coverage is the confirmation delay: a new person's first frame has no ID (0.33 s at 3 FPS).
Tracker cost: 1.3 ms/frame on the dev CPU with 4 people. Real-detector check: a panned photo of 3-4 people
yields one stable ID per person at a simulated 5 FPS (`tools/track_video.py`,
`test_tracker_with_real_detector_on_panning_photo`).

### Known limits
- No appearance re-identification. Someone hidden for more than 2 s, or who moves far while hidden, gets a new ID. This is acceptable for single-camera dwell and interaction logic; DeepSORT-style ReID was rejected for latency (§2).
- Synthetic scenarios prove the logic, not real-world robustness. Staged webcam recordings of crossings and occlusion must be run through `tools/track_video.py` before Dec 1.

---

## 7. Behaviour Engine: Hand-Based Sequences + Decaying Suspicion Score (2026-11-19)

### Context
Demo setup (decided by the project owner): a laptop webcam facing a mock shelf, with people standing in front of it.
Feet are often out of frame and irrelevant; what matters is **what hands do**. No custom training is allowed.

### Signals (all from pretrained models)
- **YOLOv8n-pose** replaces YOLOv8n as the person model. One pass gives person boxes plus 17 COCO keypoints;
  CPU detect cost was roughly unchanged in the benchmark (pose 92 ms p50 vs 82-94 ms plain). Wrists, hips and shoulders are used.
- **YOLOv8n (COCO)** every 3rd frame for bags (backpack 24, handbag 26, suitcase 28). It costs ~99 ms on CPU when
  it runs and is disabled with `objects.enabled: false`.

### Geometry (`pharmaguard/interaction.py`, stateless)
- **Shelf contact**: wrist inside a shelf polygon **and outside the person's own torso box**. The shelf is behind
  the person in the image, so without this exclusion hands held at chest height "touch" the shelf
  (`test_geometry_hands_at_chest_are_not_shelf_contact_even_though_shelf_is_behind`).
- **Pocket**: wrist within 0.30 torso-lengths of a visible hip keypoint and not above the hip line. If the hips are
  not visible, the pocket test is skipped rather than guessed.
- **Bag**: wrist inside a detected bag box (expanded 10%) that overlaps the person's box.

### Temporal logic (`pharmaguard/behavior.py`)
- Contacts are debounced (0.3 s in and out). A **transfer** requires the SAME hand to reach the pocket (held 0.6 s) or a
  bag (held 0.3 s) within **3 s** of leaving the shelf. A slow transfer after examining is ordinary handling.
- **Return cancels pocket**: if the same hand touches the shelf again within 15 s, earlier pocket evidence is removed
  (item examined at the waist and put back). Bag evidence is not cancelled.
- **Exit**: moving away from the shelf for 1.5 s, or leaving view, within 8 s of a transfer adds evidence.
- **Score**: weighted evidence with a 30 s half-life. Weights: contact 0.10, repeated contacts 0.15, prolonged presence 0.15,
  pocket 0.45, bag 0.70, exit 0.30. **Browsing evidence is capped at 0.35, below REVIEW 0.60**, so browsing alone
  can never trigger anything.
- **Levels and latching**: REVIEW (visual) at 0.60, ALERT (alarm) at 1.00. Each fires once per incident. An incident closes when
  its **concealment** evidence decays below 0.25; browsing is ignored here. Found by test: with the total score, a person
  who kept browsing after an alert stayed latched and a new concealment minutes later was silently swallowed.
- Typical outcomes: shelf->bag->exit = 1.10 (REVIEW at the transfer, ALERT on exit); shelf->pocket->exit = 0.85 (REVIEW only).
- All timing uses frame timestamps, so recorded clips give exactly the live behaviour, and AlertManager cooldowns use frame time too.

### Verified (scripted skeleton scenarios, `tests/test_behavior.py`)
Walk past, browse with 5 contacts, a long browse, pick-up and return via the hip, reaching your own bag, slow transfer,
and hidden hands all produce **no REVIEW/ALERT**. Shelf->bag->leave gives one REVIEW plus one ALERT in the same incident.
Shelf->pocket->leave gives REVIEW only. With two people, only the concealer is flagged. A repeat concealment while latched
raises no new alert; after decay, a new incident raises a new alert. The full pipeline (scripted pose detector -> tracker ->
behaviour -> AlertManager) produces exactly `[WARNING, ALERT]`.

### Limitations (must be stated in the demo)
- Synthetic skeletons validate the logic, not real-world rates. **False-alert and miss rates on real staged footage
  are not yet measured**; see docs/DEMO_STAGING.md for the protocol.
- On a real photo, a relaxed hand resting at the hip is geometrically "at pocket". It is harmless unless it occurs within
  3 s after a shelf contact by the same hand, but it is the weakest signal and `pocket_radius_torso` needs calibration.
- The system cannot see products. It infers from hand trajectories, so palming without visible arm motion is missed.
- Camera geometry matters: the reaching arm must be visible (camera ~45 degrees to the side).

---

## 8. Alarm System (2026-11-19)

### State machine (`pharmaguard/alarm.py`, server-side, shared by all dashboards)
`IDLE -> ACTIVE (sounding) -> ACKNOWLEDGED -> IDLE` via ALERT / Acknowledge / Reset, plus `TEST` for the manual check.
- **Only ALERT sounds.** REVIEW (WARNING) shows an amber, visual-only banner for 20 s.
- **Duplicate prevention, three layers:** (1) the behaviour engine latches one ALERT per incident; (2) AlertManager cooldown
  (frame time); (3) AlarmController keys on `(tracker_id, incident_id)`, so an incident can sound **once, ever**, even after reset.
  A *new* incident during an alarm joins the active list and restarts the siren so the operator hears it.
- **Acknowledge** silences the alarm and records the operator (Gradio auth username) and time. Alerts stay on screen until **Reset**.
  Reset of an unacknowledged alarm is recorded as such.
- **Auto-silence** after 60 s if unacknowledged; the banner stays (state remains ACTIVE, marked "timeout").
- **Test alarm** sounds a distinct tone for 5 s and is never recorded as a security alert. It is refused while a real alarm is active
  (a test must never mask a real alarm), and a real alarm arriving during a test takes over.
- Every transition (raised / acknowledged / reset / test) goes to the event timeline and is appended to the audit JSONL.

### Audio delivery
- The siren is synthesised in the browser with the Web Audio API (no audio asset, no extra transfer).
- The server renders state into `<div id="pg-alarm" data-sounding data-seq data-kind data-volume>`; a page script polls it
  every 250 ms. A dedicated 0.5 s `gr.Timer` refreshes only this banner (skipped when unchanged), so the alarm reaches the
  browser within about 0.5-0.75 s plus network.
- **Browser autoplay policy:** audio is blocked until the user interacts with the page. The page shows
  "Alarm sound: LOCKED ... click anywhere" until the first click/keypress (starting the webcam counts), then "ready".
  The alarm never fails silently without saying so.
- The annotated video frame also gets a flashing red border and an "ALARM - REVIEW NOW" label (drawn after the HUD),
  so the alarm is visible even when the panel is scrolled away or the sound is muted.

### Verified
- 16 tests (`tests/test_alarm.py`): sounding rules, once-per-incident, ack/reset/auto-silence, test-mode rules,
  banner escaping, handlers, and a full pipeline run (scripted shelf->bag->leave) that sounds exactly once, shows the REVIEW
  banner first, draws the border, and persists the acknowledgement.
- **Real browser (Chrome, 2026-11-19, local server):** the banner keeps its `id`/`data-*` attributes after Gradio rendering; the
  script reports the AudioContext "suspended" before interaction and "running" after the click on *Test alarm*; the siren
  played (`playing: true`) while state was TEST and stopped when the server returned to IDLE after 5 s; the action was
  written to the audit log. The real-ALERT browser path uses the same code with `kind=ALERT` (covered by unit tests,
  not separately clicked through).

---

## 9. Event Recording: SQLite Store + Evidence Clips (2026-11-19)

### Store (`pharmaguard/storage.py`)
- **SQLite (stdlib)**, chosen over PostgreSQL/files: zero setup, a single file, transactional, and enough for one camera with
  rare events. Tables `events` (one row per REVIEW/ALERT) and `audit` (every alarm/review action).
- Event fields: `event_uid` (= alert id, UNIQUE, so inserts are idempotent), wall-clock time, **camera_id**, **tracker_id**,
  incident_id, **category** (SUSPICION_ALERT / SUSPICION_REVIEW), severity, zone, **score**, **reasons** (JSON),
  **clip_path / clip_status / clip_codec**, acknowledged_by/at, reset_at, and staff **review_status**
  (open / confirmed / false_alarm / dismissed) with note and reviewer.
  The review fields exist so the measured false-alarm rate can come from real staff outcomes.
- One connection serialised by a lock; written from the frame thread (inserts) and the evidence worker (clip status).

### Google Drive (Colab)
SQLite on a FUSE/Drive mount is a known locking and corruption risk. The database and clips are therefore written to
local disk (`--data-dir`, default `data/`, `/content/pg_data` in Colab). With `--mirror-dir` (Drive), the DB is copied using
**SQLite's online backup API** (consistent while in use; written to `.tmp`, then atomically renamed), and finished clips
are copied too. Mirroring runs on the evidence worker thread, never on the frame path.

### Evidence clips (`pharmaguard/evidence.py`)
- Ring buffer of **annotated** frames (boxes, IDs, wrists, zones are what a reviewer needs), kept by frame timestamp,
  capped at 15 FPS and 5 s (≈52 MB worst case at 640x360). No encoding on the frame path: frames are kept by reference.
- On a recorded alert: pre-event 5 s + post-event 5 s, including the alert's own frame (an ordering bug found while
  designing this: the alert fires before its frame is buffered, so a strict `>` would have dropped it).
- Encoded by one background worker. Codec order, chosen by measurement (2026-11-19, dev laptop):

  | Codec | Writes | 50 frames 640x360 | Browser-playable |
  |---|---|---|---|
  | ffmpeg libx264 (pipe) | yes (ffmpeg present locally and on Colab) | n/a | yes |
  | OpenCV `avc1` | yes on this OpenCV 5.1 build; often absent in Linux pip wheels | 705 ms | yes |
  | OpenCV `VP80` webm | yes | 1017 ms | yes |
  | OpenCV `VP90` webm | yes | 5059 ms (too slow) | yes |
  | OpenCV `mp4v` | yes | 158 ms | **no** (stored as `saved_not_browser_playable`) |

- Variable delivered FPS: the clip frame rate is computed from frame timestamps, so playback runs at real speed.
- Clips record **after** the alarm logic, so they show the overlays the operator saw.

### Privacy and retention
- Clips show faces. `retention_days` (default 7) deletes events, audit rows and clip files at startup.
- `data/`, `*.db` and clip files are git-ignored. Tests use a temp `PHARMAGUARD_DATA_DIR`, and `benchmark.py` and
  `tools/track_video.py` do not record unless asked (`--record-dir`).

### Verified (`tests/test_recording.py`, 13 tests)
Required fields stored; idempotent; acknowledgement keeps the first operator; review statuses validated and audited;
survives restart; retention deletes events and clip files; the mirror copy opens as a valid DB; real clips decode with the
expected frame count via both the ffmpeg and OpenCV paths; the clip window includes pre, post and trigger frames; the ring
buffer is bounded and rate-capped; flush finalises partial clips; a crashing encoder is reported and the worker survives.
In the full pipeline, scripted shelf->bag->leave produces 2 events (REVIEW and ALERT) with camera/track/incident/score/reasons,
2 playable clips (>50 frames), acknowledgement recorded, audit rows, and the DB and clips mirrored.

---

## 10. Dashboard: Live Monitor / Event Review / Zones (2026-11-19)

### Layout
Header and **alarm strip** (banner + Acknowledge / Reset / Test) sit above the tabs, so an alarm is visible from every tab.
- **Live monitor**: camera input, annotated output, stream status, people count, active IDs, delivered/displayed FPS, latency
  breakdown, recent alerts, event timeline, detection/alert thresholds.
- **Event review** (`pharmaguard/ui_review.py`): filterable event table (severity, review status); details (all recorded fields,
  reasons, acknowledgement, staff verdict, non-accusatory framing); evidence clip player; verdict
  (confirmed / false alarm / dismissed / re-open) + note, saved with the operator name and audited.
  The **false-alarm rate is computed only from staff verdicts** (confirmed vs false alarm, "dismissed" excluded), shown as
  "not measured yet" until something is reviewed. That figure is meant for the Dec 1 report.
- **Zones** (`pharmaguard/ui_zones.py`): capture a snapshot of the live (un-annotated) frame, click polygon corners, name the
  zone, Add (working copy) → **Apply** (live, under the pipeline lock, takes effect next frame, audited) → **Save**. Applying an
  empty zone list is refused (monitoring would silently stop).

### Security decisions
- **Zone saves are confined to `configs/*.yaml`.** The dashboard may be reachable through a public share link, so a
  browser-supplied path is reduced to its file name and must end in `.yaml`. Traversal (`../`, `..\\`, absolute paths) cannot
  write outside `configs/`.
- **Clip serving**: Gradio only serves files from the cwd, temp, or `allowed_paths`. Clips live in the data dir (on Colab
  `/content/pg_data`, outside the repo), so `app.py` passes exactly that directory as `allowed_paths`, and nothing else.
- All event/alert text rendered as HTML is escaped (tested with `<script>` in reasons/zone names).

### Verified
- 19 tests (`tests/test_dashboard.py`): zone validation (name, duplicates, <3 points, collinear), normalisation, preview,
  path confinement, YAML save preserving other settings, live `set_zones` effect on the next frame, review table filters, the
  false-alarm-rate maths, escaping, and the review/zone handlers end to end on a pipeline that recorded real events + clips.
- **Real browser (Chrome, 2026-11-19, local server with seeded events):** the review table loaded on tab open; selecting a row
  showed full details; the **evidence clip played** (H.264 via ffmpeg, 10.1 s, 640x480, `readyState 4`, no media error); a
  verdict saved through the UI updated the table and the rate and was persisted with its audit row in SQLite; clicks on the zone
  image registered as numbered corners (`select` works on a non-interactive image in Gradio 6).

---

## 11. CPU Speed Defaults (2026-11-19, after operator report "annotated output is very slow")

Measured on the dev laptop (6-core CPU; its NVIDIA Quadro M2000M is unused because the installed PyTorch is the CPU-only build):
- **Auto inference size**: `detector.imgsz` defaults to None, which means 640 on GPU and **480 on CPU**. Pose detection takes 90 ms at 640 vs **61 ms at 480**
  with the same people found (4.0 vs 4.3 detections/frame on the sample photo). 416 was barely faster and much jumpier (p95 110 ms).
- **On-demand bag detection** (`objects.on_demand`, default True): the bag detector (~100 ms on CPU) runs only while a hand is entering or touching
  a shelf or is inside the 3 s carry window, the only time bag positions can change the score. Trade-off: the informational
  "hand at own bag, no shelf contact" event is no longer produced (it never affected scores or alerts).
- End to end through the real server and HTTP path (`tools/e2e_benchmark.py`, localhost): **236 → 185 ms p50, 389 → 253 ms p95,
  3.8 → 5.2 FPS**.
- The CPU remains the limit (~5 FPS). Smooth real-time needs a GPU: the Colab T4 (intended demo setup). Enabling the laptop's
  Maxwell-generation GPU (compute capability 5.0) needs a CUDA PyTorch build that still supports it; that is unverified and not attempted.

---

## 12. Fast Stream Transport (2026-11-22, after operator report "annotated display is too slow, breaking")

**Problem.** Gradio's streaming webcam keeps one frame in flight and makes 4 HTTP exchanges per frame. Over `gradio.live` each
exchange pays the network round trip, so FPS is set by latency, not by the GPU.

**Decision.** Add `POST /pg/frame` (`pharmaguard/fast_stream.py`) on the same server: body = JPEG, response = annotated JPEG.
The in-page client (Live monitor → "Start camera") keeps up to N requests in flight (default 3, selectable 1-4).
- Same origin, so the Gradio login cookie is sent automatically; requests without a valid session return 401 when auth is on.
- Frames are processed one at a time, strictly in sequence order; a frame that arrives after a newer one was processed is
  skipped (204). Queueing is bounded by the in-flight limit. A random per-camera-start session id restarts numbering.
- An earlier "drop a frame if a newer one was already received" rule raced on fast links and discarded ~50% of uploaded
  frames (measured, 194 skips in 20 s); removed.
- Plain HTTP rather than WebSockets: no new dependency (`websockets` is not installed here) and works through any HTTPS tunnel.
- Browser JPEG encode uses synchronous `canvas.toDataURL`: measured 17 ms per 640x480 frame in Chrome, while the async
  `canvas.toBlob` and `OffscreenCanvas.convertToBlob` took 930-1000 ms.
- The browser reports its own round trip (`X-PG-RTT-Ms`), shown in the dashboard's latency panel as "browser round trip".
- The Gradio webcam stream remains as a fallback in a collapsed accordion. Never run both at once (shared pipeline).
- New config: `stream.fast_jpeg_quality` (default 80).

**Measured (dev laptop, CPU, localhost; `asyncio` client posting the sample photo, network delay simulated in the client):**

| Simulated network RTT | In flight | FPS | round trip p50 |
|---|---|---|---|
| 0 ms | 1 | 8.8 | 98 ms |
| 0 ms | 2 | 9.6 | 201 ms |
| 300 ms | 1 | 2.5 | 407 ms |
| 300 ms | 2 | 4.8 | 406 ms |
| 300 ms | 3 | 7.0 | 420 ms |

Gradio stream path on the same machine, localhost: 185 ms p50, 5.2 FPS. Real Chrome against the local server (synthetic camera
feed, 3 in flight, CPU): 6 FPS displayed, browser round trip p50 508 ms (CPU queueing). **Not yet measured over `gradio.live`
on a Colab GPU**; the share tunnel could not be created from the dev machine.

---

## 13. "Item Not Returned" Trigger (2026-11-22, operator request: taking an item into a pocket/bag should alarm)

**Before:** shelf -> pocket scored 0.55 (nothing) and shelf -> pocket -> walk away 0.85 (REVIEW only). Only the bag path, or
pocketing after several browsing contacts, reached the ALERT at 1.00. Testing in a room, the operator picked up an item,
pocketed it and got nothing.

**Rule added (`behavior.py::_check_kept`):** after a shelf -> pocket/bag transfer, if the same hand does not touch the shelf
again within `keep_confirm_sec` (4.0 s), add `w_item_kept` (0.55, concealment evidence). If the person leaves view inside the
window, it is confirmed immediately. Touching the shelf again with that hand inside the window cancels it (item put back,
RETURNED_TO_SHELF event). New event type `ITEM_NOT_RETURNED`.

**Resulting outcomes (scripted skeleton tests, `tests/test_behavior.py`):**
- shelf -> pocket, stay or leave: **ALERT** 4 s after pocketing (score ~1.05; 0.50 gave 0.997 after decay, hence 0.55).
- shelf -> bag: REVIEW at the transfer (0.80), **ALERT** 4 s later (~1.3).
- pocket or bag, then back to the shelf within 4 s: no ALERT. Browsing, walking past, own-bag reach: unchanged (nothing).
- Examine at the hip for 2 s and put back (S5): still nothing.

**Trade-off (accepted for the demo, must be stated):** a person holding an item at hip height for more than 4 s without
putting it back, or carrying it at the hip towards a till, now raises an ALERT instead of a REVIEW. Real-footage false-alarm
rate remains unmeasured (P3-1). Weights and the window are configurable (`behavior.keep_confirm_sec`, `behavior.w_item_kept`).

---

## 14. Pocket Detection Made Reachable + On-Screen Diagnostics (2026-11-22)

**Operator report (live webcam, Colab):** wrist dot turned orange at the shelf but never magenta at the pocket, so no transfer
was ever recorded. The pocket test needed the wrist keypoint at confidence >= 0.35 inside a 0.30-torso circle around a hip
at >= 0.35. A hand going INTO a pocket is partly hidden, so the wrist confidence drops: the most likely failure.

**Changes (all `BehaviorConfig`):**
- `pocket_wrist_min_conf` 0.10: the pocket/bag test accepts a lower-confidence wrist (`HandObservation.reach_point`).
  Shelf contact still needs `keypoint_min_conf` 0.35 (tested: a 0.2-confidence wrist in the shelf is not a contact).
- `hip_min_conf` 0.25 for placing pocket regions (was the general 0.35).
- `pocket_radius_torso` 0.30 -> 0.42, `pocket_max_above_hip_torso` 0.10 -> 0.15 (also in `configs/demo_shelf.yaml`).
- Annotator: thin magenta circles show the pocket regions; "hips not visible: pocket check off" when hips are missing;
  a hollow marker shows a low-confidence wrist used only for pocket/bag.

**Checked:** scripted scenarios unchanged (browse, examine-at-hip-and-return, relaxed hands still raise nothing); new tests for a
0.2-confidence wrist in the pocket (alarm) and missing hips (pocket off). On the sample photo the new settings flag no hand as
"at pocket" that the old ones did not (one relaxed hand was already flagged: P3-2). **Not yet checked on live pocketing footage.**

---

## 15. Smooth Display: Live Video + Detection Overlay (2026-11-22, operator: "it triggered but the video is still choppy")

**Problem.** Even with frames pipelined (§12), the operator sees a new picture only when an annotated frame comes back,
so the display rate equals the detection rate (CPU ~5-7/s; tunnel round trips add jitter).

**Decision.** The fast stream gains a display mode (`X-PG-Mode: overlay`, default in the UI selector "Smooth"):
- The browser paints its **own camera frames at full rate** (requestAnimationFrame, only when the video has a new frame)
  and draws the latest detections on top: zones + state, bags, person boxes / IDs / score / level, wrist dots (hollow =
  low-confidence wrist), pocket circles, "hips not visible", alarm border, HUD.
- The server returns `PipelineOutput.metadata["overlay"]` as JSON: normalized [0, 1] coordinates, same colours as
  `annotator.py`. Measured on the sample photo: < 20 KB per response (an annotated JPEG is ~40-80 KB).
- The server still annotates every frame (evidence clips and the Gradio fallback need it).
- "Server images" mode keeps the exact §12 behaviour.

**Trade-off (state it if asked):** in smooth mode the boxes and dots lag the live picture by about one round trip (~0.4 s
measured on the local CPU server; tunnel adds more), so they trail a fast-moving person. Detection and alarms are unchanged.

**Measured (local server, CPU, Chrome automation window, synthetic camera):** detections 5-7/s, video painted 8-12 FPS
(the automation window itself only ran requestAnimationFrame at ~7.5-12/s, so this is a lower bound; a foreground window
paints at the display rate). Overlay drawing verified on the sample photo: 3 people, boxes, IDs, wrist and pocket markers,
zone state. **Not yet measured over gradio.live on a GPU.**

---

## 16. Box Lag: Synced Display (2026-11-22, operator: "it's smooth now but the boxes lag behind me")

**Cause.** In §15's smooth mode the live picture is current but each detection describes a frame captured one round trip
earlier, so boxes trail a moving person by speed x lag.

**Decision.** Display mode selector, default **Synced**:
- **Synced (default):** the browser buffers its camera frames (ImageBitmaps, 2.5 s) and shows them delayed by
  `capture->result lag + detection spacing + 30 ms` (smoothed, capped 2 s). Each displayed frame gets the detections
  captured just before and after it, linearly interpolated per person id / hand side, so boxes sit on the person.
  Cost: the whole picture is ~one round trip behind real time, like many CCTV systems.
- **Live:** no video delay; boxes extrapolated from the two newest detections, prediction capped at 0.7 s. Better than no
  correction, but overshoots when a person stops or turns.
- **Server images:** unchanged.
- Server overlay now includes each hand's `side` (needed to match hands between detections).

**Measured (Chrome against local CPU server; fake camera sliding a real photo up to ~250 px/s; box centre compared with
the person's true position in the displayed frame):** Synced median error **3.5 px** (p90 222 px), Live-predicted median
**69 px**; uncorrected would be ~speed x lag (~100 px here). Small sample (9-11 frames per mode: the automation window was
throttled to ~1 frame/s), so treat as indicative. The p90 includes moments when the box matched the wrong reference person.
Not yet measured over gradio.live on a GPU.


---

## 17. Lower Video Delay: Max-Delay Control + Smaller Uploads (2026-11-22, operator: "the video is delayed too much")

**Changes (browser client only):**
- Auto delay is now the median capture->result lag of the last 15 detections (the extra "+ detection spacing + 30 ms"
  margin of §16 is gone; the newest stretch is extrapolated instead of waited for).
- **Max delay** selector (default **300 ms**; Auto / 500 / 300 / 150 / 0): the video is delayed by
  `min(lag, Max delay)`; for the uncovered part of the lag, boxes are extrapolated from the two newest detections
  (capped at 0.7 s). 0 = fully live. The §16 "Live" mode is folded into this (Max delay 0).
- **Upload** selector (default **480 px**, JPEG quality 0.6; 640 / 320 available). Measured on the sample photo
  (OpenCV encoder): 640 px q70 = 70 KB, 480 px q60 = 40 KB (1.8x smaller), 320 px q60 = 19 KB (3.6x smaller).
  Smaller uploads matter when the uplink is slow and several frames are in flight. Pose accuracy at 320 px is unmeasured.

**Measured box error (Node harness running the page's real blend/overlayAt code; person walks ~190 px/s then stops dead;
detections every 150 ms, 600 ms lag):**

| Max delay | mean error | worst (just after the stop) |
|---|---|---|
| 600 ms (= lag, fully synced) | 0.5 px | 17 px |
| 300 ms (default) | 6.2 px | 75 px |
| 150 ms | 11.1 px | 104 px |
| 0 (live) | 17.6 px | 125 px |

Without any correction the error would be speed x lag = 115 px for the whole walk. Chrome check against the local server:
controls apply live (delay capped at 300 then 0), uploads arrive as 480x360, no script errors.

---

## 18. Prediction Jitter Fix; Upload Default Back to 640 px (2026-11-22, operator: "the detection isn't working now")

Reported right after §17. Two changes in §17 could explain it; both are addressed (the operator's screen has not been seen):
- **Prediction amplified jitter (confirmed bug).** Extrapolation took velocity from the two newest detections. With fast GPU
  detections (~30 ms apart), normal keypoint jitter over 30 ms looked like high speed and was projected up to 300 ms ahead.
  Node harness on the page code, person standing still, +-3 px detection jitter: boxes off by mean 21.5 / worst 58 px at
  30 ms spacing (wrist dots jitter more, so worse). Fix: velocity over >= 300 ms of detections (`VELOCITY_BASE_MS`):
  mean 3.0 / worst 7.6 px at 30 ms spacing, 4.5 / 9.5 px at 150 ms. Walk-then-stop at the 300 ms cap: mean 7.9 px,
  worst 75 px (was 6.2 / 75).
- **Upload default 640 px again (JPEG 0.7), 480/320 remain selectable.** Sample photo, pose model at imgsz 640: wrist confidence
  mean 0.63 (640 q70) vs 0.59 (480 q60); a small effect on this photo, but detection was known to work at 640.

---

## 19. Alarm Sound Latency + Duplicate Person Suppression (2026-11-22, operator: "the sound lags and it seems to be tracking 2 people when there's only one")

**Sound lag.** The siren followed the dashboard's alarm panel, refreshed by a 0.5 s Gradio timer whose every tick needs several
round trips over `gradio.live`, on top of the detection lag. Now the overlay JSON of every fast-stream detection carries
`sound: {sounding, seq, kind, volume}`; the page's siren script uses it while fresh (< 1.5 s old) and polls every 100 ms
(was 250 ms), falling back to the panel otherwise (camera stopped, Gradio fallback stream). The siren is not subject to the
display delay of §16-17: it plays when the result arrives. Tested: overlay carries TEST/ALERT sound state; page scripts parse.

**Two people for one.** Close to a webcam the pose model can return two boxes for one body (e.g. upper body inside full body)
that overlap too little for its NMS (IoU 0.45). Boxes cannot distinguish this from two people overlapping; skeletons can.
`detector.suppress_duplicate_poses` (on by default, `detector.dedupe_poses`): two detections sharing >= 3 confidently visible
keypoints with median distance < 0.08 x box height are one person; the one with more visible keypoints (then higher
confidence) is kept, so the full skeleton with hips survives. Tests: same body twice -> 1 (full-body kept); two people one
partly behind the other (boxes overlapping ~60%, skeletons 50 px apart) -> 2; sample photo unchanged (3 people either way).
**Not verified on the operator's footage**; a dashed "(occluded)" second box would instead be a lost-track ghost (shown up
to `tracker.lost_track_seconds` = 2 s) and is not changed here.

---

## 20. Pocket = Bent Elbow; Faster Alarm (2026-11-22, operator: alarm late, dots late, alarms with nothing taken, "pocket when hand at side", some real pocketing missed; runtime CUDA)

**Root cause of the false alarms:** §14 widened the pocket disc, and a relaxed hanging hand fell inside it. Shelf contact, then
simply lowering the arm, read as shelf -> pocket -> not returned -> ALERT. Anthropometrically a relaxed wrist hangs only
~6-8 cm below the hip joint, so position alone cannot separate it from a hand in a pocket.

**Changes (`interaction.py`, `BehaviorConfig`):**
- Pocket region is a box per hip: +-0.40 torso horizontally, 0.15 torso above to 0.25 below the hip keypoint (was a 0.42 disc).
- **Arm shape:** a hand only counts as in a pocket if the shoulder-elbow-wrist angle is < 160 deg (`pocket_straight_arm_deg`).
  A hanging arm is straight. Skipped when shoulder/elbow are not visible.
- Partly hidden wrist accepted from confidence 0.20 (was 0.10: too noisy).
- Faster: `pocket_hold_sec` 0.6 -> 0.4 (quick dips into a pocket were missed), `keep_confirm_sec` 4.0 -> 2.5. Alarm now comes
  ~0.4 + 2.5 s after the hand reaches the pocket, plus network lag.
- Overlay and server annotation draw the pocket boxes.

**Tests:** scripted skeletons now have elbows for two new poses. Shelf contact then a relaxed straight arm with the wrist inside
the band for 8 s: nothing (with the arm check disabled the same script raises an ALERT, i.e. the test reproduces the report).
Shelf -> pocket with a bent elbow: one ALERT within hold + keep window. All earlier scenarios unchanged (155 tests).
**Not verified on real footage**; the 160 deg threshold and band are first estimates for calibration on staged clips.
"Dots change late" is network lag (GPU compute is not the bottleneck); not changed here.

## 21. Phone Cameras over WebSocket (2026-11-24, owner request: "my phone acts as PharmGuard's camera")

**What:** `pharmguard-camera/` — a PWA the phone opens, and a FastAPI server (port 8000, separate from the Gradio dashboard)
that receives JPEG frames on `WS /ws/camera?cam=NAME` and runs each through `PharmaGuardPipeline`. Pairing link
`http://LAN_IP:8000/?cam=NAME&start=1` (QR in the terminal and at `/pair`). Protocol and endpoints: `pharmguard-camera/README.md`.

**Decisions:**
- **One `PharmaGuardPipeline` per camera_id** (tracker, behaviour engine, alerts, alarm, event store/evidence with
  `recording.camera_id = NAME`). **One shared detector** (pose + bag model) behind a lock: memory does not grow per phone,
  and ultralytics `predict()` is not thread-safe. Throughput is therefore split between phones (measured on CPU, dev laptop,
  bus.jpg at 640x853: 1 phone ~2.9 frames/s round trip, 2 phones ~1.5 frames/s each).
- **WebSocket here, unlike §12's plain HTTP**, because the phone is on the LAN (no tunnel) and one socket per phone gives
  ordered frames for free. Exactly one reply per frame (`detections` or `skipped`), so the phone keeps <= 2 in flight; the
  server only ever processes the newest frame, so a slow laptop drops frames rather than building delay.
- **Return format** `{x1,y1,x2,y2,label,conf,alert}` normalized to [0,1] (convention 3), plus `level`/`track_id`/`score`.
  `alert` = person at REVIEW or ALERT level, i.e. "for staff review"; the siren follows ALERT only (convention 5).
- `pipeline._overlay_payload` gained a `conf` key per person (additive).
- Dashboard: "Phone cameras" tab (`pharmaguard/ui_phones.py`) shows `<img src="{server}/view/{id}">` tiles, polls
  `/api/cameras` at 1 Hz, offers Acknowledge/Reset and plays its own siren while a phone camera's alarm sounds. The camera
  server allows the dashboard origin via CORS (`PG_CORS_ORIGINS`). New CLI flag `--phone-cameras URL`.
- Server dependencies live in `pharmguard-camera/server/requirements.txt` (own venv; adds `fastapi`, `uvicorn[standard]`,
  `qrcode`); the main `requirements.txt` is unchanged. `PG_DETECTOR=none` runs without torch (no detection, frames only).

**Risks / not done:** the camera server has **no login**: anyone on the Wi-Fi can view feeds (faces) and acknowledge
alarms. One zone config (`PG_CONFIG`) for all phones. Plain HTTP needs Chrome's insecure-origin flag on each phone.
Not yet tested with a real phone or in a real browser.

### 21a. iPhone HTTPS, per-camera zone editor, generic item boxes (2026-11-24)

- **iPhone:** iOS allows the camera only on HTTPS and has no insecure-origin flag. The camera server now also serves
  HTTPS on 8443 when `server/certs/cert.pem` + `key.pem` exist (made with mkcert for the LAN IP); the public CA cert is
  served at `/ca.crt` for installing as an iOS profile. `certs/` is git-ignored (private key). Verified with a real iPhone:
  profile installed, PWA streamed over `wss://` (hundreds of frames processed). Vercel was considered and rejected: no
  WebSockets/persistent state/size for torch, and an https page cannot reach a plain-http LAN server anyway.
- **Zone editor per phone camera** (`/zones/{camera_id}`): tap corners on the latest raw frame, saved to
  `server/zones/{camera_id}.json`, applied live via `PharmaGuardPipeline.set_zones`, loaded when that camera's pipeline is
  created (overrides `PG_CONFIG` zones). Validation: 3-24 corners, area >= 0.2% of the image, unique names, <= 8 zones.
- **"Every object" scan** (`ItemDetectorConfig`, `items` section; **default off**, on for phone cameras via `PG_ITEMS=1`).
  Owner asked for shelves, chairs, mobile phones and small objects, and "every object, labelled 'object' if unnamed".
  COCO has no shelf class, so the backend is **YOLOE prompt-free** (`yoloe-11s-seg-pf.pt`, 4,585 built-in names incl.
  shelf, chair, smartphone, bottle, box, medicine) via `YOLOEDetector(BaseDetector)`. Measured on the dev laptop CPU
  (640 px): YOLO-World-s 220-370 ms, YOLOE-11s-pf 350-570 ms per frame (both measured while a phone was also streaming,
  so somewhat inflated), vs ~170 ms for yolov8n; at 960 px YOLO-World took 530-1000 ms.
  - Runs in `AsyncObjectScanner` (background thread, newest frame only, full input resolution), never on the per-frame
    path. Scanning flat out still cut person tracking from ~3.0 to **2.0 frames/s** (shared CPU, measured with no phone
    connected), so `min_interval_sec` = 1.0 by default: tracking measured **2.6 / 3.0 frames/s**, object boxes refresh ~1/s.
  - Label rule: name shown when conf >= `name_confidence` (0.45), otherwise `object` (raw name kept as `name`);
    synonyms merged (smartphone/phone -> mobile phone, bookshelf -> shelf, office chair -> chair); people/body parts
    dropped (pose model's job); boxes > 60% of the frame dropped (scene labels such as "martial arts gym").
  - Small objects: `imgsz` (`PG_ITEMS_IMGSZ`, e.g. 960); the phone then uploads frames that wide (`send_width` in hello)
    and captures at up to 1280x960. Slower; not yet measured end to end.
  - **Uncluttered by default** (owner: "showing all the detections makes the system not user friendly"): `show` =
    `key` draws only `key_names` (shelf, chair, mobile phone, phone/tablet, laptop, bottle, box, bag, cup, medicine);
    the phone has an **Objects: Key / All / Off** button (remembered per phone). Every box is still sent, flagged `key`.
    On iPhone footage a phone seen from above was labelled "tablet computer" (86%), so tablet computer -> `phone/tablet`.
  - **Display only**: never given to the behaviour engine or alerts (unit test). Low-confidence names are unreliable
    (bus.jpg sample: "stop sign", "trench coat" below 0.45 shown as `object`).
- Bag boxes now carry the detector's real confidence (`overlay.bag_conf`); previously the phone output hard-coded 1.0.


## 22. Demo Runs on the Laptop; Colab Is GPU Evidence Only (2026-11-27)

**Decision (owner, after the Colab measurements below):** the 1 Dec live demo runs the **laptop camera server** with the
**iPhone on the same Wi-Fi/hotspot** (`pharmguard-camera/server`, `python main.py`, no internet in the frame path).
Colab is kept only as **GPU evidence** (benchmarks). Detection, behaviour and alert logic are unchanged by everything here.

**Why not Colab live:** GPU compute is ~5x faster than the laptop, but from Ghana the iPhone -> Cloudflare -> Colab round
trip, not the GPU, limits throughput. The real iPhone reached **0.5-1.1 frames/s**; at that rate a quick reach-and-conceal
falls between frames, and in the staged try **no alarm fired**. The behaviour engine needs several consecutive frames of
the hand in the shelf and then at the pocket/bag (§13, §20); 5 frames/s is a working minimum (an engineering
estimate, not a measured threshold; to be checked in the staged runs).

### Measurements (all measured; "compute" = server's own processing time per frame, "round trip" = send -> reply at the client)

| Setup | Object scan | In flight | Delivered | Round trip p50 / p95 | Compute p50 / p95 |
|---|---|---|---|---|---|
| Laptop CPU, localhost (`test_client.py`, bus.jpg, 100 frames) | on | 1 | 5.2 fps | 157 / 337 ms | 143 / 323 ms |
| Laptop CPU, localhost | on | 2 | 5.2 fps | 363 / 578 ms | 161 / 348 ms |
| Laptop CPU, localhost | **off** | **1** | **9.4 fps** | **93 / 112 ms** | 79 / 98 ms |
| Laptop CPU, localhost | off | 2 | 9.9 fps | 179 / 277 ms | 80 / 117 ms |
| Colab T4 (torch 2.14.1+cu130), from inside Colab through the tunnel (M-1) | on | 1 | 21.5 fps | 45 / 53 ms | 18 / 24 ms |
| Colab T4, M-1 | on | 2 | 30.9 fps | 57 / 96 ms | 21 / 32 ms |
| Colab T4, M-1 | off | 1 | 20.8 fps | 45 / 59 ms | 18 / 26 ms |
| Colab T4, M-1 | off | 2 | 27.6 fps | 70 / 84 ms | 26 / 34 ms |
| **Real iPhone in Ghana -> Cloudflare tunnel -> Colab T4** (O2-11, 640x853 portrait) | on | 2 | **1.1 fps** (209 frames, 0 skipped) | not measured | 28.5 ms |
| Same, second run | on | 2 | **0.5 fps** (299 frames, 0 skipped) | not measured | 19.3 ms |

- Option 1 `benchmark.py` on the T4 (dashboard pipeline, 640x360, FP16): pipeline **15.4 ms**, total incl. JPEG encode
  **17.3 ms p50** (56.6 fps compute ceiling).
- M-1 runs from inside Google's network, so it shows the tunnel's overhead, not the internet path. M-2 (laptop -> tunnel)
  was **not run**. The Cloudflare tunnel cell (O2-8) worked on its first real run.

### Changes made for the laptop demo

- **Object scan off by default** (`PG_ITEMS` default `0`, was `1`): on the laptop CPU it halved throughput (9.4 -> 5.2 fps)
  and doubled latency. `PG_ITEMS=1` opts back in. The scan stays display only.
- **1 frame in flight by default** (`PG_MAX_IN_FLIGHT`, default `1`, was a fixed 2): same throughput on localhost,
  about half the latency (93 vs 179 ms p50). `PG_MAX_IN_FLIGHT=2` remains for slower networks.
- **Too-slow warning:** below `SLOW_FPS = 5` (or no frame for > 2 s, after 10 frames of warm-up) the phone, `/monitor`
  and the dashboard's Phone cameras tab show "too slow for reliable detection". `/api/cameras` carries `slow`; the phone
  gets the threshold in `hello.slow_fps` and shows its live fps in a badge.
- **Rotate hint:** the iPhone sent portrait 640x853 frames; the PWA shows "Rotate to landscape" while frames are portrait
  (hint only; streaming continues).

### Other decisions made in this round (2026-11-27)

- **Rear camera by default, never mirrored.** PWA and the dashboard's fast stream request
  `facingMode: {exact: "environment"}`, falling back to `{ideal: "environment"}` on `OverconstrainedError`/`NotFoundError`
  (laptops). The PWA's Flip button is session-only (never saved), so every start, reload or QR scan opens the rear camera.
  The Gradio fallback webcam uses `WebcamOptions(mirror=False, constraints={"video": {"facingMode": "environment", ...}})`
  (Gradio 6.32 already supports this, so no re-pin). Verified in headless Chrome with fake cameras: frames reach the server
  unmirrored (left/right colour test), laptop fallback works.
- **Access key (`PG_ACCESS_KEY`)** on the camera server. Unset = unchanged LAN behaviour. Set = every route except the
  static PWA shell and the public CA cert returns 401, and the WebSocket closes with 4001, unless the key arrives as
  `?key=`, `X-PG-Key` or the HttpOnly `pg_key` cookie (set from a valid `?key=`). Constant-time compare. The QR/pair link
  carries the key, so pairing stays one scan; the PWA stores it. The dashboard's Phone cameras tab adds it when
  `PG_ACCESS_KEY` is in its environment. Required for any public tunnel; optional on a private hotspot.
- **Colab Option 2** (camera server on the GPU + Cloudflare quick tunnel) is in the notebook and worked, but is not the
  demo path (above). The SQLite DB stays on local disk and is mirrored to Drive (rule 11); zones (`PG_ZONES_DIR`), alerts
  and weights live on Drive. O2-10 (dashboard alongside) has **not** been run on Colab and is labelled "not for the demo".
- **Notebook install** pins torch/torchvision to the installed **distribution** versions (`importlib.metadata`), not
  `torch.__version__`: the two differed on the dev laptop (`2.10.0+cpu` vs `2.10.0`) and pip failed with
  ResolutionImpossible.

### Remaining limits

- **Latency over the internet** (any cloud path) is too high from Ghana for reliable detection; local Wi-Fi only.
- **Privacy:** on Colab, frames pass through Cloudflare (Option 2) or Gradio's share relay (Option 1). Staged, consenting
  participants only. Anyone with the keyed link sees the cameras.
- **Free Colab** can disconnect idle sessions or stop web UIs; it is not relied on for the demo.
- **Laptop CPU ceiling ~9-10 fps** with the scan off (one phone); a second phone splits it.
- **False-alert / miss rates on staged footage are still unmeasured** (P3-1).

## 23. Phone Path = Webcam Path (2026-11-29, owner: "I want the iPhone camera to behave EXACTLY the same")

Parity audit of the laptop camera server against the webcam dashboard. Both already ran the same `PharmaGuardPipeline`
(same detector, tracker, behaviour engine, AlertManager, AlarmController, EventStore, EvidenceRecorder, annotator); the
differences were in what each was *given*. Fixed without touching detection, behaviour or alert logic:

- **Same config file.** The camera server now loads `configs/demo_shelf.yaml` when `PG_CONFIG` is unset (it ran on code
  defaults before; values happened to match, but tuning in the YAML would not have reached the phone).
- **Same data and logs.** Relative `recording.data_dir` and `alert.alert_log_file` resolve against the repo root, so phone
  events and clips go to `data/` (the DB the Event review tab reads) and alerts to `logs/`, with `camera_id` = the phone
  name. Before, they landed in `pharmguard-camera/server/data|logs` and never reached Event review. Two processes now
  write one SQLite file; writes are single autocommit rows and SQLite's file lock + 5 s busy timeout serialises them.
- **No silent webcam zone.** A phone only uses zones drawn for it (`zones/<cam>.json`). The config file's zone was drawn
  on the webcam view, so a phone without its own zone now has **none**: the PWA, the `/view` frame (yellow strip),
  `/api/cameras` (`no_zones`) and every WS reply say "draw zones first". "Clear all zones" replaces "Use default zone".
- **Bag detector cadence in seconds.** `objects.frame_stride` (every 3rd frame) became `objects.interval_sec` = 0.3 s of
  frame time: the same as before at the measured ~9-10 fps, but no longer dependent on the camera's frame rate.
  Remaining frame counts are not durations: `tracker.min_confirm_hits` = 2 detections, trail length (display) and
  telemetry window (stats).
- **Laptop monitoring = the dashboard's Phone cameras tab** (chosen over making the phone a Live monitor source: the tab
  already showed the annotated `/view` feed, siren and ack/reset; a Live-monitor source would have needed the phone
  stream routed into the dashboard process). Each tile now shows the camera's REVIEW/ALARM banner rendered by the **same
  `format_alarm_html`** as the webcam strip (moved from `ui.py` to `alarm.py` so the camera server can use it without
  Gradio; `elem_id=""` so it never shadows the strip's `#pg-alarm`), the same two buttons (Acknowledge alarm / Reset
  alarms), the siren at `alarm.volume`, polled every 0.5 s (= `alarm.poll_interval_sec`, was 1 s). Event review gained a
  **Camera** column; phone events carry the phone name.

## 24. Watch View for Option 1 (2026-11-30, owner: "build the watch view for option 1")

**Problem:** in Colab Option 1 the iPhone opens the `gradio.live` dashboard and streams with **Start camera**. Each
annotated result went back only to the sender (`POST /pg/frame`), so the laptop showing the same dashboard had alarm
strip, panels and Event review, but **no video**.

**Change:** `FastFrameService` keeps the newest annotated frame; `GET /pg/watch?after=<id>` (same login as `/pg/frame`)
long-polls for a newer one (2 s, then 204). The Live monitor tab has **Watch other camera**: the laptop draws those JPEGs
on the same canvas. Long-poll was chosen over MJPEG because a request/response per frame passes any proxy (the
`gradio.live` relay could buffer a never-ending response), and each reply is the newest frame, so a slow link skips
frames instead of falling behind.

**Cost:** in overlay mode (the iPhone's default) the server does not encode a JPEG at all; it now encodes one per
processed frame **only while someone watched in the last 5 s** (5.1 ms p50 on the laptop CPU, §2 benchmark; less on a T4),
inside the sending phone's request. The watcher's download (~40-80 KB per frame) uses Colab's upload, not the phone's.

**Unchanged:** processing order, ordering rules and the single-stream model. Two browsers must not both **Start camera**
(the server tracks one camera session; they would reset each other's numbering). Watch refuses to start while this
browser's own camera runs, and Start camera stops watching.

**Verified:** unit + live-server tests (`tests/test_fast_stream.py`), Chrome on a local logged-in server with a fake phone.
**Not verified:** over `gradio.live`, with the iPhone, or on a T4.

**Smaller watch frames (2026-11-30, owner: "the feed from the phone is lagging" → "make the laptop watch frames
smaller").** Watch frames are now encoded separately from the sender's: downscaled to the watcher's **Watch size**
(480 px default; 640 / 320 selectable; `?w=`, clamped 160-1280) at JPEG quality 60 (sender keeps 80). Measured on
`bus.jpg` 640x480: sender frame 86.5 KB; watch 640 px 59.3 KB, **480 px 32.0 KB**, 320 px 16.6 KB. In Chrome on the local
server (annotated frames): 63 / 34 / 18 KB per frame. The phone's own frames and the pipeline input are unchanged; the
extra encode still runs only while someone watched in the last 5 s. Not yet measured over `gradio.live`.

## 25. Pharmacy Rules (branch `feat/pharmacy-rules`, from 2026-12-02, owner request: real pharmacy layout)

Built one step at a time; each step is committed only with its tests passing. Owner accepted all 13 design
recommendations from the step 1 review (2026-12-02).

**Step 2: zone types.** `ShelfZone.zone_type` is one of `shelf`, `counter` (customer side), `staff_area` (behind the
counter), `cash_drawer`, `controlled_cabinet`, `exit`; default `shelf`, so zone files and YAML written before types
existed load unchanged. Both editors assign it (phone `/zones/<cam>`: type picker, one colour per type; dashboard Zones
tab: Zone type dropdown). The camera server's `validate_zones` keeps the type, rejects unknown ones, and allows 12 zones
(was 8: two shelves plus the five other areas need 7). **Only `shelf` zones feed the existing shelf-contact /
concealment engine** (`behavior.py`): a hand over the counter or in the drawer is not browsing evidence, and the counter
must not turn a paid customer's bagging into "shelf -> bag". The other types are used by the pharmacy rules (next steps).

**Step 3: roles** (`pharmaguard/pharmacy.py`, `PharmacyRules`, config section `pharmacy:`). Runs after the behaviour
engine each frame. A person is "in" an area zone when `area_min_overlap` (0.40) of their box lies inside it. A track
becomes **staff** after `staff_after_sec` (3 s) in a `staff_area`, **only if it was never seen outside the staff area
first** (owner decision 2: otherwise a customer standing behind the counter for 3 s would turn into staff instead of
raising the alarm in step 5). Seen outside the staff area = **customer** for life; staff stay staff for life of the
track; a new track only ever seen in the staff area, for under 3 s, is **pending** ("staff?"). No staff area drawn =
everyone is a customer. The role is on the box label (laptop overlay `ID #3 staff | 0.00`, phone `person #3 · staff`).
**Limit:** roles live with the track: a person the tracker loses for more than `lost_track_seconds` (2 s) comes back
as a new track and is re-classified from where they are; a staff member who enters from the shop door is a customer.

**Step 4: transactions** (`PharmacyRules`, one state machine per customer; INFO events only, never alerts).
Customer at the counter (box in a `counter` zone) + a staff member in the staff area -> **HANDOVER** when a customer
wrist and a staff wrist are within `handover_max_dist` (0.06 of the frame **width**, owner decision 1: a fraction, not
pixels, so 640 and 960 px uploads behave the same) with the meeting point over the counter, held `handover_hold_sec`
(0.3 s) -> **PAYMENT** when that staff member's wrist enters a `cash_drawer` within `payment_window_sec` (20 s) ->
optional **CHANGE** when the staff wrist comes back to the counter within `change_window_sec` (15 s). The sale completes
at CHANGE, at the end of the change window, or when the customer leaves the counter (`counter_leave_sec`, 1 s) after
PAYMENT; the customer is then **paid**. A handover with no drawer step in time is **abandoned** (not paid). Wrist entry
into drawer / counter is debounced `wrist_debounce_sec` (0.3 s). No torso exclusion for counter and drawer: the drawer
sits at the staff member's own waist. The laptop view shows a green "TRANSACTION: customer #2 / staff #1 - PAYMENT"
strip; box labels show the stage (and PAID after); the phone label too.
**Limits:** pose cannot see money or goods, so a "handover" is two hands meeting over the counter; card payments
never touch the drawer, so they end as abandoned (not paid) - there is no card-terminal zone.

**Step 5: customer rules.** Each rule fires **once per person** at its configured level (`off` / `REVIEW` / `ALARM`)
straight into `AlertManager` (cooldown, siren for ALARM, clip, event store) with an operator title and one
plain-English reason. **Rule events are not added to the suspicion score** (changed from the step 1 plan after review:
two REVIEW-level rules would otherwise add up to an ALARM); the box turns amber/red for the rule's level.
- **Exit without paying** (REVIEW): entering an `exit` zone (`exit_enter_sec` 0.5 s, or leaving view while entering it)
  with no sale completed since a **shelf -> bag/pocket movement** (owner decision 3; `exit_requires_concealment: false`
  gives the literal "any shelf contact" rule, which flags every browser who buys nothing).
- **Paid customer bagging** (decision 4): the grab-and-conceal engine asks the pharmacy rules for a sale completed in
  the last `paid_grace_sec` (120 s); an item taken from a shelf **before** that sale and put into a bag/pocket is
  logged as "put away after paying", not concealment. A shelf contact after paying re-arms the normal rule.
- **Customer in the staff area** (ALARM, after `customer_staff_area_sec` 1 s), **customer wrist in the cash drawer**
  (ALARM), **customer wrist in the controlled cabinet** (ALARM; torso exclusion applies, as for shelves).
- **Loitering** (REVIEW): `loiter_sec` (300 s) at the shelves, added up, reset by a counter visit. Owner-requested
  exception to the browsing cap (CLAUDE.md §4.5): it is a separate rule, not browsing score, and its time is long.

**Step 6: staff rules.** `rule_rearm_sec` (120 s): the same rule may fire again for the same person after this long
(staff are tracked all day; "once per person" would silence a second drawer-to-bag hours later). Staff bag/pocket
transfers are per person, not per hand.
- **Drawer -> bag** (ALARM) / **drawer -> pocket** (REVIEW, owner decision 6): the staff hand leaves the cash drawer and
  within `staff_conceal_window_sec` (3 s) enters any handbag/backpack box (a staff bag may sit beside them, not overlapping
  their body) or the hip/pocket region, with **no sale in progress** when the hand went in or now. Pocket is stricter
  than for customers: the elbow must be visible (bent) and the hand held `staff_pocket_hold_sec` (0.6 s), because
  closing a waist-height drawer looks like reaching for a pocket.
- **Drawer opened with no customer at the counter** (REVIEW).
- **Controlled cabinet -> bag / pocket** within 3 s (ALARM both; torso exclusion for the cabinet, as for shelves).
- **Handover with no drawer step** (possible sweethearting; **off** by default, owner decision 5: card payments never
  touch the drawer). Fires on the staff member when a handover is abandoned.
- The bag detector (on demand) now also runs while a staff hand is in, or has just left, the drawer or cabinet.
**Limits:** a staff bag placed exactly where a resting hand hangs counts as "hand already in the bag", so no new
drawer-to-bag entry can happen - keep bags off the counter edge in view. Hips behind a counter are often hidden, which
switches the pocket checks off (the overlay says "hips not visible").

**Step 7: config and explanations.** `configs/demo_shelf.yaml` has a `pharmacy:` section with **every** pharmacy setting
at its default, each with the same plain-English comment as its code description (a test checks the section matches
`PharmacyConfig` field for field, with a comment above each, and that it loads to the defaults). Rule levels accept
what people type in YAML: a bare `off` (which YAML reads as `false`), and `review` / `alarm` in any case. Every rule
alert carries a neutral title ("STAFF HAND: CASH DRAWER TO BAG - ALARM: Till (person #1)") and a one-sentence reason
("Staff #1 hand went from the cash drawer (Till) to a handbag/backpack 0.6s later, no transaction in progress"); a
test rejects accusing words (theft, steal, shoplift, ...) in any alert title, reason or message.

**Step 7b: extra rules** (owner decisions 8-12). Scene rules in new `pharmaguard/scene.py` (`SceneMonitor`, config
section `scene:`); area and customer rules in `pharmacy.py`. Camera-wide rules are reported as person #0 ("camera").
- **Camera tampering** (ALARM): every 0.5 s on a 160x120 grey copy (< 2 ms): dark (mean < 25), almost blank (spread < 8),
  blurred (sharpness < 0.25 x reference), moved (phase-correlation shift > 8 % of the width **with match confidence
  >= 0.3**: measured 0.84-0.94 for a real shift, 0.04-0.11 for an unrelated view, 0.42 for a person passing the lens),
  pointed elsewhere (similarity < 0.2). Must last 3 s. Paused 10 s at start-up and after zones are saved, then the view
  becomes the new reference (decision 11). Tests that feed pure black frames turn it off.
- **After hours** (ALARM): anyone in view outside `opening_hours` (PC wall clock; empty = off, so it never fires by
  surprise); staff exempt 30 min before opening / after closing (decision 10); pending roles wait. Live only.
- **No staff present** (REVIEW, 60 s), **bag in staff area** (REVIEW, 5 s; bags overlapping a customer are ignored -
  found in testing: a customer's bag at the counter hangs over the staff area), **staff area crowded** (ALARM, > 2 people).
- **Repeated touches of one shelf, no counter visit** (off by default, decision 8), **crouching at a shelf**
  (REVIEW; knee-to-hip height < 0.3 torso for 2 s; needs knees in view; customers only).
- **Knife** (decision 9: 3 sightings in 1.5 s, conf >= 0.5, near a wrist; COCO class 43 added to the bag detector
  only when on). **OFF by default: measured 88 ms per object-detector scan on the laptop CPU (pose model: 84 ms), so a
  scan every 0.4 s adds ~24 ms per frame on average and drops the phone from ~9 to ~7 frames/s**, breaking the 9 fps
  requirement. **Person on the floor** (ALARM): box >= 1.2x wider than tall and shoulder-hip line within 35 deg of
  horizontal for 10 s (decision 12).
- Object detector schedule: around hand activity every 0.3 s (as before); otherwise every 2 s only while a staff area
  is drawn (+~5 ms per frame), every 0.4 s only if the knife rule is on; never otherwise.

**Step 8: tests and measurements.** Every rule has scripted fire / no-fire tests (`tests/test_pharmacy_*.py`, 342 in
the suite). `tests/test_pharmacy_day.py`: a normal stretch of a day with every zone type and every default rule on
(staff serving, a customer who browses, buys and leaves, one who browses and leaves without buying) raises **nothing**
at 5, 9 and 15 fps; the same day plus one staged drawer-to-bag raises only that and what is also true (drawer with no
customer, bag in staff area). **Measured** (real pose model, laptop CPU, `bus.jpg` 640x480, 120 frames): shelf-only
zones p50 78 ms / p95 123 ms, rules 1.7 ms; full pharmacy layout p50 67 ms / p95 120 ms, rules 2.7 ms, object scans
3.1 ms per frame on average (2 s bag timer) - about 13-15 frames/s compute, within the 9 fps requirement.
**Live phone path** (`tools/e2e_scripted_phone.py`): browse silent, conceal REVIEW 3.2 s -> ALARM 5.8 s, clip saved:
PASS. Its first run found a false "blurred lens" alarm: the reference view was a snapshot of a plain wall with a person,
so the person leaving looked like lost sharpness. Fixed: the reference follows the scene slowly (`tamper_adapt_sec`,
30 s) and blur is judged per grid cell, only where brightness did not change (`blur_cells_frac` 0.8 of comparable cells
must lose detail; a smeared lens blurs all of them).
**Found, not changed (owner: keep grab-and-conceal as it is):** the concealment rule treats any bag overlapping a
person as theirs, so another customer's bag passing right over someone's hand within 3 s of their shelf contact counts
as "hand to bag".

**Owner run 2026-12-02 (iPhone, first real use): two false alarms, fixed.** (1) "Crouching at shelf" fired when a
person **sat down** (the old phone zone `Shelf_2` covers ~95% of the picture, so everyone is "at a shelf", and sitting
drops the hips to the knees just like crouching): `crouching` is now **off** by default. (2) "Camera pointed
elsewhere" fired, most likely with someone close to the phone: tampering now **leaves detected people out** (their
boxes, +10%, are filled from the reference before the blur / moved checks; if people hide > 70% of the picture those
checks wait, `tamper_min_visible`), the reference is taken from a view without people (or after one more settle period
if someone never leaves), and dark / blank are checked without needing a reference.
`test_fast_stream.py::test_live_server_watch_requires_login_and_shows_the_phone_stream` failed once in a full run under
load and passed alone with and without this change (timing-sensitive live-server test).

**Monitoring UI redesign 2026-12-02 (owner: "video too small, alerts hard to notice, cluttered, looks dated").**
One control-room look across the camera server `/monitor`, the dashboard Phone cameras tab and the Live monitor tab
(Windows fonts Bahnschrift / Cascadia Mono, so it works offline; green = live, amber = review, red = alarm).
`/monitor`: the selected camera fills the screen, a side rail lists cameras and the alerts of this session, a full-width
flashing banner shows the worst alarm/review with its **reasons** and Acknowledge / Reset, plus an opt-in siren.
`/api/cameras` alarm now carries `reasons`, `zone`, `severity` per alert and `latest_review` (`banner_html` kept).
Video overlay decluttered (display only; detection, rules and thresholds unchanged): person tag is `#id role` plus
REVIEW/ALERT only when flagged (score number removed), zone tag is the zone name (+ "hand in" on contact), pocket boxes
and "hips not visible" debug text removed, trails 1 px / last 12 points. Dashboard: full width, video column wider,
alerts listed first, latency / IDs / event timeline folded into "Diagnostics".

**2026-12-02: every-object scan ON by default in `start_demo.bat`** (owner's decision, replacing the 8 s question that
defaulted to No). Cost on the laptop CPU: ~1 s per scan, people tracking roughly halved (measured 2026-11-27).
`start_demo.bat fast` turns it off. Display only: alerts are unchanged.
**Object scan switch on the dashboard (2026-12-02).** Phone cameras tab button "Object scan: ON/OFF" ->
`POST /api/objects {"on": bool}` on the camera server -> `bridge.set_object_scan()`: pauses/resumes the scan on every
phone pipeline (`pipeline.object_scan_on`; off = no new scans, boxes cleared, scanner thread idles, CPU back to
tracking). First switch-on loads the model when started with `start_demo.bat fast` (a few seconds). A phone already
streaming keeps its upload width (640 px when started fast) until it reconnects. `/api/cameras` reports `objects_on`.

## 26. Cross-Zone Reasoning: Per-Person Event History + Score (2026-12-02, owner request)

Owner decisions (2026-12-02): (1) keep the ByteTrack tracker and add a **ReID re-link layer** (BoT-SORT's ReID
encoder from Ultralytics, `yolo11n-cls.pt`, downloaded with permission) instead of running BoT-SORT + ReID on every
frame; (2) former instant ALARM rules become history events worth the ALARM threshold, so they still alarm at once.
Camera-wide rules (tampering, after hours, person on floor, no staff, crowded staff area, bag in staff area: person #0)
are unchanged. Single camera only.

**How it works** (`pharmaguard/ledger.py` `PersonLedger`, `pharmaguard/person_score.py` `PersonScoreEngine`, config
`score:`, on by default; `score.enabled: false` restores the older per-rule alerts).
- Every person keeps a timestamped history: zone entered / left (any zone type, box overlap >= `area_min_overlap`,
  held `zone_hold_sec` 0.5 s), shelf contact, item returned, hand to pocket / bag, handover, drawer (payment step),
  transaction completed / abandoned, the pharmacy rules, re-link, exit.
- Points (`score.points`): shelf contact +1 (all shelf contacts together capped at `browsing_cap` 2, below REVIEW:
  browsing alone can never alert), item returned -1, hand to pocket +2, hand to bag +3, transaction completed -4,
  exit after an unpaid bag/pocket +3, former instant ALARM rules +6. Pharmacy rules not listed count at their configured
  level (ALARM = `alarm_threshold`, REVIEW = `review_threshold`); rules set to `off` never reach it.
- Verdict: REVIEW at `review_threshold` 3, ALARM at `alarm_threshold` 6 (validated: cap < REVIEW < ALARM). Raised the
  first time the score crosses during the visit (once per level per visit), and decided again when the person
  **exits**: entering an `exit` zone, or the tracker dropping them (2 s unseen). An item counts as paid if a sale
  completed after the shelf contact it came from (bagging at the counter after paying is a normal purchase).
- The alert's reasons ARE the history ("t+2.5s hand to bag: Shelf_A (+3)"); monitor and banners show the latest
  6-8 lines, Event review the whole history. Titles: "ALARM - review now: person #2, visit score 7 at exit".
- Replaced (dropped from the alert stream when on): the behaviour engine's own REVIEW/ALERT latch, the separate
  exit-without-paying rule, item-not-returned and left-after-concealment. The behaviour engine still DETECTS the
  sequences; the score decides.
- **Leaving view:** the verdict is decided when the tracker drops the person, not later, because the evidence clip's
  5 s pre-roll must still show them (found while wiring: deciding after the re-link window gave clips of an empty shop).
  The visit then stays open `relink_window_sec` (10 s) in case they return under a new ID.
- **Re-link (ReID):** a new ID that appears while someone with a history is missing is embedded once; if its
  appearance matches a missing person (cosine >= `relink_min_similarity` 0.80), it inherits the history and score
  (one alarm per level per visit still holds). People with a history are re-measured every `reid_refresh_sec` (3 s),
  **at most one person per frame**. The model loads on a background thread; clothing-colour histograms are used until
  it is ready or if `yolo11n-cls.pt` is missing (logged). Bug found by measurement: the detector's `device: auto` is
  not a torch device and the ReID load silently fell back to colour; now resolved to cuda/cpu and logged.

**Measured** (laptop CPU, real pose model, bus.jpg 640x480, 3 people, 2 zones, 180 frames per setting):
ReID embedding 33 ms p50 per person (4 people 105 ms; colour 1.2 ms). Behaviour + rules + score p50 3.4 ms vs 2.1 ms
without, p95 22.9 ms vs 3.0 ms (one ReID measurement), max 34 ms. Total per frame p50 82 vs 80 ms, p95 121 vs 108 ms.

**Verified** (`tests/test_person_score.py`, `tests/test_ledger.py`): normal purchase = OK, walk-out = REVIEW then ALARM
at the exit with the history as the reason, mixed case (buys one item, bags a second, leaves) = REVIEW only, each at
5, 9 and 15 fps; browsing never alerts; staff-area rule alarms at once and is in the history; leaving view without an
exit zone decides at tracker drop; history survives an ID change by appearance and not across different clothes; the
re-link window expires; the real ReID model ranks the same person above another (zidane.jpg). Updated tests that
expected per-rule alerts: the staff-area rule now arrives as a visit ALARM.

**Limits:** synthetic skeletons, not staged footage: false-alarm and miss rates with the score are NOT measured yet.
A re-link only happens while someone with a history is missing; two people in similar clothes can be swapped
(threshold 0.80, not calibrated on real footage). Single camera.

## 27. Zone Accuracy: Contact vs Presence Zones (2026-12-02, owner: "behaviour judgement gets unreliable with large zones")

Scoring and verdicts (§26) are unchanged; only how zone events are produced. Built step by step, each with tests.

**Step 1: two kinds of zone, never the whole person box** (`config.ZONE_KINDS`, `zone_kind()`, config `zone_tests:`).
- CONTACT zones (shelf, cash_drawer, controlled_cabinet): wrist keypoints only, at >= `contact_keypoint_min_conf`
  (0.35). PRESENCE zones (counter, staff_area, exit): the person's **foot point** only = midpoint of the ankles at
  >= `foot_keypoint_min_conf`, else the bottom-centre of the box (`interaction.foot_point`).
- Removed: `pharmacy.area_min_overlap` (40 % of the person box inside counter / staff area / exit) and the behaviour
  engine's "near a shelf" = 15 % box overlap. Old YAML files that still contain `area_min_overlap` load (ignored).
- **Found by test:** with a shelf zone drawn over the whole picture, a hand **hanging relaxed at the side** was
  "in the shelf": the torso exclusion box stopped at the hips. It now runs from the shoulders down to the knees
  (or 0.8 torso below the hips), so a hanging hand is never contact; a hand reaching out or up still is.
- "At a shelf" (presence, used by prolonged presence, loitering, crouching-at-shelf, zone highlight) = the foot point
  inside the shelf or on the floor in front of it (under its horizontal span, at or below its top edge), or a wrist in
  it. "Moved away from the shelf" after a concealment = the foot point moved more than half a body height from where
  the person stood at the concealment (was: box overlap gone).
- The score engine (§26) records zone entered / left for presence zones only, by foot point; contact zones arrive as
  their own events (shelf contact, drawer, rules).
- Tests: `tests/test_zone_tests.py` (zone kinds, whole-frame shelf + hands at sides = no contact, low-confidence wrist
  = no contact, foot point from ankles / box bottom, counter by foot point not box, history has presence zones only).

**Step 2: debounce.** Going INTO a contact zone needs the wrist inside for `zone_tests.contact_min_sec` (0.5 s; was
0.3 s for shelves, drawer and cabinet); coming out keeps the short `behavior.contact_debounce_sec` /
`pharmacy.wrist_debounce_sec` (0.3 s). Presence needs the foot point inside for `zone_tests.presence_min_sec` (1 s):
arriving at the counter (was 0.3 s), the exit (`pharmacy.exit_enter_sec` 0.5 s, removed) and the visit history's zone
entered / left (`score.zone_hold_sec` 0.5 s, removed). Not changed: the staff ROLE still uses the raw staff-area test
(a held one would make every staff member start as "outside" for 1 s and become a customer for life); the
customer-in-staff-area rule already needs 1 s. The handover and change steps stay wrist gestures over the counter: they
are about where hands meet, not whether someone is at the counter. Tests: 1 s reach = contact, 0.3 s flick = none (5,
9, 15 fps), configurable contact time, drawer flick vs held, exit 0.5 s = no exit / 1.5 s = exit.

**Step 3: pass-through filter** (`behavior.PharmacyBehaviorAnalyzer._update_motion / passing_through`). Foot-point
speed over the last 0.6 s in body heights per second (resolution and distance independent). While a person moves
faster than `zone_tests.pass_through_speed` (0.5; walking ~0.8-1.2, browsing < 0.3) and has not dwelled (slower than
that for `pass_through_dwell_sec`, 1 s) within the last `pass_through_dwell_sec`, a wrist in a shelf zone does not
start a contact. Someone who stood at the shelf and then moves off quickly with the hand still in it is NOT filtered
(grab and go). `pass_through_speed: 0` turns it off. Tests at 5/9/15 fps: walking past with an arm in a full-width
shelf = no contact; walking past a whole-frame shelf with hands down = no contact; slow browse = contact; stop then
reach = contact; dwell then fast move-off = contact; filter off = contact.

**Step 4: zone editor size warning and split** (`pharmaguard/zone_tools.py`). Both editors show each zone's share of
the picture and warn when a CONTACT zone covers more than `zone_tests.max_contact_zone_frac` (30 %): "too large to
judge hands reliably - split it or redraw it tighter" (presence zones may be large). The camera server returns
`warnings` and the limit with every zones GET/PUT. **Split** cuts a contact zone into 2-6 side-by-side sections that
follow its outline (polygon clipping, so a shelf seen at an angle stays inside its drawn shape), named <name>_1..n,
same type and settings; phone editor via a stateless `POST /api/zones/split` (the same tested Python code), dashboard
Zones tab via "Split selected zone". Zone limit per camera raised 12 -> 24 so shelves can be split. Checked in Chrome
on a throwaway server: a 45 % shelf is flagged, the counter is not and has no Split, Split 3 gives three 15 % sections
and clears the warning.

**Step 5: debug overlay** (`zone_tests.debug_overlay`, off by default). Switches: dashboard Live monitor checkbox
(webcam pipeline) and the Phone cameras tab's "Zone debug: ON/OFF" (camera server `POST /api/debug`, every phone
camera, new cameras inherit it; `/api/cameras` reports `debug_on`). Drawn on the server-annotated video (laptop view,
phone `/view` MJPEG, monitor page; not on the phone's own screen, which draws its boxes itself): the foot point as a
yellow cross labelled with its source (ankles / box), each wrist with its keypoint confidence, and each person's zone
events from the last 3 s with the point that triggered them ("Shelf_A <- R wrist", "Counter <- foot (ankles)",
"left Counter <- foot (box)"). Events carry it in a new `BehaviorEvent.trigger`; presence zones now also emit
`ZONE_ENTERED` / `ZONE_LEFT` (information only), and the visit history shows the trigger too
("shelf contact: Shelf_A [R wrist]", "zone entered: Door [foot (ankles)]"). Checked on a real photo (bus.jpg, real pose
model): the person standing in the counter strip is labelled "Counter <- foot (ankles)"; hands held at the chest
inside a shelf zone stay non-contact.

**Unchanged:** the per-person score, points, thresholds and verdicts (§26). **Limits:** all accuracy tests are on
scripted skeletons; the foot point falls back to the box bottom when ankles are hidden (behind a counter), so draw
presence zones where feet or the box bottom actually appear; the pass-through speed (0.5 body heights/s) and the
30 % zone-size warning are reasoned defaults, not yet calibrated on staged footage.

## 28. Zone Types in the Editor; Rules Read the Type (2026-12-02, owner request)

Scores, points and thresholds unchanged. Rules already read `zone_type` (never the name) since §25; this round makes
the type explicit everywhere and adds what was missing.

- **One type table** `config.ZONE_STYLES` (label, colour, kind, help): the video overlay (`annotator`), the browser
  smooth overlay (`fast_stream`, via the overlay payload's `type` / `label` / `color`), the phone zone editor and the
  monitor legend all read it (`GET /api/zone-types`); nothing else defines zone colours or labels. Live-view labels:
  `zone_label()` = type label + what is left of the name ("SHELF A", "CASHIER 1", "STAFF SIDE", "DRAWER", "EXIT").
  A shelf turns red with "HAND IN" while a hand is in it.
- **New type `ignore` (walkway)**: a person whose foot point is inside it raises no zone events at all (no hands, no
  presence, no role change - so staff crossing a walkway stay staff); a wrist inside it counts for no zone, pocket or bag.
- **Editor** (`/zones/{camera}`, rewritten): type first, then corners; every zone row edits name and type in place,
  "Move corners" shows draggable handles (corners move only after that, so a tap never moves one by accident), Split
  for contact zones, Delete. Live checks after every change via stateless `POST /api/zones/check`: oversized contact
  zones (§27) and **missing zones with what each gap breaks** (`zone_tools.layout_warnings`): no zones, no shelf, no exit
  ("the walk-out rule can't work without an exit zone"), cashier without staff side, staff side without cashier, no
  sale possible, drawer / controlled cabinet without a staff side (everyone is a customer, any hand alarms). The
  dashboard Zones tab shows the same warnings.
- **Old zone files** (no `zone_type`): the type is guessed from the name (`guess_zone_type`; unknown names stay
  shelves, which is what they were), in `ShelfZone` and the camera server's validation, so YAML and phone files both
  work. The editor lists guessed zones ("type guessed from the name - check it", Confirm type); saving writes the
  types. Found by test: "Cashier" contains "cash" and was guessed as a cash drawer; the drawer hint is now "cash_d".
- Fixed in passing: the editor showed the image's alt text over the empty picture (`display:inline-block` overrode
  `hidden`).
- Checked in Chrome on a throwaway server with a type-less zone file: guesses SHELF / EXIT / CASHIER, the guess banner,
  the "cashier without a staff side" warning, a dragged corner (4 % -> 8 %), save writes the types, monitor legend.
- Tests: `tests/test_zone_types.py` (31: table, labels, guesses, type-not-name, ignore zone x3, layout warnings, old file
  round trip, endpoints, overlay colour + payload, pages). Full suite 450 passed.

## 29. GenAI Reasoning Stage, Step 1: Alert Packets (2026-12-17, owner request, branch feat/genai-stage)

Research pivot: rules + visit score stay the fast first filter; a vision-language model (later steps) reasons over each REVIEW/ALARM. Step 1 only *reads* what detection/behaviour/scoring produce; no thresholds or scoring changed.

- **Packet** = `<data_dir>/packets/<alert_id>/` with `frames_4/`, `frames_8/` (evenly spaced from the clip window, 640 px wide JPEG) and `history.json` (person role, verdict level, total score, score breakdown by kind, events `{t_abs, t_rel, kind, zone, points, detail}`, alert reason, label). `t_abs` is pipeline time (video time for recorded video); `alert.epoch` is wall clock.
- **Raw frames by default** (`packets.frame_source: raw`), `annotated` selectable for the raw-vs-annotated experiment. The evidence ring buffer keeps the raw frame as JPEG bytes (~50 KB each, ~+4 MB for a 10 s window at 15 fps; encode cost on the real-time path is a few ms per kept frame, only when packets are on and source is raw).
- The ledger deletes a person's history at exit, before the alert is recorded, so `PersonScoreEngine.verdicts` (incident id -> `Verdict`) keeps the verdict as raised; the pipeline snapshots it plus the role in `_record_alerts`. `PersonEvent` gained an optional `zone` (observation only).
- `tools/build_packets.py` builds packets from any video + label file (theft/normal/unknown), including segments with no alert (negative packets). Segment packets use the person who raised an alert in the segment, else the person with most events in it; frames are sampled at 4 fps.
- `data/` (including `data/packets/`) is git-ignored: packets contain faces. No retention purge is applied to packets yet.

## 30. GenAI Stage, Step 2: VLM Verdict Module (2026-12-17, owner request)

`genai/vlm.py` reads a packet (§29) and returns one strict-JSON verdict. Offline only; the live pipeline never calls it.

- **Model**: `genai/vlm.yaml` (`model_id`, default `Qwen/Qwen2.5-VL-3B-Instruct`; swap to `Qwen/Qwen3-VL-2B-Instruct` there or with `--model`). Loaded once through `AutoModelForImageTextToText`, fp16 (T4 has no bf16), greedy decoding (temperature 0), `max_pixels` caps image tokens per frame.
- **Modes**: `vlm_only` = system D (frames only); `rules_vlm` = system B (frames + role + timeline `t_rel | kind | zone | points`, and frame times on the same clock); `rag` = system C, stub that raises until Steps 3-4. The rules system's own verdict level / total score is deliberately NOT put in the prompt.
- **Output** `{verdict: theft|suspicious|normal, confidence 0-1, explanation, key_frames (1-based)}`, validated strictly. One retry (original prompt + `user_retry.txt`, since temperature 0 would repeat the same reply); then verdict `parse_error` with the raw text. A crash in the model or a bad packet gives verdict `error` and the batch continues.
- **Prompts** live in `genai/prompts/<version>/*.txt`; a change means a new version folder. Each result row stores the prompt version and a hash of the exact text sent.
- **Results** (`results.jsonl`, one row per packet): packet_id, mode, frames, model_id, prompt_version, label, verdict, confidence, explanation, key_frames, raw_text, attempts, latency_ms (both attempts), input/output tokens, error. The batch skips rows done for the same packet/mode/frames/model/prompt (`error` rows are retried, `parse_error` rows are results).
- **Retention**: live packets under `<data_dir>/packets/` are purged after `recording.retention_days` like clips; `tools/build_packets.py` sets `packets.purge_old: false`, so experiment folders are never purged. `history.json` also carries `frame_count` and `short_segment` (fewer than 8 frames available).
- Not yet run on a GPU: only tested with a fake backend. The first Colab run is the first real test of `QwenBackend` and fp16 behaviour.

## 31. GenAI Stage, Step 3: Knowledge Base (2026-12-17, owner request)

`genai/rag.py` reads `rules.md` (committed; no draft fallback): one chunk per `## R..` rule; id, category, applies_to, zones, leans, sources kept as metadata; only title + rule text is embedded. The Sources list is a key -> reference map, never embedded, so `retrieve(query, k)` returns each rule with its full citations.
- **Embedding**: `sentence-transformers/all-MiniLM-L6-v2` (22M, Apache-2.0), downloaded on first use. **Index**: normalised vectors in `<rules>.index.npz` (git-ignored), rebuilt when the rules text or model changes; retrieval is a numpy dot product (21 rules).
- **Measured limit**: a query about a coat pocket ranks R19 (normal) and R16 (staff) above R01 (R01 is 5th). Small model, similar vocabulary across concealment/benign rules; step 4 should retrieve k>=5 and let the VLM weigh `leans`.
- **Zone vocabulary mismatch (not changed)**: `dispensary` replaced by staff_area (R10, R11, R13, R16, R20) and controlled_cabinet (R15); "any" replaced by an empty zones list (no filter). Packet events now carry `zone_type` next to `zone` (name). Remaining gap: rules.md writes `shelves`, the pipeline type is `shelf` (nothing filters on zones yet; align before step 4 uses them).
- R21 (judging principle) moved into `genai/prompts/v1/system.txt` (v1 edited in place: no real runs exist yet) and removed from rules.md. R22 (staff taking cash from cash_drawer) added as a draft, "no source yet".
- Every result row logs `rules_sha256` (hash of rules.md) and `embed_model`; both are part of the resume key.
- **Retrieval query (system C)**: `query_from_history()` builds a short plain-text summary ("A customer reached into the shelf, twice, then put a hand to a pocket ..."), not the raw timeline; points and verdict level are left out. Measured top-3 on 3 scripted histories: staff cabinet-to-bag -> R15, R16, R20 (good); shelf-pocket-exit -> R08, R11, R14 (R01/R02 missed); shelf-return-pay -> R11, R14, R17 (R18 missed). Weak for customer cases: step 4 should use k>=5 and/or add a verdict-neutral phrase set.

### 31b. Retrieval tuning and k=5 default (2026-12-17, owner approved)
- **Process**: tune set `tests/fixtures/retrieval_eval.yaml` (12), held-out set `retrieval_eval_holdout.yaml` (12, committed in `ea878ef` before any retrieval change, never tuned against; only its numbers count). MiniLM, title + rule text; BGE-small and category+leans embedding were no better on the tune set and are not used.
- **Changes**: role filter (`rag.role_ok`: applies_to == packet role or "any"; unknown role = no filter); `query_from_history()` states payment ("paid at the counter", "put a hand to a pocket after paying", "Nothing was hidden before paying"); phrases added to R01, R02, R18, R19, R20; R11 narrowed to staff sent away from the counter or controlled cabinet (zones staff_area, controlled_cabinet). Tune set label `c_susp_cabinet` changed R15 -> R11 (the filter made R15 unreachable for a customer).
- **Held-out recall@3 / @5**: baseline 0.54 / 0.67; + role filter 0.58 / 0.67; + wording + query 0.58 / 0.88. R18/R19 on the 3 held-out normal customer cases: top-3 0/3, top-5 3/3.
- **Decision**: `rag.DEFAULT_K = 5` for step 4; the VLM weighs each rule's `leans`. Top-3 is not enough for the normal rules. 12 cases means one hit is 4-8 points: indicative, not significant.
- Result tables: `genai/eval/*.md`.

## 32. GenAI Stage: First Evaluation, Frames-Only Packets, Prompt v2 (2026-12-28, owner request)

- **Data**: no staged footage available, so UCF-Crime Shoplifting test videos with the official temporal annotations. These views have no PharmaGuard zones, so `tools/clip_to_packet.py` builds packets straight from a time window (frames only, empty event history, same layout via `packets.write_packet`). Only system D is a real test on them.
- **Negatives**: same video, 20 s ending 5 s before the annotated act (after it if no room): same shop and camera, harder than unrelated normal videos.
- **Prompt v2**: adds `theft_score` (AUC), removes v1's "prefer suspicious when unclear", requires a concealment cue for "suspicious", adds role and base-rate lines. v1 is unchanged. `theft_score` is read from `raw_text`; not a result column yet.
- **Result**: near chance for both prompts (docs/GENAI_EVAL_2026-12-28.md). Kept v1 as the system D baseline and v2 as an ablation.
- **Colab**: HF_HOME on the Drive mount produced a corrupt safetensors file; model cache stays on local disk.

## 33. GenAI Stage, Step 4: System C Prompt; B and C on Internet Footage (2026-12-29, owner request)

- **System C**: `rag` mode = the rules_vlm prompt plus the top-5 retrieved rules as `- Rxx Title (usually leans: ...): rule`, framed as hints, never verdicts. Retrieval query = `query_from_history`; role filter as §31. Retrieved ids are logged per row so retrieval and verdicts can be analysed together.
- **Footage without drawn zones**: `configs/ucf_fullframe.yaml` makes the whole picture one shelf zone, so the real pipeline (pose, tracker, ledger) can produce events on UCF-Crime clips. Every reach away from the body becomes a shelf contact, so shelf events are noisier than with a real outline; pocket/bag events still need visible hips/wrists. Results with it are a proxy for B and C, not the deployed setup, and are labelled so.
- **Fair comparison**: D, B, C and a rules-only row are scored on the same packets (`packets_b`, frames from the pipeline), not on the earlier frames-only packets.

