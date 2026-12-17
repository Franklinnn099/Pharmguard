"""
Build GenAI packets from a recorded video + labels, for experiments (docs: TECHNICAL_DECISIONS §29).

    python tools/build_packets.py clip.mp4 --labels labels.json --out packets_out --config configs/demo_shelf.yaml
    python tools/build_packets.py normal_day.mp4 --label normal --out packets_out     # whole video = one segment

labels.json: {"segments": [{"start": 12.0, "end": 31.5, "label": "theft"}, {"start": 40, "end": 60, "label": "normal"}]}
(a bare list works too; label is theft / normal / unknown; times are video seconds).

Two kinds of packet land in <out>/packets/ (same layout as live packets, see pharmaguard/packets.py):
  * one per REVIEW/ALARM the pipeline raises on the video (folder = alert id); label = the segment containing the alert
    time, else "unknown";
  * one per labelled segment, alert or not (folder = <video>_<start>-<end>), so normal footage gives negative packets.
    Focus person = the person who raised an alert in the segment, else the person with most events in it.
Runs on video time, like tools/track_video.py. <out> also receives the event DB and clips; keep it out of git (faces).
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from pharmaguard.config import PharmaGuardConfig  # noqa: E402
from pharmaguard.packets import LABELS, build_history, write_packet  # noqa: E402
from pharmaguard.pipeline import PharmaGuardPipeline  # noqa: E402

SAMPLE_GAP_SEC = 0.25    # segment frames are sampled at 4 fps and kept as JPEG: bounds memory on long segments


def load_segments(path: Optional[str], label: Optional[str], duration: float) -> List[Dict[str, Any]]:
    if path:
        data = json.load(open(path, encoding="utf-8"))
        segs = data["segments"] if isinstance(data, dict) else data
    else:
        segs = [{"start": 0.0, "end": duration, "label": label or "unknown"}]
    for s in segs:
        s["start"], s["end"] = float(s["start"]), float(s["end"])
        if s.get("label", "unknown") not in LABELS or s["end"] <= s["start"]:
            sys.exit(f"Bad segment {s}: label must be one of {LABELS} and end > start")
        s.setdefault("label", "unknown")
        s.update(jpgs=[], last=-1e9, seen={}, alerts=[])
    return segs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", required=True, help="Output directory (packets/ inside; also event DB and clips)")
    ap.add_argument("--labels", default=None, help="labels.json (segments)")
    ap.add_argument("--label", choices=LABELS, default=None, help="Label the whole video when there is no labels file")
    ap.add_argument("--config", default=None, help="YAML config (zones, thresholds, packets.frame_source)")
    ap.add_argument("--frame-source", choices=("raw", "annotated"), default=None, help="Override packets.frame_source")
    ap.add_argument("--fps", type=float, default=None, help="Process at this rate by skipping frames")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {args.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / src_fps
    segs = load_segments(args.labels, args.label, duration)
    stem = os.path.splitext(os.path.basename(args.video))[0]

    config = PharmaGuardConfig.load_from_yaml(args.config) if args.config else PharmaGuardConfig()
    config.alert.alert_log_file = None
    config.recording.enabled = config.packets.enabled = True
    config.recording.data_dir = args.out
    config.recording.camera_id = f"video:{stem}"
    if args.frame_source:
        config.packets.frame_source = args.frame_source
    config.packets.purge_old = False     # experiment folders are never purged
    cfg = config.packets
    pipe = PharmaGuardPipeline(config)

    def label_at(ts: float) -> str:
        return next((s["label"] for s in segs if s["start"] <= ts <= s["end"]), "unknown")

    pipe.packets.source, pipe.packets.label_for = f"video:{os.path.basename(args.video)}", label_at

    idx, next_t = -1, 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / src_fps
        if args.fps and t + 1e-9 < next_t:
            continue
        next_t = t + (1.0 / args.fps if args.fps else 0.0)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = pipe.process_frame(rgb, timestamp=t)
        # Same frames as live packets: raw = what the pipeline processed (downscaled), annotated = the overlay frame.
        shown = pipe.last_raw_frame if cfg.frame_source == "raw" else out.annotated_frame_rgb
        for s in (s for s in segs if s["start"] <= t <= s["end"]):
            if t - s["last"] >= SAMPLE_GAP_SEC:
                s["last"] = t
                s["jpgs"].append((t, cv2.imencode(".jpg", cv2.cvtColor(shown, cv2.COLOR_RGB2BGR),
                                                   [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])[1].tobytes()))
            for tid in pipe.tracker.tracked_registry:       # the ledger forgets people at exit: remember as we go
                hist = pipe.person_score.ledger.history(tid) if pipe.person_score else []
                role = pipe.pharmacy.role(tid)
                if hist or role:
                    old = s["seen"].get(tid, ([], ""))
                    s["seen"][tid] = (hist if len(hist) >= len(old[0]) else old[0], role or old[1])
            s["alerts"] += out.metadata.get("new_alerts", [])
    cap.release()
    pipe.close()                                           # flushes the alert packets

    for s in segs:
        write_segment(pipe, cfg, s, stem, args.out, os.path.basename(args.video))
    print(f"Packets in {os.path.abspath(os.path.join(args.out, 'packets'))}")


def write_segment(pipe, cfg, s: Dict[str, Any], stem: str, out_dir: str, video: str) -> None:
    lo, hi = s["start"], s["end"]
    verdicts = {v.track_id: v for v in (pipe.person_score.verdicts.values() if pipe.person_score else [])}
    alerts = sorted(s["alerts"], key=lambda a: a.severity != "ALERT")          # ALERT first
    tid = alerts[0].tracker_id if alerts else max(
        s["seen"], key=lambda k: sum(lo <= e.t <= hi for e in s["seen"][k][0]), default=None)
    hist, role = s["seen"].get(tid, ([], ""))
    v = verdicts.get(tid)
    if v is not None and len(v.history) > len(hist):
        hist = v.history
    hist = [e for e in hist if lo <= e.t <= hi]
    level = {"ALERT": "ALARM", "WARNING": "REVIEW"}.get(alerts[0].severity) if alerts else None
    h = build_history(packet_id=f"{stem}_{lo:g}-{hi:g}", source=f"video:{video}", label=s["label"],
                      frame_source=cfg.frame_source, role=role, tracker_id=tid or 0, verdict_level=level,
                      total_score=(v.score if v is not None and alerts else sum(e.points for e in hist)),
                      history=hist, alert=alerts[0].to_dict() if alerts else None,
                      zone_types={z.name: z.zone_type for z in pipe.config.zones})
    h["segment"] = {"start": lo, "end": hi}
    frames = [(t, cv2.cvtColor(cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
              for t, j in s["jpgs"]]
    write_packet(os.path.join(out_dir, "packets", h["packet_id"]), frames, h, cfg)


if __name__ == "__main__":
    main()
