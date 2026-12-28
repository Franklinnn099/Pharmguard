"""
Make GenAI packets straight from downloaded clips (no detection pipeline, no zones).
For internet clips (e.g. UCF-Crime) whose camera view has no PharmaGuard zones.
Packets get frames only: history.json has no events, so only vlm_only (system D) is a real test.
rules_vlm still runs but sees "(no events recorded)".

Usage (from the repo root, so `pharmaguard` imports):
    python clip_to_packet.py --clips clips.json --video-dir /path/to/videos --out /path/to/packets

clips.json: [{"file": "Shoplifting001_x264.mp4", "start": 10, "end": 40, "label": "theft"}, ...]
start/end in seconds (optional: whole video if left out). label: theft | normal | unknown.
"""
import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.getcwd())
from pharmaguard.config import PacketConfig  # noqa: E402
from pharmaguard.packets import LABELS, build_history, write_packet  # noqa: E402

SAMPLE_GAP_SEC = 0.25   # 4 fps, same as tools/build_packets.py


def read_frames(path, start, end):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, last, idx = [], -1e9, -1
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / fps
        if t < start:
            continue
        if end is not None and t > end:
            break
        if t - last >= SAMPLE_GAP_SEC:
            last = t
            frames.append((t, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = PacketConfig()
    for c in json.load(open(args.clips, encoding="utf-8")):
        label = c.get("label", "unknown")
        if label not in LABELS:
            sys.exit(f"Bad label {label!r} in {c}: use one of {LABELS}")
        start, end = float(c.get("start", 0)), (float(c["end"]) if c.get("end") is not None else None)
        frames = read_frames(os.path.join(args.video_dir, c["file"]), start, end)
        if not frames:
            print(f"SKIP {c['file']}: no frames in {start}-{end}")
            continue
        stem = os.path.splitext(c["file"])[0]
        pid = f"{stem}_{start:g}-{frames[-1][0]:.0f}"
        h = build_history(packet_id=pid, source=f"video:{c['file']}", label=label, frame_source="raw", role="",
                          tracker_id=0, verdict_level=None, total_score=0.0, history=[], alert=None)
        h["segment"] = {"start": start, "end": round(frames[-1][0], 3)}
        write_packet(os.path.join(args.out, pid), frames, h, cfg)
        print(f"OK {pid}: label={label}, {len(frames)} frames sampled")


if __name__ == "__main__":
    main()
