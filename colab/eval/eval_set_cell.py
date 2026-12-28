# EVAL SET CELL. Run after G-1 and G-2 .
# 1. Downloads UCF-Crime's official theft-time annotations (test videos only).
# 2. Pulls up to N_VIDEOS annotated Shoplifting videos from the Hugging Face mirror (only the files needed).
# 3. Cuts two windows per video: THEFT (the annotated act) and NORMAL (same shop, same camera, before the act,
#    or after it if there is no room before). Same-shop normals are harder and fairer than random normal videos.
# 4. Turns the windows into packets in MyDrive/PharmaGuard/packets_eval/ (separate from the smoke test).
import io, json, os, shutil, subprocess, sys, urllib.request, zipfile
import cv2
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "remotezip"], check=True)
from remotezip import RemoteZip

N_VIDEOS = 20        # annotated Shoplifting test videos to use (UCF-Crime has about 20-25)
WIN = 20.0           # window length in seconds
GAP = 5.0            # keep the normal window this far from the theft
CLIPS_DIR = f"{DRIVE}/clips"
EVAL_PACKETS = f"{DRIVE}/packets_eval"
ANN_URL = "https://www.crcv.ucf.edu/projects/real-world/Temporal_Anomaly_Annotation_For_Testing_Videos.zip"
HF = "https://huggingface.co/datasets/jinmang2/ucf_crime/resolve/main/Anomaly-Videos-Part-4.zip"
os.makedirs(CLIPS_DIR, exist_ok=True); os.makedirs(EVAL_PACKETS, exist_ok=True)
assert os.path.isfile(f"{REPO}/tools/clip_to_packet.py"), "tools/clip_to_packet.py missing: run G-2 on branch feat/genai-eval"

# 1. annotations: "<video>.mp4 <Class> <start1> <end1> <start2> <end2>" in frame numbers, -1 = none
ann = {}
with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ANN_URL).read())) as z:
    for name in z.namelist():
        if not name.lower().endswith(".txt"):
            continue
        for line in z.read(name).decode("utf-8", "ignore").splitlines():
            p = line.split()
            if len(p) >= 4 and p[0].startswith("Shoplifting"):
                fr = [int(x) for x in p[2:6]] + [-1] * (6 - len(p))
                ann[p[0]] = [(a, b) for a, b in zip(fr[0::2], fr[1::2]) if a >= 0 and b > a]
print(len(ann), "annotated Shoplifting videos:", sorted(ann)[:30])

# 2. videos
want = sorted(ann)[:N_VIDEOS]
missing = [v for v in want if not os.path.isfile(f"{CLIPS_DIR}/{v}")]
if missing:
    with RemoteZip(HF) as z:
        by_base = {os.path.basename(i.filename): i.filename for i in z.infolist()}
        for v in missing:
            if v not in by_base:
                print("not in zip:", v); continue
            z.extract(by_base[v], "/content/ucf")
            shutil.copy(f"/content/ucf/{by_base[v]}", f"{CLIPS_DIR}/{v}")
            print("saved", v)

# 3. windows
clips = []
for v in want:
    path = f"{CLIPS_DIR}/{v}"
    if not os.path.isfile(path):
        continue
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    cap.release()
    spans = [(a / fps, b / fps) for a, b in ann[v]]
    s, e = spans[0]
    if e - s >= WIN:
        ts, te = s, s + WIN
    else:
        mid = (s + e) / 2
        ts = max(0.0, mid - WIN / 2); te = min(dur, ts + WIN)
    clips.append({"file": v, "start": round(ts, 2), "end": round(te, 2), "label": "theft"})
    first, last = min(a for a, _ in spans), max(b for _, b in spans)
    if first - GAP >= WIN:
        clips.append({"file": v, "start": round(first - GAP - WIN, 2), "end": round(first - GAP, 2), "label": "normal"})
    elif dur - (last + GAP) >= WIN:
        clips.append({"file": v, "start": round(last + GAP, 2), "end": round(last + GAP + WIN, 2), "label": "normal"})
    else:
        print("no room for a normal window in", v)
json.dump(clips, open("/content/eval_clips.json", "w"), indent=1)
json.dump(clips, open(f"{DRIVE}/eval_clips.json", "w"), indent=1)      # kept in Drive as the record of the set
print(sum(c["label"] == "theft" for c in clips), "theft windows,", sum(c["label"] == "normal" for c in clips), "normal windows")

# 4. packets
r = subprocess.run([sys.executable, f"{REPO}/tools/clip_to_packet.py", "--clips", "/content/eval_clips.json",
                    "--video-dir", CLIPS_DIR, "--out", EVAL_PACKETS], cwd=REPO, capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])
print("eval packets:", len([d for d in os.listdir(EVAL_PACKETS) if os.path.isfile(f"{EVAL_PACKETS}/{d}/history.json")]))
