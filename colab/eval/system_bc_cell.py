# SYSTEMS B + C CELL. Run after G-1, G-2 (BRANCH = "feat/genai-eval"), G-3, on a T4.
# Needs the eval set from eval_set_cell.py (MyDrive/PharmaGuard/eval_clips.json + clips/).
# 1. Cuts each video to just around its windows (faster), runs the real PharmaGuard pipeline on it
#    (YOLOv8-pose + tracker + rules) with configs/ucf_fullframe.yaml (whole picture = one shelf zone: a PROXY),
#    and builds packets WITH rule events via tools/build_packets.py -> MyDrive/PharmaGuard/packets_b/.
# 2. Runs systems D (vlm_only), B (rules_vlm) and C (rag) on exactly these packets, prompt v1, 8 frames.
# Pipeline part: roughly 1-2 minutes per video. VLM part: about 15 minutes. Resumable.
import json, os, shutil, subprocess, sys
os.environ["HF_HOME"] = "/content/hf_cache"
CLIPS_DIR, PB, WORK = f"{DRIVE}/clips", f"{DRIVE}/packets_b", "/content/bp"
assert os.path.isfile(f"{REPO}/configs/ucf_fullframe.yaml"), "set BRANCH = 'feat/genai-eval' in G-2 and rerun G-2"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.215", "scipy"]
               + (["-c", "/content/keep_torch.txt"] if os.path.isfile("/content/keep_torch.txt") else []), check=True)   # keep Colab torch
os.makedirs(PB, exist_ok=True); os.makedirs(f"{WORK}/trim", exist_ok=True)

by_video = {}
for c in json.load(open(f"{DRIVE}/eval_clips.json")):
    by_video.setdefault(c["file"], []).append(c)

for v, segs in by_video.items():
    stem = os.path.splitext(v)[0]
    a = max(0.0, min(s["start"] for s in segs) - 3.0)          # 3 s lead-in so the tracker has the person
    b = max(s["end"] for s in segs) + 1.0
    local = [{"start": round(s["start"] - a, 2), "end": round(s["end"] - a, 2), "label": s["label"]} for s in segs]
    tstem = f"{stem}_from{a:g}"
    pids = [f"{tstem}_{s['start']:g}-{s['end']:g}" for s in local]
    if all(os.path.isfile(f"{PB}/{p}/history.json") for p in pids):
        continue
    trimmed = f"{WORK}/trim/{tstem}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{a}", "-i", f"{CLIPS_DIR}/{v}", "-t", f"{b - a}",
                    "-c:v", "libx264", "-preset", "veryfast", "-an", trimmed], check=True)
    json.dump({"segments": local}, open(f"{WORK}/{tstem}.json", "w"))
    r = subprocess.run([sys.executable, "tools/build_packets.py", trimmed, "--labels", f"{WORK}/{tstem}.json",
                        "--out", f"{WORK}/{tstem}", "--config", "configs/ucf_fullframe.yaml", "--fps", "5"],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode:
        print("FAILED", v, r.stderr[-2000:]); continue
    for p in pids:
        src = f"{WORK}/{tstem}/packets/{p}"
        if os.path.isdir(src):
            shutil.copytree(src, f"{PB}/{p}", dirs_exist_ok=True)
            h = json.load(open(f"{src}/history.json"))
            kinds = {}
            for e in h["events"]:
                kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
            print(f"{p}: label={h['label']} level={h['verdict_level']} score={h['total_score']} events={kinds}")
        else:
            print("missing segment packet", p)

def run(mode):
    out = f"{RESULTS_DIR}/bc_{mode}_8f.jsonl"
    cmd = [sys.executable, "-m", "genai.vlm", "--packets", PB, "--mode", mode, "--frames", "8", "--out", out]
    print(">>>", " ".join(cmd))
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in p.stdout:
        if "verdict=" in line or "done" in line or "rror" in line:
            print(line, end="")
    p.wait()

for mode in ("vlm_only", "rules_vlm", "rag"):
    run(mode)
