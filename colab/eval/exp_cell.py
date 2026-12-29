# EXPERIMENTS CELL. Run after G-1, G-2, G-3 (T4). Uses the 34-window set already in Drive (eval_clips.json, clips/).
# Two quick experiments on frames-only (system D), prompt v1:
#   A. DENSE: same windows cut to their middle 6 s, so 8 frames are ~0.8 s apart instead of ~2.5 s. Model Qwen2.5-VL-3B.
#   B. NEWER MODEL: original 20 s windows with Qwen3-VL-4B-Instruct (fp16, about 9 GB, fits a T4).
# About 15-20 minutes plus the 4B download. Resumable: rerun and finished packets are skipped.
import json, os, subprocess, sys
os.environ["HF_HOME"] = "/content/hf_cache"
CLIPS_DIR, EVAL_PACKETS, DENSE = f"{DRIVE}/clips", f"{DRIVE}/packets_eval", f"{DRIVE}/packets_dense"
CLIP_TOOL = f"{REPO}/tools/clip_to_packet.py" if os.path.isfile(f"{REPO}/tools/clip_to_packet.py") else f"{DRIVE}/tools/clip_to_packet.py"

# A. dense packets: middle 6 s of each window
clips = json.load(open(f"{DRIVE}/eval_clips.json"))
dense = []
for c in clips:
    mid = (c["start"] + c["end"]) / 2
    dense.append({"file": c["file"], "start": round(max(0.0, mid - 3), 2), "end": round(mid + 3, 2), "label": c["label"]})
json.dump(dense, open("/content/dense_clips.json", "w"))
os.makedirs(DENSE, exist_ok=True)
r = subprocess.run([sys.executable, CLIP_TOOL, "--clips", "/content/dense_clips.json", "--video-dir", CLIPS_DIR, "--out", DENSE],
                   cwd=REPO, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])

def run(packets, out, model=None):
    cmd = [sys.executable, "-m", "genai.vlm", "--packets", packets, "--mode", "vlm_only", "--frames", "8", "--out", out]
    if model:
        cmd += ["--model", model]
    print(">>>", " ".join(cmd))
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in p.stdout:
        if "verdict=" in line or "done" in line or "rror" in line:
            print(line, end="")
    p.wait()

run(DENSE, f"{RESULTS_DIR}/exp_dense6s_vlm_only_8f.jsonl")
run(EVAL_PACKETS, f"{RESULTS_DIR}/exp_qwen3vl4b_vlm_only_8f.jsonl", "Qwen/Qwen3-VL-4B-Instruct")
