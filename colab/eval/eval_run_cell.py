# EVAL RUN CELL. Run after G-3 and the eval set cell. Runs vlm_only on every eval packet at 4 and 8 frames.
# About 11 s per packet at 8 frames on a T4; 40 packets x 2 settings is roughly 15-20 minutes. Resumable.
import os, subprocess, sys
os.environ["HF_HOME"] = "/content/hf_cache"   # local disk; the Drive copy corrupted on the first try
EVAL_PACKETS = f"{DRIVE}/packets_eval"
for n in (8, 4):
    out = f"{RESULTS_DIR}/eval_vlm_only_{n}f.jsonl"
    cmd = [sys.executable, "-m", "genai.vlm", "--packets", EVAL_PACKETS, "--mode", "vlm_only", "--frames", str(n), "--out", out]
    print(">>>", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in proc.stdout:
        if "verdict=" in line or "done" in line or "Error" in line or "error" in line:
            print(line, end="")
    proc.wait()
