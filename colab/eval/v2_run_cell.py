# V2 PROMPT RUN CELL. Run after G-1, G-2, G-3 (eval packets in MyDrive/PharmaGuard/packets_eval).
# Uses genai/prompts/v2 (committed). Runs vlm_only at 8 and 4 frames. About 7-10 minutes on a T4.
import os, subprocess, sys
os.environ["HF_HOME"] = "/content/hf_cache"
EVAL_PACKETS = f"{DRIVE}/packets_eval"
for n in (8, 4):
    out = f"{RESULTS_DIR}/eval_vlm_only_v2_{n}f.jsonl"
    cmd = [sys.executable, "-m", "genai.vlm", "--packets", EVAL_PACKETS, "--mode", "vlm_only", "--frames", str(n),
           "--prompt-version", "v2", "--out", out]
    print(">>>", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
    for line in proc.stdout:
        if "verdict=" in line or "done" in line or "rror" in line:
            print(line, end="")
    proc.wait()
