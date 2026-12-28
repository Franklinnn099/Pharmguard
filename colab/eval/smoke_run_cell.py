# SMOKE TEST CELL. Paste as a new Colab cell after G-3 and run it INSTEAD of G-4. Then run G-5.
# Runs 3 packets only, writes to a separate smoke_*.jsonl so real results stay clean.
LIMIT = 3
# Model cache on Colab local disk (a Drive cache gave a corrupt file: "header too large").
os.environ["HF_HOME"] = "/content/hf_cache"
FP32_FALLBACK = False   # set True only if replies come back as "!!!!", empty or nonsense (fp16 bug on T4)

extra = []
if FP32_FALLBACK:
    # Qwen2.5-VL-3B in fp32 does not fit a T4 (about 15 GB), so the fallback is the 2B model in fp32 (about 9 GB).
    with open("/content/vlm_fp32.yaml", "w") as f:
        f.write("model_id: Qwen/Qwen3-VL-2B-Instruct\ndtype: float32\nmax_new_tokens: 256\n"
                "max_pixels: 307200\nprompt_version: v1\n")
    extra = ["--config", "/content/vlm_fp32.yaml"]

OUT = f"{RESULTS_DIR}/smoke_{MODE}_{FRAMES}f.jsonl"
cmd = [sys.executable, "-m", "genai.vlm", "--packets", PACKETS, "--mode", MODE, "--frames", str(FRAMES),
       "--out", OUT, "--limit", str(LIMIT)] + extra
if MODEL and not FP32_FALLBACK:
    cmd += ["--model", MODEL]
print(" ".join(cmd))
# Stream the run's output into the cell (plain subprocess.run shows nothing in Colab).
proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=os.environ.copy())
for line in proc.stdout:
    print(line, end="")
proc.wait()
