# GET CLIPS + MAKE PACKETS CELL. Paste as a new Colab cell after G-2 and run it before G-3.
# Pulls 2 Shoplifting videos + 1 Normal video of UCF-Crime from a Hugging Face mirror (jinmang2/ucf_crime),
# reading only the files it needs out of the big zips (no full download), saves them to MyDrive/PharmaGuard/clips/,
# then turns them into packets. Uses tools/clip_to_packet.py from the repo.
import json, os, shutil, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "remotezip"], check=True)
from remotezip import RemoteZip

BASE = "https://huggingface.co/datasets/jinmang2/ucf_crime/resolve/main"
CLIPS_DIR = f"{DRIVE}/clips"
os.makedirs(CLIPS_DIR, exist_ok=True)

def grab(zip_names, word, n):
    got = []
    for zn in zip_names:
        try:
            with RemoteZip(f"{BASE}/{zn}") as z:
                names = sorted(i.filename for i in z.infolist() if word in i.filename and i.filename.endswith(".mp4"))
                print(f"{zn}: {len(names)} '{word}' videos")
                for name in names[:n - len(got)]:
                    z.extract(name, "/content/ucf")
                    dst = f"{CLIPS_DIR}/{os.path.basename(name)}"
                    shutil.copy(f"/content/ucf/{name}", dst)
                    got.append(os.path.basename(name))
                    print("  saved", dst, round(os.path.getsize(dst) / 1e6, 1), "MB")
        except Exception as e:
            print(f"{zn}: could not read ({type(e).__name__}: {e})")
        if len(got) >= n:
            break
    return got

theft = grab([f"Anomaly-Videos-Part-{i}.zip" for i in (4, 3, 2, 1)], "Shoplifting", 2)
normal = grab(["test.zip", "Testing_Normal_Videos.zip"], "Normal", 1)

# Whole video per packet: fine for a smoke test. For real runs set start/end (seconds) around the act.
CLIPS = [{"file": f, "label": "theft"} for f in theft] + [{"file": f, "label": "normal"} for f in normal]
print("CLIPS:", CLIPS)
json.dump(CLIPS, open("/content/clips.json", "w"))
os.makedirs(PACKETS, exist_ok=True)
assert os.path.isfile(f"{REPO}/tools/clip_to_packet.py"), "tools/clip_to_packet.py missing: run G-2 on branch feat/genai-eval"
r = subprocess.run([sys.executable, f"{REPO}/tools/clip_to_packet.py", "--clips", "/content/clips.json",
                    "--video-dir", CLIPS_DIR, "--out", PACKETS], cwd=REPO, capture_output=True, text=True)
print(r.stdout, r.stderr)
print("packets now:", sorted(d for d in os.listdir(PACKETS) if os.path.isfile(f"{PACKETS}/{d}/history.json")))
