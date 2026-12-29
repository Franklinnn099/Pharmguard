# SYSTEMS B + C SCORE CELL. Same packets (packets_b) for every row, so the rows compare fairly:
#   rules only (the pipeline's own verdict and score, no VLM), D vlm_only, B rules_vlm, C rag.
import json, os, re, statistics
PB = f"{DRIVE}/packets_b"

def auc(pos, neg):
    return round(sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)), 3) if pos and neg else None

def line(name, T, N, score, strict, lenient, extra=""):
    def rp(flag):
        tp = sum(flag(x) for x in T); fp = sum(flag(x) for x in N)
        return tp / len(T) if T else 0, tp / (tp + fp) if tp + fp else 0
    sr, sp = rp(strict); lr, lp = rp(lenient)
    print(f"{name:22s} {len(T):2d}/{len(N):2d}  AUC {auc([score(x) for x in T], [score(x) for x in N])!s:5s}  "
          f"strict R {sr:.2f} P {sp:.2f}   lenient R {lr:.2f} P {lp:.2f}   normals cleared {sum(not lenient(x) for x in N)}/{len(N)} {extra}")

H = {d: json.load(open(f"{PB}/{d}/history.json")) for d in sorted(os.listdir(PB)) if os.path.isfile(f"{PB}/{d}/history.json")}
T = [h for h in H.values() if h["label"] == "theft"]; N = [h for h in H.values() if h["label"] == "normal"]
with_events = sum(bool(h["events"]) for h in H.values())
print(f"{len(H)} packets ({len(T)} theft, {len(N)} normal), {with_events} with at least one rule event\n")
print("run                    T/N")
line("rules only", T, N, lambda h: h["total_score"], lambda h: h["verdict_level"] == "ALARM",
     lambda h: h["verdict_level"] in ("REVIEW", "ALARM"))

def proxy(r):
    c = r["confidence"] or 0.5
    return {"theft": 0.5 + c / 2, "suspicious": 0.5, "normal": 0.5 - c / 2}[r["verdict"]]

for mode, name in (("vlm_only", "D vlm_only"), ("rules_vlm", "B rules_vlm"), ("rag", "C rag")):
    p = f"{RESULTS_DIR}/bc_{mode}_8f.jsonl"
    if not os.path.exists(p):
        print(name, "not run yet"); continue
    rows = [json.loads(l) for l in open(p)]
    ok = [r for r in rows if r["verdict"] in ("theft", "suspicious", "normal") and r["label"] in ("theft", "normal")]
    line(name, [r for r in ok if r["label"] == "theft"], [r for r in ok if r["label"] == "normal"], proxy,
         lambda r: r["verdict"] == "theft", lambda r: r["verdict"] != "normal",
         f"| valid {len(ok)}/{len(rows)}, median {statistics.median(r['latency_ms'] for r in ok) / 1000:.1f} s" if ok else "")
print("\nrules only: strict = ALARM, lenient = REVIEW or ALARM, AUC from total_score. VLM rows: AUC is the verdict+confidence proxy.")
