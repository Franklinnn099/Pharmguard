# EXPERIMENTS SCORE CELL. Scores every eval_*.jsonl and exp_*.jsonl in results/ side by side (same 34 windows).
import glob, json, os, re, statistics

def score_of(r):
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", (r.get("raw_text") or "").strip())
    a, b = t.find("{"), t.rfind("}")
    try:
        s = json.loads(t[a:b + 1]).get("theft_score")
        if isinstance(s, (int, float)) and not isinstance(s, bool) and 0 <= s <= 1:
            return float(s)
    except Exception:
        pass
    c = r["confidence"] or 0.5
    return {"theft": 0.5 + c / 2, "suspicious": 0.5, "normal": 0.5 - c / 2}[r["verdict"]]

def auc(pos, neg):
    return round(sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)), 3) if pos and neg else None

print(f"{'run':44s} valid  AUC   strictR strictP lenR  lenP  normals_cleared  median_s")
for p in sorted(glob.glob(f"{RESULTS_DIR}/eval_*.jsonl") + glob.glob(f"{RESULTS_DIR}/exp_*.jsonl")):
    rows = [json.loads(l) for l in open(p)]
    ok = [r for r in rows if r["verdict"] in ("theft", "suspicious", "normal") and r["label"] in ("theft", "normal")]
    if not ok:
        print(os.path.basename(p), "no valid rows; first error:", rows[0].get("error") if rows else None); continue
    T = [r for r in ok if r["label"] == "theft"]; N = [r for r in ok if r["label"] == "normal"]
    def rp(flag):
        tp = sum(flag(r) for r in T); fp = sum(flag(r) for r in N)
        return tp / len(T) if T else 0, tp / (tp + fp) if tp + fp else 0
    sr, sp = rp(lambda r: r["verdict"] == "theft"); lr, lp = rp(lambda r: r["verdict"] != "normal")
    print(f"{os.path.basename(p)[:44]:44s} {len(ok):2d}/{len(rows):2d} {auc([score_of(r) for r in T], [score_of(r) for r in N])!s:5s} "
          f"{sr:.2f}    {sp:.2f}    {lr:.2f}  {lp:.2f}  {sum(r['verdict'] == 'normal' for r in N)}/{len(N)}"
          f"             {statistics.median(r['latency_ms'] for r in ok) / 1000:.1f}")
print("AUC uses theft_score where the reply has one (v2), else a proxy from verdict + confidence.")
