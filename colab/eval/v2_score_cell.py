# V2 SCORE CELL. Compares prompt v1 and v2 on the same 34 eval packets: verdict metrics + AUC.
# v2 AUC uses the model's own theft_score. v1 has no score, so its AUC uses a proxy from verdict + confidence
# (theft: 0.5 + conf/2, suspicious: 0.5, normal: 0.5 - conf/2); report it as a proxy.
import json, os, re, statistics

def theft_score(r):
    t = (r.get("raw_text") or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    a, b = t.find("{"), t.rfind("}")
    try:
        s = json.loads(t[a:b + 1]).get("theft_score")
        return float(s) if isinstance(s, (int, float)) and not isinstance(s, bool) and 0 <= s <= 1 else None
    except Exception:
        return None

def proxy(r):
    c = r["confidence"] or 0.5
    return {"theft": 0.5 + c / 2, "suspicious": 0.5, "normal": 0.5 - c / 2}[r["verdict"]]

def auc(pos, neg):   # probability a random theft window scores higher than a random normal one (ties = 0.5)
    if not pos or not neg:
        return None
    return round(sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg)), 3)

def metrics(ok, flag):
    tp = sum(r["label"] == "theft" and flag(r) for r in ok); fn = sum(r["label"] == "theft" and not flag(r) for r in ok)
    fp = sum(r["label"] == "normal" and flag(r) for r in ok); tn = sum(r["label"] == "normal" and not flag(r) for r in ok)
    rec = tp / (tp + fn) if tp + fn else 0; prec = tp / (tp + fp) if tp + fp else 0
    return dict(TP=tp, FN=fn, FP=fp, TN=tn, recall=round(rec, 3), precision=round(prec, 3),
                f1=round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0, accuracy=round((tp + tn) / len(ok), 3))

for v, tag in (("v1", ""), ("v2", "_v2")):
    for n in (8, 4):
        p = f"{RESULTS_DIR}/eval_vlm_only{tag}_{n}f.jsonl"
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p)]
        ok = [r for r in rows if r["verdict"] in ("theft", "suspicious", "normal") and r["label"] in ("theft", "normal")]
        if v == "v2":
            sc = {r["packet_id"]: theft_score(r) for r in ok}
            missing = sum(s is None for s in sc.values())
            score, kind = (lambda r: sc[r["packet_id"]] if sc[r["packet_id"]] is not None else proxy(r)), f"theft_score ({missing} missing, proxy used)"
        else:
            score, kind = proxy, "proxy"
        pos = [score(r) for r in ok if r["label"] == "theft"]; neg = [score(r) for r in ok if r["label"] == "normal"]
        verdicts = {lab: {} for lab in ("theft", "normal")}
        for r in ok:
            verdicts[r["label"]][r["verdict"]] = verdicts[r["label"]].get(r["verdict"], 0) + 1
        print(f"== prompt {v}, {n} frames: {len(ok)}/{len(rows)} valid, {sum(r['attempts'] > 1 for r in rows)} retries, "
              f"median {statistics.median(r['latency_ms'] for r in ok):.0f} ms")
        print(f"  AUC {auc(pos, neg)}  [{kind}]   mean score theft {statistics.mean(pos):.2f} vs normal {statistics.mean(neg):.2f}")
        print("  strict :", metrics(ok, lambda r: r["verdict"] == "theft"))
        print("  lenient:", metrics(ok, lambda r: r["verdict"] in ("theft", "suspicious")))
        print("  verdicts by label:", verdicts)
