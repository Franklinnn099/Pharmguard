# EVAL SCORE CELL. Prints the numbers for the results chapter. Run after the eval run cell.
import json, os, statistics
def score(path):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r["label"] in ("theft", "normal")]
    ok = [r for r in rows if r["verdict"] in ("theft", "suspicious", "normal")]
    def m(flag):                       # flag(r) -> True if the model raises it
        tp = sum(r["label"] == "theft" and flag(r) for r in ok); fn = sum(r["label"] == "theft" and not flag(r) for r in ok)
        fp = sum(r["label"] == "normal" and flag(r) for r in ok); tn = sum(r["label"] == "normal" and not flag(r) for r in ok)
        rec = tp / (tp + fn) if tp + fn else 0; prec = tp / (tp + fp) if tp + fp else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        return dict(TP=tp, FN=fn, FP=fp, TN=tn, recall=round(rec, 3), precision=round(prec, 3), f1=round(f1, 3),
                    accuracy=round((tp + tn) / len(ok), 3) if ok else 0)
    print(f"== {os.path.basename(path)}: {len(rows)} packets, {len(ok)} valid, "
          f"{sum(r['verdict']=='parse_error' for r in rows)} parse errors, {sum(r['verdict']=='error' for r in rows)} errors, "
          f"{sum(r['attempts']>1 for r in rows)} needed a retry")
    print("  strict  (only 'theft' counts as an alert):   ", m(lambda r: r["verdict"] == "theft"))
    print("  lenient (theft or suspicious = alert):        ", m(lambda r: r["verdict"] in ("theft", "suspicious")))
    lat = [r["latency_ms"] for r in ok]
    if lat:
        print(f"  latency ms: median {statistics.median(lat):.0f}, max {max(lat):.0f}; "
              f"input tokens median {statistics.median(r['input_tokens'] for r in ok):.0f}")
    for lab in ("theft", "normal"):
        c = {}
        for r in ok:
            if r["label"] == lab:
                c[r["verdict"]] = c.get(r["verdict"], 0) + 1
        print(f"  label {lab}: {c}")
for n in (8, 4):
    p = f"{RESULTS_DIR}/eval_vlm_only_{n}f.jsonl"
    if os.path.exists(p):
        score(p)
