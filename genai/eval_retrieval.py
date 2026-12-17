"""Retrieval eval: recall@3 / recall@5 of rules.md chunks for the scripted histories in tests/fixtures/retrieval_eval.yaml.

    python -m genai.eval_retrieval [--out genai/eval/retrieval_eval_results.md]

Compares embedding setups without touching genai/rag.py defaults: only the embedded text (and model) vary; the
query is always rag.query_from_history(). recall@k = share of a case's expected rule ids found in the top k.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from genai import rag

FIXTURE = rag.ROOT / "tests" / "fixtures" / "retrieval_eval.yaml"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "


def plain(r):
    return r.text


def meta(r):
    return f"{r.category.replace('_', ' ')}. leans: {r.leans}. {r.title}. {r.rule}"


# name -> (model, rule-text fn, query prefix)
SETUPS = {
    "minilm_base": (rag.DEFAULT_MODEL, plain, ""),
    "minilm_meta": (rag.DEFAULT_MODEL, meta, ""),
    "bge_small_meta": ("BAAI/bge-small-en-v1.5", meta, ""),
    "bge_small_meta+qprefix": ("BAAI/bge-small-en-v1.5", meta, BGE_PREFIX),
}


def run(setup, rules, cases, use_filter=True):
    model, text_fn, prefix = setup
    emb = rag.SentenceEmbedder(model)
    vecs = emb([text_fn(r) for r in rules])
    ids = [r.id for r in rules]
    rows = []
    for c in cases:
        hist = {"person": {"role": c["role"]}, "events": [{"kind": k, "zone_type": z} for k, z in c["events"]]}
        q = rag.query_from_history(hist)
        sims = vecs @ emb([prefix + q])[0]
        if use_filter:
            sims = np.where([rag.role_ok(r, c["role"]) for r in rules], sims, -np.inf)
        order = np.argsort(-sims)
        top = [ids[i] for i in order[:5]]
        exp = set(c["expect"])
        rows.append({"id": c["id"], "top5": top, "r3": len(exp & set(top[:3])) / len(exp), "r5": len(exp & set(top)) / len(exp)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=str(FIXTURE))
    ap.add_argument("--setups", nargs="*", default=list(SETUPS), help="subset of setups to run")
    ap.add_argument("--no-filter", action="store_true", help="do not filter rules by the person's role")
    ap.add_argument("--out", default=None, help="default genai/eval/<fixture name>_results.md")
    args = ap.parse_args(argv)
    args.out = args.out or str(rag.ROOT / "genai" / "eval" / (Path(args.fixture).stem + "_results.md"))
    rules, _ = rag.parse_rules(rag.default_rules_path().read_text(encoding="utf-8"))
    cases = yaml.safe_load(Path(args.fixture).read_text(encoding="utf-8"))
    names = args.setups
    res = {n: run(SETUPS[n], rules, cases, not args.no_filter) for n in names}
    out = [f"# Retrieval eval {Path(args.fixture).name} ({len(cases)} cases, rules sha {rag.rules_sha256()}, role filter {'off' if args.no_filter else 'on'})", "",
           "recall@3 / recall@5 per case (share of expected rules found). Top-5 ids in brackets.", "",
           "| case | expect | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for i, c in enumerate(cases):
        out.append(f"| {c['id']} | {','.join(c['expect'])} | " + " | ".join(
            f"{res[n][i]['r3']:.2f} / {res[n][i]['r5']:.2f} [{' '.join(res[n][i]['top5'])}]" for n in names) + " |")
    out.append("| **overall** | | " + " | ".join(
        f"**{np.mean([r['r3'] for r in res[n]]):.2f} / {np.mean([r['r5'] for r in res[n]]):.2f}**" for n in names) + " |")
    norm = [i for i, c in enumerate(cases) if {"R18", "R19"} & set(c["expect"])]   # normal customer cases
    out += ["", f"R18/R19 (the normal customer rules) retrieved on the {len(norm)} cases that expect one of them (any of the two in top-k):", ""]
    for n in names:
        out.append(f"- {n}: top-3 {sum(bool({'R18', 'R19'} & set(res[n][i]['top5'][:3])) for i in norm)}/{len(norm)}, "
                   f"top-5 {sum(bool({'R18', 'R19'} & set(res[n][i]['top5'])) for i in norm)}/{len(norm)}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
