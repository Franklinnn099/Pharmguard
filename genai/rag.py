"""Knowledge base for the GenAI stage (step 3): one chunk per rule in rules.md, local vector index, retrieve().

Reads rules.md in the repo root. Chunks: one per `## R..` heading. The fields id, category, applies_to, zones, leans, sources stay as metadata; only
title + rule text is embedded. The Sources list (S1..) is NOT chunked: it is a key -> reference map, so every
retrieved rule carries its citations. Rule wording is read as written and never changed here.

Index: L2-normalised embeddings in a .npz next to the rules file, rebuilt when the rules text or model changes.
21 rules, so retrieval is a numpy dot product (no vector database needed).
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

DEFAULT_K = 5                                          # step 4 default: normal rules (R18/R19) reach top-5, not top-3
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 22M params, Apache-2.0, 384-d
ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("id", "category", "applies_to", "zones", "leans", "rule", "sources")
_RULE_H = re.compile(r"^## (R\d+)\s+(.*)$")
_FIELD = re.compile(r"^- (\w+):\s*(.*)$")
_SRC = re.compile(r"^- (S\d+):\s*(.*)$")


@dataclass
class Rule:
    id: str
    title: str
    category: str = ""
    applies_to: str = ""
    zones: List[str] = field(default_factory=list)
    leans: str = ""
    rule: str = ""
    sources: str = ""                                   # as written, e.g. "S4 (sections 3.1.4), S3 (p. 8)"
    source_keys: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"{self.title}. {self.rule}"


def role_ok(rule: "Rule", role: Optional[str]) -> bool:
    """Rule applies to this person: applies_to equals the role (customer / staff) or is "any". Unknown role = no filter."""
    return role not in ("customer", "staff") or rule.applies_to in (role, "any")


def default_rules_path() -> Path:
    return ROOT / "rules.md"


def rules_sha256(path: Optional[Path] = None) -> str:
    """Short hash of the rules file bytes, logged in every result row so runs stay comparable."""
    return hashlib.sha256(Path(path or default_rules_path()).read_bytes()).hexdigest()[:12]


def parse_rules(text: str):
    """(rules, sources) from the markdown: rules by `## R..` heading, sources by `- S..:` lines after `# Sources`."""
    body, _, src_part = text.partition("\n# Sources")
    sources = {m.group(1): m.group(2).strip() for m in map(_SRC.match, src_part.splitlines()) if m}
    rules: List[Rule] = []
    cur: Optional[Rule] = None
    for line in body.splitlines():
        h = _RULE_H.match(line)
        if h:
            cur = Rule(id=h.group(1), title=h.group(2).strip())
            rules.append(cur)
            continue
        f = _FIELD.match(line)
        if cur and f and f.group(1) in FIELDS:
            k, v = f.group(1), f.group(2).strip()
            setattr(cur, k, [z.strip() for z in v.split(",") if z.strip()] if k == "zones" else v)
    for r in rules:
        r.source_keys = sorted(set(re.findall(r"\bS\d+\b", r.sources)), key=lambda s: int(s[1:]))
    return rules, sources


# Event kind -> plain phrase (the retrieval query). Kinds not listed here fall back to the kind with spaces; zone_left,
# drawer and other 0-point bookkeeping kinds are left out.
_PHRASES = {
    "zone_entered": "entered the {z}", "shelf_contact": "reached into the shelf", "item_returned": "put an item back on the shelf",
    "hand_to_pocket": "put a hand to a pocket after the shelf", "hand_to_bag": "put a hand into a bag after the shelf",
    "handover": "handed goods over at the counter", "transaction_completed": "paid at the counter",
    "transaction_abandoned": "walked away from the counter without finishing the sale",
    "exit": "left through the exit", "exit_after_concealment_unpaid": "left after hiding an item without paying",
    "customer_in_staff_area": "went behind the counter", "customer_hand_in_drawer": "put a hand in the cash drawer",
    "customer_hand_in_cabinet": "put a hand in the controlled drug cabinet", "loitering": "stayed a long time in one place",
    "staff_drawer_to_bag": "took cash from the drawer into a bag", "staff_drawer_to_pocket": "took cash from the drawer into a pocket",
    "staff_cabinet_to_bag": "took stock from the controlled drug cabinet into a bag",
    "staff_cabinet_to_pocket": "took stock from the controlled drug cabinet into a pocket",
    "drawer_without_customer": "opened the cash drawer with no customer there",
    "handover_without_drawer": "handed goods over with no payment", "repeated_shelf_touches": "kept reaching into the same shelf",
    "crouching_at_shelf": "crouched at the shelf"}
_SKIP = {"zone_left", "drawer"}
_CONCEAL = {"hand_to_pocket", "hand_to_bag", "exit_after_concealment_unpaid", "staff_drawer_to_bag", "staff_drawer_to_pocket",
            "staff_cabinet_to_bag", "staff_cabinet_to_pocket"}


def query_from_history(hist: Dict) -> str:
    """Short plain-text summary of a packet's history.json, worded like the rules ("A customer reached into the shelf,
    then ..."), used as the retrieval query. Repeats collapse ("reached into the shelf, several times"); the rule
    system's points and verdict level are left out, like in the rules_vlm prompt."""
    role = (hist.get("person") or {}).get("role") or "person"
    steps: List[List] = []
    paid = hid_before_paying = False
    for e in hist.get("events", []):
        k = e["kind"]
        if k in _SKIP:
            continue
        z = (e.get("zone_type") or e.get("zone") or "zone").replace("_", " ")
        phrase = _PHRASES.get(k, k.replace("_", " ")).format(z=z + " zone")
        if k in _CONCEAL and not paid:
            hid_before_paying = True
        if paid and k in ("hand_to_pocket", "hand_to_bag"):      # putting goods away after the sale is not concealment
            phrase = "put a hand to a pocket after paying" if k == "hand_to_pocket" else "put a hand into a bag after paying"
        paid = paid or k == "transaction_completed"
        if steps and steps[-1][0] == phrase:
            steps[-1][1] += 1
        else:
            steps.append([phrase, 1])
    if not steps:
        return f"A {role} with no recorded actions."
    q = f"A {role} " + ", then ".join(p + (", several times" if n > 2 else ", twice" if n == 2 else "") for p, n in steps) + "."
    return q + (" Nothing was hidden before paying." if paid and not hid_before_paying else "")


class SentenceEmbedder:
    """Lazy sentence-transformers wrapper: loads on first use, returns L2-normalised float32 vectors."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model_name, self._m = model, None

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        if self._m is None:
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(self.model_name)
        return np.asarray(self._m.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


class KnowledgeBase:
    def __init__(self, rules_path: Optional[Path] = None, embed: Optional[Callable[[Sequence[str]], np.ndarray]] = None,
                 index_path: Optional[Path] = None, model: str = DEFAULT_MODEL):
        self.path = Path(rules_path) if rules_path else default_rules_path()
        raw = self.path.read_text(encoding="utf-8")
        self.rules, self.sources = parse_rules(raw)
        self.embed = embed or SentenceEmbedder(model)
        self.index_path = Path(index_path) if index_path else self.path.with_suffix(".index.npz")
        self._key = hashlib.sha256((model + "\0" + raw).encode("utf-8")).hexdigest()
        self._vecs = self._load_or_build()

    def _load_or_build(self) -> np.ndarray:
        if self.index_path.exists():
            with np.load(self.index_path) as z:
                if str(z["key"]) == self._key:
                    return z["vecs"]
        vecs = np.asarray(self.embed([r.text for r in self.rules]), dtype=np.float32)
        np.savez(self.index_path, vecs=vecs, key=np.array(self._key))
        return vecs

    def retrieve_for(self, hist: Dict, k: int = DEFAULT_K) -> List[Dict]:
        """Rules for a packet: ``retrieve(query_from_history(hist), k)``."""
        return self.retrieve(query_from_history(hist), k, role=(hist.get("person") or {}).get("role"))

    def retrieve(self, query: str, k: int = DEFAULT_K, role: Optional[str] = None) -> List[Dict]:
        """Top-k rules by cosine similarity, only those that apply to ``role`` (see role_ok). Each result: the rule's
        fields, `score`, and `citations` {key: reference}."""
        q = np.asarray(self.embed([query]), dtype=np.float32)[0]
        sims = np.where([role_ok(r, role) for r in self.rules], self._vecs @ q, -np.inf)
        order = [i for i in np.argsort(-sims)[:max(0, k)] if np.isfinite(sims[i])]
        out = []
        for i in order:
            r = self.rules[i]
            out.append({"id": r.id, "title": r.title, "category": r.category, "applies_to": r.applies_to,
                        "zones": r.zones, "leans": r.leans, "rule": r.rule, "sources": r.sources,
                        "score": float(self._vecs[i] @ q),
                        "citations": {s: self.sources[s] for s in r.source_keys if s in self.sources}})
        return out
