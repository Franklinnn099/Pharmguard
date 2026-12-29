"""
VLM verdict module (offline, GPU): reads a packet folder (pharmaguard/packets.py) and returns a strict-JSON verdict.

Modes (the systems compared in the paper):
  vlm_only   system D  frames only
  rules_vlm  system B  frames + the packet's history.json as a short text timeline
  rag        system C  system B + the top-k rules retrieved from rules.md for that history (genai/rag.py)

Reply format: {"verdict": theft|suspicious|normal, "confidence": 0-1, "explanation": "...", "key_frames": [1-based]}.
An invalid reply gets ONE retry; if that fails too the row is saved with verdict "parse_error" and the raw text.
A crash inside the model (e.g. out of memory) is saved as verdict "error" and the batch carries on.

Batch (resumable, appends to results.jsonl; rows already done for the same packet/mode/frames/model/prompt are skipped):
    python -m genai.vlm --packets /content/drive/MyDrive/PharmaGuard/packets --mode rules_vlm --frames 8 --out results.jsonl

Not called from the live pipeline. The model is loaded once, in fp16, greedy decoding (temperature 0).
"""

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Tuple

from PIL import Image
from pydantic import BaseModel

from genai import rag

logger = logging.getLogger("genai.vlm")

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ("vlm_only", "rules_vlm", "rag")
VERDICTS = ("theft", "suspicious", "normal")
MAX_TIMELINE_LINES = 40


class VLMConfig(BaseModel):
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    dtype: str = "float16"
    max_new_tokens: int = 256
    max_pixels: int = 640 * 480
    prompt_version: str = "v1"

    @classmethod
    def load(cls, path: Optional[str] = None) -> "VLMConfig":
        import yaml
        path = path or os.path.join(HERE, "vlm.yaml")
        return cls(**(yaml.safe_load(open(path, encoding="utf-8")) or {}))


@dataclass
class GenResult:
    text: str
    input_tokens: int
    output_tokens: int


class Backend(Protocol):
    def generate(self, images: List[Image.Image], system: str, user: str) -> GenResult: ...


class QwenBackend:
    """Any Qwen-VL chat model that transformers loads with AutoModelForImageTextToText (Qwen2.5-VL, Qwen3-VL)."""

    def __init__(self, cfg: VLMConfig):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch, self.cfg = torch, cfg
        self.processor = AutoProcessor.from_pretrained(cfg.model_id, max_pixels=cfg.max_pixels)
        self.model = AutoModelForImageTextToText.from_pretrained(
            cfg.model_id, torch_dtype=getattr(torch, cfg.dtype), device_map="auto").eval()

    def generate(self, images: List[Image.Image], system: str, user: str) -> GenResult:
        messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                    {"role": "user", "content": [{"type": "image"} for _ in images] + [{"type": "text", "text": user}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=images, return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.cfg.max_new_tokens, do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:]
        return GenResult(self.processor.batch_decode(new, skip_special_tokens=True)[0],
                         int(inputs["input_ids"].shape[1]), int(new.shape[1]))


# --------------------------------------------------------------------------- prompts

def load_prompts(version: str) -> Dict[str, str]:
    d = os.path.join(HERE, "prompts", version)
    if not os.path.isdir(d):
        raise FileNotFoundError(f"No prompt set {d}")
    return {f[:-4]: open(os.path.join(d, f), encoding="utf-8").read().strip()
            for f in sorted(os.listdir(d)) if f.endswith(".txt")}


def timeline(hist: Dict[str, Any]) -> str:
    ev = hist.get("events", [])
    if not ev:
        return "(no events recorded)"
    lines = [f"t+{e['t_rel']:.1f}s | {e['kind'].replace('_', ' ')} | zone: {e['zone'] or '-'} | {e['points']:+g} pts"
             for e in ev[-MAX_TIMELINE_LINES:]]
    return "\n".join(lines)


def frame_times(hist: Dict[str, Any], n: int) -> str:
    ev, fr = hist.get("events", []), hist["frames"][str(n)]
    t0 = ev[0]["t_abs"] if ev else (fr[0]["t"] if fr else 0.0)
    return ", ".join(f"{i}: t{f['t'] - t0:+.1f}s" for i, f in enumerate(fr, 1))


def rules_text(rules: List[Dict[str, Any]]) -> str:
    """Retrieved rules as prompt lines: id, title, what the rule usually leans to, rule text."""
    if not rules:
        return "(no rules matched)"
    return "\n".join(f"- {r['id']} {r['title']} (usually leans: {r['leans'] or 'unknown'}): {r['rule']}" for r in rules)


def build_prompt(mode: str, prompts: Dict[str, str], hist: Dict[str, Any], n: int,
                 rules: Optional[List[Dict[str, Any]]] = None) -> Tuple[str, str]:
    """(system, user) text for ``n`` frames. Frames carry no history in vlm_only; rag adds ``rules`` (retrieved)."""
    system = prompts["system"].format(n=n)
    if mode == "vlm_only":
        return system, prompts["user_vlm_only"].format(n=n)
    if mode == "rules_vlm":
        return system, prompts["user_rules_vlm"].format(
            n=n, role=(hist.get("person") or {}).get("role") or "unknown", timeline=timeline(hist),
            frame_times=frame_times(hist, n))
    if mode == "rag":
        if "user_rag" not in prompts:
            raise ValueError("this prompt set has no user_rag.txt")
        return system, prompts["user_rag"].format(
            n=n, role=(hist.get("person") or {}).get("role") or "unknown", timeline=timeline(hist),
            frame_times=frame_times(hist, n), rules=rules_text(rules or []))
    raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")


# --------------------------------------------------------------------------- strict parsing

def parse_reply(text: str, n: int) -> Dict[str, Any]:
    """Strict: raises ValueError unless the reply holds one valid JSON object in the required format."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b < a:
        raise ValueError("no JSON object")
    try:
        obj = json.loads(t[a:b + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("not an object")
    verdict = str(obj.get("verdict", "")).strip().lower()
    conf, expl, kf = obj.get("confidence"), obj.get("explanation"), obj.get("key_frames")
    if verdict not in VERDICTS:
        raise ValueError(f"verdict must be one of {VERDICTS}")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0 <= conf <= 1:
        raise ValueError("confidence must be a number from 0 to 1")
    if not isinstance(expl, str) or not expl.strip():
        raise ValueError("explanation must be a non-empty string")
    if not isinstance(kf, list) or any(isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= n for k in kf):
        raise ValueError(f"key_frames must be a list of integers from 1 to {n}")
    return {"verdict": verdict, "confidence": float(conf), "explanation": expl.strip(), "key_frames": kf}


# --------------------------------------------------------------------------- one packet

class VLM:
    def __init__(self, cfg: Optional[VLMConfig] = None, backend: Optional[Backend] = None, kb: Optional[Any] = None,
                 k: int = rag.DEFAULT_K):
        self.cfg = cfg or VLMConfig()
        self.prompts = load_prompts(self.cfg.prompt_version)
        self.rules_sha256 = rag.rules_sha256()
        self.backend = backend or QwenBackend(self.cfg)       # loads the model once
        self._kb, self.k = kb, k                              # knowledge base: built on the first rag packet

    @property
    def kb(self):
        if self._kb is None:
            self._kb = rag.KnowledgeBase()
        return self._kb

    def judge(self, packet_dir: str, mode: str, n: int) -> Dict[str, Any]:
        """One result row. Never raises for bad packets, bad model output or model crashes."""
        row: Dict[str, Any] = {"packet_id": os.path.basename(os.path.normpath(packet_dir)), "mode": mode, "frames": n,
                               "model_id": self.cfg.model_id, "prompt_version": self.cfg.prompt_version,
                               "rules_sha256": self.rules_sha256, "embed_model": rag.DEFAULT_MODEL,
                               "label": None, "verdict": "error", "confidence": None, "explanation": None,
                               "key_frames": None, "frames_used": 0, "raw_text": None, "attempts": 0, "latency_ms": 0.0,
                               "input_tokens": 0, "output_tokens": 0, "error": None, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            hist = json.load(open(os.path.join(packet_dir, "history.json"), encoding="utf-8"))
            row["label"] = hist.get("label") or None
            images = [Image.open(os.path.join(packet_dir, f["file"])).convert("RGB") for f in hist["frames"][str(n)]]
            if not images:
                raise ValueError(f"packet has no frames_{n}")
            rules = None
            if mode == "rag":
                rules = self.kb.retrieve_for(hist, self.k)
                row["rag_rules"] = [r["id"] for r in rules]
                row["rag_query"] = rag.query_from_history(hist)
            system, user = build_prompt(mode, self.prompts, hist, len(images), rules)
            row["prompt_sha256"] = hashlib.sha256((system + "\n" + user).encode()).hexdigest()[:12]
            row["frames_used"] = len(images)
            for attempt in range(2):
                msg = user if attempt == 0 else user + "\n\n" + self.prompts["user_retry"]
                t0 = time.perf_counter()
                res = self.backend.generate(images, system, msg)
                row["latency_ms"] += (time.perf_counter() - t0) * 1000.0
                row["input_tokens"] += res.input_tokens
                row["output_tokens"] += res.output_tokens
                row["attempts"], row["raw_text"] = attempt + 1, res.text
                try:
                    row.update(parse_reply(res.text, len(images)))
                    row["error"] = None
                    break
                except ValueError as exc:
                    row["verdict"], row["error"] = "parse_error", str(exc)
        except Exception as exc:                               # one bad packet must not stop the batch
            logger.exception("Packet %s failed", packet_dir)
            row["verdict"], row["error"] = "error", f"{type(exc).__name__}: {exc}"
        row["latency_ms"] = round(row["latency_ms"], 1)
        logger.info("%s mode=%s frames=%s model=%s verdict=%s latency=%.0fms tokens=%d/%d attempts=%d",
                    row["packet_id"], mode, row["frames"], self.cfg.model_id, row["verdict"], row["latency_ms"],
                    row["input_tokens"], row["output_tokens"], row["attempts"])
        return row


# --------------------------------------------------------------------------- batch

def find_packets(root: str) -> List[str]:
    if os.path.isfile(os.path.join(root, "history.json")):
        return [root]
    return sorted(os.path.join(root, d) for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "history.json")))


def _key(r: Dict[str, Any]) -> Tuple:
    return (r.get("packet_id"), r.get("mode"), r.get("frames"), r.get("model_id"), r.get("prompt_version"),
            r.get("rules_sha256"), r.get("embed_model"))


def done_keys(out_path: str) -> set:
    keys = set()
    if os.path.isfile(out_path):
        for line in open(out_path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("verdict") != "error":                    # crashed packets are retried; parse_error is a result
                keys.add(_key(r))
    return keys


def run_batch(vlm: VLM, packets_root: str, mode: str, n: int, out_path: str, limit: Optional[int] = None) -> Dict[str, int]:
    build_prompt(mode, vlm.prompts, {"frames": {str(n): []}}, n, [])   # fail fast (e.g. a missing prompt) before model work
    done = done_keys(out_path)
    stats = {"done": 0, "skipped": 0, "error": 0, "parse_error": 0}
    with open(out_path, "a", encoding="utf-8") as out:
        for pdir in find_packets(packets_root):
            probe = {"packet_id": os.path.basename(os.path.normpath(pdir)), "mode": mode, "frames": n,
                     "model_id": vlm.cfg.model_id, "prompt_version": vlm.cfg.prompt_version,
                     "rules_sha256": vlm.rules_sha256, "embed_model": rag.DEFAULT_MODEL}
            if _key(probe) in done:
                stats["skipped"] += 1
                continue
            if limit is not None and stats["done"] + stats["error"] + stats["parse_error"] >= limit:
                break
            row = vlm.judge(pdir, mode, n)
            out.write(json.dumps(row) + "\n")
            out.flush()
            stats["done" if row["verdict"] not in ("error", "parse_error") else row["verdict"]] += 1
    return stats


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packets", required=True, help="Folder of packets (or a single packet folder)")
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--frames", type=int, choices=(4, 8), default=8)
    ap.add_argument("--out", required=True, help="results.jsonl (appended; finished packets are skipped)")
    ap.add_argument("--config", default=None, help="vlm.yaml (default: genai/vlm.yaml)")
    ap.add_argument("--model", default=None, help="Override model_id, e.g. Qwen/Qwen3-VL-2B-Instruct")
    ap.add_argument("--prompt-version", default=None)
    ap.add_argument("--limit", type=int, default=None, help="Stop after this many new packets")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = VLMConfig.load(args.config)
    if args.model:
        cfg.model_id = args.model
    if args.prompt_version:
        cfg.prompt_version = args.prompt_version
    stats = run_batch(VLM(cfg), args.packets, args.mode, args.frames, args.out, args.limit)
    print(f"{args.mode}/{args.frames} frames with {cfg.model_id}: {stats} -> {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
