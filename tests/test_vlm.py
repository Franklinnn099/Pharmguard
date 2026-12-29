"""VLM verdict module with a fake backend (no GPU): prompts, strict parsing, retry, resumable batch, packet extras."""

import json
import os
import time

import numpy as np
import pytest
from PIL import Image

from genai import vlm
from genai.vlm import GenResult, VLM, VLMConfig, parse_reply, run_batch
from pharmaguard.config import PacketConfig
from pharmaguard.packets import build_history, purge_packets, write_packet
from pharmaguard.ledger import PersonEvent

GOOD = json.dumps({"verdict": "suspicious", "confidence": 0.7, "explanation": "A hand goes to the bag.", "key_frames": [2, 3]})


class FakeBackend:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def generate(self, images, system, user):
        self.calls.append((len(images), system, user))
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        return GenResult(r, 100 * len(images), 30)


def make_packet(root, name="P1", n_frames=12, label="theft"):
    frames = [(i * 0.5, np.full((360, 640, 3), 20 * i % 255, np.uint8)) for i in range(n_frames)]
    hist = build_history(packet_id=name, source="video:x.mp4", label=label, frame_source="raw", role="customer", tracker_id=2,
                         verdict_level="REVIEW", total_score=2.0, alert=None,
                         history=[PersonEvent(10.0, "zone_entered", "", 0.0, "Shelf_A"), PersonEvent(12.0, "hand_to_bag", "", 2.0, "Shelf_A")])
    return write_packet(str(root / name), frames, hist, PacketConfig())


def test_parse_reply_accepts_fenced_json_and_rejects_bad_values():
    ok = parse_reply("```json\n" + GOOD + "\n```", 4)
    assert ok["verdict"] == "suspicious" and ok["key_frames"] == [2, 3]
    for bad in ["not json", "[]", '{"verdict":"guilty","confidence":0.5,"explanation":"x","key_frames":[]}',
                '{"verdict":"theft","confidence":1.5,"explanation":"x","key_frames":[]}',
                '{"verdict":"theft","confidence":0.5,"explanation":"","key_frames":[]}',
                '{"verdict":"theft","confidence":0.5,"explanation":"x","key_frames":[9]}',
                '{"verdict":"theft","confidence":true,"explanation":"x","key_frames":[]}']:
        with pytest.raises(ValueError):
            parse_reply(bad, 4)


def test_vlm_only_sends_frames_without_history_and_rules_vlm_adds_timeline(tmp_path):
    p = make_packet(tmp_path)
    fb = FakeBackend([GOOD])
    v = VLM(VLMConfig(), fb)
    r1 = v.judge(p, "vlm_only", 8)
    r2 = v.judge(p, "rules_vlm", 4)
    (n1, sys1, u1), (n2, sys2, u2) = fb.calls
    assert (n1, n2) == (8, 4) and "8 still frames" in sys1 and "customer" not in u1 and "hand to bag" not in u1
    assert "Role: customer" in u2 and "t+2.0s | hand to bag | zone: Shelf_A | +2 pts" in u2 and "t+0.0s | zone entered" in u2
    assert r1["verdict"] == r2["verdict"] == "suspicious" and r1["label"] == "theft"
    assert r1["input_tokens"] == 800 and r1["output_tokens"] == 30 and r1["latency_ms"] >= 0 and r1["attempts"] == 1
    assert r1["prompt_sha256"] != r2["prompt_sha256"] and r1["model_id"] == "Qwen/Qwen2.5-VL-3B-Instruct"


def test_retry_once_then_parse_error_with_raw_text_and_never_raises(tmp_path):
    p = make_packet(tmp_path)
    fb = FakeBackend(["garbage", GOOD])
    r = VLM(VLMConfig(), fb).judge(p, "vlm_only", 4)
    assert r["verdict"] == "suspicious" and r["attempts"] == 2 and "valid JSON object" in fb.calls[1][2]
    assert r["input_tokens"] == 800                                    # tokens of both attempts are counted

    fb = FakeBackend(["still garbage"])
    r = VLM(VLMConfig(), fb).judge(p, "vlm_only", 4)
    assert r["verdict"] == "parse_error" and r["raw_text"] == "still garbage" and r["attempts"] == 2 and len(fb.calls) == 2


def test_model_crash_and_bad_packet_become_error_rows(tmp_path):
    p = make_packet(tmp_path)
    r = VLM(VLMConfig(), FakeBackend([RuntimeError("CUDA out of memory")])).judge(p, "vlm_only", 4)
    assert r["verdict"] == "error" and "out of memory" in r["error"]
    r = VLM(VLMConfig(), FakeBackend([GOOD])).judge(str(tmp_path / "missing"), "vlm_only", 4)
    assert r["verdict"] == "error" and r["packet_id"] == "missing"


class FakeKB:
    def __init__(self):
        self.calls = []

    def retrieve_for(self, hist, k):
        self.calls.append(k)
        return [{"id": "R01", "title": "Concealment of an unpaid item", "leans": "theft", "rule": "Item into a pocket."},
                {"id": "R18", "title": "Ordinary browsing", "leans": "normal", "rule": "Picks up and puts back."}][:k]


def test_rag_prompt_carries_retrieved_rules(tmp_path):
    p = make_packet(tmp_path)
    fb, kb = FakeBackend([GOOD]), FakeKB()
    r = VLM(VLMConfig(), fb, kb=kb, k=2).judge(p, "rag", 4)
    assert r["verdict"] != "error" and r["rag_rules"] == ["R01", "R18"] and kb.calls == [2]
    user = fb.calls[0][2]
    assert "R01 Concealment of an unpaid item (usually leans: theft)" in user and "R18" in user
    assert "hints, not verdicts" in user and "{rules}" not in user


def test_rag_runs_in_batch_and_cli_accepts_it(tmp_path):
    make_packet(tmp_path)
    out = str(tmp_path / "r.jsonl")
    assert run_batch(VLM(VLMConfig(), FakeBackend([GOOD]), kb=FakeKB()), str(tmp_path), "rag", 4, out)["done"] == 1
    assert json.loads(open(out).readline())["mode"] == "rag"
    assert vlm.rules_text([]) == "(no rules matched)"


def test_batch_resumes_and_skips_done_but_retries_crashes(tmp_path):
    for i in range(3):
        make_packet(tmp_path, f"P{i}")
    out = str(tmp_path / "res.jsonl")
    fb = FakeBackend([GOOD, RuntimeError("boom"), "bad"])
    v = VLM(VLMConfig(), fb)
    assert run_batch(v, str(tmp_path), "vlm_only", 4, out) == {"done": 1, "skipped": 0, "error": 1, "parse_error": 1}
    rows = [json.loads(l) for l in open(out)]
    assert [r["verdict"] for r in rows] == ["suspicious", "error", "parse_error"]
    # second run: P0 (done) and P2 (parse_error is a result) skipped; only the crashed P1 is retried
    fb2 = FakeBackend([GOOD])
    assert run_batch(VLM(VLMConfig(), fb2), str(tmp_path), "vlm_only", 4, out)["skipped"] == 2 and len(fb2.calls) == 1
    # another mode is a different run: nothing skipped
    assert run_batch(VLM(VLMConfig(), FakeBackend([GOOD])), str(tmp_path), "rules_vlm", 4, out)["skipped"] == 0


def test_prompt_sets_load_and_format():
    pr = vlm.load_prompts("v1")
    assert {"system", "user_vlm_only", "user_rules_vlm", "user_retry"} <= set(pr)
    assert '"verdict"' in pr["system"].format(n=4)


def test_short_segment_flag_and_packet_retention(tmp_path):
    short = make_packet(tmp_path, "S", n_frames=5)
    full = make_packet(tmp_path, "F", n_frames=12)
    hs, hf = (json.load(open(os.path.join(d, "history.json"))) for d in (short, full))
    assert (hs["frame_count"], hs["short_segment"], hf["frame_count"], hf["short_segment"]) == (5, True, 12, False)
    # retention: only folders with an old history.json are removed
    old = time.time() - 8 * 86400
    os.utime(os.path.join(short, "history.json"), (old, old))
    assert purge_packets(str(tmp_path), 7.0) == 1 and not os.path.exists(short) and os.path.exists(full)
    assert purge_packets(str(tmp_path / "nope"), 7.0) == 0


def test_genai_notebook_cells_compile():
    nb = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "colab", "PharmaGuard_GenAI.ipynb")
    code = ["".join(c["source"]) for c in json.load(open(nb, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert len(code) == 5
    for i, src in enumerate(code):
        compile(src, f"cell{i}", "exec")
    assert "genai.vlm" in code[3] and "feat/genai-stage" in code[1]
