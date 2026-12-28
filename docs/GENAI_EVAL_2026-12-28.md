# GenAI stage: first real-model evaluation (2026-12-28)

Run by the project owner on a free Colab T4 with the cells in `colab/eval/`. Numbers below are copied from the score cells' output; result rows are in the owner's Drive (`MyDrive/PharmaGuard/results/eval_vlm_only{,_v2}_{8f,4f}.jsonl`), not in git.

## Setup
- System D (`--mode vlm_only`), Qwen/Qwen2.5-VL-3B-Instruct, fp16, greedy. Code at aa8401c plus this branch.
- Data: UCF-Crime (Sultani et al., CVPR 2018) Shoplifting test videos with the official temporal annotations, fetched in Colab by `colab/eval/eval_set_cell.py`. 20 videos; per video a 20 s THEFT window on the annotated act and, where room allowed, a 20 s NORMAL window from the same video ending 5 s before the act (or starting 5 s after it): 20 theft + 14 normal = 34 packets, made by `tools/clip_to_packet.py` (frames only, no rule events, so systems B and C are not tested here).
- Strict = only "theft" counts as an alert; lenient = "theft" or "suspicious". v1 AUC is a proxy (theft 0.5+conf/2, suspicious 0.5, normal 0.5-conf/2); v2 AUC uses the model's own `theft_score`.

## Results

| Run | Valid | Retries | Median latency | AUC | Strict R / P / F1 | Lenient R / P / F1 |
|---|---|---|---|---|---|---|
| v1, 8 frames | 34/34 | 5 | 7136 ms | 0.579 (proxy) | 0.30 / 0.667 / 0.414 | 1.00 / 0.606 / 0.755 |
| v1, 4 frames | 34/34 | 0 | 5208 ms | 0.471 (proxy) | 0.30 / 0.60 / 0.40 | 0.90 / 0.562 / 0.692 |
| v2, 8 frames | 31/34 | 10 | 7690 ms | 0.511 | 0.333 / 0.545 / 0.414 | 1.00 / 0.643 / 0.783 |
| v2, 4 frames | 34/34 | 1 | 5601 ms | 0.439 | 0.30 / 0.545 / 0.387 | 0.90 / 0.562 / 0.692 |

Verdicts, v1 8 frames: theft windows {suspicious 14, theft 6}; normal windows {suspicious 10, theft 3, normal 1}. v2 8 frames mean theft_score 0.70 (theft) vs 0.69 (normal).

## Reading
- The path packet -> VLM -> strict JSON works on free hardware (5-8 s per alert).
- Frames-only detection is near chance on same-shop windows; the model defaults to "suspicious". Prompt v2 did not change separation and its longer prompt produced more invalid replies.
- 4 frames match 8 on strict recall at about 2 s less.
- Limits: 34 windows (AUC can move by about 0.2); not pharmacy footage; normal windows sit next to the act and may hold its lead-up; not comparable with whole-video UCF-Crime AUCs (e.g. LAVAD 80.28).

## Earlier smoke test (same day)
3 whole-video packets (Shoplifting001, Shoplifting003, Normal_Videos_050), v1, 8 frames: theft 0.9, suspicious 0.6, normal 0.9 (the normal video is a road scene, so it says nothing about shops).
