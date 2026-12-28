# Colab cells for GenAI evaluation (paste into colab/PharmaGuard_GenAI.ipynb)

In G-2 set `BRANCH = "feat/genai-eval"` (these files are on that branch). Keep `HF_HOME` on `/content` (a Drive cache corrupted).

- Smoke test: G-1, G-2, `smoke_get_clips_cell.py`, G-3, MODE = "vlm_only" + G-1, `smoke_run_cell.py`, G-5.
- Evaluation: G-1, G-2, `eval_set_cell.py`, G-3, `eval_run_cell.py`, `eval_score_cell.py`.
- Prompt v2: after the evaluation set exists, `v2_run_cell.py`, then `v2_score_cell.py` (v1 vs v2, with AUC).

Results: docs/GENAI_EVAL_2026-12-28.md. Packets and clips stay in Drive (faces), never in git.
