# Prompt set v2 (part of the paper: do not edit in place)

Changes from v1, made after the first UCF-Crime evaluation (docs/GENAI_EVAL_2026-12-28.md), where v1 put most windows in "suspicious":
- asks for a `theft_score` (0 to 1) next to the verdict, so runs can report AUC (read from `raw_text`; `genai/vlm.py` does not store it as a column yet);
- removes v1's "prefer suspicious when unclear" rule: unclear views give "normal" with a mid or low score;
- "suspicious" needs a specific concealment cue; browsing, looking around or an unclear view alone are "normal";
- adds a loss-prevention reviewer role line and a base-rate line ("most excerpts show ordinary shopping").

`user_rules_vlm.txt` and `user_rag.txt` are copies of v1. Run with `--prompt-version v2`.
Result on the 34-window set: no gain over v1 (AUC 0.51 at 8 frames, more invalid replies). Kept as an ablation.
