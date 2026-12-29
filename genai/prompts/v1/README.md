# Prompt set v1 (part of the paper: do not edit in place)

Changing wording means a NEW folder (v2, ...) and `prompt_version: v2` in `genai/vlm.yaml`. Every result row records the
prompt version and a hash of the exact text sent, so runs stay comparable.

- `system.txt` - task, verdict definitions, rules, JSON format (all modes)
- `user_vlm_only.txt` - system D: frames only
- `user_rules_vlm.txt` - system B: frames + the person's history as a short timeline
- `user_rag.txt` - system C: system B + the retrieved rules as a list (added 2026-12-28; the other files are unchanged)
- `user_retry.txt` - appended on the single retry after an invalid reply

Files are Python `str.format` templates: `{n}`, `{role}`, `{timeline}`, `{frame_times}`; literal braces are doubled.
