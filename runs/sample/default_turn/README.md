# Sample Run

This directory contains a minimal exported run for dry-run / skip-based smoke tests.
It is not intended to be a complete benchmark artifact bundle or the normal runtime workspace.

- `tools/smoke_test_public_layout.py` stages this bundle into `runs/demo/` temporarily.
- `answer_alignment.json`, `intent_anchor_slots.json`, `gesture_plan_lines.tsv` are reused by replay smoke tests.
- `question_wav/input.wav` is the sample audio path used by `tools/smoke_test_public_layout.py`.
