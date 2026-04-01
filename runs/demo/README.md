# Demo Workspace

`runs/demo/` is the default runtime workspace for `python scripts/run_llm_ts_replay.py ...`.

- Keep this directory mostly empty in git.
- Runtime outputs here are ignored on purpose.
- `.gitkeep` is present so the empty workspace remains visible in the public tree.
- `tools/smoke_test_public_layout.py` temporarily stages `runs/sample/default_turn/` into this directory, then cleans it again.

If you want a tracked example bundle, use `runs/sample/default_turn/`.
