# Runs

`runs/` separates three different responsibilities.

- `runs/demo/`
  - default runtime workspace for normal `scripts/run_llm_ts_replay.py` execution
- `runs/sample/default_turn/`
  - fixed sample bundle for smoke tests and documentation
- `runs/experiments/intent_compare_v1/`
  - canonical fixed experiment bundle

Do not use `omni_speech/infer/examples/` as the normal output root in this public hub repo.
That tree is retained only for legacy compatibility.
