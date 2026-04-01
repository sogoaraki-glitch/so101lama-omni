# Experiments

Fixed experiment assets are split from normal runtime outputs.

- `runs/experiments/intent_compare_v1/`
  - canonical tracked experiment bundle for the intent-comparison evaluation
- `omni_speech/infer/examples/experiments/`
  - legacy compatibility copy retained for older paths and upstream-style references
- `runs/demo/`
  - normal runtime workspace; do not mix fixed experiment assets into it

For paper-style evaluation or deterministic comparisons, start from `runs/experiments/intent_compare_v1/`.
For day-to-day execution, start from `runs/demo/`.
