# Workspace Layout

This repository is the hub. It is not the entire system.

```text
/home/<user>
├── so101lama-omni
│   ├── runs/demo
│   ├── runs/sample/default_turn
│   ├── runs/experiments/intent_compare_v1
│   ├── docs
│   ├── envs
│   └── robot_dev
├── lerobot
└── so101_gestures
```

Role split:

- `runs/demo`
  - default runtime workspace for `scripts/run_llm_ts_replay.py`
- `runs/sample/default_turn`
  - fixed sample for smoke tests and documentation
- `runs/experiments/intent_compare_v1`
  - canonical fixed experiment bundle
- `omni_speech/infer/examples`
  - legacy compatibility tree, not the default output root
- sibling `lerobot`
  - robot control and uv project
- sibling `so101_gestures`
  - robot trajectory datasets, canonical trajectories, and gesture dictionary
