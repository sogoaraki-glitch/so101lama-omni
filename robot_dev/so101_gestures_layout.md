# so101_gestures Layout

Recommended sibling workspace:

```text
/home/<user>/so101_gestures
├── raw_datasets
├── canonical_trajectories
└── gesture_dict
```

Relationship of assets:

1. Record episodes into `raw_datasets/`
2. Extract canonical trajectories into `canonical_trajectories/`
3. Register and refine metadata in `gesture_dict/`
4. Replay and evaluate through `so101lama-omni`

Relevant scripts in this repo ecosystem:

- `so101_gestures/scripts/extract_canonical.py`
- `so101_gestures/scripts/auto_fill_gesture_index.py`
- `so101_gestures/scripts/llm_synthesize_episode.py`
