# Robot Development Pipeline

This document describes the end-to-end development flow that spans three workspaces.

## Layers

1. `so101lama-omni`
   - inference, speech processing, planning, replay integration, docs
2. sibling `lerobot`
   - calibrate, teleoperate, record, replay
3. sibling `so101_gestures`
   - raw datasets, canonical trajectories, gesture dictionary

## Typical flow

1. Calibrate and teleoperate in `lerobot`.
2. Record SO-101 episodes into `so101_gestures/raw_datasets/`.
3. Extract canonical trajectories with `so101_gestures/scripts/extract_canonical.py`.
4. Update gesture metadata with `so101_gestures/scripts/auto_fill_gesture_index.py`.
5. Keep dictionary definitions under `so101_gestures/gesture_dict/`.
6. Run `scripts/run_llm_ts_replay.py` in this repo to exercise inference + planning + replay integration.

## Operational index

`so101_commands.json` is intentionally kept at the repo root as an operator-facing index across:

- calibrate
- teleoperate
- record
- replay
- canonical extraction
- gesture index updates
- inference integration
