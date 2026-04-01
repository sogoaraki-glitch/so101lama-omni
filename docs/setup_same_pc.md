# Setup on the Same PC

`so101lama-omni` is intended for rebuilding the system under a different user account on the same physical PC, not for a fully portable cross-machine install.

Recommended sibling layout:

```text
/home/<user>
├── so101lama-omni
├── lerobot
└── so101_gestures
```

## 1. Inference / planning side

- Use `envs/environment.llama-omni.full.yml` as the main conda snapshot.
- Use `envs/requirements.llama-omni.txt` and `envs/conda-list.llama-omni.txt` as fallback references if the conda export alone is insufficient.
- The main entrypoint remains `scripts/run_llm_ts_replay.py`.

## 2. Robot-control side

- Canonical setup is sibling `lerobot/`.
- Treat `/home/<user>/lerobot/pyproject.toml` and `uv run ...` as the source of truth.
- `envs/environment.lerobot.base.yml` and `envs/requirements.lerobot.txt` are fallback artifacts only.

## 3. Trajectory-asset side

- Canonical setup is sibling `so101_gestures/`.
- Expected subdirectories:
  - `raw_datasets/`
  - `canonical_trajectories/`
  - `gesture_dict/`

## 4. Environment variables

- See `.env.example`.
- Existing code does not auto-load `.env`; export values in your shell if needed.

## 5. Hardware assumptions

- `/dev/serial/by-id/...` values are same-PC hardware assumptions.
- Real serial ids, microphones, and robot ports still require local manual confirmation.
