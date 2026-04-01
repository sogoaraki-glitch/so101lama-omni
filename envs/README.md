# Environment Files

This directory collects same-PC environment materials for rebuilding the system under a different user account on the same machine.

- `environment.llama-omni.full.yml`
  - primary conda snapshot for the inference / planning side
- `requirements.llama-omni.txt`
  - pip-side supplement for the local `llama-omni` environment
- `conda-list.llama-omni.txt`
  - exact package listing captured from the local `llama-omni` environment
- `environment.lerobot.base.yml`
  - same-PC fallback snapshot only; this is not the canonical lerobot setup
- `requirements.lerobot.txt`
  - fallback reference material copied from the local lerobot side; treat it as a same-PC snapshot, not a portable lockfile

Canonical robot-control setup is sibling `/home/<user>/lerobot` using its own `pyproject.toml` and `uv` workflow.
The lerobot files here are retained as practical fallback materials for same-PC reconstruction, not as the authoritative source of truth.
