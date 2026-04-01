#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PATTERNS = [
    r"/home/",
    r"/mnt/",
    r"C:\\\\",
    r"~/",
    r"Path\.home\(",
    r"expanduser\(",
    r"REPO /",
    r"cwd=REPO",
    r"uv-project",
    r"llama-omni-python",
    r"gesture-dict",
    r"canonical_trajectories",
    r"scripts/replay_gestures_with_audio\.py",
]


def rg(patterns: list[str]) -> list[str]:
    cmd = [
        "rg",
        "-n",
        "--hidden",
        "--glob",
        "!**/.git/**",
        "--glob",
        "!**/__pycache__/**",
        "--glob",
        "!**/*.npz",
        "--glob",
        "!**/*.pt",
        "|".join(patterns),
        str(REPO),
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode not in (0, 1):
        raise RuntimeError(proc.stderr.strip())
    return [line for line in proc.stdout.splitlines() if line.strip()]


def candidate_report() -> dict:
    return {
        "gesture_dict_repo": str((REPO / "so101_gestures/gesture_dict/gesture_dict_v1.json").resolve()),
        "gesture_dict_sibling": str((REPO.parent / "so101_gestures/gesture_dict/gesture_dict_v1.json").resolve()),
        "uv_project_repo": str((REPO / "third_party/lerobot").resolve()),
        "uv_project_sibling": str((REPO.parent / "lerobot").resolve()),
        "llama_python_repo": str((REPO / ".venv/bin/python").resolve()),
        "llama_python_sibling": str((REPO.parent / "miniconda3/envs/llama-omni/bin/python").resolve()),
        "model_repo": str((REPO / "models/llama-omni/ICTNLP-Llama-3.1-8B-Omni").resolve()),
        "model_sibling": str((REPO.parent / "models/llama-omni/ICTNLP-Llama-3.1-8B-Omni").resolve()),
    }


def main() -> None:
    matches = rg(PATTERNS)
    report = {
        "repo": str(REPO),
        "env_overrides": {
            "SO101_GESTURE_DICT": os.environ.get("SO101_GESTURE_DICT"),
            "LLAMA_OMNI_PYTHON": os.environ.get("LLAMA_OMNI_PYTHON"),
            "LLAMA_OMNI_MODEL_PATH": os.environ.get("LLAMA_OMNI_MODEL_PATH"),
            "LEROBOT_UV_PROJECT": os.environ.get("LEROBOT_UV_PROJECT"),
        },
        "candidates": candidate_report(),
        "matches": matches,
    }
    json.dump(report, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
