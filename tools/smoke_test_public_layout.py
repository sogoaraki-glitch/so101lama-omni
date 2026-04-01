#!/usr/bin/env python3
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = REPO / "runs/sample/default_turn"
DEMO_ROOT = REPO / "runs/demo"
KEEP_DEMO_NAMES = {"README.md", ".gitkeep"}


def clear_demo_root() -> None:
    DEMO_ROOT.mkdir(parents=True, exist_ok=True)
    for path in DEMO_ROOT.iterdir():
        if path.name in KEEP_DEMO_NAMES:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def stage_demo_root() -> None:
    clear_demo_root()
    for path in SAMPLE_ROOT.iterdir():
        if path.name == "README.md":
            continue
        target = DEMO_ROOT / path.name
        if path.is_dir():
            shutil.copytree(path, target, dirs_exist_ok=True)
        else:
            shutil.copy2(path, target)


def run_case(label: str, cmd: list[str]) -> dict:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO),
        text=True,
        capture_output=True,
    )
    return {
        "label": label,
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout.strip().splitlines()[-10:],
        "stderr_tail": proc.stderr.strip().splitlines()[-10:],
    }


def main() -> None:
    if not SAMPLE_ROOT.exists():
        raise FileNotFoundError(
            f"Sample root not found: {SAMPLE_ROOT}\n"
            "Run `python tools/export_sample_run.py` first."
        )

    try:
        stage_demo_root()

        sample_audio = DEMO_ROOT / "question_wav/input.wav"
        python = sys.executable
        script = REPO / "scripts/run_llm_ts_replay.py"

        cases = [
            (
                "mic_default_surrogate",
                [
                    python,
                    str(script),
                    "--mic",
                    "--turns",
                    "1",
                    "--skip-infer",
                    "--skip-vocode",
                    "--skip-replay",
                ],
            ),
            (
                "mic_dry_run",
                [
                    python,
                    str(script),
                    "--mic",
                    "--turns",
                    "1",
                    "--dry-run",
                    "--skip-infer",
                    "--skip-vocode",
                    "--no-replay-via-uv",
                ],
            ),
            (
                "audio_file_once_dry_run",
                [
                    python,
                    str(script),
                    "--audio-file",
                    str(sample_audio),
                    "--turns",
                    "1",
                    "--dry-run",
                    "--skip-infer",
                    "--skip-vocode",
                    "--no-replay-via-uv",
                ],
            ),
        ]

        results = [run_case(label, cmd) for label, cmd in cases]
        print(
            json.dumps(
                {
                    "repo": str(REPO),
                    "default_root": str(DEMO_ROOT),
                    "sample_root": str(SAMPLE_ROOT),
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            )
        )

        failures = [item for item in results if item["returncode"] != 0]
        if failures:
            raise SystemExit(1)
    finally:
        clear_demo_root()


if __name__ == "__main__":
    main()
