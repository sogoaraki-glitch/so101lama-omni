#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PUBLIC_MODEL_PATH = "models/llama-omni/ICTNLP-Llama-3.1-8B-Omni"


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def pick_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def rewrite_nested_strings(value):
    if isinstance(value, dict):
        return {key: rewrite_nested_strings(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rewrite_nested_strings(item) for item in value]
    if isinstance(value, str) and "ICTNLP-Llama-3.1-8B-Omni" in value and "/Llama-3.1-8B-Omni/" in value:
        return PUBLIC_MODEL_PATH
    return value


def rewrite_answer_alignment(dest_root: Path) -> None:
    path = dest_root / "answer_alignment.json"
    if not path.exists():
        return
    data = rewrite_nested_strings(json.loads(path.read_text(encoding="utf-8")))
    wav = pick_first_existing(sorted((dest_root / "answer_wav").glob("*.wav")))
    if wav is None:
        return
    for utterance in data.get("utterances") or []:
        audio = utterance.get("audio") or {}
        if isinstance(audio, dict):
            audio["path"] = f"answer_wav/{wav.name}"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def rewrite_question_files(dest_root: Path) -> None:
    speech_rel = "question_wav/input.wav"
    speech_path = dest_root / speech_rel
    if not speech_path.exists():
        return
    for name in ("question.auto.json", "question.json"):
        path = dest_root / name
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    item["speech"] = speech_rel
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def relativize_repo_path(path_str: str, dest_root: Path) -> str:
    path = Path(path_str)
    try:
        return os.path.relpath(path, dest_root)
    except Exception:
        return path_str


def rewrite_schedule(dest_root: Path) -> None:
    path = dest_root / "gesture_plan_lines.schedule.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    data["gesture_plan_lines"] = "gesture_plan_lines.tsv"
    data["alignment_json"] = "answer_alignment.json"
    data["intent_anchor_slots_json"] = "intent_anchor_slots.json"
    wav = pick_first_existing(sorted((dest_root / "answer_wav").glob("*.wav")))
    if wav is not None:
        data["audio_path"] = f"answer_wav/{wav.name}"
    for item in data.get("schedule") or []:
        canonical_path = item.get("canonical_path")
        if isinstance(canonical_path, str) and canonical_path:
            item["canonical_path"] = relativize_repo_path(canonical_path, dest_root)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a minimal sample run under runs/sample.")
    parser.add_argument(
        "--source-root",
        default=str(REPO / "omni_speech/infer/examples"),
        help="Source fixed-asset root to copy from (defaults to the legacy examples bundle).",
    )
    parser.add_argument(
        "--dest-root",
        default=str(REPO / "runs/sample/default_turn"),
        help="Destination sample run root.",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root).expanduser().resolve()
    dest_root = Path(args.dest_root).expanduser().resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    files_to_copy = [
        "answer.json",
        "answer.unit",
        "answer.unit_durations.json",
        "answer_alignment.json",
        "answer_speech.json",
        "intent_anchor_input.json",
        "intent_anchor_slots.json",
        "gesture_plan_lines.tsv",
        "gesture_plan_lines.schedule.json",
        "question.json",
        "question.auto.json",
        "conversation_log.jsonl",
    ]
    for rel in files_to_copy:
        copy_if_exists(source_root / rel, dest_root / rel)

    sample_input = pick_first_existing(
        [
            source_root / "question_wav/helpful_base_1.wav",
            source_root / "question_wav/text_silence.wav",
            source_root / "question_wav/mic_latest.wav",
        ]
    )
    if sample_input is not None:
        copy_if_exists(sample_input, dest_root / "question_wav/input.wav")

    sample_output = pick_first_existing(
        [
            source_root / "answer_wav/0_pred.wav",
            source_root / "answer_wav/1_pred.wav",
        ]
    )
    if sample_output is not None:
        copy_if_exists(sample_output, dest_root / "answer_wav" / sample_output.name)

    rewrite_answer_alignment(dest_root)
    rewrite_question_files(dest_root)
    rewrite_schedule(dest_root)

    readme = dest_root / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# Sample Run",
                "",
                "This directory contains a minimal exported run for dry-run / skip-based smoke tests.",
                "It is not intended to be a complete benchmark artifact bundle or the normal runtime workspace.",
                "",
                "- `tools/smoke_test_public_layout.py` stages this bundle into `runs/demo/` temporarily.",
                "- `answer_alignment.json`, `intent_anchor_slots.json`, `gesture_plan_lines.tsv` are reused by replay smoke tests.",
                "- `question_wav/input.wav` is the sample audio path used by `tools/smoke_test_public_layout.py`.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(dest_root)


if __name__ == "__main__":
    main()
