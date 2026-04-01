#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import time
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DEFAULT_ORDER_FILE = "runs/experiments/intent_compare_v1/ab_play_order.txt"


def resolve_path(value: str | None, base: Path) -> str | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((base / path).resolve())


def resolve_gesture_dict(value: str | None, base: Path) -> str | None:
    if not value:
        return None
    resolved = resolve_path(value, base)
    if resolved and Path(resolved).exists():
        return resolved
    for fallback in (
        (REPO / "so101_gestures/gesture_dict/gesture_dict_v1.json").resolve(),
        (REPO.parent / "so101_gestures/gesture_dict/gesture_dict_v1.json").resolve(),
    ):
        if fallback.exists():
            return str(fallback)
    return resolved


def resolve_order_file(value: str, base: Path) -> Path:
    resolved = Path(resolve_path(value, base))
    if resolved.exists():
        return resolved
    if value != DEFAULT_ORDER_FILE:
        return resolved
    for fallback in (
        (REPO / "runs/experiments/intent_compare_v1/ab_play_order.txt").resolve(),
        (REPO / "omni_speech/infer/examples/experiments/intent_compare_v1/ab_play_order.txt").resolve(),
    ):
        if fallback.exists():
            return fallback
    return resolved


def load_schedule(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_command(schedule_path: Path, schedule: dict, args: argparse.Namespace) -> list[str]:
    base = schedule_path.parent
    gesture_plan_lines = resolve_path(schedule.get("gesture_plan_lines"), base)
    alignment_json = resolve_path(schedule.get("alignment_json"), base)
    slots_json = resolve_path(schedule.get("slots_json") or schedule.get("intent_anchor_slots_json"), base)
    audio_path = resolve_path(schedule.get("audio_path"), base)
    utterance_index = schedule.get("utterance_index", 0)

    if not gesture_plan_lines or not alignment_json or not slots_json:
        raise ValueError(f"Missing required paths in {schedule_path}")

    replay_script = Path(__file__).resolve().parent / "replay_gestures_with_audio.py"
    cmd = [
        sys.executable,
        str(replay_script),
        "--gesture-plan-lines",
        gesture_plan_lines,
        "--alignment-json",
        alignment_json,
        "--slots-json",
        slots_json,
        "--utterance-index",
        str(utterance_index),
    ]
    if args.gesture_dict:
        cmd.extend(["--gesture-dict", args.gesture_dict])
    if audio_path:
        cmd.extend(["--audio-path", audio_path])
    if args.dry_run:
        cmd.append("--dry-run")
    if args.no_audio:
        cmd.append("--no-audio")
    if args.robot_port:
        cmd.extend(["--robot-port", args.robot_port])
    if args.robot_id:
        cmd.extend(["--robot-id", args.robot_id])
    if args.use_degrees:
        cmd.append("--use-degrees")
    if args.hold:
        cmd.append("--hold")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay intent_compare_v1 in alternating A/B order.")
    parser.add_argument(
        "--order-file",
        default=DEFAULT_ORDER_FILE,
        help="Path to a newline-delimited list of schedule JSON files. Defaults to the canonical runs/experiments bundle.",
    )
    parser.add_argument(
        "--gesture-dict",
        default="so101_gestures/gesture_dict/gesture_dict_v1.json",
        help="Gesture dictionary JSON path.",
    )
    parser.add_argument("--robot-port", default=None, help="SO-101 serial port for real robot playback.")
    parser.add_argument("--robot-id", default="so101_follower", help="Robot id for connection.")
    parser.add_argument("--use-degrees", action="store_true", help="Send actions in degrees.")
    parser.add_argument("--hold", action="store_true", help="Keep the robot connected after replay.")
    parser.add_argument("--cooldown-seconds", type=float, default=0.0,
                        help="Sleep after each condition replay.")
    parser.add_argument("--dry-run", action="store_true", help="Print schedules only, no playback.")
    parser.add_argument("--no-audio", action="store_true", help="Do not play audio.")
    args = parser.parse_args()

    if args.gesture_dict:
        args.gesture_dict = resolve_gesture_dict(args.gesture_dict, REPO)

    order_path = resolve_order_file(args.order_file, REPO)
    if not order_path.exists():
        raise FileNotFoundError(f"Order file not found: {order_path}")

    for raw in order_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        schedule_path = Path(line)
        if not schedule_path.is_absolute():
            if line.startswith("omni_speech/") or line.startswith("./omni_speech/"):
                schedule_path = (REPO / schedule_path).resolve()
            else:
                schedule_path = (order_path.parent / schedule_path).resolve()
        schedule = load_schedule(schedule_path)
        cmd = build_command(schedule_path, schedule, args)
        subprocess.run(cmd, check=True)
        if args.cooldown_seconds and args.cooldown_seconds > 0:
            time.sleep(args.cooldown_seconds)


if __name__ == "__main__":
    main()
