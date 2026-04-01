#!/usr/bin/env python3
"""
Replay gesture trajectories in sync with LLaMA-Omni audio output.

Inputs:
- gesture_plan_lines.tsv: slot_id, gesture_id, params, why
- answer_alignment.json: word-level timing + audio path
- intent_anchor_slots.json: slot_id -> span indices / anchor timing
- gesture_dict_v1.json: gesture_id -> canonical trajectory
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


ACTION_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def parse_tsv_lines(path: Path) -> List[Dict[str, str]]:
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        slot_id = parts[0].strip()
        gesture_id = parts[1].strip()
        params = parts[2].strip()
        why = "\t".join(parts[3:]).strip()
        lines.append(
            {
                "slot_id": slot_id,
                "gesture_id": gesture_id,
                "params": params,
                "why": why,
            }
        )
    return lines


def parse_params(text: str) -> Dict[str, float]:
    text = (text or "").strip()
    if not text or text.lower() == "default":
        return {}
    out: Dict[str, float] = {}
    for part in text.split(";"):
        part = part.strip()
        if not part or "=" not in part:
            continue
        key, value = part.split("=", 1)
        key = key.strip().lower()
        try:
            out[key] = float(value.strip())
        except ValueError:
            continue
    return out


def load_alignment_words(alignment_path: Path, utterance_index: int) -> tuple[Dict[int, tuple[float, float]], str | None, float | None]:
    data = load_json(alignment_path)
    utterances = data.get("utterances") or []
    if not utterances:
        raise ValueError(f"No utterances in {alignment_path}")
    if utterance_index < 0 or utterance_index >= len(utterances):
        raise IndexError(f"utterance_index {utterance_index} out of range (0-{len(utterances)-1})")
    utt = utterances[utterance_index]
    word_times: Dict[int, tuple[float, float]] = {}
    for w in utt.get("words") or []:
        idx = w.get("index")
        start = w.get("start_ms")
        end = w.get("end_ms")
        if isinstance(idx, int) and isinstance(start, (int, float)) and isinstance(end, (int, float)):
            word_times[idx] = (float(start), float(end))
    audio = utt.get("audio") or {}
    audio_path = audio.get("path")
    duration_ms = audio.get("duration_ms")
    return word_times, audio_path, float(duration_ms) if isinstance(duration_ms, (int, float)) else None


def load_slots_map(slots_path: Path) -> Dict[str, Dict[str, Any]]:
    slots_obj = load_json(slots_path)
    slots = slots_obj.get("gesture_slots") or slots_obj.get("slots") or []
    out: Dict[str, Dict[str, Any]] = {}
    for slot in slots:
        slot_id = slot.get("slot_id")
        if slot_id:
            out[slot_id] = slot
    return out


def resolve_anchor_mid_ms(slot: Dict[str, Any], word_times: Dict[int, tuple[float, float]]) -> float | None:
    start_idx = slot.get("span_start_index")
    end_idx = slot.get("span_end_idx")
    if isinstance(start_idx, int) and isinstance(end_idx, int):
        start = word_times.get(start_idx)
        end = word_times.get(end_idx)
        if start and end:
            return (start[0] + end[1]) / 2.0
    start_ms = slot.get("anchor_start_ms")
    end_ms = slot.get("anchor_end_ms")
    if isinstance(start_ms, (int, float)) and isinstance(end_ms, (int, float)):
        return (float(start_ms) + float(end_ms)) / 2.0
    return None


def pick_variant(entry: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    variants = entry.get("variants") or {}
    if not variants:
        return "default", {}
    for name in ("normal", "soft"):
        if name in variants:
            return name, variants[name]
    first_name = next(iter(variants))
    return first_name, variants[first_name]


def _dedupe_paths(paths: List[Path]) -> List[Path]:
    out: List[Path] = []
    seen = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def resolve_repo_path(value: str, base: Path = REPO) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def iter_canonical_path_candidates(gesture_dict_path: Path, canonical_value: str) -> List[Path]:
    raw = Path(canonical_value).expanduser()
    base_root = gesture_dict_path.parent.parent
    rel_candidates: List[Path] = []
    abs_candidates: List[Path] = []

    if raw.is_absolute():
        abs_candidates.append(raw)
        parts = list(raw.parts)
        if "so101_gestures" in parts:
            idx = parts.index("so101_gestures")
            rel_candidates.append(Path(*parts[idx + 1:]))
        if "canonical_trajectories" in parts:
            idx = parts.index("canonical_trajectories")
            rel_candidates.append(Path(*parts[idx:]))
    else:
        rel_candidates.append(raw)
        if raw.parts and raw.parts[0] == "so101_gestures":
            rel_candidates.append(Path(*raw.parts[1:]))

    candidates = list(abs_candidates)
    for rel in rel_candidates:
        candidates.append((base_root / rel).resolve())
        candidates.append((REPO / rel).resolve())
        candidates.append((REPO.parent / rel).resolve())
        if rel.parts and rel.parts[0] == "canonical_trajectories":
            candidates.append((REPO / "so101_gestures" / rel).resolve())
            candidates.append((REPO.parent / "so101_gestures" / rel).resolve())
    return _dedupe_paths(candidates)


def resolve_canonical_path(gesture_dict_path: Path, canonical_rel: str) -> Path:
    candidates = iter_canonical_path_candidates(gesture_dict_path, canonical_rel)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if candidates:
        return candidates[0]
    return (gesture_dict_path.parent.parent / canonical_rel).resolve()


def load_trajectory(npz_path: Path) -> tuple[np.ndarray, float]:
    data = np.load(npz_path)
    actions = data["action"]
    fps = float(data.get("fps", 30))
    if fps <= 0:
        fps = 30.0
    return actions, fps


def compute_initial_pose(gesture_dict: Dict[str, Any], gesture_dict_path: Path) -> np.ndarray | None:
    poses = []
    for entry in gesture_dict.values():
        if not isinstance(entry, dict):
            continue
        _variant_name, variant = pick_variant(entry)
        canonical_rel = variant.get("canonical") if isinstance(variant, dict) else None
        if not canonical_rel:
            continue
        canonical_path = resolve_canonical_path(gesture_dict_path, canonical_rel)
        if not canonical_path.exists():
            continue
        try:
            actions, _fps = load_trajectory(canonical_path)
        except Exception:
            continue
        if actions.size == 0:
            continue
        poses.append(actions[0])
        poses.append(actions[-1])
    if not poses:
        return None
    stack = np.stack(poses, axis=0)
    return np.median(stack, axis=0)


def compute_duration_s(actions: np.ndarray, fps: float) -> float:
    if actions.size == 0:
        return 0.0
    return len(actions) / fps


def start_audio_playback(audio_path: Path) -> subprocess.Popen | None:
    if not audio_path.exists():
        print(f"[warn] audio not found: {audio_path}")
        return None
    if shutil.which("ffplay"):
        cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(audio_path)]
        return subprocess.Popen(cmd)
    if shutil.which("aplay"):
        cmd = ["aplay", str(audio_path)]
        return subprocess.Popen(cmd)
    print("[warn] ffplay/aplay not found; audio playback skipped.")
    return None


def scale_actions(actions: np.ndarray, amplitude: float | None) -> np.ndarray:
    if amplitude is None:
        return actions
    if actions.size == 0:
        return actions
    base = actions[0]
    return base + (actions - base) * amplitude


def play_trajectory(actions: np.ndarray, fps: float, speed: float, amplitude: float | None, send_action) -> None:
    if actions.size == 0:
        return
    speed = speed if speed > 0 else 1.0
    frame_dt = (1.0 / fps) / speed
    scaled = scale_actions(actions, amplitude)
    t0 = time.perf_counter()
    for idx, action in enumerate(scaled):
        send_action(action)
        target = t0 + (idx + 1) * frame_dt
        now = time.perf_counter()
        sleep_s = target - now
        if sleep_s > 0:
            time.sleep(sleep_s)


def build_schedule(
    gesture_plan_lines: Iterable[Dict[str, str]],
    slots_map: Dict[str, Dict[str, Any]],
    word_times: Dict[int, tuple[float, float]],
    gesture_dict: Dict[str, Any],
    gesture_dict_path: Path,
) -> List[Dict[str, Any]]:
    schedule: List[Dict[str, Any]] = []
    for line in gesture_plan_lines:
        slot_id = line["slot_id"]
        gesture_id = line["gesture_id"]
        if not gesture_id or gesture_id.upper() == "NONE":
            continue
        slot = slots_map.get(slot_id)
        if not slot:
            print(f"[warn] slot not found: {slot_id}")
            continue
        planned_start_ms = slot.get("gesture_start_ms")
        planned_end_ms = slot.get("gesture_end_ms")
        anchor_mid_ms = resolve_anchor_mid_ms(slot, word_times)
        if planned_start_ms is None and anchor_mid_ms is None:
            print(f"[warn] anchor time not found for slot {slot_id}")
            continue
        entry = gesture_dict.get(gesture_id)
        if not entry:
            print(f"[warn] gesture_id not in dictionary: {gesture_id}")
            continue
        variant_name, variant = pick_variant(entry)
        canonical_rel = variant.get("canonical")
        if not canonical_rel:
            print(f"[warn] canonical path missing for {gesture_id}:{variant_name}")
            continue
        canonical_path = resolve_canonical_path(gesture_dict_path, canonical_rel)
        if not canonical_path.exists():
            print(f"[warn] canonical file missing: {canonical_path}")
            continue
        params = parse_params(line.get("params") or "")
        speed = float(params.get("speed", 1.0))
        amplitude = params.get("amplitude")
        reps = int(params.get("reps", 1))
        actions, fps = load_trajectory(canonical_path)
        duration_s = compute_duration_s(actions, fps)
        if speed > 0:
            duration_s = duration_s / speed
        duration_ms = duration_s * 1000.0
        start_ms = None
        if isinstance(planned_start_ms, (int, float)):
            start_ms = float(planned_start_ms)
        else:
            start_ms = max(0.0, float(anchor_mid_ms) - duration_ms / 2.0)
        for rep in range(max(1, reps)):
            schedule.append(
                {
                    "slot_id": slot_id,
                    "gesture_id": gesture_id,
                    "canonical_path": canonical_path,
                    "actions": actions,
                    "fps": fps,
                    "speed": speed,
                    "amplitude": float(amplitude) if amplitude is not None else None,
                    "start_ms": start_ms + rep * duration_ms,
                    "duration_ms": duration_ms,
                }
            )
    return sorted(schedule, key=lambda item: item["start_ms"])


def run_once(
    args,
    gesture_plan_path: Path,
    alignment_path: Path,
    slots_path: Path,
    gesture_dict_path: Path,
    gesture_dict: Dict[str, Any],
    send_action,
) -> None:
    gesture_plan_lines = parse_tsv_lines(gesture_plan_path) if gesture_plan_path.exists() else []
    word_times: Dict[int, tuple[float, float]] = {}
    audio_from_alignment: str | None = None
    if alignment_path.exists():
        try:
            word_times, audio_from_alignment, _ = load_alignment_words(alignment_path, args.utterance_index)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to load alignment ({exc}); gestures disabled.")
    else:
        print(f"[warn] alignment json not found: {alignment_path}")

    schedule: List[Dict[str, Any]] = []
    if gesture_plan_lines and word_times and slots_path.exists():
        try:
            slots_map = load_slots_map(slots_path)
            schedule = build_schedule(gesture_plan_lines, slots_map, word_times, gesture_dict, gesture_dict_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] failed to build schedule ({exc}); gestures disabled.")
    elif gesture_plan_lines and not slots_path.exists():
        print(f"[warn] slots json not found: {slots_path}")

    if not schedule and gesture_plan_lines:
        print("[warn] no scheduled gestures found.")

    audio_path = Path(args.audio_path) if args.audio_path else (Path(audio_from_alignment) if audio_from_alignment else None)
    schedule_path = Path(args.schedule_json) if args.schedule_json else gesture_plan_path.with_suffix(".schedule.json")
    schedule_payload = {
        "gesture_plan_lines": str(gesture_plan_path),
        "alignment_json": str(alignment_path),
        "intent_anchor_slots_json": str(slots_path),
        "utterance_index": args.utterance_index,
        "audio_path": str(audio_path) if audio_path else None,
        "schedule": [
            {
                "slot_id": item.get("slot_id"),
                "gesture_id": item.get("gesture_id"),
                "canonical_path": str(item.get("canonical_path")) if item.get("canonical_path") else None,
                "start_ms": item.get("start_ms"),
                "duration_ms": item.get("duration_ms"),
                "fps": item.get("fps"),
                "speed": item.get("speed"),
                "amplitude": item.get("amplitude"),
            }
            for item in schedule
        ],
    }
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    schedule_path.write_text(json.dumps(schedule_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    for item in schedule:
        print(
            f"[schedule] {item['slot_id']} {item['gesture_id']} "
            f"start_ms={item['start_ms']:.1f} duration_ms={item['duration_ms']:.1f}"
        )

    if args.dry_run:
        return
    if not schedule:
        if audio_path and not args.no_audio:
            proc = start_audio_playback(audio_path)
            if proc is not None:
                proc.wait()
        return

    if audio_path and not args.no_audio:
        _ = start_audio_playback(audio_path)
        t0 = time.perf_counter()
    else:
        t0 = time.perf_counter()

    for item in schedule:
        now = time.perf_counter()
        wait_s = (item["start_ms"] / 1000.0) - (now - t0)
        if wait_s > 0:
            time.sleep(wait_s)
        play_trajectory(
            item["actions"],
            item["fps"],
            item["speed"],
            item["amplitude"],
            send_action,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gesture-plan-lines", default="runs/demo/gesture_plan_lines.tsv",
                    help="Gesture-Plan output TSV (slot_id, gesture_id, params, why).")
    ap.add_argument("--alignment-json", default="runs/demo/answer_alignment.json",
                    help="answer_alignment.json with word timings and audio path.")
    ap.add_argument("--slots-json", default="runs/demo/intent_anchor_slots.json",
                    help="Intent-Anchor slots JSON (span_start_index / span_end_idx).")
    ap.add_argument("--gesture-dict", default="so101_gestures/gesture_dict/gesture_dict_v1.json",
                    help="Gesture dictionary JSON path.")
    ap.add_argument("--utterance-index", type=int, default=0)
    ap.add_argument("--audio-path", default=None, help="Override audio wav path.")
    ap.add_argument("--dry-run", action="store_true", help="Print schedule only, no playback.")
    ap.add_argument("--no-audio", action="store_true", help="Do not play audio.")
    ap.add_argument("--schedule-json", default=None,
                    help="Write the final playback schedule JSON (default: <gesture_plan_lines>.schedule.json).")
    ap.add_argument("--robot-port", default=None, help="SO-101 serial port for real robot playback.")
    ap.add_argument("--robot-id", default="so101_follower", help="Robot id for connection.")
    ap.add_argument("--use-degrees", action="store_true", help="Send actions in degrees.")
    ap.add_argument("--hold", action="store_true",
                    help="Keep the robot connected after replay until interrupted.")
    ap.add_argument("--watch", action="store_true",
                    help="Watch --turn-file for updates and replay each turn.")
    ap.add_argument("--turn-file", default=None,
                    help="Turn marker file path for --watch.")
    ap.add_argument("--watch-interval", type=float, default=0.2,
                    help="Polling interval for --watch.")
    ap.add_argument("--watch-turns", type=int, default=None,
                    help="Stop after this many turns in --watch mode.")
    args = ap.parse_args()

    gesture_plan_path = resolve_repo_path(args.gesture_plan_lines)
    alignment_path = resolve_repo_path(args.alignment_json)
    slots_path = resolve_repo_path(args.slots_json)
    gesture_dict_path = resolve_repo_path(args.gesture_dict)
    gesture_dict = load_json(gesture_dict_path)

    send_action = None
    robot = None
    if args.robot_port:
        try:
            from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig

            robot_config = SO101FollowerConfig(
                port=args.robot_port,
                id=args.robot_id,
                use_degrees=args.use_degrees,
                disable_torque_on_disconnect=False,
            )
            robot = SO101Follower(robot_config)
            robot.connect()

            def send_action(action_row: np.ndarray) -> None:
                action_dict = {name: float(action_row[i]) for i, name in enumerate(ACTION_NAMES)}
                robot.send_action(action_dict)

        except Exception as exc:  # noqa: BLE001
            print(f"[warn] robot init failed ({exc}); running without robot.")

    if send_action is None:

        def send_action(action_row: np.ndarray) -> None:
            _ = action_row

    if send_action is None:

        def send_action(action_row: np.ndarray) -> None:
            _ = action_row

    if robot:
        init_pose = compute_initial_pose(gesture_dict, gesture_dict_path)
        if init_pose is not None:
            send_action(init_pose)
            time.sleep(0.5)
        else:
            print("[warn] initial pose not available; skipping init pose.")

    def read_turn_id(path: Path) -> int | None:
        try:
            raw = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            return None

    try:
        if args.watch:
            if not args.turn_file:
                raise ValueError("--turn-file is required for --watch.")
            turn_path = Path(args.turn_file).expanduser()
            last_turn = None
            processed = 0
            while True:
                if args.watch_turns is not None and processed >= args.watch_turns:
                    break
                turn_id = read_turn_id(turn_path)
                if turn_id is None or turn_id == last_turn:
                    time.sleep(args.watch_interval)
                    continue
                last_turn = turn_id
                processed += 1
                run_once(
                    args,
                    gesture_plan_path,
                    alignment_path,
                    slots_path,
                    gesture_dict_path,
                    gesture_dict,
                    send_action,
                )
        else:
            run_once(
                args,
                gesture_plan_path,
                alignment_path,
                slots_path,
                gesture_dict_path,
                gesture_dict,
                send_action,
            )
            if robot and args.hold:
                print("[hold] robot connected; press Ctrl+C to disconnect.")
                while True:
                    time.sleep(0.5)
    except KeyboardInterrupt:
        print("[stop] interrupted.")
    finally:
        if robot:
            robot.disconnect()


if __name__ == "__main__":
    main()
