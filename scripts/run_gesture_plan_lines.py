#!/usr/bin/env python3
"""
Gesture-Plan (gesture selector) runner that emits tab-separated lines per slot.

Consumes Intent-Anchor word-only output (gesture_slots / slots) and a gesture dictionary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


PROMPT_TEMPLATE = """あなたは Gesture-Plan（Gesture Selector）です。
入力の gesture_dictionary（利用可能なジェスチャ一覧）から、各スロットに最適な gesture_id と実行パラメータを割り当ててください。
判断は anchor_text の意味（要点・転換・列挙・強調・結論）を最優先にし、辞書にない gesture_id は絶対に出さないでください。

出力は「行」だけ（前後に説明文は書かない）。
各行は必ず次の形式：
<gesture_id>\\t<params>\\t<why>
スロット数は n={slot_count} です。[slots] に書かれた順番のまま、上記の形式の行を必ず n 回だけ出力してください。

ルール：
- gesture_id は gesture_dictionary にあるIDのみ。ジェスチャ不要なら NONE。
- params は "k=v;k=v;..." 形式。未指定は "default" と書く。
  - speed: 実行速度(defaultは1.0)
  - amplitude: 動作の振幅(defaultは1.0)
- why は短く1文（意味に基づく理由）。
- 上の形式以外の出力を認めない

[utterance]
{utterance_text}

[gesture_dictionary]
{gesture_dictionary}

[slots]
{slots}
"""


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sanitize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    text = text.replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return " ".join(text.split())


def fmt_num(value: Any) -> str:
    if value is None:
        return "?"
    if isinstance(value, (int, float)):
        if abs(value - round(value)) < 1e-6:
            return str(int(round(value)))
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def mid_from_value(raw: Any) -> str:
    if raw is None:
        return "unknown"
    if isinstance(raw, (int, float)):
        return fmt_num(raw)
    if isinstance(raw, (list, tuple)):
        nums = [to_float(v) for v in raw]
        nums = [v for v in nums if v is not None]
        if not nums:
            return "unknown"
        mid = (nums[0] + nums[-1]) / 2.0 if len(nums) > 1 else nums[0]
        return fmt_num(mid)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return "unknown"
        if "-" in text:
            parts = [p for p in text.split("-") if p]
            nums = [to_float(p) for p in parts]
            nums = [v for v in nums if v is not None]
            if nums:
                return fmt_num((nums[0] + nums[-1]) / 2.0)
            return sanitize_text(raw)
        num = to_float(text)
        return fmt_num(num) if num is not None else sanitize_text(raw)
    return sanitize_text(raw)


def mid_from_pair(start: Any, end: Any, fallback: Any | None = None) -> str:
    start_f = to_float(start)
    end_f = to_float(end)
    if start_f is not None and end_f is not None:
        return fmt_num((start_f + end_f) / 2.0)
    if start_f is not None:
        return fmt_num(start_f)
    if end_f is not None:
        return fmt_num(end_f)
    if fallback is not None:
        return mid_from_value(fallback)
    return "unknown"


def extract_slots(slots_obj: Any) -> List[Dict[str, Any]]:
    if isinstance(slots_obj, list):
        return [s for s in slots_obj if isinstance(s, dict)]
    if isinstance(slots_obj, dict):
        for key in ("gesture_slots", "slots", "intent_anchor_slots"):
            slots = slots_obj.get(key)
            if isinstance(slots, list):
                return [s for s in slots if isinstance(s, dict)]
    return []


def slot_time_range(slot: Dict[str, Any]) -> str:
    if "start_end_ms" in slot:
        return mid_from_value(slot.get("start_end_ms"))
    onset = slot.get("onset_ms")
    peak = slot.get("peak_ms")
    offset = slot.get("offset_ms")
    if onset is not None or peak is not None or offset is not None:
        return mid_from_pair(onset, offset, fallback=peak)
    start = slot.get("anchor_start_ms") or slot.get("start_ms")
    end = slot.get("anchor_end_ms") or slot.get("end_ms")
    return mid_from_pair(start, end)


def render_slots(slots: Iterable[Dict[str, Any]]) -> str:
    lines = []
    for idx, slot in enumerate(slots, start=1):
        slot_id = slot.get("slot_id") or slot.get("id") or f"slot_{idx}"
        anchor_text = sanitize_text(slot.get("anchor_text") or slot.get("anchor") or "")
        reason = sanitize_text(
            slot.get("reason")
            or slot.get("slot_reason")
            or slot.get("role")
            or ""
        )
        start_end_ms = slot_time_range(slot)
        line = (
            f"{slot_id}\t"
            f"anchor_text=\"{anchor_text}\"\t"
            f"start_end_ms={start_end_ms}\t"
            f"slot_reason=\"{reason}\""
        )
        lines.append(line)
    return "\n".join(lines)


def format_range(value: Any) -> str:
    if not isinstance(value, list) or len(value) != 2:
        return "n/a"
    return f"{fmt_num(value[0])}-{fmt_num(value[1])}"


def render_gesture_dict(gesture_dict: Dict[str, Any]) -> str:
    lines = []
    for gesture_id in sorted(gesture_dict.keys()):
        entry = gesture_dict.get(gesture_id, {})
        desc = sanitize_text(entry.get("llm_description") or entry.get("description") or entry.get("notes") or "")
        gesture_type = entry.get("gesture_type") or ""
        constraints = entry.get("slot_constraints") or {}
        preferred = ",".join(constraints.get("preferred_roles") or [])
        compatible = ",".join(constraints.get("compatible_roles") or [])
        incompatible = ",".join(constraints.get("incompatible_roles") or [])
        tags = ";".join(
            part
            for part in (
                f"type={gesture_type}" if gesture_type else "",
                f"preferred={preferred}" if preferred else "",
                f"compatible={compatible}" if compatible else "",
                f"incompatible={incompatible}" if incompatible else "",
            )
            if part
        )
        variant_chunks = []
        for vname, variant in (entry.get("variants") or {}).items():
            v_parts = []
            if "default_duration_s" in variant:
                v_parts.append(f"default_duration_s={fmt_num(variant.get('default_duration_s'))}")
            if v_parts:
                variant_chunks.append(f"{vname}({';'.join(v_parts)})")
        params = " / ".join(variant_chunks) if variant_chunks else "n/a"
        lines.append(
            f"{gesture_id} | {desc} | {tags} | variants={params}"
        )
    return "\n".join(lines)


def build_prompt(
    gesture_dict: Dict[str, Any],
    slots: List[Dict[str, Any]],
    utterance_text: str | None = None,
) -> str:
    gesture_blob = render_gesture_dict(gesture_dict)
    slots_blob = render_slots(slots)
    return PROMPT_TEMPLATE.format(
        utterance_text=utterance_text or "",
        gesture_dictionary=gesture_blob,
        slots=slots_blob,
        slot_count=len(slots),
    )


def normalize_output(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    if any(line.startswith("```") for line in lines):
        lines = [line for line in lines if not line.startswith("```")]
    tab_lines = [line for line in lines if line.count("\t") >= 2]
    if tab_lines:
        return "\n".join(tab_lines)
    return "\n".join(lines)


def parse_gesture_lines(text: str, gesture_dict: Dict[str, Any]) -> List[tuple[str, str, str]]:
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        gesture_id = parts[0].strip()
        if not gesture_id:
            continue
        if gesture_id.upper() == "NONE":
            gesture_id = "NONE"
        elif gesture_id not in gesture_dict:
            continue
        params = parts[1].strip() or "default"
        why = "\t".join(parts[2:]).strip() or "Reason: n/a"
        lines.append((gesture_id, params, why))
    return lines


def attach_slot_ids(lines: List[tuple[str, str, str]], slots: List[Dict[str, Any]]) -> str:
    slot_count = len(slots)
    if len(lines) < slot_count:
        print(f"[warn] Gesture-Plan returned {len(lines)} lines for {slot_count} slots; filling with NONE.")
    elif len(lines) > slot_count:
        print(f"[warn] Gesture-Plan returned {len(lines)} lines for {slot_count} slots; truncating extras.")
    output_lines = []
    for idx, slot in enumerate(slots, start=1):
        slot_id = slot.get("slot_id") or slot.get("id") or f"slot_{idx}"
        if idx - 1 < len(lines):
            gesture_id, params, why = lines[idx - 1]
        else:
            gesture_id, params, why = "NONE", "default", "Reason: missing output"
        output_lines.append(f"{slot_id}\t{gesture_id}\t{params}\t{why}")
    return "\n".join(output_lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots-json", default="runs/demo/intent_anchor_slots.json",
                    help="Intent-Anchor word-only output JSON (gesture_slots or slots).")
    ap.add_argument("--gesture-dict", default="so101_gestures/gesture_dict/gesture_dict_v1.json",
                    help="Gesture dictionary JSON path.")
    ap.add_argument("--output", default=None, help="Where to save Gesture-Plan output lines. Prints to stdout if omitted.")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0, help="Used only when --do-sample is set.")
    ap.add_argument("--top-p", type=float, default=0.9, help="Used only when --do-sample is set.")
    ap.add_argument("--do-sample", action="store_true",
                    help="Use sampling (top-p, temperature). Default is greedy decoding.")
    args = ap.parse_args()

    slots_path = Path(args.slots_json)
    gesture_dict_path = Path(args.gesture_dict)
    if not slots_path.exists():
        raise FileNotFoundError(f"Slots JSON not found: {slots_path}")
    if not gesture_dict_path.exists():
        raise FileNotFoundError(f"Gesture dict not found: {gesture_dict_path}")

    slots_obj = load_json(slots_path)
    slots = extract_slots(slots_obj)
    if not slots:
        raise ValueError(f"No slots found in {slots_path}")

    gesture_dict = load_json(gesture_dict_path)
    if not isinstance(gesture_dict, dict):
        raise ValueError(f"Gesture dict must be a JSON object: {gesture_dict_path}")

    prompt = build_prompt(gesture_dict, slots)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
    )
    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
    }
    if args.do_sample:
        generation_kwargs.update(
            temperature=args.temperature,
            top_p=args.top_p,
        )
    else:
        generation_kwargs.update(
            temperature=1.0,
            top_p=1.0,
        )

    result = generator(prompt, **generation_kwargs)[0]["generated_text"]
    output_text = normalize_output(result)
    parsed_lines = parse_gesture_lines(output_text, gesture_dict)
    output_text = attach_slot_ids(parsed_lines, slots)
    if args.output:
        Path(args.output).write_text(output_text, encoding="utf-8")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
