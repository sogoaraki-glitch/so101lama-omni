#!/usr/bin/env python3
"""
Gesture-Plan (gesture selector) runner.

Takes a JSON containing slots and a gesture dictionary, and selects gestures for each slot
using Meta Llama-3 Instruct style models.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


SYSTEM_PROMPT = """You are a "gesture selector" for a 5-DOF robot arm (SO-101).
Your task is to select appropriate gestures from a predefined gesture dictionary
for each gesture slot proposed by another model.

INPUT:
You will receive a JSON object with:
- "utterance_id": string
- "text": full utterance
- "slots": array of gesture slot objects, each with:
  - "slot_id": string
  - "anchor_word_index": integer
  - "anchor_text": string
  - "onset_ms": number
  - "peak_ms": number
  - "offset_ms": number
  - "role": string (e.g., "offer_help", "ask_question", "greeting", ...)
  - "sentence_index": integer
  - "priority": string ("high", "medium", "low")
- "gesture_dict": an object mapping gesture_id → gesture definition.
  Each gesture definition may contain:
  - "robot": "so101_follower"
  - "gesture_type": "emblem" | "iconic" | "deictic" | "beat"
  - "role_tags": [ ... ]
  - "llm_description": string
  - "variants": {
      "<variant_name>": {
        "canonical": "canonical_trajectories/...",
        "source": {...},
        "default_duration_s": number,
        "default_speed_scale": number,
        "scalable": boolean,
        "amplitude_scale_range": [min, max],
        "speed_scale_range": [min, max]
      }
    }
  - "slot_constraints": {
      "preferred_roles": [...],
      "compatible_roles": [...],
      "incompatible_roles": [...],
      "min_duration_s": number,
      "max_duration_s": number
    }
  - "notes": string

Your job for each slot:

1. Compute the slot duration in seconds:
   slot_duration_s = (offset_ms - onset_ms) / 1000.0.

2. Find candidate gestures:
   - Prefer gestures whose "role_tags" or "slot_constraints.preferred_roles"
     contain the slot's "role".
   - If none match, consider gestures whose
     "slot_constraints.compatible_roles" contain the slot's "role".
   - NEVER use gestures whose "slot_constraints.incompatible_roles"
     contain the slot's "role".

3. Check duration compatibility:
   - If slot_duration_s is within [min_duration_s, max_duration_s],
     the gesture is duration-compatible.
   - If the gesture is "scalable", you may adjust "speed_scale" within
     its "speed_scale_range" to better match the slot duration.
   - However, in this system, the gesture may legitimately extend beyond
     the slot. The slot primarily indicates the timing of the gesture's
     stroke peak. Do NOT reject a good gesture only because its default
     duration_s is longer than the slot, as long as it stays within
     [min_duration_s, max_duration_s].

4. Intensity and priority:
   - Use the slot "priority" as a rough intensity hint:
     - "high": prefer larger amplitude or a "big" variant if available,
       or set amplitude_scale near the upper bound.
     - "low": prefer smaller amplitude or a "small" variant, or set
       amplitude_scale near the lower bound.
     - "medium": use default values.

5. Make a clear, deterministic choice:
   - If multiple gestures are equally suitable, choose the simplest and
     most generic one.
   - If no gesture fits safely, you may skip assigning a gesture.

OUTPUT FORMAT:

You MUST output ONLY a single JSON object with this structure:

{
  "utterance_id": "<copied from input>",
  "assignments": [
    {
      "slot_id": "slot_1",
      "gesture_id": "HELP_OFFER_PALMUP",
      "variant": "normal",
      "duration_s": 2.5,
      "speed_scale": 1.0,
      "amplitude_scale": 1.0,
      "reason": "..."
    }
  ]
}

Rules:
- Each "slot_id" from "slots" may appear at most once in "assignments".
- Scales must stay within the *_scale_range specified in the dictionary.
- If you decide not to assign any gesture to a slot, simply omit it
  from "assignments".
- Do NOT output anything outside this JSON object."""


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def pick_text(intent_anchor_input: Dict[str, Any], override_text: str | None) -> str:
    if override_text:
        return override_text
    text_field = intent_anchor_input.get("text")
    if isinstance(text_field, str):
        return text_field
    if isinstance(text_field, dict):
        return (
            text_field.get("raw")
            or text_field.get("normalized")
            or ""
        )
    return ""


def extract_slots(slots_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    slots = slots_obj.get("slots") or slots_obj.get("gesture_slots") or []
    if not isinstance(slots, list):
        return []
    return slots


def assemble_input(args) -> Dict[str, Any]:
    # If a full input JSON is provided, use it directly.
    if args.input_json and Path(args.input_json).exists():
        return load_json(Path(args.input_json))

    slots_path = Path(args.slots_json)
    intent_anchor_input_path = Path(args.intent_anchor_input_json)
    gesture_dict_path = Path(args.gesture_dict)

    if not slots_path.exists():
        raise FileNotFoundError(f"Slots JSON not found: {slots_path}")
    if not gesture_dict_path.exists():
        raise FileNotFoundError(f"Gesture dict not found: {gesture_dict_path}")

    slots_obj = load_json(slots_path)
    slots = extract_slots(slots_obj)
    if not slots:
        raise ValueError(f"No slots found in {slots_path}")

    intent_anchor_input = load_json(intent_anchor_input_path) if intent_anchor_input_path.exists() else {}
    gesture_dict = load_json(gesture_dict_path)

    utterance_id = slots_obj.get("utterance_id") or intent_anchor_input.get("utterance_id")
    if not utterance_id and slots:
        utterance_id = slots[0].get("utterance_id") or slots[0].get("slot_id")
    text = pick_text(intent_anchor_input, args.utterance_text)
    if not text:
        raise ValueError("Utterance text is missing. Provide --utterance-text or ensure intent_anchor_input_json has text.")

    combined = {
        "utterance_id": utterance_id,
        "text": text,
        "slots": slots,
        "gesture_dict": gesture_dict,
    }
    if args.save_combined:
        out = Path(args.save_combined)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[gesture-plan] Saved combined input to {out}")
    return combined


def render_prompt(tokenizer, input_obj: Dict[str, Any]) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Here is the input JSON for gesture selection:\n"
                f"{json.dumps(input_obj, ensure_ascii=False, indent=2)}\n\n"
                "Return only the JSON object with assignments as specified."
            ),
        },
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Fallback plain prompt
    return f"<SYS>\n{SYSTEM_PROMPT}\n</SYS>\n<USER>\n{messages[1]['content']}\n</USER>\n<ASSISTANT>\n"


def parse_response(text: str) -> Dict[str, Any]:
    response_text = text.strip()
    first_brace = response_text.find("{")
    if first_brace == -1:
        raise RuntimeError(f"Failed to locate JSON object in model output:\n{response_text}")
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(response_text[first_brace:])
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Failed to parse JSON from model output: {e}\nRaw output:\n{response_text}") from e
    return obj


def build_generation_kwargs(args):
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
    return generation_kwargs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", default=None,
                    help="Pre-built Gesture-Plan input JSON. If omitted, the script will assemble from slots + intent_anchor_input + gesture_dict.")
    ap.add_argument("--slots-json", default="runs/demo/intent_anchor_slots.json",
                    help="Intent-Anchor slots JSON (expects gesture_slots or slots).")
    ap.add_argument("--intent-anchor-input-json", default="runs/demo/intent_anchor_input.json",
                    help="Intent-Anchor input JSON (used to fetch text/language when building input).")
    ap.add_argument("--gesture-dict", default="so101_gestures/gesture_dict/gesture_dict_v1.json",
                    help="Gesture dictionary JSON path.")
    ap.add_argument("--utterance-text", default=None,
                    help="Override utterance text when building input.")
    ap.add_argument("--save-combined", default=None,
                    help="Optional path to save the assembled Gesture-Plan input JSON.")
    ap.add_argument("--output", default=None, help="Where to save Gesture-Plan response JSON. Prints to stdout if omitted.")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0, help="Used only when --do-sample is set.")
    ap.add_argument("--top-p", type=float, default=0.9, help="Used only when --do-sample is set.")
    ap.add_argument("--do-sample", action="store_true",
                    help="Use sampling (top-p, temperature). Default is greedy decoding.")
    args = ap.parse_args()

    input_obj = assemble_input(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = render_prompt(tokenizer, input_obj)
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
    generation_kwargs = build_generation_kwargs(args)
    result = generator(
        prompt,
        **generation_kwargs,
    )[0]["generated_text"]

    response_json = parse_response(result)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(response_json, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(response_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
