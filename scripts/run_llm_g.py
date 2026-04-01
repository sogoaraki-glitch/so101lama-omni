#!/usr/bin/env python3
"""
LLM-G (gesture pattern generator) runner.

Takes Intent-Anchor output JSON and queries ChatGPT (chatgpt5.1thinking placeholder) via OpenAI API
to convert gesture intents into executable gesture presets.
"""

import argparse
import json
from pathlib import Path

from openai import OpenAI

SYSTEM_PROMPT = """You are an expert in human-robot interaction and gesture design.

Robot:
- A 5-DOF robot arm similar to SO-101.
- Joints: base_yaw, shoulder_pitch, elbow_pitch, wrist_pitch, wrist_roll.
- The arm is mounted in front of the user, roughly at chest height.
- It cannot move the torso or head; only the arm and wrist.

Task:
Given:
- The spoken utterance text.
- The dialogue context (who is talking to whom, situation, emotional tone).
- A list of "gesture slots" with onset_ms, peak_ms, offset_ms and a role label,

you must design, for EACH slot, a detailed description of how the robot arm should move.

Important:
- Do NOT talk about "function names", "IDs", or "the dictionary".
  Just describe the gesture as a human-level recipe.
- For each slot, describe:
  1) communicative intention (e.g., offering help, asking a question),
  2) overall style (big/small, calm/energetic),
  3) movement phases:
     - preparation (onset to just before peak),
     - stroke (around peak),
     - retraction (peak to offset),
  4) approximate direction and amplitude of each joint,
  5) recommended amplitude_scale (0.6–1.4) and speed_scale (0.8–1.3).

Format:
- For each gesture slot, write a markdown section:

### Slot <slot_id>: <short human-readable name in English>

- Role: <role>
- Time: onset=<...>ms, peak=<...>ms, offset=<...>ms
- Communicative intention:
  - ...
- Detailed movement description:
  - Preparation:
    - ...
  - Stroke:
    - ...
  - Retraction:
    - ...
- Implementation hints:
  - Joint usage and relative ranges:
    - base_yaw: ...
    - shoulder_pitch: ...
    - elbow_pitch: ...
    - wrist_pitch: ...
    - wrist_roll: ...
- Suggested amplitude_scale: [min, max]
- Suggested speed_scale: [min, max]

Do NOT output any JSON. Use only markdown and natural language as described.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan-json", required=True, help="Path to Intent-Anchor output JSON (gesture plan).")
    ap.add_argument("--output", help="Path to save LLM-G markdown output. Prints to stdout if omitted.")
    ap.add_argument("--model", default="chatgpt-5.1-thinking", help="OpenAI model name for LLM-G.")
    ap.add_argument("--temperature", type=float, default=0.3)
    args = ap.parse_args()

    plan = Path(args.plan_json).read_text(encoding="utf-8")

    client = OpenAI()
    response = client.responses.create(
        model=args.model,
        temperature=args.temperature,
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    "Design gestures for each slot using markdown as described. "
                    "Here is the gesture slot plan:\n\n" + plan
                ),
            },
        ],
    )

    output_text = response.output[0].content[0].text

    if args.output:
        Path(args.output).write_text(output_text, encoding="utf-8")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
