#!/usr/bin/env python3
"""
Prepare a compact JSON for Intent-Anchor from answer_alignment.json.

Input: answer_alignment-style JSON (contains utterances, words, silences, etc.)
Output: one JSON object with only the fields Intent-Anchor needs:
{
  "utterance_id": ...,
  "text": ...,
  "language": ...,
  "total_duration_ms": ...,
  "words": [
    {"index": int, "text": str, "start_ms": float, "end_ms": float,
     "prosody": {"mean_f0_hz": float|None, "mean_energy_db": float|None,
                 "pre_pause_ms": float|None, "post_pause_ms": float|None}}
  ],
  "silences": [{"start_ms": float, "end_ms": float, "dur_ms": float, "type": str|None}]
}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Convert answer_alignment.json to a compact Intent-Anchor input JSON.")
    ap.add_argument("--input", required=True, help="Path to answer_alignment.json (or similar).")
    ap.add_argument("--utterance-index", type=int, default=0, help="Which utterance to export (default: 0).")
    ap.add_argument("--output", help="Where to write the compact JSON. If omitted, prints to stdout.")
    ap.add_argument("--fill-pauses-from-silences", action="store_true",
                    help="If pre/post pause are missing, derive from silences and fill them.")
    return ap.parse_args()


def derive_pauses(words, silences):
    """Fill pre/post pause if not set, based on silences around word boundaries."""
    # Build quick lookup by end time and start time
    # Expect silences sorted by start_ms
    silences = sorted(silences, key=lambda s: s.get("start_ms", 0))
    for i, w in enumerate(words):
        ws = w.get("start_ms")
        we = w.get("end_ms")
        prosody = w.setdefault("prosody", {})
        if prosody.get("pre_pause_ms") is None:
            # find silence that ends exactly at ws
            pause = 0.0
            for s in silences:
                if s.get("end_ms") is not None and abs(s["end_ms"] - ws) < 1e-3:
                    pause = s.get("dur_ms")
                    break
            prosody["pre_pause_ms"] = pause
        if prosody.get("post_pause_ms") is None:
            pause = 0.0
            for s in silences:
                if s.get("start_ms") is not None and abs(s["start_ms"] - we) < 1e-3:
                    pause = s.get("dur_ms")
                    break
            prosody["post_pause_ms"] = pause
    return words


def simplify_utterance(utt: Dict[str, Any], fill_pauses: bool) -> Dict[str, Any]:
    text_block = utt.get("text", {})
    audio_block = utt.get("audio", {})

    words_out = []
    for w in utt.get("words", []):
        p = w.get("prosody") or {}
        words_out.append(
            {
                "index": w.get("index"),
                "text": w.get("text"),
                "start_ms": w.get("start_ms"),
                "end_ms": w.get("end_ms"),
                "prosody": {
                    "mean_f0_hz": p.get("mean_f0_hz"),
                    "mean_energy_db": p.get("mean_energy_db"),
                    "pre_pause_ms": p.get("pre_pause_ms"),
                    "post_pause_ms": p.get("post_pause_ms"),
                },
            }
        )

    silences_out = []
    for s in utt.get("silences", []):
        silences_out.append(
            {
                "start_ms": s.get("start_ms"),
                "end_ms": s.get("end_ms"),
                "dur_ms": s.get("dur_ms"),
                "type": s.get("type"),
            }
        )

    if fill_pauses:
        words_out = derive_pauses(words_out, silences_out)

    return {
        "utterance_id": utt.get("utterance_id"),
        "text": text_block.get("raw") if isinstance(text_block, dict) else utt.get("text"),
        "language": text_block.get("language") if isinstance(text_block, dict) else utt.get("language"),
        "total_duration_ms": audio_block.get("duration_ms"),
        "words": words_out,
        "silences": silences_out,
    }


def main() -> None:
    args = parse_args()
    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    utts = data["utterances"]
    if args.utterance_index < 0 or args.utterance_index >= len(utts):
        raise IndexError(f"utterance_index {args.utterance_index} out of range (0..{len(utts)-1})")
    out = simplify_utterance(utts[args.utterance_index], fill_pauses=args.fill_pauses_from_silences)
    out_text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(out_text, encoding="utf-8")
        print(f"Wrote Intent-Anchor input to {args.output}")
    else:
        print(out_text)


if __name__ == "__main__":
    main()
