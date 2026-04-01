#!/usr/bin/env python3
"""
Intent-Anchor (timing planner) runner.

Loads an utterance metadata JSON (answer_alignment format) and queries
Meta Llama-3 8B Instruct via Hugging Face Transformers to obtain gesture timing suggestions.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

PROMPT_TEMPLATE = """You are a "gesture timing planner" for a 5-DOF robot arm (SO-101).
Your task is to propose a small number of gesture slots for a given spoken utterance.

INPUT:
You will receive a single JSON object with:
- "utterance_id": string
- "text": full utterance (Japanese or English)
- "language": language code (e.g., "en", "ja")
- "total_duration_ms": number
- "words": array of word objects, each with:
  - "index": integer (0-based)
  - "text": word string (e.g., "help.", "question?")
  - "start_ms": start time in milliseconds
  - "end_ms": end time in milliseconds
  - "prosody": object with:
    - "mean_f0_hz": average F0 in Hz (may be null)
    - "mean_energy_db": average energy in dB
    - "pre_pause_ms": silence duration before this word (if provided)
    - "post_pause_ms": silence duration after this word (if provided)
- "silences": array of detected silences, each with:
  - "start_ms": silence start time in ms
  - "end_ms": silence end time in ms
  - "dur_ms": duration in ms
  - "type": string (e.g., "short_pause")

Your job:

1. Understand the discourse function of the utterance:
   - e.g., greeting, offering help, asking a question, explaining content, etc.

2. Decide a small number of gesture slots:
   - If total_duration_ms < 3000 ms: at most 1 gesture slot for the whole utterance.
   - If 3000 ms ≤ total_duration_ms ≤ 6000 ms:
       - at most 2 gesture slots per sentence,
       - at most 3 gesture slots for the whole utterance.
   - If total_duration_ms > 6000 ms:
       - at most 2 gesture slots per sentence,
       - at most 5 gesture slots for the whole utterance.

3. For each gesture slot, choose:
   - an anchor word (by its "index"),
   - a time window [onset_ms, peak_ms, offset_ms] (absolute times in ms),
   - a concise role label describing the communicative function (invent a short snake_case phrase; examples only: greeting / offer_help / ask_question / contrast_emphasis / list_marking / content_emphasis / beat_rhythm / self_reference / other_reference; you are not limited to these),
   - a short natural-language reason.

Semantic rules:

- PRIORITIZE MEANING FIRST: assign role labels that capture the communicative function of the anchor phrase (e.g., greeting, offer_help, ask_question, content_emphasis, contrast_emphasis, beat_rhythm, list_marking, self_reference, other_reference). You may invent a better fitting label if needed.

- AVOID using as anchors:
  - pure function words, fillers ("えっと", "あの"), or bare copulas ("です", "だ")
    unless they explicitly carry the question function (e.g., "ですか？").

Prosody and pauses:

- Use "silences" and "pre_pause_ms" / "post_pause_ms" as cues:
  - A long silence (e.g., dur_ms > 200 ms) often marks a boundary between phrases.
  - It is natural to start a gesture just after a phrase boundary.
- If several words are semantically suitable, prefer words whose "mean_f0_hz" and
  "mean_energy_db" are relatively high compared to their neighbors (within ±2 words).

Timing rules:

- Let ws and we be the anchor word's start_ms and end_ms.
- Set:
  - onset_ms: slightly BEFORE ws (typically 50–150 ms earlier, but not below 0).
  - peak_ms: near the middle or late part of the word
             (e.g., between ws + 30% and ws + 80% of the word duration).
  - offset_ms: 150–300 ms AFTER we, but not later than total_duration_ms + 300.

Output format:

You MUST output ONLY a single JSON object with this exact structure:

{
  "utterance_id": "<copied from input>",
  "gesture_slots": [
    {
      "slot_id": "slot_1",
      "anchor_word_index": 3,
      "anchor_text": "<words[3].text>",
      "onset_ms": 650,
      "peak_ms": 950,
      "offset_ms": 1250,
      "role": "<role>",
      "sentence_index": 0,
      "priority": "high",
      "reason": "..."
    }
  ]
}

Constraints:

- Ensure onset_ms < peak_ms < offset_ms.
- All times must be within [0, total_duration_ms + 300].
- sentence_index may be 0 if sentence segmentation is unknown.
- "priority" is a qualitative importance label ("high", "medium", "low")
  based on the communicative importance of the slot.
- If you judge that NO gesture is needed, return:
  { "utterance_id": "...", "gesture_slots": [] }
- Do NOT include any other keys or text outside this JSON.

<INPUT>
{input_blob}
</INPUT>

<OUTPUT_JSON>
Only provide the JSON object as specified above.
"""


def derive_pauses(words: List[Dict[str, Any]], silences: List[Dict[str, Any]]):
    """Fill pre/post pause if not set, based on silences around word boundaries."""
    silences = sorted(silences, key=lambda s: s.get("start_ms", 0))
    for w in words:
        ws = w.get("start_ms")
        we = w.get("end_ms")
        prosody = w.setdefault("prosody", {})
        if prosody.get("pre_pause_ms") is None:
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


def simplify_alignment_like(utt, fill_pauses: bool = False):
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


def load_input(path: Path, utterance_index: int, fill_pauses: bool = False):
    data = json.loads(path.read_text(encoding="utf-8"))
    # If already pre-processed (has utterance_id and words), return as-is
    if isinstance(data, dict) and "utterance_id" in data and "words" in data:
        return data
    # Else assume alignment-like with "utterances"
    utts = data.get("utterances", [])
    if not utts:
        raise ValueError(f"No utterances in {path}")
    if utterance_index < 0 or utterance_index >= len(utts):
        raise IndexError(f"utterance_index {utterance_index} out of range (0-{len(utts)-1})")
    return simplify_alignment_like(utts[utterance_index], fill_pauses=fill_pauses)


def build_from_alignment(alignment_path: Path, utterance_index: int, fill_pauses: bool) -> Dict[str, Any]:
    data = json.loads(alignment_path.read_text(encoding="utf-8"))
    utts = data.get("utterances")
    if not utts:
        raise ValueError(f"No utterances in alignment file: {alignment_path}")
    if utterance_index < 0 or utterance_index >= len(utts):
        raise IndexError(f"utterance_index {utterance_index} out of range (0-{len(utts)-1})")
    return simplify_alignment_like(utts[utterance_index], fill_pauses=fill_pauses)


def ensure_input_json(path: Path, alignment_path: Path | None, utterance_index: int, fill_pauses: bool) -> Dict[str, Any]:
    """
    Ensure Intent-Anchor input JSON is available.
    - If path exists, load it.
    - If missing but alignment_path exists, build and save to path.
    """
    if path.exists():
        return load_input(path, utterance_index, fill_pauses=fill_pauses)

    if alignment_path and alignment_path.exists():
        intent_anchor_obj = build_from_alignment(alignment_path, utterance_index, fill_pauses=fill_pauses)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[auto] built Intent-Anchor input from alignment: {path}")
        return intent_anchor_obj

    raise FileNotFoundError(
        f"Input JSON not found at {path}. Provide --alignment-json or create the file before running."
    )


def build_prompt(intent_anchor_input: dict):
    input_blob = json.dumps(intent_anchor_input, ensure_ascii=False, indent=2)
    # Avoid .format on the whole template to prevent accidental brace substitution.
    return PROMPT_TEMPLATE.replace("{input_blob}", input_blob)


def build_fallback_prompt(intent_anchor_input: dict):
    """Terse JSON-only prompt for retry when the primary prompt fails."""
    input_blob = json.dumps(intent_anchor_input, ensure_ascii=False, indent=2)
    return (
        "Return ONLY valid JSON with the schema:\n"
        '{ "utterance_id": "...", "gesture_slots": [ { '
        '"slot_id": "slot_1", "anchor_word_index": 0, "anchor_text": "...", '
        '"onset_ms": 0, "peak_ms": 0, "offset_ms": 0, "role": "...", '
        '"sentence_index": 0, "priority": "high", "reason": "..." } ] }\n\n'
        "Rules:\n"
        '- Copy utterance_id from INPUT.\n'
        "- Use words from INPUT: anchor_word_index must exist in words, anchor_text = words[anchor_word_index].text.\n"
        "- Timing: let ws=start_ms, we=end_ms. onset_ms = max(0, ws-120). peak_ms between ws+30%*(we-ws) and ws+80%*(we-ws). offset_ms = min(total_duration_ms+300, we+220). Ensure onset_ms < peak_ms < offset_ms.\n"
        "- Slot count: if total_duration_ms < 3000 -> <=1 slot; 3000-6000 -> <=3 slots; otherwise <=5 slots. If none needed, return empty gesture_slots.\n"
        "- role: choose one meaningful label (greeting/farewell/offer_help/ask_question/content_emphasis/contrast_emphasis/beat_rhythm/list_marking/self_reference/other_reference).\n"
        "- priority: high/medium/low based on communicative importance.\n"
        "- Output JSON only. No prose, no tags.\n\n"
        f"INPUT:\n{input_blob}\nJSON:\n"
    )


def parse_first_json(text: str) -> dict:
    """Extract the first JSON object from text."""
    decoder = json.JSONDecoder()
    brace = text.find("{")
    if brace == -1:
        raise ValueError("No JSON object found.")
    try:
        obj, _ = decoder.raw_decode(text[brace:])
        return obj
    except json.JSONDecodeError as e:
        raise ValueError(f"JSON decode failed: {e}")


def trim_input(intent_anchor_input: dict, max_words: int | None, max_duration_ms: float | None) -> dict:
    """Optionally trim input to keep prompts compact."""
    if not max_words and not max_duration_ms:
        return intent_anchor_input

    words = intent_anchor_input.get("words", [])
    if max_duration_ms is not None:
        words = [w for w in words if (w.get("start_ms") or 0) < max_duration_ms]
    if max_words is not None:
        words = words[:max_words]

    silences = intent_anchor_input.get("silences", [])
    if max_duration_ms is not None:
        silences = [s for s in silences if (s.get("start_ms") or 0) < max_duration_ms]

    orig_total = intent_anchor_input.get("total_duration_ms")
    total_duration = orig_total
    if max_duration_ms is not None:
        total_duration = max_duration_ms if orig_total is None else min(orig_total, max_duration_ms)

    joined_text = " ".join(w.get("text", "") for w in words).strip()

    return {
        **intent_anchor_input,
        "text": joined_text or intent_anchor_input.get("text"),
        "words": words,
        "silences": silences,
        "total_duration_ms": total_duration,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-json", default="runs/demo/intent_anchor_input.json",
                    help="Path to Intent-Anchor input JSON (preprocessed or answer_alignment-style). "
                         "If missing, it will be auto-built from --alignment-json.")
    ap.add_argument("--alignment-json", default="runs/demo/answer_alignment.json",
                    help="Path to answer_alignment.json used to auto-build Intent-Anchor input when needed.")
    ap.add_argument("--fill-pauses-from-silences", action="store_true",
                    help="Fill pre/post pause in Intent-Anchor input based on silences when building from alignment.")
    ap.add_argument("--output", help="File to save Intent-Anchor raw response. Prints to stdout if omitted.")
    ap.add_argument("--utterance-index", type=int, default=0, help="Which utterance entry to feed into the prompt.")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0, help="Used only when --do-sample is set.")
    ap.add_argument("--top-p", type=float, default=0.9, help="Used only when --do-sample is set.")
    ap.add_argument("--do-sample", action="store_true",
                    help="Use sampling (top-p, temperature). Default is greedy decoding.")
    ap.add_argument("--max-words", type=int, default=None, help="Trim input to at most this many words.")
    ap.add_argument("--max-duration-ms", type=float, default=None, help="Trim input to this duration (ms).")
    args = ap.parse_args()

    input_json_path = Path(args.input_json)
    alignment_path = Path(args.alignment_json) if args.alignment_json else None
    intent_anchor_input = ensure_input_json(
        input_json_path,
        alignment_path,
        args.utterance_index,
        fill_pauses=args.fill_pauses_from_silences,
    )
    intent_anchor_input = trim_input(intent_anchor_input, args.max_words, args.max_duration_ms)
    prompt = build_prompt(intent_anchor_input)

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
        # Force greedy decoding parameters to default values to avoid HF warnings.
        generation_kwargs.update(
            temperature=1.0,
            top_p=1.0,
        )
    def generate_response(prompt_text: str) -> str:
        return generator(prompt_text, **generation_kwargs)[0]["generated_text"]

    result = generate_response(prompt)

    response_text = result.split("<OUTPUT_JSON>", 1)[-1] if "<OUTPUT_JSON>" in result else result
    try:
        response_json = parse_first_json(response_text)
    except Exception as e:
        print(f"[warn] Primary prompt failed to yield JSON ({e}); retrying with fallback prompt.", file=sys.stderr)
        fallback_prompt = build_fallback_prompt(intent_anchor_input)
        result = generate_response(fallback_prompt)
        try:
            response_json = parse_first_json(result)
        except Exception as e2:
            raise RuntimeError(f"Failed to parse JSON from model output after retry: {e2}\nRaw output:\n{result}") from e2

    if args.output:
        Path(args.output).write_text(json.dumps(response_json, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(response_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
