#!/usr/bin/env python3
"""
Intent-Anchor (timing planner) runner — SLOTS ONLY mode.

Goal: robustly generate gesture slots (anchor indices only; timing inference is downstream).
No role/priority generation here (to reduce bias + JSON breakage).

Compatible with:
- Preprocessed Intent-Anchor input JSON (has "utterance_id" and "words")
- answer_alignment-style JSON (has "utterances"), via --alignment-json + --utterance-index
"""

import argparse
import json
import sys
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline



SLOTS_ONLY_PROMPT_TEMPLATE = """あなたは「ジェスチャ挿入タイミング（アンカー時刻）を選ぶ専門家」です。
以下に与える発話テキストと音声特徴（各単語の text / start_ms / end_ms、ポーズ、抑揚、エネルギー等）を見て、聞き手にとって自然にジェスチャを入れられる時刻を複数選んでください。

判断の根拠は、
(1) テキスト上の意味のまとまり・要点・転換点・列挙・強調したい語
(2) 音声上の区切り（ポーズ）や強調（抑揚・強勢・エネルギー）
を自由に使ってください。細かなルールや数値の制約は指定しません。

発話テキスト:
{text}

単語と音声特徴（index,text,start_ms,end_ms,pre_pause_ms,post_pause_ms,mean_f0_hz,mean_energy_db）:
{words_blob}

出力は「行」だけで返してください（前後に説明文を付けないでください）。
各行は必ず次の形式にしてください：

<time_ms>\t<reason>

要件：
- time_ms はms(例: 2235）。入力の start_ms / end_ms から妥当な時刻を選ぶこと（単語の開始・中心・終了、またはポーズ直前/直後など）。
- 1つのジェスチャにつき500ms以上の長さとする
- reason は、なぜその時刻がジェスチャに適切かを短く具体的に1文で書くこと。
- 出力数は固定しない。実際にこの文章を話しながらジェスチャを表現することを想定した上で、出力すること。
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
        # Save pretty for human inspection; prompt will still use minified JSON.
        path.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[auto] built Intent-Anchor input from alignment: {path}")
        return intent_anchor_obj

    raise FileNotFoundError(
        f"Input JSON not found at {path}. Provide --alignment-json or create the file before running."
    )


def minify_json(obj: dict) -> str:
    """Compact JSON for prompts (reduces token pressure vs indent=2)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def extract_text(intent_anchor_input: dict) -> str:
    text_field = intent_anchor_input.get("text")
    if isinstance(text_field, dict):
        return text_field.get("raw") or text_field.get("normalized") or ""
    if isinstance(text_field, str):
        return text_field
    return ""


def build_words_blob(words: List[dict]) -> str:
    lines = []
    for w in words:
        p = w.get("prosody") or {}
        lines.append(
            f"{w.get('index')},{w.get('text')},{w.get('start_ms')},{w.get('end_ms')},"
            f"{p.get('pre_pause_ms')},{p.get('post_pause_ms')},{p.get('mean_f0_hz')},{p.get('mean_energy_db')}"
        )
    return "\n".join(lines)


def build_prompt(intent_anchor_input: dict) -> str:
    words = intent_anchor_input.get("words", [])
    return SLOTS_ONLY_PROMPT_TEMPLATE.format(
        text=extract_text(intent_anchor_input),
        words_blob=build_words_blob(words),
    )


def sanitize_reason(reason: str, times_s: List[float]) -> str:
    if not reason:
        return ""

    def strip_time_token(match: re.Match) -> str:
        num_str = match.group("num")
        unit = match.group("unit")
        if not unit:
            return match.group(0)
        try:
            num = float(num_str)
        except ValueError:
            return match.group(0)
        unit_lower = unit.lower()
        if unit_lower in ("ms", "msec", "millisecond", "milliseconds", "ミリ秒"):
            num_s = num / 1000.0
        else:
            num_s = num
        if unit_lower in ("s", "sec", "secs", "second", "seconds", "秒") and num_s > 120:
            return match.group(0)
        if unit_lower in ("ms", "msec", "millisecond", "milliseconds", "s", "sec", "secs", "second", "seconds", "秒", "ミリ秒"):
            return ""
        return match.group(0)

    cleaned = re.sub(
        r"(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>ms|msec|millisecond(?:s)?|s|sec|secs|second(?:s)?|秒|ミリ秒)",
        strip_time_token,
        reason,
        flags=re.IGNORECASE,
    )

    if times_s:
        def strip_matching_decimal(match: re.Match) -> str:
            num_str = match.group(0)
            if "." not in num_str:
                return num_str
            try:
                num = float(num_str)
            except ValueError:
                return num_str
            for time_s in times_s:
                if abs(num - time_s) <= 0.05:
                    return ""
            return num_str

        cleaned = re.sub(r"\b\d+(?:\.\d+)\b", strip_matching_decimal, cleaned)

    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip("、,。.;:：-")
    cleaned = re.sub(r"^[\s\.\-–—,:;]+", "", cleaned)
    return cleaned


def strip_line_prefix(line: str) -> str:
    stripped = re.sub(r"^\s*(?:[-*•・]+|\d+\s*[.)]|\d+\s*[:\-]|[a-zA-Z]\))\s*", "", line)
    return stripped.strip()


def parse_time_value(token: str) -> float | None:
    match = re.match(
        r"^\s*(?P<num>\d+(?:\.\d+)?)(?:\s*(?P<unit>ms|msec|millisecond(?:s)?|s|sec|secs|second(?:s)?|秒|ミリ秒))?\s*$",
        token,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    num = float(match.group("num"))
    unit = (match.group("unit") or "").lower()
    if unit in ("s", "sec", "secs", "second", "seconds", "秒"):
        return num
    return num / 1000.0


def parse_time_reason_lines(text: str) -> List[Tuple[float, str]]:
    time_token = r"\d+(?:\.\d+)?\s*(?:ms|msec|millisecond(?:s)?|s|sec|secs|second(?:s)?|秒|ミリ秒)?"
    lines: List[Tuple[float, str]] = []
    for raw in text.splitlines():
        line = strip_line_prefix(raw)
        if not line:
            continue
        time_s = None
        reason = ""
        if "\t" in line:
            parts = line.split("\t")
            if parts:
                time_s = parse_time_value(parts[0])
            if len(parts) > 1:
                reason = "\t".join(parts[1:]).strip()
        else:
            match = re.match(
                rf"^(?P<move>{time_token})\s*(?P<reason>.*)$",
                line,
                flags=re.IGNORECASE,
            )
            if match:
                time_s = parse_time_value(match.group("move"))
                reason = (match.group("reason") or "").strip()
        if time_s is None:
            continue
        reason = sanitize_reason(reason, [time_s])
        lines.append((time_s, reason))
    return lines


def pick_anchor_index(time_s: float, words: List[dict]) -> int | None:
    if not words:
        return None
    t_ms = time_s * 1000.0
    best_idx = None
    best_dist = None
    for idx, w in enumerate(words):
        start = w.get("start_ms")
        end = w.get("end_ms")
        if start is None or end is None:
            continue
        if start <= t_ms <= end:
            return idx
        mid = (start + end) / 2.0
        dist = abs(t_ms - mid)
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx if best_idx is not None else 0


def map_lines_to_slots(lines: List[Tuple[float, str]], words: List[dict]) -> List[Dict[str, Any]]:
    slots: List[Dict[str, Any]] = []
    for time_s, reason in lines:
        anchor_time_s = time_s
        idx = pick_anchor_index(anchor_time_s, words)
        if idx is None:
            continue
        slot = {
            "index": idx,
            "time_ms": time_s * 1000.0,
            "reason": reason,
        }
        slots.append(slot)
    return slots


def build_slots_json(intent_anchor_input: dict, slots_input: List[Dict[str, Any]]) -> dict:
    words = intent_anchor_input.get("words", [])
    slots = []
    for k, slot_input in enumerate(slots_input, start=1):
        idx = slot_input.get("index")
        if not (0 <= idx < len(words)):
            continue
        slots.append(
            {
                "slot_id": f"slot_{k}",
                "anchor_word_index": idx,
                "anchor_text": words[idx].get("text"),
                "time_ms": slot_input.get("time_ms"),
                "reason": slot_input.get("reason") or "",
            }
        )
    return {"gesture_slots": slots}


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
    ap.add_argument("--output", help="File to save Intent-Anchor JSON response. Prints to stdout if omitted.")
    ap.add_argument("--utterance-index", type=int, default=0, help="Which utterance entry to feed into the prompt.")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="Max new tokens to generate. Omit to let the model decide.")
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

    words = intent_anchor_input.get("words", [])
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
        "do_sample": args.do_sample,
        # Important: return only the generated continuation (reduces JSON parse accidents).
        "return_full_text": False,
    }
    if args.max_new_tokens is not None:
        generation_kwargs["max_new_tokens"] = args.max_new_tokens
    if args.do_sample:
        generation_kwargs.update(temperature=args.temperature, top_p=args.top_p)
    else:
        generation_kwargs.update(temperature=1.0, top_p=1.0)

    def generate_response(prompt_text: str) -> str:
        return generator(prompt_text, **generation_kwargs)[0]["generated_text"]

    # Generate once; parse time lines; if empty, retry with a simpler prompt.
    result = generate_response(prompt)
    lines = parse_time_reason_lines(result)
    if not lines:
        fb_prompt = (
            "次の形式で出力してください。各行は <time_ms>\\t<reason> のみ。単位は ms。\n"
            "説明文やJSONは不要です。\n\n"
            f"TEXT:\n{extract_text(intent_anchor_input)}\n"
            "WORDS (index,text,start_ms,end_ms,pre_pause_ms,post_pause_ms,mean_f0_hz,mean_energy_db):\n"
            f"{build_words_blob(words)}\n"
        )
        fb_result = generate_response(fb_prompt)
        lines = parse_time_reason_lines(fb_result)

    slots_input = map_lines_to_slots(lines, words)
    response_json = build_slots_json(intent_anchor_input, slots_input)

    if args.output:
        Path(args.output).write_text(json.dumps(response_json, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(response_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
