#!/usr/bin/env python3
"""
Intent-Anchor (text + prosody) runner — WORDS ONLY (QUOTE) mode.

Use the utterance text plus prosody summaries and ask the model to select
anchor quotes, then map them to aligned words for timing.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


INTENT_TAG_RE = re.compile(r"\[(?:INTENT=)?(?P<intent>[A-Z_]+)(?:[:：][^\]]+)?\]", re.IGNORECASE)

WORDS_ONLY_PROSODY_PROMPT_TEMPLATE = """あなたは「ジェスチャ挿入タイミング（アンカー箇所）を選ぶ専門家」です。
以下のTEXTと、単語ごとの最小限の音声特徴（開始/終了/ポーズ/F0/エネルギー）を読み、
聞き手にとって自然にジェスチャを入れられる箇所を複数選んでください。

出力は「行」だけ（前後に説明文は書かない）。
各行は必ず次の形式：
<quote>\t<reason>

要件：
- quote は TEXT から連続する2〜6語程度をそのままコピーして示すこと（編集しない）。
- reason は、なぜそこがジェスチャに適切かを短く具体的に1文で書くこと（要点・転換点・列挙・強調など）。
- reason で時間に触れる場合は ms 表記のみを使うこと（秒表記は使わない）。
- 出力数は固定しない。実際に話しながら自然に出る数だけ自由に出力すること。

【TEXT】
{text}

単語特徴（index,text,start_ms,end_ms,pre_pause_ms,post_pause_ms,mean_f0_hz,mean_energy_db）:
{words_blob}
"""


def strip_intent_tags(text: str) -> str:
    cleaned = INTENT_TAG_RE.sub("", text or "")
    return " ".join(cleaned.split()).strip()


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


def extract_text(intent_anchor_input: dict) -> str:
    speech_text = intent_anchor_input.get("speech_text")
    if isinstance(speech_text, str) and speech_text:
        return speech_text
    text_field = intent_anchor_input.get("text")
    if isinstance(text_field, dict):
        return text_field.get("raw") or text_field.get("normalized") or ""
    if isinstance(text_field, str):
        return text_field
    return ""


def extract_word_entries(intent_anchor_input: dict) -> List[Dict[str, Any]]:
    words = intent_anchor_input.get("words", [])
    if isinstance(words, list) and words:
        entries: List[Dict[str, Any]] = []
        for w in words:
            if not isinstance(w, dict):
                continue
            p = w.get("prosody") or {}
            entries.append(
                {
                    "text": w.get("text") or "",
                    "start_ms": w.get("start_ms"),
                    "end_ms": w.get("end_ms"),
                    "pre_pause_ms": w.get("pre_pause_ms", p.get("pre_pause_ms")),
                    "post_pause_ms": w.get("post_pause_ms", p.get("post_pause_ms")),
                    "mean_f0_hz": p.get("mean_f0_hz"),
                    "mean_energy_db": p.get("mean_energy_db"),
                }
            )
        if entries:
            return entries
    raise ValueError("No alignment words found in input. Provide intent_anchor_input with words/alignments.")


def build_words_blob(words: List[Dict[str, Any]]) -> str:
    lines = []
    for i, w in enumerate(words):
        lines.append(
            f"{i},{w.get('text')},{w.get('start_ms')},{w.get('end_ms')},"
            f"{w.get('pre_pause_ms')},{w.get('post_pause_ms')},"
            f"{w.get('mean_f0_hz')},{w.get('mean_energy_db')}"
        )
    return "\n".join(lines)


def build_prompt(intent_anchor_input: dict, words: List[Dict[str, Any]]) -> str:
    cleaned_text = strip_intent_tags(extract_text(intent_anchor_input))
    return WORDS_ONLY_PROSODY_PROMPT_TEMPLATE.format(
        text=cleaned_text,
        words_blob=build_words_blob(words),
    )


def strip_line_prefix(line: str) -> str:
    stripped = re.sub(r"^\s*(?:[-*•・]+|\d+\s*[.)]|\d+\s*[:\-]|[a-zA-Z]\))\s*", "", line)
    return stripped.strip()


def sanitize_reason(reason: str) -> str:
    cleaned = re.sub(r"\(\s*\)", "", reason)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip("、,。.;:：-")
    cleaned = re.sub(r"^[\s\.\-–—,:;]+", "", cleaned)
    return cleaned


def parse_quote_reason_lines(text: str) -> List[Tuple[str, str]]:
    lines: List[Tuple[str, str]] = []
    for raw in text.splitlines():
        line = strip_line_prefix(raw)
        if not line:
            continue
        quote = ""
        reason = ""
        if "\t" in line:
            parts = line.split("\t")
            if parts:
                quote = parts[0].strip()
            if len(parts) > 1:
                reason = "\t".join(parts[1:]).strip()
        else:
            split_match = re.match(r"^(?P<quote>.+?)\s*[-–—:：]\s*(?P<reason>.+)$", line)
            if split_match:
                quote = split_match.group("quote").strip()
                reason = split_match.group("reason").strip()
        quote = quote.strip(" \t\"'`“”‘’「」『』[](){}")
        reason = sanitize_reason(reason)
        if not quote:
            continue
        lines.append((quote, reason))
    return lines


def normalize_token(token: str) -> str:
    return token.strip(" \t\"'`“”‘’「」『』[](){}.,;:!?").lower()


def find_quote_span(quote: str, words: List[Dict[str, Any]]) -> Tuple[int, int] | None:
    tokens = [t for t in quote.split() if t.strip()]
    if not tokens:
        return None

    word_texts = [w.get("text") or "" for w in words]
    n = len(tokens)

    for i in range(len(word_texts) - n + 1):
        if all(word_texts[i + j] == tokens[j] for j in range(n)):
            return (i, i + n - 1)

    for i in range(len(word_texts) - n + 1):
        if all(word_texts[i + j].lower() == tokens[j].lower() for j in range(n)):
            return (i, i + n - 1)

    norm_words = [normalize_token(t) for t in word_texts]
    norm_tokens = [normalize_token(t) for t in tokens]
    if not any(norm_tokens):
        return None
    for i in range(len(norm_words) - n + 1):
        if all(norm_words[i + j] == norm_tokens[j] for j in range(n)):
            return (i, i + n - 1)
    return None


def map_quotes_to_slots(lines: List[Tuple[str, str]], words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    slots: List[Dict[str, Any]] = []
    used = set()
    for quote, reason in lines:
        span = find_quote_span(quote, words)
        if span is None:
            continue
        start_idx, end_idx = span
        anchor_idx = (start_idx + end_idx) // 2
        if anchor_idx in used:
            continue
        used.add(anchor_idx)
        slots.append(
            {
                "index": anchor_idx,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "reason": reason,
            }
        )
    return slots


def build_slots_json(intent_anchor_input: dict, words: List[Dict[str, Any]], slots_input: List[Dict[str, Any]]) -> dict:
    slots = []
    for k, slot_input in enumerate(slots_input, start=1):
        idx = slot_input.get("index")
        if not (0 <= idx < len(words)):
            continue
        start_idx = slot_input.get("start_idx")
        end_idx = slot_input.get("end_idx")
        if start_idx is None or end_idx is None:
            start_idx = idx
            end_idx = idx
        start_ms = words[start_idx].get("start_ms")
        end_ms = words[end_idx].get("end_ms")
        start_ms = start_ms if isinstance(start_ms, (int, float)) else None
        end_ms = end_ms if isinstance(end_ms, (int, float)) else None
        slots.append(
            {
                "slot_id": f"slot_{k}",
                "anchor_word_index": idx,
                "anchor_text": words[idx].get("text"),
                "anchor_start_ms": start_ms,
                "anchor_end_ms": end_ms,
                "reason": slot_input.get("reason") or "",
            }
        )
    return {"gesture_slots": slots}


def trim_words(words: List[Dict[str, Any]], max_words: int | None) -> List[Dict[str, Any]]:
    if max_words is None:
        return words
    return words[:max_words]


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
                    help="Max new tokens to generate. Omit to use the model context limit.")
    ap.add_argument("--temperature", type=float, default=1.0, help="Used only when --do-sample is set.")
    ap.add_argument("--top-p", type=float, default=0.9, help="Used only when --do-sample is set.")
    ap.add_argument("--do-sample", action="store_true",
                    help="Use sampling (top-p, temperature). Default is greedy decoding.")
    ap.add_argument("--max-words", type=int, default=None, help="Trim the word list to this many tokens.")
    args = ap.parse_args()

    input_json_path = Path(args.input_json)
    alignment_path = Path(args.alignment_json) if args.alignment_json else None
    intent_anchor_input = ensure_input_json(
        input_json_path,
        alignment_path,
        args.utterance_index,
        fill_pauses=args.fill_pauses_from_silences,
    )

    words = trim_words(extract_word_entries(intent_anchor_input), args.max_words)
    if not words:
        raise ValueError("No words available to choose from. Check input text or words list.")
    prompt = build_prompt(intent_anchor_input, words)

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
        # Important: return only the generated continuation (reduces prompt leakage).
        "return_full_text": False,
    }
    if args.max_new_tokens is not None:
        generation_kwargs["max_new_tokens"] = args.max_new_tokens
    else:
        input_len = len(tokenizer(prompt).get("input_ids", []))
        max_pos = getattr(model.config, "max_position_embeddings", None)
        if max_pos is None:
            max_length = input_len + 512
        elif input_len >= max_pos:
            max_length = input_len
        else:
            max_length = max_pos
        if max_length <= input_len:
            max_length = input_len + 1
        generation_kwargs["max_length"] = max_length

    if args.do_sample:
        generation_kwargs.update(temperature=args.temperature, top_p=args.top_p)
    else:
        generation_kwargs.update(temperature=1.0, top_p=1.0)

    def generate_response(prompt_text: str) -> str:
        return generator(prompt_text, **generation_kwargs)[0]["generated_text"]

    result = generate_response(prompt)
    lines = parse_quote_reason_lines(result)
    if not lines:
        fb_prompt = (
            "次の形式で出力してください。各行は <quote>\\t<reason> のみ。\n"
            "reason で時間に触れる場合は ms 表記のみを使ってください。\n"
            "説明文やJSONは不要です。\n\n"
            f"TEXT:\n{extract_text(intent_anchor_input)}\n"
        )
        fb_result = generate_response(fb_prompt)
        lines = parse_quote_reason_lines(fb_result)

    slots_input = map_quotes_to_slots(lines, words)
    response_json = build_slots_json(intent_anchor_input, words, slots_input)

    if args.output:
        Path(args.output).write_text(json.dumps(response_json, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(response_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
