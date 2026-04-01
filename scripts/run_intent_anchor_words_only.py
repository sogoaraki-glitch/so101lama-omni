#!/usr/bin/env python3
"""
Intent-Anchor (text-only) runner — WORDS ONLY mode.

Use the utterance text to select anchor phrases, then map them to aligned
words for timing.
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline


WORDS_ONLY_PROMPT_TEMPLATE = """使い方：あなたの words（alignment）から index: token の一覧を作って {candidates} に埋め込む。

あなたは「ジェスチャ挿入タイミング（アンカー箇所）を選ぶ分類器」です。
あなたの仕事は、与えられた候補単語リストの中から、ジェスチャを入れるのに自然な単語の index を選ぶことです。
文章の返答内容や新しい文章は絶対に生成しないでください。

【重要ルール】
- 出力は「整数の index のみ」。
- 1行に1つの整数。
- 余計な文字（説明、記号、箇条書き、前置き、理由、文章、括弧、引用）は一切出さない。
- 選べる index は、下の候補リストに存在するものだけ。
- index を 2〜6 個選ぶ（自然に入る分だけ。迷うなら 2〜3 個）。
- 同じ index を重複して出さない。
- 候補が少なすぎる/不自然なら 1 個だけでもよい。
- どうしても選べない場合は 0 個でもよい（その場合は何も出力しない＝空出力）。

【目的】
- 聞き手が理解しやすい区切り、強調したい語、転換点、問いかけの焦点などにジェスチャを入れる。
- ただし「意味を作る」ために文章を追加しない。選ぶだけ。

【候補単語リスト（index: token）】
{candidates}

【TEXT（参考。生成は禁止。選択の参考に読むだけ）】
{text}

【出力形式の例（例なのでこの通りにせよ）】
12
27
31
"""


INTENT_TAG_RE = re.compile(r"\[(?:INTENT=)?(?P<intent>[A-Z_]+)(?:[:：][^\]]+)?\]", re.IGNORECASE)


def strip_intent_tags(text: str) -> str:
    cleaned = INTENT_TAG_RE.sub("", text or "")
    return " ".join(cleaned.split()).strip()


INTENT_WEIGHT_TABLE = {
    "GREET": {"w_sem": 0.25, "w_pros": 0.75},
    "YES": {"w_sem": 0.35, "w_pros": 0.65},
    "NO": {"w_sem": 0.35, "w_pros": 0.65},
    "THANKS": {"w_sem": 0.40, "w_pros": 0.60},
    "SORRY": {"w_sem": 0.45, "w_pros": 0.55},
    "ATTN": {"w_sem": 0.55, "w_pros": 0.45},
    "ACK": {"w_sem": 0.20, "w_pros": 0.80},
    "THINK": {"w_sem": 0.60, "w_pros": 0.40},
    "EXPLAIN": {"w_sem": 0.70, "w_pros": 0.30},
    "EMPHASIS": {"w_sem": 0.40, "w_pros": 0.60},
    "ENUMERATE": {"w_sem": 0.75, "w_pros": 0.25},
    "SHOW": {"w_sem": 0.60, "w_pros": 0.40},
    "OFFER": {"w_sem": 0.55, "w_pros": 0.45},
    "REQUEST": {"w_sem": 0.65, "w_pros": 0.35},
    "SUGGEST": {"w_sem": 0.70, "w_pros": 0.30},
    "CLOSE": {"w_sem": 0.45, "w_pros": 0.55},
    "OTHER": {"w_sem": 0.05, "w_pros": 0.95},
}

DEFAULT_GESTURE_DURATION_MS = 2000.0
NMS_WINDOW_MS = 250.0


INTENT_PRIORITY = {
    "SORRY": 100,
    "THANKS": 95,
    "REQUEST": 92,
    "NO": 90,
    "YES": 88,
    "GREET": 85,
    "ATTN": 80,
    "SHOW": 78,
    "OFFER": 76,
    "SUGGEST": 74,
    "ENUMERATE": 70,
    "EXPLAIN": 68,
    "EMPHASIS": 66,
    "THINK": 62,
    "CLOSE": 58,
    "ACK": 40,
    "OTHER": 10,
}

OTHER_DUR_MS = 650.0

BOUNDARY_TOKENS = {".", "!", "?", "。", "！", "？"}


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


def extract_intent_text(intent_anchor_input: dict) -> str:
    intent_text = intent_anchor_input.get("intent_text")
    if isinstance(intent_text, str) and intent_text:
        return intent_text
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
                }
            )
        if entries:
            return entries
    raise ValueError("No alignment words found in input. Provide intent_anchor_input with words/alignments.")


def extract_utterance_lines(intent_anchor_input: dict) -> List[Dict[str, Any]]:
    lines = intent_anchor_input.get("utterance_lines") or []
    if isinstance(lines, list) and lines:
        cleaned = []
        for idx, line in enumerate(lines, start=1):
            if not isinstance(line, dict):
                continue
            sentence = (line.get("sentence") or "").strip()
            if not sentence:
                continue
            line_id = line.get("line_id")
            if not isinstance(line_id, int):
                line_id = idx
            cleaned.append(
                {
                    "line_id": line_id,
                    "intent": line.get("intent"),
                    "sentence": sentence,
                }
            )
        if cleaned:
            return cleaned
    text = extract_text(intent_anchor_input).strip()
    if not text:
        return []
    labels = intent_anchor_input.get("intent_labels") or []
    intent = labels[0] if labels else None
    return [{
        "line_id": 1,
        "intent": intent,
        "sentence": text,
    }]


def map_lines_to_word_ranges(
    lines: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not lines or not words:
        return []
    word_tokens = [normalize_token(w.get("text") or "") for w in words]
    segments = segment_by_punctuation(words)
    seg_idx = 0
    pointer = 0
    mapped: List[Dict[str, Any]] = []
    total_lines = len(lines)
    for idx, line in enumerate(lines):
        sentence = line.get("sentence") or ""
        tokens = tokenize_text(sentence)
        span = find_token_span(tokens, word_tokens, pointer) if tokens else None
        if span is None:
            while seg_idx < len(segments) and segments[seg_idx][1] < pointer:
                seg_idx += 1
            if seg_idx < len(segments):
                span = segments[seg_idx]
                seg_idx += 1
            else:
                remaining = len(words) - pointer
                remaining_lines = max(1, total_lines - idx)
                chunk = max(1, int(math.ceil(remaining / remaining_lines)))
                span = (pointer, min(len(words) - 1, pointer + chunk - 1))
        start_idx, end_idx = span
        if start_idx < 0:
            start_idx = 0
        if start_idx >= len(words):
            start_idx = len(words) - 1
        if end_idx < start_idx:
            end_idx = start_idx
        if end_idx >= len(words):
            end_idx = len(words) - 1
        pointer = end_idx + 1
        start_ms = words[start_idx].get("start_ms")
        end_ms = words[end_idx].get("end_ms")
        mapped.append(
            {
                "line_id": line.get("line_id"),
                "intent": line.get("intent"),
                "sentence": sentence,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "word_indices": list(range(start_idx, end_idx + 1)),
            }
        )
    return mapped


def intent_params(intent: str | None) -> Tuple[Dict[str, float], int]:
    label = (intent or "OTHER").upper()
    weights = INTENT_WEIGHT_TABLE.get(label, INTENT_WEIGHT_TABLE["OTHER"])
    priority = INTENT_PRIORITY.get(label, INTENT_PRIORITY["OTHER"])
    return weights, priority


def build_intent_gesture_map(gesture_dict: Dict[str, Any]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for gesture_id, entry in gesture_dict.items():
        if not isinstance(entry, dict):
            continue
        intent = (entry.get("intent") or "").upper()
        if not intent:
            continue
        if intent not in mapping:
            mapping[intent] = gesture_id
    return mapping


def gesture_peak_ms(gesture_dict: Dict[str, Any], gesture_id: str, duration_ms: float) -> float:
    entry = gesture_dict.get(gesture_id)
    if isinstance(entry, dict):
        peak_s = entry.get("peak")
        if isinstance(peak_s, (int, float)):
            return float(peak_s) * 1000.0
    return max(0.0, duration_ms / 2.0)


def gesture_duration_ms(gesture_dict: Dict[str, Any], gesture_id: str) -> float:
    entry = gesture_dict.get(gesture_id)
    if isinstance(entry, dict):
        duration_s = entry.get("duration_s")
        if isinstance(duration_s, (int, float)):
            return float(duration_s) * 1000.0
        variants = entry.get("variants") or {}
        variant = None
        if "normal" in variants:
            variant = variants.get("normal")
        elif variants:
            variant = variants.get(next(iter(variants)))
        if isinstance(variant, dict):
            duration_s = variant.get("default_duration_s")
            if isinstance(duration_s, (int, float)):
                return float(duration_s) * 1000.0
    return DEFAULT_GESTURE_DURATION_MS


def build_candidates_list(words: List[Dict[str, Any]], indices: List[int]) -> str:
    lines = []
    for idx in indices:
        token = words[idx].get("text") or ""
        token = token.replace("\t", " ").replace("\n", " ").strip()
        lines.append(f"{idx}: {token}")
    return "\n".join(lines)


def build_prompt(text: str, candidates: str) -> str:
    cleaned = strip_intent_tags(text)
    return WORDS_ONLY_PROMPT_TEMPLATE.format(text=cleaned, candidates=candidates)


def strip_line_prefix(line: str) -> str:
    stripped = re.sub(r"^\s*(?:[-*•・]+|\d+\s*[.)]|\d+\s*[:\-]|[a-zA-Z]\))\s*", "", line)
    return stripped.strip()


def sanitize_reason(reason: str) -> str:
    cleaned = re.sub(r"\(\s*\)", "", reason)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip("、,。.;:：-")
    cleaned = re.sub(r"^[\s\.\-–—,:;]+", "", cleaned)
    return cleaned


def parse_word_reason_lines(text: str) -> List[Tuple[str, str]]:
    lines: List[Tuple[str, str]] = []
    for raw in text.splitlines():
        line = strip_line_prefix(raw)
        if not line:
            continue
        word = ""
        reason = ""
        if "\t" in line:
            parts = line.split("\t")
            if parts:
                word = parts[0].strip()
            if len(parts) > 1:
                reason = "\t".join(parts[1:]).strip()
        else:
            split_match = re.match(r"^(?P<word>.+?)\s*[-–—:：]\s*(?P<reason>.+)$", line)
            if split_match:
                word = split_match.group("word").strip()
                reason = split_match.group("reason").strip()
        word = word.strip(" \t\"'`“”‘’「」『』[](){}")
        reason = sanitize_reason(reason)
        if not word:
            continue
        lines.append((word, reason))
    return lines


def parse_index_candidates(text: str, valid_indices: List[int]) -> List[int]:
    valid = set(valid_indices)
    selected: List[int] = []
    for raw in str(text).splitlines():
        line = raw.strip()
        if not line:
            continue
        if not re.fullmatch(r"-?\d+", line):
            continue
        idx = int(line)
        if idx not in valid:
            continue
        if idx in selected:
            continue
        selected.append(idx)
    return selected


def parse_semantic_candidates(text: str) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for raw in str(text).splitlines():
        line = strip_line_prefix(raw)
        if not line:
            continue
        parts = [part.strip() for part in line.split("\t") if part.strip()]
        rank = None
        span = ""
        reason = ""
        if len(parts) >= 3 and parts[0].isdigit():
            rank = int(parts[0])
            span = parts[1]
            reason = "\t".join(parts[2:]).strip()
        elif len(parts) >= 2:
            span = parts[0]
            reason = "\t".join(parts[1:]).strip()
        else:
            split_match = re.match(r"^(?P<span>.+?)\s*[-–—:：]\s*(?P<reason>.+)$", line)
            if split_match:
                span = split_match.group("span").strip()
                reason = split_match.group("reason").strip()
        if not span:
            continue
        if rank is None:
            rank = len(candidates)
        candidates.append(
            {
                "rank": rank,
                "span": span.strip(),
                "reason": sanitize_reason(reason),
            }
        )
    candidates.sort(key=lambda item: item["rank"])
    return candidates


def map_semantic_scores(
    candidates: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    indices: List[int],
) -> Tuple[Dict[int, float], Dict[int, Dict[str, Any]]]:
    word_tokens = [normalize_token(words[idx].get("text") or "") for idx in indices]
    sem_scores: Dict[int, float] = {}
    sem_meta: Dict[int, Dict[str, Any]] = {}
    for cand in candidates:
        rank = cand.get("rank")
        span = cand.get("span") or ""
        reason = cand.get("reason") or ""
        if rank is None:
            continue
        tokens = tokenize_text(span)
        span_idx = find_token_span(tokens, word_tokens, 0) if tokens else None
        if span_idx is None and tokens:
            token = tokens[0]
            for local_idx, wtok in enumerate(word_tokens):
                if wtok == token:
                    span_idx = (local_idx, local_idx)
                    break
        if span_idx is None:
            continue
        start_local, end_local = span_idx
        score = 1.0 / (float(rank) + 1.0)
        for local_idx in range(start_local, end_local + 1):
            if local_idx < 0 or local_idx >= len(indices):
                continue
            word_idx = indices[local_idx]
            prev = sem_scores.get(word_idx, 0.0)
            if score > prev:
                sem_scores[word_idx] = score
                sem_meta[word_idx] = {"rank": rank, "reason": reason, "span": span}
    return sem_scores, sem_meta


def build_ranked_candidates(
    words: List[Dict[str, Any]],
    indices: List[int],
    weights: Dict[str, float],
    sem_scores: Dict[int, float],
    sem_meta: Dict[int, Dict[str, Any]],
    prosody_scores: Dict[int, float],
) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for idx in indices:
        peak_ms = word_mid_ms(words[idx])
        if peak_ms is None:
            continue
        sem = sem_scores.get(idx, 0.0)
        pros = prosody_scores.get(idx, 0.0)
        final = weights.get("w_sem", 0.5) * sem + weights.get("w_pros", 0.5) * pros
        candidates.append(
            {
                "word_idx": idx,
                "word": words[idx].get("text") or "",
                "word_peak_ms": peak_ms,
                "final_score": final,
                "components": {"sem": sem, "pros": pros},
                "sem_rank": sem_meta.get(idx, {}).get("rank"),
                "sem_reason": sem_meta.get(idx, {}).get("reason", ""),
            }
        )
    candidates.sort(
        key=lambda item: (item["final_score"], item["components"]["pros"]),
        reverse=True,
    )
    return candidates


def suppress_close_candidates(
    candidates: List[Dict[str, Any]],
    window_ms: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept: List[Dict[str, Any]] = []
    dropped: List[Dict[str, Any]] = []
    for cand in candidates:
        peak_ms = cand.get("word_peak_ms")
        if peak_ms is None:
            dropped.append({**cand, "dropped_reason": "no_peak"})
            continue
        if any(abs(peak_ms - keep["word_peak_ms"]) < window_ms for keep in kept):
            dropped.append({**cand, "dropped_reason": "nms"})
            continue
        kept.append(cand)
    return kept, dropped


def can_place_interval(
    start_ms: float,
    end_ms: float,
    placements: List[Dict[str, Any]],
    min_gap_ms: float,
) -> bool:
    for placed in placements:
        s = placed.get("gesture_start_ms")
        e = placed.get("gesture_end_ms")
        if not isinstance(s, (int, float)) or not isinstance(e, (int, float)):
            continue
        if end_ms <= s - min_gap_ms or start_ms >= e + min_gap_ms:
            continue
        return False
    return True


def try_place_candidate(
    candidate: Dict[str, Any],
    line_bounds: Tuple[float, float],
    gesture_peak_offset_ms: float,
    duration_ms: float,
    placements: List[Dict[str, Any]],
    min_gap_ms: float,
) -> Tuple[Dict[str, Any] | None, str | None]:
    base_start = candidate["word_peak_ms"] - gesture_peak_offset_ms
    start_ms = base_start
    end_ms = start_ms + duration_ms
    if not can_place_interval(start_ms, end_ms, placements, min_gap_ms):
        return None, "collision"
    peak_error = (start_ms + gesture_peak_offset_ms) - candidate["word_peak_ms"]
    placed = {
        "gesture_start_ms": start_ms,
        "gesture_peak_ms": start_ms + gesture_peak_offset_ms,
        "gesture_end_ms": end_ms,
        "peak_error_ms": peak_error,
        "shift_ms": 0.0,
    }
    return placed, None


def max_remaining_gap(
    placements: List[Dict[str, Any]],
    line_start: float,
    line_end: float,
) -> float:
    if not placements:
        return max(0.0, line_end - line_start)
    ordered = sorted(placements, key=lambda item: item.get("gesture_start_ms", 0.0))
    gaps = []
    cursor = line_start
    for item in ordered:
        start = item.get("gesture_start_ms")
        end = item.get("gesture_end_ms")
        if isinstance(start, (int, float)) and start > cursor:
            gaps.append(float(start) - cursor)
        if isinstance(end, (int, float)) and end > cursor:
            cursor = float(end)
    if cursor < line_end:
        gaps.append(line_end - cursor)
    return max(gaps) if gaps else 0.0


def build_gesture_plan_for_line(
    line_info: Dict[str, Any],
    words: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    intent: str | None,
    gesture_id: str,
    gesture_dict: Dict[str, Any],
    duration_ms: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    dropped: List[Dict[str, Any]] = []
    if not gesture_id or str(gesture_id).upper() == "NONE":
        return [], dropped
    start_ms = line_info.get("start_ms")
    end_ms = line_info.get("end_ms")
    if not isinstance(start_ms, (int, float)) or not isinstance(end_ms, (int, float)):
        return [], dropped
    line_start = float(start_ms)
    line_end = float(end_ms)
    if line_end <= line_start:
        return [], dropped

    planned: List[Dict[str, Any]] = []
    peak_offset_ms = gesture_peak_ms(gesture_dict, gesture_id, duration_ms)
    for cand in candidates:
        final_score = cand.get("final_score", 0.0)
        placed, reason = try_place_candidate(
            cand,
            (line_start, line_end),
            peak_offset_ms,
            duration_ms,
            planned,
            0.0,
        )
        if placed is None:
            dropped.append({**cand, "dropped_reason": reason or "unplaced"})
        else:
            planned.append(
                {
                    "intent": (intent or "OTHER").upper(),
                    "gesture_id": gesture_id,
                    "anchor_word_index": cand["word_idx"],
                    "anchor_word": cand["word"],
                    "word_peak_ms": cand["word_peak_ms"],
                    "gesture_start_ms": placed["gesture_start_ms"],
                    "gesture_peak_ms": placed["gesture_peak_ms"],
                    "gesture_end_ms": placed["gesture_end_ms"],
                    "peak_error_ms": placed["peak_error_ms"],
                    "shift_ms": placed["shift_ms"],
                    "scores": {
                        "sem": cand["components"]["sem"],
                        "pros": cand["components"]["pros"],
                        "final": final_score,
                    },
                    "semantic_reason": cand.get("sem_reason") or "",
                    "semantic_rank": cand.get("sem_rank"),
                }
            )
    planned.sort(key=lambda item: item["gesture_start_ms"])
    return planned, dropped


def fill_gaps_with_other(
    line_info: Dict[str, Any],
    words: List[Dict[str, Any]],
    prosody_scores: Dict[int, float],
    intent_map: Dict[str, str],
    gesture_dict: Dict[str, Any],
    existing: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    dropped: List[Dict[str, Any]] = []
    other_id = intent_map.get("OTHER")
    if not other_id:
        return [], dropped
    start_ms = line_info.get("start_ms")
    end_ms = line_info.get("end_ms")
    if not isinstance(start_ms, (int, float)) or not isinstance(end_ms, (int, float)):
        return [], dropped
    line_start = float(start_ms)
    line_end = float(end_ms)
    if line_end <= line_start:
        return [], dropped

    ordered = sorted(existing, key=lambda item: item.get("gesture_start_ms", 0.0))
    gaps: List[Tuple[float, float]] = []
    cursor = line_start
    for item in ordered:
        s = item.get("gesture_start_ms")
        e = item.get("gesture_end_ms")
        if isinstance(s, (int, float)) and s > cursor:
            gaps.append((cursor, float(s)))
        if isinstance(e, (int, float)) and e > cursor:
            cursor = float(e)
    if cursor < line_end:
        gaps.append((cursor, line_end))

    planned: List[Dict[str, Any]] = []
    other_duration_ms = gesture_duration_ms(gesture_dict, other_id)
    other_peak = gesture_peak_ms(gesture_dict, other_id, other_duration_ms)
    other_weights = INTENT_WEIGHT_TABLE["OTHER"]

    for gap_start, gap_end in gaps:
        gap_candidates = []
        for idx in line_info.get("word_indices", []):
            word = words[idx]
            w_start = word.get("start_ms")
            w_end = word.get("end_ms")
            if not isinstance(w_start, (int, float)) or not isinstance(w_end, (int, float)):
                continue
            if w_start < gap_start or w_end > gap_end:
                continue
            peak = word_mid_ms(word)
            if peak is None:
                continue
            pros = prosody_scores.get(idx, 0.0)
            final = other_weights["w_sem"] * 0.0 + other_weights["w_pros"] * pros
            gap_candidates.append(
                {
                    "word_idx": idx,
                    "word": word.get("text") or "",
                    "word_peak_ms": peak,
                    "final_score": final,
                    "components": {"sem": 0.0, "pros": pros},
                    "sem_rank": None,
                    "sem_reason": "",
                }
            )
        gap_candidates.sort(key=lambda item: item["final_score"], reverse=True)

        for cand in gap_candidates:
            placed, reason = try_place_candidate(
                cand,
                (gap_start, gap_end),
                other_peak,
                other_duration_ms,
                ordered + planned,
                0.0,
            )
            if placed is None:
                dropped.append({**cand, "dropped_reason": reason or "unplaced"})
                continue
            planned.append(
                {
                    "intent": "OTHER",
                    "gesture_id": other_id,
                    "anchor_word_index": cand["word_idx"],
                    "anchor_word": cand["word"],
                    "word_peak_ms": cand["word_peak_ms"],
                    "gesture_start_ms": placed["gesture_start_ms"],
                    "gesture_peak_ms": placed["gesture_peak_ms"],
                    "gesture_end_ms": placed["gesture_end_ms"],
                    "peak_error_ms": placed["peak_error_ms"],
                    "shift_ms": placed["shift_ms"],
                    "scores": {
                        "sem": 0.0,
                        "pros": cand["components"]["pros"],
                        "final": cand["final_score"],
                    },
                    "semantic_reason": "",
                    "semantic_rank": None,
                }
            )
    planned.sort(key=lambda item: item["gesture_start_ms"])
    return planned, dropped


def build_line_plan(
    line_info: Dict[str, Any],
    weights: Dict[str, float],
    priority: int,
    gesture_plan: List[Dict[str, Any]],
    dropped: List[Dict[str, Any]],
    llm_raw_output: str,
) -> Dict[str, Any]:
    start_ms = line_info.get("start_ms")
    end_ms = line_info.get("end_ms")
    duration_ms = None
    if isinstance(start_ms, (int, float)) and isinstance(end_ms, (int, float)):
        duration_ms = float(end_ms) - float(start_ms)
    return {
        "line_id": line_info.get("line_id"),
        "intent": line_info.get("intent"),
        "sentence": line_info.get("sentence") or "",
        "start_idx": line_info.get("start_idx"),
        "end_idx": line_info.get("end_idx"),
        "start_ms": start_ms,
        "end_ms": end_ms,
        "duration_ms": duration_ms,
        "priority": priority,
        "weights": weights,
        "intent_anchor_raw_output": llm_raw_output or "",
        "dropped_candidates": dropped,
        "gesture_plan": gesture_plan,
    }


def build_slots_from_plans(
    lines_plan: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    slots: List[Dict[str, Any]] = []
    slot_id = 1
    for line in lines_plan:
        intent = line.get("intent")
        line_id = line.get("line_id")
        for item in line.get("gesture_plan") or []:
            idx = item.get("anchor_word_index")
            if not isinstance(idx, int) or not (0 <= idx < len(words)):
                continue
            word = words[idx]
            start_ms = word.get("start_ms")
            end_ms = word.get("end_ms")
            slots.append(
                {
                    "slot_id": f"slot_{slot_id}",
                    "span_start_index": idx,
                    "span_end_idx": idx,
                    "anchor_text": word.get("text") or item.get("anchor_word") or "",
                    "anchor_start_ms": start_ms,
                    "anchor_end_ms": end_ms,
                    "reason": item.get("semantic_reason") or "",
                    "gesture_id": item.get("gesture_id"),
                    "gesture_start_ms": item.get("gesture_start_ms"),
                    "gesture_end_ms": item.get("gesture_end_ms"),
                    "gesture_peak_ms": item.get("gesture_peak_ms"),
                    "word_peak_ms": item.get("word_peak_ms"),
                    "peak_error_ms": item.get("peak_error_ms"),
                    "shift_ms": item.get("shift_ms"),
                    "scores": item.get("scores") or {},
                    "intent": intent,
                    "line_id": line_id,
                }
            )
            slot_id += 1
    return slots


def build_response_json(
    intent_anchor_input: dict,
    lines_plan: List[Dict[str, Any]],
    slots: List[Dict[str, Any]],
) -> dict:
    response: Dict[str, Any] = {
        "utterance_id": intent_anchor_input.get("utterance_id"),
        "lines": lines_plan,
        "gesture_slots": slots,
    }
    for key in ("intent_text", "intent_labels", "speech_text", "text"):
        if key in intent_anchor_input:
            response[key] = intent_anchor_input[key]
    return response


def plan_from_intent_anchor_input(
    intent_anchor_input: dict,
    generator,
    gen_kwargs: Dict[str, Any],
    gesture_dict: Dict[str, Any],
) -> dict:
    if not isinstance(gesture_dict, dict):
        gesture_dict = {}
    words = intent_anchor_input.get("words") or []
    if not words:
        return build_response_json(intent_anchor_input, [], [])
    lines = extract_utterance_lines(intent_anchor_input)
    mapped_lines = map_lines_to_word_ranges(lines, words)
    intent_map = build_intent_gesture_map(gesture_dict)

    lines_plan: List[Dict[str, Any]] = []
    for line_info in mapped_lines:
        intent = line_info.get("intent")
        weights, priority = intent_params(intent)
        sentence = line_info.get("sentence") or ""
        candidates_list = build_candidates_list(words, line_info["word_indices"])
        prompt = build_prompt(sentence, candidates_list)
        result = generator(prompt, **gen_kwargs)[0]["generated_text"]
        raw_output = result
        selected_indices = parse_index_candidates(result, line_info["word_indices"])
        if selected_indices:
            sem_scores = {}
            sem_meta = {}
            for rank, word_idx in enumerate(selected_indices):
                sem_scores[word_idx] = 1.0 / (float(rank) + 1.0)
                sem_meta[word_idx] = {
                    "rank": rank,
                    "reason": "",
                    "span": words[word_idx].get("text") or "",
                }
        else:
            candidates = parse_semantic_candidates(result)
            if not candidates:
                fallback_lines = parse_word_reason_lines(result)
                candidates = [
                    {"rank": idx, "span": span, "reason": reason}
                    for idx, (span, reason) in enumerate(fallback_lines)
                ]
            sem_scores, sem_meta = map_semantic_scores(candidates, words, line_info["word_indices"])
        prosody_scores = compute_prosody_scores(words, line_info["word_indices"])
        ranked_all = build_ranked_candidates(
            words,
            line_info["word_indices"],
            weights,
            sem_scores,
            sem_meta,
            prosody_scores,
        )
        intent_label = (intent or "OTHER").upper()
        gesture_id = intent_map.get(intent_label, "NONE")
        duration_ms = gesture_duration_ms(gesture_dict, gesture_id)
        gesture_plan, dropped = build_gesture_plan_for_line(
            line_info,
            words,
            ranked_all,
            intent_label,
            gesture_id,
            gesture_dict,
            duration_ms,
        )
        other_plan, other_dropped = fill_gaps_with_other(
            line_info,
            words,
            prosody_scores,
            intent_map,
            gesture_dict,
            gesture_plan,
        )
        dropped.extend(other_dropped)
        gesture_plan = sorted(gesture_plan + other_plan, key=lambda item: item["gesture_start_ms"])
        if not gesture_plan:
            other_id = intent_map.get("OTHER")
            if other_id:
                other_weights = INTENT_WEIGHT_TABLE["OTHER"]
                other_ranked = build_ranked_candidates(
                    words,
                    line_info["word_indices"],
                    other_weights,
                    sem_scores,
                    sem_meta,
                    prosody_scores,
                )
                other_duration_ms = gesture_duration_ms(gesture_dict, other_id)
                other_fallback, other_fallback_dropped = build_gesture_plan_for_line(
                    line_info,
                    words,
                    other_ranked,
                    "OTHER",
                    other_id,
                    gesture_dict,
                    other_duration_ms,
                )
                dropped.extend(other_fallback_dropped)
                gesture_plan = other_fallback
        lines_plan.append(
            build_line_plan(
                line_info,
                weights,
                priority,
                gesture_plan,
                dropped,
                raw_output,
            )
        )

    slots = build_slots_from_plans(lines_plan, words)
    return build_response_json(intent_anchor_input, lines_plan, slots)


def normalize_token(token: str) -> str:
    return token.strip(" \t\"'`“”‘’「」『』[](){}.,;:!?").lower()


def tokenize_text(text: str) -> List[str]:
    tokens = []
    for raw in str(text).strip().split():
        norm = normalize_token(raw)
        if norm:
            tokens.append(norm)
    return tokens


def find_token_span(tokens: List[str], word_tokens: List[str], start_idx: int = 0) -> Tuple[int, int] | None:
    if not tokens:
        return None
    n = len(tokens)
    for i in range(start_idx, len(word_tokens) - n + 1):
        if word_tokens[i:i + n] == tokens:
            return (i, i + n - 1)
    return None


def is_boundary_word(text: str) -> bool:
    value = (text or "").strip()
    if not value:
        return False
    return value[-1] in BOUNDARY_TOKENS


def segment_by_punctuation(words: List[Dict[str, Any]]) -> List[Tuple[int, int]]:
    segments: List[Tuple[int, int]] = []
    start = 0
    for idx, word in enumerate(words):
        if is_boundary_word(word.get("text", "")):
            segments.append((start, idx))
            start = idx + 1
    if start < len(words):
        segments.append((start, len(words) - 1))
    return segments


def zscore(values: List[float | None]) -> List[float]:
    valid = [v for v in values if isinstance(v, (int, float))]
    if not valid:
        return [0.0 for _ in values]
    mean = sum(valid) / len(valid)
    var = sum((v - mean) ** 2 for v in valid) / max(1, len(valid))
    std = math.sqrt(var) if var > 1e-12 else 0.0
    scores = []
    for v in values:
        if not isinstance(v, (int, float)) or std == 0.0:
            scores.append(0.0)
        else:
            scores.append((v - mean) / std)
    return scores


def sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def word_mid_ms(word: Dict[str, Any]) -> float | None:
    start = word.get("start_ms")
    end = word.get("end_ms")
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return (float(start) + float(end)) / 2.0
    return None


def compute_prosody_scores(
    words: List[Dict[str, Any]],
    indices: List[int],
) -> Dict[int, float]:
    energy_vals = []
    f0_vals = []
    dur_vals = []
    pause_vals = []
    for idx in indices:
        word = words[idx]
        prosody = word.get("prosody") or {}
        energy_vals.append(prosody.get("mean_energy_db", word.get("mean_energy_db")))
        f0_vals.append(prosody.get("mean_f0_hz", word.get("mean_f0_hz")))
        start = word.get("start_ms")
        end = word.get("end_ms")
        dur_vals.append(float(end - start) if isinstance(start, (int, float)) and isinstance(end, (int, float)) else None)
        pause_vals.append(prosody.get("post_pause_ms", word.get("post_pause_ms")))

    energy_z = zscore(energy_vals)
    f0_z = zscore(f0_vals)
    dur_z = zscore(dur_vals)
    pause_z = zscore(pause_vals)

    raw_scores: Dict[int, float] = {}
    for local_idx, word_idx in enumerate(indices):
        word = words[word_idx]
        boundary_bonus = 0.2 if is_boundary_word(word.get("text", "")) else 0.0
        raw = (
            0.45 * energy_z[local_idx]
            + 0.25 * f0_z[local_idx]
            + 0.15 * dur_z[local_idx]
            + 0.15 * pause_z[local_idx]
            + boundary_bonus
        )
        raw_scores[word_idx] = sigmoid(raw)
    return raw_scores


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


def find_word_index(word: str, words: List[Dict[str, Any]], used: set[int]) -> int | None:
    word_texts = [w.get("text") or "" for w in words]
    for idx, text in enumerate(word_texts):
        if idx in used:
            continue
        if text == word:
            return idx
    for idx, text in enumerate(word_texts):
        if idx in used:
            continue
        if text.lower() == word.lower():
            return idx
    norm_words = [normalize_token(t) for t in word_texts]
    norm_word = normalize_token(word)
    if not norm_word:
        return None
    for idx, text in enumerate(norm_words):
        if idx in used:
            continue
        if text == norm_word:
            return idx
    return None


def map_words_to_slots(lines: List[Tuple[str, str]], words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    slots: List[Dict[str, Any]] = []
    used: set[int] = set()
    for word, reason in lines:
        start_idx = end_idx = None
        if " " in word:
            span = find_quote_span(word, words)
            if span is not None:
                start_idx, end_idx = span
        if start_idx is None or end_idx is None:
            idx = find_word_index(word, words, used)
            if idx is None:
                continue
            start_idx = end_idx = idx
        anchor_idx = (start_idx + end_idx) // 2
        if anchor_idx in used:
            continue
        used.add(anchor_idx)
        slots.append(
            {
                "index": anchor_idx,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "word": word,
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
                "span_start_index": start_idx,
                "span_end_idx": end_idx,
                "anchor_text": slot_input.get("word") or words[idx].get("text"),
                "anchor_start_ms": start_ms,
                "anchor_end_ms": end_ms,
                "reason": slot_input.get("reason") or "",
            }
        )
    response = {"gesture_slots": slots}
    for key in ("intent_text", "intent_labels", "speech_text"):
        if key in intent_anchor_input:
            response[key] = intent_anchor_input[key]
    return response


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
    ap.add_argument("--gesture-dict", default="runs/demo/gesture_dict_test.json",
                    help="Gesture dictionary JSON for intent->gesture mapping.")
    args = ap.parse_args()

    input_json_path = Path(args.input_json)
    alignment_path = Path(args.alignment_json) if args.alignment_json else None
    intent_anchor_input = ensure_input_json(
        input_json_path,
        alignment_path,
        args.utterance_index,
        fill_pauses=args.fill_pauses_from_silences,
    )

    words = trim_words(intent_anchor_input.get("words") or [], args.max_words)
    if not words:
        raise ValueError("No words available to choose from. Check input text or words list.")
    if len(words) != len(intent_anchor_input.get("words") or []):
        intent_anchor_input = dict(intent_anchor_input)
        intent_anchor_input["words"] = words
    prompt_candidates = build_candidates_list(words, list(range(len(words))))
    prompt_hint = build_prompt(extract_text(intent_anchor_input), prompt_candidates)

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
        input_len = len(tokenizer(prompt_hint).get("input_ids", []))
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

    gesture_dict_path = Path(args.gesture_dict)
    if not gesture_dict_path.exists():
        raise FileNotFoundError(f"Gesture dict not found: {gesture_dict_path}")
    gesture_dict = json.loads(gesture_dict_path.read_text(encoding="utf-8"))
    response_json = plan_from_intent_anchor_input(intent_anchor_input, generator, generation_kwargs, gesture_dict)

    if args.output:
        Path(args.output).write_text(json.dumps(response_json, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print(json.dumps(response_json, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
