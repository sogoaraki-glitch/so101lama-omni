#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLaMA-Omni: その場録音/外部音声/JSONから
  → 推論（S2S対応）
  → unit化
  → WAV生成（CodeHiFiGAN, duration predictor対応）
  → テキスト表示 ＆ Enter で再生
まで一括実行するオールインワン。

主なオプション:
  --mic               : その場で録音して入力（ffmpeg→arecord→sounddeviceの順にフォールバック）
  --audio-file PATH   : 既存の音声ファイルを直接入力
  --root              : question.json / answer.json / answer_wav/ の置き場
  --no-s2s            : S2Sを無効（テキストのみ）
  --skip-infer        : 推論をスキップ（既存 answer.json 利用）
  --skip-vocode       : ボコーダをスキップ（WAV生成しない）
  --no-play           : 自動再生しない（バッチ生成用途）
"""

import os
import sys
import json
import glob
import time
import shlex
import argparse
import subprocess
import re
from pathlib import Path
import math
import torch

# ==============
# REPO 位置推定
# ==============
HERE = Path(__file__).resolve().parent
REPO = HERE
for cand in [HERE, HERE.parent, HERE.parent.parent, HERE.parent.parent.parent]:
    if (cand / "omni_speech").exists() and (cand / "fairseq").exists():
        REPO = cand
        break

# Pythonからfairseq等を直接importする可能性があるため、REPOをsys.path先頭へ
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ===========
# ユーティリティ
# ===========
def run(cmd: str, env=None):
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.Popen(cmd, shell=True, env=env)
    proc.wait()
    if proc.returncode != 0:
        sys.exit(proc.returncode)


def which(cmd: str) -> bool:
    from shutil import which as _which
    return _which(cmd) is not None


def play_wav(path: str):
    """ffplay or aplay で再生（存在する方を使う）。なければ警告のみ。"""
    for cmd in (
        f'ffplay -nodisp -autoexit -loglevel quiet {shlex.quote(path)}',
        f'aplay {shlex.quote(path)}'
    ):
        try:
            return subprocess.run(cmd, shell=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
    print("再生コマンド(ffplay/aplay)が見つかりません。", file=sys.stderr)
    return None


def detect_model_dir(candidates=()):
    """config.json を含むディレクトリを探索して返す。見つからなければ None。"""
    search_roots = [REPO / "Llama-3.1-8B-Omni", Path.home() / "models"]
    search_roots += [Path(p) for p in candidates if p]
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("config.json"):
            return str(p.parent)
    return None


def pick_texts(answer_json: Path):
    """answer.json(JSONL)からtextっぽいフィールドを収集して返す。"""
    texts = []
    p = Path(answer_json)
    if not p.exists():
        return texts
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except Exception:
                continue
            for k in ("prediction", "text", "response", "answer", "output_text"):
                if k in o and o[k]:
                    texts.append(str(o[k]))
                    break
    return texts


DEFAULT_SPEECH_PROMPT = (
    "<speech>\n"
    "あなたはユーザーとフレンドリーな日常会話をしています。"
    "ユーザーと同じ言語で、自然かつ短く返答してください。\n"
    "\n"
    "重要（出力は文字列のみ。JSONは出力しない）:\n"
    "- 出力は1行または2行のみ。\n"
    "- 各行は必ず「1文だけ」。行末は「。」または「.」を1回だけ置いて終える（文中に句点を追加しない）。\n"
    "- 各行の先頭に、角括弧の意図タグを付け、その後に半角スペース、続けて本文を出力する。\n"
    "  形式: [INTENT] 本文\n"
    "- 1文（=1行）につき意図は1つ。\n"
    "- 必要な形式以外の行、説明、注釈、マークアップは絶対に出力しない。\n"
    "\n"
    "自己言及ルール:\n"
    "- 自分のことを言うときは「私/僕/I」を使わず、「SO-101」を使う（例: 「SO-101は〜」）。\n"
    "- 「家庭用ロボット」などの設定説明やペルソナ付与はしない。\n"
    "\n"
    "意図ラベル:\n"
    "GREET, YES, NO, THANKS, SORRY, ATTN, ACK, THINK, EXPLAIN, EMPHASIS, ENUMERATE, SHOW, OFFER, REQUEST, SUGGEST, CLOSE, OTHER\n"
    "\n"
    "フォールバック:\n"
    "- どれにも自然に当てはまらない場合は [OTHER] もしくは [OTHER:短いメモ] を使ってよい。\n"
)



def load_chat_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            entries.append(obj)
    return entries


def append_chat_log(path: Path, entries: list[dict]) -> None:
    if not entries:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for entry in entries:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def format_chat_history(entries: list[dict], max_turns: int) -> str:
    if max_turns <= 0:
        return ""
    turns = []
    for entry in entries:
        role = (entry.get("role") or "").lower()
        text = (entry.get("text") or "").strip()
        if role not in ("user", "assistant"):
            continue
        if not text:
            continue
        label = "User" if role == "user" else "Assistant"
        turns.append(f"{label}: {text}")
    if not turns:
        return ""
    tail = turns[-max_turns * 2:]
    return "\n".join(tail)


def build_prompt_with_history(base_prompt: str, history: str) -> str:
    if not history:
        return base_prompt
    return (
        f"{base_prompt}\n\n"
        "Conversation so far:\n"
        f"{history}\n\n"
        "Now respond to the user's next speech."
    )


def transcribe_audio(audio_path: Path, model_name: str) -> str:
    try:
        import whisper
    except Exception:
        return ""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = whisper.load_model(model_name, device=device)
    result = model.transcribe(str(audio_path), fp16=(device == "cuda"))
    text = (result or {}).get("text") or ""
    return text.strip()


def sort_wav_paths(wav_paths):
    """0_pred.wav など数値prefix付きファイルをインデックス順に並べる。"""
    def _key(p):
        stem = Path(p).stem
        prefix = stem.split("_", 1)[0]
        try:
            return int(prefix)
        except ValueError:
            return float("inf")
    return sorted(wav_paths, key=_key)


def write_question_file_for_audio(audio_path: Path, out_path: Path, prompt: str = DEFAULT_SPEECH_PROMPT) -> Path:
    """
    単一の音声ファイルから question.json 相当のエントリを作成して保存する。
    """
    audio_path = audio_path.expanduser().resolve()
    qid = audio_path.stem or f"audio_{int(time.time())}"
    payload = [{
        "id": qid,
        "speech": audio_path.as_posix(),
        "conversations": [{
            "from": "human",
            "value": prompt
        }]
    }]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def load_jsonl_records(json_path: Path):
    records = []
    if not json_path.exists():
        return records
    with open(json_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def load_unit_sequences(unit_path: Path):
    sequences = []
    if not unit_path.exists():
        return sequences
    with open(unit_path, "r", encoding="utf-8") as f:
        for line in f:
            toks = [tok for tok in line.strip().split() if tok]
            if toks:
                try:
                    sequences.append([int(tok) for tok in toks])
                except ValueError:
                    sequences.append([])
            else:
                sequences.append([])
    return sequences


def load_unit_durations(duration_path: Path):
    p = Path(duration_path)
    if not p.exists():
        return []
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    durations = []
    for entry in data:
        if isinstance(entry, list):
            durations.append([int(max(1, v)) for v in entry])
    return durations


# ===================
# Intent-Anchor用前処理ユーティリティ
# ===================
def _derive_pauses(words, silences):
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


def build_intent_anchor_input_from_alignment(alignment_path: Path, utterance_index: int = 0, fill_pauses: bool = False) -> dict:
    data = json.loads(alignment_path.read_text(encoding="utf-8"))
    utts = data.get("utterances", [])
    if not utts:
        raise ValueError(f"no utterances in {alignment_path}")
    if utterance_index < 0 or utterance_index >= len(utts):
        raise IndexError(f"utterance_index {utterance_index} out of range (0..{len(utts)-1})")
    utt = utts[utterance_index]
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
        words_out = _derive_pauses(words_out, silences_out)

    return {
        "utterance_id": utt.get("utterance_id"),
        "text": text_block.get("raw") if isinstance(text_block, dict) else utt.get("text"),
        "language": text_block.get("language") if isinstance(text_block, dict) else utt.get("language"),
        "total_duration_ms": audio_block.get("duration_ms"),
        "words": words_out,
        "silences": silences_out,
    }


def build_ctc_segments(best_path, blank_id, frame_ms):
    segments = []
    if not best_path or frame_ms <= 0:
        return segments
    current = None
    for frame_idx, tok in enumerate(best_path):
        token = None if tok == blank_id else tok
        if current and current["token"] == token:
            current["end_frame"] = frame_idx + 1
        else:
            if current:
                segments.append(current)
            current = {
                "token": token,
                "start_frame": frame_idx,
                "end_frame": frame_idx + 1,
            }
    if current:
        segments.append(current)

    for seg in segments:
        seg["start_ms"] = seg["start_frame"] * frame_ms
        seg["end_ms"] = seg["end_frame"] * frame_ms
    return segments


def detect_silences(times_ms, energy_db, threshold_db=-40.0, min_silence_ms=80.0):
    if not times_ms or len(times_ms) != len(energy_db):
        return []
    silences = []
    current = None
    hop = times_ms[1] - times_ms[0] if len(times_ms) > 1 else min_silence_ms
    min_frames = max(1, int(math.ceil(min_silence_ms / hop)))
    for idx, (t, e) in enumerate(zip(times_ms, energy_db)):
        if e <= threshold_db:
            if current is None:
                current = {"start_ms": t, "start_idx": idx}
            current["end_ms"] = t + hop
            current["end_idx"] = idx
        else:
            if current is not None:
                length_frames = current["end_idx"] - current["start_idx"] + 1
                if length_frames >= min_frames:
                    silences.append({
                        "start_ms": current["start_ms"],
                        "end_ms": current["end_ms"],
                        "dur_ms": current["end_ms"] - current["start_ms"],
                    })
                current = None
    if current is not None:
        length_frames = current["end_idx"] - current["start_idx"] + 1
        if length_frames >= min_frames:
            silences.append({
                "start_ms": current["start_ms"],
                "end_ms": current["end_ms"],
                "dur_ms": current["end_ms"] - current["start_ms"],
            })
    return silences


def extract_prosody_features(wav_path: Path, target_sr: int):
    try:
        import librosa
        import numpy as np
    except ImportError:
        print("[prosody] librosa が無いため F0/エネルギー解析をスキップします。", file=sys.stderr)
        return None
    y, sr = librosa.load(wav_path.as_posix(), sr=target_sr)
    if y.size == 0:
        return None
    hop_length = max(1, int(sr * 0.01))  # 10ms
    frame_length = hop_length * 4
    try:
        f0, voiced_flag, voiced_prob = librosa.pyin(
            y,
            fmin=50,
            fmax=600,
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length,
        )
    except Exception as e:
        print(f"[prosody] librosa.pyin でエラー: {e}", file=sys.stderr)
        f0 = None
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    frame_ids = range(len(rms))
    times = librosa.frames_to_time(
        frame_ids, sr=sr, hop_length=hop_length
    ) * 1000.0
    energy_db_arr = librosa.amplitude_to_db(rms + 1e-9, ref=1.0)
    if f0 is not None:
        f0 = np.nan_to_num(f0, nan=0.0).tolist()
    else:
        f0 = [0.0] * len(times)
    energy_db = energy_db_arr.tolist()
    times_ms = times.tolist()
    silences = detect_silences(times_ms, energy_db)
    return {
        "frame_hop_ms": (hop_length / sr) * 1000.0,
        "f0_hz": f0,
        "energy_db": energy_db,
        "times_ms": times_ms,
        "silences": silences,
    }


def tokenize_words(text: str):
    if not text:
        return []
    tokens = re.findall(r"\S+", text.strip())
    if tokens:
        return tokens
    stripped = text.strip()
    return [stripped] if stripped else []


def build_word_unit_spans(text: str, num_units: int):
    words = tokenize_words(text)
    if not words or num_units <= 0:
        return []
    weights = [max(1, len(w)) for w in words]
    total_weight = sum(weights)
    spans = []
    assigned_units = 0
    remaining_units = num_units
    for idx, (word, weight) in enumerate(zip(words, weights)):
        remaining_words = len(words) - idx - 1
        if idx == len(words) - 1:
            unit_len = remaining_units
        else:
            scaled = round(weight / total_weight * num_units)
            scaled = max(1, scaled)
            if scaled > remaining_units - remaining_words:
                scaled = max(1, remaining_units - remaining_words)
            unit_len = max(1, min(scaled, remaining_units))
        start = assigned_units
        end = min(num_units, start + unit_len)
        spans.append({
            "word_idx": idx,
            "start_unit": start,
            "end_unit": end,
            "text": word,
        })
        assigned_units = end
        remaining_units = max(0, num_units - assigned_units)
    if spans:
        spans[-1]["end_unit"] = num_units
    return spans


def load_duration_model(vocoder_cfg: Path, vocoder_ckpt: Path, load_weights: bool = True):
    with open(vocoder_cfg, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not load_weights:
        return None, cfg
    try:
        from fairseq.models.text_to_speech.codehifigan import CodeGenerator as CodeHiFiGANModel
    except ImportError as e:
        print(f"[meta] fairseq import error: {e}", file=sys.stderr)
        return None, cfg
    import torch

    model = CodeHiFiGANModel(cfg)
    state = torch.load(str(vocoder_ckpt), map_location="cpu")
    model.load_state_dict(state["generator"])
    model.eval()
    model.remove_weight_norm()
    return model, cfg


def predict_unit_frames(model, unit_ids):
    if not unit_ids:
        return []
    if model is None:
        return [1] * len(unit_ids)
    import torch
    with torch.no_grad():
        codes = torch.LongTensor(unit_ids).view(1, -1)
        reps = model.dict(codes).transpose(1, 2)
        if getattr(model, "dur_predictor", None) is None:
            return [1] * len(unit_ids)
        log_dur_pred = model.dur_predictor(reps.transpose(1, 2))
        dur_out = torch.clamp(torch.round((torch.exp(log_dur_pred) - 1)).long(), min=1)
        return dur_out.view(-1).cpu().tolist()


def read_wav_length(wav_path: Path, fallback_sr: int):
    frames, sr = 0, fallback_sr
    try:
        import soundfile as sf
        info = sf.info(str(wav_path))
        frames, sr = info.frames, info.samplerate or fallback_sr
    except Exception:
        import wave
        try:
            with wave.open(str(wav_path), "rb") as wf:
                frames = wf.getnframes()
                sr = wf.getframerate() or fallback_sr
        except Exception:
            frames = 0
            sr = fallback_sr
    return frames, sr


def normalize_text(text: str) -> str:
    return (text or "").strip()


def iter_word_matches(text: str):
    return list(re.finditer(r"\S+", text or ""))


def classify_silence(dur_ms: float) -> str:
    if dur_ms is None:
        return "unknown"
    if dur_ms >= 500.0:
        return "long_pause"
    return "short_pause"


def extract_series_stats(times, values, start_ms, end_ms, treat_zero_as_none=False):
    if not times or not values:
        return None
    selected = []
    for t, v in zip(times, values):
        if t < start_ms or t > end_ms:
            continue
        val = v
        if treat_zero_as_none and (val is None or val == 0):
            continue
        if val is None:
            continue
        selected.append(val)
    if not selected:
        return None
    return {
        "mean": float(sum(selected) / len(selected)),
        "min": float(min(selected)),
        "max": float(max(selected)),
    }


def detect_adjacent_pause(word_start_ms, word_end_ms, silences, direction="pre"):
    if not silences:
        return 0.0
    if direction == "pre":
        candidates = [s for s in silences if s["end_ms"] <= word_start_ms]
        if not candidates:
            return 0.0
        pause = max(candidates, key=lambda s: s["end_ms"])
        gap = word_start_ms - pause["end_ms"]
        return pause["dur_ms"] if gap < 200.0 else 0.0
    else:
        candidates = [s for s in silences if s["start_ms"] >= word_end_ms]
        if not candidates:
            return 0.0
        pause = min(candidates, key=lambda s: s["start_ms"])
        gap = pause["start_ms"] - word_end_ms
        return pause["dur_ms"] if gap < 200.0 else 0.0


def build_alignment_metadata(answer_json, unit_path, wav_paths, vocoder_ckpt, vocoder_cfg, out_path, unit_durations=None, generation_params=None, model_name=None, language="en"):
    records = load_jsonl_records(answer_json)
    unit_sequences = load_unit_sequences(unit_path)
    wav_paths = [Path(p) for p in wav_paths]
    total = min(len(records), len(unit_sequences), len(wav_paths))
    if total == 0:
        return None

    durations_available = bool(unit_durations)
    model, cfg = load_duration_model(vocoder_cfg, vocoder_ckpt, load_weights=not durations_available)
    if model is None and not durations_available:
        return None
    sample_rate = int((cfg or {}).get("sampling_rate", 16000))

    utterances = []
    for idx in range(total):
        record = records[idx]
        units = unit_sequences[idx]
        wav_path = wav_paths[idx]
        unit_frames = []
        if unit_durations and idx < len(unit_durations):
            unit_frames = [int(max(1, v)) for v in unit_durations[idx][:len(units)]]
        if not unit_frames or len(unit_frames) != len(units):
            unit_frames = predict_unit_frames(model, units)
        frames, sr = read_wav_length(wav_path, sample_rate)
        sr = sr or sample_rate
        duration_ms = (frames / sr * 1000.0) if frames and sr else 0.0
        frame_total = sum(unit_frames) if unit_frames else len(units)
        frame_total = max(frame_total, 1)
        samples_per_frame = (frames / frame_total) if frame_total else 0.0
        frame_ms = (samples_per_frame / sr * 1000.0) if sr and samples_per_frame else 0.0
        spans = []
        cursor = 0
        for unit_idx, unit_id in enumerate(units):
            dur_frames = unit_frames[unit_idx] if unit_idx < len(unit_frames) else 1
            dur_frames = int(max(1, dur_frames))
            start_frame = cursor
            end_frame = cursor + dur_frames
            start_ms = start_frame * frame_ms if frame_ms else 0.0
            end_ms = end_frame * frame_ms if frame_ms else start_ms
            spans.append({
                "unit_idx": unit_idx,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "dur_frames": dur_frames,
            })
            cursor = end_frame
        unit_rate_hz = (frame_total * sr / frames) if frames and sr else None

        best_path = record.get("ctc_best_path") or []
        blank_id = record.get("ctc_blank_id")
        if blank_id is None:
            blank_id = int((cfg or {}).get("num_embeddings", 1000))
        best_path = [int(b) for b in best_path]
        ctc_segments = build_ctc_segments(best_path, blank_id, frame_ms)

        raw_text = record.get("prediction", "")
        normalized_text = normalize_text(raw_text)
        word_spans = build_word_unit_spans(raw_text, len(units))
        if spans:
            for ws in word_spans:
                start_unit = min(max(ws["start_unit"], 0), len(spans) - 1)
                end_unit = max(ws["end_unit"] - 1, start_unit)
                end_unit = min(end_unit, len(spans) - 1)
                ws["start_ms"] = spans[start_unit]["start_ms"]
                ws["end_ms"] = spans[end_unit]["end_ms"]

        prosody = extract_prosody_features(wav_path, sr)
        times = prosody["times_ms"] if prosody else []
        f0_vals = prosody["f0_hz"] if prosody else []
        energy_vals = prosody["energy_db"] if prosody else []
        frame_hop_ms = prosody["frame_hop_ms"] if prosody else None
        silence_entries = []
        if prosody:
            for s in prosody.get("silences", []):
                silence_entries.append({
                    "start_ms": s["start_ms"],
                    "end_ms": s["end_ms"],
                    "dur_ms": s["dur_ms"],
                    "type": classify_silence(s["dur_ms"]),
                })

        word_matches = iter_word_matches(normalized_text)
        words_data = []
        for w_idx, span in enumerate(word_spans):
            start_ms = span.get("start_ms", 0.0)
            end_ms = span.get("end_ms", start_ms)
            unit_start = span["start_unit"]
            unit_end = span["end_unit"]
            char_start = word_matches[w_idx].start() if w_idx < len(word_matches) else -1
            char_end = word_matches[w_idx].end() if w_idx < len(word_matches) else -1
            char_len = max(1, (char_end - char_start) if char_start >= 0 else len(span["text"]))
            duration_sec = max(0.001, (end_ms - start_ms) / 1000.0)
            f0_stats = extract_series_stats(times, f0_vals, start_ms, end_ms, treat_zero_as_none=True) or {}
            energy_stats = extract_series_stats(times, energy_vals, start_ms, end_ms) or {}

            words_data.append({
                "index": w_idx,
                "text": span["text"],
                "start_ms": start_ms,
                "end_ms": end_ms,
                "unit_start_idx": unit_start,
                "unit_end_idx": unit_end,
                "char_start": char_start,
                "char_end": char_end,
                "prosody": {
                    "mean_f0_hz": f0_stats.get("mean"),
                    "min_f0_hz": f0_stats.get("min"),
                    "max_f0_hz": f0_stats.get("max"),
                    "mean_energy_db": energy_stats.get("mean"),
                    "pre_pause_ms": detect_adjacent_pause(start_ms, end_ms, silence_entries, "pre"),
                    "post_pause_ms": detect_adjacent_pause(start_ms, end_ms, silence_entries, "post"),
                    "speed_char_per_sec": char_len / duration_sec if duration_sec > 0 else None,
                },
                "alignment": {
                    "ctc_confidence": 0.0,
                    "source_tokens": [],
                    "source_token_confidence": [],
                },
                "labels": {
                    "stress": "unknown",
                    "intonation": "unknown",
                    "role": "unknown",
                },
            })

        valid_f0 = [f for f in f0_vals if f]
        phrase_entry = {
            "index": 0,
            "text": normalized_text,
            "start_ms": 0.0,
            "end_ms": duration_ms,
            "word_indices": [w["index"] for w in words_data],
            "prosody": {
                "mean_f0_hz": (sum(valid_f0) / len(valid_f0)) if valid_f0 else None,
                "mean_energy_db": (sum(energy_vals) / len(energy_vals)) if energy_vals else None,
                "pitch_trend": "unknown",
            },
        }

        utterances.append({
            "utterance_id": record.get("question_id"),
            "source_id": record.get("question_id"),
            "audio": {
                "path": wav_path.as_posix(),
                "sample_rate": sr,
                "duration_ms": duration_ms,
            },
            "text": {
                "raw": raw_text,
                "normalized": normalized_text,
                "language": language,
            },
            "units": {
                "rate_hz": unit_rate_hz,
                "ids": units,
                "spans": spans,
            },
            "prosody_frames": {
                "frame_hop_ms": frame_hop_ms,
                "times_ms": times,
                "f0_hz": [None if (v is None or v == 0) else v for v in f0_vals],
                "energy_db": energy_vals,
            },
            "silences": silence_entries,
            "words": words_data,
            "phrases": [phrase_entry],
            "llm_meta": {
                "prompt_id": record.get("question_id"),
                "model_name": model_name,
                "generation_params": generation_params or {},
            },
        })

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"version": "1.0", "utterances": utterances}, f, ensure_ascii=False, indent=2)
    print(f"[meta] Alignment metadata saved: {out_path}")
    return out_path


def record_wav(out_path: Path, secs: float, sr: int, device: str | None):
    """
    その場録音を行い out_path に保存。
    優先順: ffmpeg → arecord → Python(sounddevice)
    """
    # 1) ffmpeg
    if which("ffmpeg"):
        dev = device if device else "default"
        # とりあえずALSA想定。PulseAudio/PipeWireなら --mic-device で "pulse" 指定を推奨
        fmt = "alsa"
        if device and str(device).startswith("pulse"):
            fmt = "pulse"
        cmd = (
            f'ffmpeg -y -f {fmt} -i {shlex.quote(dev)} '
            f'-ar {sr} -ac 1 -t {secs} -loglevel error {shlex.quote(out_path.as_posix())}'
        )
        try:
            print(f"[mic] ffmpeg で録音: device={dev}, {secs:.1f}s @{sr}Hz")
            subprocess.run(cmd, shell=True, check=True)
            return
        except Exception:
            print("[mic] ffmpeg録音に失敗。arecordへフォールバックします。", file=sys.stderr)

    # 2) arecord
    if which("arecord"):
        dev_opt = f"-D {shlex.quote(device)} " if device else ""
        cmd = (
            f'arecord -q -f S16_LE -c 1 -r {sr} {dev_opt}'
            f'--duration={int(round(secs))} {shlex.quote(out_path.as_posix())}'
        )
        try:
            print(f"[mic] arecord で録音: device={device or 'default'}, {secs:.1f}s @{sr}Hz")
            subprocess.run(cmd, shell=True, check=True)
            return
        except Exception:
            print("[mic] arecord録音に失敗。Python(sounddevice)へフォールバックします。", file=sys.stderr)

    # 3) Python: sounddevice
    try:
        import sounddevice as sd
        import soundfile as sf
        import numpy as np
        dur = float(secs)
        print(f"[mic] sounddevice で録音: {dur:.1f}s @{sr}Hz")
        data = sd.rec(int(dur * sr), samplerate=sr, channels=1, dtype="float32")
        sd.wait()
        sf.write(out_path.as_posix(), data, sr)
        return
    except Exception as e:
        print("[mic] 録音に失敗しました: ", e, file=sys.stderr)
        print("ffmpeg か arecord か sounddevice を用意してください。", file=sys.stderr)
        sys.exit(2)


def clamp_unit_file(unit_path: Path, vocoder_ckpt: Path):
    """
    answer.unit 内の unit インデックスを、CodeHiFiGAN の codebook サイズ内にクランプする。
    gather OOB などのクラッシュ回避用。forwardは走らせない。
    """
    abs_ckpt = (REPO / vocoder_ckpt) if not vocoder_ckpt.is_absolute() else vocoder_ckpt
    vmax = None
    try:
        cfg_path = abs_ckpt.parent / "config.json"
        if not cfg_path.exists():
            fallback = REPO / "vocoder/config.json"
            cfg_path = fallback if fallback.exists() else None
        if cfg_path is None or not cfg_path.exists():
            raise FileNotFoundError(f"vocoder config not found near {abs_ckpt}")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        num_embeddings = cfg.get("num_embeddings")
        if num_embeddings is None:
            from fairseq.models.text_to_speech.codehifigan import CodeGenerator as CodeHiFiGANModel
            import torch
            print(f"[unit-guard] Loading vocoder generator to read codebook: {abs_ckpt}")
            voc = CodeHiFiGANModel(cfg)
            state = torch.load(str(abs_ckpt), map_location="cpu")
            voc.load_state_dict(state["generator"])
            num_embeddings = int(voc.dict.num_embeddings)
        vmax = int(num_embeddings) - 1
        print(f"[unit-guard] codebook size = {vmax + 1}")
    except Exception as e:
        print(f"[unit-guard] codebook取得に失敗: {e}. クランプはスキップします。", file=sys.stderr)
        return

    tmp_path = unit_path.with_suffix(".clamped.unit")
    changed = False
    lines_in, lines_out = 0, 0
    with open(unit_path, "r", encoding="utf-8") as fin, open(tmp_path, "w", encoding="utf-8") as fout:
        for line in fin:
            lines_in += 1
            out_toks = []
            for tok in line.strip().split():
                try:
                    n = int(tok)
                except:
                    continue
                n2 = n
                if n2 < 0:
                    n2 = 0
                if vmax is not None and n2 > vmax:
                    n2 = vmax
                if n2 != n:
                    changed = True
                out_toks.append(str(n2))
            if out_toks:
                fout.write(" ".join(out_toks) + "\n")
                lines_out += 1

    if changed:
        tmp_path.replace(unit_path)
        print(f"[unit-guard] クランプ適用: {lines_in}行 → {lines_out}行を書き直し。")
    else:
        tmp_path.unlink(missing_ok=True)
        print("[unit-guard] クランプ不要。変更なし。")


# ===========
# メイン
# ===========
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="omni_speech/infer/examples",
                    help="入出力ルート（question.json, answer.json, answer_wav/）")
    ap.add_argument("--model-path", default=None,
                    help="モデルディレクトリ（config.json 直下）。未指定なら自動探索")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--conv-mode", default="llama_3")
    ap.add_argument("--input-type", default="mel")
    ap.add_argument("--mel-size", type=int, default=128)
    ap.add_argument("--num-chunks", type=int, default=1)
    ap.add_argument("--chunk-idx", type=int, default=0)
    ap.add_argument("--no-s2s", action="store_true", help="S2Sを無効（テキストのみ）")
    ap.add_argument("--device", type=str, default="cuda", help="cuda もしくは cpu")
    ap.add_argument("--max-new-tokens", type=int, default=256, help="LLM生成の最大トークン数（短くしたい場合に指定）")
    ap.add_argument("--load-8bit", action="store_true", help="モデルを8bitで読み込む（bitsandbytesが必要）")
    ap.add_argument("--load-4bit", action="store_true", help="モデルを4bitで読み込む（bitsandbytesが必要）")
    ap.add_argument("--intent-anchor-input-json", default="intent_anchor_input.json",
                    help="Intent-Anchor への前処理済み入力JSONの出力先（root からの相対パス可）")
    ap.add_argument("--fill-pauses-from-silences", action="store_true",
                    help="pre/post pause が無い場合に silences から補完して埋める")
    ap.add_argument("--skip-infer", action="store_true", help="推論をスキップ（既存answer.jsonを使用）")
    ap.add_argument("--skip-vocode", action="store_true", help="ボコーダをスキップ（WAV生成しない）")
    ap.add_argument("--no-play", action="store_true", help="再生しない（バッチ生成のみ）")
    ap.add_argument("--vocoder-ckpt", default="vocoder/g_00500000")
    ap.add_argument("--vocoder-cfg", default="vocoder/config.json")
    ap.add_argument("--output-language", default="en", help="メタJSONに記録する言語タグ")
    ap.add_argument("--alignment-json", default="answer_alignment.json",
                    help="ユニット→時間アライメント情報を書き出すJSONファイル（rootからの相対指定可）")
    ap.add_argument("--chat-log", default="conversation_log.jsonl",
                    help="Conversation log JSONL (root-relative unless absolute).")
    ap.add_argument("--no-chat-log", action="store_true",
                    help="Disable chat log usage.")
    ap.add_argument("--max-history-turns", type=int, default=4,
                    help="Max previous user/assistant turns to include.")
    ap.add_argument("--transcribe-user", action="store_true",
                    help="Transcribe user audio for chat history.")
    ap.add_argument("--asr-model", default="base",
                    help="Whisper model name for transcription.")

    # 録音/外部音声
    ap.add_argument("--mic", action="store_true",
                    help="その場でマイク録音して入力（ffmpeg→arecord→sounddevice の順に使用）")
    ap.add_argument("--mic-seconds", type=float, default=6.0, help="録音秒数")
    ap.add_argument("--mic-samplerate", type=int, default=16000, help="録音サンプリングレート")
    ap.add_argument("--mic-device", default=None,
                    help="録音デバイス指定（ffmpeg: hw:1,0 / arecord: plughw:1,0 / pulse 等）")
    ap.add_argument("--audio-file", default=None,
                    help="事前に録った音声を直接指定（WAV/FLAC/OGGなど libsndfile 対応）")

    args = ap.parse_args()

    # ルート類
    root = (REPO / args.root).resolve() if not Path(args.root).is_absolute() else Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    question_json = root / "question.json"
    answer_json = root / "answer.json"
    answer_unit = root / "answer.unit"
    wav_dir = root / "answer_wav"
    alignment_json = None
    if args.alignment_json:
        alignment_json = Path(args.alignment_json)
        if not alignment_json.is_absolute():
            alignment_json = root / alignment_json
    generated_wavs = None
    alignment_output = None
    unit_durations_path = root / "answer.unit_durations.json"
    unit_durations = []
    intent_anchor_input_json = Path(args.intent_anchor_input_json)
    if not intent_anchor_input_json.is_absolute():
        intent_anchor_input_json = root / intent_anchor_input_json

    # Conversation log
    chat_log_path = None
    if not args.no_chat_log and args.chat_log:
        chat_log_path = Path(args.chat_log)
        if not chat_log_path.is_absolute():
            chat_log_path = root / chat_log_path

    # 環境変数: 親のPYTHONPATHを残しつつ REPO を先頭へ
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH','')}"

    # モデルパス特定
    model_path = args.model_path or detect_model_dir()
    if not model_path:
        print("モデルディレクトリ(config.json直下)が見つかりません。--model-path を指定してください。", file=sys.stderr)
        sys.exit(2)

    # ========
    # 1) 推論
    # ========
    if not args.skip_infer:
        # 入力切り替え（question.json / audio-file / その場録音）
        infer_in = None
        mic_wav = None
        question_file = None
        auto_question_json = root / "question.auto.json"
        user_audio_path = None
        prompt_text = DEFAULT_SPEECH_PROMPT
        if chat_log_path:
            history = format_chat_history(load_chat_log(chat_log_path), args.max_history_turns)
            prompt_text = build_prompt_with_history(prompt_text, history)
        if args.mic:
            (root / "question_wav").mkdir(parents=True, exist_ok=True)
            mic_wav = root / "question_wav" / f"mic_{int(time.time())}.wav"
            record_wav(mic_wav, secs=args.mic_seconds, sr=args.mic_samplerate, device=args.mic_device or "default")
            question_file = write_question_file_for_audio(mic_wav, auto_question_json, prompt=prompt_text)
            user_audio_path = mic_wav
        elif args.audio_file:
            audio_path = Path(args.audio_file).expanduser()
            if not audio_path.exists():
                print(f"音声ファイルが見つかりません: {audio_path}", file=sys.stderr)
                sys.exit(2)
            question_file = write_question_file_for_audio(audio_path, auto_question_json, prompt=prompt_text)
            user_audio_path = audio_path
        else:
            if not question_json.exists():
                print(f"question.json が見つかりません: {question_json}", file=sys.stderr)
                sys.exit(2)
            question_file = question_json

        infer_in = f"--question-file {shlex.quote(str(question_file))}"

        cmd = (
            "python -m omni_speech.infer.infer "
            f"--model-path {shlex.quote(model_path)} "
            f"{infer_in} "
            f"--answer-file {shlex.quote(str(answer_json))} "
            f"--num-chunks {args.num_chunks} --chunk-idx {args.chunk_idx} "
            f"--temperature {args.temperature} "
            f"--conv-mode {shlex.quote(args.conv_mode)} "
            f"--input_type {shlex.quote(args.input_type)} "
            f"--mel_size {args.mel_size} "
            f"--max_new_tokens {args.max_new_tokens} "
            f"--device {shlex.quote(args.device)} "
            + ("--load-8bit " if args.load_8bit else "")
            + ("--load-4bit " if args.load_4bit else "")
            + ("--s2s" if not args.no_s2s else "")
        )
        run(cmd, env=env)

        if chat_log_path and user_audio_path:
            user_text = ""
            if args.transcribe_user:
                user_text = transcribe_audio(user_audio_path, args.asr_model)
            entries = [{
                "role": "user",
                "text": user_text,
                "audio_path": str(user_audio_path),
                "timestamp": time.time(),
            }]
            assistant_texts = pick_texts(answer_json)
            for text in assistant_texts:
                entries.append({
                    "role": "assistant",
                    "text": text,
                    "timestamp": time.time(),
                })
            append_chat_log(chat_log_path, entries)

    if not answer_json.exists():
        print(f"answer.json がありません: {answer_json}", file=sys.stderr)
        sys.exit(2)

    # ==================
    # 2) JSONL → unit
    # ==================
    if not args.skip_vocode:
        conv_script = REPO / "omni_speech/infer/convert_jsonl_to_txt.py"
        cmd = f"python {shlex.quote(str(conv_script))} {shlex.quote(str(answer_json))} {shlex.quote(str(answer_unit))}"
        run(cmd, env=env)
        # vocoderのコードブック範囲に収まるように安全クランプ
        clamp_unit_file(answer_unit, Path(args.vocoder_ckpt) if Path(args.vocoder_ckpt).is_absolute() else REPO / args.vocoder_ckpt)

        # ==================
        # 3) unit → wav
        # ==================
        wav_dir.mkdir(parents=True, exist_ok=True)
        prev_wav_mtimes = {}
        for p in wav_dir.glob("*.wav"):
            try:
                prev_wav_mtimes[str(p)] = p.stat().st_mtime
            except FileNotFoundError:
                continue

        vocoder_ckpt = (REPO / args.vocoder_ckpt) if not Path(args.vocoder_ckpt).is_absolute() else Path(args.vocoder_ckpt)
        vocoder_cfg = (REPO / args.vocoder_cfg) if not Path(args.vocoder_cfg).is_absolute() else Path(args.vocoder_cfg)

        gen_script = REPO / "fairseq/examples/speech_to_speech/generate_waveform_from_code.py"
        unit_durations_path.unlink(missing_ok=True)
        cmd = (
            "python " + shlex.quote(str(gen_script)) + " "
            f"--in-code-file {shlex.quote(str(answer_unit))} "
            f"--vocoder {shlex.quote(str(vocoder_ckpt))} "
            f"--vocoder-cfg {shlex.quote(str(vocoder_cfg))} "
            f"--results-path {shlex.quote(str(wav_dir))} "
            f"--dur-prediction"
        )
        if alignment_json:
            cmd += f" --durations-file {shlex.quote(str(unit_durations_path))}"
        run(cmd, env=env)
        wav_paths = [str(p) for p in sort_wav_paths(wav_dir.glob("*.wav"))]
        fresh_wavs = []
        for w in wav_paths:
            try:
                mtime = Path(w).stat().st_mtime
            except FileNotFoundError:
                continue
            prev = prev_wav_mtimes.get(w)
            if prev is None or mtime > prev + 1e-6:
                fresh_wavs.append(w)
        generated_wavs = fresh_wavs
        if alignment_json:
            unit_durations = load_unit_durations(unit_durations_path)
        if generated_wavs and alignment_json:
            generation_info = {
                "temperature": args.temperature,
                "top_p": None,
                "num_beams": 1,
                "max_new_tokens": 256,
            }
            alignment_output = build_alignment_metadata(
                answer_json,
                answer_unit,
                generated_wavs,
                vocoder_ckpt,
                vocoder_cfg,
                alignment_json,
                unit_durations=unit_durations,
                generation_params=generation_info,
                model_name=str(args.model_path or model_path),
                language=args.output_language,
            )
            # Intent-Anchor 用の簡約 JSON を保存
            try:
                intent_anchor_obj = build_intent_anchor_input_from_alignment(
                    alignment_json,
                    utterance_index=0,
                    fill_pauses=args.fill_pauses_from_silences,
                )
                intent_anchor_input_json.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[Intent-Anchor input] wrote {intent_anchor_input_json}")
            except Exception as e:
                print(f"[Intent-Anchor input] failed to build: {e}", file=sys.stderr)

    # =============================
    # 4) 表示 → Enter で順次再生
    # =============================
    if args.no_play:
        print("\n(no-play) 生成完了。", flush=True)
        return

    texts = pick_texts(answer_json)
    if generated_wavs is not None:
        wavs = generated_wavs
    else:
        wavs = [str(p) for p in sort_wav_paths(wav_dir.glob("*.wav"))]
    if not wavs:
        print(f"WAV が見つかりません: {wav_dir}", file=sys.stderr)
        sys.exit(2)

    for i, wav in enumerate(wavs):
        t = texts[i] if i < len(texts) else "(no text in answer.json)"
        print(f"\n[{i}] {t}")
        input("Press <Enter> to play…")
        play_wav(wav)


if __name__ == "__main__":
    main()
