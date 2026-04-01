#!/usr/bin/env python3
"""
Run LLaMA-Omni inference -> Intent-Anchor (words-only) -> Gesture-Plan (lines) -> replay in one command.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import shlex
import shutil
import subprocess
import sys
import time
import wave
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_ROOT_REL = Path("runs/demo")
DEFAULT_GESTURE_DICT_REL = Path("so101_gestures/gesture_dict/gesture_dict_v1.json")
DEFAULT_UV_PROJECT_SIBLING = Path("lerobot")
DEFAULT_UV_PROJECT_REPO_REL = Path("third_party/lerobot")
DEFAULT_MODEL_REPO_CANDIDATES = (
    Path("Llama-3.1-8B-Omni/ICTNLP-Llama-3.1-8B-Omni"),
    Path("models/llama-omni/ICTNLP-Llama-3.1-8B-Omni"),
    Path("models/ICTNLP-Llama-3.1-8B-Omni"),
)
DEFAULT_MODEL_SIBLING_CANDIDATES = (
    Path("models/llama-omni/ICTNLP-Llama-3.1-8B-Omni"),
    Path("models/llama-omni"),
)
DEFAULT_LLAMA_PYTHON_REPO_CANDIDATES = (
    Path(".venv/bin/python"),
)
DEFAULT_LLAMA_PYTHON_SIBLING_CANDIDATES = (
    Path("miniconda3/envs/llama-omni/bin/python"),
    Path("venvs/llama-omni/bin/python"),
)



DEFAULT_SPEECH_PROMPT = (
    "<speech>\n"
    "あなたはユーザーと自然な雑談をする。出力は英語。\n"
    "あなたが人間/ロボット/AIであることは話題にしない。\n"
    "自己言及は 'Es Oh One Oh One'を主語にする。\n"
    "\n"
    "ジェスチャタグ集合（文脈に合わせて挿入）：\n"
    "GREET, YES, NO, THANKS, SORRY, ATTN, ACK, THINK, EXPLAIN, EMPHASIS, ENUMERATE, SHOW, OFFER, REQUEST, SUGGEST, CLOSE, OTHER\n"
    "\n"
    "出力形式：\n"
    "{\"text\": \"[TAG] Word... word [TAG] word...\"}\n"
    "- 【重要】ジェスチャを行いたい「単語の直前」にタグを挿入する\n"
    "- 文頭だけでなく、文中の強調したい箇所にもタグを入れてよい\n"
    "- 1文の中に複数のタグが入っても構わない\n"
    "- 2〜3文の複数文で回答する\n" 
    "- sentenceごとに改行しろ\n" 
    "\n"
    "例:\n"
    "User: Hello\n"
    "Assistant: {\"text\": \"[GREET] Hello there. 'Es Oh One Oh One' is [EMPHASIS] really happy to see you.\"}\n"
    "User: How does this work?\n"
    "Assistant: {\"text\": \"[ACK] Let me explain. First, [EXPLAIN] you speak, and then [SHOW] I respond with gestures.\"}\n"
    "\n"
    "入力：ユーザーの直前発話に自然に返答せよ。\n"
    "User: {input_text}\n"
    "Assistant: {\"text\": \"["  # Pre-fill: タグから開始させる
)


DEFAULT_SPEECH_CONTENT_PROMPT = DEFAULT_SPEECH_PROMPT


DEFAULT_SPEECH_PROMPT_CONTINUE = DEFAULT_SPEECH_PROMPT


DEFAULT_INTENT_LM_PROMPT = """あなたは「意図ラベル付与器（分類器）」です。
TEXTの各文に対して意図ラベルだけを出力してください。文章は絶対に生成しないでください。
TEXTの number of sentence と出力の number of line は同じです。
TEXTのnumber of sentence は  {count}  です。出力の number of line は  {count}  にしてください。

出力は「行」だけ（前後に説明文は書かない）。
各行は必ず次の形式：
<label>
（タブや追加の文字は一切付けない）

ルール：
- 出力は {count} 行のみ
- labelには意図ラベル集合から選んだものを一つ入れる
- 迷ったら OTHER

意図ラベル集合（必ずこの中から1つ）:
GREET, YES, NO, THANKS, SORRY, ATTN, ACK, THINK, EXPLAIN, EMPHASIS, ENUMERATE, SHOW, OFFER, REQUEST, SUGGEST, CLOSE, OTHER

[TEXT]
{text}

"""
DEFAULT_ROBOT_READ_PROMPT = (
    "あなたはテキスト読み上げシステムのための「ジェスチャ演出家」です。\n"
    "会話や返答は一切禁止。入力されたテキストを一言一句変更せず、タグだけを挿入して出力せよ。\n"
    "\n"
    "使用可能なジェスチャタグ：\n"
    "GREET, YES, NO, THANKS, SORRY, ATTN, ACK, THINK, EXPLAIN, EMPHASIS, ENUMERATE, SHOW, OFFER, REQUEST, SUGGEST, CLOSE, OTHER\n"
    "\n"
    "出力形式（プレーンテキスト）：\n"
    "[TAG] Word... [TAG] word...\n"
    "- JSONは使用しない。\n"
    "- 必ず文頭から `[...]` タグで書き始める。\n"
    "- 原文の単語・語順は絶対に変更しない。\n"
    "\n"
    "例:\n"
    "Input: Hello there. This unit is happy to see you.\n"
    "Output: [GREET] Hello there. This unit is [EMPHASIS] happy to see you.\n"
    "\n"
    "Input: First, you speak. Then, I respond.\n"
    "Output: [ENUMERATE] First, you speak. [enumerate] Then, [SHOW] I respond.\n"
    "\n"
    "処理対象テキスト:\n"
    "{text}\n"
    "\n"
    "Output: ["  # <--- ここが重要！ '[' で止めて、タグ開始を物理的に強制する
)

DEFAULT_SCRIPT_AUDIO_PROMPT = (
    "<speech>\n"
    "次の文章を、語句を追加・省略せずに、そのまま読み上げてください。\n"
    "文章:\n"
    "{text}"
)


def cleanup_gpu() -> None:
    try:
        import gc
        import torch
    except Exception:
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


class OmniRunner:
    def __init__(self, args, model_path: str):
        from omni_speech.model.builder import load_pretrained_model

        self.device = args.device
        self.s2s = True
        self.conv_mode = "llama_3"
        self.input_type = "mel"
        self.mel_size = 128
        self.max_new_tokens = args.omni_max_new_tokens
        self.temperature = 0.0
        self.top_p = None
        self.num_beams = 1
        self.load_8bit = args.load_8bit
        self.load_4bit = args.load_4bit
        self.tokenizer, self.model, _ctx = load_pretrained_model(
            model_path,
            model_base=None,
            is_lora=False,
            s2s=self.s2s,
            load_8bit=self.load_8bit,
            load_4bit=self.load_4bit,
            device=self.device,
        )
        self.model.eval()

    def infer(self, question_file: Path, answer_file: Path) -> None:
        from omni_speech.infer import infer as omni_infer
        import torch

        questions = json.load(open(question_file, "r", encoding="utf-8"))
        questions = omni_infer.get_chunk(questions, 1, 0)
        answer_file.parent.mkdir(parents=True, exist_ok=True)
        ans_file = open(answer_file, "w", encoding="utf-8")

        data_loader = omni_infer.create_data_loader(
            questions,
            self.tokenizer,
            self.model.config,
            self.input_type,
            self.mel_size,
            self.conv_mode,
        )

        for (input_ids, speech_tensor, speech_length), item in zip(data_loader, questions):
            idx = item["id"]
            try:
                answer = item["conversations"][1]["value"]
            except Exception:
                answer = None
            tgt_device = self.device
            speech_dtype = torch.float16 if str(tgt_device).startswith("cuda") else torch.float32

            input_ids = input_ids.to(device=tgt_device, non_blocking=True)
            speech_tensor = speech_tensor.to(dtype=speech_dtype, device=tgt_device, non_blocking=True)
            speech_length = speech_length.to(device=tgt_device, non_blocking=True)

            with torch.inference_mode():
                outputs = self.model.generate(
                    input_ids,
                    speech=speech_tensor,
                    speech_lengths=speech_length,
                    do_sample=True if self.temperature > 0 else False,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    num_beams=self.num_beams,
                    max_new_tokens=self.max_new_tokens,
                    use_cache=True,
                    pad_token_id=128004,
                    streaming_unit_gen=False,
                )
                output_ids, output_units = outputs

            decoded = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            ctc_best_path = output_units.squeeze(0).tolist()
            output_units = omni_infer.ctc_postprocess(output_units, blank=self.model.config.unit_vocab_size)

            print(f"H-{idx}\t{decoded}")
            print(f"T-{idx}\t{answer}")
            print(f"U-{idx}\t{output_units}")

            ans_obj = {
                "question_id": idx,
                "prediction": decoded,
                "prediction_units": output_units,
                "answer": answer,
                "ctc_best_path": ctc_best_path,
                "ctc_blank_id": self.model.config.unit_vocab_size,
            }
            ans_file.write(json.dumps(ans_obj, ensure_ascii=False) + "\n")
        ans_file.close()


class VocoderRunner:
    def __init__(self, vocoder_ckpt: Path, vocoder_cfg: Path, use_cuda: bool):
        import torch
        from fairseq.models.text_to_speech.vocoder import CodeHiFiGANVocoder

        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.vocoder_cfg = json.loads(vocoder_cfg.read_text(encoding="utf-8"))
        self.vocoder = CodeHiFiGANVocoder(str(vocoder_ckpt), self.vocoder_cfg)
        if self.use_cuda:
            self.vocoder = self.vocoder.cuda()
        self.multispkr = bool(getattr(self.vocoder.model, "multispkr", False))
        if self.multispkr:
            self.num_speakers = int(self.vocoder_cfg.get("num_speakers", 200))
        else:
            self.num_speakers = 0

    def generate(
        self,
        in_code_file: Path,
        results_path: Path,
        durations_file: Path | None,
        dur_prediction: bool = True,
        speaker_id: int = -1,
    ) -> None:
        import random
        import soundfile as sf
        import torch
        from fairseq import utils

        lines = in_code_file.read_text(encoding="utf-8").splitlines()
        data = [list(map(int, line.strip().split())) for line in lines if line.strip()]
        results_path.mkdir(parents=True, exist_ok=True)

        duration_logs = []
        with torch.no_grad():
            for i, d in enumerate(data):
                x = {"code": torch.LongTensor(d).view(1, -1)}
                suffix = ""
                if self.multispkr:
                    spk = random.randint(0, self.num_speakers - 1) if speaker_id == -1 else speaker_id
                    suffix = f"_spk{spk}"
                    x["spkr"] = torch.LongTensor([spk]).view(1, 1)
                x = utils.move_to_cuda(x) if self.use_cuda else x
                wav = self.vocoder(x, dur_prediction)
                out_path = results_path / f"{i}{suffix}_pred.wav"
                sf.write(out_path.as_posix(), wav.detach().cpu().numpy(), 16000)
                durations = getattr(self.vocoder, "last_durations", None)
                if durations is not None:
                    duration_logs.append([int(max(1, v)) for v in durations])

        if durations_file and duration_logs:
            durations_file.write_text(json.dumps(duration_logs), encoding="utf-8")


def resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _resolve_candidate(candidate: Path | str, base: Path) -> Path:
    path = Path(candidate).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _dedupe_paths(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def resolve_priority_path(
    *,
    label: str,
    cli_value: str | None,
    cli_base: Path,
    env_vars: tuple[str, ...] = (),
    repo_candidates: tuple[Path | str, ...] = (),
    sibling_candidates: tuple[Path | str, ...] = (),
    extra_candidates: tuple[Path | str, ...] = (),
    required_message: str | None = None,
) -> Path:
    checked: list[Path] = []
    if cli_value:
        cli_path = _resolve_candidate(cli_value, cli_base)
        if cli_path.exists():
            return cli_path.resolve()
        raise FileNotFoundError(f"{label} not found: {cli_path}")

    for env_name in env_vars:
        raw = os.environ.get(env_name)
        if not raw:
            continue
        env_path = _resolve_candidate(raw, REPO)
        if env_path.exists():
            return env_path.resolve()
        raise FileNotFoundError(f"{label} from ${env_name} not found: {env_path}")

    for candidate in repo_candidates:
        checked.append(_resolve_candidate(candidate, REPO))
    for candidate in sibling_candidates:
        checked.append(_resolve_candidate(candidate, REPO.parent))
    for candidate in extra_candidates:
        checked.append(_resolve_candidate(candidate, REPO))

    checked = _dedupe_paths(checked)
    for path in checked:
        if path.exists():
            return path.resolve()

    searched = "\n".join(f"  - {path}" for path in checked) if checked else "  - (no fallback candidates)"
    detail = required_message or f"{label} not found."
    raise FileNotFoundError(f"{detail}\nSearched:\n{searched}")


def resolve_root_path(value: str | None) -> Path:
    if value:
        return resolve_path(value, REPO)
    root = (REPO / DEFAULT_ROOT_REL).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_gesture_dict_path(value: str | None) -> Path:
    return resolve_priority_path(
        label="gesture dictionary",
        cli_value=value,
        cli_base=REPO,
        env_vars=("SO101_GESTURE_DICT",),
        repo_candidates=(DEFAULT_GESTURE_DICT_REL,),
        sibling_candidates=(DEFAULT_GESTURE_DICT_REL,),
        required_message="Gesture dictionary not found. Use --gesture-dict to override.",
    )


def resolve_llama_python_path(value: str | None) -> Path:
    return resolve_priority_path(
        label="llama-omni python",
        cli_value=value,
        cli_base=REPO,
        env_vars=("LLAMA_OMNI_PYTHON",),
        repo_candidates=DEFAULT_LLAMA_PYTHON_REPO_CANDIDATES,
        sibling_candidates=DEFAULT_LLAMA_PYTHON_SIBLING_CANDIDATES,
        extra_candidates=(Path(sys.executable),),
        required_message="llama-omni python not found. Use --llama-omni-python to override.",
    )


def resolve_model_path(value: str | None) -> Path:
    return resolve_priority_path(
        label="model directory",
        cli_value=value,
        cli_base=REPO,
        env_vars=("LLAMA_OMNI_MODEL_PATH", "MODEL_PATH"),
        repo_candidates=DEFAULT_MODEL_REPO_CANDIDATES,
        sibling_candidates=DEFAULT_MODEL_SIBLING_CANDIDATES,
        required_message="Model directory not found. Use --model-path to override.",
    )


def resolve_uv_project_path(value: str | None) -> Path:
    return resolve_priority_path(
        label="uv project",
        cli_value=value,
        cli_base=REPO,
        env_vars=("LEROBOT_UV_PROJECT",),
        repo_candidates=(DEFAULT_UV_PROJECT_REPO_REL,),
        sibling_candidates=(DEFAULT_UV_PROJECT_SIBLING,),
        required_message="uv project not found. Use --uv-project to point to a lerobot checkout.",
    )


def iter_canonical_path_candidates(gesture_dict_path: Path, canonical_value: str) -> list[Path]:
    raw = Path(canonical_value).expanduser()
    base_root = gesture_dict_path.parent.parent
    rel_candidates: list[Path] = []
    abs_candidates: list[Path] = []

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


def resolve_canonical_path_value(gesture_dict_path: Path, canonical_value: str) -> Path:
    candidates = iter_canonical_path_candidates(gesture_dict_path, canonical_value)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if candidates:
        return candidates[0]
    return (gesture_dict_path.parent.parent / canonical_value).resolve()


def run_cmd(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    rendered = " ".join(shlex.quote(part) for part in cmd)
    print(f"[cmd] {rendered}")
    subprocess.run(cmd, check=True, cwd=str(cwd) if cwd else None, env=env)


def build_llama_env(llama_python: Path) -> dict:
    env = os.environ.copy()
    bin_dir = str(llama_python.parent)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH', '')}"
    return env


def reset_chat_log(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def resolve_chat_log_path(args, root: Path) -> Path | None:
    if args.no_chat_log or not args.chat_log:
        return None
    path = Path(args.chat_log)
    if not path.is_absolute():
        path = root / path
    return path


def format_chat_history(entries: list[dict], max_turns: int) -> str:
    if max_turns <= 0:
        return ""
    if not entries:
        return ""
    has_turn_ids = any("turn_id" in entry for entry in entries if isinstance(entry, dict))
    if not has_turn_ids:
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

    turns_by_id: dict[int, dict[str, list[str]]] = {}
    order: list[int] = []
    for entry in entries:
        role = (entry.get("role") or "").lower()
        text = (entry.get("text") or "").strip()
        if role not in ("user", "assistant"):
            continue
        if not text:
            continue
        turn_id = entry.get("turn_id")
        if not isinstance(turn_id, int):
            continue
        if turn_id not in turns_by_id:
            turns_by_id[turn_id] = {"user": [], "assistant": []}
            order.append(turn_id)
        turns_by_id[turn_id][role].append(text)
    if not order:
        return ""
    history_lines = []
    for turn_id in order[-max_turns:]:
        texts = turns_by_id.get(turn_id, {})
        user_text = "\n".join(texts.get("user", []))
        assistant_text = "\n".join(texts.get("assistant", []))
        if user_text:
            history_lines.append(f"User: {user_text}")
        if assistant_text:
            history_lines.append(f"Assistant: {assistant_text}")
    return "\n".join(history_lines)


def build_prompt_with_history(base_prompt: str, history: str, continue_turn: bool) -> str:
    if not history:
        return base_prompt
    tail = "Continue the assistant reply." if continue_turn else "Now respond to the user's next speech."
    return (
        f"{base_prompt}\n\n"
        "Conversation so far:\n"
        f"{history}\n\n"
        f"{tail}"
    )


def resolve_turn_line_ids(entries: list[dict], continue_turn: bool) -> tuple[int, int]:
    last_turn_id = 0
    for entry in reversed(entries):
        turn_id = entry.get("turn_id")
        if isinstance(turn_id, int):
            last_turn_id = turn_id
            break
    if continue_turn:
        turn_id = last_turn_id or 1
    else:
        turn_id = (last_turn_id or 0) + 1
    max_line_id = 0
    if continue_turn:
        for entry in entries:
            if entry.get("turn_id") != turn_id:
                continue
            lines = entry.get("lines")
            if isinstance(lines, list):
                for line in lines:
                    if not isinstance(line, dict):
                        continue
                    line_id = line.get("line_id")
                    if isinstance(line_id, int) and line_id > max_line_id:
                        max_line_id = line_id
            line_id = entry.get("line_id")
            if isinstance(line_id, int) and line_id > max_line_id:
                max_line_id = line_id
    return turn_id, max_line_id


def offset_line_ids(lines: list[dict], offset: int) -> list[dict]:
    if offset <= 0:
        return lines
    for line in lines:
        line_id = line.get("line_id")
        if isinstance(line_id, int):
            line["line_id"] = line_id + offset
    return lines


def resolve_target_lines(args) -> int | None:
    target = getattr(args, "target_lines", 0)
    if not isinstance(target, int) or target < 1:
        return None
    max_continue = getattr(args, "max_continue_lines", -1)
    if isinstance(max_continue, int) and max_continue >= 0:
        max_total = max_continue + 1
        if target > max_total:
            print(
                f"[warn] target_lines {target} exceeds max lines {max_total}; clamping.",
                file=sys.stderr,
            )
            target = max_total
    return target


def build_line_hint(line_index: int | None, target_lines: int | None) -> str:
    if not target_lines or not line_index:
        return ""
    if line_index < target_lines:
        return f"This is line {line_index} of {target_lines}. Output one line only."
    return f"This is the final line ({target_lines} of {target_lines}). Output one line only."


def build_content_line_hint(target_lines: int | None) -> str:
    if not target_lines:
        return ""
    return f"Output exactly {target_lines} sentences. Do not use newlines."


def enforce_final_continue(intent_lines: list[dict], line_index: int | None, target_lines: int | None) -> bool:
    if not target_lines or not line_index or line_index != target_lines:
        return False
    changed = False
    for line in intent_lines:
        if line.get("continue") != 0:
            line["continue"] = 0
            changed = True
    return changed


def sanitize_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value or "").strip("_") or "unknown"


def extract_text_from_json_output(raw_text: str) -> tuple[str | None, dict | None, str | None]:
    if not isinstance(raw_text, str):
        return None, None, "not_text"
    candidate = raw_text.strip()
    if not candidate:
        return None, None, "empty"
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fenced:
        candidate = fenced.group(1).strip()
    else:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start >= 0 and end > start:
            candidate = candidate[start:end + 1]
        else:
            return None, None, "no_json"
    try:
        parsed = json.loads(candidate)
    except Exception as exc:  # noqa: BLE001
        return None, None, f"json_error:{exc}"
    if not isinstance(parsed, dict):
        return None, parsed, "not_object"
    text = parsed.get("text")
    if not isinstance(text, str) or not text.strip():
        return None, parsed, "missing_text"
    return text.strip(), parsed, None


def write_json_output_debug(
    root: Path,
    turn_id: int | str | None,
    raw_text: str,
    parsed: dict | None,
    extracted_text: str | None,
    error: str | None,
) -> Path:
    debug_dir = root / "answer_json_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    turn_token = sanitize_token(str(turn_id) if turn_id is not None else "turn")
    debug_path = debug_dir / f"{turn_token}.json"
    payload = {
        "raw_text": raw_text,
        "parsed": parsed,
        "extracted_text": extracted_text,
        "error": error,
    }
    debug_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return debug_path


def read_wav_duration_ms(path: Path) -> tuple[float | None, int | None]:
    try:
        import soundfile as sf
    except Exception:
        return None, None
    try:
        info = sf.info(str(path))
    except Exception:
        return None, None
    if info.frames and info.samplerate:
        return (info.frames / info.samplerate * 1000.0), int(info.samplerate)
    return None, int(info.samplerate) if info.samplerate else None


def persist_line_wav(
    src_path: Path,
    line_wav_dir: Path,
    turn_id: int | str | None,
    line_id: int | str | None,
) -> Path:
    line_wav_dir.mkdir(parents=True, exist_ok=True)
    turn_token = sanitize_token(str(turn_id) if turn_id is not None else "turn")
    line_token = sanitize_token(str(line_id) if line_id is not None else "line")
    dest_path = line_wav_dir / f"{turn_token}_{line_token}.wav"
    shutil.copy2(src_path, dest_path)
    return dest_path


def concat_wav_files(wav_paths: list[Path], out_path: Path) -> tuple[float | None, int | None]:
    if not wav_paths:
        return None, None
    try:
        import numpy as np
        import soundfile as sf
    except Exception:
        return None, None
    segments = []
    sample_rate = None
    for wav in wav_paths:
        data, sr = sf.read(str(wav))
        if sample_rate is None:
            sample_rate = int(sr)
        elif sr != sample_rate:
            raise ValueError(f"Sample rate mismatch in {wav} (expected {sample_rate}, got {sr}).")
        segments.append(data)
    if not segments:
        return None, sample_rate
    combined = np.concatenate(segments, axis=0) if len(segments) > 1 else segments[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), combined, sample_rate)
    duration_ms = (len(combined) / sample_rate * 1000.0) if sample_rate else None
    return duration_ms, sample_rate


def extract_wav_segment(
    src_path: Path,
    out_path: Path,
    start_ms: float,
    end_ms: float,
) -> tuple[float | None, int | None]:
    if not src_path.exists():
        return None, None
    try:
        import numpy as np
        import soundfile as sf
    except Exception:
        return None, None
    data, sample_rate = sf.read(str(src_path))
    if sample_rate <= 0:
        return None, None
    start_idx = int(max(0.0, start_ms) / 1000.0 * sample_rate)
    end_idx = int(max(start_ms, end_ms) / 1000.0 * sample_rate)
    end_idx = max(start_idx, min(end_idx, data.shape[0]))
    segment = data[start_idx:end_idx]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), segment, sample_rate)
    duration_ms = (len(segment) / sample_rate * 1000.0) if sample_rate else None
    return duration_ms, sample_rate


def concat_wav_files_with_gaps(
    wav_paths: list[Path],
    gap_ms: list[float],
    out_path: Path,
) -> tuple[float | None, int | None]:
    if not wav_paths:
        return None, None
    try:
        import numpy as np
        import soundfile as sf
    except Exception:
        return None, None
    segments = []
    sample_rate = None
    for idx, wav in enumerate(wav_paths):
        data, sr = sf.read(str(wav))
        if sample_rate is None:
            sample_rate = int(sr)
        elif sr != sample_rate:
            raise ValueError(f"Sample rate mismatch in {wav} (expected {sample_rate}, got {sr}).")
        segments.append(data)
        gap = gap_ms[idx] if idx < len(gap_ms) else 0.0
        if gap > 0 and sample_rate:
            silence = np.zeros((int(gap / 1000.0 * sample_rate),) + data.shape[1:], dtype=data.dtype)
            segments.append(silence)
    if not segments:
        return None, sample_rate
    combined = np.concatenate(segments, axis=0) if len(segments) > 1 else segments[0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), combined, sample_rate)
    duration_ms = (len(combined) / sample_rate * 1000.0) if sample_rate else None
    return duration_ms, sample_rate


def compute_line_offsets(line_results: list[dict]) -> float:
    offset_ms = 0.0
    for line in line_results:
        line["offset_ms"] = offset_ms
        duration_ms = line.get("duration_ms") or 0.0
        offset_ms += float(duration_ms)
    return offset_ms


def merge_intent_text(line_results: list[dict]) -> str:
    texts = []
    seen = set()
    for line in line_results:
        value = line.get("intent_text")
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text or text in seen:
            continue
        seen.add(text)
        texts.append(text)
    return "\n".join(texts).strip()


def build_combined_alignment(
    line_results: list[dict],
    combined_wav: Path,
    combined_duration_ms: float | None,
    language: str,
) -> dict:
    combined_words = []
    combined_silences = []
    offset_ms = 0.0
    word_index = 0
    for line in line_results:
        utterance = line.get("alignment") or {}
        line_duration = line.get("duration_ms") or 0.0
        line_offset = line.get("offset_ms")
        if isinstance(line_offset, (int, float)):
            offset_ms = float(line_offset)
        for word in utterance.get("words") or []:
            if not isinstance(word, dict):
                continue
            merged = dict(word)
            merged["index"] = word_index
            start_ms = word.get("start_ms")
            end_ms = word.get("end_ms")
            merged["start_ms"] = (start_ms + offset_ms) if isinstance(start_ms, (int, float)) else start_ms
            merged["end_ms"] = (end_ms + offset_ms) if isinstance(end_ms, (int, float)) else end_ms
            combined_words.append(merged)
            word_index += 1
        for silence in utterance.get("silences") or []:
            if not isinstance(silence, dict):
                continue
            merged = dict(silence)
            start_ms = silence.get("start_ms")
            end_ms = silence.get("end_ms")
            merged["start_ms"] = (start_ms + offset_ms) if isinstance(start_ms, (int, float)) else start_ms
            merged["end_ms"] = (end_ms + offset_ms) if isinstance(end_ms, (int, float)) else end_ms
            combined_silences.append(merged)
        offset_ms += float(line_duration)

    combined_text = "\n".join([line.get("sentence") or "" for line in line_results]).strip()
    turn_id = line_results[0].get("turn_id") if line_results else None
    audio_path = combined_wav.as_posix()
    audio_block = {
        "path": audio_path,
        "duration_ms": combined_duration_ms,
    }
    return {
        "version": "1.0",
        "utterances": [{
            "utterance_id": turn_id,
            "source_id": turn_id,
            "audio": audio_block,
            "text": {
                "raw": combined_text,
                "language": language,
            },
            "words": combined_words,
            "silences": combined_silences,
            "lines": [{
                "line_id": line.get("line_id"),
                "intent": line.get("intent"),
                "sentence": line.get("sentence") or "",
                "offset_ms": line.get("offset_ms"),
                "duration_ms": line.get("duration_ms"),
                "audio_path": line.get("wav_path").as_posix() if isinstance(line.get("wav_path"), Path) else line.get("wav_path"),
            } for line in line_results],
        }],
    }


def write_line_audio_manifest(
    path: Path,
    line_results: list[dict],
    combined_wav: Path | None,
    root: Path,
) -> None:
    turn_id = line_results[0].get("turn_id") if line_results else None
    combined_rel = relativize_path(combined_wav, root) if combined_wav else None
    lines = []
    for line in line_results:
        wav_path = line.get("wav_path")
        lines.append({
            "line_id": line.get("line_id"),
            "intent": line.get("intent"),
            "sentence": line.get("sentence") or "",
            "audio_path": relativize_path(wav_path, root) if isinstance(wav_path, Path) else wav_path,
            "duration_ms": line.get("duration_ms"),
            "offset_ms": line.get("offset_ms"),
        })
    payload = {
        "version": "1.0",
        "turn_id": turn_id,
        "combined_audio_path": combined_rel,
        "lines": lines,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_anchor_audio_manifest(
    root: Path,
    alignment_json: Path,
    slots_obj: dict,
    utterance_index: int = 0,
    manifest_path: Path | None = None,
) -> list[dict]:
    if not alignment_json.exists():
        return []
    try:
        alignment_data = json.loads(alignment_json.read_text(encoding="utf-8"))
    except Exception:
        return []
    utterances = alignment_data.get("utterances") or []
    if not utterances:
        return []
    if utterance_index < 0 or utterance_index >= len(utterances):
        return []
    utterance = utterances[utterance_index]
    words = utterance.get("words") or []
    if not words:
        return []
    audio = utterance.get("audio") or {}
    audio_path = audio.get("path")
    if not audio_path:
        return []
    audio_path = Path(audio_path)
    if not audio_path.is_absolute():
        audio_path = (root / audio_path).resolve()
    if not audio_path.exists():
        return []
    slots = slots_obj.get("gesture_slots") or slots_obj.get("slots") or []
    anchor_intents: dict[int, str | None] = {}
    anchor_indices = []
    for slot in slots:
        if not slot.get("marker_explicit"):
            continue
        idx = slot.get("span_start_index")
        if isinstance(idx, int) and 0 <= idx < len(words):
            anchor_indices.append(idx)
            if idx not in anchor_intents:
                anchor_intents[idx] = slot.get("intent")
    anchor_indices = sorted(set(anchor_indices))
    if not anchor_indices:
        return []
    if anchor_indices[0] != 0:
        anchor_indices.insert(0, 0)
    anchor_indices = sorted(set(anchor_indices))
    spans: list[tuple[int, int]] = []
    for i, start_idx in enumerate(anchor_indices):
        next_idx = anchor_indices[i + 1] if i + 1 < len(anchor_indices) else len(words)
        if next_idx <= start_idx:
            continue
        end_idx = min(len(words) - 1, next_idx - 1)
        spans.append((start_idx, end_idx))
    if not spans:
        return []
    line_results = []
    line_wav_dir = root / "answer_line_wav"
    turn_id = utterance.get("utterance_id")
    turn_token = sanitize_token(str(turn_id) if turn_id is not None else "turn")
    for seg_id, (start_idx, end_idx) in enumerate(spans, start=1):
        alignment_slice, seg_start_ms, seg_end_ms = build_line_alignment(
            utterance,
            start_idx,
            end_idx,
        )
        if not isinstance(seg_start_ms, (int, float)) or not isinstance(seg_end_ms, (int, float)):
            continue
        if seg_end_ms <= seg_start_ms:
            continue
        line_wav_path = line_wav_dir / f"{turn_token}_intent_{seg_id}.wav"
        duration_ms, _ = extract_wav_segment(
            audio_path,
            line_wav_path,
            seg_start_ms,
            seg_end_ms,
        )
        sentence = " ".join([words[i].get("text") or "" for i in range(start_idx, end_idx + 1)]).strip()
        line_results.append({
            "turn_id": turn_id,
            "line_id": seg_id,
            "intent": anchor_intents.get(start_idx),
            "sentence": sentence,
            "intent_text": slots_obj.get("intent_text"),
            "speech_text": slots_obj.get("speech_text"),
            "wav_path": line_wav_path,
            "duration_ms": duration_ms if duration_ms is not None else seg_end_ms - seg_start_ms,
            "alignment": alignment_slice,
        })
    if line_results:
        line_audio_json = manifest_path or (root / "answer_line_audio.json")
        write_line_audio_manifest(line_audio_json, line_results, audio_path, root)
    return line_results


def finalize_line_results(
    args,
    root: Path,
    alignment_json: Path,
    intent_anchor_input_json: Path,
) -> None:
    line_results = getattr(args, "_line_results", [])
    if not line_results:
        return
    line_results = sorted(
        line_results,
        key=lambda item: (item.get("line_id") if isinstance(item.get("line_id"), int) else 0),
    )
    total_duration = compute_line_offsets(line_results)
    combined_wav = None
    if len(line_results) > 1:
        turn_id = line_results[0].get("turn_id")
        turn_token = sanitize_token(str(turn_id) if turn_id is not None else "turn")
        combined_wav = root / "answer_wav" / f"{turn_token}_combined.wav"
        combined_duration, _ = concat_wav_files(
            [Path(item["wav_path"]) for item in line_results if item.get("wav_path")],
            combined_wav,
        )
        if not combined_wav.exists():
            print(f"[warn] combined wav not created: {combined_wav}", file=sys.stderr)
            combined_wav = None
        if combined_wav is None:
            line_audio_json = root / "answer_line_audio.json"
            write_line_audio_manifest(line_audio_json, line_results, None, root)
            return
        if combined_duration is not None:
            total_duration = combined_duration
        combined_alignment = build_combined_alignment(
            line_results,
            combined_wav,
            total_duration,
            args.output_language,
        )
        alignment_json.write_text(json.dumps(combined_alignment, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            from omni_speech.infer import omni_all_in_one as omni

            intent_anchor_obj = omni.build_intent_anchor_input_from_alignment(
                alignment_json,
                utterance_index=0,
                fill_pauses=args.fill_pauses_from_silences,
            )
            intent_text = merge_intent_text(line_results)
            if intent_text:
                intent_anchor_obj["intent_text"] = intent_text
                intent_anchor_obj["intent_text_raw"] = intent_text
                intent_anchor_obj["intent_text_raw"] = intent_text
            intent_labels = [item.get("intent") for item in line_results if item.get("intent")]
            if intent_labels:
                intent_anchor_obj["intent_labels"] = intent_labels
            speech_text = "\n".join([item.get("sentence") or "" for item in line_results]).strip()
            if speech_text:
                intent_anchor_obj["speech_text"] = speech_text
            intent_anchor_obj["utterance_lines"] = [{
                "line_id": item.get("line_id"),
                "intent": item.get("intent"),
                "sentence": item.get("sentence") or "",
                "continue": 1 if idx < len(line_results) - 1 else 0,
            } for idx, item in enumerate(line_results)]
            intent_anchor_input_json.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Intent-Anchor input] wrote {intent_anchor_input_json}")
        except Exception as exc:  # noqa: BLE001
            print(f"[Intent-Anchor input] failed to build: {exc}", file=sys.stderr)
    else:
        combined_wav = line_results[0].get("wav_path")

    line_audio_json = root / "answer_line_audio.json"
    write_line_audio_manifest(line_audio_json, line_results, combined_wav, root)


def apply_line_delays_for_collisions(
    args,
    root: Path,
    alignment_json: Path,
    intent_anchor_input_json: Path,
    slots_obj: dict,
) -> dict:
    line_results = getattr(args, "_line_results", [])
    if not line_results or len(line_results) <= 1:
        return slots_obj
    line_results = sorted(
        line_results,
        key=lambda item: (item.get("line_id") if isinstance(item.get("line_id"), int) else 0),
    )
    base_offsets: dict[int, float] = {}
    cursor = 0.0
    for line in line_results:
        line_id = line.get("line_id")
        if not isinstance(line_id, int):
            continue
        base_offsets[line_id] = cursor
        cursor += float(line.get("duration_ms") or 0.0)

    line_min_start: dict[int, float] = {lid: 0.0 for lid in base_offsets}
    line_max_end: dict[int, float] = {lid: (line.get("duration_ms") or 0.0) for lid, line in [
        (l.get("line_id"), l) for l in line_results if isinstance(l.get("line_id"), int)
    ]}
    for slot in slots_obj.get("gesture_slots") or slots_obj.get("slots") or []:
        if not isinstance(slot, dict):
            continue
        line_id = slot.get("line_id")
        if not isinstance(line_id, int) or line_id not in base_offsets:
            continue
        base = base_offsets[line_id]
        start_ms = slot.get("gesture_start_ms")
        end_ms = slot.get("gesture_end_ms")
        if isinstance(start_ms, (int, float)):
            local_start = float(start_ms) - base
            if local_start < line_min_start.get(line_id, 0.0):
                line_min_start[line_id] = local_start
        if isinstance(end_ms, (int, float)):
            local_end = float(end_ms) - base
            prev = line_max_end.get(line_id, 0.0)
            if local_end > prev:
                line_max_end[line_id] = local_end

    shifts: dict[int, float] = {}
    delay_after: list[float] = []
    prev_end = 0.0
    for line in line_results:
        line_id = line.get("line_id")
        if not isinstance(line_id, int) or line_id not in base_offsets:
            delay_after.append(0.0)
            continue
        base = base_offsets[line_id]
        duration = float(line.get("duration_ms") or 0.0)
        min_start = line_min_start.get(line_id, 0.0)
        max_end = line_max_end.get(line_id, duration)
        line_start = base + (shifts.get(line_id, 0.0))
        overlap = prev_end - (line_start + min_start)
        if overlap > 0:
            line_start += overlap
        shift = line_start - base
        shifts[line_id] = shift
        line_end = line_start + max(duration, max_end)
        prev_end = max(prev_end, line_end)
        delay_after.append(shift - (shifts.get(line_id, 0.0)))

    if all(abs(shift) < 1e-3 for shift in shifts.values()):
        return slots_obj

    for line in line_results:
        line_id = line.get("line_id")
        if not isinstance(line_id, int) or line_id not in shifts:
            continue
        base = base_offsets.get(line_id, 0.0)
        line["offset_ms"] = base + shifts[line_id]

    for line in slots_obj.get("lines") or []:
        if not isinstance(line, dict):
            continue
        line_id = line.get("line_id")
        if not isinstance(line_id, int) or line_id not in shifts:
            continue
        shift = shifts[line_id]
        start_ms = line.get("start_ms")
        end_ms = line.get("end_ms")
        if isinstance(start_ms, (int, float)):
            line["start_ms"] = float(start_ms) + shift
        if isinstance(end_ms, (int, float)):
            line["end_ms"] = float(end_ms) + shift

    for slot in slots_obj.get("gesture_slots") or slots_obj.get("slots") or []:
        if not isinstance(slot, dict):
            continue
        line_id = slot.get("line_id")
        if not isinstance(line_id, int) or line_id not in shifts:
            continue
        shift = shifts[line_id]
        for key in ("gesture_start_ms", "gesture_end_ms", "gesture_peak_ms", "word_peak_ms"):
            value = slot.get(key)
            if isinstance(value, (int, float)):
                slot[key] = float(value) + shift

    wav_paths = [Path(line.get("wav_path")) for line in line_results if line.get("wav_path")]
    if wav_paths:
        turn_id = line_results[0].get("turn_id") if line_results else None
        turn_token = sanitize_token(str(turn_id) if turn_id is not None else "turn")
        combined_wav = root / "answer_wav" / f"{turn_token}_combined_shifted.wav"
        gap_ms = []
        for idx, line in enumerate(line_results):
            line_id = line.get("line_id")
            if idx >= len(line_results) - 1:
                gap_ms.append(0.0)
                continue
            next_line_id = line_results[idx + 1].get("line_id")
            if not isinstance(line_id, int) or not isinstance(next_line_id, int):
                gap_ms.append(0.0)
                continue
            base = base_offsets.get(line_id, 0.0)
            next_base = base_offsets.get(next_line_id, base + float(line.get("duration_ms") or 0.0))
            gap = (next_base + shifts.get(next_line_id, 0.0)) - (base + shifts.get(line_id, 0.0) + float(line.get("duration_ms") or 0.0))
            gap_ms.append(max(0.0, gap))
        combined_duration, _ = concat_wav_files_with_gaps(wav_paths, gap_ms, combined_wav)
        combined_alignment = build_combined_alignment(
            line_results,
            combined_wav,
            combined_duration,
            args.output_language,
        )
        alignment_json.write_text(json.dumps(combined_alignment, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            from omni_speech.infer import omni_all_in_one as omni

            intent_anchor_obj = omni.build_intent_anchor_input_from_alignment(
                alignment_json,
                utterance_index=0,
                fill_pauses=args.fill_pauses_from_silences,
            )
            intent_text = merge_intent_text(line_results)
            if intent_text:
                intent_anchor_obj["intent_text"] = intent_text
            intent_labels = [item.get("intent") for item in line_results if item.get("intent")]
            if intent_labels:
                intent_anchor_obj["intent_labels"] = intent_labels
            speech_text = "\n".join([item.get("sentence") or "" for item in line_results]).strip()
            if speech_text:
                intent_anchor_obj["speech_text"] = speech_text
            intent_anchor_obj["utterance_lines"] = [{
                "line_id": item.get("line_id"),
                "intent": item.get("intent"),
                "sentence": item.get("sentence") or "",
                "continue": 1 if idx < len(line_results) - 1 else 0,
            } for idx, item in enumerate(line_results)]
            intent_anchor_input_json.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        line_audio_json = root / "answer_line_audio.json"
        write_line_audio_manifest(line_audio_json, line_results, combined_wav, root)

    return slots_obj


def compute_max_turns(args) -> int | None:
    if args.turns is not None:
        if args.turns < 1:
            raise ValueError("--turns must be >= 1.")
        return args.turns
    if (args.mic or args.text_test) and not args.audio_file:
        return None
    return 1


def run_pipeline_stage(
    args,
    root: Path,
    alignment_json: Path,
    intent_anchor_input_json: Path,
    intent_anchor_slots_json: Path,
    gesture_plan_lines: Path,
    gesture_dict: Path,
    llama_omni_python: Path,
    llama_env: dict,
    run_omni: bool,
) -> bool:
    os.environ["PATH"] = f"{llama_omni_python.parent}:{os.environ.get('PATH', '')}"
    os.environ["PYTHONPATH"] = f"{REPO}:{os.environ.get('PYTHONPATH', '')}"
    with pushd(REPO):
        args._line_results = []
        max_continue = args.max_continue_lines
        intent_lm_enabled = getattr(args, "middle_llm", False)
        target_lines = resolve_target_lines(args)
        if intent_lm_enabled:
            raw_target = getattr(args, "target_lines", 0)
            if isinstance(raw_target, int) and raw_target > 0:
                target_lines = raw_target
        continue_count = 0
        continue_flag = 0
        line_index = 1
        if args.text_test:
            keep_going, continue_flag = run_text_test_pipeline(
                args,
                root,
                alignment_json,
                intent_anchor_input_json,
                llama_env,
                continue_turn=False,
                line_index=line_index,
                target_lines=target_lines,
            )
            if not keep_going:
                return False
            if not intent_lm_enabled:
                while True:
                    if target_lines is not None:
                        if line_index >= target_lines:
                            break
                    else:
                        if not continue_flag:
                            break
                        if max_continue >= 0 and continue_count >= max_continue:
                            break
                    continue_count += 1
                    line_index += 1
                    keep_going, continue_flag = run_text_test_pipeline(
                        args,
                        root,
                        alignment_json,
                        intent_anchor_input_json,
                        llama_env,
                        continue_turn=True,
                        line_index=line_index,
                        target_lines=target_lines,
                    )
                    if not keep_going:
                        return False
        elif run_omni:
            continue_flag = run_omni_pipeline(
                args,
                root,
                alignment_json,
                intent_anchor_input_json,
                llama_env,
                continue_turn=False,
                line_index=line_index,
                target_lines=target_lines,
            )
            if not intent_lm_enabled:
                while True:
                    if target_lines is not None:
                        if line_index >= target_lines:
                            break
                    else:
                        if not continue_flag:
                            break
                        if max_continue >= 0 and continue_count >= max_continue:
                            break
                    continue_count += 1
                    line_index += 1
                    continue_flag = run_omni_pipeline(
                        args,
                        root,
                        alignment_json,
                        intent_anchor_input_json,
                        llama_env,
                        continue_turn=True,
                        line_index=line_index,
                        target_lines=target_lines,
                    )
            try:
                import gc
                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                pass
        if not intent_lm_enabled:
            if continue_flag and target_lines is not None:
                print("[warn] continue=1 on final target line; stopping anyway.", file=sys.stderr)
            elif continue_flag and max_continue >= 0 and continue_count >= max_continue:
                print(
                    f"[warn] continue=1 but max continuation lines reached ({max_continue}); stopping.",
                    file=sys.stderr,
                )
        if run_omni or args.text_test:
            finalize_line_results(args, root, alignment_json, intent_anchor_input_json)
        try:
            intent_anchor_input = json.loads(intent_anchor_input_json.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Failed to load Intent-Anchor input: {exc}", file=sys.stderr)
            intent_anchor_slots_json.write_text("{}", encoding="utf-8")
            gesture_plan_lines.write_text("", encoding="utf-8")
            return True
        allow_implicit_other = not getattr(args, "no_implicit_other", False)
        slots_obj = build_slots_from_intent_markers(
            intent_anchor_input,
            json.loads(gesture_dict.read_text(encoding="utf-8")),
            allow_implicit_other=allow_implicit_other,
        )
        anchor_line_results = write_anchor_audio_manifest(
            root,
            alignment_json,
            slots_obj,
            utterance_index=args.utterance_index,
        )
        if anchor_line_results:
            args._line_results = anchor_line_results
            slots_obj = apply_line_delays_for_collisions(
                args,
                root,
                alignment_json,
                intent_anchor_input_json,
                slots_obj,
            )

        intent_anchor_slots_json.write_text(json.dumps(slots_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        gesture_plan_output = build_gesture_plan_lines_from_planned_slots(slots_obj)
        gesture_plan_lines.write_text(gesture_plan_output, encoding="utf-8")
        write_final_schedule_json(
            slots_obj,
            gesture_plan_lines,
            intent_anchor_slots_json,
            alignment_json,
            gesture_dict,
            args.utterance_index,
            root,
        )
    return True


@contextmanager
def pushd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def strip_stage_args(argv: list[str]) -> list[str]:
    filtered: list[str] = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "--stage":
            skip_next = True
            continue
        filtered.append(arg)
    return filtered


INTENT_CONTINUE_LINE_RE = re.compile(
    r"^\s*\[INTENT=(?P<intent>[A-Z_]+)\](?P<sentence>.+?)(?:"
    r"\[CONTINUE=(?P<cont>[01]|true|false)\])?\s*$",
    re.IGNORECASE,
)
INTENT_ONLY_LINE_RE = re.compile(
    r"^\s*\[INTENT=(?P<intent>[A-Z_]+)\](?P<sentence>.*)$",
    re.IGNORECASE,
)
INTENT_LINE_RE = re.compile(r"^\s*\[(?P<label>[^\]]+)\]\s*(?P<body>.*)$")
INTENT_TAG_RE = re.compile(r"\[INTENT=(?P<intent>[A-Z_]+)\]", re.IGNORECASE)
INTENT_LABEL_ONLY_RE = re.compile(r"^\s*(?P<label>[A-Z_]+)\s*$")
INLINE_INTENT_TAG_RE = re.compile(r"\[(?P<intent>[A-Z_]+)(?:[:：][^\]]+)?\]")
INTENT_MARKER_RE = re.compile(r"\[INTENT\]", re.IGNORECASE)
NON_MARKER_TAG_RE = re.compile(r"\[(?!INTENT\])[A-Z_]+\]", re.IGNORECASE)
MARKER_TOKEN_RE = re.compile(r"\[(?P<body>[^\]]+)\]")
INTENT_LABELS = {
    "GREET",
    "YES",
    "NO",
    "THANKS",
    "SORRY",
    "ATTN",
    "ACK",
    "THINK",
    "EXPLAIN",
    "EMPHASIS",
    "ENUMERATE",
    "SHOW",
    "OFFER",
    "REQUEST",
    "SUGGEST",
    "CLOSE",
    "OTHER",
}
TEXT_KEYS = ("prediction", "text", "response", "answer", "output_text")


def parse_intent_lines(text: str) -> list[dict]:
    lines = []
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = INTENT_CONTINUE_LINE_RE.match(line)
        if match:
            intent = match.group("intent").strip().upper()
            sentence = match.group("sentence").strip()
            cont_raw = match.group("cont")
            cont = None
            if cont_raw is not None:
                cont_raw = cont_raw.strip().lower()
                cont = 1 if cont_raw in ("1", "true") else 0
            lines.append({
                "intent": intent,
                "sentence": sentence,
                "continue": cont,
            })
            continue
        match = INTENT_ONLY_LINE_RE.match(line)
        if match:
            intent = match.group("intent").strip().upper()
            sentence = match.group("sentence").strip()
            lines.append({
                "intent": intent,
                "sentence": sentence,
                "continue": None,
            })
            continue
        match = INTENT_LINE_RE.match(line)
        if match:
            label = match.group("label").strip()
            body = match.group("body").strip()
            lines.append({
                "intent": label or None,
                "sentence": body or "",
                "continue": None,
            })
            continue
        lines.append({
            "intent": None,
            "sentence": line,
            "continue": None,
        })
    for idx, line in enumerate(lines, start=1):
        line["line_id"] = idx
    return lines


def normalize_intent_label(label: str | None) -> str | None:
    if not label:
        return None
    label = label.strip().upper()
    if label.startswith("INTENT="):
        label = label.split("INTENT=", 1)[-1]
    return label or None


def normalize_intent_lines(lines: list[dict]) -> list[dict]:
    total = len(lines)
    for idx, line in enumerate(lines, start=1):
        intent = normalize_intent_label(line.get("intent"))
        if not intent or intent not in INTENT_LABELS:
            intent = "OTHER"
        line["intent"] = intent
        sentence = line.get("sentence")
        if not isinstance(sentence, str):
            sentence = ""
        line["sentence"] = sentence.strip()
        line["line_id"] = idx
        line["continue"] = 1 if idx < total else 0
    return lines


def sanitize_intent_lines_keep_continue(lines: list[dict]) -> list[dict]:
    total = len(lines)
    for idx, line in enumerate(lines, start=1):
        intent = normalize_intent_label(line.get("intent"))
        if not intent or intent not in INTENT_LABELS:
            intent = "OTHER"
        line["intent"] = intent
        sentence = line.get("sentence")
        if not isinstance(sentence, str):
            sentence = ""
        line["sentence"] = sentence.strip()
        if not isinstance(line.get("line_id"), int):
            line["line_id"] = idx
        if line.get("continue") is None:
            line["continue"] = 1 if idx < total else 0
    return lines


def strip_inline_intent_tags(text: str) -> str:
    return INLINE_INTENT_TAG_RE.sub("", text or "").strip()


def strip_non_marker_tags(text: str) -> str:
    return NON_MARKER_TAG_RE.sub("", text or "").strip()


def parse_inline_intent_sentences(text: str) -> list[dict]:
    if INTENT_TAG_RE.search(text or ""):
        return []
    raw = text or ""
    spaced = MARKER_TOKEN_RE.sub(" \\g<0> ", raw)
    tokens = spaced.split()
    if not tokens:
        return []
    lines: list[dict] = []
    current_words: list[str] = []
    current_intent: str | None = None
    for token in tokens:
        match = INLINE_INTENT_TAG_RE.fullmatch(token)
        if match:
            label = match.group("intent").strip().upper()
            if label in INTENT_LABELS and current_intent is None:
                current_intent = label
            continue
        current_words.append(token)
        if is_boundary_word(token):
            sentence = " ".join(current_words).strip()
            sentence = strip_inline_intent_tags(sentence)
            if sentence:
                lines.append({"intent": current_intent or "OTHER", "sentence": sentence})
            current_words = []
            current_intent = None
    if current_words:
        sentence = " ".join(current_words).strip()
        sentence = strip_inline_intent_tags(sentence)
        if sentence:
            lines.append({"intent": current_intent or "OTHER", "sentence": sentence})
    return normalize_intent_lines(lines)


def normalize_token(token: str) -> str:
    return token.strip(" \t\"'`“”‘’「」『』[](){}.,;:!?").lower()


def zscore(values: list[float | None]) -> list[float]:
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


def tokenize_text(text: str) -> list[str]:
    tokens = []
    for raw in str(text).strip().split():
        norm = normalize_token(raw)
        if norm:
            tokens.append(norm)
    return tokens


def find_token_span(tokens: list[str], word_tokens: list[str], start_idx: int = 0) -> tuple[int, int] | None:
    if not tokens:
        return None
    n = len(tokens)
    for i in range(start_idx, len(word_tokens) - n + 1):
        if word_tokens[i:i + n] == tokens:
            return (i, i + n - 1)
    return None


BOUNDARY_TOKENS = {".", "!", "?", ",", "。", "！", "？", "、"}


def is_boundary_word(text: str) -> bool:
    value = (text or "").strip()
    if not value:
        return False
    return value[-1] in BOUNDARY_TOKENS


def segment_by_punctuation(words: list[dict], start_idx: int = 0) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    start = start_idx
    for idx in range(start_idx, len(words)):
        if is_boundary_word(words[idx].get("text", "")):
            segments.append((start, idx))
            start = idx + 1
    if start < len(words):
        segments.append((start, len(words) - 1))
    return segments


def compute_prosody_scores(
    words: list[dict],
    indices: list[int],
) -> dict[int, float]:
    energy_vals = []
    f0_vals = []
    dur_vals = []
    pause_vals = []
    for idx in indices:
        if idx < 0 or idx >= len(words):
            energy_vals.append(None)
            f0_vals.append(None)
            dur_vals.append(None)
            pause_vals.append(None)
            continue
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

    scores: dict[int, float] = {}
    for local_idx, word_idx in enumerate(indices):
        if word_idx < 0 or word_idx >= len(words):
            continue
        boundary_bonus = 0.2 if is_boundary_word(words[word_idx].get("text", "")) else 0.0
        raw = (
            0.45 * energy_z[local_idx]
            + 0.25 * f0_z[local_idx]
            + 0.15 * dur_z[local_idx]
            + 0.15 * pause_z[local_idx]
            + boundary_bonus
        )
        scores[word_idx] = sigmoid(raw)
    return scores


def map_sentences_to_word_spans(sentences: list[str], words: list[dict]) -> list[tuple[int, int]]:
    word_tokens = [normalize_token(w.get("text") or "") for w in words]
    spans: list[tuple[int, int]] = []
    pointer = 0
    seg_idx = 0
    segments = segment_by_punctuation(words, pointer)
    for sentence in sentences:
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
                remaining_lines = max(1, len(sentences) - len(spans))
                chunk = max(1, int(math.ceil(remaining / remaining_lines)))
                span = (pointer, min(len(words) - 1, pointer + chunk - 1))
        start_idx, end_idx = span
        start_idx = max(0, start_idx)
        end_idx = max(start_idx, min(len(words) - 1, end_idx))
        spans.append((start_idx, end_idx))
        pointer = end_idx + 1
    return spans


def build_line_alignment(utterance: dict, start_idx: int, end_idx: int) -> tuple[dict, float, float]:
    words = utterance.get("words") or []
    silences = utterance.get("silences") or []
    if not words:
        return {"words": [], "silences": []}, 0.0, 0.0
    start_idx = max(0, min(start_idx, len(words) - 1))
    end_idx = max(start_idx, min(end_idx, len(words) - 1))
    start_ms = words[start_idx].get("start_ms")
    end_ms = words[end_idx].get("end_ms")
    if not isinstance(start_ms, (int, float)) or not isinstance(end_ms, (int, float)):
        return {"words": [], "silences": []}, 0.0, 0.0
    line_words = []
    for idx in range(start_idx, end_idx + 1):
        w = words[idx]
        if not isinstance(w, dict):
            continue
        entry = dict(w)
        if isinstance(entry.get("start_ms"), (int, float)):
            entry["start_ms"] = entry["start_ms"] - start_ms
        if isinstance(entry.get("end_ms"), (int, float)):
            entry["end_ms"] = entry["end_ms"] - start_ms
        line_words.append(entry)
    line_silences = []
    for silence in silences:
        if not isinstance(silence, dict):
            continue
        s = silence.get("start_ms")
        e = silence.get("end_ms")
        if not isinstance(s, (int, float)) or not isinstance(e, (int, float)):
            continue
        if s < start_ms or e > end_ms:
            continue
        entry = dict(silence)
        entry["start_ms"] = s - start_ms
        entry["end_ms"] = e - start_ms
        line_silences.append(entry)
    return {"words": line_words, "silences": line_silences}, float(start_ms), float(end_ms)


def parse_marker_token(token: str) -> tuple[bool, str | None]:
    match = MARKER_TOKEN_RE.fullmatch(token)
    if not match:
        return False, None
    body = (match.group("body") or "").strip()
    if not body:
        return True, "OTHER"
    upper = body.upper()
    if upper == "INTENT":
        return True, None
    if upper.startswith("INTENT="):
        label = upper.split("=", 1)[-1].strip()
    else:
        label = upper
    if label not in INTENT_LABELS:
        label = "OTHER"
    return True, label


def extract_line_marker_anchors(
    raw_text: str,
    words: list[dict],
    start_idx: int,
    end_idx: int,
) -> list[dict]:
    if not raw_text or not words or start_idx > end_idx:
        return []
    cleaned = MARKER_TOKEN_RE.sub(" \\g<0> ", raw_text)
    tokens = cleaned.split()
    pending: list[tuple[str | None, str]] = []
    anchors: list[dict] = []
    pointer = start_idx
    while pointer <= end_idx and pointer < len(words) and not normalize_token(words[pointer].get("text") or ""):
        pointer += 1
    for token in tokens:
        is_marker, label = parse_marker_token(token)
        if is_marker:
            pending.append((label, token))
            continue
        norm = normalize_token(token)
        if not norm:
            continue
        while pointer <= end_idx and pointer < len(words) and normalize_token(words[pointer].get("text") or "") != norm:
            pointer += 1
        if pointer > end_idx or pointer >= len(words):
            break
        if pending:
            for pending_label, pending_marker in pending:
                anchors.append({
                    "word_idx": pointer,
                    "intent": pending_label,
                    "marker": pending_marker,
                })
            pending = []
        pointer += 1
    if pending:
        for pending_label, pending_marker in pending:
            anchors.append({
                "word_idx": None,
                "intent": pending_label,
                "marker": pending_marker,
                "anchor_type": "line_end",
            })
    return anchors


def extract_intent_marker_anchors(raw_text: str, words: list[dict]) -> list[dict]:
    if not raw_text or not words:
        return []
    cleaned = MARKER_TOKEN_RE.sub(" \\g<0> ", raw_text)
    tokens = cleaned.split()
    pending: list[tuple[str | None, str]] = []
    anchors: list[dict] = []
    pointer = 0
    for token in tokens:
        is_marker, label = parse_marker_token(token)
        if is_marker:
            pending.append((label, token))
            continue
        norm = normalize_token(token)
        if not norm:
            continue
        while pointer < len(words) and normalize_token(words[pointer].get("text") or "") != norm:
            pointer += 1
        if pointer >= len(words):
            break
        if pending:
            for pending_label, pending_marker in pending:
                anchors.append({
                    "word_idx": pointer,
                    "intent": pending_label,
                    "marker": pending_marker,
                })
            pending = []
        pointer += 1
    if pending:
        for pending_label, pending_marker in pending:
            anchors.append({
                "word_idx": None,
                "intent": pending_label,
                "marker": pending_marker,
                "anchor_type": "line_end",
            })
    return anchors


def resolve_gesture_peak_ms(gesture_dict: dict, gesture_id: str, duration_ms: float) -> float:
    entry = gesture_dict.get(gesture_id)
    if isinstance(entry, dict):
        peak_s = entry.get("peak")
        if isinstance(peak_s, (int, float)):
            return float(peak_s) * 1000.0
    return max(0.0, duration_ms / 2.0)


def resolve_gesture_duration_ms(gesture_dict: dict, gesture_id: str) -> float:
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
    return 2000.0


def build_intent_gesture_map(gesture_dict: dict) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for gesture_id, entry in gesture_dict.items():
        if not isinstance(entry, dict):
            continue
        intent = (entry.get("intent") or "").upper()
        if not intent or intent in mapping:
            continue
        mapping[intent] = gesture_id
    return mapping


def build_slots_from_intent_markers(
    intent_anchor_input: dict,
    gesture_dict: dict,
    allow_implicit_other: bool = True,
) -> dict:
    words = intent_anchor_input.get("words") or []
    utterance_id = intent_anchor_input.get("utterance_id")
    raw_text = intent_anchor_input.get("intent_text_raw") or intent_anchor_input.get("intent_text") or intent_anchor_input.get("text") or ""
    speech_text = intent_anchor_input.get("speech_text") or ""
    lines = intent_anchor_input.get("utterance_lines") or []
    if not lines:
        sentence = speech_text or strip_inline_intent_tags(raw_text)
        lines = [{"line_id": 1, "intent": "OTHER", "sentence": sentence}]
    lines = sanitize_intent_lines_keep_continue(lines)
    sentences = [line.get("sentence") or "" for line in lines]
    spans = map_sentences_to_word_spans(sentences, words)
    for idx, line in enumerate(lines):
        start_idx, end_idx = spans[idx] if idx < len(spans) else (0, max(0, len(words) - 1))
        line["start_idx"] = start_idx
        line["end_idx"] = end_idx
        if words:
            start_ms = words[start_idx].get("start_ms")
            end_ms = words[end_idx].get("end_ms")
        else:
            start_ms = None
            end_ms = None
        line["start_ms"] = start_ms
        line["end_ms"] = end_ms
        if isinstance(start_ms, (int, float)) and isinstance(end_ms, (int, float)):
            line["duration_ms"] = float(end_ms) - float(start_ms)

    intent_map = build_intent_gesture_map(gesture_dict)
    marker_anchors = extract_intent_marker_anchors(raw_text, words)
    for anchor in marker_anchors:
        anchor["marker_explicit"] = True
        word_idx = anchor.get("word_idx")
        line_id = None
        if isinstance(word_idx, int):
            for line in lines:
                start_idx = line.get("start_idx")
                end_idx = line.get("end_idx")
                if isinstance(start_idx, int) and isinstance(end_idx, int) and start_idx <= word_idx <= end_idx:
                    line_id = line.get("line_id")
                    break
        if line_id is None and lines:
            line_id = lines[-1].get("line_id")
        anchor["line_id"] = line_id
    if words and allow_implicit_other:
        line_has_explicit: dict[int, bool] = {}
        for line in lines:
            line_id = line.get("line_id")
            start_idx = line.get("start_idx")
            end_idx = line.get("end_idx")
            if isinstance(line_id, int) and isinstance(start_idx, int) and isinstance(end_idx, int):
                line_has_explicit[line_id] = False
        for anchor in marker_anchors:
            line_id = anchor.get("line_id")
            if isinstance(line_id, int) and line_id in line_has_explicit:
                line_has_explicit[line_id] = True
        for line in lines:
            line_id = line.get("line_id")
            start_idx = line.get("start_idx")
            end_idx = line.get("end_idx")
            if not (isinstance(line_id, int) and isinstance(start_idx, int) and isinstance(end_idx, int)):
                continue
            if line_has_explicit.get(line_id):
                continue
            indices = list(range(start_idx, end_idx + 1))
            if not indices:
                continue
            prosody_scores = compute_prosody_scores(words, indices)
            best_idx = max(indices, key=lambda idx: prosody_scores.get(idx, 0.0))
            marker_anchors.append({
                "word_idx": best_idx,
                "intent": "OTHER",
                "marker": "[OTHER]",
                "line_id": line_id,
                "marker_explicit": False,
                "anchor_type": "score",
                "score": prosody_scores.get(best_idx, 0.0),
            })

    # No implicit OTHER slots; only explicit markers create anchors.
    slots = []
    slot_id = 1
    for anchor in marker_anchors:
        word_idx = anchor.get("word_idx")
        line_id = anchor.get("line_id")
        if isinstance(line_id, int):
            line_id = line_id
        else:
            line_id = None
        if not isinstance(word_idx, int) or not (0 <= word_idx < len(words)):
            word_idx = None
        line_intent = "OTHER"
        for line in lines:
            start_idx = line.get("start_idx")
            end_idx = line.get("end_idx")
            if line_id is not None:
                if line.get("line_id") == line_id:
                    line_intent = line.get("intent") or "OTHER"
                    break
            elif isinstance(word_idx, int):
                if isinstance(start_idx, int) and isinstance(end_idx, int) and start_idx <= word_idx <= end_idx:
                    line_id = line.get("line_id")
                    line_intent = line.get("intent") or "OTHER"
                    break
        if line_id is None and lines:
            line_id = lines[-1].get("line_id")
        marker_intent = normalize_intent_label(anchor.get("intent"))
        if marker_intent and marker_intent in INTENT_LABELS:
            slot_intent = marker_intent
        else:
            slot_intent = normalize_intent_label(line_intent) or "OTHER"
        if slot_intent not in INTENT_LABELS:
            slot_intent = "OTHER"
        gesture_id = intent_map.get(str(slot_intent).upper(), intent_map.get("OTHER"))
        duration_ms = resolve_gesture_duration_ms(gesture_dict, gesture_id) if gesture_id else 0.0
        peak_offset = resolve_gesture_peak_ms(gesture_dict, gesture_id, duration_ms) if gesture_id else 0.0
        start_ms = None
        end_ms = None
        word_peak = None
        anchor_text = ""
        if isinstance(word_idx, int):
            word = words[word_idx]
            start_ms = word.get("start_ms")
            end_ms = word.get("end_ms")
            anchor_text = word.get("text") or ""
            if isinstance(start_ms, (int, float)) and isinstance(end_ms, (int, float)):
                word_peak = (float(start_ms) + float(end_ms)) / 2.0
        if word_peak is None:
            for line in lines:
                if line.get("line_id") != line_id:
                    continue
                end_ms = line.get("end_ms")
                start_ms = end_ms
                if isinstance(end_ms, (int, float)):
                    word_peak = float(end_ms)
                break
        if word_peak is None:
            continue
        gesture_start_ms = word_peak - peak_offset
        gesture_end_ms = gesture_start_ms + duration_ms
        reason = f"{anchor.get('marker') or '[INTENT]'} marker"
        if anchor.get("anchor_type") == "score":
            reason = "[OTHER] score"
        slots.append(
            {
                "slot_id": f"slot_{slot_id}",
                "span_start_index": word_idx,
                "span_end_idx": word_idx,
                "anchor_text": anchor_text,
                "anchor_start_ms": start_ms,
                "anchor_end_ms": end_ms,
                "reason": reason,
                "gesture_id": gesture_id,
                "gesture_start_ms": gesture_start_ms,
                "gesture_end_ms": gesture_end_ms,
                "gesture_peak_ms": gesture_start_ms + peak_offset,
                "word_peak_ms": word_peak,
                "intent": slot_intent,
                "line_id": line_id,
                "marker_explicit": bool(anchor.get("marker_explicit")),
                "anchor_type": anchor.get("anchor_type"),
            }
        )
        slot_id += 1

    return {
        "utterance_id": utterance_id,
        "lines": lines,
        "gesture_slots": slots,
        "intent_text": intent_anchor_input.get("intent_text"),
        "intent_text_raw": raw_text,
        "intent_labels": intent_anchor_input.get("intent_labels"),
        "speech_text": speech_text,
        "text": intent_anchor_input.get("text"),
    }


def render_intent_lines(lines: list[dict]) -> str:
    rendered = []
    for line in lines:
        intent = normalize_intent_label(line.get("intent")) or "OTHER"
        sentence = (line.get("sentence") or "").strip()
        rendered.append(f"[INTENT={intent}]{sentence}")
    return "\n".join(rendered)


def build_intent_lines_from_lm_output(
    sentences: list[str],
    intent_text: str,
) -> list[dict]:
    if not sentences:
        return []
    parsed = parse_intent_tagged_text(intent_text or "")
    if parsed:
        return parsed
    labels = parse_intent_labels_text(intent_text or "")
    if labels and len(labels) != len(sentences):
        print(
            f"[warn] middle LLM labels {len(labels)} != sentences {len(sentences)}.",
            file=sys.stderr,
        )
    lines = []
    for idx, sentence in enumerate(sentences):
        label = labels[idx] if idx < len(labels) else "OTHER"
        lines.append({
            "intent": label,
            "sentence": sentence,
        })
    return normalize_intent_lines(lines)


def build_speech_text(lines: list[dict], fallback_text: str) -> str:
    spoken_lines = []
    for line in lines:
        sentence = line.get("sentence")
        if sentence:
            spoken_lines.append(sentence)
    spoken_text = "\n".join(spoken_lines).strip()
    if not spoken_text and str(fallback_text).strip():
        spoken_text = str(fallback_text).strip()
    return spoken_text


def extract_sentences_from_placeholders(text: str) -> list[str]:
    matches = list(re.finditer(r"\[INTENT\]", text))
    if not matches:
        return []
    sentences: list[str] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sentence = text[start:end].strip()
        if sentence:
            sentences.append(sentence)
    return sentences


def parse_intent_tagged_text(text: str) -> list[dict]:
    matches = list(re.finditer(INTENT_TAG_RE, text))
    if not matches:
        return []
    lines: list[dict] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sentence = text[start:end].strip()
        if not sentence:
            continue
        lines.append({
            "intent": match.group("intent").strip().upper(),
            "sentence": sentence,
        })
    return normalize_intent_lines(lines)


def parse_intent_labels_text(text: str) -> list[str]:
    labels = []
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = INTENT_TAG_RE.search(line)
        if match:
            label = normalize_intent_label(match.group("intent"))
        else:
            match = re.search(r"INTENT=([A-Z_]+)", line, re.IGNORECASE)
            if match:
                label = normalize_intent_label(match.group(1))
            else:
                match = INTENT_LABEL_ONLY_RE.match(line)
                label = normalize_intent_label(match.group("label")) if match else None
        if label and label in INTENT_LABELS:
            labels.append(label)
    return labels


def split_speech_lines_for_intent(speech_text: str, target_lines: int | None) -> list[str]:
    lines = [line.strip() for line in str(speech_text).splitlines() if line.strip()]
    if not lines:
        return []
    split_lines: list[str] = []
    for line in lines:
        parts = re.split(r"(?<=[.!?])\s+", line.strip())
        parts = [part.strip() for part in parts if part.strip()]
        split_lines.extend(parts if parts else [line.strip()])
    if not split_lines:
        split_lines = lines
    if target_lines and isinstance(target_lines, int) and target_lines > 0:
        if len(split_lines) != target_lines:
            print(
                f"[warn] sentence-split lines ({len(split_lines)}) != target_lines ({target_lines}).",
                file=sys.stderr,
            )
    return split_lines


def split_intent_text(text: str) -> tuple[list[str], str]:
    lines = parse_intent_lines(text)
    labels = [line["intent"] for line in lines if line.get("intent")]
    spoken_text = build_speech_text(lines, str(text))
    return labels, spoken_text


def select_text_field(record: dict) -> tuple[str | None, str | None]:
    for key in TEXT_KEYS:
        value = record.get(key)
        if isinstance(value, str):
            return key, value
    return None, None


def pick_answer_texts(answer_json: Path) -> list[str]:
    texts = []
    if not answer_json.exists():
        return texts
    for line in answer_json.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        _key, value = select_text_field(record)
        if value:
            texts.append(str(value))
    return texts


def print_omni_raw_outputs(answer_json: Path, question_json: Path | None = None) -> None:
    if not answer_json.exists():
        return
    prompt_map: dict[str, str] = {}
    if question_json and question_json.exists():
        try:
            payload = json.loads(question_json.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for item in payload:
                    if not isinstance(item, dict):
                        continue
                    qid = item.get("id")
                    conv = item.get("conversations") or []
                    value = None
                    if isinstance(conv, list) and conv:
                        first = conv[0]
                        if isinstance(first, dict):
                            value = first.get("value")
                    if qid is not None and isinstance(value, str):
                        prompt_map[str(qid)] = value
        except Exception:
            pass
    for raw in answer_json.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            continue
        _key, value = select_text_field(record)
        if not value:
            continue
        qid = record.get("question_id") or record.get("id") or "unknown"
        qid_str = str(qid)
        prompt = prompt_map.get(qid_str)
        if prompt:
            print(f"[omni prompt] {qid_str}")
            print(prompt)
        print(f"[omni raw] {qid_str}")
        print(value)


def extract_continue_flag(text: str) -> int:
    lines = parse_intent_lines(text)
    if not lines:
        return 0
    cont = lines[-1].get("continue")
    if cont in (0, 1):
        return int(cont)
    return 0


def extract_continue_flag_from_answer(answer_json: Path) -> int:
    texts = pick_answer_texts(answer_json)
    if not texts:
        return 0
    return extract_continue_flag(texts[0])


def build_speech_answer_json(answer_json: Path, speech_json: Path) -> dict:
    out_lines = []
    full_text_by_id: dict[str, str] = {}
    raw_text_by_id: dict[str, str] = {}
    labels_by_id: dict[str, list[str]] = {}
    speech_text_by_id: dict[str, str] = {}
    lines_by_id: dict[str, list[dict]] = {}
    for line in answer_json.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        key, full_text = select_text_field(record)
        if not key or full_text is None:
            out_lines.append(json.dumps(record, ensure_ascii=False))
            continue
        extracted_text, parsed_json, parse_error = extract_text_from_json_output(full_text)
        if parse_error is None and parsed_json is not None:
            record["text_json"] = parsed_json
        raw_text = extracted_text if extracted_text is not None else full_text
        inline_lines = parse_inline_intent_sentences(raw_text)
        if inline_lines:
            intent_lines = inline_lines
        else:
            intent_lines = sanitize_intent_lines_keep_continue(parse_intent_lines(raw_text))
        labels = [line["intent"] for line in intent_lines if line.get("intent")]
        speech_text = build_speech_text(intent_lines, raw_text) if intent_lines else raw_text
        speech_text = strip_inline_intent_tags(speech_text)
        intent_text = render_intent_lines(intent_lines) if intent_lines else raw_text
        record[key] = speech_text
        record["speech_text"] = speech_text
        record["intent_text"] = intent_text
        if intent_lines:
            record["lines"] = intent_lines
        if labels:
            record["intent_labels"] = labels
        qid = record.get("question_id") or record.get("id")
        if qid is not None:
            qid_str = str(qid)
            record["turn_id"] = qid
            full_text_by_id[qid_str] = intent_text
            raw_text_by_id[qid_str] = raw_text
            speech_text_by_id[qid_str] = speech_text
            if labels:
                labels_by_id[qid_str] = labels
            if intent_lines:
                lines_by_id[qid_str] = intent_lines
        out_lines.append(json.dumps(record, ensure_ascii=False))
    speech_json.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return {
        "full_text": full_text_by_id,
        "raw_text": raw_text_by_id,
        "intent_labels": labels_by_id,
        "speech_text": speech_text_by_id,
        "lines": lines_by_id,
    }


def build_intent_maps_from_script(turns: list[dict], utterance_ids: list[str]) -> dict:
    full_text_by_id: dict[str, str] = {}
    raw_text_by_id: dict[str, str] = {}
    labels_by_id: dict[str, list[str]] = {}
    speech_text_by_id: dict[str, str] = {}
    lines_by_id: dict[str, list[dict]] = {}
    utter_idx = 0
    for turn in turns:
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        qid = utterance_ids[utter_idx] if utter_idx < len(utterance_ids) else f"script_{utter_idx+1}"
        utter_idx += 1
        raw_text = text
        speech_text = strip_inline_intent_tags(raw_text)
        labels = []
        for match in INLINE_INTENT_TAG_RE.finditer(raw_text):
            label = normalize_intent_label(match.group("intent"))
            if label and label in INTENT_LABELS:
                labels.append(label)
        line_intent = labels[0] if labels else "OTHER"
        line = {
            "line_id": 1,
            "intent": line_intent,
            "sentence": speech_text,
            "continue": 0,
        }
        lines = sanitize_intent_lines_keep_continue([line])
        intent_text = render_intent_lines(lines) if lines else raw_text
        key = str(qid)
        full_text_by_id[key] = intent_text
        raw_text_by_id[key] = raw_text
        if labels:
            labels_by_id[key] = labels
        speech_text_by_id[key] = speech_text
        lines_by_id[key] = lines
    return {
        "full_text": full_text_by_id,
        "raw_text": raw_text_by_id,
        "intent_labels": labels_by_id,
        "speech_text": speech_text_by_id,
        "lines": lines_by_id,
    }


def patch_speech_answer_json(
    speech_json: Path,
    intent_text: str,
    intent_lines: list[dict],
    speech_text: str,
) -> bool:
    if not speech_json.exists():
        return False
    if not intent_lines:
        return False
    sanitized_lines = sanitize_intent_lines_keep_continue(intent_lines)
    labels = [line["intent"] for line in sanitized_lines if line.get("intent")]
    out_lines = []
    updated = False
    for raw in speech_json.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            record = json.loads(raw)
        except json.JSONDecodeError:
            out_lines.append(raw)
            continue
        record["intent_text"] = intent_text
        if speech_text:
            record["speech_text"] = strip_inline_intent_tags(speech_text)
        if sanitized_lines:
            record["lines"] = sanitized_lines
        if labels:
            record["intent_labels"] = labels
        out_lines.append(json.dumps(record, ensure_ascii=False))
        updated = True
    if updated:
        speech_json.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return updated


def attach_intent_text(intent_anchor_obj: dict, intent_maps: dict) -> dict:
    utterance_id = intent_anchor_obj.get("utterance_id")
    if utterance_id is None:
        return intent_anchor_obj
    key = str(utterance_id)
    full_text = intent_maps.get("full_text", {}).get(key)
    if full_text:
        intent_anchor_obj["intent_text"] = full_text
    raw_text = intent_maps.get("raw_text", {}).get(key)
    if raw_text:
        intent_anchor_obj["intent_text_raw"] = raw_text
    labels = intent_maps.get("intent_labels", {}).get(key)
    if labels:
        intent_anchor_obj["intent_labels"] = labels
    speech_text = intent_maps.get("speech_text", {}).get(key)
    if speech_text:
        intent_anchor_obj.setdefault("speech_text", speech_text)
    else:
        raw_text = intent_anchor_obj.get("text")
        if isinstance(raw_text, str):
            intent_anchor_obj.setdefault("speech_text", raw_text)
    lines = intent_maps.get("lines", {}).get(key)
    if lines:
        intent_anchor_obj.setdefault("utterance_lines", lines)
    return intent_anchor_obj


def convert_jsonl_to_txt(answer_json: Path, answer_unit: Path) -> None:
    lines = answer_json.read_text(encoding="utf-8").splitlines()
    out_lines = []
    for line in lines:
        if not line.strip():
            continue
        item = json.loads(line)
        units = item.get("prediction_units", "")
        out_lines.append(units if units else "0")
    answer_unit.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


TEXT_TEST_GESTURE_DICT_TEMPLATE = {
    "PLACEHOLDER_GESTURE": {
        "robot": "so101_follower",
        "gesture_type": "iconic",
        "llm_description": "TODO: describe this gesture for Gesture-Plan selection.",
        "slot_constraints": {
            "preferred_roles": [],
            "compatible_roles": [],
            "incompatible_roles": [],
            "min_duration_s": 0.5,
            "max_duration_s": 3.0,
        },
        "notes": "TODO: fill in recording details or intent.",
        "variants": {
            "normal": {
                "canonical": "",
                "source": {
                    "dataset": "",
                    "episode": 0,
                    "take": 0,
                    "repo_id": "",
                },
                "default_duration_s": 1.0,
                "default_speed_scale": 1.0,
                "scalable": False,
                "speed_scale_range": [1.0, 1.0],
            }
        },
    }
}


def ensure_text_test_gesture_dict(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(TEXT_TEST_GESTURE_DICT_TEMPLATE, indent=2), encoding="utf-8")


def ensure_silence_wav(path: Path, seconds: float = 1.0, sample_rate: int = 16000) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(max(1.0, seconds) * sample_rate)
    silence = b"\x00\x00" * frames
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(silence)


def prompt_text_turn(args) -> str | None:
    if not getattr(args, "_text_test_prompted", False):
        print("[text-test] Enter one line of text per turn. Empty line to stop.")
        args._text_test_prompted = True
    try:
        line = input("text> ").strip()
    except EOFError:
        return None
    if not line:
        return None
    return line


def write_question_file_for_text(text: str, out_path: Path, speech_path: Path) -> tuple[Path, str]:
    if not text.strip():
        raise ValueError("Empty text input is not allowed.")
    qid = f"text_{int(time.time())}"
    payload = [{
        "id": qid,
        "speech": speech_path.as_posix(),
        "conversations": [{
            "from": "human",
            "value": text,
        }],
    }]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path, qid


def normalize_turn_role(role: str) -> str:
    role = (role or "").strip().lower()
    if role in ("assistant", "robot", "system"):
        return "robot"
    return "user"


def build_robot_prompt(text: str, template: str) -> str:
    text = (text or "").strip()
    template = template.replace("{input_text}", "{text}")
    placeholder = "__ROBOT_TEXT__"
    safe_template = template.replace("{text}", placeholder)
    safe_template = safe_template.replace("{", "{{").replace("}", "}}")
    safe_template = safe_template.replace(placeholder, "{text}")
    if "{text}" not in safe_template:
        safe_template = f"{safe_template}\n{{text}}"
    return safe_template.format(text=text)


def load_experiment_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Experiment JSON must be an object: {path}")
    units = data.get("units")
    if not isinstance(units, list) or not units:
        raise ValueError(f"Experiment JSON must include non-empty units: {path}")
    return data


def write_question_file_for_robot_turns(
    turns: list[dict],
    out_path: Path,
    speech_path: Path,
    prompt_template: str,
    strip_tags: bool = False,
) -> list[str]:
    payload = []
    utterance_ids = []
    for idx, turn in enumerate(turns):
        text = (turn.get("text") or "").strip()
        if strip_tags:
            text = strip_inline_intent_tags(text)
        if not text:
            continue
        qid = f"{out_path.stem}_robot_{idx+1}"
        utterance_ids.append(qid)
        payload.append(
            {
                "id": qid,
                "speech": speech_path.as_posix(),
                "conversations": [{
                    "from": "human",
                    "value": build_robot_prompt(text, prompt_template),
                }],
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return utterance_ids


def write_question_file_for_turns(
    turns: list[dict],
    out_path: Path,
    speech_path: Path,
    prompt_template: str,
) -> list[dict]:
    payload = []
    entries: list[dict] = []
    for idx, turn in enumerate(turns):
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        role = normalize_turn_role(turn.get("role"))
        qid = f"{out_path.stem}_{role}_{idx+1}"
        payload.append(
            {
                "id": qid,
                "speech": speech_path.as_posix(),
                "conversations": [{
                    "from": "human",
                    "value": build_robot_prompt(text, prompt_template),
                }],
            }
        )
        entries.append({
            "turn_index": idx,
            "role": role,
            "text": text,
            "utterance_id": qid,
        })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return entries


def select_default_gesture_id(gesture_dict: dict) -> str | None:
    if not isinstance(gesture_dict, dict) or not gesture_dict:
        return None
    for key in sorted(gesture_dict.keys()):
        if key:
            return key
    return None


def build_noncontext_slots(intent_anchor_input: dict, interval_ms: float) -> dict:
    words = intent_anchor_input.get("words") or []
    utterance_id = intent_anchor_input.get("utterance_id")
    if not words:
        return {"utterance_id": utterance_id, "gesture_slots": []}
    total_ms = intent_anchor_input.get("total_duration_ms")
    if not isinstance(total_ms, (int, float)) or total_ms <= 0:
        last = words[-1]
        total_ms = float(last.get("end_ms") or 0.0)
    if total_ms <= 0:
        return {"utterance_id": utterance_id, "gesture_slots": []}
    interval = max(200.0, float(interval_ms))
    times = []
    t = interval / 2.0
    while t < total_ms:
        times.append(t)
        t += interval
    if not times:
        times = [total_ms / 2.0]

    def word_mid(idx: int) -> float:
        w = words[idx]
        start = w.get("start_ms") or 0.0
        end = w.get("end_ms") or start
        return (float(start) + float(end)) / 2.0

    slots = []
    last_idx = None
    for i, target in enumerate(times, start=1):
        best_idx = min(range(len(words)), key=lambda j: abs(word_mid(j) - target))
        if best_idx == last_idx:
            continue
        last_idx = best_idx
        w = words[best_idx]
        slot_id = f"beat_{i}"
        slots.append(
            {
                "slot_id": slot_id,
                "span_start_index": best_idx,
                "span_end_idx": best_idx,
                "anchor_text": w.get("text") or "",
                "anchor_start_ms": w.get("start_ms"),
                "anchor_end_ms": w.get("end_ms"),
                "reason": "uniform beat (non-context)",
            }
        )
    return {"utterance_id": utterance_id, "gesture_slots": slots}


def build_gesture_plan_lines_from_slots(slots_obj: dict, gesture_id: str, params: str, why: str) -> str:
    slots = slots_obj.get("gesture_slots") or slots_obj.get("slots") or []
    lines = []
    for idx, slot in enumerate(slots, start=1):
        slot_id = slot.get("slot_id") or f"slot_{idx}"
        lines.append(f"{slot_id}\t{gesture_id}\t{params}\t{why}")
    return "\n".join(lines) + ("\n" if lines else "")


def build_gesture_plan_lines_from_planned_slots(slots_obj: dict) -> str:
    slots = slots_obj.get("gesture_slots") or slots_obj.get("slots") or []
    lines = []
    for idx, slot in enumerate(slots, start=1):
        slot_id = slot.get("slot_id") or f"slot_{idx}"
        gesture_id = slot.get("gesture_id") or "NONE"
        params = slot.get("params") or "default"
        why = slot.get("reason") or slot.get("semantic_reason") or "Reason: planned"
        lines.append(f"{slot_id}\t{gesture_id}\t{params}\t{why}")
    return "\n".join(lines) + ("\n" if lines else "")


def resolve_gesture_canonical_path(gesture_dict: dict, gesture_id: str, gesture_dict_path: Path) -> str | None:
    entry = gesture_dict.get(gesture_id)
    if not isinstance(entry, dict):
        return None
    variants = entry.get("variants") or {}
    if not isinstance(variants, dict) or not variants:
        return None
    variant = None
    if "normal" in variants:
        variant = variants["normal"]
    elif "soft" in variants:
        variant = variants["soft"]
    else:
        variant = next(iter(variants.values()), None)
    if not isinstance(variant, dict):
        return None
    canonical_rel = variant.get("canonical")
    if not canonical_rel:
        return None
    return str(resolve_canonical_path_value(gesture_dict_path, canonical_rel))


def parse_gesture_plan_lines_tsv(path: Path) -> dict:
    mapping: dict[str, dict] = {}
    if not path.exists():
        return mapping
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        slot_id = parts[0].strip()
        gesture_id = parts[1].strip() or "NONE"
        params = parts[2].strip() if len(parts) > 2 else "default"
        why = "\t".join(parts[3:]).strip() if len(parts) > 3 else ""
        if slot_id:
            mapping[slot_id] = {
                "gesture_id": gesture_id,
                "params": params,
                "why": why,
            }
    return mapping


def write_final_schedule_json(
    slots_obj: dict,
    gesture_plan_lines_path: Path,
    intent_anchor_slots_json: Path,
    alignment_json: Path,
    gesture_dict_path: Path,
    utterance_index: int,
    root: Path,
) -> Path:
    schedule_path = gesture_plan_lines_path.with_suffix(".schedule.json")
    gesture_dict = {}
    if gesture_dict_path.exists():
        try:
            gesture_dict = json.loads(gesture_dict_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            gesture_dict = {}

    audio_path = None
    if alignment_json.exists():
        audio_paths = extract_alignment_audio_paths(alignment_json, root, absolute=False)
        if 0 <= utterance_index < len(audio_paths):
            audio_path = audio_paths[utterance_index]

    lines = slots_obj.get("lines") or []
    lines_by_id = {}
    for line in lines:
        if not isinstance(line, dict):
            continue
        line_id = line.get("line_id")
        if isinstance(line_id, int):
            lines_by_id[line_id] = line

    gesture_plan_map = parse_gesture_plan_lines_tsv(gesture_plan_lines_path)
    schedule = []
    for slot in slots_obj.get("gesture_slots") or slots_obj.get("slots") or []:
        if not isinstance(slot, dict):
            continue
        slot_id = slot.get("slot_id") or ""
        gesture_plan_meta = gesture_plan_map.get(slot_id, {})
        gesture_id = gesture_plan_meta.get("gesture_id") or slot.get("gesture_id") or "NONE"
        start_ms = slot.get("gesture_start_ms")
        end_ms = slot.get("gesture_end_ms")
        duration_ms = None
        if isinstance(start_ms, (int, float)) and isinstance(end_ms, (int, float)):
            duration_ms = float(end_ms) - float(start_ms)
        line_id = slot.get("line_id")
        line_meta = lines_by_id.get(line_id, {})
        schedule.append(
            {
                "slot_id": slot_id or None,
                "gesture_id": gesture_id,
                "params": gesture_plan_meta.get("params") or slot.get("params") or "default",
                "why": gesture_plan_meta.get("why") or slot.get("reason") or "",
                "canonical_path": resolve_gesture_canonical_path(
                    gesture_dict,
                    gesture_id,
                    gesture_dict_path,
                ),
                "start_ms": start_ms,
                "duration_ms": duration_ms,
                "gesture_peak_ms": slot.get("gesture_peak_ms"),
                "word_peak_ms": slot.get("word_peak_ms"),
                "line_id": line_id,
                "intent": slot.get("intent") or line_meta.get("intent"),
                "sentence": line_meta.get("sentence") or "",
                "line_duration_ms": line_meta.get("duration_ms"),
                "intent_anchor_raw_output": line_meta.get("intent_anchor_raw_output") or "",
            }
        )

    payload = {
        "gesture_plan_lines": relativize_path(gesture_plan_lines_path, root),
        "intent_anchor_slots_json": relativize_path(intent_anchor_slots_json, root),
        "alignment_json": relativize_path(alignment_json, root),
        "utterance_index": utterance_index,
        "audio_path": audio_path,
        "lines": lines,
        "schedule": schedule,
    }
    schedule_path.parent.mkdir(parents=True, exist_ok=True)
    schedule_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return schedule_path


def relativize_path(path: Path | None, base: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def normalize_audio_path(value: str | None, base: Path, absolute: bool) -> str | None:
    if not value:
        return None
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path) if absolute else relativize_path(path, base)
    return str(base / path) if absolute else value


def resolve_audio_path(value: str | None, base: Path) -> Path | None:
    if not value:
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() else base / path


def extract_alignment_audio_paths(
    alignment_json: Path,
    exp_root: Path,
    absolute: bool,
) -> list[str | None]:
    try:
        data = json.loads(alignment_json.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] failed to read alignment: {alignment_json}: {exc}", file=sys.stderr)
        return []
    utterances = data.get("utterances") or []
    paths: list[str | None] = []
    for utt in utterances:
        audio_block = utt.get("audio") or {}
        audio_path = audio_block.get("path") if isinstance(audio_block, dict) else None
        paths.append(normalize_audio_path(audio_path, exp_root, absolute))
    return paths


def update_turn_audio_paths(turns: list[dict], audio_paths: list[str | None]) -> bool:
    changed = False
    robot_idx = 0
    for turn in turns:
        if normalize_turn_role(turn.get("role")) != "robot":
            continue
        if robot_idx >= len(audio_paths):
            break
        audio_path = audio_paths[robot_idx]
        if audio_path and turn.get("audio_path") != audio_path:
            turn["audio_path"] = audio_path
            changed = True
        robot_idx += 1
    return changed


def has_reusable_audio(audio_paths: list[str | None], exp_root: Path, robot_count: int) -> bool:
    if not audio_paths or robot_count <= 0 or len(audio_paths) < robot_count:
        return False
    for idx in range(robot_count):
        resolved = resolve_audio_path(audio_paths[idx], exp_root)
        if not resolved or not resolved.exists():
            return False
    return True


def play_unit_audio(unit_root: Path) -> None:
    from omni_speech.infer import omni_all_in_one as omni

    answer_json = unit_root / "answer.json"
    wav_dir = unit_root / "answer_wav"
    if not answer_json.exists():
        print(f"[warn] answer.json not found: {answer_json}", file=sys.stderr)
        return
    wavs = [str(p) for p in omni.sort_wav_paths(wav_dir.glob("*.wav"))]
    if not wavs:
        print(f"[warn] no wavs found: {wav_dir}", file=sys.stderr)
        return
    texts = omni.pick_texts(answer_json)
    print(f"[experiment] playback {len(wavs)} wavs from {wav_dir}")
    for idx, wav in enumerate(wavs):
        label = texts[idx] if idx < len(texts) else "(no text in answer.json)"
        print(f"\n[{idx}] {label}")
        omni.play_wav(wav)


def build_intent_anchor_input_from_text(text: str, utterance_id: str, language: str) -> dict:
    tokens = [tok for tok in text.strip().split() if tok]
    word_ms = 320
    gap_ms = 80
    t = 0.0
    words = []
    for idx, tok in enumerate(tokens):
        start_ms = t
        end_ms = t + word_ms
        words.append({
            "index": idx,
            "text": tok,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "prosody": {
                "mean_f0_hz": None,
                "mean_energy_db": None,
                "pre_pause_ms": 0.0,
                "post_pause_ms": float(gap_ms),
            },
        })
        t = end_ms + gap_ms
    total_ms = max(0.0, t - gap_ms) if tokens else 0.0
    return {
        "utterance_id": utterance_id,
        "text": text,
        "language": language,
        "total_duration_ms": total_ms,
        "words": words,
        "silences": [],
    }


def resolve_device_map(device_map_arg: str, cuda_available: bool):
    if device_map_arg == "auto":
        return "auto"
    if device_map_arg.startswith("cuda") and cuda_available:
        return {"": 0}
    return {"": "cpu"}


def load_text_generator(cache: dict, model_name: str, device_map_arg: str):
    cache_key = (model_name, device_map_arg)
    if cache_key in cache:
        return cache[cache_key]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

    device_map = resolve_device_map(device_map_arg, torch.cuda.is_available())
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )
    generator = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        return_full_text=False,
    )
    cache[cache_key] = (generator, tokenizer, model)
    return cache[cache_key]


def build_intent_lm_kwargs(args) -> dict:
    kwargs = {
        "max_new_tokens": args.middle_llm_max_new_tokens,
        "do_sample": args.middle_llm_do_sample,
        "return_full_text": False,
    }
    if args.middle_llm_do_sample:
        kwargs.update(
            temperature=args.middle_llm_temperature,
            top_p=args.middle_llm_top_p,
        )
    else:
        kwargs.update(
            temperature=1.0,
            top_p=1.0,
        )
    return kwargs


def dump_middle_llm_debug(debug_prefix: Path, prompt: str, raw_output: str) -> None:
    debug_prefix.parent.mkdir(parents=True, exist_ok=True)
    base = str(debug_prefix)
    Path(base + ".prompt.txt").write_text(prompt, encoding="utf-8")
    Path(base + ".raw.txt").write_text(raw_output, encoding="utf-8")


def run_intent_lm_pipeline(
    args,
    speech_text: str,
    target_lines: int | None = None,
    debug_prefix: Path | None = None,
) -> tuple[str, list[dict]]:
    sentences = split_speech_lines_for_intent(speech_text, target_lines)
    if not sentences:
        return "", []
    prompt_text = "\n".join(sentences)
    prompt_template = args.middle_llm_prompt or DEFAULT_INTENT_LM_PROMPT
    prompt = prompt_template.format(
        text=prompt_text,
        count=len(sentences),
    )
    gen_cache: dict = {}
    generator, _tokenizer, _model = load_text_generator(gen_cache, args.middle_llm_model, args.llm_device_map)
    kwargs = build_intent_lm_kwargs(args)
    result = generator(prompt, **kwargs)[0]["generated_text"]
    if debug_prefix is not None:
        dump_middle_llm_debug(debug_prefix, prompt, result)
    intent_lines = build_intent_lines_from_lm_output(sentences, result)
    intent_text = render_intent_lines(intent_lines) if intent_lines else ""
    del generator, _tokenizer, _model
    cleanup_gpu()
    return intent_text, intent_lines


def run_omni_pipeline(
    args,
    root: Path,
    alignment_json: Path,
    intent_anchor_input_json: Path,
    llama_env: dict,
    continue_turn: bool = False,
    line_index: int | None = None,
    target_lines: int | None = None,
) -> int:
    from omni_speech.infer import infer as omni_infer
    from omni_speech.infer import omni_all_in_one as omni

    root.mkdir(parents=True, exist_ok=True)
    question_json = root / "question.json"
    answer_json = root / "answer.json"
    answer_unit = root / "answer.unit"
    wav_dir = root / "answer_wav"
    unit_durations_path = root / "answer.unit_durations.json"

    model_path = args.model_path or omni.detect_model_dir()
    if not model_path:
        raise FileNotFoundError("Model directory not found. Provide --model-path.")

    chat_log_path = resolve_chat_log_path(args, root)
    chat_entries = omni.load_chat_log(chat_log_path) if chat_log_path else []
    assistant_texts: list[str] = []
    intent_lines: list[dict] = []
    turn_id, line_offset = resolve_turn_line_ids(chat_entries, continue_turn)
    assistant_text = ""
    intent_text = ""
    speech_text = ""

    question_file = None
    if not args.skip_infer:
        user_audio_path = None
        user_text = ""
        intent_lm_enabled = getattr(args, "middle_llm", False)
        if intent_lm_enabled:
            base_prompt = args.speech_content_prompt
            content_hint = build_content_line_hint(target_lines)
            if content_hint:
                base_prompt = f"{base_prompt}\n\n{content_hint}"
        else:
            base_prompt = args.speech_prompt_continue if continue_turn else args.speech_prompt
            line_hint = build_line_hint(line_index, target_lines)
            if line_hint:
                base_prompt = f"{base_prompt}\n\n{line_hint}"
        history = format_chat_history(chat_entries, args.max_history_turns) if chat_log_path else ""
        prompt_text = build_prompt_with_history(base_prompt, history, continue_turn and not intent_lm_enabled)
        if continue_turn:
            silence_wav = root / "question_wav" / "continue_silence.wav"
            ensure_silence_wav(silence_wav, seconds=1.0, sample_rate=args.mic_samplerate)
            question_file = omni.write_question_file_for_audio(silence_wav, root / "question.auto.json", prompt=prompt_text)
            user_audio_path = None
        elif args.mic:
            (root / "question_wav").mkdir(parents=True, exist_ok=True)
            mic_wav = root / "question_wav" / "mic_latest.wav"
            omni.record_wav(mic_wav, secs=args.mic_seconds, sr=args.mic_samplerate,
                            device=args.mic_device or "default")
            question_file = omni.write_question_file_for_audio(mic_wav, root / "question.auto.json", prompt=prompt_text)
            user_audio_path = mic_wav
        elif args.audio_file:
            audio_path = Path(args.audio_file).expanduser()
            if not audio_path.exists():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")
            question_file = omni.write_question_file_for_audio(audio_path, root / "question.auto.json", prompt=prompt_text)
            user_audio_path = audio_path
        else:
            if not question_json.exists():
                raise FileNotFoundError(f"question.json not found: {question_json}")
            question_file = question_json
            user_audio_path = None

        infer_args = SimpleNamespace(
            model_path=str(model_path),
            model_base=None,
            is_lora=False,
            s2s=not args.no_s2s,
            load_8bit=args.load_8bit,
            load_4bit=args.load_4bit,
            device=args.device,
            question_file=str(question_file),
            answer_file=str(answer_json),
            conv_mode="llama_3",
            num_chunks=1,
            chunk_idx=0,
            temperature=0.0,
            top_p=None,
            num_beams=1,
            max_new_tokens=args.omni_max_new_tokens,
            input_type="mel",
            mel_size=128,
        )
        omni_infer.eval_model(infer_args)

        if user_audio_path and args.transcribe_user and not continue_turn:
            user_text = omni.transcribe_audio(user_audio_path, args.asr_model)

        assistant_texts = pick_answer_texts(answer_json)
        if getattr(args, "omni_raw_print", False):
            print_omni_raw_outputs(answer_json, question_file)
        if not args.no_print_chat and assistant_texts:
            if user_text and not continue_turn:
                print(f"\n[chat] User: {user_text}")
            for text in assistant_texts:
                print(f"[chat] Assistant: {text}")

        if assistant_texts:
            assistant_text = assistant_texts[0]
            extracted_text, parsed_json, parse_error = extract_text_from_json_output(assistant_text)
            write_json_output_debug(root, turn_id, assistant_text, parsed_json, extracted_text, parse_error)
            if extracted_text:
                assistant_text = extracted_text
            inline_lines = parse_inline_intent_sentences(assistant_text)
            parsed_lines = inline_lines if inline_lines else parse_intent_lines(assistant_text)
            speech_text = build_speech_text(parsed_lines, assistant_text)
            if intent_lm_enabled:
                debug_prefix = None
                if getattr(args, "middle_llm_debug", False):
                    debug_prefix = root / "middle_llm_debug" / f"turn_{sanitize_token(str(turn_id))}"
                intent_text, intent_lines = run_intent_lm_pipeline(
                    args,
                    speech_text,
                    target_lines,
                    debug_prefix=debug_prefix,
                )
                if intent_lines:
                    offset_line_ids(intent_lines, line_offset)
                    speech_text = build_speech_text(intent_lines, speech_text)
            else:
                intent_lines = parsed_lines
                offset_line_ids(intent_lines, line_offset)
                speech_text = build_speech_text(intent_lines, assistant_text)
                enforce_final_continue(intent_lines, line_index, target_lines)
                intent_text = assistant_text

        if chat_log_path and assistant_texts:
            entries = []
            if not continue_turn and user_audio_path:
                entries.append({
                    "role": "user",
                    "text": user_text,
                    "audio_path": str(user_audio_path),
                    "turn_id": turn_id,
                    "timestamp": time.time(),
                })
            assistant_entry = {
                "role": "assistant",
                "text": speech_text,
                "intent_text": intent_text or assistant_text,
                "lines": intent_lines,
                "turn_id": turn_id,
                "timestamp": time.time(),
            }
            if len(intent_lines) == 1:
                assistant_entry["line_id"] = intent_lines[0].get("line_id")
            entries.append(assistant_entry)
            omni.append_chat_log(chat_log_path, entries)

    if not answer_json.exists():
        raise FileNotFoundError(f"answer.json not found: {answer_json}")

    continue_flag = 0
    if not getattr(args, "middle_llm", False):
        continue_flag = extract_continue_flag_from_answer(answer_json)
    if target_lines and line_index == target_lines and continue_flag:
        print("[warn] forcing end of turn on final target line.", file=sys.stderr)
        continue_flag = 0

    if args.skip_vocode:
        return continue_flag

    speech_answer_json = root / "answer_speech.json"
    intent_maps = build_speech_answer_json(answer_json, speech_answer_json)
    if getattr(args, "middle_llm", False) and intent_lines:
        patch_speech_answer_json(speech_answer_json, intent_text, intent_lines, speech_text)
    convert_jsonl_to_txt(speech_answer_json, answer_unit)
    vocoder_ckpt = REPO / "vocoder/g_00500000"
    vocoder_cfg = REPO / "vocoder/config.json"
    omni.clamp_unit_file(answer_unit, vocoder_ckpt)

    wav_dir.mkdir(parents=True, exist_ok=True)
    prev_wav_mtimes = {}
    for p in wav_dir.glob("*.wav"):
        try:
            prev_wav_mtimes[str(p)] = p.stat().st_mtime
        except FileNotFoundError:
            continue

    gen_script = REPO / "fairseq/examples/speech_to_speech/generate_waveform_from_code.py"
    unit_durations_path.unlink(missing_ok=True)
    cmd = [
        str(sys.executable),
        str(gen_script),
        "--in-code-file", str(answer_unit),
        "--vocoder", str(vocoder_ckpt),
        "--vocoder-cfg", str(vocoder_cfg),
        "--results-path", str(wav_dir),
        "--dur-prediction",
    ]
    if alignment_json:
        cmd.extend(["--durations-file", str(unit_durations_path)])
    run_cmd(cmd, cwd=REPO, env=llama_env)

    wav_paths = [str(p) for p in omni.sort_wav_paths(wav_dir.glob("*.wav"))]
    fresh_wavs = []
    for w in wav_paths:
        try:
            mtime = Path(w).stat().st_mtime
        except FileNotFoundError:
            continue
        prev = prev_wav_mtimes.get(w)
        if prev is None or mtime > prev + 1e-6:
            fresh_wavs.append(w)
    if not wav_paths:
        raise FileNotFoundError(f"No wavs generated in {wav_dir}")

    if alignment_json:
        unit_durations = omni.load_unit_durations(unit_durations_path) if unit_durations_path.exists() else []
        generation_info = {
            "temperature": 0.0,
            "top_p": None,
            "num_beams": 1,
            "max_new_tokens": args.omni_max_new_tokens,
        }
        omni.build_alignment_metadata(
            speech_answer_json,
            answer_unit,
            fresh_wavs or wav_paths,
            vocoder_ckpt,
            vocoder_cfg,
            alignment_json,
            unit_durations=unit_durations,
            generation_params=generation_info,
            model_name=str(model_path),
            language=args.output_language,
        )
        try:
            intent_anchor_obj = omni.build_intent_anchor_input_from_alignment(
                alignment_json,
                utterance_index=args.utterance_index,
                fill_pauses=args.fill_pauses_from_silences,
            )
            intent_anchor_obj = attach_intent_text(intent_anchor_obj, intent_maps)
            if getattr(args, "middle_llm", False) and intent_lines:
                intent_anchor_obj["intent_text"] = intent_text
                intent_anchor_obj["intent_labels"] = [line["intent"] for line in intent_lines if line.get("intent")]
                intent_anchor_obj["utterance_lines"] = [{
                    "line_id": line.get("line_id"),
                    "intent": line.get("intent"),
                    "sentence": line.get("sentence") or "",
                    "continue": line.get("continue") or 0,
                } for line in intent_lines]
                if speech_text:
                    intent_anchor_obj["speech_text"] = speech_text
            intent_anchor_input_json.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Intent-Anchor input] wrote {intent_anchor_input_json}")
        except Exception as exc:  # noqa: BLE001
            print(f"[Intent-Anchor input] failed to build: {exc}", file=sys.stderr)

    if args.omni_play and not args.no_play:
        texts = omni.pick_texts(answer_json)
        wavs = fresh_wavs or wav_paths
        for i, wav in enumerate(wavs):
            label = texts[i] if i < len(texts) else "(no text in answer.json)"
            print(f"\n[{i}] {label}")
            omni.play_wav(wav)

    if assistant_texts and wav_paths:
        if not hasattr(args, "_line_results"):
            args._line_results = []
        line_wav_dir = root / "answer_line_wav"
        src_wav = Path(fresh_wavs[0] if fresh_wavs else wav_paths[0])
        use_sentence_split = False
        if use_sentence_split and intent_lines and len(intent_lines) > 1 and alignment_json and alignment_json.exists():
            try:
                alignment_data = json.loads(alignment_json.read_text(encoding="utf-8"))
                utterances = alignment_data.get("utterances") or []
                utterance = utterances[0] if utterances else {}
                words = utterance.get("words") or []
                sentences = [line.get("sentence") or "" for line in intent_lines]
                spans = map_sentences_to_word_spans(sentences, words)
                for idx, line in enumerate(intent_lines):
                    line_id = line.get("line_id") or (idx + 1)
                    alignment_slice, line_start_ms, line_end_ms = build_line_alignment(
                        utterance,
                        spans[idx][0],
                        spans[idx][1],
                    )
                    line_wav_path = line_wav_dir / f"{sanitize_token(str(turn_id))}_{line_id}.wav"
                    duration_ms, _ = extract_wav_segment(
                        src_wav,
                        line_wav_path,
                        line_start_ms,
                        line_end_ms,
                    )
                    line_result = {
                        "turn_id": turn_id,
                        "line_id": line_id,
                        "intent": line.get("intent"),
                        "sentence": line.get("sentence") or "",
                        "intent_text": intent_text or assistant_text,
                        "speech_text": speech_text,
                        "wav_path": line_wav_path,
                        "duration_ms": duration_ms if duration_ms is not None else line_end_ms - line_start_ms,
                        "alignment": alignment_slice,
                    }
                    args._line_results.append(line_result)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] failed to split line audio ({exc}); using single-line output.", file=sys.stderr)
        else:
            line_id = intent_lines[0].get("line_id") if intent_lines else None
            if not isinstance(line_id, int) or line_id < 1:
                line_id = len(getattr(args, "_line_results", [])) + 1
            line_intent = None
            line_sentence = speech_text or assistant_text
            if intent_lines and len(intent_lines) == 1:
                line_intent = intent_lines[0].get("intent")
                if intent_lines[0].get("sentence"):
                    line_sentence = intent_lines[0].get("sentence")
            persisted_wav = persist_line_wav(src_wav, line_wav_dir, turn_id, line_id)
            duration_ms, _ = read_wav_duration_ms(persisted_wav)
            line_result = {
                "turn_id": turn_id,
                "line_id": line_id,
                "intent": line_intent,
                "sentence": line_sentence,
                "intent_text": intent_text or assistant_text,
                "speech_text": speech_text,
                "wav_path": persisted_wav,
                "duration_ms": duration_ms,
            }
            if alignment_json and alignment_json.exists():
                try:
                    alignment_data = json.loads(alignment_json.read_text(encoding="utf-8"))
                    utterances = alignment_data.get("utterances") or []
                    if utterances:
                        line_result["alignment"] = utterances[0]
                        if duration_ms is None:
                            audio_block = utterances[0].get("audio") or {}
                            duration_ms = audio_block.get("duration_ms")
                            line_result["duration_ms"] = duration_ms
                except Exception:
                    pass
            args._line_results.append(line_result)
    return continue_flag


def run_omni_scripted(
    args,
    root: Path,
    question_file: Path,
    alignment_json: Path,
    llama_env: dict,
    model_path: str | None = None,
    omni_runner: OmniRunner | None = None,
    vocoder_runner: VocoderRunner | None = None,
) -> dict:
    from omni_speech.infer import infer as omni_infer
    from omni_speech.infer import omni_all_in_one as omni

    if args.no_s2s:
        raise ValueError("Experiment mode requires S2S output. Remove --no-s2s.")
    if args.skip_vocode:
        raise ValueError("Experiment mode requires vocoder/alignment. Remove --skip-vocode.")

    root.mkdir(parents=True, exist_ok=True)
    answer_json = root / "answer.json"
    answer_unit = root / "answer.unit"
    wav_dir = root / "answer_wav"
    unit_durations_path = root / "answer.unit_durations.json"

    model_path = model_path or args.model_path or omni.detect_model_dir()
    if not model_path:
        raise FileNotFoundError("Model directory not found. Provide --model-path.")

    if not args.skip_infer:
        if omni_runner is not None:
            omni_runner.infer(question_file, answer_json)
        else:
            infer_args = SimpleNamespace(
                model_path=str(model_path),
                model_base=None,
                is_lora=False,
                s2s=True,
                load_8bit=args.load_8bit,
                load_4bit=args.load_4bit,
                device=args.device,
                question_file=str(question_file),
                answer_file=str(answer_json),
                conv_mode="llama_3",
                num_chunks=1,
                chunk_idx=0,
                temperature=0.0,
                top_p=None,
                num_beams=1,
                max_new_tokens=args.omni_max_new_tokens,
                input_type="mel",
                mel_size=128,
            )
            omni_infer.eval_model(infer_args)
        cleanup_gpu()

    if not answer_json.exists():
        raise FileNotFoundError(f"answer.json not found: {answer_json}")

    if getattr(args, "omni_raw_print", False):
        print_omni_raw_outputs(answer_json, question_file)

    speech_answer_json = root / "answer_speech.json"
    intent_maps = build_speech_answer_json(answer_json, speech_answer_json)
    convert_jsonl_to_txt(speech_answer_json, answer_unit)
    vocoder_ckpt = REPO / "vocoder/g_00500000"
    vocoder_cfg = REPO / "vocoder/config.json"
    omni.clamp_unit_file(answer_unit, vocoder_ckpt)

    wav_dir.mkdir(parents=True, exist_ok=True)
    prev_wav_mtimes = {}
    for p in wav_dir.glob("*.wav"):
        try:
            prev_wav_mtimes[str(p)] = p.stat().st_mtime
        except FileNotFoundError:
            continue

    unit_durations_path.unlink(missing_ok=True)
    if vocoder_runner is not None:
        vocoder_runner.generate(
            answer_unit,
            wav_dir,
            unit_durations_path,
            dur_prediction=True,
            speaker_id=-1,
        )
        cleanup_gpu()
    else:
        gen_script = REPO / "fairseq/examples/speech_to_speech/generate_waveform_from_code.py"
        cmd = [
            str(sys.executable),
            str(gen_script),
            "--in-code-file", str(answer_unit),
            "--vocoder", str(vocoder_ckpt),
            "--vocoder-cfg", str(vocoder_cfg),
            "--results-path", str(wav_dir),
            "--dur-prediction",
            "--durations-file", str(unit_durations_path),
        ]
        run_cmd(cmd, cwd=REPO, env=llama_env)

    wav_paths = [str(p) for p in omni.sort_wav_paths(wav_dir.glob("*.wav"))]
    fresh_wavs = []
    for w in wav_paths:
        try:
            mtime = Path(w).stat().st_mtime
        except FileNotFoundError:
            continue
        prev = prev_wav_mtimes.get(w)
        if prev is None or mtime > prev + 1e-6:
            fresh_wavs.append(w)
    if not wav_paths:
        raise FileNotFoundError(f"No wavs generated in {wav_dir}")

    unit_durations = omni.load_unit_durations(unit_durations_path) if unit_durations_path.exists() else []
    generation_info = {
        "temperature": 0.0,
        "top_p": None,
        "num_beams": 1,
        "max_new_tokens": args.omni_max_new_tokens,
    }
    omni.build_alignment_metadata(
        speech_answer_json,
        answer_unit,
        fresh_wavs or wav_paths,
        vocoder_ckpt,
        vocoder_cfg,
        alignment_json,
        unit_durations=unit_durations,
        generation_params=generation_info,
        model_name=str(model_path),
        language=args.output_language,
    )
    return intent_maps


def run_text_test_pipeline(
    args,
    root: Path,
    alignment_json: Path,
    intent_anchor_input_json: Path,
    llama_env: dict,
    continue_turn: bool = False,
    line_index: int | None = None,
    target_lines: int | None = None,
) -> tuple[bool, int]:
    from omni_speech.infer import infer as omni_infer
    from omni_speech.infer import omni_all_in_one as omni

    root.mkdir(parents=True, exist_ok=True)
    user_text = ""
    if not continue_turn:
        user_text = prompt_text_turn(args)
        if not user_text:
            (root / ".text_test_stop").write_text("stop\n", encoding="utf-8")
            return False, 0

    question_json = root / "question.auto.json"
    answer_json = root / "answer.json"
    silence_wav = root / "question_wav" / "text_silence.wav"
    ensure_silence_wav(silence_wav, seconds=1.0, sample_rate=args.mic_samplerate)

    chat_log_path = resolve_chat_log_path(args, root)
    chat_entries = omni.load_chat_log(chat_log_path) if chat_log_path else []
    assistant_texts: list[str] = []
    intent_lines: list[dict] = []
    turn_id, line_offset = resolve_turn_line_ids(chat_entries, continue_turn)
    assistant_text = ""
    intent_text = ""
    speech_text = ""
    history = format_chat_history(chat_entries, args.max_history_turns) if chat_log_path else ""
    intent_lm_enabled = getattr(args, "middle_llm", False)
    if intent_lm_enabled:
        base_prompt = args.speech_content_prompt
        content_hint = build_content_line_hint(target_lines)
        if content_hint:
            base_prompt = f"{base_prompt}\n\n{content_hint}"
    else:
        base_prompt = args.speech_prompt_continue if continue_turn else args.speech_prompt
        line_hint = build_line_hint(line_index, target_lines)
        if line_hint:
            base_prompt = f"{base_prompt}\n\n{line_hint}"
    prompt_text = build_prompt_with_history(base_prompt, history, continue_turn and not intent_lm_enabled)
    if not continue_turn:
        user_text_clean = user_text.replace("<speech>", "").strip()
        prompt_text = f"{prompt_text}\n\nUser: {user_text_clean}"

    question_file, qid = write_question_file_for_text(prompt_text, question_json, silence_wav)
    model_path = args.model_path or omni.detect_model_dir()
    if not model_path:
        raise FileNotFoundError("Model directory not found. Provide --model-path.")
    infer_args = SimpleNamespace(
        model_path=str(model_path),
        model_base=None,
        is_lora=False,
        s2s=not args.no_s2s,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        device=args.device,
        question_file=str(question_file),
        answer_file=str(answer_json),
        conv_mode="llama_3",
        num_chunks=1,
        chunk_idx=0,
        temperature=0.0,
        top_p=None,
        num_beams=1,
        max_new_tokens=args.omni_max_new_tokens,
        input_type="mel",
        mel_size=128,
    )
    omni_infer.eval_model(infer_args)

    assistant_texts = pick_answer_texts(answer_json)
    if not args.no_print_chat:
        if not continue_turn:
            print(f"\n[chat] User: {user_text}")
        for text in assistant_texts:
            print(f"[chat] Assistant: {text}")

    if assistant_texts:
        assistant_text = assistant_texts[0]
        extracted_text, parsed_json, parse_error = extract_text_from_json_output(assistant_text)
        write_json_output_debug(root, turn_id, assistant_text, parsed_json, extracted_text, parse_error)
        if extracted_text:
            assistant_text = extracted_text
        inline_lines = parse_inline_intent_sentences(assistant_text)
        parsed_lines = inline_lines if inline_lines else parse_intent_lines(assistant_text)
        speech_text = build_speech_text(parsed_lines, assistant_text)
        if intent_lm_enabled:
            debug_prefix = None
            if getattr(args, "middle_llm_debug", False):
                debug_prefix = root / "middle_llm_debug" / f"turn_{sanitize_token(str(turn_id))}"
            intent_text, intent_lines = run_intent_lm_pipeline(
                args,
                speech_text,
                target_lines,
                debug_prefix=debug_prefix,
            )
            if intent_lines:
                offset_line_ids(intent_lines, line_offset)
                speech_text = build_speech_text(intent_lines, speech_text)
        else:
            intent_lines = parsed_lines
            offset_line_ids(intent_lines, line_offset)
            speech_text = build_speech_text(intent_lines, assistant_text)
            enforce_final_continue(intent_lines, line_index, target_lines)
            intent_text = assistant_text

    if chat_log_path and assistant_texts:
        entries = []
        if not continue_turn:
            entries.append({
                "role": "user",
                "text": user_text,
                "turn_id": turn_id,
                "timestamp": time.time(),
            })
        assistant_entry = {
            "role": "assistant",
            "text": speech_text,
            "intent_text": intent_text or assistant_text,
            "lines": intent_lines,
            "turn_id": turn_id,
            "timestamp": time.time(),
        }
        if len(intent_lines) == 1:
            assistant_entry["line_id"] = intent_lines[0].get("line_id")
        entries.append(assistant_entry)
        omni.append_chat_log(chat_log_path, entries)

    continue_flag = 0
    if not getattr(args, "middle_llm", False):
        continue_flag = extract_continue_flag_from_answer(answer_json)
        if target_lines and line_index == target_lines and continue_flag:
            print("[warn] forcing end of turn on final target line.", file=sys.stderr)
            continue_flag = 0

    if args.skip_vocode:
        return True, continue_flag

    answer_unit = root / "answer.unit"
    wav_dir = root / "answer_wav"
    unit_durations_path = root / "answer.unit_durations.json"
    speech_answer_json = root / "answer_speech.json"
    intent_maps = build_speech_answer_json(answer_json, speech_answer_json)
    if getattr(args, "middle_llm", False) and intent_lines:
        patch_speech_answer_json(speech_answer_json, intent_text, intent_lines, speech_text)
    convert_jsonl_to_txt(speech_answer_json, answer_unit)
    vocoder_ckpt = REPO / "vocoder/g_00500000"
    vocoder_cfg = REPO / "vocoder/config.json"
    omni.clamp_unit_file(answer_unit, vocoder_ckpt)

    wav_dir.mkdir(parents=True, exist_ok=True)
    prev_wav_mtimes = {}
    for p in wav_dir.glob("*.wav"):
        try:
            prev_wav_mtimes[str(p)] = p.stat().st_mtime
        except FileNotFoundError:
            continue

    gen_script = REPO / "fairseq/examples/speech_to_speech/generate_waveform_from_code.py"
    unit_durations_path.unlink(missing_ok=True)
    cmd = [
        str(sys.executable),
        str(gen_script),
        "--in-code-file", str(answer_unit),
        "--vocoder", str(vocoder_ckpt),
        "--vocoder-cfg", str(vocoder_cfg),
        "--results-path", str(wav_dir),
        "--dur-prediction",
        "--durations-file", str(unit_durations_path),
    ]
    run_cmd(cmd, cwd=REPO, env=llama_env)

    wav_paths = [str(p) for p in omni.sort_wav_paths(wav_dir.glob("*.wav"))]
    fresh_wavs = []
    for w in wav_paths:
        try:
            mtime = Path(w).stat().st_mtime
        except FileNotFoundError:
            continue
        prev = prev_wav_mtimes.get(w)
        if prev is None or mtime > prev + 1e-6:
            fresh_wavs.append(w)
    if not wav_paths:
        raise FileNotFoundError(f"No wavs generated in {wav_dir}")

    if alignment_json:
        unit_durations = omni.load_unit_durations(unit_durations_path) if unit_durations_path.exists() else []
        generation_info = {
            "temperature": 0.0,
            "top_p": None,
            "num_beams": 1,
            "max_new_tokens": args.omni_max_new_tokens,
        }
        omni.build_alignment_metadata(
            speech_answer_json,
            answer_unit,
            fresh_wavs or wav_paths,
            vocoder_ckpt,
            vocoder_cfg,
            alignment_json,
            unit_durations=unit_durations,
            generation_params=generation_info,
            model_name=str(model_path),
            language=args.output_language,
        )
        try:
            intent_anchor_obj = omni.build_intent_anchor_input_from_alignment(
                alignment_json,
                utterance_index=args.utterance_index,
                fill_pauses=args.fill_pauses_from_silences,
            )
            intent_anchor_obj = attach_intent_text(intent_anchor_obj, intent_maps)
            if getattr(args, "middle_llm", False) and intent_lines:
                intent_anchor_obj["intent_text"] = intent_text
                intent_anchor_obj["intent_labels"] = [line["intent"] for line in intent_lines if line.get("intent")]
                intent_anchor_obj["utterance_lines"] = [{
                    "line_id": line.get("line_id"),
                    "intent": line.get("intent"),
                    "sentence": line.get("sentence") or "",
                    "continue": line.get("continue") or 0,
                } for line in intent_lines]
                if speech_text:
                    intent_anchor_obj["speech_text"] = speech_text
            intent_anchor_input_json.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[Intent-Anchor input] wrote {intent_anchor_input_json}")
        except Exception as exc:  # noqa: BLE001
            print(f"[Intent-Anchor input] failed to build: {exc}", file=sys.stderr)

    if assistant_texts and wav_paths:
        if not hasattr(args, "_line_results"):
            args._line_results = []
        line_wav_dir = root / "answer_line_wav"
        src_wav = Path(fresh_wavs[0] if fresh_wavs else wav_paths[0])
        use_sentence_split = False
        if use_sentence_split and intent_lines and len(intent_lines) > 1 and alignment_json and alignment_json.exists():
            try:
                alignment_data = json.loads(alignment_json.read_text(encoding="utf-8"))
                utterances = alignment_data.get("utterances") or []
                utterance = utterances[0] if utterances else {}
                words = utterance.get("words") or []
                sentences = [line.get("sentence") or "" for line in intent_lines]
                spans = map_sentences_to_word_spans(sentences, words)
                for idx, line in enumerate(intent_lines):
                    line_id = line.get("line_id") or (idx + 1)
                    alignment_slice, line_start_ms, line_end_ms = build_line_alignment(
                        utterance,
                        spans[idx][0],
                        spans[idx][1],
                    )
                    line_wav_path = line_wav_dir / f"{sanitize_token(str(turn_id))}_{line_id}.wav"
                    duration_ms, _ = extract_wav_segment(
                        src_wav,
                        line_wav_path,
                        line_start_ms,
                        line_end_ms,
                    )
                    line_result = {
                        "turn_id": turn_id,
                        "line_id": line_id,
                        "intent": line.get("intent"),
                        "sentence": line.get("sentence") or "",
                        "intent_text": intent_text or assistant_text,
                        "speech_text": speech_text,
                        "wav_path": line_wav_path,
                        "duration_ms": duration_ms if duration_ms is not None else line_end_ms - line_start_ms,
                        "alignment": alignment_slice,
                    }
                    args._line_results.append(line_result)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] failed to split line audio ({exc}); using single-line output.", file=sys.stderr)
        else:
            line_id = intent_lines[0].get("line_id") if intent_lines else None
            if not isinstance(line_id, int) or line_id < 1:
                line_id = len(getattr(args, "_line_results", [])) + 1
            line_intent = None
            line_sentence = speech_text or assistant_text
            if intent_lines and len(intent_lines) == 1:
                line_intent = intent_lines[0].get("intent")
                if intent_lines[0].get("sentence"):
                    line_sentence = intent_lines[0].get("sentence")
            persisted_wav = persist_line_wav(src_wav, line_wav_dir, turn_id, line_id)
            duration_ms, _ = read_wav_duration_ms(persisted_wav)
            line_result = {
                "turn_id": turn_id,
                "line_id": line_id,
                "intent": line_intent,
                "sentence": line_sentence,
                "intent_text": intent_text or assistant_text,
                "speech_text": speech_text,
                "wav_path": persisted_wav,
                "duration_ms": duration_ms,
            }
            if alignment_json and alignment_json.exists():
                try:
                    alignment_data = json.loads(alignment_json.read_text(encoding="utf-8"))
                    utterances = alignment_data.get("utterances") or []
                    if utterances:
                        line_result["alignment"] = utterances[0]
                        if duration_ms is None:
                            audio_block = utterances[0].get("audio") or {}
                            duration_ms = audio_block.get("duration_ms")
                            line_result["duration_ms"] = duration_ms
                except Exception:
                    pass
            args._line_results.append(line_result)
    return True, continue_flag


def run_experiment_pipeline(args, root: Path, llama_env: dict) -> None:
    if getattr(args, "experiment_script_audio", False):
        run_experiment_script_audio(args, root, llama_env)
        return
    exp_path = resolve_path(args.experiment_json, REPO)
    exp_data = load_experiment_json(exp_path)
    exp_id = exp_data.get("experiment_id") or exp_path.stem
    exp_root = Path(args.experiment_out).expanduser() if args.experiment_out else root / "experiments" / exp_id
    exp_root.mkdir(parents=True, exist_ok=True)

    prompt_template = DEFAULT_ROBOT_READ_PROMPT
    if getattr(args, "experiment_script_intent", False):
        prompt_template = DEFAULT_SCRIPT_AUDIO_PROMPT
    silence_wav = exp_root / "question_wav" / "text_silence.wav"
    ensure_silence_wav(silence_wav, seconds=1.0, sample_rate=args.mic_samplerate)

    gesture_dict_path = resolve_path(args.gesture_dict, REPO)
    gesture_dict = json.loads(gesture_dict_path.read_text(encoding="utf-8")) if gesture_dict_path.exists() else {}
    c1_gesture_id = args.c1_gesture_id or select_default_gesture_id(gesture_dict)
    if args.c1_gesture_id and args.c1_gesture_id not in gesture_dict:
        raise ValueError(f"C1 gesture_id not in gesture_dict: {args.c1_gesture_id}")
    if not c1_gesture_id:
        print("[warn] C1 gesture_id not found; C1 outputs will be empty.", file=sys.stderr)

    if not hasattr(args, "_generator_cache"):
        args._generator_cache = {}

    llama_env = llama_env or build_llama_env(Path(args.llama_omni_python))
    from omni_speech.infer import omni_all_in_one as omni

    summary = {
        "experiment_id": exp_id,
        "source_json": str(exp_path),
        "conditions": exp_data.get("conditions") or [],
        "units": [],
    }
    exp_updated = False

    for unit_idx, unit in enumerate(exp_data.get("units") or [], start=1):
        unit_id = unit.get("unit_id") or f"unit_{unit_idx}"
        turns = unit.get("turns") or []
        robot_turns = [t for t in turns if normalize_turn_role(t.get("role")) == "robot"]
        if not robot_turns:
            print(f"[warn] no robot turns in unit {unit_id}; skipping.", file=sys.stderr)
            continue

        unit_root = exp_root / unit_id
        unit_root.mkdir(parents=True, exist_ok=True)
        question_json = unit_root / "question.json"
        alignment_json = unit_root / "answer_alignment.json"
        utterance_ids = write_question_file_for_robot_turns(
            robot_turns,
            question_json,
            silence_wav,
            prompt_template,
            strip_tags=getattr(args, "experiment_script_intent", False),
        )
        script_intent_maps = None
        if getattr(args, "experiment_script_intent", False):
            script_intent_maps = build_intent_maps_from_script(robot_turns, utterance_ids)

        intent_maps = run_omni_scripted(
            args,
            unit_root,
            question_json,
            alignment_json,
            llama_env,
        )
        if script_intent_maps is not None:
            intent_maps = script_intent_maps
        if args.experiment_play:
            play_unit_audio(unit_root)
        alignment = json.loads(alignment_json.read_text(encoding="utf-8"))
        utterances = alignment.get("utterances") or []
        audio_paths = extract_alignment_audio_paths(
            alignment_json,
            exp_root,
            absolute=args.experiment_play,
        )

        if args.experiment_play and audio_paths and update_turn_audio_paths(turns, audio_paths):
            exp_updated = True

        unit_entry = {
            "unit_id": unit_id,
            "notes": unit.get("notes") or [],
            "turns": [],
        }
        summary["units"].append(unit_entry)

        robot_idx = 0
        for turn in turns:
            role = normalize_turn_role(turn.get("role"))
            text = (turn.get("text") or "").strip()
            if role != "robot":
                unit_entry["turns"].append({"role": role, "text": text})
                continue

            if robot_idx >= len(utterances):
                print(f"[warn] missing alignment for {unit_id} robot turn {robot_idx+1}.", file=sys.stderr)
                unit_entry["turns"].append({"role": role, "text": text})
                robot_idx += 1
                continue

            intent_anchor_input_path = unit_root / f"intent_anchor_input_{robot_idx}.json"
            intent_anchor_obj = omni.build_intent_anchor_input_from_alignment(
                alignment_json,
                utterance_index=robot_idx,
                fill_pauses=args.fill_pauses_from_silences,
            )
            intent_anchor_obj = attach_intent_text(intent_anchor_obj, intent_maps)
            intent_anchor_input_path.write_text(json.dumps(intent_anchor_obj, ensure_ascii=False, indent=2), encoding="utf-8")

            utterance = utterances[robot_idx]
            audio_path = None
            audio_block = utterance.get("audio") or {}
            if isinstance(audio_block, dict):
                audio_path = audio_block.get("path")
            audio_path = normalize_audio_path(audio_path, exp_root, args.experiment_play)

            cond_entries = {}

            intent_anchor_slots_c0 = {"utterance_id": intent_anchor_obj.get("utterance_id"), "gesture_slots": []}
            intent_anchor_slots_c0_path = unit_root / f"intent_anchor_slots_C0_{robot_idx}.json"
            intent_anchor_slots_c0_path.write_text(json.dumps(intent_anchor_slots_c0, ensure_ascii=False, indent=2), encoding="utf-8")
            cond_entries["C0"] = {
                "intent_anchor_slots_json": relativize_path(intent_anchor_slots_c0_path, exp_root),
                "gesture_plan_lines": None,
            }

            intent_anchor_slots_c1 = build_noncontext_slots(intent_anchor_obj, args.c1_slot_interval_ms)
            intent_anchor_slots_c1_path = unit_root / f"intent_anchor_slots_C1_{robot_idx}.json"
            intent_anchor_slots_c1_path.write_text(json.dumps(intent_anchor_slots_c1, ensure_ascii=False, indent=2), encoding="utf-8")
            gesture_plan_lines_c1_path = unit_root / f"gesture_plan_lines_C1_{robot_idx}.tsv"
            gesture_plan_lines_c1 = ""
            if c1_gesture_id:
                gesture_plan_lines_c1 = build_gesture_plan_lines_from_slots(
                    intent_anchor_slots_c1,
                    c1_gesture_id,
                    args.c1_params,
                    "non-context beat",
                )
            gesture_plan_lines_c1_path.write_text(gesture_plan_lines_c1, encoding="utf-8")
            cond_entries["C1"] = {
                "intent_anchor_slots_json": relativize_path(intent_anchor_slots_c1_path, exp_root),
                "gesture_plan_lines": relativize_path(gesture_plan_lines_c1_path, exp_root),
                "gesture_id": c1_gesture_id,
            }

            intent_anchor_slots_c2_path = unit_root / f"intent_anchor_slots_C2_{robot_idx}.json"
            gesture_plan_lines_c2_path = unit_root / f"gesture_plan_lines_C2_{robot_idx}.tsv"
            allow_implicit_other = not getattr(args, "no_implicit_other", False)
            if getattr(args, "experiment_script_intent", False):
                allow_implicit_other = False
            intent_anchor_slots_c2 = build_slots_from_intent_markers(
                intent_anchor_obj,
                gesture_dict,
                allow_implicit_other=allow_implicit_other,
            )
            gesture_plan_output = build_gesture_plan_lines_from_planned_slots(intent_anchor_slots_c2)
            write_anchor_audio_manifest(
                unit_root,
                alignment_json,
                intent_anchor_slots_c2,
                utterance_index=robot_idx,
                manifest_path=unit_root / f"answer_line_audio_{robot_idx}.json",
            )
            intent_anchor_slots_c2_path.write_text(json.dumps(intent_anchor_slots_c2, ensure_ascii=False, indent=2), encoding="utf-8")
            gesture_plan_lines_c2_path.write_text(gesture_plan_output, encoding="utf-8")
            write_final_schedule_json(
                intent_anchor_slots_c2,
                gesture_plan_lines_c2_path,
                intent_anchor_slots_c2_path,
                alignment_json,
                gesture_dict_path,
                0,
                exp_root,
            )
            cond_entries["C2"] = {
                "intent_anchor_slots_json": relativize_path(intent_anchor_slots_c2_path, exp_root),
                "gesture_plan_lines": relativize_path(gesture_plan_lines_c2_path, exp_root),
            }

            turn_entry = {
                "role": role,
                "text": text,
                "utterance_index": robot_idx,
                "utterance_id": intent_anchor_obj.get("utterance_id") or (utterance_ids[robot_idx] if robot_idx < len(utterance_ids) else None),
                "audio_path": audio_path,
                "alignment_json": relativize_path(alignment_json, exp_root),
                "intent_anchor_input_json": relativize_path(intent_anchor_input_path, exp_root),
                "conditions": cond_entries,
            }
            unit_entry["turns"].append(turn_entry)
            robot_idx += 1

    summary_path = exp_root / "gesture_script.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[experiment] wrote {summary_path}")
    if exp_updated:
        exp_path.write_text(json.dumps(exp_data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[experiment] updated {exp_path}")


def run_experiment_script_audio(args, root: Path, llama_env: dict) -> None:
    exp_path = resolve_path(args.experiment_json, REPO)
    exp_data = load_experiment_json(exp_path)
    exp_id = exp_data.get("experiment_id") or exp_path.stem
    exp_root = Path(args.experiment_out).expanduser() if args.experiment_out else root / "experiments" / exp_id
    exp_root.mkdir(parents=True, exist_ok=True)

    prompt_template = args.experiment_script_prompt or DEFAULT_SCRIPT_AUDIO_PROMPT
    silence_wav = exp_root / "question_wav" / "text_silence.wav"
    ensure_silence_wav(silence_wav, seconds=1.0, sample_rate=args.mic_samplerate)

    summary = {
        "experiment_id": exp_id,
        "source_json": str(exp_path),
        "prompt": prompt_template,
        "units": [],
    }

    for unit_idx, unit in enumerate(exp_data.get("units") or [], start=1):
        unit_id = unit.get("unit_id") or f"unit_{unit_idx}"
        turns = unit.get("turns") or []
        if not turns:
            print(f"[warn] no turns in unit {unit_id}; skipping.", file=sys.stderr)
            continue

        unit_root = exp_root / unit_id
        unit_root.mkdir(parents=True, exist_ok=True)
        script_root = unit_root / "script_audio"
        script_root.mkdir(parents=True, exist_ok=True)

        question_json = script_root / "question.json"
        alignment_json = script_root / "answer_alignment.json"
        turn_entries = write_question_file_for_turns(turns, question_json, silence_wav, prompt_template)
        if not turn_entries:
            print(f"[warn] no scripted turns for {unit_id}; skipping.", file=sys.stderr)
            continue

        run_omni_scripted(
            args,
            script_root,
            question_json,
            alignment_json,
            llama_env,
        )
        if args.experiment_play:
            play_unit_audio(script_root)

        utter_map: dict[str, dict] = {}
        if alignment_json.exists():
            try:
                alignment = json.loads(alignment_json.read_text(encoding="utf-8"))
                for utterance in alignment.get("utterances") or []:
                    if isinstance(utterance, dict) and utterance.get("utterance_id"):
                        utter_map[str(utterance["utterance_id"])] = utterance
            except Exception:
                pass

        unit_entry = {
            "unit_id": unit_id,
            "turns": [],
            "alignment_json": relativize_path(alignment_json, exp_root),
            "audio_root": relativize_path(script_root, exp_root),
        }
        for entry in turn_entries:
            audio_path = None
            utter = utter_map.get(entry["utterance_id"])
            if isinstance(utter, dict):
                audio_block = utter.get("audio") or {}
                audio_path = normalize_audio_path(audio_block.get("path"), exp_root, absolute=False)
            unit_entry["turns"].append({
                "turn_index": entry["turn_index"],
                "role": entry["role"],
                "text": entry["text"],
                "utterance_id": entry["utterance_id"],
                "audio_path": audio_path,
            })
        summary["units"].append(unit_entry)

    summary_path = exp_root / "script_audio_manifest.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[experiment] wrote {summary_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None,
                    help="Root directory for input/output artifacts (default: <repo>/runs/demo).")
    ap.add_argument("--stage", default="full", choices=("full", "llm"),
                    help="Internal use: run only LLM stages when set to llm.")
    ap.add_argument("--alignment-json", default="answer_alignment.json",
                    help="answer_alignment.json (absolute or relative to --root).")
    ap.add_argument("--intent-anchor-input-json", default="intent_anchor_input.json",
                    help="Intent-Anchor input JSON (absolute or relative to --root).")
    ap.add_argument("--intent-anchor-slots-json", default="intent_anchor_slots.json",
                    help="Intent-Anchor slots output JSON (absolute or relative to --root).")
    ap.add_argument("--gesture-plan-lines", default="gesture_plan_lines.tsv",
                    help="Gesture-Plan lines output TSV (absolute or relative to --root).")
    ap.add_argument("--gesture-dict", default=None,
                    help="Gesture dictionary JSON path (absolute or relative to repo).")
    ap.add_argument("--utterance-index", type=int, default=0)
    ap.add_argument("--fill-pauses-from-silences", action="store_true")
    ap.add_argument("--no-implicit-other", action="store_true",
                    help="Disable implicit OTHER anchors when no explicit tags are present.")

    ap.add_argument("--llama-omni-python",
                    default=None,
                    help="Python executable for the llama-omni environment.")

    ap.add_argument("--run-omni", action="store_true",
                    help="Run omni_all_in_one.py before Intent-Anchor/Gesture-Plan.")
    ap.add_argument("--model-path",
                    default=None,
                    help="Model directory for omni_all_in_one.py (config.json is inside).")
    ap.add_argument("--device", default="cuda", help="Device for omni_all_in_one.py (cuda/cpu).")
    ap.add_argument("--omni-max-new-tokens", type=int, default=256,
                    help="Max new tokens for omni_all_in_one.py.")
    ap.add_argument("--no-s2s", action="store_true", help="Disable S2S in omni_all_in_one.py.")
    ap.add_argument("--load-8bit", action="store_true", help="Load omni model in 8bit.")
    ap.add_argument("--load-4bit", action="store_true", help="Load omni model in 4bit.")
    ap.add_argument("--skip-infer", action="store_true", help="Skip omni inference step.")
    ap.add_argument("--skip-vocode", action="store_true", help="Skip omni vocoder step.")
    ap.add_argument("--no-play", action="store_true", help="Do not play audio in omni stage.")
    ap.add_argument("--omni-play", action="store_true",
                    help="Enable audio playback in omni stage (default is no playback).")
    ap.add_argument("--output-language", default="en", help="Language tag for omni output.")
    ap.add_argument("--mic", action="store_true", help="Record from mic for omni stage.")
    ap.add_argument("--mic-seconds", type=float, default=6.0)
    ap.add_argument("--mic-samplerate", type=int, default=16000)
    ap.add_argument("--mic-device", default=None)
    ap.add_argument("--text-test", action="store_true",
                    help="Interactive text-only test: text input, fake gesture dict, no robot replay.")
    ap.add_argument("--text-test-play-audio", action="store_true",
                    help="Allow audio playback during text-test (enables replay stage).")
    ap.add_argument("--text-test-replay-robot", action="store_true",
                    help="Allow robot replay during text-test (enables replay stage).")
    ap.add_argument("--audio-file", default=None, help="Audio file for omni stage.")
    ap.add_argument("--speech-prompt", default=DEFAULT_SPEECH_PROMPT,
                    help="Prompt text for question.auto.json in omni stage.")
    ap.add_argument("--speech-prompt-continue", default=DEFAULT_SPEECH_PROMPT_CONTINUE,
                    help="Prompt text for continuation turns (same reply).")
    ap.add_argument("--middle-llm", "--intent-lm", dest="middle_llm",
                    action=argparse.BooleanOptionalAction, default=False,
                    help="Insert a middle LLM to tag intents between omni and Intent-Anchor.")
    ap.add_argument("--speech-content-prompt", default=DEFAULT_SPEECH_CONTENT_PROMPT,
                    help="Prompt for content-only omni replies when --middle-llm is enabled.")
    ap.add_argument("--middle-llm-prompt", "--intent-lm-prompt", dest="middle_llm_prompt",
                    default=None,
                    help="Prompt template for intent tagging (use {text} placeholder).")
    ap.add_argument("--middle-llm-model", "--intent-lm-model", dest="middle_llm_model",
                    default=None,
                    help="Model name for middle LLM (defaults to meta-llama/Meta-Llama-3-8B-Instruct).")
    ap.add_argument("--middle-llm-max-new-tokens", "--intent-lm-max-new-tokens",
                    dest="middle_llm_max_new_tokens", type=int, default=256)
    ap.add_argument("--middle-llm-do-sample", "--intent-lm-do-sample",
                    dest="middle_llm_do_sample", action="store_true")
    ap.add_argument("--middle-llm-temperature", "--intent-lm-temperature",
                    dest="middle_llm_temperature", type=float, default=1.0)
    ap.add_argument("--middle-llm-top-p", "--intent-lm-top-p",
                    dest="middle_llm_top_p", type=float, default=0.9)
    ap.add_argument("--middle-llm-debug", action="store_true",
                    help="Dump middle LLM prompt/raw output under <root>/middle_llm_debug.")
    ap.add_argument("--chat-log", default="conversation_log.jsonl",
                    help="Conversation log JSONL (root-relative unless absolute).")
    ap.add_argument("--no-chat-log", action="store_true",
                    help="Disable chat log usage.")
    ap.add_argument("--no-print-chat", action="store_true",
                    help="Disable chat-style output after omni inference.")
    ap.add_argument("--max-history-turns", type=int, default=4,
                    help="Max previous user/assistant turns to include.")
    ap.add_argument("--target-lines", type=int, default=0,
                    help="Target total lines per assistant turn (0 disables).")
    ap.add_argument("--max-continue-lines", type=int, default=3,
                    help="Max continuation lines per turn (0 disables, -1 unlimited).")
    ap.add_argument("--transcribe-user", action="store_true",
                    help="Transcribe user audio for chat history.")
    ap.add_argument("--asr-model", default="base",
                    help="Whisper model name for transcription.")
    ap.add_argument("--turns", type=int, default=None,
                    help="Number of conversation turns (default: loop for --mic, otherwise 1).")
    ap.add_argument("--experiment-json", default=None,
                    help="Fixed experiment script JSON path (absolute or relative to repo).")
    ap.add_argument("--experiment-out", default=None,
                    help="Output directory for experiment artifacts (default: <root>/experiments/<experiment_id>).")
    ap.add_argument("--experiment-play", action="store_true",
                    help="Play generated audio after each unit in experiment mode.")
    ap.add_argument("--experiment-script-intent", action="store_true",
                    help="Use script text as intent markers and strip tags from the prompt.")
    ap.add_argument("--experiment-script-audio", action="store_true",
                    help="Generate read-aloud audio for all turns and save under <unit>/script_audio.")
    ap.add_argument("--experiment-script-prompt", default=DEFAULT_SCRIPT_AUDIO_PROMPT,
                    help="Prompt template for script audio (use {text} placeholder).")
    ap.add_argument("--robot-read-prompt", default=DEFAULT_ROBOT_READ_PROMPT,
                    help="Prompt template for robot tag-only output. Use {text} placeholder.")
    ap.add_argument("--c1-gesture-id", default=None,
                    help="Gesture ID to use for non-context condition (C1).")
    ap.add_argument("--c1-slot-interval-ms", type=float, default=2500.0,
                    help="Slot interval (ms) for non-context beats (C1).")
    ap.add_argument("--c1-params", default="default",
                    help="Gesture-Plan params field for C1 (e.g., speed=1.0;amplitude=1.0).")
    ap.add_argument("--omni-raw-print", action="store_true",
                    help="Print raw LLaMA-Omni outputs to stdout.")
    ap.add_argument("--llm-device-map", default="cuda",
                    help="Device map for middle LLM (cuda, auto, cpu).")

    ap.add_argument("--robot-port",
                    default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AB9068635-if00",
                    help="SO-101 serial port.")
    ap.add_argument("--robot-id", default="my_follower_arm", help="Robot id for connection.")
    ap.add_argument("--use-degrees", action="store_true", default=True,
                    help="Send actions in degrees.")
    ap.add_argument("--audio-path", default=None, help="Override audio wav path.")
    ap.add_argument("--no-audio", action="store_true", help="Do not play audio.")
    ap.add_argument("--dry-run", action="store_true", help="Print schedule only, no playback.")
    ap.add_argument("--skip-replay", action="store_true", help="Skip replay step.")
    ap.add_argument("--no-hold", action="store_true",
                    help="Disconnect robot after replay instead of waiting.")
    ap.add_argument("--replay-via-uv", action=argparse.BooleanOptionalAction, default=True,
                    help="Run replay via uv from --uv-project.")
    ap.add_argument("--uv-project", default=None,
                    help="Project directory containing uv environment for lerobot.")

    args = ap.parse_args()
    if args.middle_llm_model is None:
        args.middle_llm_model = "meta-llama/Meta-Llama-3-8B-Instruct"
    if not args.mic and not args.audio_file and not args.run_omni and not args.text_test:
        args.mic = True
        args.omni_play = True

    root = resolve_root_path(args.root)
    args.root = str(root)
    text_test_stop_file = None
    if args.text_test:
        if args.text_test_play_audio or args.text_test_replay_robot:
            args.skip_replay = False
        else:
            args.skip_replay = True
        test_gesture_dict = root / "gesture_dict_test.json"
        ensure_text_test_gesture_dict(test_gesture_dict)
        args.gesture_dict = str(test_gesture_dict)
        text_test_stop_file = root / ".text_test_stop"
        text_test_stop_file.unlink(missing_ok=True)
        if not args.text_test_replay_robot:
            args.robot_port = None
    alignment_json = resolve_path(args.alignment_json, root)
    intent_anchor_input_json = resolve_path(args.intent_anchor_input_json, root)
    intent_anchor_slots_json = resolve_path(args.intent_anchor_slots_json, root)
    gesture_plan_lines = resolve_path(args.gesture_plan_lines, root)
    gesture_dict = resolve_gesture_dict_path(args.gesture_dict)
    args.gesture_dict = str(gesture_dict)
    chat_log_path = resolve_chat_log_path(args, root)
    if args.stage != "llm" and chat_log_path and not args.experiment_json:
        reset_chat_log(chat_log_path)

    llama_omni_python = resolve_llama_python_path(args.llama_omni_python)
    args.llama_omni_python = str(llama_omni_python)

    if args.experiment_json:
        args.model_path = str(resolve_model_path(args.model_path))
        args.skip_replay = True
        args.no_play = True
        llama_env = build_llama_env(llama_omni_python)
        current_python = Path(sys.executable).resolve()
        target_python = llama_omni_python.resolve()
        if args.stage == "llm":
            run_experiment_pipeline(args, root, llama_env)
            return
        if current_python != target_python:
            child_args = strip_stage_args(sys.argv[1:])
            child_cmd = [
                str(llama_omni_python),
                str(Path(__file__).resolve()),
                "--stage", "llm",
                *child_args,
            ]
            run_cmd(child_cmd, cwd=REPO, env=llama_env)
            return
        run_experiment_pipeline(args, root, llama_env)
        return

    run_omni = args.run_omni or args.mic or args.audio_file or args.text_test
    if run_omni and not args.skip_infer:
        args.model_path = str(resolve_model_path(args.model_path))
    max_turns = compute_max_turns(args)
    looping = max_turns is None or max_turns > 1
    llama_env = build_llama_env(llama_omni_python)

    replay_cmd_base = [
        str(REPO / "scripts/replay_gestures_with_audio.py"),
        "--gesture-plan-lines", str(gesture_plan_lines),
        "--alignment-json", str(alignment_json),
        "--slots-json", str(intent_anchor_slots_json),
        "--gesture-dict", str(gesture_dict),
    ]
    if args.audio_path:
        replay_cmd_base.extend(["--audio-path", str(resolve_path(args.audio_path, root))])
    if args.no_audio:
        replay_cmd_base.append("--no-audio")
    if args.dry_run:
        replay_cmd_base.append("--dry-run")
    replay_cmd = list(replay_cmd_base)
    replay_cmd_audio = list(replay_cmd_base)
    if args.robot_port:
        replay_cmd.extend(["--robot-port", args.robot_port])
    if args.robot_id:
        replay_cmd.extend(["--robot-id", args.robot_id])
    if args.use_degrees:
        replay_cmd.append("--use-degrees")
    if args.robot_port and not args.no_hold and not args.dry_run and not looping:
        replay_cmd.append("--hold")

    if args.stage == "llm":
        run_pipeline_stage(
            args,
            root,
            alignment_json,
            intent_anchor_input_json,
            intent_anchor_slots_json,
            gesture_plan_lines,
            gesture_dict,
            llama_omni_python,
            llama_env,
            run_omni,
        )
        return

    current_python = Path(sys.executable).resolve()
    target_python = llama_omni_python.resolve()
    turn = 0
    replay_watch_proc = None
    use_watch_replay = looping and args.robot_port and not args.skip_replay and not args.dry_run
    turn_file = root / "replay_turn.txt"
    if use_watch_replay:
        try:
            turn_file.unlink()
        except FileNotFoundError:
            pass
        replay_watch_cmd = list(replay_cmd_base)
        replay_watch_cmd.extend(["--watch", "--turn-file", str(turn_file)])
        if max_turns is not None:
            replay_watch_cmd.extend(["--watch-turns", str(max_turns)])
        if args.robot_port:
            replay_watch_cmd.extend(["--robot-port", args.robot_port])
        if args.robot_id:
            replay_watch_cmd.extend(["--robot-id", args.robot_id])
        if args.use_degrees:
            replay_watch_cmd.append("--use-degrees")
        if args.replay_via_uv:
            if not shutil.which("uv"):
                raise FileNotFoundError("uv not found. Install uv or run without --replay-via-uv.")
            uv_project = resolve_uv_project_path(args.uv_project)
            replay_watch_proc = subprocess.Popen(
                ["uv", "run", "python", *replay_watch_cmd],
                cwd=str(uv_project),
            )
        else:
            replay_watch_proc = subprocess.Popen([sys.executable, *replay_watch_cmd])
    try:
        while True:
            turn += 1
            if current_python != target_python:
                child_args = strip_stage_args(sys.argv[1:])
                child_cmd = [
                    str(llama_omni_python),
                    str(Path(__file__).resolve()),
                    "--stage", "llm",
                    *child_args,
                ]
                run_cmd(child_cmd, cwd=REPO, env=llama_env)
                if text_test_stop_file and text_test_stop_file.exists():
                    break
            else:
                keep_going = run_pipeline_stage(
                    args,
                    root,
                    alignment_json,
                    intent_anchor_input_json,
                    intent_anchor_slots_json,
                    gesture_plan_lines,
                    gesture_dict,
                    llama_omni_python,
                    llama_env,
                    run_omni,
                )
                if not keep_going:
                    break

            if use_watch_replay:
                if not args.skip_replay:
                    turn_file.write_text(f"{turn}\n", encoding="utf-8")
                if max_turns is not None and turn >= max_turns:
                    break
                continue

            if not args.skip_replay:
                gesture_plan_empty = not gesture_plan_lines.exists() or not gesture_plan_lines.read_text(encoding="utf-8").strip()
                if gesture_plan_empty:
                    if args.dry_run:
                        print("[warn] Gesture-Plan output is empty; dry-run skips replay.")
                        if max_turns is not None and turn >= max_turns:
                            break
                        continue
                    print("[warn] Gesture-Plan output is empty; replaying audio only.")
                    if args.replay_via_uv:
                        if not shutil.which("uv"):
                            raise FileNotFoundError("uv not found. Install uv or run without --replay-via-uv.")
                        uv_project = resolve_uv_project_path(args.uv_project)
                        run_cmd(["uv", "run", "python", *replay_cmd_audio], cwd=uv_project)
                    else:
                        run_cmd([sys.executable, *replay_cmd_audio])
                    if max_turns is not None and turn >= max_turns:
                        break
                    continue
                if args.replay_via_uv:
                    if not shutil.which("uv"):
                        raise FileNotFoundError("uv not found. Install uv or run without --replay-via-uv.")
                    uv_project = resolve_uv_project_path(args.uv_project)
                    run_cmd(["uv", "run", "python", *replay_cmd], cwd=uv_project)
                else:
                    run_cmd([sys.executable, *replay_cmd])

            if max_turns is not None and turn >= max_turns:
                break
    except KeyboardInterrupt:
        print("\n[stop] conversation loop interrupted.")
    finally:
        if replay_watch_proc is not None:
            try:
                replay_watch_proc.send_signal(signal.SIGINT)
                replay_watch_proc.wait(timeout=5)
            except Exception:
                replay_watch_proc.terminate()
                replay_watch_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
