# `run_llm_ts_replay.py`

`[Omni inference] -> [alignment] -> [intent anchors] -> [gesture plan] -> [replay]` を束ねる driver です。

`so101lama-omni` では、この driver は統合ハブ repo の main entrypoint ですが、システム全体は単一repoでは完結しません。
same-PC / different-user 前提の canonical layout は次です。

```text
/home/<user>
├── so101lama-omni
├── lerobot
└── so101_gestures
```

- `so101lama-omni`: inference / speech / planning / docs / runs
- `lerobot`: robot control (`pyproject.toml + uv`)
- `so101_gestures`: raw datasets / canonical trajectories / gesture dictionary

公開化では互換性を優先し、次を維持しています。

- `scripts/run_llm_ts_replay.py` の配置
- `REPO = Path(__file__).resolve().parents[1]` 前提
- `scripts/replay_gestures_with_audio.py` の相対呼び出し
- `omni_speech/`, `fairseq/`, `vocoder/` の repo root 配置
- `--gesture-dict` の repo root 基準解決

## 主要コマンド

```bash
cd <repo> && python scripts/run_llm_ts_replay.py --mic
cd <repo> && python scripts/run_llm_ts_replay.py --mic --turns 1 --dry-run
cd <repo> && python scripts/run_llm_ts_replay.py --audio-file /path/to/input.wav --turns 1
```

`--root` を省略した通常実行の既定ワークスペースは `<repo>/runs/demo` です。

- CLI で `--root` を明示した場合はその値を優先
- `intent_compare_v1` の固定実験資産の canonical location は `<repo>/runs/experiments/intent_compare_v1`
- `omni_speech/infer/examples/experiments/...` 側には backward compatibility 用の legacy copy を残します
- 既定の通常実行ワークスペースには固定実験資産を混ぜません

意味づけを分けると次のとおりです。

- `<repo>/runs/demo`
  - 通常の会話実行、dry-run、音声ファイル単発処理の既定 workspace
- `<repo>/runs/sample`
  - 公開用 sample / smoke test 用の静的資産
- `<repo>/runs/experiments`
  - 論文評価や固定比較用の canonical experiment bundle
- `<repo>/omni_speech/infer/examples`
  - upstream 由来の legacy examples と backward-compatible legacy assets の保存場所

したがって、この文書内で `omni_speech/infer/examples` が出てくる箇所は「既定出力先」ではなく「legacy source / compatibility path」の意味です。

通常実行で `runs/demo` に落ちる主要生成物:

- `answer.json`
- `answer.unit`
- `answer.unit_durations.json`
- `answer_alignment.json`
- `intent_anchor_input.json`
- `intent_anchor_slots.json`
- `gesture_plan_lines.tsv`
- `gesture_plan_lines.schedule.json`
- `answer_wav/`
- `question_wav/`
- `conversation_log.jsonl`

`runs/demo` は通常は空の tracked workspace として扱い、生成物は gitignore 対象です。
公開用の固定サンプルは `runs/sample/default_turn/` に置き、smoke test 時だけ `runs/demo/` に一時 staging します。

## Path Resolution

### `--root`

優先順位:

1. CLI 明示値
2. 既定 `<repo>/runs/demo`

既定 root 使用時は `runs/demo` を自動生成します。

### `--gesture-dict`

優先順位:

1. CLI 明示値
2. `SO101_GESTURE_DICT`
3. `<repo>/so101_gestures/gesture_dict/gesture_dict_v1.json`
4. `<repo>/../so101_gestures/gesture_dict/gesture_dict_v1.json`
5. 明示的エラー

注意:

- 既存互換のため `--root` 基準にはしていません
- repo root 基準のまま、sibling fallback を追加しています
- この hub repo では `../so101_gestures/gesture_dict/gesture_dict_v1.json` を通常系と見なします
- repo-local `so101_gestures/` 候補は backward compatibility のため残しています

### `--llama-omni-python`

優先順位:

1. CLI 明示値
2. `LLAMA_OMNI_PYTHON`
3. `<repo>/.venv/bin/python`
4. `<repo>/../miniconda3/envs/llama-omni/bin/python`
5. `<repo>/../venvs/llama-omni/bin/python`
6. `sys.executable`
7. 明示的エラー

### `--uv-project`

優先順位:

1. CLI 明示値
2. `LEROBOT_UV_PROJECT`
3. `<repo>/third_party/lerobot`
4. `<repo>/../lerobot`
5. 明示的エラー

この hub repo では canonical な same-PC 設定は sibling `../lerobot/` です。
`third_party/lerobot` は vendoring したい場合の fallback で、必須ではありません。

### `--model-path`

優先順位:

1. CLI 明示値
2. `LLAMA_OMNI_MODEL_PATH` / `MODEL_PATH`
3. `<repo>/Llama-3.1-8B-Omni/ICTNLP-Llama-3.1-8B-Omni`
4. `<repo>/models/llama-omni/ICTNLP-Llama-3.1-8B-Omni`
5. `<repo>/models/ICTNLP-Llama-3.1-8B-Omni`
6. `<repo>/../models/llama-omni/ICTNLP-Llama-3.1-8B-Omni`
7. `<repo>/../models/llama-omni`
8. 明示的エラー

## Canonical Trajectory Resolution

`gesture_dict` 内の `canonical` は旧構成の絶対パスと新構成の相対パスが混在しうるため、replay 側は次を順に試します。

1. JSON に書かれた絶対パス
2. `gesture_dict_path.parent.parent` 基準
3. `<repo>/so101_gestures/...`
4. `<repo>/../so101_gestures/...`

そのため、旧 `"/home/.../so101_gestures/canonical_trajectories/*.npz"` と、新 `canonical_trajectories/*.npz` の両方を解決できます。
same-PC 運用では sibling `../so101_gestures/` が通常系です。

## 追加ツール

- `tools/check_path_assumptions.py`
  - 絶対パスや resolver 候補の存在確認を一覧化
- `tools/export_sample_run.py`
  - 旧固定資産 `omni_speech/infer/examples` から `runs/sample/default_turn/` に公開用最小 sample を切り出し
- `tools/smoke_test_public_layout.py`
  - `runs/sample/default_turn/` を `runs/demo/` に staging し、既定 root 前提で互換コマンドを dry-run / skip ベース検証
  - smoke test 後は `runs/demo/` を空 workspace 状態へ戻す

## Smoke Test

```bash
python tools/export_sample_run.py
python tools/smoke_test_public_layout.py
```

この smoke test は mic 録音・モデル推論・vocoder を実行せず、CLI 互換性と path resolution を確認するものです。
