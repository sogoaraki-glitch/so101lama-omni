# 3 Workspace の構成ファイル概要

この文書は、同一 PC 上で協調する 3 つの workspace の「構成ファイル」を 1 つにまとめた棚卸しです。

配置判断をいったん保留し、挙動だけで一次分類した版は `docs/behavior_first_placement_audit.md` を参照してください。

- `so101lama = /home/araki/so101lama-omni`
- `lerobot = /home/araki/lerobot`
- `so101gestures = /home/araki/so101_gestures`

## 対象範囲

この一覧では、主に次を「構成ファイル」として扱います。

- `pyproject.toml`, `*.yml`, `*.yaml`, `*.json`, `*.jsonl`, `*.txt`, `*.lock`, `*.cfg`, `*.conf`, `*.ini`, `.env.example`, `.gitignore`
- 実行フロー、環境、実験条件、workspace 役割分担、CLI 導線を規定するファイル
- 反復的に大量生成される実験 JSON は family 単位でまとめる

除外したもの:

- `__pycache__/`, `*.pyc`, `*.pyo`
- 音声ファイル、モデル重み、`npz` 軌道本体、`parquet` 本体などのデータ/バイナリ

## 件数サマリ

- `so101lama-omni`: 897 件
  - `(root)`: 6
  - `envs/`: 5
  - `runs/`: 253
  - `omni_speech/`: 324
  - `fairseq/`: 308
  - `vocoder/`: 1
- `lerobot`: 32 件
  - `(root)`: 14
  - `.github/`: 11
  - `docs/`: 1
  - `src/`: 6
- `so101_gestures`: 13 件
  - `docs/`: 1
  - `gesture_dict/`: 3
  - `raw_datasets/`: 9

## 1. so101lama-omni

### 1-1. 役割

`so101lama-omni` は統合ハブです。推論、音声処理、gesture planning、replay 統合、sample/experiment 管理、same-PC 再構築用の env snapshot と文書を持ちます。

運用上の中心は次です。

- main entrypoint: `scripts/run_llm_ts_replay.py`
- default runtime workspace: `runs/demo/`
- fixed sample: `runs/sample/default_turn/`
- canonical experiment bundle: `runs/experiments/intent_compare_v1/`
- legacy compatibility tree: `omni_speech/infer/examples/`

### 1-2. root 直下の主要構成ファイル

- `.env.example`
  - same-PC / different-user 向けの環境変数ひな型
  - `LLAMA_OMNI_ROOT`, `LLAMA_OMNI_PYTHON`, `LEROBOT_ROOT`, `SO101_GESTURES_ROOT`, `MODEL_PATH`, `VOCODER_CKPT`, `VOCODER_CFG` を提示
  - 現行コードは `.env` 自動読込をしないため、資料用途が主
- `.gitignore`
  - `runs/demo/**` や cache 類を ignore する公開用ルール
  - `runs/demo/README.md` と `.gitkeep` は残す前提
- `pyproject.toml`
  - `llama-omni` パッケージ定義
  - 推論側の Python 依存と optional dependency を持つ
  - `fairseq`, `models`, `logs` などを package discovery から除外
- `cog.yaml`
  - Cog/Replicate 系の build recipe
  - GPU 前提、Python 3.10、主要 pip package、`fairseq` と `flash-attn` 導入手順を記述
- `so101_commands.json`
  - calibrate / teleoperate / record / replay / canonical extract / gesture dict 更新 / LLaMA-Omni 推論をつなぐ運用目次
  - `/dev/serial/by-id/...` や `so101_gestures/raw_datasets/...` など same-PC 前提の絶対/相対実例を含む
- `uv.lock`
  - root 側 `uv` 依存解決の lock

### 1-3. 役割説明の補助文書

次は config file そのものではないが、構成理解に必須の文書です。

- `README.md`
  - 3 層構成と sibling layout の前提
- `README_gesture_system.md`
  - omni -> intent anchor -> gesture plan -> replay の流れ
- `docs/run_llm_ts_replay.md`
  - `scripts/run_llm_ts_replay.py` の通常実行手順
- `docs/setup_same_pc.md`
  - same-PC / different-user 前提の再構築方針
- `docs/workspace_layout.md`
  - `runs/demo`, `runs/sample`, `runs/experiments`, sibling `lerobot`, sibling `so101_gestures` の役割分担
- `docs/robot_dev_pipeline.md`
  - record -> extract canonical -> gesture dict 更新 -> replay までの全体導線
- `docs/experiments.md`
  - canonical experiment bundle と legacy copy の区別
- `robot_dev/README.md`
  - 統合ハブとしての位置づけ
- `robot_dev/so101_gestures_layout.md`
  - `so101_gestures` sibling workspace の期待構成
- `robot_dev/lerobot_layout.md`
  - `lerobot` sibling workspace の期待構成
- `runs/README.md`
  - `runs/demo`, `runs/sample/default_turn`, `runs/experiments/intent_compare_v1` の責務
- `envs/README.md`
  - env snapshot の意味と canonical/fallback の違い

### 1-4. `envs/` 配下

- `envs/environment.llama-omni.full.yml`
  - 推論/plan 側の主要 conda snapshot
- `envs/requirements.llama-omni.txt`
  - `llama-omni` 側の pip 補助資料
- `envs/conda-list.llama-omni.txt`
  - ローカル env のより生の package 一覧
- `envs/environment.lerobot.base.yml`
  - `lerobot` 用 fallback snapshot
  - canonical setup ではなく same-PC 再現資料
- `envs/requirements.lerobot.txt`
  - `lerobot` 側の fallback package snapshot

### 1-5. `runs/` 配下

#### `runs/demo/`

- `runs/demo/README.md`
  - 通常実行用の既定 workspace であり、git では空に近い状態を保つことを明記
- `runs/demo/.gitkeep`
  - 空 workspace を public tree に残すための印

#### `runs/sample/default_turn/`

固定 sample / smoke test 用の最小 bundle です。主要構成ファイルは次です。

- `answer.json`
  - 生成テキスト回答
- `answer.unit`
  - unit token 出力
- `answer.unit_durations.json`
  - unit 長さ情報
- `answer_alignment.json`
  - 発話と時刻の alignment
- `intent_anchor_input.json`
  - intent anchor 入力
- `intent_anchor_slots.json`
  - slot 推定出力
- `gesture_plan_lines.tsv`
  - line-based gesture plan
- `gesture_plan_lines.schedule.json`
  - replay 用 schedule 化結果
- `question.json`
  - 質問文
- `question_wav/input.wav`
  - sample 音声

補助的に残している実行資産:

- `question.auto.json`
- `answer_speech.json`
- `answer_line_audio.json`
- `conversation_log.jsonl`
- `answer_wav/`
- `answer_line_wav/`

#### `runs/experiments/intent_compare_v1/`

これは論文評価用の canonical experiment bundle です。構成は次に分かれます。

- top-level control files
  - `README.md`
    - canonical bundle であることを宣言
  - `ab_play_order.txt`
    - A/B 再生順
  - `gesture_script.json`
    - 実験で使うジェスチャ script 定義
  - `experiment_intent_compare.json`
    - 実験全体の manifest
- `conditions/`
  - `FromRemote.txt`
    - 収集条件/由来メモ
  - `intent_compare_correct.txt`
    - correct 条件のテキスト定義
  - `intent_compare_random.txt`
    - random 条件のテキスト定義
  - `README.md`
    - 条件ファイルの位置づけ
- `timing_trials/`
  - 34 file
  - `trial_order.txt`
    - 試行順
  - `trials.jsonl`
    - trial manifest
  - `intent_compare_v1_detail_notes.txt`
    - 補足メモ
  - `word_timing_compare_ctc_vs_simple.json`
    - alignment 比較資料
  - `intent_anchor_slots_C2_*_offset_*.json`
    - C2 条件に対する timing offset sweep
    - `offset_0`, `offset_m500`, `offset_m1000`, `offset_p500`, `offset_p1000` などの変種を持つ
- `U_intent_correct/`
  - 181 file
  - 1 条件分の complete run artifact bundle
  - 主な family:
    - `answer.json`, `answer.unit`, `answer.unit_durations.json`, `answer_alignment.json`, `answer_speech.json`
    - `answer_line_audio_0.json` から `answer_line_audio_15.json`
    - `gesture_plan_lines_C1_0.tsv` から `gesture_plan_lines_C1_15.tsv`
    - `gesture_plan_lines_C2_0.tsv` から `gesture_plan_lines_C2_15.tsv`
    - `gesture_plan_lines_C2_0.schedule.json` から `gesture_plan_lines_C2_15.schedule.json`
    - `intent_anchor_input_0.json` から `intent_anchor_input_15.json`
    - `intent_anchor_slots_C0_0.json` から `intent_anchor_slots_C0_15.json`
    - `intent_anchor_slots_C1_0.json` から `intent_anchor_slots_C1_15.json`
    - `intent_anchor_slots_C2_0.json` から `intent_anchor_slots_C2_15.json`
    - `question.json`
    - `answer_wav/`, `answer_line_wav/`
- `U_intent_random/`
  - 181 file
  - file family 構成は `U_intent_correct/` と同型

### 1-6. `omni_speech/infer/examples/`

この tree は legacy compatibility 用です。通常出力先ではありません。

root 直下の代表構成ファイル:

- `answer.json`
- `answer.unit`
- `answer.unit_durations.json`
- `answer_alignment.json`
- `answer_line_audio.json`
- `answer_speech.json`
- `conversation_log.jsonl`
- `experiment_intent_compare.json`
- `experiment_main_v1.json`
- `gesture_dict_test.json`
- `gesture_plan_lines.schedule.json`
- `gesture_plan_lines.tsv`
- `intent_anchor_input.json`
- `intent_anchor_slots.json`
- `question.auto.json`
- `question.json`

補助 subdir:

- `answer_json_debug/`
  - 5 file, JSON debug dump
- `middle_llm_debug/`
  - 4 file, 中間 LLM 出力 debug
- `answer_wav/`
  - 24 file, legacy 音声出力群
- `answer_line_wav/`
  - 138 file, 行ごとの legacy 音声出力群
- `question_wav/`
  - 85 file, legacy 入力音声群
- `experiments/`
  - 507 file
  - `intent_compare_v1/`: 400 file, canonical `runs/experiments/intent_compare_v1/` の legacy copy
  - `main_exp_v1_en/`: 107 file, upstream 由来の固定 experiment asset

### 1-7. `fairseq/`

`fairseq/` は upstream vendor です。SO-101 固有設定というより、音声系依存を repo 内に保持した subtree です。構成ファイルは 308 件あります。

主要 family:

- `fairseq/pyproject.toml`
  - package metadata
- `fairseq/setup.cfg`
  - build/lint/test 系設定
- `fairseq/setup.py`
  - setuptools entry
- `fairseq/MANIFEST.in`
  - source package manifest
- `fairseq/.gitignore`
  - upstream ignore rule
- `fairseq/.pre-commit-config.yaml`
  - format/lint hook 定義
- `fairseq/.github/workflows/`
  - 3 file, upstream CI
- `fairseq/.github/stale.yml`
  - stale bot 設定
- `fairseq/docs/Makefile`
  - Sphinx build
- `fairseq/docs/docutils.conf`
  - doc build 設定
- `fairseq/fairseq/config/`
  - 14 file, hydra/config schema
- `fairseq/fairseq/modules/`
  - 2 config-like support file
- `fairseq/fairseq/version.txt`
  - version marker
- `fairseq/hydra_plugins/dependency_submitit_launcher/`
  - 1 plugin config
- `fairseq/tests/gpu/`
  - 1 GPU test config

examples 配下の大きい collection:

- `fairseq/examples/MMPT/`: 72 file
  - multimodal pretraining/task config 群
- `fairseq/examples/data2vec/`: 81 file
  - data2vec 系 config 群
- `fairseq/examples/hubert/`: 17 file
- `fairseq/examples/mr_hubert/`: 13 file
- `fairseq/examples/roberta/`: 17 file
- `fairseq/examples/wav2vec/`: 50 file
- `fairseq/examples/speech_to_speech/`: 6 file
- `fairseq/examples/speech_recognition/`: 6 file
- `fairseq/examples/emotion_conversion/`: 3 file
- そのほか小規模例:
  - `audio_nlp`: 1
  - `discriminative_reranking_nmt`: 1
  - `m2m_100`: 1
  - `mms`: 4
  - `multilingual`: 2
  - `quant_noise`: 1
  - `textless_nlp`: 1

### 1-8. `vocoder/`

- `vocoder/config.json`
  - vocoder の model/training/inference parameter
  - 冒頭に upstream training dataset 向け絶対パスが残る
  - runtime で重要なのは sampling rate, FFT, hop size, embedding 次元, upsample 形状など

## 2. lerobot

### 2-1. 役割

`lerobot` は robot control の canonical workspace です。`pyproject.toml + uv` が正本で、calibrate / teleoperate / record / replay 系 CLI を提供します。

### 2-2. root 直下

- `.dockerignore`
  - container build 除外
- `.gitattributes`
  - git 属性定義
- `.gitignore`
  - upstream ignore rule
- `.pre-commit-config.yaml`
  - format/lint pre-commit 設定
- `MANIFEST.in`
  - package manifest
- `Makefile`
  - 開発補助 command 集
- `docs-requirements.txt`
  - docs build 用 dependency
- `environment.lerobot.yml`
  - conda env snapshot
- `pyproject.toml`
  - canonical project definition
  - `src` layout, dependency, optional extras, CLI entrypoint を定義
  - 特に `lerobot-calibrate`, `lerobot-record`, `lerobot-replay`, `lerobot-teleoperate`, `lerobot-replay-key`, `lerobot-replay-gesture-dict` を持つ
- `requirements.in`
  - pip-compile の元入力
- `requirements-ubuntu.txt`
  - Ubuntu 向け pinned dependency
- `requirements-macos.txt`
  - macOS 向け pinned dependency
- `requirements.lerobot.txt`
  - 同一環境由来の snapshot 的 requirements
- `uv.lock`
  - canonical `uv` lock

### 2-3. `.github/`

- `.github/ISSUE_TEMPLATE/bug-report.yml`
  - issue template
- `.github/workflows/documentation-upload-pr.yml`
  - docs PR 更新
- `.github/workflows/documentation.yml`
  - docs build/deploy
- `.github/workflows/fast_tests.yml`
  - 軽量テスト
- `.github/workflows/full_tests.yml`
  - フルテスト
- `.github/workflows/nightly.yml`
  - nightly job
- `.github/workflows/quality.yml`
  - lint/quality check
- `.github/workflows/release.yml`
  - release automation
- `.github/workflows/security.yml`
  - security scan
- `.github/workflows/stale.yml`
  - stale issue/pr 管理
- `.github/workflows/unbound_deps_tests.yml`
  - dependency upper bound を緩めた検証

### 2-4. `docs/`

- `docs/source/_toctree.yml`
  -公式 documentation の目次定義
  - Installation, Datasets, Policies, Simulation, Robots, Teleoperators などの章構成を持つ

### 2-5. `src/`

- `src/lerobot/envs/metaworld_config.json`
  - MetaWorld task 名、task id、difficulty grouping の定義
- `src/lerobot.egg-info/SOURCES.txt`
  - packaging source 一覧
- `src/lerobot.egg-info/dependency_links.txt`
  - dependency link metadata
- `src/lerobot.egg-info/entry_points.txt`
  - installed CLI entrypoint metadata
- `src/lerobot.egg-info/requires.txt`
  - package requirement metadata
- `src/lerobot.egg-info/top_level.txt`
  - top-level package metadata

## 3. so101_gestures

### 3-1. 役割

`so101_gestures` は軌道開発資産の canonical workspace です。record で得た dataset、抽出した canonical trajectory、gesture dictionary を保持します。

### 3-2. `docs/`

- `docs/gesture_add_prompt.txt`
  - gesture 追加時に使う prompt / 作業補助テキスト

### 3-3. `gesture_dict/`

- `gesture_dict/gesture_dict_v1.json`
  - ジェスチャ辞書の中核
  - 各 gesture の intent, type, description, peak, duration, slot constraint, variant, canonical trajectory path, source dataset 情報を持つ
  - absolute path と relative path が混在する entry がある
- `gesture_dict/pre_gestures.txt`
  - gesture 候補の原案テキスト
- `gesture_dict/pre_gestures_by_name.txt`
  - gesture 名ベースの原案テキスト

### 3-4. `raw_datasets/`

3 dataset bundle があり、それぞれ `meta/` に 3 つの構成ファイルを持ちます。

#### `raw_datasets/so101-gestures-v1/meta/`

- `info.json`
  - dataset 全体情報
  - robot type, total episodes, fps, task count, feature schema など
- `stats.json`
  - dataset 統計
- `gesture_index.jsonl`
  - episode/task 単位の gesture index

#### `raw_datasets/so101-gestures-gesture-dict-test/meta/`

- `info.json`
- `stats.json`
- `gesture_index.jsonl`

役割:

- gesture dictionary 作成・検証用の dataset metadata

#### `raw_datasets/so101-gestures-gesture-dict-test-peak/meta/`

- `info.json`
- `stats.json`
- `gesture_index.jsonl`

役割:

- peak 付き canonical 抽出・辞書検証向け dataset metadata

### 3-5. 参考: config ではないが重要な sibling 資産

- `canonical_trajectories/*.npz`
  - gesture dictionary が参照する canonical trajectory 本体
- `scripts/extract_canonical.py`
  - raw dataset から canonical trajectory を抽出
- `scripts/auto_fill_gesture_index.py`
  - gesture index 補完
- `scripts/llm_synthesize_episode.py`
  - 補助的 episode 合成

## 4. 3 workspace 間の関係

### 4-1. 実行フロー

1. `lerobot` で calibrate / teleoperate / record を行う
2. dataset は `so101_gestures/raw_datasets/` に蓄積する
3. `so101_gestures/scripts/extract_canonical.py` で `canonical_trajectories/` を作る
4. `gesture_dict/gesture_dict_v1.json` で metadata を管理する
5. `so101lama-omni/scripts/run_llm_ts_replay.py` が推論・timing・plan・replay を束ねる
6. replay 実行時に robot を使う場合は `lerobot` import と依存が必要になる

### 4-2. 正本と互換 copy

- 正本:
  - runtime workspace: `so101lama-omni/runs/demo/`
  - sample: `so101lama-omni/runs/sample/default_turn/`
  - experiment bundle: `so101lama-omni/runs/experiments/intent_compare_v1/`
  - robot control: sibling `lerobot/`
  - trajectory assets: sibling `so101_gestures/`
- 互換 copy:
  - `so101lama-omni/omni_speech/infer/examples/`
  - `so101lama-omni/omni_speech/infer/examples/experiments/intent_compare_v1/`

### 4-3. 実務上の注意

- `so101_commands.json`
  - 3 workspace を横断する最短の運用目次
  - ただし port 名や path は same-PC 実環境依存
- `gesture_dict/gesture_dict_v1.json`
  - canonical trajectory path の解決に注意
  - absolute path を含む entry がある
- `vocoder/config.json`
  - upstream training path が残っているが、通常の replay/inference では主に model parameter 部分が効く
- `lerobot`
  - sibling repo があるだけでは import できないことがある
  - `pyproject.toml + uv` による実行環境が前提

## 5. 最短の読み方

時間がない場合は、次の順で読むと全体像を掴みやすいです。

1. `so101lama-omni/README.md`
2. `so101lama-omni/docs/workspace_layout.md`
3. `so101lama-omni/docs/run_llm_ts_replay.md`
4. `so101lama-omni/so101_commands.json`
5. `lerobot/pyproject.toml`
6. `so101_gestures/gesture_dict/gesture_dict_v1.json`
