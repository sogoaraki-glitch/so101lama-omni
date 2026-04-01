# ジェスチャ選択・再生パイプライン概要

この文書は `so101lama-omni` 内の推論 / planning / replay 層を説明します。
ロボット制御の canonical 実装は sibling `../lerobot/`、軌道資産の canonical workspace は sibling `../so101_gestures/` です。
同じPC上では、コードは repo-local fallback も見ますが、公開構成としては sibling layout を前提にしています。

## 全体像
- 音声入力（マイク/既存WAV）を `omni_speech/infer/omni_all_in_one.py` で処理し、`question.json` / `answer.json` / `answer.unit` / `answer.unit_durations.json` / `answer_alignment.json` を生成。
- Intent-Anchor（Timing Planner）で `answer_alignment.json` などからスロット（ジェスチャタイミング）を作成。
- Gesture-Plan（Gesture Selector）でスロットとジェスチャ辞書を突き合わせ、どのジェスチャを使うか決定。
- LLM-G（Gesture Generator/Player 想定）は、選ばれたジェスチャの軌跡をスロット時刻に合わせて再生・補間する層（本リポでは軌跡ファイルと速度・振幅スケールを渡す前提）。

## ワンコマンド実行
- `scripts/run_llm_ts_replay.py` で omni → Intent-Anchor（words-only）→ Gesture-Plan（lines）→ 再生までを一括実行。
- 詳細は `docs/run_llm_ts_replay.md` を参照。

## ディレクトリ
- ジェスチャ辞書の canonical location: `${SO101_GESTURES_ROOT:-../so101_gestures}/gesture_dict/gesture_dict_v1.json`
- 通常実行ワークスペース: `runs/demo/`
- 固定 sample: `runs/sample/default_turn/`
- 論文評価用 canonical experiment bundle: `runs/experiments/intent_compare_v1/`
- Intent-Anchor 入出力例: `runs/demo/intent_anchor_input.json`, `runs/demo/intent_anchor_slots.json`
- Gesture-Plan 出力例: `runs/demo/gesture_plan_lines.tsv`（lines版）/ `runs/demo/gesture_plan_output.json`（JSON版）
- legacy experiment copy: `omni_speech/infer/examples/experiments/`

## 音声抽出（LLama-Omni 本体）
例: 既存音声で推論して中間成果物を出す
```
python omni_speech/infer/omni_all_in_one.py \
  --audio-file /path/to/your.wav \
  --root runs/demo \
  --model-path "${LLAMA_OMNI_MODEL_PATH:-models/llama-omni/ICTNLP-Llama-3.1-8B-Omni}" \
  --output-language en \
  --no-play
```
- 生成物: `answer.json`, `answer.unit`, `answer.unit_durations.json`, `answer_alignment.json`, `answer_wav/` など。

## Intent-Anchor（Timing Planner）
- 役割: 発話に対するジェスチャスロット（onset/peak/offset, role 等）を決める。
- スクリプト:
  - `scripts/run_intent_anchor.py`（alignment JSON から slots を生成）
  - `scripts/run_intent_anchor_words_only.py`（text-only で quote を選び、単語アライメントに写像）
例:
```
python scripts/run_intent_anchor.py \
  --input-json runs/demo/intent_anchor_input.json \
  --output runs/demo/intent_anchor_slots.json \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --max-new-tokens 256 \
  --do-sample --temperature 0.7 --top-p 0.9   # サンプリングしたい場合
```
（`--do-sample` を付けなければグリーディ）
別例（words-only）:
```
python scripts/run_intent_anchor_words_only.py \
  --input-json runs/demo/intent_anchor_input.json \
  --alignment-json runs/demo/answer_alignment.json \
  --output runs/demo/intent_anchor_slots.json
```

## Intent-Anchor 出力: intent_anchor_slots.json
- 形式: `{"gesture_slots": [ ... ]}`
- `gesture_slots`: スロット配列（発話内で 1 つ以上）
  - `slot_id`: スロット識別子。`slot_1` のように連番で付与。
  - `span_start_index`: `intent_anchor_input.json` の `words` 配列における開始単語の 0-based index（含む）。
  - `span_end_idx`: `words` 配列における終了単語の 0-based index（含む）。
  - `anchor_text`: スロットを代表する引用/フレーズ。通常は `span_start_index` から `span_end_idx` までの単語列。
  - `anchor_start_ms`: `span_start_index` に対応する単語の開始時刻（ms、発話先頭起点）。
  - `anchor_end_ms`: `span_end_idx` に対応する単語の終了時刻（ms、発話先頭起点）。
  - `reason`: そのスロットを選んだ理由（LLM の説明文）。
- `scripts/run_intent_anchor_slots_only.py` を使う場合は `anchor_word_index` / `time_ms` 形式になるため、用途に応じて読み替える。

## Gesture-Plan（Gesture Selector）
- 役割: スロットに対しジェスチャ辞書から適切なジェスチャ/バリアント/スケールを選ぶ。
- スクリプト:
  - `scripts/run_gesture_plan.py`（JSON で assignments を返す）
  - `scripts/run_gesture_plan_lines.py`（TSV 行形式で返す）
例（グリーディ）:
```
python scripts/run_gesture_plan.py \
  --slots-json runs/demo/intent_anchor_slots.json \
  --intent-anchor-input-json runs/demo/intent_anchor_input.json \
  --gesture-dict "${SO101_GESTURES_ROOT:-../so101_gestures}/gesture_dict/gesture_dict_v1.json" \
  --output runs/demo/gesture_plan_output.json
```
例（lines 形式）:
```
python scripts/run_gesture_plan_lines.py \
  --slots-json runs/demo/intent_anchor_slots.json \
  --gesture-dict "${SO101_GESTURES_ROOT:-../so101_gestures}/gesture_dict/gesture_dict_v1.json" \
  --output runs/demo/gesture_plan_lines.tsv
```

## LLM-G / 再生レイヤ（想定）
- Gesture-Plan が返す `gesture_id`, `variant`, `duration_s`, `speed_scale`, `amplitude_scale` を受け取り、`gesture_dict` の `canonical` 軌跡を読み、スロット `peak_ms` にストロークピークを合わせるよう時間伸縮・振幅スケーリングして再生する役割。
- 本リポでは軌跡ファイル（例: `canonical_trajectories/HELP_OFFER_PALMUP_normal_v1.npz`）とスケール値を下流へ渡す想定。
- 実際の再生は `scripts/replay_gestures_with_audio.py` が `gesture_plan_lines.tsv` / `answer_alignment.json` / `intent_anchor_slots.json` を受けて同期再生する。

## その他メモ
- `answer.unit_durations.json` は unit ごとの推定長（フレーム数相当）のリスト。CodeHiFiGAN などの時間展開に使用。
- `answer_alignment.json` は単語・silence・prosody などの時間情報を含むメタ JSON。Intent-Anchor の入力構築に利用。

## 実装の詳細: answer.unit_durations.json
- 生成場所: `omni_speech/infer/omni_all_in_one.py` 内、ステップ3「unit -> wav」。
- 手順:
  1. `fairseq/examples/speech_to_speech/generate_waveform_from_code.py` を `--dur-prediction` 付きで実行。
  2. `--durations-file` に `answer.unit_durations.json` を渡し、CodeHiFiGAN の duration predictor が推定した各 unit のフレーム長を保存。
  3. 推論後、`load_unit_durations()` で読み込み、`build_alignment_metadata()` に渡すことで unit→時間の割り当てに利用。
- 安全策:
  - 事前に `clamp_unit_file()` で unit ID をコードブック範囲にクランプし、ボコーダ崩れを防止。
- ファイル構造:
  - 最上位は配列。`answer.unit` の各行（各発話）に対応して 1 要素ずつ並ぶ。
  - 各要素は整数配列で、`answer.unit` のトークン列と同じ長さ。`idx` 番目はその unit が占めるフレーム数（最低1）。
  - 値は CodeHiFiGAN の duration predictor 出力を整数化したもの（`exp(log_dur_pred)-1` を丸め、1 以上にクリップ）。
  - `answer.unit` と行数・トークン数がズレないように扱う（足りない場合は fallback で予測し直し）。

## 実装の詳細: answer_alignment.json
- 生成箇所: `build_alignment_metadata()` (`omni_speech/infer/omni_all_in_one.py`)。
- 入力:
  - `answer.json` (JSONL) のテキスト/CTC情報
  - `answer.unit` と（あれば）`answer.unit_durations.json`
  - 生成した WAV 群 (`answer_wav/*.wav`)
  - ボコーダ設定 (`vocoder/config.json`, `g_*.pt`)
- 主な処理:
  - unit→時間スパン: `unit_durations` があればそれを、無ければ duration predictor で推定し、各 unit に start/end ms を付与。
  - wav 長さ・サンプリングレートを読み、frame_ms を算出。
  - CTC 結果から `best_path` をセグメント化（`build_ctc_segments`）。
  - Prosody 抽出（`extract_prosody_features` via librosa）で F0/エネルギー系列と silence を検出（`detect_silences`）。
  - 単語スパン: テキストの単語列を unit 時間にマッピングし、`pre_pause_ms`/`post_pause_ms` などを `detect_adjacent_pause` で計算。
  - `utterances` 配列として、音声メタ・単語・silence・prosodyフレーム・フレーズ情報をまとめ、`answer_alignment.json` に保存。
  - 併せて Intent-Anchor 入力用の簡約 JSON (`intent_anchor_input.json`) も生成。
- ファイル構造（代表形: `{"version": "1.0", "utterances": [ ... ]}`）:
  - `version`: フォーマット版。
  - `utterances`: 各発話の配列。1要素につき:
    - `utterance_id` / `source_id`: 質問ID等の識別子。
    - `audio`: `path`, `sample_rate`, `duration_ms`。
    - `text`: `raw`, `normalized`, `language`。
    - `units`: `rate_hz`（推定の単位レートHz）、`ids`（unit列）、`spans`（各unitの `unit_idx`, `start_ms`, `end_ms`, `dur_frames`）。
    - `prosody_frames`: `frame_hop_ms`, `times_ms`, `f0_hz`, `energy_db`（librosaで解析、無音を含む）。
    - `silences`: `start_ms`, `end_ms`, `dur_ms`, `type`（short/longなど）。
    - `words`: 各単語について `index`, `text`, `start_ms`, `end_ms`, `unit_start_idx`, `unit_end_idx`, `char_start`, `char_end`,
      `prosody`（`mean_f0_hz`, `min_f0_hz`, `max_f0_hz`, `mean_energy_db`, `pre_pause_ms`, `post_pause_ms`, `speed_char_per_sec`）、
      `alignment`（`ctc_confidence`, `source_tokens`, `source_token_confidence`）、`labels`（`stress`, `intonation`, `role`）。
    - `phrases`: 句単位の情報（`index`, `text`, `start_ms`, `end_ms`, `word_indices`, `prosody`）。
    - `llm_meta`: プロンプトIDや `model_name`, `generation_params`。

## ジェスチャ辞書の構造
- canonical ルート: sibling `../so101_gestures/`
  - `gesture_dict/gesture_dict_v1.json` … ジェスチャ定義本体
  - `gesture_dict/pre_gestures_by_name.txt` … ジェスチャ案の記述（人間可読メモ）
  - `canonical_trajectories/` … 各ジェスチャの軌跡ファイル置き場（例: `HELP_OFFER_PALMUP_normal_v1.npz`）※軌跡ファイルは必要に応じて配置

### gesture_dict_v1.json の役割
- 各ジェスチャID (例: `HELP_OFFER_PALMUP`) ごとに:
  - `robot`: 対象ロボット（so101_follower）
  - `gesture_type`: 種別（emblem/iconic/deictic/beat 等）
  - `role_tags`: 意味タグ（マッチング優先度に利用）
  - `llm_description`: LLM向け説明文
  - `variants`: 軌跡ファイルパス (`canonical`)、収録メタ (`source`)、デフォルト時間/速度、スケーラブルか、振幅・速度スケール範囲
  - `slot_constraints`: preferred/compatible/incompatible roles、許容時間範囲
  - `notes`: 運用メモ
- Gesture-Plan は `preferred_roles`/`compatible_roles` とスロットの `role` を突き合わせ、スケール範囲内で `speed_scale`/`amplitude_scale` を決定する。

## 主要関数リファレンス（ファイル単位）
- `omni_speech/infer/omni_all_in_one.py`
  - `main()`: CLI入口。音声入力（mic/ファイル/question.json）を選択し、LLM推論→unit生成→WAV生成→アライメント→Intent-Anchor入力生成までを連鎖実行。
  - `record_wav()`, `write_question_file_for_audio()`: マイク録音または既存音声から question.json を準備。
  - `clamp_unit_file()`: unit ID を vocoder のコードブック範囲にクランプ。
  - `build_alignment_metadata()`: `answer.json`/`answer.unit`/WAV/`unit_durations` を用いて `answer_alignment.json` を構築。
  - `build_intent_anchor_input_from_alignment()`: アライメントから Intent-Anchor 用簡約 JSON を生成（onset/offset/words/silences 等）。
  - `extract_prosody_features()`, `detect_silences()`, `load_unit_durations()`: prosody抽出やdurations読み込みなどの補助。
- `scripts/run_intent_anchor.py`
  - `main()`: Intent-Anchor のランナー。`ensure_input_json()` で入力を用意し、`build_prompt()` でプロンプト生成、Transformers pipeline でスロット推定、JSON を抽出。
  - `ensure_input_json()`, `build_from_alignment()`, `simplify_alignment_like()`: `answer_alignment.json` から Intent-Anchor 入力を組み立てるユーティリティ。
  - `derive_pauses()`: words/silences から pre/post pause を補完。
- `scripts/run_intent_anchor_words_only.py`
  - `main()`: TEXT から quote を選び、単語アライメントに写像して `gesture_slots` を生成。
  - `ensure_input_json()`: `intent_anchor_input.json` が無ければ `answer_alignment.json` から自動生成。
- `scripts/run_gesture_plan.py`
  - `main()`: Gesture-Plan のランナー。`assemble_input()` で slots+text+gesture_dict をまとめ、`render_prompt()` でプロンプト生成、LLM 実行、`parse_response()` で assignments を抽出。
  - `assemble_input()`: `--input-json` か `--slots-json`/`--intent-anchor-input-json`/`--gesture-dict` から入力を構築。
  - `pick_text()`, `extract_slots()`, `build_generation_kwargs()`: テキスト抽出・スロット抽出・生成パラメータ設定の補助。
- `scripts/run_gesture_plan_lines.py`
  - `main()`: Gesture-Plan を行形式で出力するランナー。`slot_id\tgesture_id\tparams\twhy` をスロット数分だけ返す。
  - `extract_slots()`, `render_slots()`: Intent-Anchor 出力から slots を行形式に整形。
- `omni_speech/infer/prepare_intent_anchor_input.py`
  - `main()`: `answer_alignment.json` から Intent-Anchor に必要な最小項目だけを抽出し、コンパクトな入力 JSON を生成するユーティリティ。
- `scripts/run_llm_ts_replay.py`
  - `main()`: omni → Intent-Anchor（words-only）→ Gesture-Plan（lines）→ replay をまとめて実行するドライバ。
- sibling `../so101_gestures/canonical_trajectories/`
  - 関数は持たない軌跡データ群。`gesture_dict_v1.json` の `variants.*.canonical` から参照され、LLM-G（再生層）が読み取り、`speed_scale`/`amplitude_scale` を適用してスロット `peak_ms` に合わせる。

## 各スクリプトの役割（omni_all_in_one / run_intent_anchor / run_gesture_plan / extract / canonical）
- `omni_speech/infer/omni_all_in_one.py`
  - 音声入力→LLM→unit→WAV→アライメントまでを一括実行するドライバ。
  - マイク録音/既存音声/既存 question.json に対応。`answer.json`（テキスト）、`answer.unit`、`answer_wav/`、`answer.unit_durations.json`、`answer_alignment.json`、`intent_anchor_input.json` を生成。
  - 内部で `convert_jsonl_to_txt.py` → `fairseq/examples/speech_to_speech/generate_waveform_from_code.py`（dur-prediction付き）→ `build_alignment_metadata()` を呼ぶ。
- `scripts/run_intent_anchor.py`（Intent-Anchorタイミングプランナー）
  - `intent_anchor_input.json` または `answer_alignment.json` からスロット（onset/peak/offset/role）を生成するプロンプト実行器。
  - デフォルトはグリーディ。`--do-sample` で温度/トップPを有効化。
  - 出力: `intent_anchor_slots.json`（`gesture_slots` を含む）。
- `scripts/run_intent_anchor_words_only.py`（Intent-Anchor words-only）
  - TEXT から `<quote>\t<reason>` を選び、単語アライメントに写像してスロットを生成。
- `scripts/run_gesture_plan.py`（Gesture-Planジェスチャセレクタ）
  - スロット + テキスト + ジェスチャ辞書を束ね、LLMに選択を委ねるランナー。
  - 入力は `--input-json` で直接渡すか、`--slots-json` + `--intent-anchor-input-json` + `--gesture-dict` から組み立て。
  - デフォルトはグリーディ、`--do-sample` で温度/トップPを有効化。
  - 出力: `assignments`（ジェスチャID/variant/scale等）を含む JSON。
- `scripts/run_gesture_plan_lines.py`（Gesture-Plan lines）
  - `slot_id\tgesture_id\tparams\twhy` の行形式で出力する軽量版（再生スクリプト向け）。
- `omni_speech/infer/prepare_intent_anchor_input.py`（extract 系）
  - `answer_alignment.json` から Intent-Anchor が必要とする最小項目だけを抜き出し、コンパクトな `intent_anchor_input.json` を作るユーティリティ。
- `scripts/run_llm_ts_replay.py`（一括実行）
  - omni → Intent-Anchor（words-only）→ Gesture-Plan（lines）→ replay をワンコマンドで実行。
- `canonical_trajectories/`（軌跡ファイル群）
  - `gesture_dict_v1.json` の `variants.*.canonical` で参照される NPZ などの実軌跡データ置き場。
  - 再生レイヤ（LLM-G想定）がここを読み、`speed_scale`/`amplitude_scale` を適用し、スロット `peak_ms` に合わせて時間伸縮・振幅スケーリングして用いる。

## プレジェスチャ更新メモ
- 草案の置き場（別リポ）: `../so101_gestures/gesture_dict/pre_gestures_by_name.txt` / `pre_gestures.txt`。テレオペ収録や辞書化の前にここを見て、`dataset.single_task` や `episode_time_s` の推奨値に合わせる。
- 追加・整理したプリセット例:
  - Slot A/B: 外向きの小さな説明ビート（~2.0s）と 3 項列挙のダウンビート（~2.8s）。
  - Iconic: 川→山の wave+peak（自然物導入）、1920s 導入スイープ。
  - Sports: 左右2チーム提示（`ExplainTwoTeams_LeftRight`）、投げて走る（`ThrowAndRunArc`）、前進→戻される（`TaggedOut_GoBack`）、斜め上の勝利強調（`Outcome_Wins_UpwardSweep`）。
  - Listing accent: Armstrong/Ellington 二回ビート、Charleston など曲名列挙の小ビート。
  - ラッピング 3.x 系: 箱提示、平面なぞり、中央に置く、端を折り→揃え→空気を抜く仕上げジェスチャ。
- 各プレジェスチャに lerobot-record のテンプレコマンドを併記済み。収録後は軌跡を `canonical_trajectories/` に置き、`gesture_dict_v1.json` へ登録して Gesture-Plan から選べるようにする。
