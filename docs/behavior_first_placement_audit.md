# Behavior First

この文書は、3 workspace にある主要ファイル群を、まずは「挙動」だけで読み直すための一次分類です。
ここでは、今どこに置かれているかより前に、「何を受け取り、何を返し、どの局面で使われるか」を先に記述します。
配置の妥当性や正本/派生/互換 copy の判断は、意図的にこの文書の外へ出しています。

対象 workspace:

- `so101lama-omni`
- `lerobot`
- `so101_gestures`

## 読み方

各エントリでは、次の観点だけを見ます。

- 主な入力は何か
- どの処理を担うか
- 主な出力は何か
- 全体フローのどこで効くか

つまり、この文書は「配置監査」ではなく、「振る舞いの説明書」です。

## RLT マーキング凡例

`run_llm_ts_replay.py` の支配下にあるものには、先頭に次のタグを付けます。

- `[RLT-DIRECT|entry]`
  - `run_llm_ts_replay.py` 自身の入口
- `[RLT-USE|import:<stage>]`
  - import され、内部関数として直接使われるもの
- `[RLT-USE|subprocess:<stage>]`
  - subprocess / watcher / `uv run` で直接起動されるもの
- `[RLT-WRITE|<stage>]`
  - `--root` 配下へ生成・更新される成果物
- `[RLT-READ|<mode>]`
  - 特定モードで読み込まれる固定入力・固定条件

`<stage>` の代表値:

- `input-prep`
- `infer`
- `vocode`
- `align`
- `anchor`
- `plan`
- `schedule`
- `replay`
- `chatlog`
- `experiment`

## 1. so101lama-omni

### 実行オーケストレーション周辺の主要コード

- **[RLT-DIRECT|entry]** `scripts/run_llm_ts_replay.py`
  - このファイルは、音声入力の受理からロボット replay 呼び出しまでを一列に束ねる全体制御器です。入力としてマイク音声や既存 wav、各種 CLI option、gesture dictionary、model path などを受け取り、中間成果物の生成場所も含めて全体の流れを決めます。出力としては `answer.json`、`answer_alignment.json`、`intent_anchor_slots.json`、`gesture_plan_lines.tsv` など一連の run artifact を生み、必要なら最後に replay を起動します。

- **[RLT-USE|subprocess:replay]** `scripts/replay_gestures_with_audio.py`
  - このファイルは、gesture plan と timing 情報を受け取って、ロボットに再生可能なスケジュールへ落とし込む replay 実装です。通常 turn では `--skip-replay` でないときに起動され、複数 turn 監視時には watcher として `subprocess.Popen(...)` または `uv run python ...` で常駐します。`--dry-run`、`--robot-port`、`--no-audio`、`--replay-via-uv` の有無で作用の仕方が変わり、実機送信、音声再生、schedule 検証のどれを行うかが切り替わります。

- **[RLT-USE|import:infer]** `omni_speech/infer/infer.py`
  - このファイルは、LLaMA-Omni 本体の推論処理を提供するモジュールで、`run_llm_ts_replay.py` から import されて直接呼ばれます。`--skip-infer` でない通常 run、`--mic`、`--audio-file`、`--text-test`、`--run-omni` の各経路で `eval_model(...)` を通じて作用し、入力 question file から `answer.json` を生成します。つまり orchestration から見ると、質問を回答へ変える核の推論段そのものです。

- **[RLT-USE|import:input-prep/align/chatlog]** `omni_speech/infer/omni_all_in_one.py`
  - このファイルは、`run_llm_ts_replay.py` から import される補助モジュールで、音声録音、質問 JSON 整形、文字起こし、alignment metadata 生成、chat log 操作などを提供します。`--mic` のときは録音、`--audio-file` のときは wav から question file 整形、継続 turn では無音 wav 生成、`--transcribe-user` のときは ASR、`--skip-vocode` でなければ alignment metadata 構築という形で段ごとに作用します。外部スクリプトとして起動されるより、オーケストレータ内部のユーティリティ層として繰り返し使われます。

- **[RLT-USE|subprocess:vocode]** `fairseq/examples/speech_to_speech/generate_waveform_from_code.py`
  - このファイルは、unit 列から wav を生成するために subprocess で直接起動される波形生成スクリプトです。`--skip-vocode` でない場合にだけ `answer.unit` と vocoder 設定を入力として実行され、`answer_wav/*.wav` と unit duration を返します。`run_llm_ts_replay.py` から見ると、回答テキストを音声へ戻す最終音響段の外部実行器です。

- `scripts/run_intent_anchor.py`
  - このファイルは、alignment と整形済み入力から gesture slot を推定する独立スクリプトです。入力は主に `intent_anchor_input.json` と `answer_alignment.json` で、出力は `intent_anchor_slots.json` になります。現行の `run_llm_ts_replay.py` はこれを外部スクリプトとして直接呼ばず、同系統の処理を内部ロジック側で行います。

- `scripts/run_intent_anchor_slots_only.py`
  - このファイルは、phrase 説明より slot 位置を重視した簡略 variant の slot 推定器です。入力は words と alignment を含む JSON で、出力はより単純な slot 記述になります。`run_llm_ts_replay.py` の通常経路では直接起動されませんが、slot-only 評価や比較用の独立入口として意味があります。

- `scripts/run_intent_anchor_words_only.py`
  - このファイルは、word-level alignment を使って slot を推定する words-only planner です。入力として text と word timing を受け取り、どの語や語句に gesture を対応づけるかを決めます。現行の `run_llm_ts_replay.py` は同名スクリプトを直接実行しませんが、既定フローの考え方自体はこの words-only 系の挙動に近いです。

- `scripts/run_intent_anchor_words_only_with_prosody.py`
  - このファイルは、words-only の流れに prosody を足して timing 判断を音声寄りにした variant です。入力は語列、alignment、prosody 由来の特徴量で、出力は slot 群になります。通常の `run_llm_ts_replay.py` 実行では直接呼ばれませんが、音声的強勢を入れた slot 評価の比較軸として読めます。

- `scripts/run_gesture_plan.py`
  - このファイルは、slot 情報と gesture metadata を突き合わせて assignment を作る JSON ベースの selector です。入力は `intent_anchor_slots.json` と gesture dictionary で、出力は選択済み gesture assignment の構造化結果です。現行の `run_llm_ts_replay.py` はこれを外部スクリプトとして直接呼ばず、近い処理を内部関数で済ませています。

- `scripts/run_gesture_plan_lines.py`
  - このファイルは、gesture assignment を replay 向けの line-based 形式へ変換する独立 planner です。入力は slot 情報と gesture dictionary で、出力は `gesture_plan_lines.tsv` になります。`run_llm_ts_replay.py` の通常経路では直接実行されませんが、生成される成果物の形式を理解するうえでは重要です。

- `scripts/replay_intent_compare_ab.py`
  - このファイルは、A/B 比較実験を再生側から補助する実験用ドライバです。入力として play order、gesture script、実験 bundle の各条件を読み、比較再生の進行を整えます。`run_llm_ts_replay.py` の通常 run には直接入らず、実験提示や比較再生の文脈で使われます。

### 推論・音声処理の project 定義

- `pyproject.toml`
  - このファイルは `llama-omni` 側 Python project の依存関係と build 条件を定義します。どの package が必要か、どのディレクトリを wheel 化の対象から外すか、どの Python version を前提にするかといった project の輪郭を与えます。実行時に直接呼ばれるものではありませんが、環境を再構成する際の挙動を強く支配します。

- `cog.yaml`
  - このファイルは Cog/Replicate 系の build recipe で、GPU 利用、apt package、pip package、追加 install 手順を 1 枚にまとめます。入力は repo 自体とビルド環境で、出力としては再現可能なコンテナ build の手順列を提供します。ローカル実行の主導権は持ちませんが、外部 deploy 用の再現経路を定義するファイルです。

- `uv.lock`
  - このファイルは root 側の依存解決結果を lock したものです。入力は `pyproject.toml` と解決時点の package index で、出力として固定化された package version の集合を持ちます。ビルドやセットアップ時のブレを減らす役割を持ち、コードの挙動そのものより環境の挙動を安定化します。

### 実行環境ヒント

- `.env.example`
  - このファイルは、shell に export する前提の環境変数サンプルをまとめたものです。`LLAMA_OMNI_PYTHON`、`MODEL_PATH`、`LEROBOT_ROOT`、`SO101_GESTURES_ROOT` など、実行時に外から差し込む値の候補を提示します。コードが自動読込するわけではなく、人が環境を整えるときの参照表として振る舞います。

- `envs/environment.llama-omni.full.yml`
  - このファイルは、推論と planning 側で使う conda 環境の snapshot です。入力はローカル環境の package 状態で、出力は `conda env create` や比較検証に使える package 構成の記録になります。コードロジックには触れませんが、どの Python/ライブラリ組み合わせで動いていたかを再生するための資料です。

- `envs/requirements.llama-omni.txt`
  - このファイルは、pip レイヤで見た `llama-omni` 環境の package 群を列挙します。入力は既存環境の `pip freeze` 相当の状態で、出力は再インストールや差分比較に使える text snapshot です。conda export だけでは再現しにくい pip 依存の確認に向いています。

- `envs/conda-list.llama-omni.txt`
  - このファイルは、conda 側から見た package 一覧のより生の記録です。入力はローカル env の conda package 状態で、出力は channel や build string を含む package table になります。環境差分を細かく追いたいときに使われ、動作不一致の原因調査にも効きます。

- `envs/environment.lerobot.base.yml`
  - このファイルは、robot control 側を同じ PC で再現するための補助的な conda snapshot です。入力は `lerobot` 側で観測された環境で、出力は same-PC fallback として利用できる package 構成です。実行の本体ではなく、`lerobot` が見つからない・依存が足りない場面で再現の手掛かりになります。

- `envs/requirements.lerobot.txt`
  - このファイルは、robot control 側 package 群の pip 観点の一覧です。入力は既存の `lerobot` 側 Python 環境で、出力は text ベースの dependency snapshot になります。厳密 lock というより、何が入っていたかを後から確認する調査資料としての意味が強いです。

### 運用目次

- `so101_commands.json`
  - このファイルは、3 workspace を横断して使う command 群を 1 箇所に集めた運用 index です。入力として人間が参照し、そこから calibrate、record、replay、canonical 抽出、inference などの作業へ飛びます。コードから import される設定というより、オペレーション手順を圧縮したショートカット集として振る舞います。

### 通常実行 workspace を示す最小マーカー

- `runs/demo/README.md`
  - このファイルは、通常実行時に `runs/demo` がどう使われるかを説明する短い運用文書です。入力は人間の読み取りで、出力は workspace の使い方に関する共通理解になります。生成物を追跡するファイルではなく、空の実行領域の意味づけを与えるために存在します。

- `runs/demo/.gitkeep`
  - このファイルは、空のディレクトリを tree 上に残すためだけのマーカーです。内容自体に意味はありませんが、`runs/demo` が意図的に存在することを git 管理上で表現します。実行時に読まれることはなく、workspace を可視化するための最小ファイルです。

### 固定 sample bundle

以下のタグ付きエントリは、通常は `--root` 配下に生成・更新される run artifact であり、ここではその exported sample 版を説明しています。

- `runs/sample/default_turn/question.json`
  - このファイルは、sample run の入力テキストを保持します。音声入力がなくても、どんな問いに対する bundle なのかを人間とツールが読み取れるようにします。後続の `answer.json` や alignment 系ファイルを理解する起点になる入力側 artifact です。

- `runs/sample/default_turn/question_wav/input.wav`
  - このファイルは、sample run の入力音声そのものです。`question.json` の文字情報だけでは分からない音響条件を固定し、smoke test や再確認時に同じ入力を再利用できるようにします。音声推論フローを再現するときの実データ入力です。

- **[RLT-WRITE|infer]** `runs/sample/default_turn/answer.json`
  - このファイルは、sample 入力に対するテキスト回答を保持します。通常 run では `--skip-infer` でないときに `infer.py` の結果として `--root/answer.json` へ書かれ、マイク入力でも既存 wav でも同じ出力先へ落ちます。後段の音声生成や gesture timing は、この回答内容を前提に展開されます。

- **[RLT-WRITE|vocode]** `runs/sample/default_turn/answer.unit`
  - このファイルは、speech 側出力としての unit token 列を保持します。通常 run では `--skip-vocode` でない場合に `answer_speech.json` から変換され、さらに waveform 生成 subprocess の入力として使われます。人間にとっては読みにくいですが、音声生成の再現には重要です。

- **[RLT-WRITE|vocode]** `runs/sample/default_turn/answer.unit_durations.json`
  - このファイルは、各 unit がどれくらいの長さで再生されるかを持ちます。通常 run では waveform 生成 subprocess 実行時に duration 出力先として渡され、`--skip-vocode` では生成されません。音声出力と alignment を整合させるための補助的中間成果物です。

- **[RLT-WRITE|align]** `runs/sample/default_turn/answer_alignment.json`
  - このファイルは、回答中の語や区間と時間情報を対応づけた alignment です。通常 run では `--skip-vocode` でなく、wav が生成された後に `omni.build_alignment_metadata(...)` を通じて構築されます。後段の intent anchor はこの timing を前提に、gesture をどこへ置くかを決めます。

- **[RLT-WRITE|anchor]** `runs/sample/default_turn/intent_anchor_input.json`
  - このファイルは、intent anchor ステップへ渡すために発話情報を整形した入力 JSON です。通常 run では alignment ができた後に `omni.build_intent_anchor_input_from_alignment(...)` で生成され、`--skip-vocode` の場合は通常ここまで届きません。`answer.json` と `answer_alignment.json` の間にある整形レイヤとして機能します。

- **[RLT-WRITE|anchor/plan]** `runs/sample/default_turn/intent_anchor_slots.json`
  - このファイルは、gesture を入れるべき slot の推定結果です。通常 run では `run_pipeline_stage()` の中で `intent_anchor_input.json` と gesture dictionary を材料に内部ロジックで生成され、入力読み込みに失敗した場合は空 JSON が書かれます。次段の gesture selector 相当の内部処理と replay schedule 化がこの結果を前提に進みます。

- **[RLT-WRITE|plan]** `runs/sample/default_turn/gesture_plan_lines.tsv`
  - このファイルは、選択された gesture を replay しやすい行形式で列挙した plan です。通常 run では `intent_anchor_slots.json` 生成直後に内部関数 `build_gesture_plan_lines_from_planned_slots(...)` で書き出されます。`--skip-replay` でもこのファイル自体は生成されうるため、replay 以前の planning 成果物として独立に観察できます。

- **[RLT-WRITE|schedule]** `runs/sample/default_turn/gesture_plan_lines.schedule.json`
  - このファイルは、line-based plan をさらに replay 実行向け schedule に落とした結果です。通常 run では `gesture_plan_lines.tsv` と `intent_anchor_slots.json` ができた後に `write_final_schedule_json(...)` で書かれ、`--dry-run` でも確認対象になります。どの trajectory を何秒時点でどうスケールして使うかが、機械側に近い粒度で表現されます。

- **[RLT-WRITE|input-prep]** `runs/sample/default_turn/question.auto.json`
  - このファイルは、質問入力を実行系が扱いやすい形式へ自動整形した結果です。通常 run では `--mic`、`--audio-file`、継続 turn の無音入力などで `omni.write_question_file_for_audio(...)` が呼ばれた場合に生成され、既存の `question.json` をそのまま使う経路では不要です。手入力した質問と実行時内部表現の中間にある補助 artifact です。

- **[RLT-WRITE|vocode]** `runs/sample/default_turn/answer_speech.json`
  - このファイルは、回答音声の生成や区間構造に関する補助情報を持ちます。通常 run では `--skip-vocode` でない場合に `answer.json` から生成され、その後 `answer.unit` を作る入力として使われます。テキスト回答そのものではなく、speech rendering 側が扱う構造化データとして機能します。

- **[RLT-WRITE|align/chatlog]** `runs/sample/default_turn/answer_line_audio.json`
  - このファイルは、回答を行単位に分けた音声との対応関係を記録します。通常 run では回答音声と行情報がそろった後に line result を整理する経路で生成され、複数行出力や line split がある場合に特に意味を持ちます。単一 wav では扱いにくい複数区間の音声出力を整理するメタデータです。

- **[RLT-WRITE|chatlog]** `runs/sample/default_turn/conversation_log.jsonl`
  - このファイルは、1 run の会話イベントや処理経過を時系列で並べたログです。通常 run では chat log path が有効で、回答テキストまたは user 音声情報があるときに `append_chat_log(...)` によって追記されます。逐次追記しやすい JSONL 形式なので、複数イベントを後から再構成しやすくなっています。

- **[RLT-WRITE|vocode]** `runs/sample/default_turn/answer_wav/`
  - このディレクトリは、unit から生成された回答 wav 群の出力先です。通常 run では `--skip-vocode` でない場合に waveform 生成 subprocess の `--results-path` として使われ、既存 wav より新しくできたファイルだけを fresh output として扱います。音声再生、alignment、replay 時の音声同期の実体データがここに入ります。

- **[RLT-WRITE|align/chatlog]** `runs/sample/default_turn/answer_line_wav/`
  - このディレクトリは、回答を行単位へ分解した wav 群の出力先です。通常 run では line result の整形経路が有効なときに生成・更新され、`answer_line_audio.json` と対になる実音声を持ちます。複数行の応答を個別に再生・比較するときに直接使われます。

- **[RLT-WRITE|debug]** `runs/sample/default_turn/answer_json_debug/`, `middle_llm_debug/`
  - これらの tree は、回答 JSON の抽出失敗や middle LLM の raw output を観察するための debug 出力先です。通常 run でも `--omni-raw-print` や `--middle-llm-debug` などの条件で生成され、プロンプトと生出力の差分を後から確認できます。正常系の成果物ではなく、観測面を増やすための支配下 artifact です。

### 実験 bundle の制御ファイル

- **[RLT-READ|experiment]** `runs/experiments/intent_compare_v1/experiment_intent_compare.json`
  - このファイルは、実験全体をどう構成するかを記述する manifest です。どの条件群を使い、どの asset を比較し、どの順序で評価を進めるかといった上位構造を与えます。個別の run artifact ではなく、実験全体を束ねる設定中心のファイルです。

- **[RLT-READ|experiment]** `runs/experiments/intent_compare_v1/gesture_script.json`
  - このファイルは、実験で利用する gesture の script や提示内容を構造化して持ちます。再生時にどの gesture 群を比較対象とみなすか、どの narrative で見せるかを制御します。実験 bundle の内容面を決める、シナリオ寄りの設定ファイルです。

- **[RLT-READ|experiment]** `runs/experiments/intent_compare_v1/ab_play_order.txt`
  - このファイルは、A/B 比較でどちらを先に提示するかを固定します。再生順が結果印象に影響しないよう、提示順序を外だしで制御できるようにしています。実験提示のバイアス管理に関わる最小限の制御ファイルです。

- `runs/experiments/intent_compare_v1/conditions/FromRemote.txt`
  - このファイルは、条件作成の出所や実験準備上のメモを残します。厳密な machine-readable config というより、条件 bundle の背景情報を人間が読み返すための補助です。後から「この条件はどこ由来か」を確認するための説明テキストとして効きます。

- `runs/experiments/intent_compare_v1/conditions/intent_compare_correct.txt`
  - このファイルは、correct 条件で使う文面や条件列をテキストで持ちます。比較実験の片側がどの内容だったかを単純な text で管理し、他条件との差分確認もしやすくします。script 生成の元ネタとして人間が扱いやすい形の条件ファイルです。

- `runs/experiments/intent_compare_v1/conditions/intent_compare_random.txt`
  - このファイルは、random 条件の文面や条件列を保持します。correct 条件との違いをテキストレベルで比較しやすく、評価対象の対照側を明示します。構造化 JSON より軽く編集・確認できるため、条件確認用途に向きます。

- `runs/experiments/intent_compare_v1/timing_trials/trials.jsonl`
  - このファイルは、timing trial ごとの条件を 1 行 1 trial で列挙した manifest です。オフセット差や条件差を複数試行へ展開し、後から集計しやすい形で保持します。sweep 系の評価や順序制御の土台になる実験リストです。

- `runs/experiments/intent_compare_v1/timing_trials/trial_order.txt`
  - このファイルは、timing trial をどの順に見るかだけを切り出した単純な order file です。trial 本体の定義とは別に順序だけ変更できるため、提示順の制御や再試行の切り分けに向いています。実験実施時の進行表に近い役割を持ちます。

- `runs/experiments/intent_compare_v1/timing_trials/word_timing_compare_ctc_vs_simple.json`
  - このファイルは、異なる alignment 手法の timing を比較するための検証データです。CTC ベースと単純法でどこがずれるかを記録し、slot 推定への影響を観察できます。基礎実験の補助解析に使う比較用 JSON です。

- `runs/experiments/intent_compare_v1/timing_trials/intent_anchor_slots_C2_*_offset_*.json`
  - これらのファイル群は、C2 条件で timing offset を変えたときの slot 結果を保存します。入力は同じ発話でも offset 条件が異なり、出力としてどの slot がどう前後するかを個別ファイルに切り出します。timing 感度の評価やオフセット sweep の比較に使われる結果群です。

### 実験実行結果の family

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/answer*.json`, `answer.unit*`
  - この family は、correct 条件の各 trial に対する回答テキスト、unit 列、unit duration を保持します。入力は実験条件と推論モデルの出力で、ここでは回答内容そのものが固定資産として保存されます。後段の alignment、slot 推定、音声出力はこの family を前提に展開されます。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/intent_anchor_input_*.json`
  - この family は、各 trial ごとに intent anchor へ渡す整形入力を保存します。回答と alignment から必要項目を抜き出し、slot 推定器がそのまま読める 1 trial 1 file の形へ揃えています。slot 推定の再実行や差分確認をしやすくするための分割入力です。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/intent_anchor_slots_C0_*.json`
  - この family は、C0 条件での slot 推定結果だけを trial ごとに保存します。C1 や C2 と分離されているので、条件差をファイル単位で見比べやすくなっています。gesture 選択の前段となる timing 計画を条件別に切り出した成果物です。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/intent_anchor_slots_C1_*.json`
  - この family は、C1 条件での slot 推定結果です。入力の回答や alignment は同じ系統でも、条件差によって anchor 選択や時刻が変わる可能性を保持します。各 trial の timing planning を条件 C1 に限定して観察するための出力群です。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/intent_anchor_slots_C2_*.json`
  - この family は、C2 条件で得られた slot 推定結果です。C0/C1 と同じ型を保ちつつ、条件だけを変えた比較がしやすいように独立保存されています。timing sweep や gesture planning の変化を見るときの直接入力になります。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/gesture_plan_lines_C1_*.tsv`
  - この family は、C1 条件に対して selector が決めた gesture assignment を line-based 形式で保持します。slot 結果を入力に、どの gesture がいつ使われるかを人間と replay 系の両方が読める TSV に変換しています。条件 C1 の gesture planning を比較可能にする中間成果物です。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/gesture_plan_lines_C2_*.tsv`
  - この family は、C2 条件の line-based gesture planning です。C1 系と同じ構造を保つため、条件差による gesture 選択の変化を素直に比較できます。selector の最終決定を replay 直前の表形式にしたものと考えると分かりやすいです。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/gesture_plan_lines_C2_*.schedule.json`
  - この family は、C2 line plan をさらに再生向け schedule に落とした結果です。trajectory 解決、speed scale、時刻割当など、replay 実装が消費する粒度まで情報が具体化されています。最終再生の直前で使う、機械実行寄りの出力群です。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/answer_line_audio_*.json`
  - この family は、回答を複数行または複数断片に分けた音声情報を記録します。各音声片がどのテキスト区間に対応するかを持ち、個別行の再生や視聴実験で有用です。行ごとの音声断片を管理するためのメタデータ層です。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_correct/answer_wav/`, `answer_line_wav/`
  - これらのディレクトリは、回答音声と行単位音声の実データを保持します。JSON 側が参照情報を持ち、こちらが実際の音声バイナリ本体を持つ関係です。聴取実験や replay 同期確認では、この実 wav 群が直接使われます。

- **[RLT-WRITE|experiment]** `runs/experiments/intent_compare_v1/U_intent_random/*`
  - この tree は、correct 側と同じ型を random 条件で繰り返した結果群です。回答、slot、plan、schedule、音声断片が条件 random 版として一式揃っています。比較実験では、correct 側と対にして差を見るために存在します。

### examples tree 上の run artifact と補助出力

- `omni_speech/infer/examples/question.json`
  - このファイルは、examples tree 上で使われる入力テキストの代表例です。推論を走らせる前段で「何を聞いたか」を固定し、他の出力例の意味を読む起点になります。単発実行や古い手順の入力例を再現するための代表的な入力ファイルです。

- `omni_speech/infer/examples/answer.json`
  - このファイルは、examples tree 上で観察できる回答テキストです。`question.json` に対してモデルが何を返したかを保持し、説明用・確認用の出力例として機能します。alignment や gesture planning へ進む前のもっとも人間可読な成果物です。

- `omni_speech/infer/examples/answer.unit`, `answer.unit_durations.json`
  - これらは、回答テキストを音声側中間表現へ変換した結果です。unit token 列とその duration を対で持つことで、音声生成や timing 復元に必要な情報を与えます。文字列だけでは扱えない speech generation の中間状態を保持します。

- `omni_speech/infer/examples/answer_alignment.json`
  - このファイルは、回答文中の語や区間と時刻を結ぶ alignment の例です。slot 推定や replay 同期の起点になる timing 情報を持つため、gesture 系のパイプラインに接続する主要な中間成果物です。単なる補助資料ではなく、後段が直接使う処理入力です。

- `omni_speech/infer/examples/intent_anchor_input.json`
  - このファイルは、intent anchor 用に回答情報を整形した入力です。テキストと timing を 1 つの JSON に寄せて、anchor 推定器が追加前処理なしに読めるようにします。alignment から planning へ移る橋渡しの役割を持ちます。

- `omni_speech/infer/examples/intent_anchor_slots.json`
  - このファイルは、examples tree 上で得られた slot 推定結果です。どこに gesture を置くかという timing 計画を持ち、後続の gesture selector に渡されます。実際の gesture planning の出発点となる構造化結果です。

- `omni_speech/infer/examples/gesture_plan_lines.tsv`
  - このファイルは、selector が選んだ gesture を行単位で列挙した plan の例です。人間が確認しやすく、かつ replay 側が解釈しやすい中間形式として働きます。timing 計画を、実際の gesture 名と再生条件へ写像した結果です。

- `omni_speech/infer/examples/gesture_plan_lines.schedule.json`
  - このファイルは、line plan を再生系寄りの schedule へ落とした例です。trajectory 解決や時刻割当が入っており、replay 実装が読む直前の形に近づいています。TSV よりも機械実行に近いが、人間にもまだ追跡しやすい形式です。

- `omni_speech/infer/examples/conversation_log.jsonl`
  - このファイルは、run 中に起きた会話イベントや処理段階を時系列で積んだログです。逐次 append しやすい JSONL なので、複数 turn の処理履歴を後から追いやすくなります。結果ファイルというより、挙動観察とデバッグの履歴です。

- `omni_speech/infer/examples/question_wav/`, `answer_wav/`, `answer_line_wav/`
  - これらのディレクトリは、examples tree で扱う入力音声、回答音声、行単位音声の実データ本体です。JSON 側で構造や対応関係を持ち、こちらで実際の waveform を提供します。視聴、同期確認、実験再現の物理入力/出力側にあたります。

- `omni_speech/infer/examples/answer_json_debug/`, `middle_llm_debug/`
  - これらは、中間段階の出力や補助情報を debug 用に落とした tree です。通常の main artifact では見えない内部状態を記録し、失敗時や差分検証時の観察点を増やします。人間向けの追跡情報としての役割が強い subdir です。

- `omni_speech/infer/examples/experiments/intent_compare_v1/*`
  - この tree は、intent compare 実験 bundle を examples 系の文脈でも読める形で保持した実験資産群です。中身には play order、gesture script、条件ファイル、trial ごとの answer/slot/plan/schedule などが含まれます。単発 run ではなく、実験全体を再参照するためのまとまった結果群として振る舞います。

- `omni_speech/infer/examples/experiments/main_exp_v1_en/*`
  - この tree は、英語系の固定 experiment asset をまとめたまとまりです。個別 run よりも、評価・例示・再現のために使う定常的な bundle に近い振る舞いを持ちます。examples tree 内で、実験をまとまりとして見せるためのデータ群です。

### vendor / runtime dependency subtree

- `fairseq/pyproject.toml`, `setup.py`, `setup.cfg`, `MANIFEST.in`
  - これらは `fairseq` 自体を build・install するための project 定義群です。依存関係、package 対象、manifest、build step の前提を記述し、上位の音声処理 stack が依存する runtime を形づくります。直接 gesture planning を担うわけではありませんが、音声推論の土台として重要です。

- `fairseq/fairseq/config/*`
  - この tree は、`fairseq` 内部で使う config schema や実行設定を持ちます。task、model、training/inference の各挙動を構成レベルで切り替えるための内部設定群です。上位 repo からは見えにくいですが、実際の音声モデル実行の振る舞いを下支えしています。

- `fairseq/examples/**`
  - この tree は、upstream 例題ごとの設定群で、speech-to-speech や wav2vec など多様な例を含みます。主 repo の通常運用では全てを直接使うわけではありませんが、参照実装や補助設定として残っています。挙動としては「各 task の example config 集」と読むのが最も素直です。

- `fairseq/.github/workflows/*`
  - これらは `fairseq` subtree 自体の CI 定義です。lint、test、release など upstream project の品質管理フローを記述します。runtime artifact ではなく、vendor project の保守挙動を表す automation 設定群です。

- `fairseq/docs/Makefile`, `docs/docutils.conf`
  - これらは `fairseq` ドキュメント build の制御ファイルです。Sphinx や docutils のビルド方法を定義し、説明書をどう生成するかを決めます。実行パイプラインには直接入らないものの、vendor subtree の情報提示方法を支えています。

### vocoder runtime config

- `vocoder/config.json`
  - このファイルは、vocoder の構造と推論条件をまとめた parameter file です。sampling rate、FFT、hop size、embedding 次元、upsample 構成など、音声波形復元に必要な数値が入っています。unit 系の中間表現を最終音声へ戻す段階で参照される、音声生成寄りの中心設定です。

## 2. lerobot

### project 定義と CLI surface

- `pyproject.toml`
  - このファイルは、`lerobot` の依存関係、entrypoint、src layout を定義する中心 project file です。ここから `lerobot-calibrate`、`lerobot-record`、`lerobot-replay` などの CLI が見えるため、robot control 側の実行面はこのファイルでかなり説明できます。コード本体ではなくても、実行 surface を決めるという意味で非常に強い挙動定義です。

- `uv.lock`
  - このファイルは、`lerobot` 側 dependency 解決結果の固定化です。どの package version 群で CLI が組み立てられていたかを lock し、再現実行時のブレを抑えます。実行ロジックではありませんが、再生・収録・較正コマンドの環境的な挙動を安定化させます。

- `src/lerobot.egg-info/entry_points.txt`
  - このファイルは、install 済み package としてどの CLI が expose されるかを記録します。`pyproject.toml` の script 定義が展開された結果を確認でき、どのコマンド名がどの Python entrypoint に結びつくかを観察できます。実装よりも、配布後のコマンド surface を見るための metadata です。

この project から見える主な CLI:

- `lerobot-calibrate`
  - ロボットや teleop 側の初期較正を行う CLI です。入力としてロボット種別、port、ID などを受け、出力として較正済み状態や設定更新をもたらします。実機操作系の最初の入口として働きます。

- `lerobot-find-cameras`
  - 利用可能なカメラを列挙して、接続確認を補助する CLI です。入力は通常ほぼ不要で、システム上のカメラ候補を走査します。record 系の前提確認やデバイス探索に使われます。

- `lerobot-find-port`
  - serial port 候補を見つけるための CLI です。ロボット接続前に `/dev/serial/by-id/...` のような実 port を確認する用途で使います。実行前のハード探索に特化した補助コマンドです。

- `lerobot-record`
  - teleop を使ってロボット軌道 dataset を収録する CLI です。入力は robot/teleop の port、dataset root、episode 数、fps などで、出力として dataset bundle が生成されます。`so101_gestures/raw_datasets/` に流れ込む一次データを作る入口です。

- `lerobot-replay`
  - 収録済み dataset や指定 episode を再生する CLI です。入力は dataset root、episode 番号、robot 接続情報などで、出力は実機の再現動作になります。収録した軌道の確認や比較に使われます。

- `lerobot-teleoperate`
  - leader-follower 構成で実機を手動操作する CLI です。入力は robot/teleop 両側の接続情報で、出力はリアルタイムのロボット動作になります。収録前の操作確認やデモ動作にも使われます。

- `lerobot-replay-key`
  - dataset 中の特定キーや条件に基づいて再生する補助 replay CLI です。通常 replay より、少し選択的な再生条件を扱うための入口として振る舞います。評価やデバッグで、通常 episode 指定だけでは足りないときに有効です。

- `lerobot-replay-gesture-dict`
  - gesture dictionary と結びついた再生を行う専用 CLI です。gesture 名や dictionary 上の metadata から trajectory を引いて再生する場面に向いています。gesture authoring と robot replay を直接つなぐ bridge 的なコマンドです。

### 環境再現資料

- `environment.lerobot.yml`
  - このファイルは、`lerobot` 側 conda 環境の snapshot を保存します。入力は既存環境の package 状態で、出力は同じ machine 上で環境を再現するための package 定義になります。実行コードではありませんが、CLI 群の実行前提を保つ役割を持ちます。

- `requirements.in`
  - このファイルは、pip-compile 前の元入力です。必要な package の上位指定や extras をここに書き、そこから platform ごとの pinned file を生成します。つまり環境の「設計図」に近い挙動を持つ入力ファイルです。

- `requirements-ubuntu.txt`
  - このファイルは、Ubuntu 上で解決された pinned dependency 群です。`requirements.in` を具体的な version へ落とした結果で、再インストール時のブレを減らします。OS 固有の依存確認や再現で参照される、環境挙動の固定ファイルです。

- `requirements-macos.txt`
  - このファイルは、macOS 上で解決された pinned dependency 群です。Ubuntu 版と同様に、platform ごとの差を package version ごとに固定します。異なる OS でどこが変わるかを見る資料としても使えます。

- `requirements.lerobot.txt`
  - このファイルは、ローカル環境由来の package 一覧を持つ snapshot です。厳密な設計図というより、実際に何が入っていたかを後から確認するための記録として役立ちます。環境差分の調査や fallback 再現の材料になります。

### 開発・配布補助

- `.gitignore`
  - このファイルは、build 生成物、cache、ローカルデータなどを git 追跡から外します。開発中に自然発生するノイズを除き、repo を clean に保つ役割を持ちます。直接動作を変えるわけではありませんが、開発フローの安定性に効きます。

- `.dockerignore`
  - このファイルは、container build に不要なファイルを除外します。入力は repo tree 全体で、出力はより軽い build context です。Docker 化された開発や配布フローを効率化する補助設定です。

- `.gitattributes`
  - このファイルは、git がファイルをどう扱うかを属性レベルで制御します。改行、diff、binary 扱いなどの振る舞いを揃えることで、共同開発時の取り扱い差を減らします。コードの意味というより、管理ツールの振る舞いを整えます。

- `.pre-commit-config.yaml`
  - このファイルは、commit 前にどの lint/format/check を走らせるかを定義します。入力は staged file で、出力は整形済みコードや commit 阻止の判定です。品質ゲートをローカルで前倒し実行するための自動化設定です。

- `MANIFEST.in`
  - このファイルは、source distribution に何を含めるかを指定します。パッケージ化時に必要な non-Python file を漏れなく含めるために使われます。配布物の内容を決めるという意味で、build の外形を制御します。

- `Makefile`
  - このファイルは、開発者がよく使う手順を短い command 名へ束ねます。test、build、format、docs など複数工程を一貫した入口にまとめることで、手順のばらつきを減らします。コード本体ではなく、作業フローの実行ハブです。

- `docs-requirements.txt`
  - このファイルは、ドキュメント build に必要な package を定義します。実行本体の依存ではなく、説明書生成の依存を切り出すことで、runtime env と docs env を分離します。情報提供レイヤの再現性を担う補助ファイルです。

### docs 構成

- `docs/source/_toctree.yml`
  - このファイルは、公式 docs の章立てとナビゲーション構造を定義します。Installation、Datasets、Policies、Simulation、Robots、Teleoperators などのセクションをどう見せるかを制御します。内容そのものではなく、知識をどの順で辿らせるかを決める案内図です。

### runtime metadata

- `src/lerobot/envs/metaworld_config.json`
  - このファイルは、MetaWorld task の説明文、task id、difficulty grouping を持ちます。環境名を数字や説明文へ対応づけることで、訓練・評価・可視化時に共通の task 参照を可能にします。simulation 系のタスクを構造化して扱うための metadata です。

- `src/lerobot.egg-info/SOURCES.txt`
  - このファイルは、package 化された source 一覧を保持します。どのファイルが distribution に含まれたかを追跡でき、欠落や過剰を調べる材料になります。runtime config というより packaging の観測結果です。

- `src/lerobot.egg-info/requires.txt`
  - このファイルは、install 済み package が必要とする dependency の一覧を持ちます。配布後に package 側から見える依存の姿を確認するのに使えます。`pyproject.toml` の結果がどのように展開されたかを観察する metadata です。

- `src/lerobot.egg-info/top_level.txt`
  - このファイルは、top-level package 名を列挙します。インストール結果としてどの package 名が import 起点になるかを確認できます。packaging の最終的な公開 surface を簡潔に示す補助 metadata です。

- `src/lerobot.egg-info/dependency_links.txt`
  - このファイルは、dependency link に関する packaging metadata を持ちます。通常は大きなロジックを持ちませんが、特殊な依存解決経路がある場合の痕跡になります。配布状態の確認には有用な補助ファイルです。

### CI / repo automation

- `.github/ISSUE_TEMPLATE/bug-report.yml`
  - このファイルは、bug report をどんな項目で受け付けるかを決めます。再現手順、期待値、環境情報などを template 化することで、報告の粒度を揃えます。コード実行ではなく、保守フローの入力品質を整える設定です。

- `.github/workflows/documentation*.yml`
  - これらの workflow は、docs build や docs 更新関連の自動処理を担います。push や PR を入力にして、build・deploy・自動更新を走らせます。コード本体ではなく、説明資産の更新を機械化する CI 設定です。

- `.github/workflows/fast_tests.yml`
  - この workflow は、比較的軽いテストセットをすばやく回すための定義です。PR 初期段階で壊れ方を早く見つけることを目的とし、短時間で回る検証を優先します。品質確認の前線にある自動化ファイルです。

- `.github/workflows/full_tests.yml`
  - この workflow は、より網羅的なテスト群を走らせます。fast test では拾えない依存関係や統合挙動の崩れを検知するために、重い検証を受け持ちます。変更の安全性を広い範囲で確認する後段の CI です。

- `.github/workflows/nightly.yml`
  - この workflow は、定期実行で repo 状態を検査する nightly job です。PR ベースではなく、時間経過で起きる依存崩れや外部変化を検知する役割を持ちます。継続的健全性の監視に向いた automation です。

- `.github/workflows/quality.yml`
  - この workflow は、lint や style check、静的検査に相当する品質チェックをまとめます。テストより前の段でコードの粗い崩れを検出し、開発体験を安定化します。実行機能ではなく、品質保証の自動化です。

- `.github/workflows/release.yml`
  - この workflow は、release 作業を機械化します。tag や release event を入力にして、配布用 artifact や publish 手順を進めます。project を外に出す局面の手順を固定するためのファイルです。

- `.github/workflows/security.yml`
  - この workflow は、依存やコードに対する security check を走らせます。脆弱性や危険設定を検知し、通常 test とは別軸でリスクを観察します。保守運用上の安全確認を担う自動化です。

- `.github/workflows/stale.yml`
  - この workflow は、長期間動きのない issue や PR を管理します。一定期間応答のないチケットへ自動でラベル付けやクローズ処理を行います。コードではなく、project 運営のメンテナンスを支えます。

- `.github/workflows/unbound_deps_tests.yml`
  - この workflow は、dependency 制約を緩めた条件でもテストを走らせます。将来の依存更新で何が壊れうるかを先回りで調べる、耐性確認用の CI です。通常の固定依存テストとは別に、将来互換性を観察する役割を持ちます。

## 3. so101_gestures

### canonical gesture metadata

- `gesture_dict/gesture_dict_v1.json`
  - このファイルは、gesture ごとの意味、variant、duration、peak、constraint、source dataset、trajectory path をまとめた中心 metadata です。selector はここから候補 gesture の意味と制約を読み、replay はここから trajectory の入口を得ます。単なる一覧ではなく、planning と replay の両方をつなぐ辞書です。

### gesture authoring 補助

- `gesture_dict/pre_gestures.txt`
  - このファイルは、gesture 候補の原案や草案を text で並べた材料です。まだ厳密な JSON schema に落とす前の発想段階を保持し、候補出しや整理に使われます。最終 dictionary より前の、人間の思考補助に近いテキストです。

- `gesture_dict/pre_gestures_by_name.txt`
  - このファイルは、gesture 候補を名前ベースで整理した草案表です。description 中心の案ではなく、命名と列挙の観点で候補を眺めたいときに役立ちます。dictionary 化前の語彙整理を支える補助ファイルです。

- `docs/gesture_add_prompt.txt`
  - このファイルは、新しい gesture を追加するときに使う prompt の雛形です。人間や LLM が何をどう記述すべきかを案内し、metadata 記述の粒度を揃える役割を持ちます。authoring 手順を再現しやすくする、作業テンプレートです。

### dataset metadata

- `raw_datasets/so101-gestures-v1/meta/info.json`
  - このファイルは、dataset 全体の概要を持ちます。robot type、episode 数、fps、feature schema、data path のような、bundle 全体を読むための上位情報が入っています。dataset をプログラムが扱う前提条件を 1 枚に集めた説明用 metadata です。

- `raw_datasets/so101-gestures-v1/meta/stats.json`
  - このファイルは、dataset の集計統計を持ちます。エピソード数や長さの分布など、bundle の量的特徴を把握するための結果です。処理ロジックではなく、データ集合の状態を観察するための要約ファイルです。

- `raw_datasets/so101-gestures-v1/meta/gesture_index.jsonl`
  - このファイルは、episode や task ごとの gesture 情報を行単位で保持します。後から「どの episode が何の gesture か」を検索しやすく、辞書更新や抽出の前処理にも使えます。dataset を gesture 単位で参照可能にする索引です。

- `raw_datasets/so101-gestures-gesture-dict-test/meta/info.json`
  - このファイルは、gesture dictionary 検証用 dataset の全体概要を持ちます。通常版 dataset と同様に、件数、構造、schema の前提をまとめます。dict test 用 bundle をプログラムが読み解く入口になります。

- `raw_datasets/so101-gestures-gesture-dict-test/meta/stats.json`
  - このファイルは、dict test dataset の統計を記録します。どれくらいの episode や frame があるかを把握し、検証用データの規模感を素早く確認できます。比較的小規模な検証 bundle の状態確認に使われます。

- `raw_datasets/so101-gestures-gesture-dict-test/meta/gesture_index.jsonl`
  - このファイルは、dict test dataset の gesture 索引です。どの episode がどの gesture 候補に対応するかを行単位で持ち、検証用データから特定 gesture を引きやすくします。辞書作成の反復作業で検索性を支える metadata です。

- `raw_datasets/so101-gestures-gesture-dict-test-peak/meta/info.json`
  - このファイルは、peak 情報を重視する検証 dataset の概要を持ちます。通常の info と同じく bundle 全体の構造を説明しつつ、peak 系評価に使う対象であることを読み解く入口になります。trajectory 抽出と peak annotation の検証を助ける前提情報です。

- `raw_datasets/so101-gestures-gesture-dict-test-peak/meta/stats.json`
  - このファイルは、peak 検証 dataset の集計結果です。何件の gesture 断片があり、どれくらいの長さや規模かを概観できます。実験用 bundle の状態を定量的に見るための要約ファイルです。

- `raw_datasets/so101-gestures-gesture-dict-test-peak/meta/gesture_index.jsonl`
  - このファイルは、peak 検証 dataset の gesture 索引です。抽出候補や peak 付き gesture を episode 単位で辿るときに使われます。test-peak bundle を実用的に検索・参照するためのインデックスです。

### 軌道生成・補助スクリプト

- `scripts/extract_canonical.py`
  - このファイルは、raw dataset から代表 trajectory を抽出し、再利用しやすい canonical 形へ整える処理を担います。入力は dataset root、episode 情報、必要なら gesture dictionary で、出力は `canonical_trajectories/*.npz` と更新候補 metadata です。現行の `run_llm_ts_replay.py` はこれを直接呼びませんが、replay 側が使う trajectory 資産を準備する前工程として重要です。

- `scripts/auto_fill_gesture_index.py`
  - このファイルは、dataset 側の gesture index を自動補完する補助スクリプトです。入力は raw dataset metadata で、出力は検索しやすく整った gesture index になります。`run_llm_ts_replay.py` の実行経路には直接入りませんが、後段で参照される gesture 資産の整理に効きます。

- `scripts/llm_synthesize_episode.py`
  - このファイルは、LLM を使って episode 合成や補助生成を行うスクリプトです。入力として dataset 情報や gesture metadata を受け、派生 episode や補助データを生成します。通常の推論 -> timing -> replay フローには直接入りませんが、gesture 資産を拡張する周辺工程を担います。

- `scripts/prepare_gesture_from_alignment.py`
  - このファイルは、alignment 情報から gesture 準備用の入力を作る補助スクリプトです。発話 timing と gesture 候補の関係を整え、trajectory authoring や評価に使える形へ変換します。`run_llm_ts_replay.py` は直接呼びませんが、音声 timing と gesture 資産を接続する前処理として位置づけられます。

### 挙動上重要だが、この文書の対象外にした実データ

- `canonical_trajectories/*.npz`
  - これらは、gesture 再生のための軌道本体です。JSON や TXT のような構成ファイルではなく、実際にロボットが辿る数値列を持ちます。metadata 文書ではなく実データなので、この文書では概要説明だけに留めます。

- `raw_datasets/*/data/**`
  - これらは、record によって得られた episode data 本体です。フレーム列、状態、action、timestamp などを含み、後段の抽出や学習の材料になります。構成ファイルではなく一次データなので、ここでは詳細を展開しません。

## 4. 同じ basename を持つファイルをどう読むか

- `answer.json`
  - この名前のファイルは、どこにあっても「ある run に対するテキスト回答」を表します。ただし、同じ basename でも、単発 run、sample、experiment trial、examples tree 上の例示で文脈が異なります。behavior-first の段階では、少なくとも「どの run の回答か」という単位まで保持して読む必要があります。

- `answer_alignment.json`
  - この名前のファイルは、回答と timing の対応を記録する alignment です。slot 推定や replay 同期に接続する点は共通ですが、どの run から生成されたかで意味する対象発話が違います。同じ型の出力であって、同じイベントを指しているわけではありません。

- `intent_anchor_slots.json`
  - この名前のファイルは、slot 推定の結果を表します。共通しているのは「gesture をどこへ置くか」ですが、入力発話や条件が変われば別の planning 結果です。basename だけを見るより、「どの回答・どの条件から出た slot か」を一緒に読む必要があります。

- `gesture_plan_lines.tsv`
  - この名前のファイルは、selector の決定を line-based 形式へ落とした結果です。形式は同じでも、sample 用か experiment 用かで再生対象や比較の文脈が変わります。behavior-first では「同じフォーマットの別インスタンス」として扱うのが適切です。

## 5. この文書の次にやること

この behavior-first 文書は、「そのファイルは何をするか」だけを先に揃えるための土台です。
次の段階で初めて、系譜や配置を重ねて、「どこに置くのが自然か」を評価できます。
つまり、この文書は最終判断ではなく、その前の観察面を安定させるための一次記述です。
