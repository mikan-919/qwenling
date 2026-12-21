# qwenling

[English](README.en.md)

Qwen4-35B-A3B（Strata `.strata` パック ＋ GGUF PLE 表）を動かす Rust + CUDA 推論エンジンです。  
RTX 5060 Ti 16GB（Blackwell / `sm_120`）向けに極限最適化した GPU 実装（DFly2 投機的デコード・増分マルチターン対話対応）と、検証用の CPU 参照実装を備えています。

## 特徴

- **Strata 量子化形式をそのまま GPU 実行**: S1.5 / S2_E8P / S3_K / S4_K / S6_K / S8_K をロード時にコアレスド再配置して VRAM に収め、埋め込み表・CPU-GPU I/O は Mapped Pinned Host Memory でゼロコピー駆動
- **QSA (Qwen Sparse Attention) Indexer 完全対応・長文コンテキスト**: 4 トークン圧縮キー＋上位 512 ブロック (2048 tok)＋末尾 (0..3 tok) の厳密 Radix Select による O(1) デコード＆GQA 8 倍共有 Tensor Core Prefill。既定 `65,536`（64K）トークン、`--ctx` / `QWENLING_CTX` と `QWENLING_KV`（`auto` / `bf16` / `q8` / `bf16-host` / `q8-host` / `mes`）で最大 `16,777,216`（16M）トークンまで拡張可能
- **O(1) 定数メモリ `MES-KV` モード (`--kv mes` / `--mes-cap`)**: 全 10 層 QSA を 2048 トークン厳密局所リング + 弾性容量 Landmark Salience バンク（既定 `4096` スロット = 10 層合計 `396.6 MiB` 固定、`0 B/token` 増加。再学習ゼロで `--mes-cap 8k|16k|32k|48k` により 16GB 単機上で最大 `49,152` スロット・`96K` Passkey `100%` まで無段階拡張）に置換する [`mikan-919/Qwen4-35B-A3B-MES-KV`](https://huggingface.co/mikan-919/Qwen4-35B-A3B-MES-KV)（`mes_kv.safetensors`, 10.80 MiB、[Technical Report: `10.5281/zenodo.25472883`](https://doi.org/10.5281/zenodo.25472883)）にネイティブ対応。36-SM GQA 共有 BF16 Tensor Core Prefill Attention & 64 スロットタイル並列 Commit カーネル・DFly2 7 語投機的デコード・CUDA Graph・1-DMA プレフィックスチェックポイントと完全統合され、単一 16GB GPU 上で 1M+ コンテキストを定数 VRAM で実行可能
- **Blackwell (`sm_120`) 向けカスタム CUDA カーネル**: NVRTC コンパイル（PTX キャッシュ付き）、Tensor Core MMA、レジスタ常駐 GDN 状態更新、Chunked WY Prefill（`PF=1024`）、Coarse-to-Fine `lm_head`、PDL + CUDA Graph 再生
- **確率サンプリング＋厳密 Speculative Rejection Sampling**: Qwen4 の `generation_config.json` に合わせ、既定は `temperature=1.0, top_k=20, top_p=0.95`（`min_p` / `seed` / `--temp 0`・`--greedy` による貪欲法にも対応）。DFly2 有効時は草稿モデルも GPU グラフ内で確率サンプリングし、本体との間で数学的に無バイアスな Speculative Rejection Sampling（Leviathan/Chen 2023）を実行
- **DFly2 投機的デコード**: 本体の全注意 KV キャッシュと QSA 選択ブロック（層 27/31/35/39）をそのまま共有して 7 語を草稿し、本体が 8 行一括検証・非同期 `commit+draft` オーバーラップ実行（長文でも O(1) 帯域）
- **増分マルチターン対話モード**: 過去ターンの KV / GDN / PLE 状態をそのまま引き継ぎ、`/clear` では重み・CUDA Graph を保持したまま状態のみ瞬時にリセット
- **OpenAI 互換 HTTP サーバー＆内蔵 Web チャット UI（`--serve`）**: 外部依存追加なしでブラウザ用チャット画面（`GET /`、`src/chat.html` 単一ファイル埋め込み）と `/v1/chat/completions`・`/v1/completions`・`/v1/models`・`/health` を提供（SSE ストリーミング・Function Calling `tools`/`tool_choice`・Structured Outputs `response_format`（`text` / `json_object` / `json_schema`）・複数候補生成 `n`・`temperature`/`top_k`/`top_p`/`min_p`/`seed`・`presence_penalty`/`frequency_penalty`/`logit_bias`・`logprobs`/`top_logprobs`・`reasoning_content` 分離・`stop` 文字列・自動 KV/GDN プレフィックスキャッシュ再利用対応）

## 必要環境・モデルファイル

- Linux（NixOS / WSL2）＋ NVIDIA GPU（CUDA 13.3 ドライバ、`sm_120`）
- [Nix](https://nixos.org/)（`flake.nix` が Rust ツールチェインと `cuda_nvrtc` を提供します）
- モデルディレクトリ（例: `models/compact/`）に以下を配置：
  - `*.strata`（本体重み：Compact など）
  - `*PLE*.gguf`（PLE n-gram 埋め込み表）
  - `tokenizer.json`
- 投機的デコードを使う場合は別途 DFly2（`shisuiki/Qwen4-35B-A3B-DFly2`）の `model.safetensors`
- O(1) 定数メモリ `MES-KV` を使う場合は [`mikan-919/Qwen4-35B-A3B-MES-KV`](https://huggingface.co/mikan-919/Qwen4-35B-A3B-MES-KV) の `mes_kv.safetensors`（モデルディレクトリ内に置くと `--kv mes` で自動検出、`--mes <path>` でも指定可）

## ビルド・テスト

```bash
# リリースビルド
nix develop -c cargo build --release

# ユニットテスト（GPU テストを含むため --test-threads=1 推奨）
nix develop -c cargo test --release -- --test-threads=1

# フォーマット・Lint 確認
nix develop -c cargo fmt --check
nix develop -c cargo clippy --all-targets -- -D warnings
```

## 使い方

### 対話モード

```bash
# 既定で起動 (effort=low, max_new=512)
nix develop -c ./target/release/qwenling models/compact

# effort / max_new を指定 (--chat / -i / --interactive いずれも可)
nix develop -c ./target/release/qwenling models/compact --chat low 512

# DFly2 投機的デコード付き
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --chat low 512

# O(1) 定数メモリ MES-KV (1M コンテキスト) + DFly2 投機的デコード (既定 4096 スロット / --mes-cap 16k で長文記憶容量を拡張)
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --kv mes --ctx 1m --chat low 1024
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --kv mes --mes-cap 16k --ctx 1m --chat low 1024
```

#### スラッシュコマンド・入力ヒント

| コマンド | 動作 |
| :--- | :--- |
| `/clear`, `/reset` | 会話履歴と KV / GDN / PLE 状態をリセット（重み・CUDA Graph は維持） |
| `/effort <xhigh\|high\|low\|off>` | `reasoning_effort` を変更して履歴をリセット |
| `/max <N>` | 1 ターンあたりの最大生成トークン数を変更 |
| `/temp <F>`, `/greedy` | `temperature` を変更（`0` または `/greedy` で貪欲法、履歴は維持） |
| `/topk <N>` | `top_k` を変更（`0` で無効） |
| `/topp <F>` | `top_p` を変更（`1.0` で無効） |
| `/minp <F>` | `min_p` を変更（`0` で無効） |
| `/seed <N\|random>` | 乱数シードを変更 |
| `/system [テキスト]` | システムプロンプトを設定／引数なしで解除（履歴をリセット） |
| `/stats` | 現在のコンテキスト使用量と設定を表示 |
| `/help` | コマンド一覧を表示 |
| `/exit`, `/quit`, `Ctrl-D` | 終了 |

- 行末に `\` を置くと改行継続、単独行の `"""` で囲むと複数行ブロック入力ができます（ブロック内の先頭 `/` はコマンドとして解釈されません）。
- TTY 出力時は `<think>...</think>` 内を薄字表示します。

### サーバーモード（OpenAI 互換 HTTP API）

```bash
# 既定で起動 (http://127.0.0.1:8080, effort=low, max_new=512)
nix develop -c ./target/release/qwenling models/compact --serve

# アドレス/ポート・effort・max_new と DFly2 を指定 (--serve / --server / -s いずれも可)
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --serve 127.0.0.1:8080 low 512
```

#### 対応エンドポイント

ブラウザで `http://127.0.0.1:8080/` を開くと内蔵の Web チャット画面（`src/chat.html`、外部アセット不要）が起動し、折りたたみ思考表示・Markdown 描画・サンプリング設定・`localStorage` 履歴保存がそのまま使えます。

| メソッド・パス | 説明 |
| :--- | :--- |
| `GET /` | ブラウザ用 Web チャット UI（SSE ストリーミング・思考折りたたみ・サンプリング設定・履歴保存） |
| `GET /health` | 稼働状態・使用エンジン・`max_ctx`・既定サンプリング設定を返す（推論中でも即応） |
| `GET /v1/models` | OpenAI 互換モデル一覧（`qwen4-35b-a3b`） |
| `POST /v1/chat/completions` | チャット補完（`stream: true` の SSE、Function Calling `tools`/`tool_choice`、Structured Outputs `response_format`（`text` / `json_object` / `json_schema`）、複数候補 `n`、`temperature`/`top_k`/`top_p`/`min_p`/`seed`、`presence_penalty`/`frequency_penalty`/`logit_bias`、`logprobs`/`top_logprobs`、`reasoning_effort`/`enable_thinking`/`reasoning_content`、`max_tokens`/`max_completion_tokens`、`stop`、`stream_options.include_usage` 対応） |
| `POST /v1/completions` | 生プロンプトのテキスト補完（`stream` / `n` / `stop` / `presence_penalty` / `frequency_penalty` / `logit_bias` / `response_format`（`text` / `json_object` / `json_schema`） / `logprobs` / サンプリングパラメータ対応） |

```bash
# 非ストリーミング呼び出し例 (既定: temperature=1.0, top_k=20, top_p=0.95)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","temperature":0.7,"top_p":0.9,"reasoning_effort":"low","max_tokens":256,"messages":[{"role":"user","content":"1+1は？"}]}'

# Function Calling (tools / tool_choice) 呼び出し例
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"temperature":0,"reasoning_effort":"low","tools":[{"type":"function","function":{"name":"get_weather","description":"天気を調べる","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"東京の天気は？"}]}'

# JSON オブジェクト出力検証 + logprobs 取得例
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"temperature":0,"reasoning_effort":"off","response_format":{"type":"json_object"},"logprobs":true,"top_logprobs":3,"messages":[{"role":"user","content":"{\"answer\":2} の形式で 1+1 を JSON で返して"}]}'

# SSE ストリーミング呼び出し例 (temperature=0 で貪欲法)
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"stream":true,"temperature":0,"reasoning_effort":"off","messages":[{"role":"user","content":"日本の四季を一言で"}]}'
```

### 単発モード

```bash
# 基本形 (既定で temperature=1.0, top_k=20, top_p=0.95)
nix develop -c ./target/release/qwenling models/compact "Rust でクイックソートを書いて" low 256

# サンプリングパラメータ指定・シード固定 / 貪欲法 (--temp 0 または --greedy)
nix develop -c ./target/release/qwenling models/compact --temp 0.7 --top-k 40 --top-p 0.9 --seed 42 "短い俳句を1つ" off 64
nix develop -c ./target/release/qwenling models/compact --temp 0 "1+1は？" off 32

# DFly2 付き
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact "Rust でクイックソートを書いて" low 256

# CPU 参照実装で実行
QWENLING_CPU=1 nix develop -c ./target/release/qwenling models/compact "1+1は？" off 32
```

## 主な環境変数

| 環境変数 | 説明 |
| :--- | :--- |
| `QWENLING_TEMP=<F>` | 既定の `temperature`（既定: `1.0`、`0` 以下で貪欲法。CLI `--temp` / `--temperature` / `--greedy` でも指定可） |
| `QWENLING_TOP_K=<N>` | 既定の `top_k`（既定: `20`、`0` で無効。CLI `--top-k` でも指定可） |
| `QWENLING_TOP_P=<F>` | 既定の `top_p`（既定: `0.95`、`1.0` で無効。CLI `--top-p` でも指定可） |
| `QWENLING_MIN_P=<F>` | 既定の `min_p`（既定: `0.0`、`0` で無効。CLI `--min-p` でも指定可） |
| `QWENLING_SEED=<N\|random>` | 既定の乱数シード（既定: `random`。CLI `--seed` でも指定可） |
| `QWENLING_CTX=<N\|64k\|128k\|256k\|1m\|16m>` | 最大コンテキスト長を指定（`2048..=16777216`、既定: `65536`、`--kv mes` 時は既定 `1048576`。CLI の `--ctx <N>` でも指定可） |
| `QWENLING_KV=<auto\|bf16\|q8\|bf16-host\|q8-host\|mes>` | KV キャッシュの形式・配置先（既定: `auto`、`mes` で O(1) 定数メモリ `MES-KV`、CLI `--kv` でも指定可） |
| `QWENLING_MES=<path>` | `MES-KV` サイドカー `mes_kv.safetensors` のパス（省略時は `<モデルディレクトリ>/mes_kv.safetensors`、CLI `--mes` でも指定可） |
| `QWENLING_MES_CAP=<N\|8k\|16k\|32k\|48k>` | `MES-KV` 1 KV ヘッドあたりの弾性バンク容量スロット数（`64..=65536`、既定: `4096`。CLI `--mes-cap` でも指定可。再学習不要） |
| `QWENLING_MES_TAU=<F>` | `MES-KV` コサイン類似度統合閾値（既定: `0.96`。CLI `--mes-tau` でも指定可） |
| `QWENLING_DFLY=<path>` | DFly2 の `model.safetensors` を指定して投機的デコードを有効化（GPU 専用） |
| `QWENLING_DFLY_Q4=1` | DFly2 重みを Q4_32 化して VRAM を約 140 MB 削減（既定は FP8 E4M3） |
| `QWENLING_CPU=1` | GPU を使わず CPU 参照実装で実行 |
| `QWENLING_LM=<q2\|q1\|exact>` | 本体 `lm_head` のモード切替（既定: `q2` Coarse-to-Fine＋厳密再採点） |
| `QWENLING_DFLY_LM=<1\|2\|dyn\|exact>` | DFly2 `lm_head` のモード切替（既定: `1`） |
| `QWENLING_PF_CHUNK=<1..1024>` | Prefill チャンクサイズの上書き（既定: `1024`） |
| `QWENLING_NO_PTX_CACHE=1` | NVRTC の PTX ディスクキャッシュを無効化 |
| `QWENLING_STAMP=1` / `QWENLING_STAMP_PF=1` | カーネル単位の GPU タイムスタンプ内訳を表示 |
| `QWENLING_TF=<path>` / `QWENLING_IDS=<id>` | Strata の教師強制ログ（`.tf.bin`）との logits/NLL 比較用 |

## 参考ベンチマーク（RTX 5060 Ti 16GB）

- **Decode（No-DFly2）**: ~146–149 tok/s（既定 64K コンテキスト時 VRAM 12.58 GB）
- **Decode（DFly2 投機的デコード）**: ~175–236 tok/s（`13.37–13.70 ms/round`、受容長 `τ` に比例、既定 64K コンテキスト時 VRAM 12.96 GB）
- **Prefill（992 tok）**: ~3,170 tok/s
- **モデル読み込み（warm）**: ~2.2–2.6 秒
- **OpenAI MRCR（`4K–128K`, 2-needle, `N=3`/bin, `seed=42`, Greedy `no-think`, `scripts/eval_mrcr.py`）**:
  - **通常 `QSA`（`--kv auto --ctx 135168`, VRAM `Q8` KV）**: `4k_8k` **`100.00%`** / `8k_16k` **`100.00%`** / `16k_32k` **`99.99%`** / `32k_64k` **`100.00%`** / `64k_128k` **`100.00%`**（総合 **`100.00%` (`15/15`)**、128K 実行後 VRAM `14,740 MiB`）
  - **定数メモリ `MES-KV`（`--kv mes`, `W_loc=2048, M=4096`, 10層合計 `396.6 MiB` 固定）**: 容量内 `4k_8k` で **`99.44%`**（末尾から `4,032` tok 離れた `2× W_loc` 外・純 `NoPE` バンク内の 400 トークン詩も **`98.3%`** 逐語復元・順序取り違え `0.0%`）。バンク飽和超（$T > W_{\text{loc}} + M$）の `8k_16k -> 64k_128k` では Landmark 優先淘汰により `39.17% -> 12.44% -> 3.49% -> 1.84%` の Rate-Distortion 減衰を示しつつ、`107K+` トークンでも一定 VRAM **`12,772 MiB`**（`1M+` まで OOM なし）を維持
- **再学習ゼロ弾性バンク拡張 (`--mes-cap`) & 36-SM BF16 Tensor Core 高速化 (`v0.4.1`)**:
  - 同一の `mes_kv.safetensors`（`10.80 MiB`）を再学習一切なしで推論時スロット数 $M$ のみ拡張した場合、実コーパス非周期 Passkey NIAH（深度 `[0.1, 0.5, 0.9]`）は $T_{100\%} \approx 2.0 \times M$ に従い単調延伸：
    - `M=4,096`（`12.07 GB` 確保）: `2K / 4K / 8K` **`100.0% (9/9)`**
    - `M=8,192`（`12.42 GB` 確保）: **`16K` `100.0% (3/3)`**（`56.1s -> 9.9s`, **`5.7×` 高速化**）
    - `M=16,384`（`12.93 GB` 確保、`64K` QSA BF16 より省 VRAM）: **`32K` `100.0% (3/3)`**（`278.2s -> 23.0–24.1s`, **`11.5×–12.1×` 高速化**）＋ **`OpenAI MRCR 8k_16k` が `39.17% -> 100.00% (3/3)` へ回復**
    - `M=32,768`（`13.94 GB` 確保 / `15,045 MiB` Live VRAM）: **`64K` `100.0% (3/3)`**（`57.4–59.2s`）
    - `M=49,152`（`14.96 GB` 確保 / `15,727 MiB` Live VRAM）: **`96K (98,304 tok)` `100.0% (3/3)`**（`112.7–115.0s`、単一 16GB RTX 5060 Ti 上）

## 制限事項

- 最大コンテキスト長は既定で `65,536` トークン（`--ctx` / `QWENLING_CTX` で最大 `1,048,576` まで指定可能。RTX 5060 Ti 16GB では VRAM のみで `bf16` 最大 ~128K、`q8` 最大 ~256K、それ以上は `q8-host` で主記憶に配置）。
- 通常サンプリング時（`1 <= top_k <= 64`、既定 `top_k=20`）は 576 候補 Coarse-to-Fine + 厳密 S8_K 再採点を使用し、`top_k=0`・`top_k > 64`・`presence_penalty`/`frequency_penalty`/`logit_bias`/`logprobs` 指定時・`QWENLING_LM=exact` 指定時は全 248,320 語彙の厳密 S8_K logits へ自動切替します。
- サーバーモードの `response_format` は `{"type": "text"}`・`{"type": "json_object"}`・`{"type": "json_schema", "json_schema": ...}` に対応しています。`json_schema` は `/v1/chat/completions` で先頭システムブロックにスキーマ指示を注入（プレフィックスキャッシュ対象）したうえで出力を再帰的 JSON Schema 検証（ストリーミング時は検証通過後に一括 SSE 送出）し、不一致時は HTTP `400 Bad Request` を返します。

## ライセンス

[MIT License](LICENSE)
