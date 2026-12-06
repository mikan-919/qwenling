# qwenling

Qwen4-35B-A3B（Strata `.strata` パック ＋ GGUF PLE 表）を動かす Rust + CUDA 推論エンジンです。  
RTX 5060 Ti 16GB（Blackwell / `sm_120`）向けに極限最適化した GPU 実装（DFly2 投機的デコード・増分マルチターン対話対応）と、検証用の CPU 参照実装を備えています。

## 特徴

- **Strata 量子化形式をそのまま GPU 実行**: S1.5 / S2_E8P / S3_K / S4_K / S6_K / S8_K をロード時にコアレスド再配置して VRAM 約 11.2–11.6 GB に収め、埋め込み表・CPU-GPU I/O は Mapped Pinned Host Memory でゼロコピー駆動
- **Blackwell (`sm_120`) 向けカスタム CUDA カーネル**: NVRTC コンパイル（PTX キャッシュ付き）、Tensor Core MMA、レジスタ常駐 GDN 状態更新、Chunked WY Prefill（`PF=1024`）、Coarse-to-Fine `lm_head`、PDL + CUDA Graph 再生
- **DFly2 投機的デコード**: 本体の全注意 KV キャッシュ（層 27/31/35/39）を共有して 7 語を草稿し、本体が 8 行一括検証・非同期 `commit+draft` オーバーラップ実行
- **増分マルチターン対話モード**: 過去ターンの KV / GDN / PLE 状態をそのまま引き継ぎ、`/clear` では重み・CUDA Graph を保持したまま状態のみ瞬時にリセット
- **OpenAI 互換 HTTP サーバーモード**: 外部依存追加なしで `/v1/chat/completions`・`/v1/completions`・`/v1/models`・`/health` を提供（SSE ストリーミング・`reasoning_content` 分離・`stop` 文字列・自動 KV/GDN プレフィックスキャッシュ再利用対応）

## 必要環境・モデルファイル

- Linux（NixOS / WSL2）＋ NVIDIA GPU（CUDA 13.3 ドライバ、`sm_120`）
- [Nix](https://nixos.org/)（`flake.nix` が Rust ツールチェインと `cuda_nvrtc` を提供します）
- モデルディレクトリ（例: `models/compact/`）に以下を配置：
  - `*.strata`（本体重み：Compact など）
  - `*PLE*.gguf`（PLE n-gram 埋め込み表）
  - `tokenizer.json`
- 投機的デコードを使う場合は別途 DFly2（`shisuiki/Qwen4-35B-A3B-DFly2`）の `model.safetensors`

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
```

#### スラッシュコマンド・入力ヒント

| コマンド | 動作 |
| :--- | :--- |
| `/clear`, `/reset` | 会話履歴と KV / GDN / PLE 状態をリセット（重み・CUDA Graph は維持） |
| `/effort <xhigh\|high\|low\|off>` | `reasoning_effort` を変更して履歴をリセット |
| `/max <N>` | 1 ターンあたりの最大生成トークン数を変更 |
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

| メソッド・パス | 説明 |
| :--- | :--- |
| `GET /health` | 稼働状態・使用エンジン・`max_ctx` を返す（推論中でも即応） |
| `GET /v1/models` | OpenAI 互換モデル一覧（`qwen4-35b-a3b`） |
| `POST /v1/chat/completions` | チャット補完（`stream: true` の SSE、`reasoning_effort`、`enable_thinking`、`reasoning_content`、`max_tokens`/`max_completion_tokens`、`stop`、`stream_options.include_usage` 対応） |
| `POST /v1/completions` | 生プロンプトのテキスト補完（`stream` / `stop` 対応） |

```bash
# 非ストリーミング呼び出し例
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","reasoning_effort":"low","max_tokens":256,"messages":[{"role":"user","content":"1+1は？"}]}'

# SSE ストリーミング呼び出し例
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"stream":true,"reasoning_effort":"off","messages":[{"role":"user","content":"日本の四季を一言で"}]}'
```

### 単発モード

```bash
# 基本形: qwenling <重みディレクトリ> <質問> [xhigh|high|low|off] [最大トークン数]
nix develop -c ./target/release/qwenling models/compact "Rust でクイックソートを書いて" low 256

# DFly2 付き
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact "Rust でクイックソートを書いて" low 256

# CPU 参照実装で実行
QWENLING_CPU=1 nix develop -c ./target/release/qwenling models/compact "1+1は？" off 32
```

## 主な環境変数

| 環境変数 | 説明 |
| :--- | :--- |
| `QWENLING_DFLY=<path>` | DFly2 の `model.safetensors` を指定して投機的デコードを有効化（GPU 専用） |
| `QWENLING_DFLY_Q4=1` | DFly2 重みを Q4_32 化して VRAM を約 140 MB 削減（既定は FP8 E4M3） |
| `QWENLING_CPU=1` | GPU を使わず CPU 参照実装で実行 |
| `QWENLING_LM=<q2\|q1\|exact>` | 本体 `lm_head` のモード切替（既定: `q2` Coarse-to-Fine＋厳密再採点） |
| `QWENLING_DFLY_LM=<1\|2\|dyn\|exact>` | DFly2 `lm_head` のモード切替（既定: `1`） |
| `QWENLING_PF_CHUNK=<1..1024>` | Prefill チャンクサイズの上書き（既定: `1024`） |
| `QWENLING_NO_PTX_CACHE=1` | NVRTC の PTX ディスクキャッシュを無効化 |
| `QWENLING_STAMP=1` / `QWENLING_STAMP_PF=1` | カーネル単位の GPU タイムスタンプ内訳を表示 |
| `QWENLING_TF=<path>` / `QWENLING_IDS=<id>` | Strata の教師強制ログ（`.tf.bin`）との logits/NLL 比較用 |

## 参考ベンチマーク（RTX 5060 Ti 16GB / WSL2）

- **Decode（No-DFly2）**: ~140 tok/s（VRAM 11.22 GB）
- **Decode（DFly2 投機的デコード）**: ~236 tok/s（256 tok 生成、`τ ≈ 3.28`、VRAM 11.60 GB）
- **Prefill（992 tok）**: ~3,170 tok/s
- **モデル読み込み（warm）**: ~2.6–3.6 秒

## 制限事項

- 最大コンテキスト長は `2048` トークンです（QSA の indexer は未実装のため、全トークンが選ばれる 2048 以下に限定）。
- サンプリングは貪欲法（argmax）のみ対応しています。

## ライセンス

[MIT License](LICENSE)
