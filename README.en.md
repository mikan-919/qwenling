# qwenling

[日本語](README.md)

High-throughput Rust + CUDA inference engine for **Qwen4-35B-A3B** (Strata `.strata` weight packs + GGUF PLE n-gram tables), deeply optimized for **NVIDIA GeForce RTX 5060 Ti 16GB** (Blackwell / `sm_120`), featuring **DFly2** 7-token speculative decoding, incremental multi-turn chat, an OpenAI-compatible HTTP server, and a reference CPU backend.

## Highlights

- **Direct GPU Execution on Strata Quantized Packs**: Repacks S1.5 / S2_E8P / S3_K / S4_K / S6_K / S8_K weights at load time into coalesced planes and warp tiles in VRAM, driving embeddings and CPU–GPU I/O via zero-copy Mapped Pinned Host Memory.
- **Full QSA (Qwen Sparse Attention) Indexer & Long Context**: O(1) decode and 8x GQA-shared Tensor Core prefill via 4-token compressed keys + exact Radix Select over top-512 blocks (2,048 tokens) + tail (0..3 tokens). Supports `65,536` (64K) context by default and scales up to `16,777,216` (16M) tokens via `--ctx` / `QWENLING_CTX` and `QWENLING_KV` (`auto` / `bf16` / `q8` / `bf16-host` / `q8-host` / `mes`).
- **Constant-Memory O(1) `MES-KV` Mode (`--kv mes` / `--mes-cap`)**: Natively supports [`mikan-919/Qwen4-35B-A3B-MES-KV`](https://huggingface.co/mikan-919/Qwen4-35B-A3B-MES-KV) (`mes_kv.safetensors`, 10.80 MiB; [Technical Report: `10.5281/zenodo.25472883`](https://doi.org/10.5281/zenodo.25472883)), replacing all 10 QSA layers' $O(T)$ KV caches with a disjoint 2,048-token local ring + elastic Time-Invariant Landmark Salience bank (default `4,096` slots = fixed `396.6 MiB` total, `0 B/token` growth; zero-retraining elastic scaling up to `49,152` slots and `96K` `100%` Passkey on a single 16 GB GPU via `--mes-cap 8k|16k|32k|48k`) driven by 36-SM GQA-shared BF16 Tensor-Core prefill attention & tiled commit kernels, DFly2 7-token speculative decoding, CUDA Graphs, and 1-DMA prefix checkpoints.
- **Custom Blackwell (`sm_120`) CUDA Kernels**: NVRTC compilation with persistent SASS CUBIN / PTX disk caching, Tensor Core MMA, register-resident GDN state updates, Chunked WY Prefill (`PF=1024`), Coarse-to-Fine `lm_head`, and Programmatic Dependent Launch (PDL) + CUDA Graph replay.
- **Probabilistic Sampling & Exact Speculative Rejection Sampling**: Defaults to `temperature=1.0, top_k=20, top_p=0.95` matching Qwen4's `generation_config.json` (plus `min_p`, `seed`, and `--temp 0` / `--greedy`). With DFly2 enabled, draft sampling runs inside CUDA Graphs and verifies via mathematically unbiased Speculative Rejection Sampling (Leviathan / Chen 2023).
- **DFly2 Speculative Decoding**: Shares full-attention KV caches and QSA selected blocks (layers 27/31/35/39) directly with the 7-token draft model, verifying 8 rows in one target pass and overlapping asynchronous `commit+draft` execution.
- **Zero-Dependency OpenAI-Compatible HTTP Server & Built-In Web Chat UI (`--serve`)**: Serves a single-file browser Chat UI at `GET /` (`src/chat.html` embedded in the binary) alongside `/v1/chat/completions`, `/v1/completions`, `/v1/models`, and `/health` using only `std::net` + `serde_json` — supporting SSE streaming, `reasoning_content` separation, Function Calling (`tools` / `tool_choice`), Structured Outputs `response_format` (`text` / `json_object` / `json_schema` with deferred SSE validation), multi-candidate generation (`n`), `presence_penalty` / `frequency_penalty` / `logit_bias`, `logprobs` / `top_logprobs`, `stop` sequences, and automatic 63.1 MiB host-RAM KV/GDN prefix checkpoint reuse.

## Requirements & Model Files

- Linux (NixOS / WSL2) + NVIDIA GPU (CUDA 13.3 driver, `sm_120`)
- [Nix](https://nixos.org/) (`flake.nix` provides the Rust toolchain and `cuda_nvrtc`)
- Place the following files in a model directory (e.g. `models/compact/`):
  - `*.strata` (target weights, e.g. Compact)
  - `*PLE*.gguf` (PLE n-gram embedding table)
  - `tokenizer.json`
- Optional for speculative decoding: DFly2 `model.safetensors` (`shisuiki/Qwen4-35B-A3B-DFly2`)
- Optional for constant-memory O(1) `MES-KV`: `mes_kv.safetensors` from [`mikan-919/Qwen4-35B-A3B-MES-KV`](https://huggingface.co/mikan-919/Qwen4-35B-A3B-MES-KV) (auto-detected inside the model directory with `--kv mes`, or pass `--mes <path>`)

## Build & Test

```bash
# Release build
nix develop -c cargo build --release

# Unit & CUDA kernel tests (--test-threads=1 recommended for GPU tests)
nix develop -c cargo test --release -- --test-threads=1

# Formatting & lint checks
nix develop -c cargo fmt --check
nix develop -c cargo clippy --release --all-targets -- -D warnings
```

## Usage

### Interactive Chat Mode

```bash
# Launch with defaults (effort=low, max_new=512)
nix develop -c ./target/release/qwenling models/compact

# Specify effort and max_new (--chat / -i / --interactive)
nix develop -c ./target/release/qwenling models/compact --chat low 512

# With DFly2 speculative decoding
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --chat low 512

# With O(1) constant-memory MES-KV (1M context) + DFly2 speculative decoding (default 4K slots, or --mes-cap 16k for elastic long-horizon recall)
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --kv mes --ctx 1m --chat low 1024
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --kv mes --mes-cap 16k --ctx 1m --chat low 1024
```

#### Slash Commands & Input Tips

| Command | Description |
| :--- | :--- |
| `/clear`, `/reset` | Reset conversation history and KV / GDN / PLE states (keeps weights & CUDA Graphs) |
| `/effort <xhigh\|high\|low\|off>` | Change `reasoning_effort` and reset history |
| `/max <N>` | Change maximum generated tokens per turn |
| `/temp <F>`, `/greedy` | Change `temperature` (`0` or `/greedy` for greedy decoding; preserves history) |
| `/topk <N>` | Change `top_k` (`0` disables) |
| `/topp <F>` | Change `top_p` (`1.0` disables) |
| `/minp <F>` | Change `min_p` (`0` disables) |
| `/seed <N\|random>` | Change RNG seed |
| `/system [text]` | Set or clear system prompt (resets history) |
| `/stats` | Show current context usage and active configuration |
| `/help` | List commands |
| `/exit`, `/quit`, `Ctrl-D` | Quit |

- End a line with `\` for multi-line continuation, or wrap input between standalone `"""` lines for literal multi-line blocks.
- When outputting to a TTY, `<think>...</think>` reasoning text is dimmed automatically.

### Server Mode (OpenAI-Compatible HTTP API)

```bash
# Default bind (http://127.0.0.1:8080, effort=low, max_new=512)
nix develop -c ./target/release/qwenling models/compact --serve

# Custom host:port, effort, max_new, and DFly2 (--serve / --server / -s)
QWENLING_DFLY=models/dfly2/model.safetensors \
  nix develop -c ./target/release/qwenling models/compact --serve 127.0.0.1:8080 low 512
```

#### Endpoints

Open `http://127.0.0.1:8080/` in a browser to use the built-in Web Chat UI (`src/chat.html` embedded in the binary, with collapsible reasoning, Markdown rendering, sampling controls, and `localStorage` chat history).

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Built-in single-file Web Chat UI (SSE streaming, collapsible reasoning, sampling settings, browser history) |
| `GET /health` | Readiness, active engine, `max_ctx`, and default sampling config (responds immediately even during inference) |
| `GET /v1/models` | OpenAI-compatible model list (`qwen4-35b-a3b`) |
| `POST /v1/chat/completions` | Chat completions (`stream: true` SSE, `tools` / `tool_choice`, `response_format` (`text` / `json_object` / `json_schema`), `n`, `temperature`/`top_k`/`top_p`/`min_p`/`seed`, `presence_penalty`/`frequency_penalty`/`logit_bias`, `logprobs`/`top_logprobs`, `reasoning_effort`/`enable_thinking`/`reasoning_content`, `max_tokens`/`max_completion_tokens`, `stop`, `stream_options.include_usage`) |
| `POST /v1/completions` | Raw text completions (`stream`, `n`, `stop`, `presence_penalty`, `frequency_penalty`, `logit_bias`, `response_format` (`text` / `json_object` / `json_schema`), `logprobs`, sampling parameters) |

```bash
# Non-streaming chat completion
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","temperature":0.7,"top_p":0.9,"reasoning_effort":"low","max_tokens":256,"messages":[{"role":"user","content":"What is 1+1?"}]}'

# Function calling (tools / tool_choice)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"temperature":0,"reasoning_effort":"low","tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"user","content":"What is the weather in Tokyo?"}]}'

# JSON object validation + logprobs
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"temperature":0,"reasoning_effort":"off","response_format":{"type":"json_object"},"logprobs":true,"top_logprobs":3,"messages":[{"role":"user","content":"Return 1+1 as {\"answer\":2}"}]}'
```

### One-Shot CLI Mode

```bash
# Default sampling (temperature=1.0, top_k=20, top_p=0.95)
nix develop -c ./target/release/qwenling models/compact "Write quicksort in Rust" low 256

# Explicit sampling flags / greedy mode (--temp 0 or --greedy)
nix develop -c ./target/release/qwenling models/compact --temp 0.7 --top-k 40 --top-p 0.9 --seed 42 "Write a haiku" off 64
nix develop -c ./target/release/qwenling models/compact --temp 0 "1+1?" off 32

# Reference CPU backend
QWENLING_CPU=1 nix develop -c ./target/release/qwenling models/compact "1+1?" off 32
```

## Environment Variables

| Variable | Description |
| :--- | :--- |
| `QWENLING_TEMP=<F>` | Default `temperature` (`1.0`; `<= 0` selects greedy decoding) |
| `QWENLING_TOP_K=<N>` | Default `top_k` (`20`; `0` disables) |
| `QWENLING_TOP_P=<F>` | Default `top_p` (`0.95`; `1.0` disables) |
| `QWENLING_MIN_P=<F>` | Default `min_p` (`0.0`; `0` disables) |
| `QWENLING_SEED=<N\|random>` | Default RNG seed (`random`) |
| `QWENLING_CTX=<N\|64k\|128k\|256k\|1m\|16m>` | Maximum context length (`2048..=16777216`, default `65536`; defaults to `1048576` under `--kv mes`) |
| `QWENLING_KV=<auto\|bf16\|q8\|bf16-host\|q8-host\|mes>` | KV cache mode (`auto` selects `bf16` -> `q8` -> `q8-host`; `mes` enables constant-memory O(1) `MES-KV`, also via `--kv`) |
| `QWENLING_MES=<path>` | Path to `mes_kv.safetensors` sidecar (defaults to `<model_dir>/mes_kv.safetensors`, also via `--mes`) |
| `QWENLING_MES_CAP=<N\|8k\|16k\|32k\|48k>` | Elastic runtime `MES-KV` bank capacity per KV head (`64..=65536`, default `4096`; zero-retraining override, also via `--mes-cap`) |
| `QWENLING_MES_TAU=<F>` | Elastic runtime `MES-KV` cosine merge threshold (default `0.96`, also via `--mes-tau`) |
| `QWENLING_DFLY=<path>` | Path to DFly2 `model.safetensors` to enable speculative decoding (GPU only) |
| `QWENLING_DFLY_Q4=1` | Quantize DFly2 weights to Q4_32 to save ~140 MB VRAM (default FP8 E4M3) |
| `QWENLING_CPU=1` | Run on the reference CPU backend |
| `QWENLING_LM=<q2\|q1\|exact>` | Target `lm_head` mode (default `q2` Coarse-to-Fine + exact S8_K rescore) |
| `QWENLING_DFLY_LM=<1\|2\|dyn\|exact>` | DFly2 `lm_head` mode (default `1`) |
| `QWENLING_PF_CHUNK=<1..1024>` | Override prefill chunk size (default `1024`) |
| `QWENLING_NO_PTX_CACHE=1` | Disable persistent NVRTC PTX/CUBIN disk cache |
| `QWENLING_STAMP=1` / `QWENLING_STAMP_PF=1` | Print per-kernel GPU timestamp breakdowns |

## Benchmarks (NVIDIA GeForce RTX 5060 Ti 16GB)

- **Decode (No-DFly2)**: ~146–149 tok/s (`12.58 GB` VRAM at default 64K context)
- **Decode (DFly2 Speculative Decoding)**: ~175–236 tok/s (`13.37–13.70 ms/round`, proportional to acceptance length `τ`, `12.96 GB` VRAM at default 64K context)
- **Prefill (992 tok)**: ~3,170 tok/s
- **Warm Model Load**: ~2.2–2.6 s
- **OpenAI MRCR (`4K–128K`, 2-Needle, `N=3`/bin, `seed=42`, Greedy `no-think`, `scripts/eval_mrcr.py`)**:
  - **Vanilla `QSA` (`--kv auto --ctx 135168`, VRAM `Q8` KV)**: `4k_8k` **`100.00%`** / `8k_16k` **`100.00%`** / `16k_32k` **`99.99%`** / `32k_64k` **`100.00%`** / `64k_128k` **`100.00%`** (**`100.00%` overall (`15/15`)**, `0.0%` ordinal swap, `14,740 MiB` post-128K VRAM)
  - **Constant-Memory `MES-KV` (`--kv mes`, `W_loc=2048, M=4096`, fixed `396.6 MiB` 10-layer state)**: **`99.44%`** in `4k_8k` (`0.0%` ordinal swap, including **`98.3%`** character-level verbatim reconstruction of a 400-token poem `4,032` tokens from prompt end — `2×` outside `W_loc=2048` and `100%` inside the RoPE-free `NoPE` slot bank). Beyond bank saturation ($T > W_{\text{loc}} + M$), Landmark Salience traces a smooth rate-distortion curve (`39.17% -> 12.44% -> 3.49% -> 1.84%` across `8K -> 128K`) while maintaining flat **`12,772 MiB`** VRAM (`1M+` context without OOM)
- **Zero-Retraining Elastic Bank Scaling (`--mes-cap`) & 36-SM BF16 Tensor-Core Acceleration (`v0.4.1`)**:
  - Scaling only the runtime slot budget $M$ with the exact same `10.80 MiB` `mes_kv.safetensors` (`0` retraining) extends `100%` non-periodic real-corpus Passkey NIAH (`[0.1, 0.5, 0.9]` depths) linearly along $T_{100\%} \approx 2.0 \times M$:
    - `M=4,096` (`12.07 GB` alloc): `2K / 4K / 8K` **`100.0% (9/9)`**
    - `M=8,192` (`12.42 GB` alloc): **`16K` `100.0% (3/3)`** (`56.1s -> 9.9s`, **`5.7×` faster**)
    - `M=16,384` (`12.93 GB` alloc, less VRAM than `64K` QSA BF16): **`32K` `100.0% (3/3)`** (`278.2s -> 23.0–24.1s`, **`11.5×–12.1×` faster**) + **`OpenAI MRCR 8k_16k` recovers from `39.17%` to `100.00% (3/3)`**
    - `M=32,768` (`13.94 GB` alloc / `15,045 MiB` live VRAM): **`64K` `100.0% (3/3)`** (`57.4–59.2s`)
    - `M=49,152` (`14.96 GB` alloc / `15,727 MiB` live VRAM): **`96K (98,304 tok)` `100.0% (3/3)`** (`112.7–115.0s` on a single 16 GB RTX 5060 Ti)

## Notes & Limitations

- Context length defaults to `65,536` tokens and scales up to `1,048,576`. On a 16 GB RTX 5060 Ti, VRAM-resident KV supports up to ~128K in `bf16` and ~256K in `q8`; longer contexts automatically spill to pinned host memory (`q8-host`).
- Standard sampling (`1 <= top_k <= 64`, default `top_k=20`) uses 576-candidate Coarse-to-Fine + exact S8_K rescoring, and automatically switches to full 248,320-vocab exact S8_K logits when `top_k=0`, `top_k > 64`, `presence_penalty` / `frequency_penalty` / `logit_bias` / `logprobs`, or `QWENLING_LM=exact` is active.
- Server `response_format` supports `{"type": "text"}`, `{"type": "json_object"}`, and `{"type": "json_schema", "json_schema": ...}` (injects prefix-cached JSON Schema instructions on `/v1/chat/completions`, validates generated JSON recursively against Draft-07 / Draft 2020-12 keywords with deferred SSE streaming validation, and returns HTTP `400 Bad Request` on mismatch).

## License

[MIT License](LICENSE)
