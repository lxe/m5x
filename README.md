# m5x — Bare-Metal Rust + Metal 4.1 NAX Engine for Mistral 5 on Apple M5 Ultra

`m5x` is a native Rust + Objective-C++ + Metal 4.1 inference engine and OpenAI/Anthropic/WebUI server built specifically for **Mistral 5** (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Flash-422B-A24B-Preview`) on **Apple M5 Ultra** (512 GiB unified memory, 80-core GPU, Metal 4.1 NAX).

## Architecture Highlights

- **Exact Mistral 5 (`mistral_large5`) Architecture:**
  - **Wide Residual (`num_residuals=3, max_forget=0.1`):** Fused `wide_write_read_norm` Metal kernel with per-sublayer read/write/retention logits.
  - **Gated DeltaProduct (GDP, `num_householder=3`):** Causal depthwise conv1d (`K=4`) + SiLU, FP32 log-decay (`softplus` + Flash `-20.0` lower bound), FP32 beta sigmoid, register-resident zero-barrier Householder-3 recurrence (`S[H, 64, 128]` FP32), and Mamba2 gated RMSNorm (`rmsnorm(o * silu(gate)) * w`).
  - **DSA Sparse MQA (NoPE, `n_kv_heads=1, head_dim=256`):** Split-KV Flash-Decoding + Lightning Indexer (`LayerNorm` + ReLU scores + deterministic 4-pass radix top-2048 selection when `seq_len > 2048`).
  - **Shortcut Latent MoE (512 experts, top-10, `routed_scale=3.16`):** Non-gated clamped Squared-ReLU (`relu(bf16(16 * tanh(x/16)))^2`), native MXFP4 routed experts decoded via branchless ALU FP4 E2M1 + `uint` 8-weight coalesced loads, 4-SG Split-K `M=1` fused reduce, indirect unique-expert deduplication (`M=2..12`), and Metal 4.1 NAX grouped GEMM prefill (`M>=13`).
  - **Native 3-Token MTP + ReplaySSM:** FP32 `rep_k` bit-exact ReplaySSM rollback/commit fused with MTP KV ingest and hidden seeding in 1 command buffer, 65K QH4 draft shortlist, n-gram copy drafter, and **100% lossless Leviathan/Chen stochastic rejection sampling** for `T > 0` (`temperature=1.0, top_p=1.0, min_p=0.005`).
  - **Exact Tekken v15 Tokenizer & Chat Protocol:** Verified token-for-token against `mistral-common` (supports `reasoning_effort: low/high/max`, `[THINK]...[/THINK]` splitting, `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[ARGS]`/`[TOOL_RESULTS]`).
- **On-GPU Load-Time Precision Modes (No Pre-Quantized Checkpoints Needed):**
  - Default (**Lossless**): Exact native BF16 dense/LM-head + native MXFP4 routed experts + FP32 GDP state + BF16 DSA KV.
  - `--quant-dense q8` (**Recommended Speed/Quality Sweet Spot**): On-GPU `Q8_0` (8.5 bpw) dense + LM head, native MXFP4 MoE. Eliminates Apple GPU DVFS streaming clock drop on `M=1`, yields character-identical output to lossless, and reaches **143 tok/s** on Nano and **55–63 tok/s** on Flash.
  - `--fast`: On-GPU Hadamard-32 Lloyd-Max `QH4` (4.5 bpw) dense + LM head, native MXFP4 MoE.
  - `--turbo`: `QH4` dense + LM head + `QH3` (3.5 bpw) MoE + Verify-Consensus Swift routing (`0.90`). Shrinks Flash 422B to **160 GiB** at **~60 tok/s**.

## Measured Apple M5 Ultra Benchmarks (512 GiB, 80-Core Metal 4.1)

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 40 blocks, D=3072)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | MTP (live) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 56.9 GiB | 6.4s | 3,390 tok/s | 34.5 tok/s | 96.2 tok/s | **122.5 tok/s** | 0.000 |
| **`--quant-dense q8`** | 53.2 GiB | 6.5s | 3,381 tok/s | 102.5 tok/s | **122.5 tok/s** | **143.2 tok/s** (`173` API) | **0.091** |
| **`--fast`** (`QH4` dense) | 51.2 GiB | 6.5s | 3,348 tok/s | **112.6 tok/s** | 107.1 tok/s | 129.3 tok/s | 0.622 |
| **`--fast --moe-quant qh3`** | 43.3 GiB | 8.6s | 3,314 tok/s | 91.8 tok/s | 122.7 tok/s | 132.2 tok/s | 0.677 |

- **Verified:** 100% bit-for-bit greedy parity (96/96 tokens) between Serial `M=1` and `MTP+ReplaySSM`; exact 2,766-token sparse DSA needle retrieval (`3,062 tok/s` prefill, `+0.46 ms` sparse indexer overhead); `85.9 tok/s` lossless stochastic MTP at `T=1.0, min_p=0.005`.

### Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`, 52 blocks, D=5632)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | MTP (live) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 239.4 GiB | 27.4s | 1,202 tok/s | 11.8 tok/s | 33.8 tok/s | **42.7 tok/s** | 0.000 |
| **`--quant-dense q8`** | 226.4 GiB | 27.4s | 1,217 tok/s | 34.7 tok/s | 40.0 tok/s | **54.8–63.3 tok/s** | **0.251** |
| **`--fast`** (`QH4` dense) | 219.4 GiB | 27.1s | 1,211 tok/s | **42.2 tok/s** | 39.6 tok/s | 48.9 tok/s | 0.399 |
| **`--turbo`** (`QH4`+`QH3`+Swift) | **160.3 GiB** | 36.4s | **1,242 tok/s** | 36.9 tok/s | **49.6 tok/s** | **59.9 tok/s** | 0.988 |

- **Verified:** `Q8_0` produces 100% character-identical output to Lossless BF16; `45.4 tok/s` stochastic MTP (`T=1.0, min_p=0.005`); multi-turn prefix cache hits (`cached_tokens` restore); native OpenAI `tool_calls` at `63.3 tok/s`.

## Build & Quick Start

```bash
ulimit -n 8192
cd ~/m5x && cargo build --release

# Serve Mistral 5 Flash 422B (zero-visible-loss Q8_0 + native MXFP4, ~55-63 tok/s)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 --quant-dense q8 \
  serve --host 0.0.0.0 --port 8080

# Serve Mistral 5 Flash 422B (100% exact native BF16 + MXFP4 lossless)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 \
  serve --host 0.0.0.0 --port 8080

# Serve Mistral 5 Nano 95B (~143-173 tok/s)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 65536 --quant-dense q8 \
  serve --host 0.0.0.0 --port 8080

# Run verification / benchmarks
./target/release/m5x --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview verify
./target/release/m5x --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview --quant-dense q8 bench
```

## HTTP Endpoints

- `GET /` — Embedded llama.cpp WebUI
- `GET /health`, `/props`, `/slots`, `/v1/models`
- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming, `reasoning_effort`, `reasoning_content` split, `tools`/`tool_calls`, prefix caching, `timings`)
- `POST /v1/responses` — OpenAI Responses API
- `POST /v1/messages` — Anthropic Messages API (`thinking` + `text` + `tool_use`)
