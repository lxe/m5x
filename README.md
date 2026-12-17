# m5x — Bare-Metal Rust + Metal 4.1 NAX Engine for Mistral 5 on Apple M5 Ultra

`m5x` is a native Rust + Objective-C++ + Metal 4.1 inference engine and OpenAI/Anthropic/WebUI server built specifically for **Mistral 5** (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Flash-422B-A24B-Preview`) on **Apple M5 Ultra** (512 GiB unified memory, 80-core GPU, Metal 4.1 NAX).

## Architecture Highlights

- **Exact Mistral 5 (`mistral_large5`) Architecture:**
  - **Wide Residual (`num_residuals=3, max_forget=0.1`):** Fused `wide_write_read_norm` Metal kernel with per-sublayer read/write/retention logits.
  - **Gated DeltaProduct (GDP, `num_householder=3`):** Causal depthwise conv1d (`K=4`) + SiLU, FP32 log-decay (`softplus` + Flash `-20.0` lower bound), FP32 beta sigmoid, register-resident zero-barrier Householder-3 recurrence (`S[H, 64, 128]` FP32), and Mamba2 gated RMSNorm (`rmsnorm(o * silu(gate)) * w`).
  - **DSA Sparse MQA (NoPE, `n_kv_heads=1, head_dim=256`):** Split-KV Flash-Decoding + Lightning Indexer (`LayerNorm` + ReLU scores + deterministic 4-pass radix top-2048 selection when `seq_len > 2048`).
  - **Shortcut Latent MoE (512 experts, top-10, `routed_scale=3.16`):** Non-gated clamped Squared-ReLU (`relu(bf16(16 * tanh(x/16)))^2`), native MXFP4 routed experts decoded via branchless ALU FP4 E2M1 + `uint` 8-weight coalesced loads, 4-SG Split-K `M=1` fused reduce, zero-spill `template<CNT>` (`1..6`) indirect unique-expert deduplication (`M=2..12`), **full Shortcut MoE + Mixer (GDP/DSA) concurrency** inside `MTLDispatchTypeConcurrent`, and Metal 4.1 NAX grouped GEMM prefill (`M>=13`).
  - **Single-CB GPU-Chained Adaptive MTP + ReplaySSM:** FP32 `rep_k` bit-exact ReplaySSM rollback/commit fused with MTP KV ingest, hidden copy, and `K`-step GPU-chained drafting in **1 single Metal command buffer** (zero per-draft CPU/GPU syncs!), online-softmax confidence + monotone EMA expected-tok/s draft-length optimizer, 65K QH4 draft shortlist (`--shortlist-len`), 4-slot longest-suffix context copy drafter, and **100% lossless Leviathan/Chen stochastic rejection sampling** for `T > 0` (`temperature=1.0, top_p=1.0, min_p=0.005`).
  - **Exact Tekken v15 Tokenizer & Chat Protocol:** Verified token-for-token against `mistral-common` (supports `reasoning_effort: low/high/max`, `[THINK]...[/THINK]` splitting, `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[ARGS]`/`[TOOL_RESULTS]`).
- **On-GPU Load-Time Precision Modes (No Pre-Quantized Checkpoints Needed):**
  - Default (**Lossless**): Exact native BF16 dense/LM-head + native MXFP4 routed experts + FP32 GDP state + BF16 DSA KV.
  - `--quant-dense q8` (**Zero-Visible-Loss Sweet Spot**): On-GPU `Q8_0` (8.5 bpw) dense + LM head, native MXFP4 MoE. Eliminates Apple GPU DVFS streaming clock drop on `M=1`, yields character-identical output to lossless, and reaches **141–163 tok/s** on Nano and **55–63 tok/s** on Flash.
  - `--fast`: On-GPU Hadamard-32 Lloyd-Max `QH4` (4.5 bpw) dense + LM head, native MXFP4 MoE (**140 tok/s** M=1 / **153 tok/s** MTP on Nano; **53 tok/s** M=1 / **67 tok/s** MTP on Flash).
  - `--turbo`: `QH4` dense + LM head + `QH25` (`w1=QH2, w2=QH3`) MoE on Flash / `QH3` MoE on Nano + Verify-Consensus Swift routing (`0.90`). Shrinks Flash 422B to **161 GiB** at **83–90 tok/s** and pushes Nano 95B (`44 GiB`) to **162–187 tok/s** (and **163 tok/s** stochastic!).

## Measured Apple M5 Ultra Benchmarks (512 GiB, 80-Core Metal 4.1)

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 40 blocks, D=3072)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | MTP (live / stochastic) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 57.5 GiB | 6.9s | 3,427 tok/s | 35.4 tok/s | 104.8 tok/s | **121.9 tok/s** | 0.000 |
| **`--quant-dense q8`** | 53.8 GiB | 6.8s | 3,418 tok/s | 112.0 tok/s | **140.8 tok/s** | **162.9 tok/s** | **0.091** |
| **`--fast`** (`QH4` dense + MXFP4) | 51.8 GiB | 6.9s | 3,377 tok/s | **139.7 tok/s** | 153.1 tok/s | 153+ tok/s | 0.622 |
| **`--turbo`** (`QH4` + `QH3` + Swift) | **44.0 GiB** | 9.3s | 3,347 tok/s | 136.8 tok/s | **162.1 tok/s** | **186.8 tok/s** code / **163.2 tok/s** (`T=1.0`) | 0.677 |

- **Verified:** Gate 1 3-way batch invariance (`M=1x16` vs `M=4x4` vs `M=16x1`, `max_diff=0.22–0.23`), Gate 2 Serial vs `MTP+ReplaySSM` greedy parity, exact 2,766-token sparse DSA needle retrieval (`3,062 tok/s` prefill, `+0.46 ms` sparse indexer overhead), and **163.2 tok/s** lossless stochastic MTP at `T=1.0, min_p=0.005`.

### Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`, 52 blocks, D=5632)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | MTP (live / stochastic) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 240.3 GiB | 27.7s | 1,214 tok/s | 11.3 tok/s | 39.7 tok/s | **42.7+ tok/s** | 0.000 |
| **`--quant-dense q8`** | 227.3 GiB | 27.2s | 1,229 tok/s | 35.0 tok/s | **55.2 tok/s** | **62.5 tok/s** (`64/64` exact) | **0.251** |
| **`--fast`** (`QH4` dense + MXFP4) | 220.3 GiB | 27.1s | 1,220 tok/s | **53.0 tok/s** | 67.2 tok/s | 67+ tok/s | 0.399 |
| **`--turbo`** (`QH4` + `QH25` + Swift) | **161.2 GiB** | 36.2s | **1,239 tok/s** | **53.0 tok/s** | **89.8 tok/s** | **83.1 tok/s** code / **83.7 tok/s** (`T=1.0`) | 0.988 |

- **Verified:** `Q8_0` passes 64/64 bit-exact Serial vs `MTP+ReplaySSM` parity and produces 100% character-identical output to Lossless BF16; `--turbo` hits **89.8 tok/s** on the 2K benchmark (`+81%` vs v1) and **83.7 tok/s** stochastic MTP (`T=1.0, min_p=0.005`), plus multi-turn prefix cache hits and native OpenAI `tool_calls`.

## Build & Quick Start

```bash
ulimit -n 8192
cd ~/m5x && cargo build --release

# Serve Mistral 5 Flash 422B (fastest --turbo: 161 GiB, 83-90 tok/s)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 --turbo \
  serve --host 0.0.0.0 --port 8080

# Serve Mistral 5 Flash 422B (zero-visible-loss Q8_0 + native MXFP4, 55-63 tok/s)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 --quant-dense q8 \
  serve --host 0.0.0.0 --port 8080

# Serve Mistral 5 Nano 95B (fastest --turbo: 44 GiB, 162-187 tok/s)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 65536 --turbo \
  serve --host 0.0.0.0 --port 8080

# Run verification / benchmarks
./target/release/m5x --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview verify
./target/release/m5x --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview --turbo bench
```

## HTTP Endpoints

- `GET /` — Embedded llama.cpp WebUI
- `GET /health`, `/props`, `/slots`, `/v1/models`
- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming, `reasoning_effort`, `reasoning_content` split, `tools`/`tool_calls`, prefix caching, `timings`)
- `POST /v1/responses` — OpenAI Responses API
- `POST /v1/messages` — Anthropic Messages API (`thinking` + `text` + `tool_use`)
