# m5x — Bare-Metal Rust + Metal 4.1 NAX Engine for Mistral 5 on Apple M5 Ultra

`m5x` is a native Rust + Objective-C++ + Metal 4.1 inference engine and OpenAI/Anthropic/WebUI server built specifically for **Mistral 5** (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Flash-422B-A24B-Preview`) on **Apple M5 Ultra** (512 GiB unified memory, 80-core GPU, Metal 4.1 NAX).

## Architecture Highlights

- **Exact Mistral 5 (`mistral_large5`) Architecture:**
  - **Wide Residual (`num_residuals=3, max_forget=0.1`):** Fused `wide_write_read_norm` Metal kernel with per-sublayer read/write/retention logits.
  - **Gated DeltaProduct (GDP, `num_householder=3`):** Causal depthwise conv1d (`K=4`) + SiLU, FP32 log-decay (`softplus` + Flash `-20.0` lower bound), FP32 beta sigmoid, register-resident zero-barrier Householder-3 recurrence (`S[H, 64, 128]` FP32), and Mamba2 gated RMSNorm (`rmsnorm(o * silu(gate)) * w`).
  - **DSA Sparse MQA (NoPE, `n_kv_heads=1, head_dim=256`):** Metal 4.1 NAX `16×32×32` tensor-core prefill attention (`M >= 13`, dense & sparse, zero `part_O` partials, fused `fwht32_lane4` epilogue), Split-KV Flash-Decoding (`M <= 12`), register-resident multi-query Lightning Indexer (`dsa_idx_score_multi`, `M×` less DRAM traffic + deterministic 4-pass radix top-2048 selection when `seq_len > 2048`), and optional per-token symmetric INT8 KV & indexer cache (`--kv-int8`, 2× smaller KV/snapshots).
  - **Shortcut Latent MoE (512 experts, top-10, `routed_scale=3.16`):** Non-gated clamped Squared-ReLU (`relu(bf16(16 * tanh(x/16)))^2`), zero-spill `template<M_STATIC>` router gate, 256-thread parallel bucket/tile sort, direct FP16 `half4` rotated activations (`2×` Apple M5 FP16 ALU throughput on `QH2`/`QH3`), native MXFP4 routed experts decoded via branchless ALU FP4 E2M1 + `uint` 8-weight coalesced loads, 4-SG Split-K `M=1` fused reduce, zero-spill `template<CNT>` (`1..6`) indirect unique-expert deduplication (`M=2..12`), **full Shortcut MoE + Mixer (GDP/DSA) concurrency** inside `MTLDispatchTypeConcurrent`, and Metal 4.1 NAX grouped GEMM prefill (`M>=13`).
  - **Single-CB GPU-Chained Adaptive MTP + ReplaySSM + Shadow-SAM:** FP32 `rep_k` bit-exact ReplaySSM rollback/commit fused with `kv_only` MTP KV ingest (skips unused DSA/MoE during ingest), hidden copy, top-2048 indexer reuse, and `K`-step GPU-chained drafting in **1 single Metal command buffer** (zero per-draft CPU/GPU syncs!), **Coupled Gumbel-Max + `min_p` on-GPU stochastic MTP** (single-CB `T > 0` speculative decoding with zero CPU 262K-logit scans), 65K QH4 draft shortlist (`--shortlist-len`), true `O(N)` **Suffix Automaton (`ShadowSam`)** with lazy JSON-escaped & `+`-diff shadow views and **wide verify up to `M=32`** for 220–263+ tok/s verbatim code editing, plus pinned **multi-anchor prompt-boundary prefix checkpoints** (`[/AVAILABLE_TOOLS]` / `[/SYSTEM_PROMPT]`).
  - **Exact Tekken v15 Tokenizer & Chat Protocol:** Verified token-for-token against `mistral-common` (supports `reasoning_effort: low/high/max`, `[THINK]...[/THINK]` splitting, `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[ARGS]`/`[TOOL_RESULTS]`).
- **On-GPU Load-Time Precision Modes (No Pre-Quantized Checkpoints Needed):**
  - Default (**Lossless**): Exact native BF16 dense/LM-head + native MXFP4 routed experts + FP32 GDP state + BF16 DSA KV.
  - `--quant-dense q8` (**Zero-Visible-Loss Sweet Spot**): On-GPU `Q8_0` (8.5 bpw) dense + **zero-extra-VRAM bit-plane screened `Q80P` LM head** (`0.000` error exact survivor rescore) + native MXFP4 MoE. Eliminates Apple GPU DVFS streaming clock drop on `M=1`, passes 64/64 bit-exact parity, and reaches **140–173 tok/s** on Nano and **57–63 tok/s** on Flash.
  - `--fast`: On-GPU Hadamard-32 Lloyd-Max `QH4` (4.5 bpw) dense + LM head, native MXFP4 MoE (**140 tok/s** M=1 / **159 tok/s** MTP on Nano; **53 tok/s** M=1 / **74 tok/s** MTP on Flash).
  - `--turbo`: `QH4` dense + LM head + `QH25` (`w1=QH2, w2=QH3`) MoE on Flash / `QH3` MoE on Nano + Verify-Consensus Swift routing (`0.90`). Shrinks Flash 422B to **161 GiB** at **86–91 tok/s** (**1,447 tok/s** prefill) and pushes Nano 95B (`44 GiB`) to **160–197 tok/s** (**4,380 tok/s** prefill, **162–169 tok/s** stochastic, **220–263 tok/s** verbatim edits!).
  - `--kv-int8`: Optional per-token symmetric INT8 DSA & MTP KV + Lightning Indexer cache (halves KV & prefix-snapshot footprint; verified on 4.4K sparse needle retrieval).

## Measured Apple M5 Ultra Benchmarks (512 GiB, 80-Core Metal 4.1)

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 40 blocks, D=3072)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | MTP (live / stochastic / 4K) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 57.5 GiB | 6.7s | **4,549 tok/s** | 34.8 tok/s | **111.9 tok/s** (`3.22×`) | **124.7 tok/s** verify | 0.000 |
| **`--quant-dense q8`** (`Q80P`) | 53.9 GiB | 6.8s | **4,529 tok/s** | 107.3 tok/s | **139.9 tok/s** | **161.6 tok/s** (`64/64` exact) / **172.6 tok/s** 4.4K | **0.091** |
| **`--fast`** (`QH4` + MXFP4) | 51.9 GiB | 6.7s | **4,466 tok/s** | **139.6 tok/s** | **158.8 tok/s** | 159+ tok/s | 0.622 |
| **`--turbo`** (`QH4` + `QH3` + Swift) | **44.0 GiB** | 8.9s | **4,380 tok/s** | 136.5 tok/s | **160.4–172.4 tok/s** | **186.7 tok/s** code / **196.8 tok/s** verify / **161.8–169.0 tok/s** (`T=1.0`) | 0.677 |
| **`--turbo --kv-int8`** | **43.7 GiB** | 9.1s | 4,150 tok/s | 136.4 tok/s | **187.3 tok/s** | **171.1 tok/s** 4K sparse | — |

- **Verified:** Gate 1 3-way batch invariance (`M=1x16` vs `M=4x4` vs `M=16x1` NAX DSA, `max_diff=0.148–0.179`), Gate 2 64/64 bit-exact `Q8_0`/`Q80P` parity, 4,431-token sparse DSA needle retrieval (`4,081 tok/s` NAX DSA prefill, 100% exact extraction in both BF16 KV and `--kv-int8`), **221–263 tok/s** Shadow-SAM wide-verify (`M<=32`) verbatim JSON code editing, and **161.8–169.0 tok/s** single-CB Gumbel-Max stochastic MTP (`T=1.0, min_p=0.005`).

### Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`, 52 blocks, D=5632)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | MTP (live / stochastic / 4K) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 240.3 GiB | 27.7s | 1,214+ tok/s | 11.3 tok/s | 39.7+ tok/s | 42.7+ tok/s | 0.000 |
| **`--quant-dense q8`** (`Q80P`) | 227.4 GiB | 27.2s | **1,416 tok/s** | **36.1 tok/s** | **56.7 tok/s** (`1.57×`) | **59.3–63.2 tok/s** (`37.1` M=1 verify) | **0.251** |
| **`--fast`** (`QH4` + MXFP4) | 220.4 GiB | 27.1s | **1,404 tok/s** | **53.1 tok/s** | **73.8 tok/s** (`1.39×`) | 74+ tok/s | 0.399 |
| **`--turbo`** (`QH4` + `QH25` + Swift) | **161.3 GiB** | 36.1s | **1,447 tok/s** | **53.1 tok/s** | **90.8 tok/s** (`1.71×`) | **86.4 tok/s** code / **86.2 tok/s** (`T=1.0`) / **1,385 tok/s** 4K prefill | 0.988 |
| **`--turbo --kv-int8`** | **160.8 GiB** | 36.1s | 1,284 tok/s (4K) | 52.5 tok/s (4K) | — | **80.0 tok/s** 4K sparse (`1.52×`) | — |

- **Verified:** `Q8_0` (`Q80P`) achieves **+15.2%** prefill (`1,416 tok/s`) and **36.1–37.1 tok/s** M=1; `--fast` jumps to **73.8 tok/s** (+9.8% over v2); `--turbo` hits **1,447 tok/s** 2K prefill (**+16.8%** vs v2), **1,385 tok/s** 4K sparse NAX DSA prefill, **90.8 tok/s** 2K MTP (`2.42 tok/step`, `1.71×`), **86.4 tok/s** coding, and **86.2 tok/s** single-CB stochastic MTP (`T=1.0, min_p=0.005`), plus pinned multi-anchor prefix caching and native OpenAI `tool_calls`.

## Build & Quick Start

```bash
ulimit -n 8192
cd ~/m5x && cargo build --release

# Serve Mistral 5 Flash 422B (fastest --turbo: 161 GiB, 86-91 tok/s, 1,447 tok/s prefill)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 --turbo \
  serve --host 0.0.0.0 --port 8080

# Optional: add --kv-int8 for 2x smaller DSA/MTP KV & prefix snapshots on long contexts

# Serve Mistral 5 Flash 422B (zero-visible-loss Q8_0/Q80P + native MXFP4, 57-63 tok/s)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 --quant-dense q8 \
  serve --host 0.0.0.0 --port 8080

# Serve Mistral 5 Nano 95B (fastest --turbo: 44 GiB, 160-197 tok/s, 4,380 tok/s prefill)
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
