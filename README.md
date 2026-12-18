# m5x — Bare-Metal Rust + Metal 4.1 NAX Engine for Mistral 5 on Apple M5 Ultra

`m5x` is a native Rust + Objective-C++ + Metal 4.1 inference engine and OpenAI/Anthropic/WebUI server built specifically for **Mistral 5** (`mistralai/NemoChonk-Nano-95B-A7B-Preview` and `mistralai/NemoChonk-Flash-422B-A24B-Preview`) on **Apple M5 Ultra** (512 GiB unified memory, 80-core GPU, Metal 4.1 NAX).

## Architecture Highlights

- **Exact Mistral 5 (`mistral_large5`) Architecture:**
  - **Wide Residual (`num_residuals=3, max_forget=0.1`):** Fused `wide_write_read_norm` Metal kernel with per-sublayer read/write/retention logits.
  - **Layer-Wise Fused GDP Megakernel (`gdp_fused_core_decode`, `num_householder=3`):** Fuses causal depthwise conv1d (`K=4`) + SiLU in pure on-chip SMEM (`16.9 KB`, zero `qkv_gate` DRAM round-trip), FP32 log-decay (`softplus` + Flash `-20.0` lower bound), FP32 beta sigmoid, register-resident Householder-3 recurrence (`S[H, 64, 128]` FP32), AND inline Mamba2 gated RMSNorm + `fwht32_lane4` into **1 single dispatch** (`M <= 12`), eliminating **-64 barriers/step on Nano / -80 barriers/step on Flash**.
  - **DSA Sparse MQA (NoPE, `n_kv_heads=1, head_dim=256`):** Metal 4.1 NAX `16×32×32` tensor-core prefill & wide-verify attention (`M >= 13`, dense & sparse, ALL KV formats, zero `part_O` partials, fused `fwht32_lane4`/`fwht32_lane8` epilogue), Split-KV Flash-Decoding (`M <= 12`), register-resident multi-query Lightning Indexer (`dsa_idx_score_multi`, `M×` less DRAM traffic + deterministic 4-pass radix top-2048 selection when `seq_len > 2048`), and **zero-barrier register-resident Hadamard-256 (`fwht256_lane8`) compressed KV caches** (`--kv k8v5`: `Q8_0` K + `Q5_1` V = `464 B/tok`, **2.21× smaller than BF16** & **2.32× lower RMSE than unrotated INT8**; `--kv qh4`: Hadamard-256 Gaussian Lloyd-Max 4-bit = `288 B/tok`, **3.56× smaller than BF16**; plus `--kv int8`).
  - **Shortcut Latent MoE (512 experts, top-10, `routed_scale=3.16`):** Fused `w1 + clamped_relu2` (`q8_gemv_relu2` & `qh4_gemv_relu2_h32` for `N >= 8192`), zero-spill `template<M_STATIC>` router gate, 256-thread parallel bucket/tile sort, direct FP16 `half4` rotated activations (`2×` Apple M5 FP16 ALU throughput on `QH2`/`QH3`), selective **variance-preserving `UNSHRINK` scale correction** (`sqrt(ww/wr)` on `QH4`/`QH3` cuts logit RMSE by **7.0–7.8%** with zero decode overhead while keeping `QH2` pure MMSE), native MXFP4 routed experts via branchless ALU FP4 E2M1 + `uint` 8-weight coalesced loads, 4-SG Split-K `M=1` fused reduce, zero-spill `template<CNT>` (`1..6`) indirect unique-expert deduplication (`M=2..12`), **full Shortcut MoE + Mixer (GDP/DSA) concurrency** inside `MTLDispatchTypeConcurrent`, **Distance-Decaying `SafeHighK`** asymmetric draft routing (`--safe-draft-k 104` on Nano / `103` on Flash: anchor `m=0` is ALWAYS 100% exact Top-10 with zero KV poisoning, while drafts `m>=1` reuse every anchor/union expert for FREE!), and Metal 4.1 NAX grouped GEMM (`M >= 13`).
  - **Single-CB GPU-Chained MTP + 9-Bin Continuous Bayesian Confidence Calibration + Constant-`B` 2-Branch Speculative Tree + ReplaySSM:** FP32 `rep_k` bit-exact ReplaySSM rollback/commit fused with `kv_only` MTP KV ingest, hidden copy, top-2048 indexer reuse, and `K`-step GPU-chained drafting in **1 single Metal command buffer** (zero per-draft CPU/GPU syncs), **9-bin fine-edge continuous Bayesian confidence-calibrated MTP trimmer** (`0.30..0.995` bins with stated-probability shrinkage + stale-window probing when joint acceptance `>= 0.85`), **Coupled Gumbel-Max + `min_p` on-GPU stochastic MTP** (single-CB `T > 0` speculative decoding with zero CPU 262K-logit scans), **Constant-`B` Adaptive 2-Branch Speculative Tree** (exploiting Mistral 5 NoPE + SMEM GDP replay to verify `[d0 -> d1]` and runner-up `[r0]` simultaneously inside `M = 4` whenever top-2 margin is uncertain — 64/64 bit-exact on `--fast`), 65K QH4 draft shortlist (`--shortlist-len`), plus pinned **multi-anchor prompt-boundary prefix checkpoints** (`[/AVAILABLE_TOOLS]` / `[/SYSTEM_PROMPT]`).
  - **Burst Speculative Editing (`M <= 128` NAX Verify + Dual-Order 3/8-gram Index + OpenAI `prediction` buffers, ON by default):** Zero-allocation flat **dual-order 3-gram + 8-gram** index (`src/burst.rs`, preventing common trigrams from evicting long-range file matches in 16K–64K contexts) with warm forward-cursor re-locking (`+16` forward-window boost in `[cursor, cursor + 512]` across multi-hunk edits), **online `hist_rate` bucket gating** (eliminates false bursts during `[THINK]` prose), AIMD adaptive burst sizing (`63 → 127` tokens verified in a single Metal 4.1 NAX pass), hybrid inline MTP + lookup extension (`extend_neural_draft`), lazy 32K JSON-escaped & unified-diff (`+` / ` `) shadow views, degree `0..3` polynomial numeric progression drafter (Tekken v15 consecutive digits `1048..=1057`), and OpenAI `prediction` buffers (`{"type": "content", "content": "..."}`). Delivers **857 tok/s** (`T=0`) / **826 tok/s** (`T=1.0`) full multi-hunk Rust file editing on Nano 95B (**675 tok/s** JSON `write_file`) and **353–371 tok/s** on Flash 422B (**330 tok/s** JSON `write_file`) with 100% lossless target verification!
  - **Exact Tekken v15 Tokenizer & Chat Protocol:** Verified token-for-token against `mistral-common` (supports `reasoning_effort: low/high/max`, `[THINK]...[/THINK]` splitting, `[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[ARGS]`/`[TOOL_RESULTS]`).
- **On-GPU Load-Time Precision Modes (No Pre-Quantized Checkpoints Needed):**
  - Default (**Lossless**): Exact native BF16 dense/LM-head + native MXFP4 routed experts + FP32 GDP state + BF16 DSA KV.
  - `--quant-dense q8` (**Zero-Visible-Loss Sweet Spot**): On-GPU `Q8_0` (8.5 bpw) dense + **zero-extra-VRAM bit-plane screened `Q80P` LM head** (`0.000` error exact survivor rescore) + native MXFP4 MoE (**159.8–175.4 tok/s** on Nano, **55.7–59.8 tok/s** on Flash).
  - `--fast`: On-GPU Hadamard-32 Lloyd-Max `QH4` (4.5 bpw) dense + LM head, native MXFP4 MoE (**145.7 tok/s** M=1 / **173.5–189.1 tok/s** MTP on Nano with 64/64 exact parity; **54.3 tok/s** M=1 / **75.0 tok/s** MTP on Flash).
  - `--turbo`: `QH4` dense + LM head + `QH25` (`w1=QH2, w2=QH3`) MoE + `--safe-draft-k 103` on Flash / `QH3` MoE + `--safe-draft-k 104` on Nano (100% exact Top-10 anchor!). Shrinks Flash 422B to **162 GiB** at **89.4–100.5 tok/s** (**353–371 tok/s** file edits, **1,449 tok/s** prefill) and pushes Nano 95B (`44 GiB`) to **189.6–205.3 tok/s** (**857 tok/s** file edits, **4,397 tok/s** prefill).
  - `--kv <bf16|int8|k8v5|qh4>`: Optional compressed DSA & MTP KV + Lightning Indexer cache (all run at full Metal 4.1 NAX prefill speed!): `k8v5` (Hadamard-256 `Q8_0` K + `Q5_1` V, **2.21× smaller** than BF16, **2.32× lower logit RMSE** than unrotated `int8`, `0.108` RMSE vs `0.251`), `qh4` (Hadamard-256 Gaussian Lloyd-Max 4-bit, **3.56× smaller** than BF16, `192.4 tok/s` Nano 2K MTP), or `int8` (`--kv-int8` alias).

## Measured Apple M5 Ultra Benchmarks (512 GiB, 80-Core Metal 4.1)

### Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, 40 blocks, D=3072)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | Live / Coding / File Edit (`1,600` tok) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 57.5 GiB | 6.7s | **4,549 tok/s** | 34.8 tok/s | **111.9 tok/s** (`3.22×`) | **124.7 tok/s** verify | 0.000 |
| **`--quant-dense q8`** (`Q80P`) | 53.9 GiB | 6.7s | **4,522 tok/s** | **110.9 tok/s** | **159.8 tok/s** (`1.44×`) | **175.4 tok/s** verify | **0.091** |
| **`--fast`** (`QH4` + MXFP4) | 51.9 GiB | 6.7s | **4,468 tok/s** | **145.7 tok/s** | **173.5 tok/s** (`2.29 tok/step`) | **189.1 tok/s** verify (`64/64` bit-exact!) | 0.622 |
| **`--turbo`** (`QH4` + `QH3` + `SafeK=104`) | **44.3 GiB** | 9.0s | **4,397 tok/s** | **141.4 tok/s** | **189.6 tok/s** (`192.4` `--kv qh4`) | **205.3 tok/s** code / **166.4 tok/s** (`T=1.0`) / **857.4 tok/s** file edit (`T=0`) / **826.3 tok/s** file edit (`T=1.0`) / **675.4 tok/s** JSON `write_file` | 0.677 |

- **Verified:** Gate 1 3-way batch invariance (`M=1x16` vs `M=4x4` vs `M=16x1` NAX DSA), Gate 2 **64/64 exact bit-for-bit parity** on `--fast` with GDP megakernel + Constant-`B` 2-Branch Tree + Burst Edit active, 4,555-token sparse DSA needle retrieval (`3,974 tok/s` NAX prefill, `231.5 tok/s` decode, 100% exact passcode extraction), and **857.4 tok/s** (`T=0`) / **826.3 tok/s** (`T=1.0, min_p=0.005`) full multi-hunk Rust file editing (`95.7–99.9%` burst acceptance at `M<=128`).

### Mistral 5 Flash (`NemoChonk-Flash-422B-A24B-Preview`, 52 blocks, D=5632)

| Mode | Pinned GPU | Load | Prefill (2K) | M=1 Decode | MTP (2K bench) | Live / Coding / File Edit (`1,600` tok) | 262K Logit RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Lossless** (default) | 240.3 GiB | 27.7s | 1,214+ tok/s | 11.3 tok/s | 39.7+ tok/s | 42.7+ tok/s | 0.000 |
| **`--quant-dense q8`** (`Q80P`) | 227.4 GiB | 27.1s | **1,416 tok/s** | **36.4 tok/s** | **55.7 tok/s** (`1.53×`) | **59.8 tok/s** verify (`37.3` M=1) | **0.251** |
| **`--fast`** (`QH4` + MXFP4) | 220.4 GiB | 27.0s | **1,406 tok/s** | **54.3 tok/s** | **75.0 tok/s** (`1.38×`) | 75+ tok/s | 0.399 |
| **`--turbo`** (`QH4` + `QH25` + `SafeK=103`) | **161.8 GiB** | 36.4s | **1,449 tok/s** | **54.2 tok/s** | **89.4 tok/s** (`87.3` `--kv k8v5`) | **100.5 tok/s** code / **89.5 tok/s** (`T=1.0`) / **84.0 tok/s** 4K sparse (`1,386 tok/s` prefill) / **352.7 tok/s** file edit (`T=0`) / **371.4 tok/s** file edit (`T=1.0`) / **330.3 tok/s** JSON `write_file` | **0.855** |

- **Verified:** `--turbo` hits **1,449 tok/s** 2K prefill, **1,386 tok/s** 4K sparse NAX DSA prefill, **89.4 tok/s** 2K MTP (`1.65×`), **100.5 tok/s** coding (`2.55 tok/step`), **89.5 tok/s** single-CB stochastic MTP (`T=1.0, min_p=0.005`), and **352.7–371.4 tok/s** full multi-hunk Rust file editing (**330.3 tok/s** JSON `write_file`, `1387/1387` = 100% burst acceptance), with 100% exact Top-10 anchor routing, pinned multi-anchor prefix caching, OpenAI `prediction` buffers, and native OpenAI/Anthropic tool calls.

## Build & Quick Start

```bash
ulimit -n 8192
cd ~/m5x && cargo build --release

# Serve Mistral 5 Flash 422B (fastest --turbo: 162 GiB, 89-101 tok/s, 353-371 tok/s file edits, 1,449 tok/s prefill)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 --turbo \
  serve --host 0.0.0.0 --port 8080

# Optional flags:
#   --kv k8v5            Basalt Hadamard-256 Q8_0 K + Q5_1 V (2.21x smaller KV, 2.32x lower RMSE than INT8)
#   --kv qh4             Hadamard-256 Gaussian 4-bit KV (3.56x smaller KV, full NAX prefill)
#   --kv int8            Per-token symmetric INT8 KV & indexer cache (--kv-int8 alias)
#   --safe-draft-k 104   Custom distance-decaying SafeHighK (default: 104 Nano / 103 Flash in --turbo)
#   --no-burst-edit      Disable M<=128 Burst Speculative Editing (enabled by default)

# Serve Mistral 5 Flash 422B (zero-visible-loss Q8_0/Q80P + native MXFP4, 56-60 tok/s)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview \
  --ctx 65536 --quant-dense q8 \
  serve --host 0.0.0.0 --port 8080

# Serve Mistral 5 Nano 95B (fastest --turbo: 44 GiB, 190-205 tok/s, 857 tok/s file edits, 4,397 tok/s prefill)
./target/release/m5x \
  --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 65536 --turbo \
  serve --host 0.0.0.0 --port 8080

# Run verification / benchmarks
./target/release/m5x --model-dir ~/models/NemoChonk-Nano-95B-A7B-Preview --fast verify
./target/release/m5x --model-dir ~/models/NemoChonk-Flash-422B-A24B-Preview --turbo bench
```

## HTTP Endpoints

- `GET /` — Embedded llama.cpp WebUI
- `GET /health`, `/props`, `/slots`, `/v1/models`
- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming, `reasoning_effort`, `reasoning_content` split, `tools`/`tool_calls`, OpenAI `prediction` buffers, per-request `burst_edit`, prefix caching, `timings`)
- `POST /v1/responses` — OpenAI Responses API (including `prediction` & `burst_edit`)
- `POST /v1/messages` — Anthropic Messages API (`thinking` + `text` + `tool_use` + `burst_edit`)
