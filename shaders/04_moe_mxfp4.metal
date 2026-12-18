// ============================================================================
// m5x — 04_moe_mxfp4.metal
// Mistral 5 Shortcut Latent MoE (512 routed experts, top-10, NORMALIZED_SIGMOID,
// routed_scale=3.16, non-gated clamped ReLU^2 w1 + w2 in native MXFP4):
//   - Router top-10 selection supporting BOTH bias_space="score" (Nano) & "logit" (Flash)
//   - Fused top-10 + Unique-Expert Dedup + optional Verify-Consensus Swift pruning (M=2..12)
//   - M=1 fused MXFP4 w1+clamped_relu2 and fused w2+reduce (NO E-split reduction trap!)
//   - M=2..12 indirect dedup MXFP4 w1+clamped_relu2 and w2
//   - M>=13 grouped Metal 4.1 NAX prefill (BM=32/16, BN=64, BK=32)
//   - Fused MoE weighted-sum reduce + routed_expert_norm (+ optional fwht32_lane4!)
// ============================================================================

// Zero-memory branchless FP4 E2M1 register unpack (eliminates constant-cache serialization!)
inline float fp4_nib(uint n) {
    uint mag = n & 7u;
    uint adj = (mag <= 1u) ? 0u : mag;
    uint bits = (mag == 0u) ? 0u : (0x3F000000u + (adj << 22));
    return as_type<float>(bits | ((n & 8u) << 28));
}

inline float4 fp4x4_f(uint u16) {
    return float4(
        fp4_nib(u16 & 0xFu),
        fp4_nib((u16 >> 4) & 0xFu),
        fp4_nib((u16 >> 8) & 0xFu),
        fp4_nib((u16 >> 12) & 0xFu)
    );
}

inline bfloat4 fp4x4_bf(ushort u) {
    return bfloat4(fp4x4_f(uint(u)));
}

// ----------------------------------------------------------------------------
// 1. Router Top-10 Selection (M=1 and Prefill M>=13; 1 SG = 32T per token)
//    Supports E=512, topk=10, bias_on_logits (Flash) or bias_on_scores (Nano).
// ----------------------------------------------------------------------------
kernel void moe_gate_select_topk(
    device const float*   logits   [[buffer(0)]], // [M, 512] FP32
    device const float*   bias     [[buffer(1)]], // [512] FP32
    device uint*          pair_tok [[buffer(2)]], // [M * topk]
    device uint*          pair_exp [[buffer(3)]], // [M * topk]
    device float*         pair_w   [[buffer(4)]], // [M * topk]
    constant MoeGateParams& P      [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    threadgroup float key_arr[512];
    threadgroup float sc_arr[512];
    device const float* lg = logits + ulong(m) * P.E;

    for (uint e = lane; e < P.E; e += 32u) {
        float l = lg[e];
        float s = fast_sigmoid(l);
        sc_arr[e] = s;
        key_arr[e] = (P.bias_on_logits ? l : s) + bias[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint  top_e[10];
    float top_s[10];
    for (uint k = 0u; k < P.topk; ++k) {
        float best_k = -1e30f;
        uint  best_e = 0u;
        for (uint e = lane; e < P.E; e += 32u) {
            float v = key_arr[e];
            if (v > best_k || (v == best_k && e < best_e)) { best_k = v; best_e = e; }
        }
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ok = simd_shuffle_down(best_k, off);
            uint  oe = simd_shuffle_down(best_e, off);
            if (ok > best_k || (ok == best_k && oe < best_e)) { best_k = ok; best_e = oe; }
        }
        best_e = simd_broadcast(best_e, 0u);
        if (lane == 0u) {
            top_e[k] = best_e;
            top_s[k] = sc_arr[best_e];
            key_arr[best_e] = -1e30f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < P.topk; ++k) denom += top_s[k];
        float inv_d = (denom > 1e-20f) ? (P.route_scale / denom) : 0.0f;
        for (uint k = 0u; k < P.topk; ++k) {
            uint pid = m * P.topk + k;
            pair_tok[pid] = m;
            pair_exp[pid] = top_e[k];
            pair_w[pid]   = top_s[k] * inv_d;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused Top-10 + Unique-Expert Dedup + Optional Verify-Consensus Swift
//    Pruning + Indirect Dispatch Args (M=2..12; 1 TG of 32T!)
// ----------------------------------------------------------------------------
kernel void moe_gate_select_and_dedup(
    device const float*   logits      [[buffer(0)]], // [M, 512]
    device const float*   bias        [[buffer(1)]], // [512]
    device DedupExp*      dedup       [[buffer(2)]], // [M * 10]
    device uint*          ind_w1      [[buffer(3)]], // [3] indirect grid for w1
    device uint*          ind_w2      [[buffer(4)]], // [3] indirect grid for w2
    device uchar*         pair_active [[buffer(5)]], // [M * 10]
    constant MoeGateParams& P         [[buffer(6)]],
    constant uint2&       grid_x      [[buffer(7)]], // x = w1_grid_x, y = w2_grid_x
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float key_arr[512];
    threadgroup float sc_arr[512];
    threadgroup uint  all_e[120];
    threadgroup float all_s[120];
    threadgroup uint  exp_cnt[512];
    threadgroup uint  exp_slot[512];

    const uint M = min(P.M, 12u);
    const uint topk = P.topk; // 10

    for (uint e = lane; e < P.E; e += 32u) {
        exp_cnt[e] = 0u;
        exp_slot[e] = 0xFFFFFFFFu;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Step 1: Select top-10 per token and count global consensus u_cnt[e]
    for (uint m = 0u; m < M; ++m) {
        device const float* lg = logits + ulong(m) * P.E;
        for (uint e = lane; e < P.E; e += 32u) {
            float l = lg[e];
            float s = fast_sigmoid(l);
            sc_arr[e] = s;
            key_arr[e] = (P.bias_on_logits ? l : s) + bias[e];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < topk; ++k) {
            float best_k = -1e30f;
            uint  best_e = 0u;
            for (uint e = lane; e < P.E; e += 32u) {
                float v = key_arr[e];
                if (v > best_k || (v == best_k && e < best_e)) { best_k = v; best_e = e; }
            }
            for (uint off = 16u; off > 0u; off >>= 1) {
                float ok = simd_shuffle_down(best_k, off);
                uint  oe = simd_shuffle_down(best_e, off);
                if (ok > best_k || (ok == best_k && oe < best_e)) { best_k = ok; best_e = oe; }
            }
            best_e = simd_broadcast(best_e, 0u);
            if (lane == 0u) {
                all_e[m * topk + k] = best_e;
                all_s[m * topk + k] = sc_arr[best_e];
                exp_cnt[best_e] += 1u;
                key_arr[best_e] = -1e30f;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Step 2: SafeHighK (anchor m=0 exact Top-10; drafts m>=1 top-safe_draft_k + FREE union reuse!)
    //         OR Verify-Consensus Singleton-Tail Swift Pruning + Unique Dedup (lane 0)
    if (lane == 0u) {
        uint n_uniq = 0u;
        if (P.safe_draft_k > 0u) {
            // Phase 2a: Commit anchor m=0 exact Top-10 + drafts m>=1 top-k (or distance-decaying if >=100) into batch union!
            const bool tree_b3 = (P.safe_draft_k >= 200u);
            const uint sk_eff  = tree_b3 ? (P.safe_draft_k - 100u) : P.safe_draft_k;
            const bool decay_mode = (sk_eff >= 100u);
            const uint dk = min(decay_mode ? (sk_eff - 100u) : sk_eff, topk);
            for (uint m = 0u; m < M; ++m) {
                uint req = topk;
                if (m > 0u) {
                    if (decay_mode) {
                        uint depth = (tree_b3 && m == 3u) ? 1u : m;
                        uint drop = min(depth - 1u, 2u);
                        req = (dk > drop) ? (dk - drop) : 1u;
                    } else {
                        req = dk;
                    }
                }
                for (uint k = 0u; k < req; ++k) {
                    uint e = all_e[m * topk + k];
                    if (exp_slot[e] == 0xFFFFFFFFu) {
                        uint slot = n_uniq++;
                        exp_slot[e] = slot;
                        dedup[slot].exp_id = e;
                        dedup[slot].count = 0u;
                    }
                }
            }
            // Phase 2b: Include EVERY expert in each token's Top-10 that is already in the batch union FOR FREE!
            for (uint m = 0u; m < M; ++m) {
                float denom = 0.0f;
                for (uint k = 0u; k < topk; ++k) {
                    uint e = all_e[m * topk + k];
                    if (exp_slot[e] != 0xFFFFFFFFu) denom += all_s[m * topk + k];
                }
                float inv_d = (denom > 1e-20f) ? (P.route_scale / denom) : 0.0f;
                for (uint k = 0u; k < topk; ++k) {
                    uint pid = m * topk + k;
                    uint e = all_e[pid];
                    uint slot = exp_slot[e];
                    if (slot == 0xFFFFFFFFu) {
                        pair_active[pid] = 0u;
                        continue;
                    }
                    pair_active[pid] = 1u;
                    uint c = dedup[slot].count++;
                    dedup[slot].tok_ids[c]  = m;
                    dedup[slot].weights[c]  = all_s[pid] * inv_d;
                    dedup[slot].pair_ids[c] = pid;
                }
            }
        } else {
            for (uint m = 0u; m < M; ++m) {
                float top0 = all_s[m * topk];
                bool keep[10];
                float denom = 0.0f;
                for (uint k = 0u; k < topk; ++k) {
                    uint e = all_e[m * topk + k];
                    float s = all_s[m * topk + k];
                    bool ok = true;
                    // Keep all consensus experts (exp_cnt >= 2); only prune weak singleton tail (k >= 6)
                    if (P.swift_thresh > 0.0f && k >= 5u && exp_cnt[e] == 1u && s < P.swift_thresh * top0) {
                        ok = false;
                    }
                    keep[k] = ok;
                    if (ok) denom += s;
                }
                float inv_d = (denom > 1e-20f) ? (P.route_scale / denom) : 0.0f;
                for (uint k = 0u; k < topk; ++k) {
                    uint pid = m * topk + k;
                    if (!keep[k]) {
                        pair_active[pid] = 0u;
                        continue;
                    }
                    pair_active[pid] = 1u;
                    uint e = all_e[pid];
                    float w = all_s[pid] * inv_d;
                    uint slot = exp_slot[e];
                    if (slot == 0xFFFFFFFFu) {
                        slot = n_uniq++;
                        exp_slot[e] = slot;
                        dedup[slot].exp_id = e;
                        dedup[slot].count = 0u;
                    }
                    uint c = dedup[slot].count++;
                    dedup[slot].tok_ids[c]  = m;
                    dedup[slot].weights[c]  = w;
                    dedup[slot].pair_ids[c] = pid;
                }
            }
        }
        ind_w1[0] = grid_x.x; ind_w1[1] = n_uniq; ind_w1[2] = 1u;
        ind_w2[0] = grid_x.y; ind_w2[1] = n_uniq; ind_w2[2] = 1u;
    }
}

// ----------------------------------------------------------------------------
// 3. M=1 Fused Native MXFP4 MoE (NO E-split reduction trap!)
//    w1: [E, E_h, latent/2] U8 + s1 [E, E_h, latent/32] U8 -> clamped_relu2 -> H_buf[topk, E_h]
//    w2: [E, latent, E_h/2] U8 + s2 [E, latent, E_h/32] U8 -> loops over topk in FP32 regs!
// ----------------------------------------------------------------------------
kernel void mxfp4_moe_w1_relu2_m1(
    device const bfloat* X        [[buffer(0)]], // [1, K=latent]
    device const uchar*  W1       [[buffer(1)]], // [E, N=E_h, K/2]
    device const uchar*  S1       [[buffer(2)]], // [E, N=E_h, K/32]
    device const uint*   pair_exp [[buffer(3)]], // [topk]
    device bfloat*       H_out    [[buffer(4)]], // [topk, N=E_h]
    constant MoeParams&  P        [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // x = N/8, y = k_slot
) {
    const uint k_slot = tg.y;
    const uint row0 = tg.x * 8u + sg * 2u;
    if (k_slot >= P.topk || row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const uint e = pair_exp[k_slot];
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;
    device const uchar* wp0 = W1 + (ulong(e) * P.N + row0) * K2;
    device const uchar* sp0 = S1 + (ulong(e) * P.N + row0) * Kb;
    device const uchar* wp1 = has1 ? (wp0 + K2) : wp0;
    device const uchar* sp1 = has1 ? (sp0 + Kb) : sp0;

    // 8 elems/lane (4-byte uint load -> 128B coalesced line per SG, 256 elems/iter)
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(X + k));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(X + k + 4u));
        uint kb = k >> 5;
        uint ko = k >> 1;

        float sc0 = decode_e8m0(sp0[kb]);
        uint u0 = *reinterpret_cast<device const uint*>(wp0 + ko);
        acc0 += sc0 * (dot(x0, fp4x4_f(u0)) + dot(x1, fp4x4_f(u0 >> 16)));

        float sc1 = decode_e8m0(sp1[kb]);
        uint u1 = *reinterpret_cast<device const uint*>(wp1 + ko);
        acc1 += sc1 * (dot(x0, fp4x4_f(u1)) + dot(x1, fp4x4_f(u1 >> 16)));
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        H_out[ulong(k_slot) * P.N + row0] = bfloat(clamped_relu2_f(s0, P.clamp_scale, P.inv_clamp_scale));
        if (has1) H_out[ulong(k_slot) * P.N + row0 + 1u] = bfloat(clamped_relu2_f(s1, P.clamp_scale, P.inv_clamp_scale));
    }
}

// M=1 Fused w2 + top-k reduce with 4-SG Split-K (1 row per TG -> 768/1536 TGs across 80 cores!)
kernel void mxfp4_moe_w2_reduce_m1(
    device const bfloat* H_in     [[buffer(0)]], // [topk, K=E_h]
    device const uchar*  W2       [[buffer(1)]], // [E, N=latent, K/2]
    device const uchar*  S2       [[buffer(2)]], // [E, N=latent, K/32]
    device const uint*   pair_exp [[buffer(3)]], // [topk]
    device const float*  pair_w   [[buffer(4)]], // [topk]
    device bfloat*       Y_out    [[buffer(5)]], // [1, N=latent]
    constant MoeParams&  P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]] // x = N (1 row/TG, 4 SGs split K!)
) {
    if (row >= P.N) return;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;
    const uint k_start = (sg * 32u + lane) * 8u;
    float total = 0.0f;

    for (uint ks = 0u; ks < P.topk; ++ks) {
        uint e = pair_exp[ks];
        float rw = pair_w[ks];
        device const bfloat* hp = H_in + ulong(ks) * K;
        device const uchar* wp = W2 + (ulong(e) * P.N + row) * K2;
        device const uchar* sp = S2 + (ulong(e) * P.N + row) * Kb;
        float acc = 0.0f;
        for (uint k = k_start; k < K; k += 1024u) {
            float sc = decode_e8m0(sp[k >> 5]);
            uint u = *reinterpret_cast<device const uint*>(wp + (k >> 1));
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp + k));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + k + 4u));
            acc += sc * (dot(h0, fp4x4_f(u)) + dot(h1, fp4x4_f(u >> 16)));
        }
        total += simd_sum(acc) * rw;
    }
    threadgroup float sg_part[4];
    if (lane == 0u) sg_part[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        Y_out[row] = bfloat(sg_part[0] + sg_part[1] + sg_part[2] + sg_part[3]);
    }
}

// ----------------------------------------------------------------------------
// 4. M=2..12 Indirect Deduplicated MXFP4 MoE (reads each active expert ONCE!)
// ----------------------------------------------------------------------------
template<uint CNT>
inline void mxfp4_w1_dedup_tile(
    device const bfloat* X,
    device const uchar* wp0, device const uchar* sp0,
    device const uchar* wp1, device const uchar* sp1,
    const DedupExp de, uint c0, bool has1, uint row0,
    device bfloat* H_out, constant MoeParams& P, uint lane
) {
    const uint K = P.K;
    float a0[CNT], a1[CNT];
    uint  tids[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; tids[c] = de.tok_ids[c0 + c]; }

    for (uint k = lane * 8u; k < K; k += 256u) {
        uint kb = k >> 5, ko = k >> 1;
        float sc0 = decode_e8m0(sp0[kb]);
        uint u0 = *reinterpret_cast<device const uint*>(wp0 + ko);
        float4 w0a = fp4x4_f(u0) * sc0;
        float4 w0b = fp4x4_f(u0 >> 16) * sc0;

        float sc1 = decode_e8m0(sp1[kb]);
        uint u1 = *reinterpret_cast<device const uint*>(wp1 + ko);
        float4 w1a = fp4x4_f(u1) * sc1;
        float4 w1b = fp4x4_f(u1 >> 16) * sc1;

        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            device const bfloat* xp = X + ulong(tids[c]) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            a0[c] += dot(x0, w0a) + dot(x1, w0b);
            a1[c] += dot(x0, w1a) + dot(x1, w1b);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float s0 = simd_sum(a0[c]);
        float s1 = simd_sum(a1[c]);
        if (lane == 0u) {
            uint pid = de.pair_ids[c0 + c];
            H_out[ulong(pid) * P.N + row0] = bfloat(clamped_relu2_f(s0, P.clamp_scale, P.inv_clamp_scale));
            if (has1) H_out[ulong(pid) * P.N + row0 + 1u] = bfloat(clamped_relu2_f(s1, P.clamp_scale, P.inv_clamp_scale));
        }
    }
}

kernel void mxfp4_moe_w1_relu2_dedup(
    device const bfloat*   X     [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]],
    device const uchar*    S1    [[buffer(2)]],
    device const DedupExp* dedup [[buffer(3)]],
    device bfloat*         H_out [[buffer(4)]],
    constant MoeParams&    P     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // x = N/8, y = uniq_idx
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    if (row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const DedupExp de = dedup[tg.y];
    const uint cnt = de.count;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;
    device const uchar* wp0 = W1 + (ulong(de.exp_id) * P.N + row0) * K2;
    device const uchar* sp0 = S1 + (ulong(de.exp_id) * P.N + row0) * Kb;
    device const uchar* wp1 = has1 ? (wp0 + K2) : wp0;
    device const uchar* sp1 = has1 ? (sp0 + Kb) : sp0;

    if (cnt == 1u)      mxfp4_w1_dedup_tile<1>(X, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 2u) mxfp4_w1_dedup_tile<2>(X, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 3u) mxfp4_w1_dedup_tile<3>(X, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 4u) mxfp4_w1_dedup_tile<4>(X, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 5u) mxfp4_w1_dedup_tile<5>(X, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 6u) mxfp4_w1_dedup_tile<6>(X, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else {
        uint c0 = 0u;
        while (c0 + 4u <= cnt) { mxfp4_w1_dedup_tile<4>(X, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane); c0 += 4u; }
        uint rem = cnt - c0;
        if (rem == 3u)      mxfp4_w1_dedup_tile<3>(X, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
        else if (rem == 2u) mxfp4_w1_dedup_tile<2>(X, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
        else if (rem == 1u) mxfp4_w1_dedup_tile<1>(X, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
    }
}

template<uint CNT>
inline void mxfp4_w2_dedup_tile(
    device const bfloat* H_in,
    device const uchar* wp0, device const uchar* sp0,
    device const uchar* wp1, device const uchar* sp1,
    const DedupExp de, uint c0, bool has1, uint row0,
    device bfloat* Y_pair, constant MoeParams& P, uint lane
) {
    const uint K = P.K;
    float a0[CNT], a1[CNT];
    uint  pids[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; pids[c] = de.pair_ids[c0 + c]; }

    for (uint k = lane * 8u; k < K; k += 256u) {
        uint kb = k >> 5, ko = k >> 1;
        float sc0 = decode_e8m0(sp0[kb]);
        uint u0 = *reinterpret_cast<device const uint*>(wp0 + ko);
        float4 w0a = fp4x4_f(u0) * sc0;
        float4 w0b = fp4x4_f(u0 >> 16) * sc0;

        float sc1 = decode_e8m0(sp1[kb]);
        uint u1 = *reinterpret_cast<device const uint*>(wp1 + ko);
        float4 w1a = fp4x4_f(u1) * sc1;
        float4 w1b = fp4x4_f(u1 >> 16) * sc1;

        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            device const bfloat* hp = H_in + ulong(pids[c]) * K + k;
            float4 h0 = float4(*reinterpret_cast<device const bfloat4*>(hp));
            float4 h1 = float4(*reinterpret_cast<device const bfloat4*>(hp + 4u));
            a0[c] += dot(h0, w0a) + dot(h1, w0b);
            a1[c] += dot(h0, w1a) + dot(h1, w1b);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float rw = de.weights[c0 + c];
        float s0 = simd_sum(a0[c]) * rw;
        float s1 = simd_sum(a1[c]) * rw;
        if (lane == 0u) {
            Y_pair[ulong(pids[c]) * P.N + row0] = bfloat(s0);
            if (has1) Y_pair[ulong(pids[c]) * P.N + row0 + 1u] = bfloat(s1);
        }
    }
}

kernel void mxfp4_moe_w2_dedup(
    device const bfloat*   H_in  [[buffer(0)]],
    device const uchar*    W2    [[buffer(1)]],
    device const uchar*    S2    [[buffer(2)]],
    device const DedupExp* dedup [[buffer(3)]],
    device bfloat*         Y_pair[[buffer(4)]],
    constant MoeParams&    P     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // x = N/8, y = uniq_idx
) {
    const uint row0 = tg.x * 8u + sg * 2u;
    if (row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const DedupExp de = dedup[tg.y];
    const uint cnt = de.count;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;
    device const uchar* wp0 = W2 + (ulong(de.exp_id) * P.N + row0) * K2;
    device const uchar* sp0 = S2 + (ulong(de.exp_id) * P.N + row0) * Kb;
    device const uchar* wp1 = has1 ? (wp0 + K2) : wp0;
    device const uchar* sp1 = has1 ? (sp0 + Kb) : sp0;

    if (cnt == 1u)      mxfp4_w2_dedup_tile<1>(H_in, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 2u) mxfp4_w2_dedup_tile<2>(H_in, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 3u) mxfp4_w2_dedup_tile<3>(H_in, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 4u) mxfp4_w2_dedup_tile<4>(H_in, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 5u) mxfp4_w2_dedup_tile<5>(H_in, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 6u) mxfp4_w2_dedup_tile<6>(H_in, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else {
        uint c0 = 0u;
        while (c0 + 4u <= cnt) { mxfp4_w2_dedup_tile<4>(H_in, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane); c0 += 4u; }
        uint rem = cnt - c0;
        if (rem == 3u)      mxfp4_w2_dedup_tile<3>(H_in, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane);
        else if (rem == 2u) mxfp4_w2_dedup_tile<2>(H_in, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane);
        else if (rem == 1u) mxfp4_w2_dedup_tile<1>(H_in, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane);
    }
}

// ----------------------------------------------------------------------------
// 5. M>=13 Grouped Metal 4.1 NAX Prefill MoE (BM=32 & BM=16, BN=64, BK=32)
// ----------------------------------------------------------------------------
kernel void moe_build_buckets_and_tiles(
    device const uint*  pair_tok   [[buffer(0)]],
    device const uint*  pair_exp   [[buffer(1)]],
    device const float* pair_w     [[buffer(2)]],
    device uint*        sort_tok   [[buffer(3)]],
    device uint*        sort_pid   [[buffer(4)]],
    device float*       sort_w     [[buffer(5)]],
    device MoeTile*     tiles32    [[buffer(6)]],
    device MoeTile*     tiles16    [[buffer(7)]],
    device uint*        ind_w1_32  [[buffer(8)]],
    device uint*        ind_w1_16  [[buffer(9)]],
    device uint*        ind_w2_32  [[buffer(10)]],
    device uint*        ind_w2_16  [[buffer(11)]],
    constant uint4&     P          [[buffer(12)]], // x=num_pairs, y=E(512), z=w1_grid_x, w=w2_grid_x
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cnt[512];
    threadgroup atomic_uint cur[512];
    const uint np = P.x, E = P.y;

    for (uint e = tid; e < E; e += 256u) {
        atomic_store_explicit(&cnt[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < np; p += 256u) {
        uint e = pair_exp[p];
        if (e < E) atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run = 0u;
        uint n32 = 0u, n16 = 0u;
        for (uint e = 0u; e < E; ++e) {
            atomic_store_explicit(&cur[e], run, memory_order_relaxed);
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            uint base = run;
            run += c;
            uint pos = 0u;
            while (pos < c) {
                uint rem = c - pos;
                if (rem > 16u) {
                    uint take = min(rem, 32u);
                    tiles32[n32++] = MoeTile{e, base + pos, take, 0u};
                    pos += take;
                } else {
                    tiles16[n16++] = MoeTile{e, base + pos, rem, 0u};
                    pos += rem;
                }
            }
        }
        ind_w1_32[0] = P.z; ind_w1_32[1] = n32; ind_w1_32[2] = 1u;
        ind_w1_16[0] = P.z; ind_w1_16[1] = n16; ind_w1_16[2] = 1u;
        ind_w2_32[0] = P.w; ind_w2_32[1] = n32; ind_w2_32[2] = 1u;
        ind_w2_16[0] = P.w; ind_w2_16[1] = n16; ind_w2_16[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < np; p += 256u) {
        uint e = pair_exp[p];
        if (e < E) {
            uint dst = atomic_fetch_add_explicit(&cur[e], 1u, memory_order_relaxed);
            sort_tok[dst] = pair_tok[p];
            sort_pid[dst] = p;
            sort_w[dst]   = pair_w[p];
        }
    }
}

template<int BM>
inline void mxfp4_grouped_w1_nax_impl(
    device const bfloat*  X,
    device const uchar*   W1,
    device const uchar*   S1,
    device const uint*    sort_tok,
    device const MoeTile* tiles,
    device bfloat*        H_sorted, // [num_pairs, N=E_h]
    threadgroup bfloat*   As,
    threadgroup bfloat*   Bs,
    threadgroup bfloat*   Cs,
    constant MoeParams&   P,
    uint tid, uint2 tg
) {
    constexpr int BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    device const uchar* w_exp = W1 + ulong(tile.exp_id) * P.N * K2;
    device const uchar* s_exp = S1 + ulong(tile.exp_id) * P.N * Kb;

    // 128 threads: for Bs (64x32), each thread loads 16 weights (8 bytes FP4) -> 2 threads/row!
    const uint b_row = tid >> 1;
    const uint b_col = (tid & 1u) * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += BK) {
        // Load As [BM x 32]
        for (uint idx = tid; idx < uint(BM * 4); idx += 128u) {
            uint r = idx >> 2, c8 = (idx & 3u) * 8u;
            threadgroup bfloat* da = As + r * BK + c8;
            if (r < tile.count) {
                uint tok = sort_tok[tile.start_pair + r];
                *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X + ulong(tok) * K + kb + c8);
            } else {
                *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
            }
        }
        // Dequantize Bs [64 x 32] from MXFP4
        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            bfloat sc = decode_e8m0_bf(s_exp[ulong(gn) * Kb + (kb >> 5)]);
            ushort4 q = *reinterpret_cast<device const ushort4*>(w_exp + ulong(gn) * K2 + ((kb + b_col) >> 1));
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = fp4x4_bf(q.x) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = fp4x4_bf(q.y) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = fp4x4_bf(q.z) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = fp4x4_bf(q.w) * sc;
        } else {
            *reinterpret_cast<threadgroup uint4*>(db)      = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tC = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            float v = float(Cs[idx]);
            H_sorted[ulong(tile.start_pair + r) * P.N + (n_base + c)] = bfloat(clamped_relu2_f(v, P.clamp_scale, P.inv_clamp_scale));
        }
    }
}

kernel void mxfp4_grouped_w1_relu2_nax_32(
    device const bfloat* X [[buffer(0)]], device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uint* sort_tok [[buffer(3)]], device const MoeTile* tiles [[buffer(4)]], device bfloat* H [[buffer(5)]],
    constant MoeParams& P [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[32*32], Bs[64*32], Cs[32*64]; mxfp4_grouped_w1_nax_impl<32>(X, W1, S1, sort_tok, tiles, H, As, Bs, Cs, P, tid, tg); }

kernel void mxfp4_grouped_w1_relu2_nax_16(
    device const bfloat* X [[buffer(0)]], device const uchar* W1 [[buffer(1)]], device const uchar* S1 [[buffer(2)]],
    device const uint* sort_tok [[buffer(3)]], device const MoeTile* tiles [[buffer(4)]], device bfloat* H [[buffer(5)]],
    constant MoeParams& P [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[16*32], Bs[64*32], Cs[16*64]; mxfp4_grouped_w1_nax_impl<16>(X, W1, S1, sort_tok, tiles, H, As, Bs, Cs, P, tid, tg); }

template<int BM>
inline void mxfp4_grouped_w2_nax_impl(
    device const bfloat*  H_sorted,
    device const uchar*   W2,
    device const uchar*   S2,
    device const uint*    sort_pid,
    device const float*   sort_w,
    device const MoeTile* tiles,
    device bfloat*        Y_pair, // [num_pairs, N=latent]
    threadgroup bfloat*   As,
    threadgroup bfloat*   Bs,
    threadgroup bfloat*   Cs,
    constant MoeParams&   P,
    uint tid, uint2 tg
) {
    constexpr int BN = 64, BK = 32;
    const MoeTile tile = tiles[tg.y];
    const uint n_base = tg.x * BN;
    if (n_base >= P.N) return;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    device const uchar* w_exp = W2 + ulong(tile.exp_id) * P.N * K2;
    device const uchar* s_exp = S2 + ulong(tile.exp_id) * P.N * Kb;

    const uint b_row = tid >> 1;
    const uint b_col = (tid & 1u) * 16u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += BK) {
        for (uint idx = tid; idx < uint(BM * 4); idx += 128u) {
            uint r = idx >> 2, c8 = (idx & 3u) * 8u;
            threadgroup bfloat* da = As + r * BK + c8;
            if (r < tile.count) {
                *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(H_sorted + ulong(tile.start_pair + r) * K + kb + c8);
            } else {
                *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
            }
        }
        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            bfloat sc = decode_e8m0_bf(s_exp[ulong(gn) * Kb + (kb >> 5)]);
            ushort4 q = *reinterpret_cast<device const ushort4*>(w_exp + ulong(gn) * K2 + ((kb + b_col) >> 1));
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = fp4x4_bf(q.x) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = fp4x4_bf(q.y) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = fp4x4_bf(q.z) * sc;
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = fp4x4_bf(q.w) * sc;
        } else {
            *reinterpret_cast<threadgroup uint4*>(db)      = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto c_bf = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), bfloat>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_bf[i] = bfloat(c_acc[i]);
    auto tC = tensor<threadgroup bfloat, extents<int32_t, BN, BM>, tensor_inline>(Cs, extents<int32_t, BN, BM>());
    c_bf.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (r < tile.count && n_base + c < P.N) {
            uint pid = sort_pid[tile.start_pair + r];
            float rw = sort_w[tile.start_pair + r];
            Y_pair[ulong(pid) * P.N + (n_base + c)] = bfloat(float(Cs[idx]) * rw);
        }
    }
}

kernel void mxfp4_grouped_w2_nax_32(
    device const bfloat* H [[buffer(0)]], device const uchar* W2 [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const uint* spid [[buffer(3)]], device const float* sw [[buffer(4)]], device const MoeTile* tiles [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], constant MoeParams& P [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[32*32], Bs[64*32], Cs[32*64]; mxfp4_grouped_w2_nax_impl<32>(H, W2, S2, spid, sw, tiles, Y, As, Bs, Cs, P, tid, tg); }

kernel void mxfp4_grouped_w2_nax_16(
    device const bfloat* H [[buffer(0)]], device const uchar* W2 [[buffer(1)]], device const uchar* S2 [[buffer(2)]],
    device const uint* spid [[buffer(3)]], device const float* sw [[buffer(4)]], device const MoeTile* tiles [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], constant MoeParams& P [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[16*32], Bs[64*32], Cs[16*64]; mxfp4_grouped_w2_nax_impl<16>(H, W2, S2, spid, sw, tiles, Y, As, Bs, Cs, P, tid, tg); }

// ----------------------------------------------------------------------------
// 6. Fused MoE Pair Reduce + routed_expert_norm (+ optional H32 for up_proj!)
//    Reduces Y_pair[m*topk + 0..topk-1, D] (skipping inactive Swift slots if pair_active != null)
//    -> applies RMSNorm(routed_expert_norm) -> outputs Y_norm (and Y_norm_h if h32_out).
//    1 TG of 256T per token m!
// ----------------------------------------------------------------------------
kernel void moe_reduce_latent_norm(
    device const bfloat*    Y_pair      [[buffer(0)]], // [M * topk, D=latent]
    device const uchar*     pair_active [[buffer(1)]], // [M * topk] (checked if h32_out bit1 set)
    device const bfloat*    norm_w      [[buffer(2)]], // [D=latent]
    device bfloat*          Y_out       [[buffer(3)]], // [M, D]
    device bfloat*          Y_out_h     [[buffer(4)]], // [M, D]
    constant MoeReduceParams& P         [[buffer(5)]], // h32_out bit0: write H32, bit1: check pair_active
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    const uint topk = P.topk;
    const bool do_h32 = (P.h32_out & 1u) != 0u;
    const bool chk_act = (P.h32_out & 2u) != 0u;

    // Pass 1: reduce into Y_out (or scratch in registers? D=768 or 1536 -> fits in 1-2 iters of 1024!)
    float ss = 0.0f;
    device bfloat* yp = Y_out + ulong(m) * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < topk; ++k) {
            uint pid = m * topk + k;
            if (chk_act && pair_active[pid] == 0u) continue;
            acc += float4(*reinterpret_cast<device const bfloat4*>(Y_pair + ulong(pid) * D + d));
        }
        bfloat4 sb = bfloat4(acc);
        *reinterpret_cast<device bfloat4*>(yp + d) = sb;
        float4 sf = float4(sb);
        ss += dot(sf, sf);
    }

    threadgroup float sm[8];
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(D) + P.eps);

    device bfloat* yhp = Y_out_h + ulong(m) * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 sf = float4(*reinterpret_cast<device const bfloat4*>(yp + d));
        float4 w  = float4(*reinterpret_cast<device const bfloat4*>(norm_w + d));
        bfloat4 y = bfloat4(sf * inv * w);
        *reinterpret_cast<device bfloat4*>(yp + d) = y;
        if (do_h32) {
            *reinterpret_cast<device bfloat4*>(yhp + d) = bfloat4(fwht32_lane4(float4(y), lane));
        }
    }
}
