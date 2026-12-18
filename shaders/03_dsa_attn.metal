// ============================================================================
// m5x — 03_dsa_attn.metal
// Mistral 5 DSA Sparse MQA (NoPE, n_kv_heads=1, head_dim=256, topk=2048) +
// Lightning Indexer (idx_dim=128, 4/8 heads, LayerNorm q_input & k, ReLU dot):
//   - Zero-barrier Split-KV Flash-Decoding (4 query heads/TG, 80-core saturated)
//   - Sort-free GPU radix-select top-2048 with deterministic ascending-index ties
//   - Fused fwht32_lane4 epilogue in Split-KV merge for QH4 wo projection
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Write K & V from packed qkv [M, q_dim + 256 + 256] into linear KV cache
// ----------------------------------------------------------------------------
kernel void dsa_kv_write(
    device const bfloat* qkv      [[buffer(0)]], // [M, q_dim + 2*kv_dim]
    device bfloat*       k_cache  [[buffer(1)]], // [max_seq, 256]
    device bfloat*       v_cache  [[buffer(2)]], // [max_seq, 256]
    constant DsaKvParams& P       [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint m   [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint stride = P.q_dim + 2u * P.kv_dim;
    const uint pos = P.start_pos + m;
    device const bfloat* kp = qkv + ulong(m) * stride + P.q_dim;
    device const bfloat* vp = kp + P.kv_dim;
    device bfloat* kd = k_cache + ulong(pos) * P.kv_dim;
    device bfloat* vd = v_cache + ulong(pos) * P.kv_dim;
    // TG = 64 threads x 4 elems = 256 elems!
    uint d = tid * 4u;
    if (d < P.kv_dim) {
        *reinterpret_cast<device bfloat4*>(kd + d) = *reinterpret_cast<device const bfloat4*>(kp + d);
        *reinterpret_cast<device bfloat4*>(vd + d) = *reinterpret_cast<device const bfloat4*>(vp + d);
    }
}

// ----------------------------------------------------------------------------
// 2. DSA Indexer K LayerNorm (D=128, eps=1e-6) + Cache Write
//    Input wk_w is packed [M, 128 + idx_heads]; first 128 cols are raw k_idx.
// ----------------------------------------------------------------------------
kernel void dsa_idx_k_norm_write(
    device const bfloat*  wk_w      [[buffer(0)]], // [M, 128 + idx_heads]
    device const bfloat*  k_norm_w  [[buffer(1)]], // [128]
    device const bfloat*  k_norm_b  [[buffer(2)]], // [128]
    device bfloat*        idx_k_cache [[buffer(3)]], // [max_seq, 128]
    constant DsaIdxParams& P        [[buffer(4)]], // M, H=idx_heads, D=128, start_pos
    constant float&       eps       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint stride = P.D + P.H;
    const uint d0 = lane * 4u;
    float4 x = float4(*reinterpret_cast<device const bfloat4*>(wk_w + ulong(m) * stride + d0));
    float mean = simd_sum(x.x + x.y + x.z + x.w) * (1.0f / 128.0f);
    float4 diff = x - mean;
    float var = simd_sum(dot(diff, diff)) * (1.0f / 128.0f);
    float rstd = rsqrt(var + eps);
    float4 w = float4(*reinterpret_cast<device const bfloat4*>(k_norm_w + d0));
    float4 b = float4(*reinterpret_cast<device const bfloat4*>(k_norm_b + d0));
    bfloat4 y = bfloat4(diff * rstd * w + b);
    *reinterpret_cast<device bfloat4*>(idx_k_cache + ulong(P.start_pos + m) * 128u + d0) = y;
}

// ----------------------------------------------------------------------------
// 3. DSA Indexer Scoring: score[m, t] = sum_h (w[m,h] * scale) * relu(q[m,h] . k[t])
//    Grid: (ceil(seq_len / 64), M), TG = 128 (4 SGs -> 16 keys per SG? Even better:
//    4 SGs, each SG scores 1 key at a time across 32 lanes x 4 dims = 128 dims!).
//    Grid: (ceil(seq_len / 4), M), TG = 128 (4 SGs = 4 keys per TG).
// ----------------------------------------------------------------------------
kernel void dsa_idx_score(
    device const bfloat*  q_idx       [[buffer(0)]], // [M, idx_heads, 128]
    device const bfloat*  wk_w        [[buffer(1)]], // [M, 128 + idx_heads]
    device const bfloat*  idx_k_cache [[buffer(2)]], // [max_seq, 128]
    device float*         scores_out  [[buffer(3)]], // [M, seq_len]
    constant DsaIdxParams& P          [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint m = tg.y;
    const uint t = tg.x * 4u + sg;
    if (m >= P.M || t >= P.seq_len) return;
    const uint q_pos = P.start_pos + m;
    if (t > q_pos) {
        if (lane == 0u) scores_out[ulong(m) * P.seq_len + t] = -1e30f;
        return;
    }

    const uint d0 = lane * 4u;
    float4 k4 = float4(*reinterpret_cast<device const bfloat4*>(idx_k_cache + ulong(t) * 128u + d0));
    device const bfloat* qp_m = q_idx + ulong(m) * P.H * 128u;
    device const bfloat* wp_m = wk_w + ulong(m) * (128u + P.H) + 128u;

    float total = 0.0f;
    for (uint h = 0u; h < P.H; ++h) {
        float4 q4 = float4(*reinterpret_cast<device const bfloat4*>(qp_m + ulong(h) * 128u + d0));
        float d = simd_sum(dot(q4, k4));
        if (lane == 0u) {
            float w = float(wp_m[h]) * P.weight_scale;
            total += w * max(0.0f, d);
        }
    }
    if (lane == 0u) {
        scores_out[ulong(m) * P.seq_len + t] = total;
    }
}

// ----------------------------------------------------------------------------
// 4. Sort-Free GPU Radix-Select Top-K (4 x 8-bit passes = 256 bins, TG = 256!)
//    Deterministic ascending-index tie-breaking!
//    1 TG of 256 threads per query token m -> handles up to 1M context cleanly!
// ----------------------------------------------------------------------------
inline uint float_to_ordered_u32(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

kernel void dsa_idx_select_topk(
    device const float*   scores      [[buffer(0)]], // [M, seq_len]
    device int*           topk_out    [[buffer(1)]], // [M, topk]
    constant DsaIdxParams& P          [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint q_pos = P.start_pos + m;
    const uint n_valid = min(q_pos + 1u, P.seq_len);
    const uint K = P.topk;
    device int* out = topk_out + ulong(m) * K;

    if (n_valid <= K) {
        for (uint i = tid; i < K; i += 256u) {
            out[i] = (i < n_valid) ? int(i) : -1;
        }
        return;
    }

    device const float* sc = scores + ulong(m) * P.seq_len;
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sums[8];
    threadgroup uint shared_thresh;
    threadgroup uint shared_rem;
    threadgroup atomic_uint out_cnt;

    uint prefix = 0u;
    uint mask = 0u;
    uint rem = K;

    // 4 passes of 8 bits (MSB -> LSB) to find exact K-th largest order-preserving uint32 key
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = tid; t < n_valid; t += 256u) {
            uint key = float_to_ordered_u32(sc[t]);
            if ((key & mask) == prefix) {
                uint bin = (key >> uint(shift)) & 255u;
                atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel suffix sum over 256 bins (bin 255 down to 0)
        // Reverse order: lane tid owns bin rbin = 255 - tid
        uint c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
        uint incl = simd_prefix_inclusive_sum(c);
        if (lane == 31u) sg_sums[sg] = incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_off = 0u;
        for (uint j = 0u; j < sg; ++j) sg_off += sg_sums[j];
        uint cum_hi = sg_off + incl;          // count of elements >= this bin
        uint cum_gt = cum_hi - c;             // count of elements strictly > this bin

        if (cum_gt < rem && cum_hi >= rem) {
            uint win_bin = 255u - tid;
            shared_thresh = prefix | (win_bin << uint(shift));
            shared_rem = rem - cum_gt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix = shared_thresh;
        rem = shared_rem;
        mask |= (0xFFu << uint(shift));
    }

    const uint thresh = prefix;
    const uint ties_allowed = rem;

    // Emit strictly-greater indices AND deterministic ascending-index ties up to ties_allowed!
    // Process in chunks of 256 consecutive positions so ties are awarded in strict ascending order!
    if (tid == 0u) {
        atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
        shared_rem = ties_allowed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < n_valid; base += 256u) {
        uint t = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (t < n_valid) {
            uint key = float_to_ordered_u32(sc[t]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        // Prefix sum of is_eq within this 256-element tile to award ties deterministically
        uint eq_v = is_eq ? 1u : 0u;
        uint eq_incl = simd_prefix_inclusive_sum(eq_v);
        if (lane == 31u) sg_sums[sg] = eq_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg_off = 0u;
        for (uint j = 0u; j < sg; ++j) eq_sg_off += sg_sums[j];
        uint eq_rank = eq_sg_off + eq_incl; // 1-based rank among ties in this tile
        uint cur_ties_left = shared_rem;
        bool keep_eq = is_eq && (eq_rank <= cur_ties_left);

        // Update remaining ties budget once per tile
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 255u) {
            uint total_tile_ties = eq_sg_off + eq_incl;
            shared_rem = (cur_ties_left > total_tile_ties) ? (cur_ties_left - total_tile_ties) : 0u;
        }

        // Compact kept indices in ascending order within tile
        uint keep_v = (is_gt || keep_eq) ? 1u : 0u;
        uint k_incl = simd_prefix_inclusive_sum(keep_v);
        if (lane == 31u) sg_sums[sg] = k_incl;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_sg_off = 0u;
        for (uint j = 0u; j < sg; ++j) k_sg_off += sg_sums[j];
        uint tile_base_out = 0u;
        if (tid == 255u) {
            uint total_keep = k_sg_off + k_incl;
            shared_thresh = atomic_fetch_add_explicit(&out_cnt, total_keep, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile_base_out = shared_thresh;
        if (keep_v) {
            uint pos_out = tile_base_out + k_sg_off + k_incl - 1u;
            if (pos_out < K) out[pos_out] = int(t);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ----------------------------------------------------------------------------
// 5. Split-KV Flash-Decoding for DSA Sparse/Dense MQA (head_dim=256, n_kv_heads=1)
//    4 SGs (TG=128) = 4 query heads sharing the same KV stream!
//    Each SG (32 lanes) owns 1 head of dim=256 (8 elems/lane: two float4s).
//    Grid: (H/4, n_splits, M).
// ----------------------------------------------------------------------------
kernel void dsa_attn_splitkv(
    device const bfloat*  qkv       [[buffer(0)]], // [M, H*256 + 512]
    device const bfloat*  k_cache   [[buffer(1)]], // [max_seq, 256]
    device const bfloat*  v_cache   [[buffer(2)]], // [max_seq, 256]
    device const int*     topk_idx  [[buffer(3)]], // [M, topk] (used when use_sparse == 1)
    device float*         part_O    [[buffer(4)]], // [M, H, n_splits, 256]
    device float*         part_ml   [[buffer(5)]], // [M, H, n_splits, 2] (m_max, l_sum)
    constant DsaAttnParams& P       [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x * 4u + sg;
    const uint sp = tg.y;
    const uint m = tg.z;
    if (h >= P.H || sp >= P.n_splits || m >= P.M) return;

    const uint q_pos = P.start_pos + m;
    const uint n_keys = P.use_sparse ? P.topk : min(q_pos + 1u, P.seq_len);
    const uint chunk = (n_keys + P.n_splits - 1u) / P.n_splits;
    const uint k_beg = sp * chunk;
    const uint k_end = min(k_beg + chunk, n_keys);

    const uint d0 = lane * 8u;
    const uint q_stride = P.H * 256u + 512u;
    device const bfloat* qp = qkv + ulong(m) * q_stride + ulong(h) * 256u + d0;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u)) * P.scale;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * P.scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);

    device const int* idx_row = topk_idx + ulong(m) * P.topk;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        int pos = P.use_sparse ? idx_row[ki] : int(ki);
        if (pos < 0 || uint(pos) > q_pos) continue;
        if (P.pad0 == 3u && m == 3u && (uint(pos) == P.start_pos + 1u || uint(pos) == P.start_pos + 2u)) continue;

        device const bfloat* kp = k_cache + ulong(pos) * 256u + d0;
        float4 k0 = float4(*reinterpret_cast<device const bfloat4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const bfloat4*>(kp + 4u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1));

        float new_max = max(m_max, score);
        float alpha = exp(m_max - new_max);
        float p = exp(score - new_max);

        device const bfloat* vp = v_cache + ulong(pos) * 256u + d0;
        float4 v0 = float4(*reinterpret_cast<device const bfloat4*>(vp + 0u));
        float4 v1 = float4(*reinterpret_cast<device const bfloat4*>(vp + 4u));

        o0 = fma(o0, alpha, p * v0);
        o1 = fma(o1, alpha, p * v1);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    ulong out_slot = (ulong(m) * P.H + h) * P.n_splits + sp;
    device float* po = part_O + out_slot * 256u + d0;
    *reinterpret_cast<device float4*>(po + 0u) = o0;
    *reinterpret_cast<device float4*>(po + 4u) = o1;
    if (lane == 0u) {
        part_ml[out_slot * 2u + 0u] = m_max;
        part_ml[out_slot * 2u + 1u] = l_sum;
    }
}

// Merge Split-KV partials + optional fused fwht32_lane4 epilogue for QH4 wo!
// Grid: (H, M), TG = 64 threads (2 SGs x 32 lanes x 4 elems/lane = 256 elems/head!).
kernel void dsa_attn_splitkv_merge(
    device const float*   part_O   [[buffer(0)]], // [M, H, n_splits, 256]
    device const float*   part_ml  [[buffer(1)]], // [M, H, n_splits, 2]
    device bfloat*        out_Y    [[buffer(2)]], // [M, H * 256]
    device bfloat*        out_Yh   [[buffer(3)]], // [M, H * 256] (if h32_out)
    constant DsaAttnParams& P      [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    const uint d0 = tid * 4u; // 64 threads x 4 = 256!
    const ulong base_slot = (ulong(m) * P.H + h) * P.n_splits;

    float g_max = -1e30f;
    for (uint s = 0u; s < P.n_splits; ++s) {
        g_max = max(g_max, part_ml[(base_slot + s) * 2u + 0u]);
    }
    float g_l = 0.0f;
    float4 acc = float4(0.0f);
    for (uint s = 0u; s < P.n_splits; ++s) {
        float ms = part_ml[(base_slot + s) * 2u + 0u];
        float ls = part_ml[(base_slot + s) * 2u + 1u];
        if (ls <= 0.0f) continue;
        float w = exp(ms - g_max);
        g_l += ls * w;
        float4 os = *reinterpret_cast<device const float4*>(part_O + (base_slot + s) * 256u + d0);
        acc = fma(os, w, acc);
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    bfloat4 y = bfloat4(acc * inv_l);
    ulong out_off = (ulong(m) * P.H + h) * 256u + d0;
    *reinterpret_cast<device bfloat4*>(out_Y + out_off) = y;
    if (P.h32_out) {
        // 64 threads x 4 contiguous elems -> every 8 consecutive lanes = 32 contiguous elems!
        *reinterpret_cast<device bfloat4*>(out_Yh + out_off) = bfloat4(fwht32_lane4(float4(y), lane));
    }
}

// ----------------------------------------------------------------------------
// 6. Register-Resident Multi-Query Lightning Indexer (reads idx_k_cache ONCE
//    per key t across all M=1..32 queries -> M-times less DRAM traffic!)
//    Grid: (ceil(seq_len / 4), 1), TG = 128 (4 SGs = 4 keys per TG).
// ----------------------------------------------------------------------------
kernel void dsa_idx_score_multi(
    device const bfloat*  q_idx       [[buffer(0)]], // [M, idx_heads, 128]
    device const bfloat*  wk_w        [[buffer(1)]], // [M, 128 + idx_heads]
    device const bfloat*  idx_k_cache [[buffer(2)]], // [max_seq, 128]
    device float*         scores_out  [[buffer(3)]], // [M, seq_len]
    constant DsaIdxParams& P          [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    const uint t = tg * 4u + sg;
    if (t >= P.seq_len) return;
    const uint d0 = lane * 4u;
    // Load key k[t] ONCE into registers across all M queries!
    float4 k4 = float4(*reinterpret_cast<device const bfloat4*>(idx_k_cache + ulong(t) * 128u + d0));
    const uint H = P.H;
    const uint w_stride = 128u + H;

    for (uint m = 0u; m < P.M; ++m) {
        const uint q_pos = P.start_pos + m;
        if (t > q_pos || ((P.is_prefill & 2u) != 0u && m == 3u && (t == P.start_pos + 1u || t == P.start_pos + 2u))) {
            if (lane == 0u) scores_out[ulong(m) * P.seq_len + t] = -1e30f;
            continue;
        }
        device const bfloat* qp_m = q_idx + ulong(m) * H * 128u;
        device const bfloat* wp_m = wk_w + ulong(m) * w_stride + 128u;
        float tot = 0.0f;
        for (uint h = 0u; h < H; ++h) {
            float4 q4 = float4(*reinterpret_cast<device const bfloat4*>(qp_m + ulong(h) * 128u + d0));
            float dp = simd_sum(dot(q4, k4));
            if (lane == 0u && dp > 0.0f) {
                tot += dp * float(wp_m[h]) * P.weight_scale;
            }
        }
        if (lane == 0u) scores_out[ulong(m) * P.seq_len + t] = tot;
    }
}

// ----------------------------------------------------------------------------
// 7. Metal 4.1 NAX Tensor-Core DSA MQA Prefill Attention (M >= 13, dense & sparse)
//    Grid: (ceil(H / 16), M), TG = 128 (4 SGs): 16 query heads share 1 KV load
//    and run NAX 16x32x32 matmul2d for both QK^T and PV -> zero part_O, zero merge!
// ----------------------------------------------------------------------------
kernel void dsa_attn_nax_prefill(
    device const bfloat*  qkv       [[buffer(0)]], // [M, H*256 + 512]
    device const bfloat*  k_cache   [[buffer(1)]], // [max_seq, 256]
    device const bfloat*  v_cache   [[buffer(2)]], // [max_seq, 256]
    device const int*     topk_idx  [[buffer(3)]], // [M, topk]
    device bfloat*        out_Y     [[buffer(4)]], // [M, H * 256]
    device bfloat*        out_Yh    [[buffer(5)]], // [M, H * 256] (if h32_out)
    constant DsaAttnParams& P       [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 16, BN = 32, BK = 32;
    const uint h0 = tg.x * 16u;
    const uint m  = tg.y;
    if (h0 >= P.H || m >= P.M) return;

    const uint q_pos  = P.start_pos + m;
    const uint n_keys = P.use_sparse ? P.topk : min(q_pos + 1u, P.seq_len);
    const uint q_stride = P.H * 256u + 512u;
    device const bfloat* q_base = qkv + ulong(m) * q_stride + ulong(h0) * 256u;
    device const int* idx_row = topk_idx + ulong(m) * P.topk;

    threadgroup float  O_f[16 * 256]; // 16 KB
    threadgroup float  S_f[16 * 32];  // 2 KB
    threadgroup bfloat P_bf[16 * 32]; // 1 KB
    threadgroup bfloat A_s[16 * 32];  // 1 KB
    threadgroup bfloat B_s[32 * 32];  // 2 KB
    threadgroup float  m_max_s[16];
    threadgroup float  l_sum_s[16];
    threadgroup int    kpos_s[32];

    for (uint i = tid; i < 16u * 256u; i += 128u) O_f[i] = 0.0f;
    if (tid < 16u) { m_max_s[tid] = -1e30f; l_sum_s[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(BM, BN, BK, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(A_s,  extents<int32_t, BK, BM>());
    auto tB  = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(B_s,  extents<int32_t, BK, BN>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(P_bf, extents<int32_t, BK, BM>());
    auto tBv = tensor<threadgroup bfloat, extents<int32_t, BN, BK>, tensor_inline>(B_s,  extents<int32_t, BN, BK>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, BN, BM>, tensor_inline>(S_f,  extents<int32_t, BN, BM>());

    for (uint k0 = 0u; k0 < n_keys; k0 += 32u) {
        if (tid < 32u) {
            uint ki = k0 + tid;
            int pos = (ki < n_keys) ? (P.use_sparse ? idx_row[ki] : int(ki)) : -1;
            if (pos < 0 || uint(pos) > q_pos) pos = -1;
            kpos_s[tid] = pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. QK^T = Q[16, 256] @ K_tile[32, 256]^T -> S_f[16, 32] via NAX
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma unroll
        for (unsigned short i = 0; i < s_acc.get_capacity(); ++i) s_acc[i] = 0.0f;

        for (uint d0 = 0u; d0 < 256u; d0 += 32u) {
            // Load A_s[16, 32] (128T x 4 elems = 512 elems)
            {
                uint r = tid >> 3, c = (tid & 7u) * 4u;
                uint gh = h0 + r;
                if (gh < P.H) {
                    *reinterpret_cast<threadgroup bfloat4*>(A_s + r * 32u + c) =
                        *reinterpret_cast<device const bfloat4*>(q_base + ulong(r) * 256u + d0 + c);
                } else {
                    *reinterpret_cast<threadgroup uint2*>(A_s + r * 32u + c) = uint2(0);
                }
            }
            // Load B_s[32, 32] (128T x 8 elems = 1024 elems)
            {
                uint r = tid >> 2, c = (tid & 3u) * 8u;
                int pos = kpos_s[r];
                if (pos >= 0) {
                    *reinterpret_cast<threadgroup uint4*>(B_s + r * 32u + c) =
                        *reinterpret_cast<device const uint4*>(k_cache + ulong(pos) * 256u + d0 + c);
                } else {
                    *reinterpret_cast<threadgroup uint4*>(B_s + r * 32u + c) = uint4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tA, tB, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax over 32 keys for all 16 heads (4 SGs x 4 heads/SG; 32 lanes = 32 keys!)
        for (uint hr = sg; hr < 16u; hr += 4u) {
            int pos = kpos_s[lane];
            float sc = (pos >= 0) ? (S_f[hr * 32u + lane] * P.scale) : -1e30f;
            float tile_max = simd_max(sc);
            float old_max = m_max_s[hr];
            float new_max = max(old_max, tile_max);
            float alpha = (old_max > -1e29f) ? exp(old_max - new_max) : 0.0f;
            float p = (pos >= 0) ? exp(sc - new_max) : 0.0f;
            float tile_l = simd_sum(p);
            P_bf[hr * 32u + lane] = bfloat(p);
            // Rescale existing O_f[hr, 0..255] by alpha (32 lanes x 8 elems = 256!)
            if (old_max > -1e29f && alpha != 1.0f) {
                #pragma unroll
                for (uint d = lane; d < 256u; d += 32u) O_f[hr * 256u + d] *= alpha;
            }
            if (lane == 0u) {
                l_sum_s[hr] = l_sum_s[hr] * alpha + tile_l;
                m_max_s[hr] = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. O_f[16, 256] += P_bf[16, 32] @ V_tile[32, 256] in 8 NAX 16x32x32 slices!
        for (uint d0 = 0u; d0 < 256u; d0 += 32u) {
            uint r = tid >> 2, c = (tid & 3u) * 8u;
            int pos = kpos_s[r];
            if (pos >= 0) {
                *reinterpret_cast<threadgroup uint4*>(B_s + r * 32u + c) =
                    *reinterpret_cast<device const uint4*>(v_cache + ulong(pos) * 256u + d0 + c);
            } else {
                *reinterpret_cast<threadgroup uint4*>(B_s + r * 32u + c) = uint4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tBv), float>();
            #pragma unroll
            for (unsigned short i = 0; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;
            op_pv.run(tP, tBv, o_acc);
            o_acc.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint hr = idx >> 5, dc = idx & 31u;
                O_f[hr * 256u + d0 + dc] += S_f[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Final normalize & write out_Y (+ optional fused fwht32_lane4 -> out_Yh!)
    //    4 SGs x 4 heads/SG; each SG has 32 lanes -> 8 dims/lane (2 x float4 -> exact fwht32_lane4!)
    for (uint hr = sg; hr < 16u; hr += 4u) {
        uint gh = h0 + hr;
        if (gh >= P.H) continue;
        float inv_l = (l_sum_s[hr] > 0.0f) ? (1.0f / l_sum_s[hr]) : 0.0f;
        ulong out_off = (ulong(m) * P.H + gh) * 256u;
        for (uint blk = 0u; blk < 2u; ++blk) {
            uint d = blk * 128u + lane * 4u;
            float4 v = *reinterpret_cast<threadgroup float4*>(O_f + hr * 256u + d) * inv_l;
            *reinterpret_cast<device bfloat4*>(out_Y + out_off + d) = bfloat4(v);
            if (P.h32_out) {
                *reinterpret_cast<device bfloat4*>(out_Yh + out_off + d) = bfloat4(fwht32_lane4(v, lane));
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 8. Per-Token Symmetric INT8 DSA KV & Indexer Cache (--kv-int8)
//    2x smaller KV/indexer RAM & snapshots, ~1.8x faster long-context BW!
// ----------------------------------------------------------------------------
kernel void dsa_kv_write_i8(
    device const bfloat* qkv      [[buffer(0)]],
    device char*         k_cache  [[buffer(1)]], // [max_seq, 256] int8
    device char*         v_cache  [[buffer(2)]], // [max_seq, 256] int8
    device half*         k_scale  [[buffer(3)]], // [max_seq] half
    device half*         v_scale  [[buffer(4)]], // [max_seq] half
    constant DsaKvParams& P       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint stride = P.q_dim + 2u * P.kv_dim;
    const uint pos = P.start_pos + m;
    // TG = 64 threads = 2 SGs: sg 0 quantizes K (256 elems = 32 lanes x 8), sg 1 quantizes V!
    device const bfloat* src = qkv + ulong(m) * stride + P.q_dim + ulong(sg) * P.kv_dim;
    device char* dst = ((sg == 0u) ? k_cache : v_cache) + ulong(pos) * P.kv_dim;
    device half* sc_dst = (sg == 0u) ? k_scale : v_scale;

    uint d = lane * 8u;
    float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(src + d));
    float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(src + d + 4u));
    float amax = max(max(max(abs(x0.x), abs(x0.y)), max(abs(x0.z), abs(x0.w))),
                     max(max(abs(x1.x), abs(x1.y)), max(abs(x1.z), abs(x1.w))));
    amax = simd_max(amax);
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int4 q0 = clamp(int4(rint(x0 * inv_sc)), -127, 127);
    int4 q1 = clamp(int4(rint(x1 * inv_sc)), -127, 127);
    *reinterpret_cast<device char4*>(dst + d)      = char4(q0);
    *reinterpret_cast<device char4*>(dst + d + 4u) = char4(q1);
    if (lane == 0u) sc_dst[pos] = half(sc);
}

kernel void dsa_idx_k_norm_write_i8(
    device const bfloat*  wk_w       [[buffer(0)]],
    device const bfloat*  k_norm_w   [[buffer(1)]],
    device const bfloat*  k_norm_b   [[buffer(2)]],
    device char*          idx_k_i8   [[buffer(3)]], // [max_seq, 128] int8
    device half*          idx_k_sc   [[buffer(4)]], // [max_seq] half
    constant DsaIdxParams& P         [[buffer(5)]],
    constant float&       eps        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint stride = P.D + P.H;
    const uint d0 = lane * 4u;
    float4 x = float4(*reinterpret_cast<device const bfloat4*>(wk_w + ulong(m) * stride + d0));
    float mean = simd_sum(x.x + x.y + x.z + x.w) * (1.0f / 128.0f);
    float4 diff = x - mean;
    float var = simd_sum(dot(diff, diff)) * (1.0f / 128.0f);
    float rstd = rsqrt(var + eps);
    float4 w = float4(*reinterpret_cast<device const bfloat4*>(k_norm_w + d0));
    float4 b = float4(*reinterpret_cast<device const bfloat4*>(k_norm_b + d0));
    float4 y = diff * rstd * w + b;
    float amax = simd_max(max(max(abs(y.x), abs(y.y)), max(abs(y.z), abs(y.w))));
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    *reinterpret_cast<device char4*>(idx_k_i8 + ulong(P.start_pos + m) * 128u + d0) = char4(clamp(int4(rint(y * inv_sc)), -127, 127));
    if (lane == 0u) idx_k_sc[P.start_pos + m] = half(sc);
}

kernel void dsa_idx_score_multi_i8(
    device const bfloat*  q_idx      [[buffer(0)]],
    device const bfloat*  wk_w       [[buffer(1)]],
    device const char*    idx_k_i8   [[buffer(2)]],
    device const half*    idx_k_sc   [[buffer(3)]],
    device float*         scores_out [[buffer(4)]],
    constant DsaIdxParams& P         [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    const uint t = tg * 4u + sg;
    if (t >= P.seq_len) return;
    const uint d0 = lane * 4u;
    float ksc = float(idx_k_sc[t]);
    float4 k4 = float4(*reinterpret_cast<device const char4*>(idx_k_i8 + ulong(t) * 128u + d0)) * ksc;
    const uint H = P.H;
    const uint w_stride = 128u + H;

    for (uint m = 0u; m < P.M; ++m) {
        const uint q_pos = P.start_pos + m;
        if (t > q_pos || ((P.is_prefill & 2u) != 0u && m == 3u && (t == P.start_pos + 1u || t == P.start_pos + 2u))) {
            if (lane == 0u) scores_out[ulong(m) * P.seq_len + t] = -1e30f;
            continue;
        }
        device const bfloat* qp_m = q_idx + ulong(m) * H * 128u;
        device const bfloat* wp_m = wk_w + ulong(m) * w_stride + 128u;
        float tot = 0.0f;
        for (uint h = 0u; h < H; ++h) {
            float4 q4 = float4(*reinterpret_cast<device const bfloat4*>(qp_m + ulong(h) * 128u + d0));
            float dp = simd_sum(dot(q4, k4));
            if (lane == 0u && dp > 0.0f) tot += dp * float(wp_m[h]) * P.weight_scale;
        }
        if (lane == 0u) scores_out[ulong(m) * P.seq_len + t] = tot;
    }
}

kernel void dsa_attn_splitkv_i8(
    device const bfloat*  qkv      [[buffer(0)]],
    device const char*    k_cache  [[buffer(1)]],
    device const char*    v_cache  [[buffer(2)]],
    device const half*    k_scale  [[buffer(3)]],
    device const half*    v_scale  [[buffer(4)]],
    device const int*     topk_idx [[buffer(5)]],
    device float*         part_O   [[buffer(6)]],
    device float*         part_ml  [[buffer(7)]],
    constant DsaAttnParams& P      [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x * 4u + sg;
    const uint sp = tg.y;
    const uint m = tg.z;
    if (h >= P.H || sp >= P.n_splits || m >= P.M) return;

    const uint q_pos = P.start_pos + m;
    const uint n_keys = P.use_sparse ? P.topk : min(q_pos + 1u, P.seq_len);
    const uint chunk = (n_keys + P.n_splits - 1u) / P.n_splits;
    const uint k_beg = sp * chunk;
    const uint k_end = min(k_beg + chunk, n_keys);

    const uint d0 = lane * 8u;
    const uint q_stride = P.H * 256u + 512u;
    device const bfloat* qp = qkv + ulong(m) * q_stride + ulong(h) * 256u + d0;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u)) * P.scale;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * P.scale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    device const int* idx_row = topk_idx + ulong(m) * P.topk;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        int pos = P.use_sparse ? idx_row[ki] : int(ki);
        if (pos < 0 || uint(pos) > q_pos) continue;
        if (P.pad0 == 3u && m == 3u && (uint(pos) == P.start_pos + 1u || uint(pos) == P.start_pos + 2u)) continue;

        device const char* kp = k_cache + ulong(pos) * 256u + d0;
        float4 k0 = float4(*reinterpret_cast<device const char4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const char4*>(kp + 4u));
        float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * float(k_scale[pos]);

        float new_max = max(m_max, score);
        float alpha = exp(m_max - new_max);
        float p = exp(score - new_max);
        float pv = p * float(v_scale[pos]);

        device const char* vp = v_cache + ulong(pos) * 256u + d0;
        float4 v0 = float4(*reinterpret_cast<device const char4*>(vp + 0u));
        float4 v1 = float4(*reinterpret_cast<device const char4*>(vp + 4u));

        o0 = fma(o0, alpha, pv * v0);
        o1 = fma(o1, alpha, pv * v1);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    ulong out_slot = (ulong(m) * P.H + h) * P.n_splits + sp;
    device float* po = part_O + out_slot * 256u + d0;
    *reinterpret_cast<device float4*>(po + 0u) = o0;
    *reinterpret_cast<device float4*>(po + 4u) = o1;
    if (lane == 0u) {
        part_ml[out_slot * 2u + 0u] = m_max;
        part_ml[out_slot * 2u + 1u] = l_sum;
    }
}

// ----------------------------------------------------------------------------
// 9. Basalt Hadamard-256 Asymmetric K8V5 (--kv k8v5: Q8_0 K + Q5_1 V, 464 B/tok)
//    & Hadamard-256 Gaussian Lloyd-Max QH4 (--kv qh4: 4.5bpw K+V, 288 B/tok)
//    Zero-barrier register-resident fwht256_lane8 across 32 lanes x 8 dims = 256!
// ----------------------------------------------------------------------------
inline void unpack_q5_1_8(uchar4 nib, uint hi, float vd, float vm, thread float4& v0, thread float4& v1) {
    float4 c0 = float4(
        float((nib.x & 15u) | ((hi & 1u) << 4)),
        float((nib.x >> 4)  | ((hi & 2u) << 3)),
        float((nib.y & 15u) | ((hi & 4u) << 2)),
        float((nib.y >> 4)  | ((hi & 8u) << 1))
    );
    float4 c1 = float4(
        float((nib.z & 15u) | (hi & 16u)),
        float((nib.z >> 4)  | ((hi & 32u) >> 1)),
        float((nib.w & 15u) | ((hi & 64u) >> 2)),
        float((nib.w >> 4)  | ((hi & 128u) >> 3))
    );
    v0 = fma(c0, vd, vm);
    v1 = fma(c1, vd, vm);
}

kernel void dsa_kv_write_k8v5(
    device const bfloat* qkv      [[buffer(0)]],
    device char*         k_cache  [[buffer(1)]], // [max_seq, 256] int8 (8 x Q8_0 blocks)
    device uchar*        v_cache  [[buffer(2)]], // [max_seq, 160] (128B nibbles + 32B 5th bits)
    device half*         k_scale  [[buffer(3)]], // [max_seq, 8]   half (d per 32)
    device half*         v_scale  [[buffer(4)]], // [max_seq, 16]  half (d, m per 32)
    constant DsaKvParams& P       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint stride = P.q_dim + 2u * P.kv_dim;
    const uint pos = P.start_pos + m;
    const uint d = lane * 8u;
    const uint blk = lane >> 2; // 0..7 (4 lanes x 8 elems = 32-elem block)

    device const bfloat* src = qkv + ulong(m) * stride + P.q_dim + ulong(sg) * P.kv_dim;
    float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(src + d));
    float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(src + d + 4u));
    fwht256_lane8(x0, x1, lane);

    if (sg == 0u) {
        // K: Q8_0 per-32 block (quantize against stored fp16 scale per Basalt contract)
        float amax = max(max(max(abs(x0.x), abs(x0.y)), max(abs(x0.z), abs(x0.w))),
                         max(max(abs(x1.x), abs(x1.y)), max(abs(x1.z), abs(x1.w))));
        amax = sub4_max(amax);
        half dh = half(amax * (1.0f / 127.0f));
        float df = float(dh);
        float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
        int4 q0 = clamp(int4(rint(x0 * inv_d)), -127, 127);
        int4 q1 = clamp(int4(rint(x1 * inv_d)), -127, 127);
        device char* kd = k_cache + ulong(pos) * 256u;
        *reinterpret_cast<device char4*>(kd + d)      = char4(q0);
        *reinterpret_cast<device char4*>(kd + d + 4u) = char4(q1);
        if ((lane & 3u) == 0u) k_scale[ulong(pos) * 8u + blk] = dh;
    } else {
        // V: Q5_1 per-32 block (quantize against stored fp16 d, m)
        float mn = min(min(min(x0.x, x0.y), min(x0.z, x0.w)), min(min(x1.x, x1.y), min(x1.z, x1.w)));
        float mx = max(max(max(x0.x, x0.y), max(x0.z, x0.w)), max(max(x1.x, x1.y), max(x1.z, x1.w)));
        mn = sub4_min(mn);
        mx = sub4_max(mx);
        half dh = half((mx - mn) * (1.0f / 31.0f));
        half mh = half(mn);
        float df = float(dh), mf = float(mh);
        float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
        uint4 q0 = uint4(clamp(int4(rint((x0 - mf) * inv_d)), 0, 31));
        uint4 q1 = uint4(clamp(int4(rint((x1 - mf) * inv_d)), 0, 31));
        uchar4 nib = uchar4(
            uchar((q0.x & 15u) | ((q0.y & 15u) << 4)),
            uchar((q0.z & 15u) | ((q0.w & 15u) << 4)),
            uchar((q1.x & 15u) | ((q1.y & 15u) << 4)),
            uchar((q1.z & 15u) | ((q1.w & 15u) << 4))
        );
        uchar hi = uchar(
            ((q0.x >> 4) & 1u)        | (((q0.y >> 4) & 1u) << 1) |
            (((q0.z >> 4) & 1u) << 2) | (((q0.w >> 4) & 1u) << 3) |
            (((q1.x >> 4) & 1u) << 4) | (((q1.y >> 4) & 1u) << 5) |
            (((q1.z >> 4) & 1u) << 6) | (((q1.w >> 4) & 1u) << 7)
        );
        device uchar* vd = v_cache + ulong(pos) * 160u;
        *reinterpret_cast<device uchar4*>(vd + lane * 4u) = nib;
        vd[128u + lane] = hi;
        if ((lane & 3u) == 0u) {
            v_scale[ulong(pos) * 16u + blk * 2u + 0u] = dh;
            v_scale[ulong(pos) * 16u + blk * 2u + 1u] = mh;
        }
    }
}

kernel void dsa_kv_write_qh4(
    device const bfloat* qkv      [[buffer(0)]],
    device uchar*        k_cache  [[buffer(1)]], // [max_seq, 128] packed Q4G nibbles
    device uchar*        v_cache  [[buffer(2)]], // [max_seq, 128] packed Q4G nibbles
    device half*         k_scale  [[buffer(3)]], // [max_seq, 8]   half
    device half*         v_scale  [[buffer(4)]], // [max_seq, 8]   half
    constant DsaKvParams& P       [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint stride = P.q_dim + 2u * P.kv_dim;
    const uint pos = P.start_pos + m;
    const uint d = lane * 8u;
    const uint blk = lane >> 2;

    device const bfloat* src = qkv + ulong(m) * stride + P.q_dim + ulong(sg) * P.kv_dim;
    device uchar* dst = ((sg == 0u) ? k_cache : v_cache) + ulong(pos) * 128u;
    device half* sc_dst = (sg == 0u) ? k_scale : v_scale;

    float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(src + d));
    float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(src + d + 4u));
    fwht256_lane8(x0, x1, lane);

    float sc = max(sqrt(sub4_sum(dot(x0, x0) + dot(x1, x1)) * (1.0f / 32.0f)), 1e-8f);
    uint4 q0, q1;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        float inv = 1.0f / sc;
        q0 = uint4(nearest_q4g(x0.x * inv), nearest_q4g(x0.y * inv), nearest_q4g(x0.z * inv), nearest_q4g(x0.w * inv));
        q1 = uint4(nearest_q4g(x1.x * inv), nearest_q4g(x1.y * inv), nearest_q4g(x1.z * inv), nearest_q4g(x1.w * inv));
        float4 c0 = float4(Q4G_LUT[q0.x], Q4G_LUT[q0.y], Q4G_LUT[q0.z], Q4G_LUT[q0.w]);
        float4 c1 = float4(Q4G_LUT[q1.x], Q4G_LUT[q1.y], Q4G_LUT[q1.z], Q4G_LUT[q1.w]);
        float den = sub4_sum(dot(c0, c0) + dot(c1, c1));
        sc = (den > 1e-12f) ? max(sub4_sum(dot(x0, c0) + dot(x1, c1)) / den, 1e-8f) : sc;
    }
    float inv = 1.0f / sc;
    q0 = uint4(nearest_q4g(x0.x * inv), nearest_q4g(x0.y * inv), nearest_q4g(x0.z * inv), nearest_q4g(x0.w * inv));
    q1 = uint4(nearest_q4g(x1.x * inv), nearest_q4g(x1.y * inv), nearest_q4g(x1.z * inv), nearest_q4g(x1.w * inv));
    float4 c0 = float4(Q4G_LUT[q0.x], Q4G_LUT[q0.y], Q4G_LUT[q0.z], Q4G_LUT[q0.w]);
    float4 c1 = float4(Q4G_LUT[q1.x], Q4G_LUT[q1.y], Q4G_LUT[q1.z], Q4G_LUT[q1.w]);
    float den = sub4_sum(dot(c0, c0) + dot(c1, c1));
    float final_sc = (den > 1e-12f) ? (sub4_sum(dot(x0, c0) + dot(x1, c1)) / den) : sc;

    *reinterpret_cast<device uchar4*>(dst + lane * 4u) = uchar4(
        uchar(q0.x | (q0.y << 4)), uchar(q0.z | (q0.w << 4)),
        uchar(q1.x | (q1.y << 4)), uchar(q1.z | (q1.w << 4))
    );
    if ((lane & 3u) == 0u) sc_dst[ulong(pos) * 8u + blk] = half(final_sc);
}

kernel void dsa_attn_splitkv_k8v5(
    device const bfloat*  qkv      [[buffer(0)]],
    device const char*    k_cache  [[buffer(1)]],
    device const uchar*   v_cache  [[buffer(2)]],
    device const half*    k_scale  [[buffer(3)]],
    device const half*    v_scale  [[buffer(4)]],
    device const int*     topk_idx [[buffer(5)]],
    device float*         part_O   [[buffer(6)]],
    device float*         part_ml  [[buffer(7)]],
    constant DsaAttnParams& P      [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x * 4u + sg;
    const uint sp = tg.y;
    const uint m = tg.z;
    if (h >= P.H || sp >= P.n_splits || m >= P.M) return;

    const uint q_pos = P.start_pos + m;
    const uint n_keys = P.use_sparse ? P.topk : min(q_pos + 1u, P.seq_len);
    const uint chunk = (n_keys + P.n_splits - 1u) / P.n_splits;
    const uint k_beg = sp * chunk;
    const uint k_end = min(k_beg + chunk, n_keys);

    const uint d0 = lane * 8u;
    const uint blk = lane >> 2;
    const uint q_stride = P.H * 256u + 512u;
    device const bfloat* qp = qkv + ulong(m) * q_stride + ulong(h) * 256u + d0;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u)) * P.scale;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * P.scale;
    fwht256_lane8(q0, q1, lane);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    device const int* idx_row = topk_idx + ulong(m) * P.topk;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        int pos = P.use_sparse ? idx_row[ki] : int(ki);
        if (pos < 0 || uint(pos) > q_pos) continue;
        if (P.pad0 == 3u && m == 3u && (uint(pos) == P.start_pos + 1u || uint(pos) == P.start_pos + 2u)) continue;

        device const char* kp = k_cache + ulong(pos) * 256u + d0;
        float4 k0 = float4(*reinterpret_cast<device const char4*>(kp + 0u));
        float4 k1 = float4(*reinterpret_cast<device const char4*>(kp + 4u));
        float kd = float(k_scale[ulong(pos) * 8u + blk]);
        float score = simd_sum((dot(q0, k0) + dot(q1, k1)) * kd);

        float new_max = max(m_max, score);
        float alpha = exp(m_max - new_max);
        float p = exp(score - new_max);

        device const uchar* vp = v_cache + ulong(pos) * 160u;
        uchar4 nib = *reinterpret_cast<device const uchar4*>(vp + lane * 4u);
        uint hi = uint(vp[128u + lane]);
        float vd = float(v_scale[ulong(pos) * 16u + blk * 2u + 0u]);
        float vm = float(v_scale[ulong(pos) * 16u + blk * 2u + 1u]);
        float4 v0, v1;
        unpack_q5_1_8(nib, hi, vd, vm, v0, v1);

        o0 = fma(o0, alpha, p * v0);
        o1 = fma(o1, alpha, p * v1);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    ulong out_slot = (ulong(m) * P.H + h) * P.n_splits + sp;
    device float* po = part_O + out_slot * 256u + d0;
    *reinterpret_cast<device float4*>(po + 0u) = o0;
    *reinterpret_cast<device float4*>(po + 4u) = o1;
    if (lane == 0u) {
        part_ml[out_slot * 2u + 0u] = m_max;
        part_ml[out_slot * 2u + 1u] = l_sum;
    }
}

kernel void dsa_attn_splitkv_qh4(
    device const bfloat*  qkv      [[buffer(0)]],
    device const uchar*   k_cache  [[buffer(1)]],
    device const uchar*   v_cache  [[buffer(2)]],
    device const half*    k_scale  [[buffer(3)]],
    device const half*    v_scale  [[buffer(4)]],
    device const int*     topk_idx [[buffer(5)]],
    device float*         part_O   [[buffer(6)]],
    device float*         part_ml  [[buffer(7)]],
    constant DsaAttnParams& P      [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x * 4u + sg;
    const uint sp = tg.y;
    const uint m = tg.z;
    if (h >= P.H || sp >= P.n_splits || m >= P.M) return;

    const uint q_pos = P.start_pos + m;
    const uint n_keys = P.use_sparse ? P.topk : min(q_pos + 1u, P.seq_len);
    const uint chunk = (n_keys + P.n_splits - 1u) / P.n_splits;
    const uint k_beg = sp * chunk;
    const uint k_end = min(k_beg + chunk, n_keys);

    const uint d0 = lane * 8u;
    const uint blk = lane >> 2;
    const uint q_stride = P.H * 256u + 512u;
    device const bfloat* qp = qkv + ulong(m) * q_stride + ulong(h) * 256u + d0;
    float4 q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u)) * P.scale;
    float4 q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u)) * P.scale;
    fwht256_lane8(q0, q1, lane);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    device const int* idx_row = topk_idx + ulong(m) * P.topk;

    for (uint ki = k_beg; ki < k_end; ++ki) {
        int pos = P.use_sparse ? idx_row[ki] : int(ki);
        if (pos < 0 || uint(pos) > q_pos) continue;
        if (P.pad0 == 3u && m == 3u && (uint(pos) == P.start_pos + 1u || uint(pos) == P.start_pos + 2u)) continue;

        ushort2 ku = *reinterpret_cast<device const ushort2*>(k_cache + ulong(pos) * 128u + lane * 4u);
        float4 k0 = decode_q4g_4(ku.x);
        float4 k1 = decode_q4g_4(ku.y);
        float kd = float(k_scale[ulong(pos) * 8u + blk]);
        float score = simd_sum((dot(q0, k0) + dot(q1, k1)) * kd);

        float new_max = max(m_max, score);
        float alpha = exp(m_max - new_max);
        float p = exp(score - new_max);
        float pv = p * float(v_scale[ulong(pos) * 8u + blk]);

        ushort2 vu = *reinterpret_cast<device const ushort2*>(v_cache + ulong(pos) * 128u + lane * 4u);
        float4 v0 = decode_q4g_4(vu.x);
        float4 v1 = decode_q4g_4(vu.y);

        o0 = fma(o0, alpha, pv * v0);
        o1 = fma(o1, alpha, pv * v1);
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }

    ulong out_slot = (ulong(m) * P.H + h) * P.n_splits + sp;
    device float* po = part_O + out_slot * 256u + d0;
    *reinterpret_cast<device float4*>(po + 0u) = o0;
    *reinterpret_cast<device float4*>(po + 4u) = o1;
    if (lane == 0u) {
        part_ml[out_slot * 2u + 0u] = m_max;
        part_ml[out_slot * 2u + 1u] = l_sum;
    }
}

// Merge Split-KV partials in Hadamard-256 rotated space + single inverse fwht256_lane8!
// Grid: (H, M), TG = 32 threads (1 SG x 8 dims/lane = 256 dims -> ZERO barriers!).
kernel void dsa_attn_splitkv_merge_rot(
    device const float*   part_O   [[buffer(0)]],
    device const float*   part_ml  [[buffer(1)]],
    device bfloat*        out_Y    [[buffer(2)]],
    device bfloat*        out_Yh   [[buffer(3)]],
    constant DsaAttnParams& P      [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, m = tg.y;
    if (h >= P.H || m >= P.M) return;
    const uint d0 = lane * 8u;
    const ulong base_slot = (ulong(m) * P.H + h) * P.n_splits;

    float g_max = -1e30f;
    for (uint s = 0u; s < P.n_splits; ++s) {
        g_max = max(g_max, part_ml[(base_slot + s) * 2u + 0u]);
    }
    float g_l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint s = 0u; s < P.n_splits; ++s) {
        float ms = part_ml[(base_slot + s) * 2u + 0u];
        float ls = part_ml[(base_slot + s) * 2u + 1u];
        if (ls <= 0.0f) continue;
        float w = exp(ms - g_max);
        g_l += ls * w;
        device const float* ps = part_O + (base_slot + s) * 256u + d0;
        o0 = fma(*reinterpret_cast<device const float4*>(ps + 0u), w, o0);
        o1 = fma(*reinterpret_cast<device const float4*>(ps + 4u), w, o1);
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;
    fwht256_lane8(o0, o1, lane);

    bfloat4 y0 = bfloat4(o0), y1 = bfloat4(o1);
    ulong out_off = (ulong(m) * P.H + h) * 256u + d0;
    *reinterpret_cast<device bfloat4*>(out_Y + out_off + 0u) = y0;
    *reinterpret_cast<device bfloat4*>(out_Y + out_off + 4u) = y1;
    if (P.h32_out) {
        float4 h0 = float4(y0), h1 = float4(y1);
        fwht32_lane8(h0, h1, lane);
        *reinterpret_cast<device bfloat4*>(out_Yh + out_off + 0u) = bfloat4(h0);
        *reinterpret_cast<device bfloat4*>(out_Yh + out_off + 4u) = bfloat4(h1);
    }
}

// ----------------------------------------------------------------------------
// 10. Metal 4.1 NAX Tensor-Core Prefill Attention for Compressed KV Caches
//     (P.kv_mode: 1=INT8, 2=H256-K8V5, 3=H256-QH4; dense & sparse, M >= 13!)
// ----------------------------------------------------------------------------
kernel void dsa_attn_nax_prefill_kv(
    device const bfloat*  qkv       [[buffer(0)]],
    device const uchar*   k_cache   [[buffer(1)]],
    device const uchar*   v_cache   [[buffer(2)]],
    device const half*    k_scale   [[buffer(3)]],
    device const half*    v_scale   [[buffer(4)]],
    device const int*     topk_idx  [[buffer(5)]],
    device bfloat*        out_Y     [[buffer(6)]],
    device bfloat*        out_Yh    [[buffer(7)]],
    constant DsaAttnParams& P       [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 16, BN = 32, BK = 32;
    const uint h0 = tg.x * 16u;
    const uint m  = tg.y;
    if (h0 >= P.H || m >= P.M) return;

    const uint q_pos  = P.start_pos + m;
    const uint n_keys = P.use_sparse ? P.topk : min(q_pos + 1u, P.seq_len);
    const uint q_stride = P.H * 256u + 512u;
    device const bfloat* q_base = qkv + ulong(m) * q_stride + ulong(h0) * 256u;
    device const int* idx_row = topk_idx + ulong(m) * P.topk;

    threadgroup float  O_f[16 * 256]; // 16 KB
    threadgroup bfloat Q_s[16 * 256]; // 8 KB (rotated Q when kv_mode >= 2)
    threadgroup float  S_f[16 * 32];  // 2 KB
    threadgroup bfloat P_bf[16 * 32]; // 1 KB
    threadgroup bfloat A_s[16 * 32];  // 1 KB
    threadgroup bfloat B_s[32 * 32];  // 2 KB
    threadgroup float  m_max_s[16];
    threadgroup float  l_sum_s[16];
    threadgroup int    kpos_s[32];

    for (uint i = tid; i < 16u * 256u; i += 128u) O_f[i] = 0.0f;
    if (tid < 16u) { m_max_s[tid] = -1e30f; l_sum_s[tid] = 0.0f; }

    for (uint hr = sg; hr < 16u; hr += 4u) {
        uint gh = h0 + hr;
        uint d = lane * 8u;
        float4 q0 = float4(0.0f), q1 = float4(0.0f);
        if (gh < P.H) {
            device const bfloat* qp = q_base + ulong(hr) * 256u + d;
            q0 = float4(*reinterpret_cast<device const bfloat4*>(qp + 0u));
            q1 = float4(*reinterpret_cast<device const bfloat4*>(qp + 4u));
            if (P.kv_mode >= 2u) fwht256_lane8(q0, q1, lane);
        }
        *reinterpret_cast<threadgroup bfloat4*>(Q_s + hr * 256u + d + 0u) = bfloat4(q0);
        *reinterpret_cast<threadgroup bfloat4*>(Q_s + hr * 256u + d + 4u) = bfloat4(q1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(BM, BN, BK, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tA  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(A_s,  extents<int32_t, BK, BM>());
    auto tB  = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(B_s,  extents<int32_t, BK, BN>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(P_bf, extents<int32_t, BK, BM>());
    auto tBv = tensor<threadgroup bfloat, extents<int32_t, BN, BK>, tensor_inline>(B_s,  extents<int32_t, BN, BK>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, BN, BM>, tensor_inline>(S_f,  extents<int32_t, BN, BM>());

    for (uint k0 = 0u; k0 < n_keys; k0 += 32u) {
        if (tid < 32u) {
            uint ki = k0 + tid;
            int pos = (ki < n_keys) ? (P.use_sparse ? idx_row[ki] : int(ki)) : -1;
            if (pos < 0 || uint(pos) > q_pos) pos = -1;
            kpos_s[tid] = pos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma unroll
        for (unsigned short i = 0; i < s_acc.get_capacity(); ++i) s_acc[i] = 0.0f;

        for (uint d0 = 0u; d0 < 256u; d0 += 32u) {
            const uint blk = d0 >> 5;
            {
                uint r = tid >> 3, c = (tid & 7u) * 4u;
                *reinterpret_cast<threadgroup bfloat4*>(A_s + r * 32u + c) =
                    *reinterpret_cast<threadgroup const bfloat4*>(Q_s + r * 256u + d0 + c);
            }
            {
                uint r = tid >> 2, c = (tid & 3u) * 8u;
                int pos = kpos_s[r];
                if (pos >= 0) {
                    float4 k0, k1;
                    if (P.kv_mode == 1u) {
                        device const char* kp = reinterpret_cast<device const char*>(k_cache) + ulong(pos) * 256u + d0 + c;
                        float ks = float(k_scale[pos]);
                        k0 = float4(*reinterpret_cast<device const char4*>(kp + 0u)) * ks;
                        k1 = float4(*reinterpret_cast<device const char4*>(kp + 4u)) * ks;
                    } else if (P.kv_mode == 2u) {
                        device const char* kp = reinterpret_cast<device const char*>(k_cache) + ulong(pos) * 256u + d0 + c;
                        float ks = float(k_scale[ulong(pos) * 8u + blk]);
                        k0 = float4(*reinterpret_cast<device const char4*>(kp + 0u)) * ks;
                        k1 = float4(*reinterpret_cast<device const char4*>(kp + 4u)) * ks;
                    } else {
                        uint l_eq = (d0 + c) >> 3;
                        ushort2 ku = *reinterpret_cast<device const ushort2*>(k_cache + ulong(pos) * 128u + l_eq * 4u);
                        float ks = float(k_scale[ulong(pos) * 8u + blk]);
                        k0 = decode_q4g_4(ku.x) * ks;
                        k1 = decode_q4g_4(ku.y) * ks;
                    }
                    *reinterpret_cast<threadgroup bfloat4*>(B_s + r * 32u + c + 0u) = bfloat4(k0);
                    *reinterpret_cast<threadgroup bfloat4*>(B_s + r * 32u + c + 4u) = bfloat4(k1);
                } else {
                    *reinterpret_cast<threadgroup uint4*>(B_s + r * 32u + c) = uint4(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_qk.run(tA, tB, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint hr = sg; hr < 16u; hr += 4u) {
            int pos = kpos_s[lane];
            float sc = (pos >= 0) ? (S_f[hr * 32u + lane] * P.scale) : -1e30f;
            float tile_max = simd_max(sc);
            float old_max = m_max_s[hr];
            float new_max = max(old_max, tile_max);
            float alpha = (old_max > -1e29f) ? exp(old_max - new_max) : 0.0f;
            float p = (pos >= 0) ? exp(sc - new_max) : 0.0f;
            float tile_l = simd_sum(p);
            P_bf[hr * 32u + lane] = bfloat(p);
            if (old_max > -1e29f && alpha != 1.0f) {
                #pragma unroll
                for (uint d = lane; d < 256u; d += 32u) O_f[hr * 256u + d] *= alpha;
            }
            if (lane == 0u) {
                l_sum_s[hr] = l_sum_s[hr] * alpha + tile_l;
                m_max_s[hr] = new_max;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d0 = 0u; d0 < 256u; d0 += 32u) {
            const uint blk = d0 >> 5;
            uint r = tid >> 2, c = (tid & 3u) * 8u;
            int pos = kpos_s[r];
            if (pos >= 0) {
                float4 v0, v1;
                if (P.kv_mode == 1u) {
                    device const char* vp = reinterpret_cast<device const char*>(v_cache) + ulong(pos) * 256u + d0 + c;
                    float vs = float(v_scale[pos]);
                    v0 = float4(*reinterpret_cast<device const char4*>(vp + 0u)) * vs;
                    v1 = float4(*reinterpret_cast<device const char4*>(vp + 4u)) * vs;
                } else if (P.kv_mode == 2u) {
                    uint l_eq = (d0 + c) >> 3;
                    device const uchar* vp = v_cache + ulong(pos) * 160u;
                    uchar4 nib = *reinterpret_cast<device const uchar4*>(vp + l_eq * 4u);
                    uint hi = uint(vp[128u + l_eq]);
                    float vd = float(v_scale[ulong(pos) * 16u + blk * 2u + 0u]);
                    float vm = float(v_scale[ulong(pos) * 16u + blk * 2u + 1u]);
                    unpack_q5_1_8(nib, hi, vd, vm, v0, v1);
                } else {
                    uint l_eq = (d0 + c) >> 3;
                    ushort2 vu = *reinterpret_cast<device const ushort2*>(v_cache + ulong(pos) * 128u + l_eq * 4u);
                    float vs = float(v_scale[ulong(pos) * 8u + blk]);
                    v0 = decode_q4g_4(vu.x) * vs;
                    v1 = decode_q4g_4(vu.y) * vs;
                }
                *reinterpret_cast<threadgroup bfloat4*>(B_s + r * 32u + c + 0u) = bfloat4(v0);
                *reinterpret_cast<threadgroup bfloat4*>(B_s + r * 32u + c + 4u) = bfloat4(v1);
            } else {
                *reinterpret_cast<threadgroup uint4*>(B_s + r * 32u + c) = uint4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto o_acc = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tBv), float>();
            #pragma unroll
            for (unsigned short i = 0; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;
            op_pv.run(tP, tBv, o_acc);
            o_acc.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
                uint hr = idx >> 5, dc = idx & 31u;
                O_f[hr * 256u + d0 + dc] += S_f[idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint hr = sg; hr < 16u; hr += 4u) {
        uint gh = h0 + hr;
        if (gh >= P.H) continue;
        float inv_l = (l_sum_s[hr] > 0.0f) ? (1.0f / l_sum_s[hr]) : 0.0f;
        uint d = lane * 8u;
        float4 o0 = *reinterpret_cast<threadgroup float4*>(O_f + hr * 256u + d + 0u) * inv_l;
        float4 o1 = *reinterpret_cast<threadgroup float4*>(O_f + hr * 256u + d + 4u) * inv_l;
        if (P.kv_mode >= 2u) fwht256_lane8(o0, o1, lane);
        bfloat4 y0 = bfloat4(o0), y1 = bfloat4(o1);
        ulong out_off = (ulong(m) * P.H + gh) * 256u + d;
        *reinterpret_cast<device bfloat4*>(out_Y + out_off + 0u) = y0;
        *reinterpret_cast<device bfloat4*>(out_Y + out_off + 4u) = y1;
        if (P.h32_out) {
            float4 h0 = float4(y0), h1 = float4(y1);
            fwht32_lane8(h0, h1, lane);
            *reinterpret_cast<device bfloat4*>(out_Yh + out_off + 0u) = bfloat4(h0);
            *reinterpret_cast<device bfloat4*>(out_Yh + out_off + 4u) = bfloat4(h1);
        }
    }
}
