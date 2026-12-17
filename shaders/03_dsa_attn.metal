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
