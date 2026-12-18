// ============================================================================
// m5x — 02_gdp_linear.metal
// Mistral 5 Gated DeltaProduct (GDP, num_householder=3) Metal 4.1 kernels:
//   - Fused causal depthwise conv1d (K=4) + SiLU (decode/verify + chunked prefill)
//   - Fused log-decay (softplus + optional lower_bound) + FP32 beta sigmoid
//   - Register-resident zero-barrier FP32 Householder-3 recurrence (S[H, 64, 128])
//   - ReplaySSM: zero-snapshot verify + single-launch batched commit across all GDP layers
//   - Mamba2 Gated RMSNorm (norm_before_gate=False: rmsnorm(o * silu(gate)) * w)
//     with optional fused H32 epilogue for QH4 wo projection!
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Causal Depthwise Conv1d (K=4) + SiLU on packed qkv_gate [M, C + O_dim]
//    In-place updates qkv portion [0..C-1] for each token, preserving gate [C..C+O-1]!
//    Note: qkv_stride = C + O_dim.
// ----------------------------------------------------------------------------
kernel void gdp_conv1d_silu_decode(
    device bfloat*          qkv_gate   [[buffer(0)]], // [M, stride] (in-place on [0..C-1])
    device const bfloat*    conv_w     [[buffer(1)]], // [C, 4]
    device bfloat*          conv_state [[buffer(2)]], // [3, C] (oldest..newest)
    device bfloat*          conv_win   [[buffer(3)]], // [3 + max_spec_M, C] (ReplaySSM staging)
    constant GdpConvParams& P          [[buffer(4)]], // M, C, conv_k (=4), is_spec_verify
    constant uint&          row_stride [[buffer(5)]], // C + o_dim
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    const uint c = tg * 128u + tid;
    if (c >= P.C) return;
    const uint M = P.M;
    const uint C = P.C;

    float w0 = float(conv_w[ulong(c) * 4u + 0u]);
    float w1 = float(conv_w[ulong(c) * 4u + 1u]);
    float w2 = float(conv_w[ulong(c) * 4u + 2u]);
    float w3 = float(conv_w[ulong(c) * 4u + 3u]);

    float h0 = float(conv_state[0u * C + c]);
    float h1 = float(conv_state[1u * C + c]);
    float h2 = float(conv_state[2u * C + c]);

    if (P.is_spec_verify) {
        conv_win[0u * C + c] = bfloat(h0);
        conv_win[1u * C + c] = bfloat(h1);
        conv_win[2u * C + c] = bfloat(h2);
    }

    for (uint m = 0u; m < M; ++m) {
        float x = float(qkv_gate[ulong(m) * row_stride + c]);
        if (P.is_spec_verify) {
            conv_win[(3u + m) * C + c] = bfloat(x);
        }
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        qkv_gate[ulong(m) * row_stride + c] = bfloat(fast_silu(y));
        h0 = h1; h1 = h2; h2 = x;
    }

    if (!P.is_spec_verify) {
        conv_state[0u * C + c] = bfloat(h0);
        conv_state[1u * C + c] = bfloat(h1);
        conv_state[2u * C + c] = bfloat(h2);
    }
}

// Token-chunk-parallel causal conv1d + SiLU for prefill (reads raw qkv_gate, writes qkv_conv)
// Zero read/write race across chunks! Separate tiny tail kernel saves final 3 raw rows to conv_state.
kernel void gdp_conv1d_silu_prefill(
    device const bfloat*    qkv_raw    [[buffer(0)]], // [M, row_stride]
    device bfloat*          qkv_out    [[buffer(1)]], // [M, C]
    device const bfloat*    conv_w     [[buffer(2)]], // [C, 4]
    device const bfloat*    conv_state [[buffer(3)]], // [3, C]
    constant GdpConvParams& P          [[buffer(4)]],
    constant uint&          row_stride [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr uint CHUNK = 16u;
    const uint c = tg.x * 128u + tid;
    const uint m0 = tg.y * CHUNK;
    if (c >= P.C || m0 >= P.M) return;
    const uint C = P.C;

    float w0 = float(conv_w[ulong(c) * 4u + 0u]);
    float w1 = float(conv_w[ulong(c) * 4u + 1u]);
    float w2 = float(conv_w[ulong(c) * 4u + 2u]);
    float w3 = float(conv_w[ulong(c) * 4u + 3u]);

    auto get_in = [&](int idx) -> float {
        if (idx < 0) return float(conv_state[ulong(idx + 3) * C + c]);
        return float(qkv_raw[ulong(idx) * row_stride + c]);
    };

    float h0 = get_in(int(m0) - 3);
    float h1 = get_in(int(m0) - 2);
    float h2 = get_in(int(m0) - 1);
    const uint m_end = min(m0 + CHUNK, P.M);
    for (uint m = m0; m < m_end; ++m) {
        float x = float(qkv_raw[ulong(m) * row_stride + c]);
        float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        qkv_out[ulong(m) * C + c] = bfloat(fast_silu(y));
        h0 = h1; h1 = h2; h2 = x;
    }
}

kernel void gdp_conv1d_save_state(
    device const bfloat* qkv_raw    [[buffer(0)]], // [M, row_stride]
    device bfloat*       conv_state [[buffer(1)]], // [3, C]
    constant GdpConvParams& P       [[buffer(2)]],
    constant uint&       row_stride [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    const uint c = tg * 128u + tid;
    if (c >= P.C) return;
    const uint C = P.C;
    const int M = int(P.M);
    bfloat s0 = conv_state[0u * C + c];
    bfloat s1 = conv_state[1u * C + c];
    bfloat s2 = conv_state[2u * C + c];
    auto pick = [&](int idx) -> bfloat {
        if (idx >= 0) return qkv_raw[ulong(idx) * row_stride + c];
        if (idx == -1) return s2;
        if (idx == -2) return s1;
        return s0;
    };
    bfloat n0 = pick(M - 3);
    bfloat n1 = pick(M - 2);
    bfloat n2 = pick(M - 1);
    conv_state[0u * C + c] = n0;
    conv_state[1u * C + c] = n1;
    conv_state[2u * C + c] = n2;
}

// ----------------------------------------------------------------------------
// 2. Fused Log-Decay + FP32 Beta Sigmoid
//    Input decay_beta is [M, H + H*num_hh] BF16 (from stacked w_decay_beta).
// ----------------------------------------------------------------------------
kernel void gdp_decay_beta(
    device const bfloat*     decay_beta [[buffer(0)]], // [M, H * (1 + num_hh)]
    device const bfloat*     A_log      [[buffer(1)]], // [H]
    device const bfloat*     dt_bias    [[buffer(2)]], // [H]
    device float*            out_g      [[buffer(3)]], // [M, H]
    device float*            out_beta   [[buffer(4)]], // [M, H, num_hh]
    constant GdpDecayParams& P          [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    const uint idx = tg * 128u + tid;
    const uint total = P.M * P.H;
    if (idx >= total) return;
    const uint m = idx / P.H;
    const uint h = idx % P.H;
    const uint stride = P.H * (1u + P.num_hh);

    float d_in = float(decay_beta[ulong(m) * stride + h]);
    float x = d_in + float(dt_bias[h]);
    float sp = (x <= 20.0f) ? log(1.0f + exp(x)) : x;
    float g = -exp(float(A_log[h])) * sp;
    if (P.has_lb) g = max(g, P.lb);
    out_g[idx] = g;

    device const bfloat* bp = decay_beta + ulong(m) * stride + P.H + h * P.num_hh;
    device float* obp = out_beta + ulong(idx) * P.num_hh;
    for (uint r = 0u; r < P.num_hh; ++r) {
        obp[r] = fast_sigmoid(float(bp[r]));
    }
}

// ----------------------------------------------------------------------------
// 3. Register-Resident Zero-Barrier FP32 GDP Householder-3 Recurrence
//    State layout: S[H, V_dim=64, K_dim=128] FP32.
//    Grid: (H, 4) -> 4 TGs per head, each TG handles 16 dv rows (4 SGs x 4 rows).
//    Each SG (32 lanes) owns 4 dv rows; each lane owns 4 contiguous dk elements
//    (dk = lane*4 .. lane*4+3 -> covers all K_dim=128 in 1 simdgroup!).
//    ZERO shared memory, ZERO barriers inside token loop!
//    Supports M=1 decode, M=2..12 ReplaySSM verify (S read-only!), and M>=13 prefill!
// ----------------------------------------------------------------------------
kernel void gdp_recurrence(
    device const bfloat*     qkv_buf  [[buffer(0)]], // [M, row_stride] (q|k|v[|gate])
    device const float*      g_buf    [[buffer(1)]], // [M, H]
    device const float*      beta_buf [[buffer(2)]], // [M, H, num_hh]
    device float*            S_state  [[buffer(3)]], // [H, 64, 128] FP32
    device bfloat*           O_out    [[buffer(4)]], // [M, H, 64] BF16
    // ReplaySSM compact save buffers (only written when is_spec_verify == 1)
    device float*            rep_k    [[buffer(5)]], // [M, k_dim]
    device bfloat*           rep_v    [[buffer(6)]], // [M, v_dim]
    device float*            rep_g    [[buffer(7)]], // [M, H]
    device float*            rep_beta [[buffer(8)]], // [M, H, num_hh]
    constant GdpRecurParams& P        [[buffer(9)]],
    constant uint&           row_stride [[buffer(10)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x;
    const uint dv_tile = tg.y; // 0..3 -> 16 dv rows per TG
    if (h >= P.H) return;
    const uint dv0 = dv_tile * 16u + sg * 4u;
    const uint dk0 = lane * 4u;

    device float* sp = S_state + ulong(h) * 64u * 128u;
    float4 s0 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 0u) * 128u + dk0);
    float4 s1 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 1u) * 128u + dk0);
    float4 s2 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 2u) * 128u + dk0);
    float4 s3 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 3u) * 128u + dk0);

    const uint M = P.M;
    const uint H = P.H;
    const uint q_off = 0u;
    const uint k_off = P.q_dim;
    const uint v_off = P.q_dim + P.k_dim;
    const uint num_hh = P.num_hh;

    for (uint m = 0u; m < M; ++m) {
        device const bfloat* row_p = qkv_buf + ulong(m) * row_stride;
        float g = g_buf[ulong(m) * H + h];
        float dec = exp(g);
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;

        if (P.is_spec_verify && dv_tile == 0u && sg == 0u && lane == 0u) {
            rep_g[ulong(m) * H + h] = g;
        }

        // Apply num_householder (=3) sequential rank-1 delta-rule updates in registers!
        for (uint r = 0u; r < num_hh; ++r) {
            uint k_idx = (h * num_hh + r) * 128u + dk0;
            float4 k4 = float4(*reinterpret_cast<device const bfloat4*>(row_p + k_off + k_idx));
            float k_inv = rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);
            float4 kn = k4 * k_inv;

            float b = beta_buf[(ulong(m) * H + h) * num_hh + r];

            uint v_base = (h * num_hh + r) * 64u + dv0;
            float4 v4 = float4(*reinterpret_cast<device const bfloat4*>(row_p + v_off + v_base));

            if (P.is_spec_verify) {
                if (dv_tile == 0u && sg == 0u) {
                    *reinterpret_cast<device float4*>(rep_k + ulong(m) * P.k_dim + k_idx) = kn;
                    if (lane == 0u) rep_beta[(ulong(m) * H + h) * num_hh + r] = b;
                }
                if (lane == 0u) {
                    *reinterpret_cast<device bfloat4*>(rep_v + ulong(m) * P.v_dim + v_base) = bfloat4(v4);
                }
            }

            float vh0 = simd_sum(dot(s0, kn));
            float vh1 = simd_sum(dot(s1, kn));
            float vh2 = simd_sum(dot(s2, kn));
            float vh3 = simd_sum(dot(s3, kn));

            s0 = fma(kn, b * (v4.x - vh0), s0);
            s1 = fma(kn, b * (v4.y - vh1), s1);
            s2 = fma(kn, b * (v4.z - vh2), s2);
            s3 = fma(kn, b * (v4.w - vh3), s3);
        }

        // Read output: o = S @ (l2norm(q) * scale)
        uint q_idx = h * 128u + dk0;
        float4 q4 = float4(*reinterpret_cast<device const bfloat4*>(row_p + q_off + q_idx));
        float q_inv = rsqrt(simd_sum(dot(q4, q4)) + 1e-6f) * P.q_scale;
        float4 qn = q4 * q_inv;

        float o0 = simd_sum(dot(s0, qn));
        float o1 = simd_sum(dot(s1, qn));
        float o2 = simd_sum(dot(s2, qn));
        float o3 = simd_sum(dot(s3, qn));
        if (lane == 0u) {
            device bfloat* op = O_out + (ulong(m) * H + h) * 64u + dv0;
            *reinterpret_cast<device bfloat4*>(op) = bfloat4(float4(o0, o1, o2, o3));
        }
    }

    if (!P.is_spec_verify) {
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 0u) * 128u + dk0) = s0;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 1u) * 128u + dk0) = s1;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 2u) * 128u + dk0) = s2;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 3u) * 128u + dk0) = s3;
    }
}

// ----------------------------------------------------------------------------
// 4. ReplaySSM Batched Commit Across ALL GDP Layers (1 single GPU dispatch!)
//    Grid: (H, 4, n_gdp_layers) for S_state commit, plus conv_state commit!
// ----------------------------------------------------------------------------
kernel void gdp_replay_commit_ssm(
    device float*             all_S        [[buffer(0)]], // [n_layers, H, 64, 128]
    device const float*       all_rep_k    [[buffer(1)]], // [n_layers, max_spec_M, H*3*128]
    device const bfloat*      all_rep_v    [[buffer(2)]], // [n_layers, max_spec_M, H*3*64]
    device const float*       all_rep_g    [[buffer(3)]], // [n_layers, max_spec_M, H]
    device const float*       all_rep_beta [[buffer(4)]], // [n_layers, max_spec_M, H*3]
    constant GdpCommitParams& P            [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint3 tg  [[threadgroup_position_in_grid]]
) {
    const uint h = tg.x, dv_tile = tg.y, lid = tg.z;
    if (h >= P.H || lid >= P.n_layers) return;
    const uint dv0 = dv_tile * 16u + sg * 4u;
    const uint dk0 = lane * 4u;
    const uint H = P.H, num_hh = P.num_hh;
    const uint k_dim = H * num_hh * 128u;
    const uint v_dim = H * num_hh * 64u;

    device float* sp = all_S + (ulong(lid) * H + h) * 64u * 128u;
    float4 s0 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 0u) * 128u + dk0);
    float4 s1 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 1u) * 128u + dk0);
    float4 s2 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 2u) * 128u + dk0);
    float4 s3 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 3u) * 128u + dk0);

    device const float*  rk_l = all_rep_k    + ulong(lid) * P.max_spec_M * k_dim;
    device const bfloat* rv_l = all_rep_v    + ulong(lid) * P.max_spec_M * v_dim;
    device const float*  rg_l = all_rep_g    + ulong(lid) * P.max_spec_M * H;
    device const float*  rb_l = all_rep_beta + ulong(lid) * P.max_spec_M * H * num_hh;

    for (uint m = 0u; m < P.n_keep; ++m) {
        uint mi = (P.pad0 != 0u && m == 1u) ? 3u : m;
        float dec = exp(rg_l[ulong(mi) * H + h]);
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        for (uint r = 0u; r < num_hh; ++r) {
            uint k_idx = (h * num_hh + r) * 128u + dk0;
            float4 kn = *reinterpret_cast<device const float4*>(rk_l + ulong(mi) * k_dim + k_idx);
            float b = rb_l[(ulong(mi) * H + h) * num_hh + r];
            uint v_base = (h * num_hh + r) * 64u + dv0;
            float4 v4 = float4(*reinterpret_cast<device const bfloat4*>(rv_l + ulong(mi) * v_dim + v_base));

            float vh0 = simd_sum(dot(s0, kn));
            float vh1 = simd_sum(dot(s1, kn));
            float vh2 = simd_sum(dot(s2, kn));
            float vh3 = simd_sum(dot(s3, kn));

            s0 = fma(kn, b * (v4.x - vh0), s0);
            s1 = fma(kn, b * (v4.y - vh1), s1);
            s2 = fma(kn, b * (v4.z - vh2), s2);
            s3 = fma(kn, b * (v4.w - vh3), s3);
        }
    }

    *reinterpret_cast<device float4*>(sp + ulong(dv0 + 0u) * 128u + dk0) = s0;
    *reinterpret_cast<device float4*>(sp + ulong(dv0 + 1u) * 128u + dk0) = s1;
    *reinterpret_cast<device float4*>(sp + ulong(dv0 + 2u) * 128u + dk0) = s2;
    *reinterpret_cast<device float4*>(sp + ulong(dv0 + 3u) * 128u + dk0) = s3;
}

kernel void gdp_replay_commit_conv(
    device bfloat*            all_conv_state [[buffer(0)]], // [n_layers, 3, C]
    device const bfloat*      all_conv_win   [[buffer(1)]], // [n_layers, 3 + max_spec_M, C]
    constant GdpCommitParams& P              [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]] // x = C/128, y = lid
) {
    const uint c = tg.x * 128u + tid;
    const uint lid = tg.y;
    if (c >= P.C_conv || lid >= P.n_layers) return;
    const uint C = P.C_conv;
    device bfloat* dst = all_conv_state + ulong(lid) * 3u * C;
    device const bfloat* src = all_conv_win + ulong(lid) * (3u + P.max_spec_M) * C;
    if (P.pad0 != 0u) {
        dst[0u * C + c] = src[2u * C + c];
        dst[1u * C + c] = src[3u * C + c];
        dst[2u * C + c] = src[6u * C + c];
    } else {
        dst[0u * C + c] = src[(P.n_keep + 0u) * C + c];
        dst[1u * C + c] = src[(P.n_keep + 1u) * C + c];
        dst[2u * C + c] = src[(P.n_keep + 2u) * C + c];
    }
}

// ----------------------------------------------------------------------------
// 5. Mamba2 Gated RMSNorm (norm_before_gate = False, activation = SiLU, group = 64)
//    y[h, v] = rmsnorm_{v=0..63}(o[h, v] * silu(gate[h, v])) * o_norm_w[h, v]
//    Note: gate is read from qkv_gate at offset [m * row_stride + C_conv + h*64 + v]!
//    Optionally writes unnormalized fwht32(y) for QH4 wo projection!
//    Grid: (H, M), TG = 16 threads? Better: 1 SG (32 lanes) per head (2 elems/lane) ->
//    wait: with 16 lanes x 4 elems/lane? Even cleaner: 1 SG = 32 lanes, each lane owns
//    2 elems? To fuse fwht32_lane4 (8 lanes x 4 elems = 32 elems), use 16 lanes = 2 blocks
//    of 32 elems (each lane owns 4 contiguous elems: v = lane*4 .. lane*4+3 -> 16*4=64)!
//    So 1 TG = 4 SGs = 128 threads handles 8 heads! (or 1 SG = 32 lanes handles 2 heads!)
// ----------------------------------------------------------------------------
kernel void gdp_o_norm_mamba2(
    device const bfloat*    O_in       [[buffer(0)]], // [M, H * 64]
    device const bfloat*    qkv_gate   [[buffer(1)]], // [M, row_stride]
    device const bfloat*    norm_w     [[buffer(2)]], // [H * 64]
    device bfloat*          Y_out      [[buffer(3)]], // [M, H * 64]
    device bfloat*          Y_h32      [[buffer(4)]], // [M, H * 64] (if h32_out)
    constant GdpONormParams& P         [[buffer(5)]],
    constant uint2&         gate_info  [[buffer(6)]], // x = gate_col_offset, y = row_stride
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // x = ceil(H / 8), y = M
) {
    const uint m = tg.y;
    const uint h_in_sg = lane >> 4; // 0 or 1 (2 heads per SG!)
    const uint l16 = lane & 15u;    // 0..15 -> 4 contiguous elems -> 64 elems/head!
    const uint h = tg.x * 8u + sg * 2u + h_in_sg;
    if (m >= P.M || h >= P.H) return;

    const uint base_o = h * 64u + l16 * 4u;
    float4 o = float4(*reinterpret_cast<device const bfloat4*>(O_in + ulong(m) * P.H * 64u + base_o));
    float4 g = float4(*reinterpret_cast<device const bfloat4*>(qkv_gate + ulong(m) * gate_info.y + gate_info.x + base_o));
    float4 x = float4(
        o.x * fast_silu(g.x),
        o.y * fast_silu(g.y),
        o.z * fast_silu(g.z),
        o.w * fast_silu(g.w)
    );
    // Reduce across the 16 lanes belonging to this head (l16 = 0..15)
    float ss = dot(x, x);
    ss += simd_shuffle_xor(ss, 1u);
    ss += simd_shuffle_xor(ss, 2u);
    ss += simd_shuffle_xor(ss, 4u);
    ss += simd_shuffle_xor(ss, 8u);
    float inv = rsqrt(ss * (1.0f / 64.0f) + P.eps);

    float4 w = float4(*reinterpret_cast<device const bfloat4*>(norm_w + base_o));
    bfloat4 y = bfloat4(x * inv * w);
    *reinterpret_cast<device bfloat4*>(Y_out + ulong(m) * P.H * 64u + base_o) = y;
    if (P.h32_out) {
        // l16 = 0..7 is block 0 (32 elems), l16 = 8..15 is block 1 (32 elems);
        // lane & 7 == l16 & 7, so fwht32_lane4 works seamlessly across each 8-lane sub-block!
        *reinterpret_cast<device bfloat4*>(Y_h32 + ulong(m) * P.H * 64u + base_o) = bfloat4(fwht32_lane4(float4(y), lane));
    }
}


// ----------------------------------------------------------------------------
// 6. Layer-Wise Fused GDP Core Megakernel (M <= 12 / ReplaySSM Verify)
//    Fuses: conv1d(K=4)+SiLU + decay/beta + FP32 Householder-3 recurrence +
//           Mamba2 gated RMSNorm + optional fwht32_lane4 -> ONE single dispatch!
//    Grid: (H, 1, 1), TG = 256 (8 SGs x 8 dv rows = 64 dv rows/head, 32 lanes x 4 dk = 128)!
//    Eliminates 3 kernels + 2-3 full-chip barriers per GDP layer + all gdp_g/gdp_b/gdp_o DRAM I/O!
// ----------------------------------------------------------------------------
kernel void gdp_fused_core_decode(
    device bfloat*          qkv_gate   [[buffer(0)]],  // [M, row_stride] (reads raw q|k|v and gate; never rewrites qkv_gate!)
    device const bfloat*    conv_w     [[buffer(1)]],  // [C_conv, 4]
    device bfloat*          conv_state [[buffer(2)]],  // [3, C_conv]
    device bfloat*          conv_win   [[buffer(3)]],  // [3 + max_spec_M, C_conv]
    device const bfloat*    decay_beta [[buffer(4)]],  // [M, H * (1 + num_hh)]
    device const bfloat*    A_log      [[buffer(5)]],  // [H]
    device const bfloat*    dt_bias    [[buffer(6)]],  // [H]
    device float*           S_state    [[buffer(7)]],  // [H, 64, 128] FP32
    device const bfloat*    norm_w     [[buffer(8)]],  // [H * 64]
    device bfloat*          Y_out      [[buffer(9)]],  // [M, H * 64]
    device bfloat*          Y_h32      [[buffer(10)]], // [M, H * 64] (if h32_out)
    device float*           rep_k      [[buffer(11)]], // [M, k_dim]
    device bfloat*          rep_v      [[buffer(12)]], // [M, v_dim]
    device float*           rep_g      [[buffer(13)]], // [M, H]
    device float*           rep_beta   [[buffer(14)]], // [M, H, num_hh]
    constant GdpFusedParams& P         [[buffer(15)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint h    [[threadgroup_position_in_grid]]
) {
    if (h >= P.H) return;
    const uint M = P.M;
    const uint H = P.H;
    const uint C = P.C_conv;
    const uint num_hh = P.num_hh;
    const uint row_stride = P.row_stride;

    // 1. Head-local 4-tap causal depthwise conv1d + SiLU -> pure on-chip SMEM qkv_s (M <= 12 -> <=16.9 KB)!
    //    Zero global write-back to qkv_gate, zero mem_device coherency hazards!
    const uint q_ch = 128u;
    const uint k_ch = num_hh * 128u;
    const uint v_ch = num_hh * 64u;
    const uint head_ch = q_ch + k_ch + v_ch; // 704 for num_hh=3
    threadgroup bfloat qkv_s[12u * 704u];    // 16,896 bytes
    for (uint i = tid; i < head_ch; i += 256u) {
        uint c;
        if (i < q_ch) {
            c = h * 128u + i;
        } else if (i < q_ch + k_ch) {
            c = P.q_dim + h * k_ch + (i - q_ch);
        } else {
            c = P.q_dim + P.k_dim + h * v_ch + (i - q_ch - k_ch);
        }
        float w0 = float(conv_w[ulong(c) * 4u + 0u]);
        float w1 = float(conv_w[ulong(c) * 4u + 1u]);
        float w2 = float(conv_w[ulong(c) * 4u + 2u]);
        float w3 = float(conv_w[ulong(c) * 4u + 3u]);

        float h0 = float(conv_state[0u * C + c]);
        float h1 = float(conv_state[1u * C + c]);
        float h2 = float(conv_state[2u * C + c]);
        const float h1_init = h1, h2_init = h2;
        float x0_raw = 0.0f;

        if (P.is_spec_verify) {
            conv_win[0u * C + c] = bfloat(h0);
            conv_win[1u * C + c] = bfloat(h1);
            conv_win[2u * C + c] = bfloat(h2);
        }
        for (uint m = 0u; m < M; ++m) {
            float x = float(qkv_gate[ulong(m) * row_stride + c]);
            if (m == 0u) x0_raw = x;
            if (P.is_spec_verify) conv_win[(3u + m) * C + c] = bfloat(x);
            float y = (P.pad0 == 3u && m == 3u)
                ? (w0 * h1_init + w1 * h2_init + w2 * x0_raw + w3 * x)
                : (w0 * h0 + w1 * h1 + w2 * h2 + w3 * x);
            qkv_s[m * head_ch + i] = bfloat(fast_silu(y));
            h0 = h1; h1 = h2; h2 = x;
        }
        if (!P.is_spec_verify) {
            conv_state[0u * C + c] = bfloat(h0);
            conv_state[1u * C + c] = bfloat(h1);
            conv_state[2u * C + c] = bfloat(h2);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Load S_state[h, 64, 128] FP32 into registers: 8 SGs x 8 dv rows/SG, 32 lanes x 4 dk = 128!
    const uint dv0 = sg * 8u;
    const uint dk0 = lane * 4u;
    device float* sp = S_state + ulong(h) * 64u * 128u;
    float4 s0 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 0u) * 128u + dk0);
    float4 s1 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 1u) * 128u + dk0);
    float4 s2 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 2u) * 128u + dk0);
    float4 s3 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 3u) * 128u + dk0);
    float4 s4 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 4u) * 128u + dk0);
    float4 s5 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 5u) * 128u + dk0);
    float4 s6 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 6u) * 128u + dk0);
    float4 s7 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 7u) * 128u + dk0);

    const float a_exp = exp(float(A_log[h]));
    const float dt_b  = float(dt_bias[h]);
    const uint db_stride = H * (1u + num_hh);
    threadgroup float o_s[64];

    // 3. Token loop: inline decay/beta + Householder-3 recurrence + Mamba2 gated RMSNorm + fwht32_lane4!
    float g_m0 = 0.0f;
    for (uint m = 0u; m < M; ++m) {
        if (P.pad0 == 3u && m == 3u) {
            // Constant-B 2-branch tree: slot 3 (d1_b) branches off slot 0 (t0)!
            // Reload L2-hot S_state (S_before_m0) and replay m=0 in registers (zero extra regs/DRAM!)
            s0 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 0u) * 128u + dk0);
            s1 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 1u) * 128u + dk0);
            s2 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 2u) * 128u + dk0);
            s3 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 3u) * 128u + dk0);
            s4 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 4u) * 128u + dk0);
            s5 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 5u) * 128u + dk0);
            s6 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 6u) * 128u + dk0);
            s7 = *reinterpret_cast<device const float4*>(sp + ulong(dv0 + 7u) * 128u + dk0);
            float dec0 = exp(g_m0);
            s0 *= dec0; s1 *= dec0; s2 *= dec0; s3 *= dec0;
            s4 *= dec0; s5 *= dec0; s6 *= dec0; s7 *= dec0;
            device const bfloat* bp0 = decay_beta + H + h * num_hh;
            for (uint r = 0u; r < num_hh; ++r) {
                float4 k4 = float4(*reinterpret_cast<threadgroup const bfloat4*>(qkv_s + q_ch + r * 128u + dk0));
                float4 kn = k4 * rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);
                float b0 = fast_sigmoid(float(bp0[r]));
                float4 va = float4(*reinterpret_cast<threadgroup const bfloat4*>(qkv_s + q_ch + k_ch + r * 64u + dv0 + 0u));
                float4 vb = float4(*reinterpret_cast<threadgroup const bfloat4*>(qkv_s + q_ch + k_ch + r * 64u + dv0 + 4u));
                s0 = fma(kn, b0 * (va.x - simd_sum(dot(s0, kn))), s0);
                s1 = fma(kn, b0 * (va.y - simd_sum(dot(s1, kn))), s1);
                s2 = fma(kn, b0 * (va.z - simd_sum(dot(s2, kn))), s2);
                s3 = fma(kn, b0 * (va.w - simd_sum(dot(s3, kn))), s3);
                s4 = fma(kn, b0 * (vb.x - simd_sum(dot(s4, kn))), s4);
                s5 = fma(kn, b0 * (vb.y - simd_sum(dot(s5, kn))), s5);
                s6 = fma(kn, b0 * (vb.z - simd_sum(dot(s6, kn))), s6);
                s7 = fma(kn, b0 * (vb.w - simd_sum(dot(s7, kn))), s7);
            }
        }
        threadgroup const bfloat* row_s = qkv_s + m * head_ch;
        device const bfloat* gate_row   = qkv_gate + ulong(m) * row_stride + C;
        device const bfloat* db_p       = decay_beta + ulong(m) * db_stride;

        float x_dec = float(db_p[h]) + dt_b;
        float sp_v  = (x_dec <= 20.0f) ? log(1.0f + exp(x_dec)) : x_dec;
        float g     = -a_exp * sp_v;
        if (P.has_lb) g = max(g, P.lb);
        if (m == 0u) g_m0 = g;
        float dec   = exp(g);

        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        s4 *= dec; s5 *= dec; s6 *= dec; s7 *= dec;

        if (P.is_spec_verify && sg == 0u && lane == 0u) {
            rep_g[ulong(m) * H + h] = g;
        }

        device const bfloat* bp = db_p + H + h * num_hh;
        for (uint r = 0u; r < num_hh; ++r) {
            float4 k4 = float4(*reinterpret_cast<threadgroup const bfloat4*>(row_s + q_ch + r * 128u + dk0));
            float k_inv = rsqrt(simd_sum(dot(k4, k4)) + 1e-6f);
            float4 kn = k4 * k_inv;

            float b = fast_sigmoid(float(bp[r]));

            float4 va = float4(*reinterpret_cast<threadgroup const bfloat4*>(row_s + q_ch + k_ch + r * 64u + dv0 + 0u));
            float4 vb = float4(*reinterpret_cast<threadgroup const bfloat4*>(row_s + q_ch + k_ch + r * 64u + dv0 + 4u));

            if (P.is_spec_verify) {
                uint k_idx = (h * num_hh + r) * 128u + dk0;
                uint v_base = (h * num_hh + r) * 64u + dv0;
                if (sg == 0u) {
                    *reinterpret_cast<device float4*>(rep_k + ulong(m) * P.k_dim + k_idx) = kn;
                    if (lane == 0u) rep_beta[(ulong(m) * H + h) * num_hh + r] = b;
                }
                if (lane == 0u) {
                    *reinterpret_cast<device bfloat4*>(rep_v + ulong(m) * P.v_dim + v_base + 0u) = bfloat4(va);
                    *reinterpret_cast<device bfloat4*>(rep_v + ulong(m) * P.v_dim + v_base + 4u) = bfloat4(vb);
                }
            }

            s0 = fma(kn, b * (va.x - simd_sum(dot(s0, kn))), s0);
            s1 = fma(kn, b * (va.y - simd_sum(dot(s1, kn))), s1);
            s2 = fma(kn, b * (va.z - simd_sum(dot(s2, kn))), s2);
            s3 = fma(kn, b * (va.w - simd_sum(dot(s3, kn))), s3);
            s4 = fma(kn, b * (vb.x - simd_sum(dot(s4, kn))), s4);
            s5 = fma(kn, b * (vb.y - simd_sum(dot(s5, kn))), s5);
            s6 = fma(kn, b * (vb.z - simd_sum(dot(s6, kn))), s6);
            s7 = fma(kn, b * (vb.w - simd_sum(dot(s7, kn))), s7);
        }

        // Read output o = S @ (l2norm(q) * q_scale) -> write 64 floats to o_s!
        float4 q4 = float4(*reinterpret_cast<threadgroup const bfloat4*>(row_s + dk0));
        float q_inv = rsqrt(simd_sum(dot(q4, q4)) + 1e-6f) * P.q_scale;
        float4 qn = q4 * q_inv;

        float o0 = simd_sum(dot(s0, qn));
        float o1 = simd_sum(dot(s1, qn));
        float o2 = simd_sum(dot(s2, qn));
        float o3 = simd_sum(dot(s3, qn));
        float o4 = simd_sum(dot(s4, qn));
        float o5 = simd_sum(dot(s5, qn));
        float o6 = simd_sum(dot(s6, qn));
        float o7 = simd_sum(dot(s7, qn));
        if (lane == 0u) {
            o_s[dv0 + 0u] = float(bfloat(o0));
            o_s[dv0 + 1u] = float(bfloat(o1));
            o_s[dv0 + 2u] = float(bfloat(o2));
            o_s[dv0 + 3u] = float(bfloat(o3));
            o_s[dv0 + 4u] = float(bfloat(o4));
            o_s[dv0 + 5u] = float(bfloat(o5));
            o_s[dv0 + 6u] = float(bfloat(o6));
            o_s[dv0 + 7u] = float(bfloat(o7));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Inline Mamba2 Gated RMSNorm + optional fwht32_lane4 (ALL 32 lanes of SG 0 active -> uniform simd_shuffle_xor!)
        if (sg == 0u) {
            const uint l16 = lane & 15u;
            const uint v_off = l16 * 4u;
            const uint base_o = h * 64u + v_off;
            float4 ov = *reinterpret_cast<threadgroup const float4*>(o_s + v_off);
            float4 gv = float4(*reinterpret_cast<device const bfloat4*>(gate_row + base_o));
            float4 xv = float4(
                ov.x * fast_silu(gv.x),
                ov.y * fast_silu(gv.y),
                ov.z * fast_silu(gv.z),
                ov.w * fast_silu(gv.w)
            );
            float ss = dot(xv, xv);
            ss += simd_shuffle_xor(ss, 1u);
            ss += simd_shuffle_xor(ss, 2u);
            ss += simd_shuffle_xor(ss, 4u);
            ss += simd_shuffle_xor(ss, 8u);
            float inv = rsqrt(ss * (1.0f / 64.0f) + P.norm_eps);

            float4 nw = float4(*reinterpret_cast<device const bfloat4*>(norm_w + base_o));
            bfloat4 yv = bfloat4(xv * inv * nw);
            float4 yh = P.h32_out ? fwht32_lane4(float4(yv), lane) : float4(0.0f);
            if (lane < 16u) {
                *reinterpret_cast<device bfloat4*>(Y_out + ulong(m) * H * 64u + base_o) = yv;
                if (P.h32_out) {
                    *reinterpret_cast<device bfloat4*>(Y_h32 + ulong(m) * H * 64u + base_o) = bfloat4(yh);
                }
            }
        }
        if (m + 1u < M) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!P.is_spec_verify) {
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 0u) * 128u + dk0) = s0;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 1u) * 128u + dk0) = s1;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 2u) * 128u + dk0) = s2;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 3u) * 128u + dk0) = s3;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 4u) * 128u + dk0) = s4;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 5u) * 128u + dk0) = s5;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 6u) * 128u + dk0) = s6;
        *reinterpret_cast<device float4*>(sp + ulong(dv0 + 7u) * 128u + dk0) = s7;
    }
}
