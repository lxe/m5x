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
        float dec = exp(rg_l[ulong(m) * H + h]);
        s0 *= dec; s1 *= dec; s2 *= dec; s3 *= dec;
        for (uint r = 0u; r < num_hh; ++r) {
            uint k_idx = (h * num_hh + r) * 128u + dk0;
            float4 kn = *reinterpret_cast<device const float4*>(rk_l + ulong(m) * k_dim + k_idx);
            float b = rb_l[(ulong(m) * H + h) * num_hh + r];
            uint v_base = (h * num_hh + r) * 64u + dv0;
            float4 v4 = float4(*reinterpret_cast<device const bfloat4*>(rv_l + ulong(m) * v_dim + v_base));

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
    dst[0u * C + c] = src[(P.n_keep + 0u) * C + c];
    dst[1u * C + c] = src[(P.n_keep + 1u) * C + c];
    dst[2u * C + c] = src[(P.n_keep + 2u) * C + c];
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
