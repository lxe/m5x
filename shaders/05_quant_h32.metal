// ============================================================================
// m5x — 05_quant_h32.metal
// On-GPU Hadamard-32 (H32) + Lloyd-Max Gaussian 4-bit (QH4, 4.50 bpw),
// 3-bit (QH3, 3.50 bpw), and 2-bit (QH2, 2.50 bpw) Kernels for Apple M5 Ultra:
//   - Load-time on-GPU quantizers: BF16 -> QH4, MXFP4 -> QH3, MXFP4 -> QH2
//   - QH4 GEMVs (M=1..12, 64B Q4G_LUT[16] float4 math) + Metal 4.1 NAX 64x128
//   - QH4 LM Head (M=1..12 + fused argmax -> 1,001 GB/s on M5 Ultra!)
//   - Single-cacheline Q2G_PAIR_H[16] (64B) & Q3G_PAIR_H[64] (256B) half4 MoE
//     decoders (M=1 fused, M=2..12 dedup, M>=13 NAX prefill)
// ============================================================================

// Q4G_LUT, Q4G_LUT_H, decode_q4g_4, decode_q4g_4_h, nearest_q4g live in 00_common.metal
constant float Q3G_LUT[8] = {
    -2.151945f, -1.343909f, -0.756005f, -0.245094f,  0.245094f,  0.756005f,  1.343909f,  2.151945f
};
constant float Q2G_LUT[4] = { -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f };

// 64-byte single-cacheline half2 pair LUT for Q2G (2 weights per 4-bit nibble -> 938 GB/s!)
constant half2 Q2G_PAIR_H[16] = {
    half2(-1.5104h, -1.5104h), half2(-0.4528h, -1.5104h), half2( 0.4528h, -1.5104h), half2( 1.5104h, -1.5104h),
    half2(-1.5104h, -0.4528h), half2(-0.4528h, -0.4528h), half2( 0.4528h, -0.4528h), half2( 1.5104h, -0.4528h),
    half2(-1.5104h,  0.4528h), half2(-0.4528h,  0.4528h), half2( 0.4528h,  0.4528h), half2( 1.5104h,  0.4528h),
    half2(-1.5104h,  1.5104h), half2(-0.4528h,  1.5104h), half2( 0.4528h,  1.5104h), half2( 1.5104h,  1.5104h)
};

// 256-byte half2 pair LUT for Q3G (2 x 3-bit weights per 6-bit lookup!)
constant half2 Q3G_PAIR_H[64] = {
    half2(-2.1519h,-2.1519h), half2(-1.3439h,-2.1519h), half2(-0.7560h,-2.1519h), half2(-0.2451h,-2.1519h), half2( 0.2451h,-2.1519h), half2( 0.7560h,-2.1519h), half2( 1.3439h,-2.1519h), half2( 2.1519h,-2.1519h),
    half2(-2.1519h,-1.3439h), half2(-1.3439h,-1.3439h), half2(-0.7560h,-1.3439h), half2(-0.2451h,-1.3439h), half2( 0.2451h,-1.3439h), half2( 0.7560h,-1.3439h), half2( 1.3439h,-1.3439h), half2( 2.1519h,-1.3439h),
    half2(-2.1519h,-0.7560h), half2(-1.3439h,-0.7560h), half2(-0.7560h,-0.7560h), half2(-0.2451h,-0.7560h), half2( 0.2451h,-0.7560h), half2( 0.7560h,-0.7560h), half2( 1.3439h,-0.7560h), half2( 2.1519h,-0.7560h),
    half2(-2.1519h,-0.2451h), half2(-1.3439h,-0.2451h), half2(-0.7560h,-0.2451h), half2(-0.2451h,-0.2451h), half2( 0.2451h,-0.2451h), half2( 0.7560h,-0.2451h), half2( 1.3439h,-0.2451h), half2( 2.1519h,-0.2451h),
    half2(-2.1519h, 0.2451h), half2(-1.3439h, 0.2451h), half2(-0.7560h, 0.2451h), half2(-0.2451h, 0.2451h), half2( 0.2451h, 0.2451h), half2( 0.7560h, 0.2451h), half2( 1.3439h, 0.2451h), half2( 2.1519h, 0.2451h),
    half2(-2.1519h, 0.7560h), half2(-1.3439h, 0.7560h), half2(-0.7560h, 0.7560h), half2(-0.2451h, 0.7560h), half2( 0.2451h, 0.7560h), half2( 0.7560h, 0.7560h), half2( 1.3439h, 0.7560h), half2( 2.1519h, 0.7560h),
    half2(-2.1519h, 1.3439h), half2(-1.3439h, 1.3439h), half2(-0.7560h, 1.3439h), half2(-0.2451h, 1.3439h), half2( 0.2451h, 1.3439h), half2( 0.7560h, 1.3439h), half2( 1.3439h, 1.3439h), half2( 2.1519h, 1.3439h),
    half2(-2.1519h, 2.1519h), half2(-1.3439h, 2.1519h), half2(-0.7560h, 2.1519h), half2(-0.2451h, 2.1519h), half2( 0.2451h, 2.1519h), half2( 0.7560h, 2.1519h), half2( 1.3439h, 2.1519h), half2( 2.1519h, 2.1519h)
};

inline half4 decode_q2g_4_pair_h(uchar b) {
    return half4(Q2G_PAIR_H[b & 15u], Q2G_PAIR_H[b >> 4]);
}

inline float4 decode_q2g_4_pair_f(uchar b) {
    return float4(float2(Q2G_PAIR_H[b & 15u]), float2(Q2G_PAIR_H[b >> 4]));
}

inline void decode_q3g_8_blk_h(device const uint* blk3, uint w_off, uint sh, bool two_w, thread half4& lo, thread half4& hi) {
    device const uint* p = blk3 + w_off;
    uint v = two_w ? ((p[0] >> sh) | (p[1] << (32u - sh))) : (p[0] >> sh);
    lo = half4(Q3G_PAIR_H[v & 63u], Q3G_PAIR_H[(v >> 6) & 63u]);
    hi = half4(Q3G_PAIR_H[(v >> 12) & 63u], Q3G_PAIR_H[(v >> 18) & 63u]);
}

inline void decode_q3g_8_blk_f(device const uint* blk3, uint w_off, uint sh, bool two_w, thread float4& lo, thread float4& hi) {
    device const uint* p = blk3 + w_off;
    uint v = two_w ? ((p[0] >> sh) | (p[1] << (32u - sh))) : (p[0] >> sh);
    lo = float4(float2(Q3G_PAIR_H[v & 63u]), float2(Q3G_PAIR_H[(v >> 6) & 63u]));
    hi = float4(float2(Q3G_PAIR_H[(v >> 12) & 63u]), float2(Q3G_PAIR_H[(v >> 18) & 63u]));
}

inline uint nearest_q3g(float u) {
    uint lo = 0u;
    if (u >= 0.0f) lo = 4u;
    if (u >= 0.5f * (Q3G_LUT[lo + 1u] + Q3G_LUT[lo + 2u])) lo += 2u;
    if (u >= 0.5f * (Q3G_LUT[lo + 0u] + Q3G_LUT[lo + 1u])) lo += 1u;
    return lo;
}

inline uint nearest_q2g(float u) {
    if (u < 0.0f) return (u < -0.9815988f) ? 0u : 1u;
    return (u < 0.9815988f) ? 2u : 3u;
}

kernel void quantize_bf16_to_qh4(
    device const bfloat* W_bf16 [[buffer(0)]],
    device uchar*        W_qh4  [[buffer(1)]],
    device half*         S_qh4  [[buffer(2)]],
    constant GemmParams& P      [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y;
    const uint Kb = P.K >> 5;
    if (row >= P.N || blk >= Kb) return;
    float v = fwht32_lane1(float(W_bf16[ulong(row) * P.K + blk * 32u + lane]), lane);
    float sc = max(sqrt(simd_sum(v * v) * (1.0f / 32.0f)), 1e-8f);
    uint q = 0u;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        q = nearest_q4g(v / sc);
        float c = Q4G_LUT[q];
        float den = simd_sum(c * c);
        sc = (den > 1e-12f) ? max(simd_sum(v * c) / den, 1e-8f) : sc;
    }
    q = nearest_q4g(v / sc);
    float c = Q4G_LUT[q];
    float num = simd_sum(v * c);
    float den = simd_sum(c * c);
    float final_sc = (den > 1e-12f) ? (num / den) : sc;
    // Basalt UNSHRINK variance-preserving scale correction (head_proxy.cuh):
    // MMSE projection shrinks ||w_hat||^2 = ||w||^2 * cos^2(theta); pow(ww/wr, 0.5*alpha) restores energy.
    float unshrink = as_type<float>(P.M);
    if (unshrink > 1e-4f && final_sc > 1e-12f && num > 1e-12f) {
        float ww = simd_sum(v * v);
        float wr = final_sc * num;
        if (ww > wr) final_sc *= pow(ww / wr, 0.5f * unshrink);
    }

    uint q_hi = simd_shuffle_down(q, 1u);
    if ((lane & 1u) == 0u) {
        W_qh4[ulong(row) * (P.K >> 1) + blk * 16u + (lane >> 1)] = uchar((q & 0xFu) | ((q_hi & 0xFu) << 4));
    }
    if (lane == 0u) S_qh4[ulong(row) * Kb + blk] = half(final_sc * (1.0f / 32.0f));
}

kernel void quantize_mxfp4_to_qh3(
    device const uchar*  W_fp4  [[buffer(0)]],
    device const uchar*  S_fp4  [[buffer(1)]],
    device uint*         W_qh3  [[buffer(2)]],
    device half*         S_qh3  [[buffer(3)]],
    constant GemmParams& P      [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y;
    const uint Kb = P.K >> 5;
    if (row >= P.N || blk >= Kb) return;
    uchar b = W_fp4[ulong(row) * (P.K >> 1) + blk * 16u + (lane >> 1)];
    uint nib = (lane & 1u) ? (b >> 4) : (b & 0xFu);
    float v_raw = FP4_LUT[nib] * decode_e8m0(S_fp4[ulong(row) * Kb + blk]);
    float v = fwht32_lane1(v_raw, lane);
    float sc = max(sqrt(simd_sum(v * v) * (1.0f / 32.0f)), 1e-8f);
    uint q = 0u;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        q = nearest_q3g(v / sc);
        float c = Q3G_LUT[q];
        float den = simd_sum(c * c);
        sc = (den > 1e-12f) ? max(simd_sum(v * c) / den, 1e-8f) : sc;
    }
    q = nearest_q3g(v / sc);
    float c = Q3G_LUT[q];
    float num = simd_sum(v * c);
    float den = simd_sum(c * c);
    float final_sc = (den > 1e-12f) ? (num / den) : sc;
    float unshrink = as_type<float>(P.M);
    if (unshrink > 1e-4f && final_sc > 1e-12f && num > 1e-12f) {
        float ww = simd_sum(v * v);
        float wr = final_sc * num;
        if (ww > wr) final_sc *= pow(ww / wr, 0.5f * unshrink);
    }

    uint bitpos = lane * 3u;
    uint w0_part = (bitpos < 32u) ? (q << bitpos) : 0u;
    uint w1_part = (bitpos >= 32u && bitpos < 64u) ? (q << (bitpos - 32u))
                 : ((bitpos == 30u) ? (q >> 2u) : 0u);
    uint w2_part = (bitpos >= 64u) ? (q << (bitpos - 64u))
                 : ((bitpos == 63u) ? (q >> 1u) : 0u);
    uint w0 = simd_or(w0_part);
    uint w1 = simd_or(w1_part);
    uint w2 = simd_or(w2_part);
    if (lane == 0u) {
        device uint* dst = W_qh3 + (ulong(row) * Kb + blk) * 3u;
        dst[0] = w0; dst[1] = w1; dst[2] = w2;
        float gain = (P.pad != 0u) ? as_type<float>(P.pad) : 1.0f;
        S_qh3[ulong(row) * Kb + blk] = half(final_sc * gain * (1.0f / 32.0f));
    }
}

kernel void quantize_mxfp4_to_qh2(
    device const uchar*  W_fp4  [[buffer(0)]],
    device const uchar*  S_fp4  [[buffer(1)]],
    device uchar*        W_qh2  [[buffer(2)]],
    device half*         S_qh2  [[buffer(3)]],
    constant GemmParams& P      [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y;
    const uint Kb = P.K >> 5;
    if (row >= P.N || blk >= Kb) return;
    uchar b = W_fp4[ulong(row) * (P.K >> 1) + blk * 16u + (lane >> 1)];
    uint nib = (lane & 1u) ? (b >> 4) : (b & 0xFu);
    float v_raw = FP4_LUT[nib] * decode_e8m0(S_fp4[ulong(row) * Kb + blk]);
    float v = fwht32_lane1(v_raw, lane);
    float sc = max(sqrt(simd_sum(v * v) * (1.0f / 32.0f)), 1e-8f);
    uint q = 0u;
    #pragma unroll
    for (uint it = 0u; it < 2u; ++it) {
        q = nearest_q2g(v / sc);
        float c = Q2G_LUT[q];
        float den = simd_sum(c * c);
        sc = (den > 1e-12f) ? max(simd_sum(v * c) / den, 1e-8f) : sc;
    }
    q = nearest_q2g(v / sc);
    float c = Q2G_LUT[q];
    float num = simd_sum(v * c);
    float den = simd_sum(c * c);
    float final_sc = (den > 1e-12f) ? (num / den) : sc;
    float unshrink = as_type<float>(P.M);
    if (unshrink > 1e-4f && final_sc > 1e-12f && num > 1e-12f) {
        float ww = simd_sum(v * v);
        float wr = final_sc * num;
        if (ww > wr) final_sc *= pow(ww / wr, 0.5f * unshrink);
    }

    uint q1 = simd_shuffle_down(q, 1u);
    uint q2 = simd_shuffle_down(q, 2u);
    uint q3 = simd_shuffle_down(q, 3u);
    if ((lane & 3u) == 0u) {
        W_qh2[ulong(row) * (P.K >> 2) + blk * 8u + (lane >> 2)] =
            uchar((q & 3u) | ((q1 & 3u) << 2) | ((q2 & 3u) << 4) | ((q3 & 3u) << 6));
    }
    if (lane == 0u) { float gain = (P.pad != 0u) ? as_type<float>(P.pad) : 1.0f; S_qh2[ulong(row) * Kb + blk] = half(final_sc * gain * (1.0f / 32.0f)); }
}

template<uint M_STATIC>
inline void qh4_gemv_impl(
    device const bfloat* X_h,
    device const uchar*  W,
    device const half*   S,
    device bfloat*       Y,
    constant GemmParams& P,
    uint lane, uint sg, uint tg
) {
    const uint row0 = tg * 8u + sg * 2u;
    if (row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;
    device const uchar* wp0 = W + ulong(row0) * K2;
    device const half*  sp0 = S + ulong(row0) * Kb;
    device const uchar* wp1 = has1 ? (wp0 + K2) : wp0;
    device const half*  sp1 = has1 ? (sp0 + Kb) : sp0;

    float acc0[M_STATIC], acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    // 8 weights/lane -> uint 4B load -> 128B coalesced/SG, 2 rows/SG, 1-cycle bf16->f32 + post-scale!
    for (uint k = lane * 8u; k < K; k += 256u) {
        uint kb = k >> 5, ko = k >> 1;
        float sc0 = float(sp0[kb]);
        uint u0 = *reinterpret_cast<device const uint*>(wp0 + ko);
        float4 w0a = decode_q4g_4(ushort(u0));
        float4 w0b = decode_q4g_4(ushort(u0 >> 16));

        float sc1 = float(sp1[kb]);
        uint u1 = *reinterpret_cast<device const uint*>(wp1 + ko);
        float4 w1a = decode_q4g_4(ushort(u1));
        float4 w1b = decode_q4g_4(ushort(u1 >> 16));

        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            device const bfloat* xp = X_h + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc0[m] += (dot(x0, w0a) + dot(x1, w0b)) * sc0;
            acc1[m] += (dot(x0, w1a) + dot(x1, w1b)) * sc1;
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            Y[ulong(m) * P.N + row0] = bfloat(s0);
            if (has1) Y[ulong(m) * P.N + row0 + 1u] = bfloat(s1);
        }
    }
}

#define DEF_QH4_GEMV(MVAL) \
kernel void qh4_gemv_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device bfloat*      Y [[buffer(3)]], \
    constant GemmParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { qh4_gemv_impl<MVAL>(X, W, S, Y, P, lane, sg, tg); }

DEF_QH4_GEMV(1)  DEF_QH4_GEMV(2)  DEF_QH4_GEMV(3)  DEF_QH4_GEMV(4)
DEF_QH4_GEMV(5)  DEF_QH4_GEMV(6)  DEF_QH4_GEMV(7)  DEF_QH4_GEMV(8)
DEF_QH4_GEMV(9)  DEF_QH4_GEMV(10) DEF_QH4_GEMV(11) DEF_QH4_GEMV(12)
#undef DEF_QH4_GEMV

template<uint M_STATIC>
inline void qh4_gemv_relu2_h32_impl(
    device const bfloat* X_h, device const uchar* W, device const half* S,
    device bfloat* Y_plain, device bfloat* Y_h32,
    constant GemmParams& P, constant float2& clamp_p, threadgroup float* y_s,
    uint lane, uint sg, uint tg
) {
    const uint row_base = tg * 32u;
    if (row_base >= P.N) return;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;
    #pragma unroll
    for (uint rp = 0u; rp < 4u; ++rp) {
        const uint r_loc = sg * 8u + rp * 2u;
        const uint row0 = row_base + r_loc;
        const bool has0 = row0 < P.N;
        const bool has1 = (row0 + 1u) < P.N;
        device const uchar* wp0 = W + ulong(has0 ? row0 : 0u) * K2;
        device const half*  sp0 = S + ulong(has0 ? row0 : 0u) * Kb;
        device const uchar* wp1 = has1 ? (wp0 + K2) : wp0;
        device const half*  sp1 = has1 ? (sp0 + Kb) : sp0;
        float acc0[M_STATIC], acc1[M_STATIC];
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
        for (uint k = lane * 8u; k < K; k += 256u) {
            uint kb = k >> 5, ko = k >> 1;
            float sc0 = float(sp0[kb]);
            uint u0 = *reinterpret_cast<device const uint*>(wp0 + ko);
            float4 w0a = decode_q4g_4(ushort(u0)), w0b = decode_q4g_4(ushort(u0 >> 16));
            float sc1 = float(sp1[kb]);
            uint u1 = *reinterpret_cast<device const uint*>(wp1 + ko);
            float4 w1a = decode_q4g_4(ushort(u1)), w1b = decode_q4g_4(ushort(u1 >> 16));
            #pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                device const bfloat* xp = X_h + ulong(m) * K + k;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                acc0[m] += (dot(x0, w0a) + dot(x1, w0b)) * sc0;
                acc1[m] += (dot(x0, w1a) + dot(x1, w1b)) * sc1;
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            float s0 = simd_sum(acc0[m]), s1 = simd_sum(acc1[m]);
            if (lane == 0u) {
                y_s[m * 32u + r_loc + 0u] = has0 ? float(bfloat(clamped_relu2_f(float(bfloat(s0)), clamp_p.x, clamp_p.y))) : 0.0f;
                y_s[m * 32u + r_loc + 1u] = has1 ? float(bfloat(clamped_relu2_f(float(bfloat(s1)), clamp_p.x, clamp_p.y))) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g_row = row_base + lane;
    if (g_row < P.N) {
        for (uint m = sg; m < M_STATIC; m += 4u) {
            float v = y_s[m * 32u + lane];
            Y_plain[ulong(m) * P.N + g_row] = bfloat(v);
            if (P.pad != 0u) Y_h32[ulong(m) * P.N + g_row] = bfloat(fwht32_lane1(v, lane));
        }
    }
}

#define DEF_QH4_GEMV_RELU2(MVAL) \
kernel void qh4_gemv_relu2_h32_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device bfloat*      Y_plain [[buffer(3)]], \
    device bfloat*       Y_h32 [[buffer(4)]], constant GemmParams& P [[buffer(5)]], \
    constant float2&     clamp_p [[buffer(6)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { threadgroup float y_s[MVAL * 32u]; qh4_gemv_relu2_h32_impl<MVAL>(X, W, S, Y_plain, Y_h32, P, clamp_p, y_s, lane, sg, tg); }

DEF_QH4_GEMV_RELU2(1)  DEF_QH4_GEMV_RELU2(2)  DEF_QH4_GEMV_RELU2(3)  DEF_QH4_GEMV_RELU2(4)
DEF_QH4_GEMV_RELU2(5)  DEF_QH4_GEMV_RELU2(6)  DEF_QH4_GEMV_RELU2(7)  DEF_QH4_GEMV_RELU2(8)
DEF_QH4_GEMV_RELU2(9)  DEF_QH4_GEMV_RELU2(10) DEF_QH4_GEMV_RELU2(11) DEF_QH4_GEMV_RELU2(12)
#undef DEF_QH4_GEMV_RELU2

kernel void qh4_gemm_prefill_nax_64x128(
    device const bfloat* X_h [[buffer(0)]],
    device const uchar*  W   [[buffer(1)]],
    device const half*   S   [[buffer(2)]],
    device bfloat*       C   [[buffer(3)]],
    constant GemmParams& P   [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5;

    threadgroup bfloat Cs[BM * BN];
    threadgroup bfloat* As = Cs;
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint a_row = tid >> 2, a_col = (tid & 3u) * 8u;
    const uint b_row = tid >> 1, b_col = (tid & 1u) * 16u;
    const uint gm = m_base + a_row, gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + a_row * BK + a_col;
        if (gm < P.M) *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X_h + ulong(gm) * K + kb + a_col);
        else          *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);

        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            float sc = float(S[ulong(gn) * Kb + (kb >> 5)]);
            ushort4 q = *reinterpret_cast<device const ushort4*>(W + ulong(gn) * K2 + ((kb + b_col) >> 1));
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(decode_q4g_4(q.x) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(decode_q4g_4(q.y) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(decode_q4g_4(q.z) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(decode_q4g_4(q.w) * sc);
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
    for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
        uint r = idx >> 7, c = idx & 127u;
        if (m_base + r < P.M && n_base + c < P.N) C[ulong(m_base + r) * P.N + (n_base + c)] = Cs[idx];
    }
}

template<uint M_STATIC, bool ARGMAX_ONLY>
inline void qh4_head_impl(
    device const bfloat* X_h,
    device const uchar*  W,
    device const half*   S,
    device float*        out_logits,
    device float*        tg_vals,
    device int*          tg_idxs,
    threadgroup float*   sv,
    threadgroup int*     si,
    constant GemmParams& P,
    uint lane, uint sg, uint tg, uint n_tgs
) {
    const uint row_base = tg * 16u + sg * 4u;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5, N = P.N;
    float best_v[M_STATIC];
    int   best_i[M_STATIC];
    if (ARGMAX_ONLY) {
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) { best_v[m] = -1e30f; best_i[m] = 0; }
    }
    for (uint rr = 0u; rr < 4u; rr += 2u) {
        uint row0 = row_base + rr;
        if (row0 >= N) break;
        bool has1 = (row0 + 1u) < N;
        device const uchar* wp0 = W + ulong(row0) * K2;
        device const half*  sp0 = S + ulong(row0) * Kb;
        device const uchar* wp1 = has1 ? (wp0 + K2) : wp0;
        device const half*  sp1 = has1 ? (sp0 + Kb) : sp0;
        float acc0[M_STATIC], acc1[M_STATIC];
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (uint k = lane * 8u; k < K; k += 256u) {
            uint kb = k >> 5, ko = k >> 1;
            float sc0 = float(sp0[kb]);
            uint u0 = *reinterpret_cast<device const uint*>(wp0 + ko);
            float4 w0a = decode_q4g_4(ushort(u0));
            float4 w0b = decode_q4g_4(ushort(u0 >> 16));
            float sc1 = float(sp1[kb]);
            uint u1 = *reinterpret_cast<device const uint*>(wp1 + ko);
            float4 w1a = decode_q4g_4(ushort(u1));
            float4 w1b = decode_q4g_4(ushort(u1 >> 16));
            #pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                device const bfloat* xp = X_h + ulong(m) * K + k;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                acc0[m] += (dot(x0, w0a) + dot(x1, w0b)) * sc0;
                acc1[m] += (dot(x0, w1a) + dot(x1, w1b)) * sc1;
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            float s0 = simd_sum(acc0[m]);
            float s1 = simd_sum(acc1[m]);
            if (lane == 0u) {
                if (ARGMAX_ONLY) {
                    if (s0 > best_v[m]) { best_v[m] = s0; best_i[m] = int(row0); }
                    if (has1 && s1 > best_v[m]) { best_v[m] = s1; best_i[m] = int(row0 + 1u); }
                } else {
                    out_logits[ulong(m) * N + row0] = s0;
                    if (has1) out_logits[ulong(m) * N + row0 + 1u] = s1;
                }
            }
        }
    }
    if (ARGMAX_ONLY) {
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) { sv[m * 4u + sg] = best_v[m]; si[m * 4u + sg] = best_i[m]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < M_STATIC) {
            uint m = lane;
            float bv = sv[m * 4u + 0u]; int bi = si[m * 4u + 0u];
            for (uint j = 1u; j < 4u; ++j) {
                if (sv[m * 4u + j] > bv || (sv[m * 4u + j] == bv && si[m * 4u + j] < bi)) { bv = sv[m * 4u + j]; bi = si[m * 4u + j]; }
            }
            tg_vals[ulong(m) * n_tgs + tg] = bv;
            tg_idxs[ulong(m) * n_tgs + tg] = bi;
        }
    }
}

#define DEF_QH4_HEAD(MVAL) \
kernel void qh4_head_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]], \
    device float* L [[buffer(3)]], constant GemmParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint ntgs [[threadgroups_per_grid]] \
) { threadgroup float sv[1]; threadgroup int si[1]; qh4_head_impl<MVAL, false>(X, W, S, L, nullptr, nullptr, sv, si, P, lane, sg, tg, ntgs); } \
kernel void qh4_head_argmax_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]], \
    device float* V [[buffer(3)]], device int* I [[buffer(4)]], constant GemmParams& P [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint ntgs [[threadgroups_per_grid]] \
) { threadgroup float sv[MVAL * 4]; threadgroup int si[MVAL * 4]; qh4_head_impl<MVAL, true>(X, W, S, nullptr, V, I, sv, si, P, lane, sg, tg, ntgs); }

DEF_QH4_HEAD(1)  DEF_QH4_HEAD(2)  DEF_QH4_HEAD(3)  DEF_QH4_HEAD(4)
DEF_QH4_HEAD(5)  DEF_QH4_HEAD(6)  DEF_QH4_HEAD(7)  DEF_QH4_HEAD(8)
DEF_QH4_HEAD(9)  DEF_QH4_HEAD(10) DEF_QH4_HEAD(11) DEF_QH4_HEAD(12)
#undef DEF_QH4_HEAD

kernel void qh2_moe_w1_relu2_m1(
    device const half*   X_h      [[buffer(0)]],
    device const uchar*  W1       [[buffer(1)]],
    device const half*   S1       [[buffer(2)]],
    device const uint*   pair_exp [[buffer(3)]],
    device bfloat*       H_out    [[buffer(4)]],
    constant MoeParams&  P        [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // x = N/8, y = k_slot
) {
    const uint ks = tg.y;
    const uint row0 = tg.x * 8u + sg * 2u;
    if (ks >= P.topk || row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const uint e = pair_exp[ks];
    const uint K = P.K, K4 = K >> 2, Kb = K >> 5;
    device const uchar* wp0 = W1 + (ulong(e) * P.N + row0) * K4;
    device const half*  sp0 = S1 + (ulong(e) * P.N + row0) * Kb;
    device const uchar* wp1 = has1 ? (wp0 + K4) : wp0;
    device const half*  sp1 = has1 ? (sp0 + Kb) : sp0;

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 16u; k < K; k += 512u) {
        uint kb = k >> 5, ko = k >> 2;
        half4 x0 = *reinterpret_cast<device const half4*>(X_h + k + 0u);
        half4 x1 = *reinterpret_cast<device const half4*>(X_h + k + 4u);
        half4 x2 = *reinterpret_cast<device const half4*>(X_h + k + 8u);
        half4 x3 = *reinterpret_cast<device const half4*>(X_h + k + 12u);
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(wp0 + ko);
            half d = dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                   + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w));
            a0 += float(d) * float(sp0[kb]);
        }
        {
            uchar4 q = *reinterpret_cast<device const uchar4*>(wp1 + ko);
            half d = dot(x0, decode_q2g_4_pair_h(q.x)) + dot(x1, decode_q2g_4_pair_h(q.y))
                   + dot(x2, decode_q2g_4_pair_h(q.z)) + dot(x3, decode_q2g_4_pair_h(q.w));
            a1 += float(d) * float(sp1[kb]);
        }
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1);
    if (lane == 0u) {
        H_out[ulong(ks) * P.N + row0] = bfloat(clamped_relu2_f(s0, P.clamp_scale, P.inv_clamp_scale));
        if (has1) H_out[ulong(ks) * P.N + row0 + 1u] = bfloat(clamped_relu2_f(s1, P.clamp_scale, P.inv_clamp_scale));
    }
}

kernel void qh3_moe_w1_relu2_m1(
    device const half*   X_h      [[buffer(0)]],
    device const uint*   W1       [[buffer(1)]],
    device const half*   S1       [[buffer(2)]],
    device const uint*   pair_exp [[buffer(3)]],
    device bfloat*       H_out    [[buffer(4)]],
    constant MoeParams&  P        [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint2 tg  [[threadgroup_position_in_grid]] // x = N/8, y = k_slot
) {
    const uint ks = tg.y;
    const uint row0 = tg.x * 8u + sg * 2u;
    if (ks >= P.topk || row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const uint e = pair_exp[ks];
    const uint K = P.K, Kb = K >> 5, K3u = Kb * 3u;
    device const uint* wp0 = W1 + (ulong(e) * P.N + row0) * K3u;
    device const half* sp0 = S1 + (ulong(e) * P.N + row0) * Kb;
    device const uint* wp1 = has1 ? (wp0 + K3u) : wp0;
    device const half* sp1 = has1 ? (sp0 + Kb)  : sp0;
    const uint sub4 = lane & 3u;
    const uint w_off = (sub4 * 3u) >> 2;
    const uint sh = (sub4 * 24u) & 31u;
    const bool two_w = (sub4 == 1u || sub4 == 2u);

    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 8u; k < K; k += 256u) {
        uint blk = k >> 5;
        half4 x0 = *reinterpret_cast<device const half4*>(X_h + k + 0u);
        half4 x1 = *reinterpret_cast<device const half4*>(X_h + k + 4u);
        {
            half4 w0, w1; decode_q3g_8_blk_h(wp0 + blk * 3u, w_off, sh, two_w, w0, w1);
            a0 += float(dot(x0, w0) + dot(x1, w1)) * float(sp0[blk]);
        }
        {
            half4 w0, w1; decode_q3g_8_blk_h(wp1 + blk * 3u, w_off, sh, two_w, w0, w1);
            a1 += float(dot(x0, w0) + dot(x1, w1)) * float(sp1[blk]);
        }
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1);
    if (lane == 0u) {
        H_out[ulong(ks) * P.N + row0] = bfloat(clamped_relu2_f(s0, P.clamp_scale, P.inv_clamp_scale));
        if (has1) H_out[ulong(ks) * P.N + row0 + 1u] = bfloat(clamped_relu2_f(s1, P.clamp_scale, P.inv_clamp_scale));
    }
}

// 4-SG Split-K QH3 w2_reduce_m1 (grid = N = 768/1536 TGs across 80 M5 Ultra cores!)
kernel void qh3_moe_w2_reduce_m1(
    device const half*   H_h      [[buffer(0)]],
    device const uint*   W2       [[buffer(1)]],
    device const half*   S2       [[buffer(2)]],
    device const uint*   pair_exp [[buffer(3)]],
    device const float*  pair_w   [[buffer(4)]],
    device bfloat*       Y_out    [[buffer(5)]],
    constant MoeParams&  P        [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint row  [[threadgroup_position_in_grid]] // x = N (1 row/TG, 4 SGs split K!)
) {
    if (row >= P.N) return;
    const uint K = P.K, Kb = K >> 5, K3u = Kb * 3u;
    const uint k_start = (sg * 32u + lane) * 8u;
    const uint sub4 = lane & 3u;
    const uint w_off = (sub4 * 3u) >> 2;
    const uint sh = (sub4 * 24u) & 31u;
    const bool two_w = (sub4 == 1u || sub4 == 2u);

    float total = 0.0f;
    for (uint ks = 0u; ks < P.topk; ++ks) {
        uint e = pair_exp[ks];
        float rw = pair_w[ks];
        device const half*   hp = H_h + ulong(ks) * K;
        device const uint*   wp = W2 + (ulong(e) * P.N + row) * K3u;
        device const half*   sp = S2 + (ulong(e) * P.N + row) * Kb;
        float acc = 0.0f;
        for (uint k = k_start; k < K; k += 1024u) {
            uint blk = k >> 5;
            half4 w0, w1;
            decode_q3g_8_blk_h(wp + blk * 3u, w_off, sh, two_w, w0, w1);
            half4 h0 = *reinterpret_cast<device const half4*>(hp + k + 0u);
            half4 h1 = *reinterpret_cast<device const half4*>(hp + k + 4u);
            acc += float(dot(h0, w0) + dot(h1, w1)) * float(sp[blk]);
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

// --- Zero-spill specialized M=2..12 dedup kernels (QH2 w1, QH3 w1, QH3 w2) ---
template<uint CNT>
inline void qh2_w1_dedup_tile(
    device const half* X_h,
    device const uchar* wp0, device const half* sp0,
    device const uchar* wp1, device const half* sp1,
    const DedupExp de, uint c0, bool has1, uint row0,
    device bfloat* H_out, constant MoeParams& P, uint lane
) {
    const uint K = P.K;
    float a0[CNT], a1[CNT];
    uint  tids[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; tids[c] = de.tok_ids[c0 + c]; }

    for (uint k = lane * 16u; k < K; k += 512u) {
        uint kb = k >> 5, ko = k >> 2;
        uchar4 q0 = *reinterpret_cast<device const uchar4*>(wp0 + ko);
        float sc0 = float(sp0[kb]);
        half4 w0a = decode_q2g_4_pair_h(q0.x), w0b = decode_q2g_4_pair_h(q0.y),
              w0c = decode_q2g_4_pair_h(q0.z), w0d = decode_q2g_4_pair_h(q0.w);

        uchar4 q1 = *reinterpret_cast<device const uchar4*>(wp1 + ko);
        float sc1 = float(sp1[kb]);
        half4 w1a = decode_q2g_4_pair_h(q1.x), w1b = decode_q2g_4_pair_h(q1.y),
              w1c = decode_q2g_4_pair_h(q1.z), w1d = decode_q2g_4_pair_h(q1.w);

        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            device const half* xp = X_h + ulong(tids[c]) * K + k;
            half4 x0 = *reinterpret_cast<device const half4*>(xp + 0u);
            half4 x1 = *reinterpret_cast<device const half4*>(xp + 4u);
            half4 x2 = *reinterpret_cast<device const half4*>(xp + 8u);
            half4 x3 = *reinterpret_cast<device const half4*>(xp + 12u);
            a0[c] += float(dot(x0, w0a) + dot(x1, w0b) + dot(x2, w0c) + dot(x3, w0d)) * sc0;
            a1[c] += float(dot(x0, w1a) + dot(x1, w1b) + dot(x2, w1c) + dot(x3, w1d)) * sc1;
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float s0 = simd_sum(a0[c]), s1 = simd_sum(a1[c]);
        if (lane == 0u) {
            uint pid = de.pair_ids[c0 + c];
            H_out[ulong(pid) * P.N + row0] = bfloat(clamped_relu2_f(s0, P.clamp_scale, P.inv_clamp_scale));
            if (has1) H_out[ulong(pid) * P.N + row0 + 1u] = bfloat(clamped_relu2_f(s1, P.clamp_scale, P.inv_clamp_scale));
        }
    }
}

kernel void qh2_moe_w1_relu2_dedup(
    device const half*     X_h   [[buffer(0)]],
    device const uchar*    W1    [[buffer(1)]],
    device const half*     S1    [[buffer(2)]],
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
    const uint K = P.K, K4 = K >> 2, Kb = K >> 5;
    device const uchar* wp0 = W1 + (ulong(de.exp_id) * P.N + row0) * K4;
    device const half*  sp0 = S1 + (ulong(de.exp_id) * P.N + row0) * Kb;
    device const uchar* wp1 = has1 ? (wp0 + K4) : wp0;
    device const half*  sp1 = has1 ? (sp0 + Kb) : sp0;

    if (cnt == 1u)      qh2_w1_dedup_tile<1>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 2u) qh2_w1_dedup_tile<2>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 3u) qh2_w1_dedup_tile<3>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 4u) qh2_w1_dedup_tile<4>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 5u) qh2_w1_dedup_tile<5>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 6u) qh2_w1_dedup_tile<6>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else {
        uint c0 = 0u;
        while (c0 + 4u <= cnt) { qh2_w1_dedup_tile<4>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane); c0 += 4u; }
        uint rem = cnt - c0;
        if (rem == 3u)      qh2_w1_dedup_tile<3>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
        else if (rem == 2u) qh2_w1_dedup_tile<2>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
        else if (rem == 1u) qh2_w1_dedup_tile<1>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
    }
}

template<uint CNT>
inline void qh3_w1_dedup_tile(
    device const half* X_h,
    device const uint* wp0, device const half* sp0,
    device const uint* wp1, device const half* sp1,
    const DedupExp de, uint c0, bool has1, uint row0,
    device bfloat* H_out, constant MoeParams& P, uint lane
) {
    const uint K = P.K;
    const uint sub4 = lane & 3u, w_off = (sub4 * 3u) >> 2, sh = (sub4 * 24u) & 31u;
    const bool two_w = (sub4 == 1u || sub4 == 2u);
    float a0[CNT], a1[CNT];
    uint  tids[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; tids[c] = de.tok_ids[c0 + c]; }

    for (uint k = lane * 8u; k < K; k += 256u) {
        uint blk = k >> 5;
        float sc0 = float(sp0[blk]), sc1 = float(sp1[blk]);
        half4 w0a, w0b, w1a, w1b;
        decode_q3g_8_blk_h(wp0 + blk * 3u, w_off, sh, two_w, w0a, w0b);
        decode_q3g_8_blk_h(wp1 + blk * 3u, w_off, sh, two_w, w1a, w1b);
        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            device const half* xp = X_h + ulong(tids[c]) * K + k;
            half4 x0 = *reinterpret_cast<device const half4*>(xp + 0u);
            half4 x1 = *reinterpret_cast<device const half4*>(xp + 4u);
            a0[c] += float(dot(x0, w0a) + dot(x1, w0b)) * sc0;
            a1[c] += float(dot(x0, w1a) + dot(x1, w1b)) * sc1;
        }
    }
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) {
        float s0 = simd_sum(a0[c]), s1 = simd_sum(a1[c]);
        if (lane == 0u) {
            uint pid = de.pair_ids[c0 + c];
            H_out[ulong(pid) * P.N + row0] = bfloat(clamped_relu2_f(s0, P.clamp_scale, P.inv_clamp_scale));
            if (has1) H_out[ulong(pid) * P.N + row0 + 1u] = bfloat(clamped_relu2_f(s1, P.clamp_scale, P.inv_clamp_scale));
        }
    }
}

kernel void qh3_moe_w1_relu2_dedup(
    device const half*     X_h   [[buffer(0)]],
    device const uint*     W1    [[buffer(1)]],
    device const half*     S1    [[buffer(2)]],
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
    const uint K = P.K, Kb = K >> 5, K3u = Kb * 3u;
    device const uint* wp0 = W1 + (ulong(de.exp_id) * P.N + row0) * K3u;
    device const half* sp0 = S1 + (ulong(de.exp_id) * P.N + row0) * Kb;
    device const uint* wp1 = has1 ? (wp0 + K3u) : wp0;
    device const half* sp1 = has1 ? (sp0 + Kb)  : sp0;

    if (cnt == 1u)      qh3_w1_dedup_tile<1>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 2u) qh3_w1_dedup_tile<2>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 3u) qh3_w1_dedup_tile<3>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 4u) qh3_w1_dedup_tile<4>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 5u) qh3_w1_dedup_tile<5>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else if (cnt == 6u) qh3_w1_dedup_tile<6>(X_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, H_out, P, lane);
    else {
        uint c0 = 0u;
        while (c0 + 4u <= cnt) { qh3_w1_dedup_tile<4>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane); c0 += 4u; }
        uint rem = cnt - c0;
        if (rem == 3u)      qh3_w1_dedup_tile<3>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
        else if (rem == 2u) qh3_w1_dedup_tile<2>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
        else if (rem == 1u) qh3_w1_dedup_tile<1>(X_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, H_out, P, lane);
    }
}

template<uint CNT>
inline void qh3_w2_dedup_tile(
    device const half* H_h,
    device const uint* wp0, device const half* sp0,
    device const uint* wp1, device const half* sp1,
    const DedupExp de, uint c0, bool has1, uint row0,
    device bfloat* Y_pair, constant MoeParams& P, uint lane
) {
    const uint K = P.K;
    const uint sub4 = lane & 3u, w_off = (sub4 * 3u) >> 2, sh = (sub4 * 24u) & 31u;
    const bool two_w = (sub4 == 1u || sub4 == 2u);
    float a0[CNT], a1[CNT];
    uint  pids[CNT];
    #pragma unroll
    for (uint c = 0u; c < CNT; ++c) { a0[c] = 0.0f; a1[c] = 0.0f; pids[c] = de.pair_ids[c0 + c]; }

    for (uint k = lane * 8u; k < K; k += 256u) {
        uint blk = k >> 5;
        float sc0 = float(sp0[blk]), sc1 = float(sp1[blk]);
        half4 w0a, w0b, w1a, w1b;
        decode_q3g_8_blk_h(wp0 + blk * 3u, w_off, sh, two_w, w0a, w0b);
        decode_q3g_8_blk_h(wp1 + blk * 3u, w_off, sh, two_w, w1a, w1b);
        #pragma unroll
        for (uint c = 0u; c < CNT; ++c) {
            device const half* hp = H_h + ulong(pids[c]) * K + k;
            half4 h0 = *reinterpret_cast<device const half4*>(hp + 0u);
            half4 h1 = *reinterpret_cast<device const half4*>(hp + 4u);
            a0[c] += float(dot(h0, w0a) + dot(h1, w0b)) * sc0;
            a1[c] += float(dot(h0, w1a) + dot(h1, w1b)) * sc1;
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

kernel void qh3_moe_w2_dedup(
    device const half*     H_h   [[buffer(0)]],
    device const uint*     W2    [[buffer(1)]],
    device const half*     S2    [[buffer(2)]],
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
    const uint K = P.K, Kb = K >> 5, K3u = Kb * 3u;
    device const uint* wp0 = W2 + (ulong(de.exp_id) * P.N + row0) * K3u;
    device const half* sp0 = S2 + (ulong(de.exp_id) * P.N + row0) * Kb;
    device const uint* wp1 = has1 ? (wp0 + K3u) : wp0;
    device const half* sp1 = has1 ? (sp0 + Kb)  : sp0;

    if (cnt == 1u)      qh3_w2_dedup_tile<1>(H_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 2u) qh3_w2_dedup_tile<2>(H_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 3u) qh3_w2_dedup_tile<3>(H_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 4u) qh3_w2_dedup_tile<4>(H_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 5u) qh3_w2_dedup_tile<5>(H_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else if (cnt == 6u) qh3_w2_dedup_tile<6>(H_h, wp0, sp0, wp1, sp1, de, 0u, has1, row0, Y_pair, P, lane);
    else {
        uint c0 = 0u;
        while (c0 + 4u <= cnt) { qh3_w2_dedup_tile<4>(H_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane); c0 += 4u; }
        uint rem = cnt - c0;
        if (rem == 3u)      qh3_w2_dedup_tile<3>(H_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane);
        else if (rem == 2u) qh3_w2_dedup_tile<2>(H_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane);
        else if (rem == 1u) qh3_w2_dedup_tile<1>(H_h, wp0, sp0, wp1, sp1, de, c0, has1, row0, Y_pair, P, lane);
    }
}

template<int BM, bool IS_QH2>
inline void qh_grouped_w1_nax_impl(
    device const bfloat*  X_h,
    device const void*    W1_raw,
    device const half*    S1,
    device const uint*    sort_tok,
    device const MoeTile* tiles,
    device bfloat*        H_sorted,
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
    const uint K = P.K, Kb = K >> 5;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    device const half* s_exp = S1 + ulong(tile.exp_id) * P.N * Kb;
    const uint b_row = tid >> 1;
    const uint b_half = tid & 1u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += BK) {
        for (uint idx = tid; idx < uint(BM * 4); idx += 128u) {
            uint r = idx >> 2, c8 = (idx & 3u) * 8u;
            threadgroup bfloat* da = As + r * BK + c8;
            if (r < tile.count) {
                uint tok = sort_tok[tile.start_pair + r];
                *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X_h + ulong(tok) * K + kb + c8);
            } else {
                *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
            }
        }
        threadgroup bfloat* db = Bs + b_row * BK + b_half * 16u;
        if (gn < P.N) {
            uint blk = kb >> 5;
            float sc = float(s_exp[ulong(gn) * Kb + blk]);
            if (IS_QH2) {
                device const uchar* w_exp = reinterpret_cast<device const uchar*>(W1_raw) + ulong(tile.exp_id) * P.N * (K >> 2);
                uchar4 q = *reinterpret_cast<device const uchar4*>(w_exp + ulong(gn) * (K >> 2) + blk * 8u + b_half * 4u);
                *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(float4(decode_q2g_4_pair_h(q.x)) * sc);
                *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(float4(decode_q2g_4_pair_h(q.y)) * sc);
                *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(float4(decode_q2g_4_pair_h(q.z)) * sc);
                *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(float4(decode_q2g_4_pair_h(q.w)) * sc);
            } else {
                device const uint* w_exp = reinterpret_cast<device const uint*>(W1_raw) + (ulong(tile.exp_id) * P.N + gn) * Kb * 3u + blk * 3u;
                half4 a0, a1, b0, b1;
                if (b_half == 0u) {
                    decode_q3g_8_blk_h(w_exp, 0u, 0u,  false, a0, a1);
                    decode_q3g_8_blk_h(w_exp, 0u, 24u, true,  b0, b1);
                } else {
                    decode_q3g_8_blk_h(w_exp, 1u, 16u, true,  a0, a1);
                    decode_q3g_8_blk_h(w_exp, 2u, 8u,  false, b0, b1);
                }
                *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(float4(a0) * sc);
                *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(float4(a1) * sc);
                *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(float4(b0) * sc);
                *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(float4(b1) * sc);
            }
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

kernel void qh2_grouped_w1_relu2_nax_32(
    device const bfloat* X [[buffer(0)]], device const uchar* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uint* st [[buffer(3)]], device const MoeTile* tiles [[buffer(4)]], device bfloat* H [[buffer(5)]],
    constant MoeParams& P [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[32*32], Bs[64*32], Cs[32*64]; qh_grouped_w1_nax_impl<32, true>(X, W1, S1, st, tiles, H, As, Bs, Cs, P, tid, tg); }

kernel void qh2_grouped_w1_relu2_nax_16(
    device const bfloat* X [[buffer(0)]], device const uchar* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uint* st [[buffer(3)]], device const MoeTile* tiles [[buffer(4)]], device bfloat* H [[buffer(5)]],
    constant MoeParams& P [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[16*32], Bs[64*32], Cs[16*64]; qh_grouped_w1_nax_impl<16, true>(X, W1, S1, st, tiles, H, As, Bs, Cs, P, tid, tg); }

kernel void qh3_grouped_w1_relu2_nax_32(
    device const bfloat* X [[buffer(0)]], device const uint* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uint* st [[buffer(3)]], device const MoeTile* tiles [[buffer(4)]], device bfloat* H [[buffer(5)]],
    constant MoeParams& P [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[32*32], Bs[64*32], Cs[32*64]; qh_grouped_w1_nax_impl<32, false>(X, W1, S1, st, tiles, H, As, Bs, Cs, P, tid, tg); }

kernel void qh3_grouped_w1_relu2_nax_16(
    device const bfloat* X [[buffer(0)]], device const uint* W1 [[buffer(1)]], device const half* S1 [[buffer(2)]],
    device const uint* st [[buffer(3)]], device const MoeTile* tiles [[buffer(4)]], device bfloat* H [[buffer(5)]],
    constant MoeParams& P [[buffer(6)]], uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[16*32], Bs[64*32], Cs[16*64]; qh_grouped_w1_nax_impl<16, false>(X, W1, S1, st, tiles, H, As, Bs, Cs, P, tid, tg); }

template<int BM>
inline void qh3_grouped_w2_nax_impl(
    device const bfloat*  H_h,
    device const uint*    W2,
    device const half*    S2,
    device const uint*    sort_pid,
    device const float*   sort_w,
    device const MoeTile* tiles,
    device bfloat*        Y_pair,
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
    const uint K = P.K, Kb = K >> 5;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    device const half* s_exp = S2 + ulong(tile.exp_id) * P.N * Kb;
    const uint b_row = tid >> 1;
    const uint b_half = tid & 1u;
    const uint gn = n_base + b_row;

    for (uint kb = 0u; kb < K; kb += BK) {
        for (uint idx = tid; idx < uint(BM * 4); idx += 128u) {
            uint r = idx >> 2, c8 = (idx & 3u) * 8u;
            threadgroup bfloat* da = As + r * BK + c8;
            if (r < tile.count) {
                *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(H_h + ulong(tile.start_pair + r) * K + kb + c8);
            } else {
                *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);
            }
        }
        threadgroup bfloat* db = Bs + b_row * BK + b_half * 16u;
        if (gn < P.N) {
            uint blk = kb >> 5;
            float sc = float(s_exp[ulong(gn) * Kb + blk]);
            device const uint* w_exp = W2 + (ulong(tile.exp_id) * P.N + gn) * Kb * 3u + blk * 3u;
            half4 a0, a1, b0, b1;
            if (b_half == 0u) {
                decode_q3g_8_blk_h(w_exp, 0u, 0u,  false, a0, a1);
                decode_q3g_8_blk_h(w_exp, 0u, 24u, true,  b0, b1);
            } else {
                decode_q3g_8_blk_h(w_exp, 1u, 16u, true,  a0, a1);
                decode_q3g_8_blk_h(w_exp, 2u, 8u,  false, b0, b1);
            }
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(float4(a0) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(float4(a1) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(float4(b0) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(float4(b1) * sc);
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

kernel void qh3_grouped_w2_nax_32(
    device const bfloat* H [[buffer(0)]], device const uint* W2 [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const uint* spid [[buffer(3)]], device const float* sw [[buffer(4)]], device const MoeTile* tiles [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], constant MoeParams& P [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[32*32], Bs[64*32], Cs[32*64]; qh3_grouped_w2_nax_impl<32>(H, W2, S2, spid, sw, tiles, Y, As, Bs, Cs, P, tid, tg); }

kernel void qh3_grouped_w2_nax_16(
    device const bfloat* H [[buffer(0)]], device const uint* W2 [[buffer(1)]], device const half* S2 [[buffer(2)]],
    device const uint* spid [[buffer(3)]], device const float* sw [[buffer(4)]], device const MoeTile* tiles [[buffer(5)]],
    device bfloat* Y [[buffer(6)]], constant MoeParams& P [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]
) { threadgroup bfloat As[16*32], Bs[64*32], Cs[16*64]; qh3_grouped_w2_nax_impl<16>(H, W2, S2, spid, sw, tiles, Y, As, Bs, Cs, P, tid, tg); }


// Fast M=1 QH4 draft head computing per-TG (max_val, argmax_idx, sum_exp) in 1 pass!
kernel void qh4_head_argmax_conf_m1(
    device const bfloat* X_h     [[buffer(0)]],
    device const uchar*  W       [[buffer(1)]],
    device const half*   S       [[buffer(2)]],
    device float*        tg_vals [[buffer(3)]],
    device int*          tg_idxs [[buffer(4)]],
    device float*        tg_lse  [[buffer(5)]],
    constant GemmParams& P       [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    const uint row_base = tg * 16u + sg * 4u;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5, N = P.N;

    float best_v = -1e30f;
    int   best_i = 0;
    float sum_e  = 0.0f;

    for (uint rr = 0u; rr < 4u; ++rr) {
        uint row = row_base + rr;
        if (row >= N) break;
        device const uchar* wp = W + ulong(row) * K2;
        device const half*  sp = S + ulong(row) * Kb;
        float acc = 0.0f;
        for (uint k = lane * 8u; k < K; k += 256u) {
            float sc = float(sp[k >> 5]);
            uint u = *reinterpret_cast<device const uint*>(wp + (k >> 1));
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(X_h + k));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(X_h + k + 4u));
            acc += (dot(x0, decode_q4g_4(u)) + dot(x1, decode_q4g_4(u >> 16))) * sc;
        }
        float s = simd_sum(acc);
        if (lane == 0u) {
            if (s > best_v) {
                sum_e = sum_e * exp(best_v - s) + 1.0f;
                best_v = s; best_i = int(row);
            } else {
                sum_e += exp(s - best_v);
            }
        }
    }

    threadgroup float sv[4], sl[4];
    threadgroup int   si[4];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; sl[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = sv[0], bl = sl[0];
        int   bi = si[0];
        for (uint j = 1u; j < 4u; ++j) {
            float ov = sv[j], ol = sl[j];
            int   oi = si[j];
            if (ov > bv) {
                bl = bl * exp(bv - ov) + ol;
                bv = ov; bi = oi;
            } else if (ov == bv && oi < bi) {
                bl += ol; bi = oi;
            } else if (ov > -1e29f) {
                bl += ol * exp(ov - bv);
            }
        }
        tg_vals[tg] = bv;
        tg_idxs[tg] = bi;
        tg_lse[tg]  = bl;
    }
}
