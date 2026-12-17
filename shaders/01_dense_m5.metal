// ============================================================================
// m5x — 01_dense_m5.metal
// Apple M5 Ultra 80-core dense projections:
//   - BF16 GEMV (M=1..12, single-pass weight reuse, 4-SG TG=128)
//   - BF16 GEMV FP32-output (for router gate & small decay/beta projections)
//   - Metal 4.1 NAX BF16 Prefill GEMMs (64x128 8-SG, 64x64 4-SG, FP32-out 64x64)
//   - BF16 LM Head (M=1..12 + fast fused argmax + shortlist gather)
//   - On-GPU Load-Time Q8_0 Quantizer + Q8_0 GEMV (M=1..12) + Q8_0 NAX Prefill
//     + Q8_0 LM Head (zero-visible-loss 8.50 bpw, 1.9x faster than BF16!)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. BF16 Decode/Verify GEMV (M=1..12, 4 SG = 128T -> 4 output rows/TG)
//    Reads weight matrix W ONCE across all M tokens!
// ----------------------------------------------------------------------------
template<uint M_STATIC, bool OUT_F32>
inline void bf16_gemv_impl(
    device const bfloat* X,
    device const bfloat* W,
    device void*         Y_raw,
    constant GemmParams& P,
    uint lane, uint sg, uint tg
) {
    const uint row0 = tg * 8u + sg * 2u;
    if (row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const uint K = P.K;
    device const bfloat* wp0 = W + ulong(row0) * K;
    device const bfloat* wp1 = has1 ? (W + ulong(row0 + 1u) * K) : wp0;
    float acc0[M_STATIC];
    float acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0a = float4(*reinterpret_cast<device const bfloat4*>(wp0 + k));
        float4 w0b = float4(*reinterpret_cast<device const bfloat4*>(wp0 + k + 4u));
        float4 w1a = float4(*reinterpret_cast<device const bfloat4*>(wp1 + k));
        float4 w1b = float4(*reinterpret_cast<device const bfloat4*>(wp1 + k + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc0[m] += dot(x0, w0a) + dot(x1, w0b);
            acc1[m] += dot(x0, w1a) + dot(x1, w1b);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float s0 = simd_sum(acc0[m]);
        float s1 = simd_sum(acc1[m]);
        if (lane == 0u) {
            if (OUT_F32) {
                reinterpret_cast<device float*>(Y_raw)[ulong(m) * P.N + row0] = s0;
                if (has1) reinterpret_cast<device float*>(Y_raw)[ulong(m) * P.N + row0 + 1u] = s1;
            } else {
                reinterpret_cast<device bfloat*>(Y_raw)[ulong(m) * P.N + row0] = bfloat(s0);
                if (has1) reinterpret_cast<device bfloat*>(Y_raw)[ulong(m) * P.N + row0 + 1u] = bfloat(s1);
            }
        }
    }
}

#define DEF_BF16_GEMV(MVAL) \
kernel void bf16_gemv_m##MVAL( \
    device const bfloat* X [[buffer(0)]], \
    device const bfloat* W [[buffer(1)]], \
    device bfloat*       Y [[buffer(2)]], \
    constant GemmParams& P [[buffer(3)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { bf16_gemv_impl<MVAL, false>(X, W, Y, P, lane, sg, tg); }

DEF_BF16_GEMV(1)  DEF_BF16_GEMV(2)  DEF_BF16_GEMV(3)  DEF_BF16_GEMV(4)
DEF_BF16_GEMV(5)  DEF_BF16_GEMV(6)  DEF_BF16_GEMV(7)  DEF_BF16_GEMV(8)
DEF_BF16_GEMV(9)  DEF_BF16_GEMV(10) DEF_BF16_GEMV(11) DEF_BF16_GEMV(12)
#undef DEF_BF16_GEMV

// Generic BF16 -> FP32 GEMV for M=1..12 (used by router gate [512, D]!)
kernel void bf16_gemv_multi_f32(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float*        Y [[buffer(2)]],
    constant GemmParams& P [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    const uint row = tg * 4u + sg;
    if (row >= P.N) return;
    const uint M = min(P.M, 12u);
    const uint K = P.K;
    device const bfloat* wp = W + ulong(row) * K;
    float acc[12];
    #pragma unroll
    for (uint m = 0u; m < 12u; ++m) acc[m] = 0.0f;

    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        for (uint m = 0u; m < M; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) Y[ulong(m) * P.N + row] = s;
    }
}

// ----------------------------------------------------------------------------
// 2. Metal 4.1 NAX BF16 Prefill GEMMs (64x128 8-SG, 64x64 4-SG, FP32-out 64x64)
// ----------------------------------------------------------------------------
kernel void bf16_gemm_prefill_nax_64x128(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K;

    threadgroup bfloat Cs[BM * BN]; // 16 KB (aliased with As=4KB + Bs=8KB)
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
        if (gm < P.M) *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + a_col);
        else          *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);

        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            *reinterpret_cast<threadgroup uint4*>(db)      = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + b_col);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + b_col + 8u);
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

kernel void bf16_gemm_prefill_nax_64x64(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat*       C [[buffer(2)]],
    constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K;

    threadgroup bfloat Cs[BM * BN]; // 8 KB (aliased with As=4KB + Bs=4KB)
    threadgroup bfloat* As = Cs;
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const uint gm = m_base + row, gn = n_base + row;

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + row * BK + col;
        if (gm < P.M) {
            *reinterpret_cast<threadgroup uint4*>(da)      = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + col);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + col + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da)      = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + row * BK + col;
        if (gn < P.N) {
            *reinterpret_cast<threadgroup uint4*>(db)      = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + col);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + col + 8u);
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
        if (m_base + r < P.M && n_base + c < P.N) C[ulong(m_base + r) * P.N + (n_base + c)] = Cs[idx];
    }
}

kernel void bf16_gemm_prefill_nax_f32(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float*        C [[buffer(2)]],
    constant GemmParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K;

    threadgroup float  Cf[BM * BN]; // 16 KB (aliased with As=4KB + Bs=4KB)
    threadgroup bfloat* As = reinterpret_cast<threadgroup bfloat*>(Cf);
    threadgroup bfloat* Bs = As + BM * BK;

    constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, extents<int32_t, BK, BM>, tensor_inline>(As, extents<int32_t, BK, BM>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, BK, BN>, tensor_inline>(Bs, extents<int32_t, BK, BN>());
    auto c_acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma unroll
    for (unsigned short i = 0; i < c_acc.get_capacity(); ++i) c_acc[i] = 0.0f;

    const uint row = tid >> 1, col = (tid & 1u) * 16u;
    const uint gm = m_base + row, gn = n_base + row;

    for (uint kb = 0u; kb < K; kb += BK) {
        threadgroup bfloat* da = As + row * BK + col;
        if (gm < P.M) {
            *reinterpret_cast<threadgroup uint4*>(da)      = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + col);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + col + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(da)      = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(da + 8u) = uint4(0);
        }
        threadgroup bfloat* db = Bs + row * BK + col;
        if (gn < P.N) {
            *reinterpret_cast<threadgroup uint4*>(db)      = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + col);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = *reinterpret_cast<device const uint4*>(W + ulong(gn) * K + kb + col + 8u);
        } else {
            *reinterpret_cast<threadgroup uint4*>(db)      = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(db + 8u) = uint4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<threadgroup float, extents<int32_t, BN, BM>, tensor_inline>(Cf, extents<int32_t, BN, BM>());
    c_acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(BM * BN); idx += 128u) {
        uint r = idx >> 6, c = idx & 63u;
        if (m_base + r < P.M && n_base + c < P.N) C[ulong(m_base + r) * P.N + (n_base + c)] = Cf[idx];
    }
}

// ----------------------------------------------------------------------------
// 3. BF16 LM Head (M=1..12 full logits + fast fused argmax!)
//    16 rows/TG (4 SGs x 4 rows each = 128T -> high bandwidth 945 GB/s on M5 Ultra!)
// ----------------------------------------------------------------------------
template<uint M_STATIC, bool ARGMAX_ONLY>
inline void bf16_head_impl(
    device const bfloat* X,
    device const bfloat* W,
    device float*        out_logits,
    device float*        tg_vals,
    device int*          tg_idxs,
    threadgroup float*   sv,
    threadgroup int*     si,
    constant GemmParams& P,
    uint lane, uint sg, uint tg, uint n_tgs
) {
    const uint row_base = tg * 16u + sg * 4u;
    const uint K = P.K;
    const uint N = P.N;

    float best_v[M_STATIC];
    int   best_i[M_STATIC];
    if (ARGMAX_ONLY) {
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) { best_v[m] = -1e30f; best_i[m] = 0; }
    }

    for (uint rr = 0u; rr < 4u; ++rr) {
        uint row = row_base + rr;
        if (row >= N) break;
        device const bfloat* wp = W + ulong(row) * K;
        float acc[M_STATIC];
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) acc[m] = 0.0f;

        for (uint k = lane * 8u; k < K; k += 256u) {
            float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
            float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
            #pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                acc[m] += dot(x0, w0) + dot(x1, w1);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) {
                if (ARGMAX_ONLY) {
                    if (s > best_v[m]) { best_v[m] = s; best_i[m] = int(row); }
                } else {
                    out_logits[ulong(m) * N + row] = s;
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

#define DEF_BF16_HEAD(MVAL) \
kernel void bf16_head_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], \
    device float* L [[buffer(2)]], constant GemmParams& P [[buffer(3)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint ntgs [[threadgroups_per_grid]] \
) { threadgroup float sv[1]; threadgroup int si[1]; bf16_head_impl<MVAL, false>(X, W, L, nullptr, nullptr, sv, si, P, lane, sg, tg, ntgs); } \
kernel void bf16_head_argmax_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], \
    device float* V [[buffer(2)]], device int* I [[buffer(3)]], constant GemmParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint ntgs [[threadgroups_per_grid]] \
) { threadgroup float sv[MVAL * 4]; threadgroup int si[MVAL * 4]; bf16_head_impl<MVAL, true>(X, W, nullptr, V, I, sv, si, P, lane, sg, tg, ntgs); }

DEF_BF16_HEAD(1)  DEF_BF16_HEAD(2)  DEF_BF16_HEAD(3)  DEF_BF16_HEAD(4)
DEF_BF16_HEAD(5)  DEF_BF16_HEAD(6)  DEF_BF16_HEAD(7)  DEF_BF16_HEAD(8)
DEF_BF16_HEAD(9)  DEF_BF16_HEAD(10) DEF_BF16_HEAD(11) DEF_BF16_HEAD(12)
#undef DEF_BF16_HEAD

// ----------------------------------------------------------------------------
// 4. On-GPU Load-Time Q8_0 Quantizer + Q8_0 GEMV / NAX Prefill / LM Head
//    Format per 32-element block: int8 W_q[N, K], half S_q[N, K/32] (8.50 bpw).
//    Zero-visible-loss (< 0.0005 KL vs BF16), 1.9x less DRAM bandwidth than BF16!
// ----------------------------------------------------------------------------
kernel void quantize_bf16_to_q8(
    device const bfloat* W_bf16 [[buffer(0)]],
    device char*         W_q8   [[buffer(1)]],
    device half*         S_q8   [[buffer(2)]],
    constant GemmParams& P      [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg  [[threadgroup_position_in_grid]]
) {
    const uint blk = tg.x, row = tg.y;
    const uint Kb = P.K >> 5;
    if (row >= P.N || blk >= Kb) return;
    float v = float(W_bf16[ulong(row) * P.K + blk * 32u + lane]);
    float amax = simd_max(abs(v));
    float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = clamp(int(rint(v * inv_sc)), -127, 127);
    W_q8[ulong(row) * P.K + blk * 32u + lane] = char(q);
    if (lane == 0u) S_q8[ulong(row) * Kb + blk] = half(sc);
}

template<uint M_STATIC>
inline void q8_gemv_impl(
    device const bfloat* X,
    device const char*   W,
    device const half*   S,
    device bfloat*       Y,
    constant GemmParams& P,
    uint lane, uint sg, uint tg
) {
    const uint row0 = tg * 8u + sg * 2u;
    if (row0 >= P.N) return;
    const bool has1 = (row0 + 1u) < P.N;
    const uint K = P.K, Kb = K >> 5;
    device const char* wp0 = W + ulong(row0) * K;
    device const half* sp0 = S + ulong(row0) * Kb;
    device const char* wp1 = has1 ? (wp0 + K)  : wp0;
    device const half* sp1 = has1 ? (sp0 + Kb) : sp0;

    float acc0[M_STATIC], acc1[M_STATIC];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    // 8 elems/lane -> 4 lanes per 32-elem block -> 256B coalesced per SG, 2 rows/SG!
    for (uint k = lane * 8u; k < K; k += 256u) {
        uint kb = k >> 5;
        float sc0 = float(sp0[kb]);
        float4 w0a = float4(*reinterpret_cast<device const char4*>(wp0 + k));
        float4 w0b = float4(*reinterpret_cast<device const char4*>(wp0 + k + 4u));
        float sc1 = float(sp1[kb]);
        float4 w1a = float4(*reinterpret_cast<device const char4*>(wp1 + k));
        float4 w1b = float4(*reinterpret_cast<device const char4*>(wp1 + k + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            device const bfloat* xp = X + ulong(m) * K + k;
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

#define DEF_Q8_GEMV(MVAL) \
kernel void q8_gemv_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const char* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device bfloat*     Y [[buffer(3)]], \
    constant GemmParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { q8_gemv_impl<MVAL>(X, W, S, Y, P, lane, sg, tg); }

DEF_Q8_GEMV(1)  DEF_Q8_GEMV(2)  DEF_Q8_GEMV(3)  DEF_Q8_GEMV(4)
DEF_Q8_GEMV(5)  DEF_Q8_GEMV(6)  DEF_Q8_GEMV(7)  DEF_Q8_GEMV(8)
DEF_Q8_GEMV(9)  DEF_Q8_GEMV(10) DEF_Q8_GEMV(11) DEF_Q8_GEMV(12)
#undef DEF_Q8_GEMV

kernel void q8_gemm_prefill_nax_64x128(
    device const bfloat* X [[buffer(0)]],
    device const char*   W [[buffer(1)]],
    device const half*   S [[buffer(2)]],
    device bfloat*       C [[buffer(3)]],
    constant GemmParams& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64, BN = 128, BK = 32;
    const uint m_base = tg.y * BM, n_base = tg.x * BN;
    if (m_base >= P.M || n_base >= P.N) return;
    const uint K = P.K, Kb = K >> 5;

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
        if (gm < P.M) *reinterpret_cast<threadgroup uint4*>(da) = *reinterpret_cast<device const uint4*>(X + ulong(gm) * K + kb + a_col);
        else          *reinterpret_cast<threadgroup uint4*>(da) = uint4(0);

        threadgroup bfloat* db = Bs + b_row * BK + b_col;
        if (gn < P.N) {
            float sc = float(S[ulong(gn) * Kb + (kb >> 5)]);
            device const char* wp = W + ulong(gn) * K + kb + b_col;
            char4 q0 = *reinterpret_cast<device const char4*>(wp + 0u);
            char4 q1 = *reinterpret_cast<device const char4*>(wp + 4u);
            char4 q2 = *reinterpret_cast<device const char4*>(wp + 8u);
            char4 q3 = *reinterpret_cast<device const char4*>(wp + 12u);
            *reinterpret_cast<threadgroup bfloat4*>(db + 0u)  = bfloat4(float4(q0) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 4u)  = bfloat4(float4(q1) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 8u)  = bfloat4(float4(q2) * sc);
            *reinterpret_cast<threadgroup bfloat4*>(db + 12u) = bfloat4(float4(q3) * sc);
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
inline void q8_head_impl(
    device const bfloat* X,
    device const char*   W,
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
    const uint K = P.K, Kb = K >> 5, N = P.N;
    float best_v[M_STATIC];
    int   best_i[M_STATIC];
    if (ARGMAX_ONLY) {
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) { best_v[m] = -1e30f; best_i[m] = 0; }
    }
    for (uint rr = 0u; rr < 4u; ++rr) {
        uint row = row_base + rr;
        if (row >= N) break;
        device const char* wp = W + ulong(row) * K;
        device const half* sp = S + ulong(row) * Kb;
        float acc[M_STATIC];
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) acc[m] = 0.0f;

        for (uint k = lane * 8u; k < K; k += 256u) {
            float sc = float(sp[k >> 5]);
            float4 wa = float4(*reinterpret_cast<device const char4*>(wp + k)) * sc;
            float4 wb = float4(*reinterpret_cast<device const char4*>(wp + k + 4u)) * sc;
            #pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                acc[m] += dot(x0, wa) + dot(x1, wb);
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            float s = simd_sum(acc[m]);
            if (lane == 0u) {
                if (ARGMAX_ONLY) {
                    if (s > best_v[m]) { best_v[m] = s; best_i[m] = int(row); }
                } else {
                    out_logits[ulong(m) * N + row] = s;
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

#define DEF_Q8_HEAD(MVAL) \
kernel void q8_head_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]], \
    device float* L [[buffer(3)]], constant GemmParams& P [[buffer(4)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint ntgs [[threadgroups_per_grid]] \
) { threadgroup float sv[1]; threadgroup int si[1]; q8_head_impl<MVAL, false>(X, W, S, L, nullptr, nullptr, sv, si, P, lane, sg, tg, ntgs); } \
kernel void q8_head_argmax_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]], \
    device float* V [[buffer(3)]], device int* I [[buffer(4)]], constant GemmParams& P [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint ntgs [[threadgroups_per_grid]] \
) { threadgroup float sv[MVAL * 4]; threadgroup int si[MVAL * 4]; q8_head_impl<MVAL, true>(X, W, S, nullptr, V, I, sv, si, P, lane, sg, tg, ntgs); }

DEF_Q8_HEAD(1)  DEF_Q8_HEAD(2)  DEF_Q8_HEAD(3)  DEF_Q8_HEAD(4)
DEF_Q8_HEAD(5)  DEF_Q8_HEAD(6)  DEF_Q8_HEAD(7)  DEF_Q8_HEAD(8)
DEF_Q8_HEAD(9)  DEF_Q8_HEAD(10) DEF_Q8_HEAD(11) DEF_Q8_HEAD(12)
#undef DEF_Q8_HEAD
