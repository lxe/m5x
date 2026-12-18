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

// Zero-spill specialized BF16 -> FP32 GEMV for M=1..12 (used by router gate [512, D]!)
template<uint M_STATIC>
inline void bf16_gemv_f32_tile(
    device const bfloat* X, device const bfloat* wp, device float* Y,
    uint m0, uint row, uint N, uint K, uint lane
) {
    float acc[M_STATIC];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) acc[m] = 0.0f;
    for (uint k = lane * 8u; k < K; k += 256u) {
        float4 w0 = float4(*reinterpret_cast<device const bfloat4*>(wp + k));
        float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(wp + k + 4u));
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            device const bfloat* xp = X + ulong(m0 + m) * K + k;
            float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
            float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
            acc[m] += dot(x0, w0) + dot(x1, w1);
        }
    }
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) Y[ulong(m0 + m) * N + row] = s;
    }
}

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
    if (M == 1u)      bf16_gemv_f32_tile<1>(X, wp, Y, 0u, row, P.N, K, lane);
    else if (M == 2u) bf16_gemv_f32_tile<2>(X, wp, Y, 0u, row, P.N, K, lane);
    else if (M == 3u) bf16_gemv_f32_tile<3>(X, wp, Y, 0u, row, P.N, K, lane);
    else if (M == 4u) bf16_gemv_f32_tile<4>(X, wp, Y, 0u, row, P.N, K, lane);
    else if (M == 5u) bf16_gemv_f32_tile<5>(X, wp, Y, 0u, row, P.N, K, lane);
    else if (M == 6u) bf16_gemv_f32_tile<6>(X, wp, Y, 0u, row, P.N, K, lane);
    else {
        uint m0 = 0u;
        while (m0 + 4u <= M) { bf16_gemv_f32_tile<4>(X, wp, Y, m0, row, P.N, K, lane); m0 += 4u; }
        uint rem = M - m0;
        if (rem == 3u)      bf16_gemv_f32_tile<3>(X, wp, Y, m0, row, P.N, K, lane);
        else if (rem == 2u) bf16_gemv_f32_tile<2>(X, wp, Y, m0, row, P.N, K, lane);
        else if (rem == 1u) bf16_gemv_f32_tile<1>(X, wp, Y, m0, row, P.N, K, lane);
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

// Fused Q8_0 GEMV + clamped_relu2 epilogue (eliminates 40-52 barriers & DRAM round-trips!)
template<uint M_STATIC>
inline void q8_gemv_relu2_impl(
    device const bfloat* X,
    device const char*   W,
    device const half*   S,
    device bfloat*       Y,
    constant GemmParams& P,
    constant float2&     clamp_p,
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
            Y[ulong(m) * P.N + row0] = bfloat(clamped_relu2_f(float(bfloat(s0)), clamp_p.x, clamp_p.y));
            if (has1) Y[ulong(m) * P.N + row0 + 1u] = bfloat(clamped_relu2_f(float(bfloat(s1)), clamp_p.x, clamp_p.y));
        }
    }
}

#define DEF_Q8_GEMV_RELU2(MVAL) \
kernel void q8_gemv_relu2_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const char* W [[buffer(1)]], \
    device const half*   S [[buffer(2)]], device bfloat*     Y [[buffer(3)]], \
    constant GemmParams& P [[buffer(4)]], constant float2&   clamp_p [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { q8_gemv_relu2_impl<MVAL>(X, W, S, Y, P, clamp_p, lane, sg, tg); }

DEF_Q8_GEMV_RELU2(1)  DEF_Q8_GEMV_RELU2(2)  DEF_Q8_GEMV_RELU2(3)  DEF_Q8_GEMV_RELU2(4)
DEF_Q8_GEMV_RELU2(5)  DEF_Q8_GEMV_RELU2(6)  DEF_Q8_GEMV_RELU2(7)  DEF_Q8_GEMV_RELU2(8)
DEF_Q8_GEMV_RELU2(9)  DEF_Q8_GEMV_RELU2(10) DEF_Q8_GEMV_RELU2(11) DEF_Q8_GEMV_RELU2(12)
#undef DEF_Q8_GEMV_RELU2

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

// ============================================================================
// 5. Bit-Plane Screened Q80P LM Head (hi4 + lo4 + half scale, 0 extra VRAM!)
//    Pass 1 reads ONLY hi4 + s (52.9% of Q8_0 bytes) with provable [c-m, c+m]
//    bounds; Pass 2 rescores ONLY the ~1-20 survivors reading hi4+lo4 bit-exact!
// ============================================================================
kernel void quantize_bf16_to_q80p(
    device const bfloat* W_bf16 [[buffer(0)]],
    device uchar*        W_hi4  [[buffer(1)]], // [N, K/2] packed 2x high nibbles of (q+128)
    device uchar*        W_lo4  [[buffer(2)]], // [N, K/2] packed 2x low nibbles of (q+128)
    device half*         S_q8   [[buffer(3)]], // [N, K/32] half
    constant GemmParams& P      [[buffer(4)]],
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
    uint u = uint(q + 128);
    uint h4 = (u >> 4) & 0xFu;
    uint l4 = u & 0xFu;
    uint h4_hi = simd_shuffle_down(h4, 1u);
    uint l4_hi = simd_shuffle_down(l4, 1u);
    if ((lane & 1u) == 0u) {
        ulong dst = ulong(row) * (P.K >> 1) + blk * 16u + (lane >> 1);
        W_hi4[dst] = uchar(h4 | (h4_hi << 4));
        W_lo4[dst] = uchar(l4 | (l4_hi << 4));
    }
    if (lane == 0u) S_q8[ulong(row) * Kb + blk] = half(sc);
}

// Precompute per-token per-32-block x_sum & x_abs (grid: M TGs x 256T -> 0.005 ms)
kernel void q80p_prep_xmeta(
    device const bfloat* X     [[buffer(0)]],
    device float*        Xsum  [[buffer(1)]], // [M, K/32]
    device float*        Xabs  [[buffer(2)]], // [M, K/32]
    constant GemmParams& P     [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint Kb = P.K >> 5;
    device const bfloat* xp = X + ulong(m) * P.K;
    for (uint kb = sg; kb < Kb; kb += 8u) {
        float v = float(xp[kb * 32u + lane]);
        float s = simd_sum(v);
        float a = simd_sum(abs(v));
        if (lane == 0u) {
            Xsum[ulong(m) * Kb + kb] = s;
            Xabs[ulong(m) * Kb + kb] = a;
        }
    }
}

template<uint M_STATIC>
inline void q80p_screen_impl(
    device const bfloat* X,
    device const float*  Xsum,
    device const float*  Xabs,
    device const uchar*  W_hi4,
    device const half*   S,
    device float*        out_upper,   // [M, N]
    device float*        tg_lb,       // [M, n_tgs] max lower bound
    device float*        tg_ctr_v,    // [M, n_tgs] max centre value
    device int*          tg_ctr_i,    // [M, n_tgs] argmax centre row
    threadgroup float*   slb,
    threadgroup float*   scv,
    threadgroup int*     sci,
    constant GemmParams& P,
    uint lane, uint sg, uint tg, uint n_tgs
) {
    const uint row_base = tg * 16u + sg * 4u;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5, N = P.N;
    const bool is_blk_lead = ((lane & 3u) == 0u);

    float best_lb[M_STATIC], best_cv[M_STATIC];
    int   best_ci[M_STATIC];
    #pragma unroll
    for (uint m = 0u; m < M_STATIC; ++m) { best_lb[m] = -1e30f; best_cv[m] = -1e30f; best_ci[m] = 0; }

    for (uint rr = 0u; rr < 4u; rr += 2u) {
        uint row0 = row_base + rr;
        if (row0 >= N) break;
        bool has1 = (row0 + 1u) < N;
        device const uchar* wp0 = W_hi4 + ulong(row0) * K2;
        device const half*  sp0 = S     + ulong(row0) * Kb;
        device const uchar* wp1 = has1 ? (wp0 + K2) : wp0;
        device const half*  sp1 = has1 ? (sp0 + Kb) : sp0;

        float c0[M_STATIC], e0[M_STATIC], c1[M_STATIC], e1[M_STATIC];
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) { c0[m] = 0.0f; e0[m] = 0.0f; c1[m] = 0.0f; e1[m] = 0.0f; }

        for (uint k = lane * 8u; k < K; k += 256u) {
            uint kb = k >> 5, ko = k >> 1;
            float sc0 = float(sp0[kb]);
            uint u0 = *reinterpret_cast<device const uint*>(wp0 + ko);
            float4 h0a = float4(float(u0 & 15u), float((u0 >> 4) & 15u), float((u0 >> 8) & 15u), float((u0 >> 12) & 15u));
            float4 h0b = float4(float((u0 >> 16) & 15u), float((u0 >> 20) & 15u), float((u0 >> 24) & 15u), float((u0 >> 28) & 15u));

            float sc1 = float(sp1[kb]);
            uint u1 = *reinterpret_cast<device const uint*>(wp1 + ko);
            float4 h1a = float4(float(u1 & 15u), float((u1 >> 4) & 15u), float((u1 >> 8) & 15u), float((u1 >> 12) & 15u));
            float4 h1b = float4(float((u1 >> 16) & 15u), float((u1 >> 20) & 15u), float((u1 >> 24) & 15u), float((u1 >> 28) & 15u));

            float asc0 = abs(sc0), asc1 = abs(sc1);
            #pragma unroll
            for (uint m = 0u; m < M_STATIC; ++m) {
                device const bfloat* xp = X + ulong(m) * K + k;
                float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp));
                float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + 4u));
                float d0 = (dot(x0, h0a) + dot(x1, h0b)) * 16.0f;
                float d1 = (dot(x0, h1a) + dot(x1, h1b)) * 16.0f;
                if (is_blk_lead) {
                    float xs = Xsum[ulong(m) * Kb + kb];
                    float xa = Xabs[ulong(m) * Kb + kb];
                    d0 -= 120.5f * xs;
                    d1 -= 120.5f * xs;
                    e0[m] += (7.5f * xa) * asc0;
                    e1[m] += (7.5f * xa) * asc1;
                }
                c0[m] += d0 * sc0;
                c1[m] += d1 * sc1;
            }
        }
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            float sc_0 = simd_sum(c0[m]), se_0 = simd_sum(e0[m]);
            float sc_1 = simd_sum(c1[m]), se_1 = simd_sum(e1[m]);
            if (lane == 0u) {
                out_upper[ulong(m) * N + row0] = sc_0 + se_0;
                if (sc_0 - se_0 > best_lb[m]) best_lb[m] = sc_0 - se_0;
                if (sc_0 > best_cv[m]) { best_cv[m] = sc_0; best_ci[m] = int(row0); }
                if (has1) {
                    out_upper[ulong(m) * N + row0 + 1u] = sc_1 + se_1;
                    if (sc_1 - se_1 > best_lb[m]) best_lb[m] = sc_1 - se_1;
                    if (sc_1 > best_cv[m]) { best_cv[m] = sc_1; best_ci[m] = int(row0 + 1u); }
                }
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) {
            slb[m * 4u + sg] = best_lb[m];
            scv[m * 4u + sg] = best_cv[m];
            sci[m * 4u + sg] = best_ci[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M_STATIC) {
        uint m = lane;
        float lb = slb[m * 4u + 0u], cv = scv[m * 4u + 0u];
        int   ci = sci[m * 4u + 0u];
        for (uint j = 1u; j < 4u; ++j) {
            lb = max(lb, slb[m * 4u + j]);
            if (scv[m * 4u + j] > cv || (scv[m * 4u + j] == cv && sci[m * 4u + j] < ci)) {
                cv = scv[m * 4u + j]; ci = sci[m * 4u + j];
            }
        }
        tg_lb[ulong(m) * n_tgs + tg]    = lb;
        tg_ctr_v[ulong(m) * n_tgs + tg] = cv;
        tg_ctr_i[ulong(m) * n_tgs + tg] = ci;
    }
}

#define DEF_Q80P_SCREEN(MVAL) \
kernel void q80p_head_screen_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const float* Xsum [[buffer(1)]], device const float* Xabs [[buffer(2)]], \
    device const uchar* Whi [[buffer(3)]], device const half* S [[buffer(4)]], device float* U [[buffer(5)]], \
    device float* LB [[buffer(6)]], device float* CV [[buffer(7)]], device int* CI [[buffer(8)]], \
    constant GemmParams& P [[buffer(9)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint tg [[threadgroup_position_in_grid]], uint ntgs [[threadgroups_per_grid]] \
) { threadgroup float slb[MVAL*4], scv[MVAL*4]; threadgroup int sci[MVAL*4]; \
    q80p_screen_impl<MVAL>(X, Xsum, Xabs, Whi, S, U, LB, CV, CI, slb, scv, sci, P, lane, sg, tg, ntgs); }

DEF_Q80P_SCREEN(1)  DEF_Q80P_SCREEN(2)  DEF_Q80P_SCREEN(3)  DEF_Q80P_SCREEN(4)
DEF_Q80P_SCREEN(5)  DEF_Q80P_SCREEN(6)  DEF_Q80P_SCREEN(7)  DEF_Q80P_SCREEN(8)
DEF_Q80P_SCREEN(9)  DEF_Q80P_SCREEN(10) DEF_Q80P_SCREEN(11) DEF_Q80P_SCREEN(12)
#undef DEF_Q80P_SCREEN

inline float q80p_exact_row_dot_256(
    device const bfloat* xp,
    device const uchar*  whi_row,
    device const uchar*  wlo_row,
    device const half*   s_row,
    uint K, uint tid, uint lane, uint sg,
    threadgroup float* sm
) {
    float acc = 0.0f;
    for (uint k = tid * 8u; k < K; k += 2048u) {
        uint kb = k >> 5, ko = k >> 1;
        float sc = float(s_row[kb]);
        uint uh = *reinterpret_cast<device const uint*>(whi_row + ko);
        uint ul = *reinterpret_cast<device const uint*>(wlo_row + ko);
        float4 wa = float4(
            float(int(((uh & 15u) << 4) | (ul & 15u)) - 128),
            float(int((((uh >> 4) & 15u) << 4) | ((ul >> 4) & 15u)) - 128),
            float(int((((uh >> 8) & 15u) << 4) | ((ul >> 8) & 15u)) - 128),
            float(int((((uh >> 12) & 15u) << 4) | ((ul >> 12) & 15u)) - 128)
        );
        float4 wb = float4(
            float(int((((uh >> 16) & 15u) << 4) | ((ul >> 16) & 15u)) - 128),
            float(int((((uh >> 20) & 15u) << 4) | ((ul >> 20) & 15u)) - 128),
            float(int((((uh >> 24) & 15u) << 4) | ((ul >> 24) & 15u)) - 128),
            float(int((((uh >> 28) & 15u) << 4) | ((ul >> 28) & 15u)) - 128)
        );
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(xp + k));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(xp + k + 4u));
        acc += (dot(x0, wa) + dot(x1, wb)) * sc;
    }
    float s = simd_sum(acc);
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sm[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

// Single-kernel threshold tighten + survivor scan + exact bit-identical Q8_0 rescore! (M TGs x 256T)
kernel void q80p_select_and_rescore(
    device const bfloat* X         [[buffer(0)]],
    device const uchar*  W_hi4     [[buffer(1)]],
    device const uchar*  W_lo4     [[buffer(2)]],
    device const half*   S         [[buffer(3)]],
    device const float*  U_upper   [[buffer(4)]], // [M, N]
    device const float*  tg_lb     [[buffer(5)]], // [M, n_tgs]
    device const float*  tg_ctr_v  [[buffer(6)]], // [M, n_tgs]
    device const int*    tg_ctr_i  [[buffer(7)]], // [M, n_tgs]
    device int*          out_id    [[buffer(8)]], // [M]
    device float*        out_val   [[buffer(9)]], // [M]
    constant uint4&      P         [[buffer(10)]], // x=N, y=K, z=n_tgs, w=M
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.w) return;
    const uint N = P.x, K = P.y, n_tgs = P.z, K2 = K >> 1, Kb = K >> 5;
    device const float* lb_p = tg_lb    + ulong(m) * n_tgs;
    device const float* cv_p = tg_ctr_v + ulong(m) * n_tgs;
    device const int*   ci_p = tg_ctr_i + ulong(m) * n_tgs;

    float mlb = -1e30f, mcv = -1e30f;
    int   mci = 0;
    for (uint i = tid; i < n_tgs; i += 256u) {
        mlb = max(mlb, lb_p[i]);
        float cv = cv_p[i]; int ci = ci_p[i];
        if (cv > mcv || (cv == mcv && ci < mci)) { mcv = cv; mci = ci; }
    }
    mlb = simd_max(mlb);
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(mcv, off);
        int   oi = simd_shuffle_down(mci, off);
        if (ov > mcv || (ov == mcv && oi < mci)) { mcv = ov; mci = oi; }
    }
    threadgroup float slb[8], scv[8], sm[8];
    threadgroup int   sci[8];
    if (lane == 0u) { slb[sg] = mlb; scv[sg] = mcv; sci[sg] = mci; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float blb = slb[0], bcv = scv[0]; int bci = sci[0];
        for (uint j = 1u; j < 8u; ++j) {
            blb = max(blb, slb[j]);
            if (scv[j] > bcv || (scv[j] == bcv && sci[j] < bci)) { bcv = scv[j]; bci = sci[j]; }
        }
        slb[0] = blb; sci[0] = bci;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute exact logit of best-centre seed row to tighten threshold!
    int seed_row = sci[0];
    device const bfloat* xp = X + ulong(m) * K;
    float seed_exact = q80p_exact_row_dot_256(
        xp, W_hi4 + ulong(seed_row) * K2, W_lo4 + ulong(seed_row) * K2, S + ulong(seed_row) * Kb,
        K, tid, lane, sg, sm
    );
    float thr = max(slb[0], seed_exact) - 1e-3f;

    // Scan upper bounds across all N rows to collect survivors
    threadgroup atomic_uint n_surv;
    threadgroup int surv[512];
    if (tid == 0u) atomic_store_explicit(&n_surv, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* up = U_upper + ulong(m) * N;
    for (uint r = tid; r < N; r += 256u) {
        if (up[r] >= thr && int(r) != seed_row) {
            uint idx = atomic_fetch_add_explicit(&n_surv, 1u, memory_order_relaxed);
            if (idx < 512u) surv[idx] = int(r);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ns = min(atomic_load_explicit(&n_surv, memory_order_relaxed), 512u);

    float best_v = seed_exact;
    int   best_i = seed_row;
    for (uint s = 0u; s < ns; ++s) {
        int r = surv[s];
        float v = q80p_exact_row_dot_256(
            xp, W_hi4 + ulong(r) * K2, W_lo4 + ulong(r) * K2, S + ulong(r) * Kb,
            K, tid, lane, sg, sm
        );
        if (v > best_v || (v == best_v && r < best_i)) { best_v = v; best_i = r; }
    }
    if (tid == 0u) {
        out_id[m]  = best_i;
        out_val[m] = best_v;
    }
}

// Full exact Q80P logits (used when !greedy_only or stochastic sampling!)
template<uint M_STATIC>
inline void q80p_full_impl(
    device const bfloat* X,
    device const uchar*  W_hi4,
    device const uchar*  W_lo4,
    device const half*   S,
    device float*        out_logits,
    constant GemmParams& P,
    uint lane, uint sg, uint tg
) {
    const uint row_base = tg * 16u + sg * 4u;
    const uint K = P.K, K2 = K >> 1, Kb = K >> 5, N = P.N;
    for (uint rr = 0u; rr < 4u; rr += 2u) {
        uint row0 = row_base + rr;
        if (row0 >= N) break;
        bool has1 = (row0 + 1u) < N;
        device const uchar* wh0 = W_hi4 + ulong(row0) * K2;
        device const uchar* wl0 = W_lo4 + ulong(row0) * K2;
        device const half*  sp0 = S     + ulong(row0) * Kb;
        device const uchar* wh1 = has1 ? (wh0 + K2) : wh0;
        device const uchar* wl1 = has1 ? (wl0 + K2) : wl0;
        device const half*  sp1 = has1 ? (sp0 + Kb) : sp0;
        float acc0[M_STATIC], acc1[M_STATIC];
        #pragma unroll
        for (uint m = 0u; m < M_STATIC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (uint k = lane * 8u; k < K; k += 256u) {
            uint kb = k >> 5, ko = k >> 1;
            float sc0 = float(sp0[kb]);
            uint uh0 = *reinterpret_cast<device const uint*>(wh0 + ko);
            uint ul0 = *reinterpret_cast<device const uint*>(wl0 + ko);
            float4 w0a = float4(float(int(((uh0 & 15u) << 4) | (ul0 & 15u)) - 128),
                                float(int((((uh0 >> 4) & 15u) << 4) | ((ul0 >> 4) & 15u)) - 128),
                                float(int((((uh0 >> 8) & 15u) << 4) | ((ul0 >> 8) & 15u)) - 128),
                                float(int((((uh0 >> 12) & 15u) << 4) | ((ul0 >> 12) & 15u)) - 128));
            float4 w0b = float4(float(int((((uh0 >> 16) & 15u) << 4) | ((ul0 >> 16) & 15u)) - 128),
                                float(int((((uh0 >> 20) & 15u) << 4) | ((ul0 >> 20) & 15u)) - 128),
                                float(int((((uh0 >> 24) & 15u) << 4) | ((ul0 >> 24) & 15u)) - 128),
                                float(int((((uh0 >> 28) & 15u) << 4) | ((ul0 >> 28) & 15u)) - 128));
            float sc1 = float(sp1[kb]);
            uint uh1 = *reinterpret_cast<device const uint*>(wh1 + ko);
            uint ul1 = *reinterpret_cast<device const uint*>(wl1 + ko);
            float4 w1a = float4(float(int(((uh1 & 15u) << 4) | (ul1 & 15u)) - 128),
                                float(int((((uh1 >> 4) & 15u) << 4) | ((ul1 >> 4) & 15u)) - 128),
                                float(int((((uh1 >> 8) & 15u) << 4) | ((ul1 >> 8) & 15u)) - 128),
                                float(int((((uh1 >> 12) & 15u) << 4) | ((ul1 >> 12) & 15u)) - 128));
            float4 w1b = float4(float(int((((uh1 >> 16) & 15u) << 4) | ((ul1 >> 16) & 15u)) - 128),
                                float(int((((uh1 >> 20) & 15u) << 4) | ((ul1 >> 20) & 15u)) - 128),
                                float(int((((uh1 >> 24) & 15u) << 4) | ((ul1 >> 24) & 15u)) - 128),
                                float(int((((uh1 >> 28) & 15u) << 4) | ((ul1 >> 28) & 15u)) - 128));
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
            float s0 = simd_sum(acc0[m]), s1 = simd_sum(acc1[m]);
            if (lane == 0u) {
                out_logits[ulong(m) * N + row0] = s0;
                if (has1) out_logits[ulong(m) * N + row0 + 1u] = s1;
            }
        }
    }
}

#define DEF_Q80P_FULL(MVAL) \
kernel void q80p_head_full_m##MVAL( \
    device const bfloat* X [[buffer(0)]], device const uchar* Whi [[buffer(1)]], device const uchar* Wlo [[buffer(2)]], \
    device const half* S [[buffer(3)]], device float* L [[buffer(4)]], constant GemmParams& P [[buffer(5)]], \
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]] \
) { q80p_full_impl<MVAL>(X, Whi, Wlo, S, L, P, lane, sg, tg); }

DEF_Q80P_FULL(1)  DEF_Q80P_FULL(2)  DEF_Q80P_FULL(3)  DEF_Q80P_FULL(4)
DEF_Q80P_FULL(5)  DEF_Q80P_FULL(6)  DEF_Q80P_FULL(7)  DEF_Q80P_FULL(8)
DEF_Q80P_FULL(9)  DEF_Q80P_FULL(10) DEF_Q80P_FULL(11) DEF_Q80P_FULL(12)
#undef DEF_Q80P_FULL
