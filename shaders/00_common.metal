// ============================================================================
// m5x — 00_common.metal
// Metal 4.1 (Apple M5 Ultra / 80-core) shared types, LUTs, Wide Residual
// fused write+read+RMSNorm (+ optional unnormalized H32), LayerNorm, clamped
// ReLU^2, MTP input fusion, and argmax utilities.
// ============================================================================
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ----------------------------------------------------------------------------
// Shared Parameter Structs (must match native/src/engine.mm byte-for-byte)
// ----------------------------------------------------------------------------
struct GemmParams {
    uint M, N, K;
    uint pad;
};

struct WideParams {
    uint M, D, num_streams;
    uint flags; // bit0: do_write, bit1: extra_update, bit2: do_read1, bit3: do_read2, bit4: h32_out1, bit5: h32_out2
    float eps1, eps2, max_forget;
    uint pad;
};

struct NormParams {
    uint M, D;
    float eps;
    uint h32_out;
};

struct ClampRelu2Params {
    uint numel;
    float clamp_scale;
    float inv_clamp_scale;
    uint pad;
};

struct GdpConvParams {
    uint M, C, conv_k;
    uint is_spec_verify; // if 1, do not overwrite conv_state; write conv_win[3+M]
};

struct GdpDecayParams {
    uint M, H, num_hh;
    uint has_lb;
    float lb;
    uint pad;
};

struct GdpRecurParams {
    uint M, H, K_dim, V_dim, num_hh;
    uint q_dim, k_dim, v_dim;
    uint is_spec_verify; // if 1, read S_base without overwriting; write compact replay buffers
    float q_scale;       // 1 / sqrt(K_dim)
    uint pad0, pad1;
};

struct GdpCommitParams {
    uint n_layers, n_keep, H, K_dim, V_dim, num_hh, C_conv, conv_k;
    uint max_spec_M;
    uint pad0, pad1, pad2;
};

struct GdpONormParams {
    uint M, H, V_dim;
    float eps;
    uint h32_out;
    uint pad;
};

struct DsaKvParams {
    uint M, q_dim, kv_dim, start_pos;
};

struct DsaIdxParams {
    uint M, H, D, seq_len, start_pos, topk;
    float weight_scale;
    uint is_prefill;
};

struct DsaAttnParams {
    uint M, H, D, seq_len, start_pos, topk;
    uint use_sparse; // 1 if seq_len > topk
    uint n_splits;
    float scale;     // 1 / sqrt(D)
    uint h32_out;
    uint pad0;       // tree_b_slot (3 if 2-branch tree active)
    uint kv_mode;    // 0=BF16, 1=INT8, 2=H256-K8V5, 3=H256-QH4
};

struct MoeGateParams {
    uint M, E, K, topk;
    float route_scale;
    float swift_thresh;
    uint bias_on_logits; // 1=Flash ("logit"), 0=Nano ("score")
    uint safe_draft_k;   // 0=off (use swift_thresh); >0=SafeHighK (anchor m=0 exact Top-10, drafts m>=1 top-k + free union reuse)
};

struct GdpFusedParams {
    uint M, H, num_hh, q_dim, k_dim, v_dim, C_conv, row_stride;
    float q_scale, lb, norm_eps;
    uint has_lb, is_spec_verify, h32_out, pad0, pad1;
};

struct MoeParams {
    uint M, N, K, topk, num_pairs;
    float clamp_scale;
    float inv_clamp_scale;
    uint pad;
};

struct MoeReduceParams {
    uint M, D, topk;
    float eps;
    uint h32_out;
    uint pad;
};

struct GatherParams {
    uint V_short, K;
};

struct DedupExp {
    uint exp_id;
    uint count;
    uint tok_ids[12];
    float weights[12];
    uint pair_ids[12];
};

struct MoeTile {
    uint exp_id;
    uint start_pair;
    uint count;
    uint m_off;
};

// ----------------------------------------------------------------------------
// Fast Helpers: E2M1 FP4, E8M0 Scale, Unnormalized FWHT-32, Clamped ReLU^2
// ----------------------------------------------------------------------------
constant float FP4_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float decode_e8m0(uchar e) {
    return as_type<float>(uint(e) << 23);
}

inline bfloat decode_e8m0_bf(uchar e) {
    return bfloat(as_type<float>(uint(e) << 23));
}

inline float4 decode_fp4x4(ushort u) {
    return float4(
        FP4_LUT[u & 0xFu],
        FP4_LUT[(u >> 4) & 0xFu],
        FP4_LUT[(u >> 8) & 0xFu],
        FP4_LUT[(u >> 12) & 0xFu]
    );
}

inline float clamped_relu2_f(float x, float scale, float inv_scale) {
    float c = scale * tanh(x * inv_scale);
    float r = max(0.0f, float(bfloat(c)));
    return r * r;
}

inline float fast_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// 4-bit Gaussian Lloyd-Max codebook (shared by QH4 weights & H256-QH4 KV cache)
constant float Q4G_LUT[16] = {
    -2.732596f, -2.069017f, -1.618048f, -1.256231f, -0.942350f, -0.656758f, -0.388055f, -0.128397f,
     0.128397f,  0.388055f,  0.656758f,  0.942350f,  1.256231f,  1.618048f,  2.069017f,  2.732596f
};
constant half Q4G_LUT_H[16] = {
    -2.7326h, -2.0690h, -1.6180h, -1.2562h, -0.9424h, -0.6568h, -0.3881h, -0.1284h,
     0.1284h,  0.3881h,  0.6568h,  0.9424h,  1.2562h,  1.6180h,  2.0690h,  2.7326h
};
inline float4 decode_q4g_4(ushort u) {
    return float4(Q4G_LUT[u & 15u], Q4G_LUT[(u >> 4) & 15u], Q4G_LUT[(u >> 8) & 15u], Q4G_LUT[(u >> 12) & 15u]);
}
inline half4 decode_q4g_4_h(ushort u) {
    return half4(Q4G_LUT_H[u & 15u], Q4G_LUT_H[(u >> 4) & 15u], Q4G_LUT_H[(u >> 8) & 15u], Q4G_LUT_H[(u >> 12) & 15u]);
}
inline uint nearest_q4g(float u) {
    uint lo = 0u;
    if (u >= 0.0f) lo = 8u;
    if (u >= 0.5f * (Q4G_LUT[lo + 3u] + Q4G_LUT[lo + 4u])) lo += 4u;
    if (u >= 0.5f * (Q4G_LUT[lo + 1u] + Q4G_LUT[lo + 2u])) lo += 2u;
    if (u >= 0.5f * (Q4G_LUT[lo + 0u] + Q4G_LUT[lo + 1u])) lo += 1u;
    return lo;
}

// 32-point unnormalized Walsh-Hadamard across 32 lanes (1 elem/lane)
inline float fwht32_lane1(float v, uint lane) {
    #pragma unroll
    for (uint s = 1u; s <= 16u; s <<= 1) {
        float p = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + p) : (p - v);
    }
    return v;
}

// 32-point unnormalized Walsh-Hadamard across 8 consecutive lanes (4 elems/lane, zero smem!)
inline float4 fwht32_lane4(float4 v, uint lane) {
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    { float4 p = simd_shuffle_xor(v, 1u); v = ((lane & 1u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 2u); v = ((lane & 2u) == 0u) ? (v + p) : (p - v); }
    { float4 p = simd_shuffle_xor(v, 4u); v = ((lane & 4u) == 0u) ? (v + p) : (p - v); }
    return v;
}

// 32-point unnormalized Walsh-Hadamard across 4 consecutive lanes (8 elems/lane, zero smem!)
inline void fwht32_lane8(thread float4& x0, thread float4& x1, uint lane) {
    x0 = float4(x0.x + x0.y, x0.x - x0.y, x0.z + x0.w, x0.z - x0.w);
    x1 = float4(x1.x + x1.y, x1.x - x1.y, x1.z + x1.w, x1.z - x1.w);
    x0 = float4(x0.x + x0.z, x0.y + x0.w, x0.x - x0.z, x0.y - x0.w);
    x1 = float4(x1.x + x1.z, x1.y + x1.w, x1.x - x1.z, x1.y - x1.w);
    float4 t0 = x0 + x1;
    float4 t1 = x0 - x1;
    x0 = t0; x1 = t1;
    { float4 p0 = simd_shuffle_xor(x0, 1u); float4 p1 = simd_shuffle_xor(x1, 1u);
      bool lo = (lane & 1u) == 0u; x0 = lo ? (x0 + p0) : (p0 - x0); x1 = lo ? (x1 + p1) : (p1 - x1); }
    { float4 p0 = simd_shuffle_xor(x0, 2u); float4 p1 = simd_shuffle_xor(x1, 2u);
      bool lo = (lane & 2u) == 0u; x0 = lo ? (x0 + p0) : (p0 - x0); x1 = lo ? (x1 + p1) : (p1 - x1); }
}

// 256-point orthonormal Walsh-Hadamard across 32 lanes (8 elems/lane = 256 dims, ZERO smem, ZERO barriers!)
// Self-inverse: H_256^T = H_256, H_256^2 = I (scaled by 1/sqrt(256) = 0.0625f).
inline void fwht256_lane8(thread float4& x0, thread float4& x1, uint lane) {
    fwht32_lane8(x0, x1, lane);
    { float4 p0 = simd_shuffle_xor(x0, 4u);  float4 p1 = simd_shuffle_xor(x1, 4u);
      bool lo = (lane & 4u)  == 0u; x0 = lo ? (x0 + p0) : (p0 - x0); x1 = lo ? (x1 + p1) : (p1 - x1); }
    { float4 p0 = simd_shuffle_xor(x0, 8u);  float4 p1 = simd_shuffle_xor(x1, 8u);
      bool lo = (lane & 8u)  == 0u; x0 = lo ? (x0 + p0) : (p0 - x0); x1 = lo ? (x1 + p1) : (p1 - x1); }
    { float4 p0 = simd_shuffle_xor(x0, 16u); float4 p1 = simd_shuffle_xor(x1, 16u);
      bool lo = (lane & 16u) == 0u; x0 = lo ? (x0 + p0) : (p0 - x0); x1 = lo ? (x1 + p1) : (p1 - x1); }
    x0 *= 0.0625f;
    x1 *= 0.0625f;
}

// 4-lane sub-group reductions (each 4 consecutive lanes = one 32-element block at 8 elems/lane)
inline float sub4_max(float v) {
    v = max(v, simd_shuffle_xor(v, 1u));
    return max(v, simd_shuffle_xor(v, 2u));
}
inline float sub4_min(float v) {
    v = min(v, simd_shuffle_xor(v, 1u));
    return min(v, simd_shuffle_xor(v, 2u));
}
inline float sub4_sum(float v) {
    v += simd_shuffle_xor(v, 1u);
    return v + simd_shuffle_xor(v, 2u);
}

// ----------------------------------------------------------------------------
// 1. Embedding Lookup -> Broadcast into 3 Wide Residual Streams
// ----------------------------------------------------------------------------
kernel void embed_init_wide(
    device const int*    tok_ids [[buffer(0)]],
    device const bfloat* embed   [[buffer(1)]],
    device bfloat*       streams [[buffer(2)]], // [M, num_streams, D]
    constant WideParams& P       [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg  [[threadgroup_position_in_grid]]
) {
    const uint m = tg;
    if (m >= P.M) return;
    const uint D = P.D;
    const uint ns = P.num_streams;
    const int id = tok_ids[m];
    device const bfloat* src = embed + ulong(id) * D;
    device bfloat* dst = streams + ulong(m) * ns * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        bfloat4 v = *reinterpret_cast<device const bfloat4*>(src + d);
        for (uint s = 0u; s < ns; ++s) {
            *reinterpret_cast<device bfloat4*>(dst + ulong(s) * D + d) = v;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Fused Wide Residual Write + Dual Read + RMSNorm (+ optional H32 rotation)
//    1 TG of 256 threads (8 SGs) per token row m.
//    Every thread processes 4 contiguous channels per stride (1024 channels/iter),
//    so fwht32_lane4 works directly in registers with ZERO smem barriers!
// ----------------------------------------------------------------------------
kernel void wide_write_read_norm(
    device bfloat*       streams     [[buffer(0)]], // [M, 3, D] (updated in-place if do_write)
    device const bfloat* update1     [[buffer(1)]], // [M, D]
    device const bfloat* update2     [[buffer(2)]], // [M, D] (extra_update, e.g. shared_out)
    device const bfloat* write_logit [[buffer(3)]], // [3]
    device const bfloat* ret_logit   [[buffer(4)]], // [3]
    device const bfloat* read_logit1 [[buffer(5)]], // [3]
    device const bfloat* norm_w1     [[buffer(6)]], // [D]
    device bfloat*       out1        [[buffer(7)]], // [M, D]
    device bfloat*       out1_h      [[buffer(8)]], // [M, D] (if h32_out1)
    device const bfloat* read_logit2 [[buffer(9)]], // [3]
    device const bfloat* norm_w2     [[buffer(10)]],// [D]
    device bfloat*       out2        [[buffer(11)]],// [M, D]
    device bfloat*       out2_h      [[buffer(12)]],// [M, D] (if h32_out2)
    constant WideParams& P           [[buffer(13)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    const bool do_write  = (P.flags & 1u) != 0u;
    const bool has_extra = (P.flags & 2u) != 0u;
    const bool do_read1  = (P.flags & 4u) != 0u;
    const bool do_read2  = (P.flags & 8u) != 0u;
    const bool h32_1     = (P.flags & 16u) != 0u;
    const bool h32_2     = (P.flags & 32u) != 0u;

    float wf[3], rf[3], f1[3], f2[3];
    if (do_write) {
        for (uint s = 0u; s < 3u; ++s) {
            wf[s] = float(bfloat(2.0f * fast_sigmoid(float(write_logit[s]))));
            rf[s] = float(bfloat(1.0f - P.max_forget * fast_sigmoid(-float(ret_logit[s]))));
        }
    }
    if (do_read1) {
        for (uint s = 0u; s < 3u; ++s) f1[s] = float(bfloat(fast_sigmoid(float(read_logit1[s]))));
    }
    if (do_read2) {
        for (uint s = 0u; s < 3u; ++s) f2[s] = float(bfloat(fast_sigmoid(float(read_logit2[s]))));
    }

    device bfloat* s0p = streams + ulong(m) * 3u * D;
    device bfloat* s1p = s0p + D;
    device bfloat* s2p = s1p + D;
    device const bfloat* u1p = update1 + ulong(m) * D;
    device const bfloat* u2p = update2 + ulong(m) * D;

    float ss1 = 0.0f, ss2 = 0.0f;
    // Pass 1: optional in-place stream update + accumulate RMS sums
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(s0p + d));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(s1p + d));
        float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(s2p + d));
        if (do_write) {
            float4 u = float4(*reinterpret_cast<device const bfloat4*>(u1p + d));
            if (has_extra) {
                u += float4(*reinterpret_cast<device const bfloat4*>(u2p + d));
            }
            x0 = float4(bfloat4(x0 * rf[0] + u * wf[0]));
            x1 = float4(bfloat4(x1 * rf[1] + u * wf[1]));
            x2 = float4(bfloat4(x2 * rf[2] + u * wf[2]));
            *reinterpret_cast<device bfloat4*>(s0p + d) = bfloat4(x0);
            *reinterpret_cast<device bfloat4*>(s1p + d) = bfloat4(x1);
            *reinterpret_cast<device bfloat4*>(s2p + d) = bfloat4(x2);
        }
        if (do_read1) {
            float4 mix1 = float4(bfloat4(x0 * f1[0] + x1 * f1[1] + x2 * f1[2]));
            ss1 += dot(mix1, mix1);
        }
        if (do_read2) {
            float4 mix2 = float4(bfloat4(x0 * f2[0] + x1 * f2[1] + x2 * f2[2]));
            ss2 += dot(mix2, mix2);
        }
    }

    if (!do_read1 && !do_read2) return;

    threadgroup float sm_ss1[8];
    threadgroup float sm_ss2[8];
    ss1 = simd_sum(ss1);
    ss2 = simd_sum(ss2);
    if (lane == 0u) { sm_ss1[sg] = ss1; sm_ss2[sg] = ss2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (lane < 8u) ? sm_ss1[lane] : 0.0f;
    float tot2 = (lane < 8u) ? sm_ss2[lane] : 0.0f;
    float inv1 = rsqrt(simd_sum(tot1) / float(D) + P.eps1);
    float inv2 = rsqrt(simd_sum(tot2) / float(D) + P.eps2);

    device bfloat* o1p  = out1   + ulong(m) * D;
    device bfloat* o1hp = out1_h + ulong(m) * D;
    device bfloat* o2p  = out2   + ulong(m) * D;
    device bfloat* o2hp = out2_h + ulong(m) * D;

    // Pass 2: normalize and write (streams are hot in L1 cache!)
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x0 = float4(*reinterpret_cast<device const bfloat4*>(s0p + d));
        float4 x1 = float4(*reinterpret_cast<device const bfloat4*>(s1p + d));
        float4 x2 = float4(*reinterpret_cast<device const bfloat4*>(s2p + d));
        if (do_read1) {
            float4 mix1 = float4(bfloat4(x0 * f1[0] + x1 * f1[1] + x2 * f1[2]));
            float4 w1 = float4(*reinterpret_cast<device const bfloat4*>(norm_w1 + d));
            bfloat4 y1 = bfloat4(mix1 * inv1 * w1);
            *reinterpret_cast<device bfloat4*>(o1p + d) = y1;
            if (h32_1) {
                float4 h = fwht32_lane4(float4(y1), lane);
                *reinterpret_cast<device bfloat4*>(o1hp + d) = bfloat4(h);
            }
        }
        if (do_read2) {
            float4 mix2 = float4(bfloat4(x0 * f2[0] + x1 * f2[1] + x2 * f2[2]));
            float4 w2 = float4(*reinterpret_cast<device const bfloat4*>(norm_w2 + d));
            bfloat4 y2 = bfloat4(mix2 * inv2 * w2);
            *reinterpret_cast<device bfloat4*>(o2p + d) = y2;
            if (h32_2) {
                float4 h = fwht32_lane4(float4(y2), lane);
                *reinterpret_cast<device bfloat4*>(o2hp + d) = bfloat4(h);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Standard RMSNorm, Residual+RMSNorm, LayerNorm, Clamped ReLU^2, MTP Concat
// ----------------------------------------------------------------------------
kernel void rmsnorm_bf16(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat*       Y     [[buffer(2)]],
    device bfloat*       Y_h   [[buffer(3)]],
    constant NormParams& P     [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    device const bfloat* xp = X + ulong(m) * D;
    float ss = 0.0f;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        ss += dot(x, x);
    }
    threadgroup float sm[8];
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? sm[lane] : 0.0f;
    float inv = rsqrt(simd_sum(tot) / float(D) + P.eps);

    device bfloat* yp  = Y   + ulong(m) * D;
    device bfloat* yhp = Y_h + ulong(m) * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        float4 w = float4(*reinterpret_cast<device const bfloat4*>(W + d));
        bfloat4 y = bfloat4(x * inv * w);
        *reinterpret_cast<device bfloat4*>(yp + d) = y;
        if (P.h32_out) {
            *reinterpret_cast<device bfloat4*>(yhp + d) = bfloat4(fwht32_lane4(float4(y), lane));
        }
    }
}

// MTP residual add + RMSNorm: res += delta; Y = rmsnorm(res) * W
kernel void rmsnorm_add_bf16(
    device bfloat*       res   [[buffer(0)]],
    device const bfloat* delta [[buffer(1)]],
    device const bfloat* extra [[buffer(2)]], // optional extra (if flags=2), else unused
    device const bfloat* W     [[buffer(3)]],
    device bfloat*       Y     [[buffer(4)]],
    device bfloat*       Y_h   [[buffer(5)]],
    constant NormParams& P     [[buffer(6)]], // h32_out bit0: write Y_h, bit1: add extra
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    const bool add_extra = (P.h32_out & 2u) != 0u;
    const bool do_h32    = (P.h32_out & 1u) != 0u;
    device bfloat* rp = res + ulong(m) * D;
    device const bfloat* dp = delta + ulong(m) * D;
    device const bfloat* ep = extra + ulong(m) * D;

    float ss = 0.0f;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 r = float4(*reinterpret_cast<device const bfloat4*>(rp + d));
        float4 dl = float4(*reinterpret_cast<device const bfloat4*>(dp + d));
        if (add_extra) dl += float4(*reinterpret_cast<device const bfloat4*>(ep + d));
        bfloat4 nr = bfloat4(r + dl);
        *reinterpret_cast<device bfloat4*>(rp + d) = nr;
        float4 nf = float4(nr);
        ss += dot(nf, nf);
    }
    threadgroup float sm[8];
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? sm[lane] : 0.0f;
    float inv = rsqrt(simd_sum(tot) / float(D) + P.eps);

    device bfloat* yp  = Y   + ulong(m) * D;
    device bfloat* yhp = Y_h + ulong(m) * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 nf = float4(*reinterpret_cast<device const bfloat4*>(rp + d));
        float4 w  = float4(*reinterpret_cast<device const bfloat4*>(W + d));
        bfloat4 y = bfloat4(nf * inv * w);
        *reinterpret_cast<device bfloat4*>(yp + d) = y;
        if (do_h32) {
            *reinterpret_cast<device bfloat4*>(yhp + d) = bfloat4(fwht32_lane4(float4(y), lane));
        }
    }
}

// Standard LayerNorm with weight + bias (used by DSA indexer q_input_norm!)
kernel void layernorm_bf16(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* B   [[buffer(2)]],
    device bfloat*       Y   [[buffer(3)]],
    device bfloat*       Y_h [[buffer(4)]],
    constant NormParams& P   [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    device const bfloat* xp = X + ulong(m) * D;
    float sum = 0.0f;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        sum += x.x + x.y + x.z + x.w;
    }
    threadgroup float sm[8];
    sum = simd_sum(sum);
    if (lane == 0u) sm[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(D);

    float var = 0.0f;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x = float4(*reinterpret_cast<device const bfloat4*>(xp + d)) - mean;
        var += dot(x, x);
    }
    var = simd_sum(var);
    if (lane == 0u) sm[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = rsqrt(simd_sum((lane < 8u) ? sm[lane] : 0.0f) / float(D) + P.eps);

    device bfloat* yp  = Y   + ulong(m) * D;
    device bfloat* yhp = Y_h + ulong(m) * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        float4 w = float4(*reinterpret_cast<device const bfloat4*>(W + d));
        float4 b = float4(*reinterpret_cast<device const bfloat4*>(B + d));
        bfloat4 y = bfloat4((x - mean) * rstd * w + b);
        *reinterpret_cast<device bfloat4*>(yp + d) = y;
        if (P.h32_out) {
            *reinterpret_cast<device bfloat4*>(yhp + d) = bfloat4(fwht32_lane4(float4(y), lane));
        }
    }
}

// Standalone clamped ReLU^2 + optional H32 rotation (for dense FFN & shared expert w1->w2!)
kernel void clamped_relu2_bf16(
    device bfloat*             X   [[buffer(0)]],
    device bfloat*             X_h [[buffer(1)]],
    constant ClampRelu2Params& P   [[buffer(2)]], // pad bit0: h32_out
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg   [[threadgroup_position_in_grid]]
) {
    uint base = (tg * 128u + tid) * 4u;
    if (base >= P.numel) return;
    float4 x = float4(*reinterpret_cast<device const bfloat4*>(X + base));
    float4 y = float4(
        clamped_relu2_f(x.x, P.clamp_scale, P.inv_clamp_scale),
        clamped_relu2_f(x.y, P.clamp_scale, P.inv_clamp_scale),
        clamped_relu2_f(x.z, P.clamp_scale, P.inv_clamp_scale),
        clamped_relu2_f(x.w, P.clamp_scale, P.inv_clamp_scale)
    );
    bfloat4 yb = bfloat4(y);
    *reinterpret_cast<device bfloat4*>(X + base) = yb;
    if (P.pad & 1u) {
        *reinterpret_cast<device bfloat4*>(X_h + base) = bfloat4(fwht32_lane4(float4(yb), lane));
    }
}

// MTP input prep: concat [RMSNorm(embed[tok], norm_e), RMSNorm(hidden, norm_h)] -> [M, 2*D]
kernel void mtp_concat_norm(
    device const int*    tok_ids [[buffer(0)]],
    device const bfloat* embed   [[buffer(1)]],
    device const bfloat* hidden  [[buffer(2)]], // [M, D]
    device const bfloat* norm_e  [[buffer(3)]], // [D]
    device const bfloat* norm_h  [[buffer(4)]], // [D]
    device bfloat*       out_cat [[buffer(5)]], // [M, 2*D]
    device bfloat*       out_h32 [[buffer(6)]], // [M, 2*D] if h32_out
    constant NormParams& P       [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    device const bfloat* ep = embed  + ulong(tok_ids[m]) * D;
    device const bfloat* hp = hidden + ulong(m) * D;
    float sse = 0.0f, ssh = 0.0f;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 e = float4(*reinterpret_cast<device const bfloat4*>(ep + d));
        float4 h = float4(*reinterpret_cast<device const bfloat4*>(hp + d));
        sse += dot(e, e);
        ssh += dot(h, h);
    }
    threadgroup float sme[8], smh[8];
    sse = simd_sum(sse); ssh = simd_sum(ssh);
    if (lane == 0u) { sme[sg] = sse; smh[sg] = ssh; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inve = rsqrt(simd_sum((lane < 8u) ? sme[lane] : 0.0f) / float(D) + P.eps);
    float invh = rsqrt(simd_sum((lane < 8u) ? smh[lane] : 0.0f) / float(D) + P.eps);

    device bfloat* o1  = out_cat + ulong(m) * 2u * D;
    device bfloat* o2  = o1 + D;
    device bfloat* o1h = out_h32 + ulong(m) * 2u * D;
    device bfloat* o2h = o1h + D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 e  = float4(*reinterpret_cast<device const bfloat4*>(ep + d));
        float4 we = float4(*reinterpret_cast<device const bfloat4*>(norm_e + d));
        bfloat4 ye = bfloat4(e * inve * we);
        *reinterpret_cast<device bfloat4*>(o1 + d) = ye;

        float4 h  = float4(*reinterpret_cast<device const bfloat4*>(hp + d));
        float4 wh = float4(*reinterpret_cast<device const bfloat4*>(norm_h + d));
        bfloat4 yh = bfloat4(h * invh * wh);
        *reinterpret_cast<device bfloat4*>(o2 + d) = yh;

        if (P.h32_out) {
            *reinterpret_cast<device bfloat4*>(o1h + d) = bfloat4(fwht32_lane4(float4(ye), lane));
            *reinterpret_cast<device bfloat4*>(o2h + d) = bfloat4(fwht32_lane4(float4(yh), lane));
        }
    }
}

// Standalone H32 transform (e.g. for routed_expert_down_proj / up_proj inputs when needed)
kernel void hadamard32_bf16(
    device const bfloat* X   [[buffer(0)]],
    device bfloat*       Y   [[buffer(1)]],
    constant NormParams& P   [[buffer(2)]], // M, D
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    device const bfloat* xp = X + ulong(m) * D;
    device bfloat* yp = Y + ulong(m) * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        *reinterpret_cast<device bfloat4*>(yp + d) = bfloat4(fwht32_lane4(x, lane));
    }
}

// Direct BF16 -> FWHT32 -> FP16 (half) writer for zero-conversion half4 QH2/QH3 MoE kernels!
kernel void hadamard32_bf16_to_f16(
    device const bfloat* X   [[buffer(0)]],
    device half*         Y   [[buffer(1)]],
    constant NormParams& P   [[buffer(2)]], // M, D
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    const uint D = P.D;
    device const bfloat* xp = X + ulong(m) * D;
    device half* yp = Y + ulong(m) * D;
    for (uint d = tid * 4u; d < D; d += 1024u) {
        float4 x = float4(*reinterpret_cast<device const bfloat4*>(xp + d));
        *reinterpret_cast<device half4*>(yp + d) = half4(fwht32_lane4(x, lane));
    }
}

// 1-thread helper: append current position to idx_topk[slot] for MTP indexer reuse!
kernel void append_idx_topk_pos(
    device int*     idx_topk [[buffer(0)]],
    constant uint2& P        [[buffer(1)]], // x = slot, y = pos
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid == 0u) idx_topk[P.x] = int(P.y);
}

// Gather BF16 rows by ID (for truncated draft vocab shortlist!)
kernel void gather_bf16_rows(
    device const bfloat* src [[buffer(0)]],
    device const int*    ids [[buffer(1)]],
    device bfloat*       dst [[buffer(2)]],
    constant GatherParams& P [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= P.V_short) return;
    const uint K = P.K;
    device const bfloat* sp = src + ulong(ids[row]) * K;
    device bfloat* dp = dst + ulong(row) * K;
    for (uint k = tid * 8u; k < K; k += 1024u) {
        *reinterpret_cast<device uint4*>(dp + k) = *reinterpret_cast<device const uint4*>(sp + k);
    }
}

// Multi-token argmax reduction across TG partials (1 TG of 256T per slot m)
kernel void reduce_tg_argmax_multi(
    device const float* tg_vals [[buffer(0)]],
    device const int*   tg_idxs [[buffer(1)]],
    device int*         out_id  [[buffer(2)]],
    device float*       out_val [[buffer(3)]],
    constant uint2&     P       [[buffer(4)]], // x = n_tgs, y = M
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.y) return;
    const uint n = P.x;
    device const float* vp = tg_vals + ulong(m) * n;
    device const int*   ip = tg_idxs + ulong(m) * n;
    float best_v = -1e30f;
    int   best_i = 0;
    for (uint i = tid; i < n; i += 256u) {
        float v = vp[i];
        int   idx = ip[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -1e30f;
        best_i = (lane < 8u) ? si[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int   oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) {
            out_id[m] = best_i;
            out_val[m] = best_v;
        }
    }
}

// Direct argmax over logits[M, V] (1 TG of 256T per slot m)
kernel void logits_argmax(
    device const float* logits [[buffer(0)]],
    device int*         out_id [[buffer(1)]],
    device float*       out_val[[buffer(2)]],
    constant uint2&     P      [[buffer(3)]], // x = V, y = M
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.y) return;
    const uint V = P.x;
    device const float* lp = logits + ulong(m) * V;
    float best_v = -1e30f;
    int   best_i = 0;
    for (uint i = tid; i < V; i += 256u) {
        float v = lp[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(best_v, off);
        int   oi = simd_shuffle_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lane == 0u) { sv[sg] = best_v; si[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < 8u) ? sv[lane] : -1e30f;
        best_i = (lane < 8u) ? si[lane] : 0;
        for (uint off = 4u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int   oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { out_id[m] = best_i; out_val[m] = best_v; }
    }
}


// Copy a single BF16 row src[slot, D] -> dst[0, D] inside a compute encoder (zero Blit switch!)
kernel void copy_bf16_row(
    device const bfloat* src [[buffer(0)]],
    device bfloat*       dst [[buffer(1)]],
    constant uint2&      P   [[buffer(2)]], // x = D, y = slot
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint D = P.x;
    device const bfloat* sp = src + ulong(P.y) * D;
    for (uint d = tid * 8u; d < D; d += 2048u) {
        *reinterpret_cast<device uint4*>(dst + d) = *reinterpret_cast<device const uint4*>(sp + d);
    }
}

// Single-step GPU-chained argmax + exact online-softmax top-1 confidence + shortlist ID remap!
// Writes mapped token directly into next_tok[0] so step s+1 runs in the SAME command buffer!
kernel void reduce_tg_argmax_conf(
    device const float* tg_vals       [[buffer(0)]],
    device const int*   tg_idxs       [[buffer(1)]],
    device const float* tg_lse        [[buffer(2)]],
    device const int*   shortlist_ids [[buffer(3)]],
    device int*         out_draft_ids [[buffer(4)]],
    device float*       out_draft_conf[[buffer(5)]],
    device int*         next_tok_buf  [[buffer(6)]],
    device uint*        mtp_state     [[buffer(7)]], // [0..2]=ind_head, [3]=active, [4]=cum_conf_bits, [5]=tau_bits
    constant uint4&     P             [[buffer(8)]], // x = n_tgs, y = use_shortlist, z = step_idx
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    if (P.z > 0u && mtp_state[3] == 0u) {
        if (tid == 0u) {
            out_draft_ids[P.z]  = out_draft_ids[P.z - 1u];
            out_draft_conf[P.z] = 0.0f;
        }
        return;
    }
    const uint n = P.x;
    float bv = -1e30f, bv2 = -1e30f;
    int   bi = 0,      bi2 = 0;
    float bl = 0.0f;

    for (uint i = tid; i < n; i += 256u) {
        float v  = tg_vals[i];
        int   ix = tg_idxs[i];
        float lv = tg_lse[i];
        if (v > bv || (v == bv && ix < bi)) {
            if (bv > bv2) { bv2 = bv; bi2 = bi; }
            bl = (v > bv) ? (bl * exp(bv - v) + lv) : (bl + lv);
            bv = v;
            bi = ix;
        } else {
            if (v > bv2 || (v == bv2 && ix < bi2)) { bv2 = v; bi2 = ix; }
            if (v > -1e29f) bl += lv * exp(v - bv);
        }
    }

    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov  = simd_shuffle_down(bv,  off);
        int   oi  = simd_shuffle_down(bi,  off);
        float ov2 = simd_shuffle_down(bv2, off);
        int   oi2 = simd_shuffle_down(bi2, off);
        float ol  = simd_shuffle_down(bl,  off);
        if (ov > bv || (ov == bv && oi < bi)) {
            float old_bv = bv; int old_bi = bi;
            bl = (ov > bv) ? (bl * exp(bv - ov) + ol) : (bl + ol);
            bv = ov; bi = oi;
            if (old_bv > ov2 || (old_bv == ov2 && old_bi < oi2)) { bv2 = old_bv; bi2 = old_bi; }
            else { bv2 = ov2; bi2 = oi2; }
        } else {
            if (ov > bv2 || (ov == bv2 && oi < bi2)) { bv2 = ov; bi2 = oi; }
            if (ov > -1e29f) bl += ol * exp(ov - bv);
        }
    }

    threadgroup float sv[8], sv2[8], sl[8];
    threadgroup int   si[8], si2[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; sv2[sg] = bv2; si2[sg] = bi2; sl[sg] = bl; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = sv[0], fv2 = sv2[0], fl = sl[0];
        int   fi = si[0], fi2 = si2[0];
        for (uint j = 1u; j < 8u; ++j) {
            float ov = sv[j], ov2 = sv2[j], ol = sl[j];
            int   oi = si[j], oi2 = si2[j];
            if (ov > fv || (ov == fv && oi < fi)) {
                float old_fv = fv; int old_fi = fi;
                fl = (ov > fv) ? (fl * exp(fv - ov) + ol) : (fl + ol);
                fv = ov; fi = oi;
                if (old_fv > ov2 || (old_fv == ov2 && old_fi < oi2)) { fv2 = old_fv; fi2 = old_fi; }
                else { fv2 = ov2; fi2 = oi2; }
            } else {
                if (ov > fv2 || (ov == fv2 && oi < fi2)) { fv2 = ov; fi2 = oi; }
                if (ov > -1e29f) fl += ol * exp(ov - fv);
            }
        }
        int mapped = (P.y != 0u) ? shortlist_ids[fi] : fi;
        float conf = 1.0f / max(fl, 1.0f);
        out_draft_ids[P.z]  = mapped;
        out_draft_conf[P.z] = conf;
        if (P.z == 0u) {
            int mapped2 = (fv2 > -1e29f) ? ((P.y != 0u) ? shortlist_ids[fi2] : fi2) : -1;
            out_draft_ids[12]  = mapped2;
            out_draft_conf[12] = (fv2 > -1e29f) ? (fv - fv2) : 100.0f;
        }
        next_tok_buf[0]     = mapped;
        float prev_cum = (P.z == 0u) ? 1.0f : as_type<float>(mtp_state[4]);
        float cum = prev_cum * conf;
        mtp_state[4] = as_type<uint>(cum);
        float tau = as_type<float>(mtp_state[5]);
        if (P.z >= 1u && tau > 0.0f && cum < tau) {
            mtp_state[3] = 0u;
            mtp_state[0] = 0u; mtp_state[1] = 0u; mtp_state[2] = 0u;
        } else {
            mtp_state[3] = 1u;
            mtp_state[0] = P.x; mtp_state[1] = 1u; mtp_state[2] = 1u;
        }
    }
}

// ============================================================================
// Coupled Hashed Gumbel-Max + min_p Exact GPU Sampler (Daliri et al. 2408.07978)
// Uses pure stateless hash(seed, global_pos, global_vocab_id) so target verify
// and chained MTP drafts share identical Gumbel noise -> maximal coupling,
// 100% exact marginal multinomial distribution, zero CPU 262K-float scans!
// ============================================================================
inline uint lowbias32(uint x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

inline float gumbel_noise_from_hash(uint row_seed, uint gid) {
    uint h = lowbias32(row_seed ^ gid);
    float u = clamp(float(h >> 8) * (1.0f / 16777216.0f), 1e-7f, 1.0f - 1e-7f);
    return -log(-log(u));
}

struct GumbelParams {
    uint  V;          // vocab length (262144 or shortlist_len)
    uint  M;          // number of rows (1..12) or step index for MTP
    float inv_T;      // 1.0 / temperature
    float minp_delta; // temperature * log(min_p), or -1e29f if min_p <= 0
    uint  seed_lo;
    uint  seed_hi;
    uint  base_pos;   // global output position of row 0 / step 0
    uint  use_sl;     // 1 if mapping through shortlist_ids
};

// Target verify / decode exact GPU Gumbel-Max + min_p sampler (M TGs x 256 threads)
kernel void logits_sample_gumbel_minp(
    device const float*    logits [[buffer(0)]],
    device int*            out_id [[buffer(1)]],
    constant GumbelParams& P      [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint m    [[threadgroup_position_in_grid]]
) {
    if (m >= P.M) return;
    device const float* row = logits + ulong(m) * P.V;
    const uint V = P.V;

    // Pass 1: find max_l for exact min_p cutoff
    float ml = -1e30f;
    for (uint i = tid; i < V; i += 256u) {
        ml = max(ml, row[i]);
    }
    ml = simd_max(ml);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ml;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm[lane] : -1e30f;
        v = simd_max(v);
        if (lane == 0u) sm[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_l = sm[0];
    float cutoff = max_l + P.minp_delta;

    // Pass 2: coupled Gumbel-Max over min_p-filtered candidates
    uint g = P.base_pos + m;
    uint rseed = lowbias32(P.seed_lo ^ (g * 0x9E3779B9u) ^ P.seed_hi);
    float bv = -1e30f;
    int   bi = 0;
    for (uint i = tid; i < V; i += 256u) {
        float l = row[i];
        if (l >= cutoff) {
            float sc = l * P.inv_T + gumbel_noise_from_hash(rseed, i);
            if (sc > bv || (sc == bv && int(i) < bi)) { bv = sc; bi = int(i); }
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int   oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0]; int fi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            if (sv[j] > fv || (sv[j] == fv && si[j] < fi)) { fv = sv[j]; fi = si[j]; }
        }
        out_id[m] = fi;
    }
}

// Single-CB GPU-chained MTP coupled Gumbel-Max + min_p sampler + confidence + early-stop
kernel void mtp_sample_gumbel_minp(
    device const float*    logits         [[buffer(0)]],
    device const int*      shortlist_ids  [[buffer(1)]],
    device int*            out_draft_ids  [[buffer(2)]],
    device float*          out_draft_conf [[buffer(3)]],
    device int*            next_tok_buf   [[buffer(4)]],
    device uint*           mtp_state      [[buffer(5)]],
    constant GumbelParams& P              [[buffer(6)]], // M = step_idx
    uint tid  [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]]
) {
    const uint step = P.M;
    if (step > 0u && mtp_state[3] == 0u) {
        if (tid == 0u) {
            out_draft_ids[step]  = out_draft_ids[step - 1u];
            out_draft_conf[step] = 0.0f;
        }
        return;
    }
    const uint V = P.V;
    float ml = -1e30f;
    for (uint i = tid; i < V; i += 256u) ml = max(ml, logits[i]);
    ml = simd_max(ml);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg] = ml;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sm[lane] : -1e30f;
        v = simd_max(v);
        if (lane == 0u) sm[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_l = sm[0];
    float cutoff = max_l + P.minp_delta;

    uint g = P.base_pos + step;
    uint rseed = lowbias32(P.seed_lo ^ (g * 0x9E3779B9u) ^ P.seed_hi);
    float bv = -1e30f;
    float bl = -1e30f;
    int   bi = 0;
    float sum_e = 0.0f;
    for (uint i = tid; i < V; i += 256u) {
        float l = logits[i];
        if (l >= cutoff) {
            int gid = (P.use_sl != 0u) ? shortlist_ids[i] : int(i);
            sum_e += exp((l - max_l) * P.inv_T);
            float sc = l * P.inv_T + gumbel_noise_from_hash(rseed, uint(gid));
            if (sc > bv || (sc == bv && gid < bi)) { bv = sc; bi = gid; bl = l; }
        }
    }
    sum_e = simd_sum(sum_e);
    for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        float ol = simd_shuffle_down(bl, off);
        int   oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bl = ol; }
    }
    threadgroup float sv[8], sbl[8], sse[8];
    threadgroup int   si[8];
    if (lane == 0u) { sv[sg] = bv; sbl[sg] = bl; si[sg] = bi; sse[sg] = sum_e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0], fl = sbl[0], fse = sse[0];
        int   fi = si[0];
        for (uint j = 1u; j < 8u; ++j) {
            fse += sse[j];
            if (sv[j] > fv || (sv[j] == fv && si[j] < fi)) { fv = sv[j]; fi = si[j]; fl = sbl[j]; }
        }
        float conf = clamp(exp((fl - max_l) * P.inv_T) / max(fse, 1e-12f), 0.0f, 1.0f);
        out_draft_ids[step]  = fi;
        out_draft_conf[step] = conf;
        next_tok_buf[0]      = fi;
        float prev_cum = (step == 0u) ? 1.0f : as_type<float>(mtp_state[4]);
        float cum = prev_cum * conf;
        mtp_state[4] = as_type<uint>(cum);
        float tau = as_type<float>(mtp_state[5]);
        uint head_tgs = (V + 15u) / 16u;
        if (step >= 1u && tau > 0.0f && cum < tau) {
            mtp_state[3] = 0u;
            mtp_state[0] = 0u; mtp_state[1] = 0u; mtp_state[2] = 0u;
        } else {
            mtp_state[3] = 1u;
            mtp_state[0] = head_tgs; mtp_state[1] = 1u; mtp_state[2] = 1u;
        }
    }
}
