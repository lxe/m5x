#include "../include/m5x_metal.h"
#include "arm64_hot.h"
#include "metal_ctx.hpp"
#include "safetensors.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace m5x {

// Parameter structs matching 00_common.metal byte-for-byte
struct GemmParams       { uint32_t M, N, K, pad; };
struct WideParams       { uint32_t M, D, num_streams, flags; float eps1, eps2, max_forget; uint32_t pad; };
struct NormParams       { uint32_t M, D; float eps; uint32_t h32_out; };
struct ClampRelu2Params { uint32_t numel; float clamp_scale, inv_clamp_scale; uint32_t pad; };
struct GdpConvParams    { uint32_t M, C, conv_k, is_spec_verify; };
struct GdpDecayParams   { uint32_t M, H, num_hh, has_lb; float lb; uint32_t pad; };
struct GdpRecurParams   { uint32_t M, H, K_dim, V_dim, num_hh, q_dim, k_dim, v_dim, is_spec_verify; float q_scale; uint32_t pad0, pad1; };
struct GdpCommitParams  { uint32_t n_layers, n_keep, H, K_dim, V_dim, num_hh, C_conv, conv_k, max_spec_M, pad0, pad1, pad2; };
struct GdpONormParams   { uint32_t M, H, V_dim; float eps; uint32_t h32_out, pad; };
struct DsaKvParams      { uint32_t M, q_dim, kv_dim, start_pos; };
struct DsaIdxParams     { uint32_t M, H, D, seq_len, start_pos, topk; float weight_scale; uint32_t is_prefill; };
struct DsaAttnParams    { uint32_t M, H, D, seq_len, start_pos, topk, use_sparse, n_splits; float scale; uint32_t h32_out, pad0, kv_mode; };
struct MoeGateParams    { uint32_t M, E, K, topk; float route_scale, swift_thresh; uint32_t bias_on_logits, safe_draft_k; };
struct GdpFusedParams   { uint32_t M, H, num_hh, q_dim, k_dim, v_dim, C_conv, row_stride; float q_scale, lb, norm_eps; uint32_t has_lb, is_spec_verify, h32_out, pad0, pad1; };
struct MoeParams        { uint32_t M, N, K, topk, num_pairs; float clamp_scale, inv_clamp_scale; uint32_t pad; };
struct MoeReduceParams  { uint32_t M, D, topk; float eps; uint32_t h32_out, pad; };
struct GatherParams     { uint32_t V_short, K; };
struct DedupExp         { uint32_t exp_id, count, tok_ids[12]; float weights[12]; uint32_t pair_ids[12]; };
struct MoeTile          { uint32_t exp_id, start_pair, count, m_off; };

struct GumbelParams {
    uint32_t V, M;
    float    inv_T, minp_delta;
    uint32_t seed_lo, seed_hi, base_pos, use_sl;
};
struct DenseWeight {
    uint32_t N = 0, K = 0;
    uint32_t mode = 0; // 0=BF16, 1=Q8_0 (or Q80P if w_lo4!=nil), 2=QH4
    id<MTLBuffer> w = nil;
    id<MTLBuffer> s = nil;
    id<MTLBuffer> w_lo4 = nil;
};

struct MoeLayerWeights {
    uint32_t moe_mode = 0; // 0=MXFP4, 1=QH3, 2=QH25
    id<MTLBuffer> shortcut_read_logit = nil; // [3] (nil on MTP)
    id<MTLBuffer> shortcut_pre_norm = nil;   // [D] (nil if !has_shortcut)
    id<MTLBuffer> gate_w = nil;              // [512, D] BF16
    id<MTLBuffer> router_bias = nil;         // [512] FP32
    DenseWeight   down_proj;                 // [latent, D]
    id<MTLBuffer> routed_norm = nil;         // [latent] BF16
    DenseWeight   up_proj;                   // [D, latent]
    id<MTLBuffer> exp_w1 = nil, exp_s1 = nil;
    id<MTLBuffer> exp_w2 = nil, exp_s2 = nil;
    DenseWeight   shared_w1, shared_w2;
};

struct BlockWeights {
    M5xBlockSpec spec{};
    int gdp_slot = -1;
    int dsa_slot = -1;

    // Wide residual connections & norms
    id<MTLBuffer> attn_read_logit = nil, attn_write_logit = nil, attn_ret_logit = nil;
    id<MTLBuffer> attn_norm = nil;
    id<MTLBuffer> ffn_read_logit = nil, ffn_write_logit = nil, ffn_ret_logit = nil;
    id<MTLBuffer> ffn_norm = nil;

    // GDP mixer
    DenseWeight   gdp_wqkv_gate; // [q_dim + k_dim + v_dim + o_dim, D]
    id<MTLBuffer> gdp_w_decay_beta = nil; // [H + H*3, D] BF16
    id<MTLBuffer> gdp_conv_w = nil;       // [q_dim + k_dim + v_dim, 4] BF16
    id<MTLBuffer> gdp_A_log = nil;        // [H] BF16
    id<MTLBuffer> gdp_dt_bias = nil;      // [H] BF16
    id<MTLBuffer> gdp_o_norm = nil;       // [o_dim] BF16
    DenseWeight   gdp_wo;                 // [D, o_dim]

    // DSA mixer
    DenseWeight   dsa_wqkv;               // [n_heads*256 + 256 + 256, D]
    DenseWeight   dsa_wo;                 // [D, n_heads*256]
    id<MTLBuffer> idx_q_norm_w = nil, idx_q_norm_b = nil;
    DenseWeight   idx_wq_b;               // [idx_heads*128, D]
    id<MTLBuffer> idx_wk_w = nil;         // [128 + idx_heads, D] BF16
    id<MTLBuffer> idx_k_norm_w = nil, idx_k_norm_b = nil;

    // FFN (Dense or MoE)
    DenseWeight     dense_w1, dense_w2;
    MoeLayerWeights moe;
};

struct MtpWeights {
    bool loaded = false;
    bool has_shortcut = false;
    id<MTLBuffer> norm_e = nil, norm_h = nil, norm_out = nil;
    DenseWeight   mtp_linear;             // [D, 2*D]
    id<MTLBuffer> attn_norm = nil, ffn_norm = nil;
    DenseWeight   dsa_wqkv, dsa_wo;
    id<MTLBuffer> idx_q_norm_w = nil, idx_q_norm_b = nil;
    DenseWeight   idx_wq_b;
    id<MTLBuffer> idx_wk_w = nil;
    id<MTLBuffer> idx_k_norm_w = nil, idx_k_norm_b = nil;
    MoeLayerWeights moe;
    // Shortlist LM head for fast MTP drafting
    uint32_t      shortlist_len = 0;
    std::vector<int32_t> shortlist_ids;
    id<MTLBuffer> shortlist_ids_gpu = nil;
    DenseWeight   shortlist_head;
};

struct DsaKVCache {
    id<MTLBuffer> k_cache = nil;     // [max_seq, 256] BF16 or INT8
    id<MTLBuffer> v_cache = nil;     // [max_seq, 256] BF16 or INT8
    id<MTLBuffer> idx_k_cache = nil; // [max_seq, 128] BF16 or INT8
    id<MTLBuffer> k_scale = nil;     // [max_seq] FP16 (when kv_int8)
    id<MTLBuffer> v_scale = nil;     // [max_seq] FP16 (when kv_int8)
    id<MTLBuffer> idx_k_scale = nil; // [max_seq] FP16 (when kv_int8)
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    bool has_mtp_kv = false;
    bool pinned = false;
    std::vector<float>    gdp_S;    // [n_gdp * H * 64 * 128]
    std::vector<uint16_t> gdp_conv; // [n_gdp * 3 * C_conv]
    // Byte-packed DSA & MTP KV slices (2B/elem BF16 or 1B/elem INT8 + FP16 per-token scales)
    std::vector<std::vector<uint8_t>>  dsa_k, dsa_v, dsa_idx_k;
    std::vector<std::vector<uint16_t>> dsa_k_sc, dsa_v_sc, dsa_idx_k_sc;
    std::vector<uint8_t>  mtp_k, mtp_v, mtp_idx_k;
    std::vector<uint16_t> mtp_k_sc, mtp_v_sc, mtp_idx_k_sc;
};

// ----------------------------------------------------------------------------
// Weight Loading Helpers (Transient staging inside @autoreleasepool!)
// ----------------------------------------------------------------------------
static id<MTLBuffer> load_buf_ro(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& name) {
    auto it = repo.tensors.find(name);
    if (it == repo.tensors.end()) {
        std::fprintf(stderr, "[m5x] Missing tensor: %s\n", name.c_str());
        std::abort();
    }
    @autoreleasepool {
        id<MTLBuffer> stg = mtl.alloc_staging(it->second.nbytes);
        if (!repo.read_info(it->second, [stg contents], it->second.nbytes)) {
            std::fprintf(stderr, "[m5x] Failed reading tensor: %s\n", name.c_str());
            std::abort();
        }
        return mtl.upload_private_ro(stg, it->second.nbytes);
    }
}

static id<MTLBuffer> load_stacked_bf16_ro(MetalCtx& mtl, const SafetensorsRepo& repo,
                                          const std::vector<std::string>& names, size_t expected_total_bytes) {
    @autoreleasepool {
        id<MTLBuffer> stg = mtl.alloc_staging(expected_total_bytes);
        uint8_t* dst = (uint8_t*)[stg contents];
        size_t off = 0;
        for (const auto& nm : names) {
            auto it = repo.tensors.find(nm);
            if (it == repo.tensors.end()) {
                std::fprintf(stderr, "[m5x] Missing stacked tensor: %s\n", nm.c_str());
                std::abort();
            }
            if (!repo.read_info(it->second, dst + off, it->second.nbytes)) {
                std::fprintf(stderr, "[m5x] Failed reading stacked tensor: %s\n", nm.c_str());
                std::abort();
            }
            off += it->second.nbytes;
        }
        if (off != expected_total_bytes) {
            std::fprintf(stderr, "[m5x] Stacked size mismatch: got %zu expected %zu\n", off, expected_total_bytes);
            std::abort();
        }
        return mtl.upload_private_ro(stg, expected_total_bytes);
    }
}

static DenseWeight load_dense_stacked(MetalCtx& mtl, const SafetensorsRepo& repo,
                                      const std::vector<std::string>& names,
                                      uint32_t N, uint32_t K, uint32_t mode) {
    DenseWeight dw;
    dw.N = N; dw.K = K; dw.mode = mode;
    const size_t bf16_bytes = size_t(N) * K * 2ULL;

    @autoreleasepool {
        id<MTLBuffer> stg = mtl.alloc_staging(bf16_bytes);
        uint8_t* dst = (uint8_t*)[stg contents];
        size_t off = 0;
        for (const auto& nm : names) {
            auto it = repo.tensors.find(nm);
            if (it == repo.tensors.end()) {
                std::fprintf(stderr, "[m5x] Missing dense tensor: %s\n", nm.c_str());
                std::abort();
            }
            if (!repo.read_info(it->second, dst + off, it->second.nbytes)) {
                std::fprintf(stderr, "[m5x] Failed reading dense tensor: %s\n", nm.c_str());
                std::abort();
            }
            off += it->second.nbytes;
        }
        if (off != bf16_bytes) {
            std::fprintf(stderr, "[m5x] Dense size mismatch (%s...): got %zu expected %zu\n",
                         names[0].c_str(), off, bf16_bytes);
            std::abort();
        }
        if (mode == 0) {
            dw.w = mtl.upload_private_ro(stg, bf16_bytes);
            return dw;
        }
        if (mode == 1) {
            // On-GPU load-time BF16 -> Q8_0 (8.50 bpw)
            dw.w = mtl.alloc_private_ro(size_t(N) * K);
            dw.s = mtl.alloc_private_ro(size_t(N) * (K / 32u) * 2ULL);
            GemmParams QP{1u, N, K, 0u};
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            mtl.set_pso(enc, PSO_quantize_bf16_to_q8);
            mtl.set_buf(enc, stg, 0, 0);
            mtl.set_buf(enc, dw.w, 0, 1);
            mtl.set_buf(enc, dw.s, 0, 2);
            mtl.set_bytes(enc, &QP, sizeof(QP), 3);
            mtl.disp_tg(enc, MTLSizeMake(K / 32u, N, 1), MTLSizeMake(32, 1, 1));
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return dw;
        }
        // mode == 2: On-GPU load-time BF16 -> H32 + Lloyd-Max QH4 (4.50 bpw)
        dw.w = mtl.alloc_private_ro(size_t(N) * (K / 2u));
        dw.s = mtl.alloc_private_ro(size_t(N) * (K / 32u) * 2ULL);
        static float g_q4_unshrink = [](){
            const char* e = std::getenv("M5X_QH4_UNSHRINK");
            if (!e) e = std::getenv("M5X_UNSHRINK");
            return e ? std::strtof(e, nullptr) : 1.0f;
        }();
        uint32_t u_bits = 0u; std::memcpy(&u_bits, &g_q4_unshrink, 4);
        GemmParams QP{u_bits, N, K, 0u};
        id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        mtl.set_pso(enc, PSO_quantize_bf16_to_qh4);
        mtl.set_buf(enc, stg, 0, 0);
        mtl.set_buf(enc, dw.w, 0, 1);
        mtl.set_buf(enc, dw.s, 0, 2);
        mtl.set_bytes(enc, &QP, sizeof(QP), 3);
        mtl.disp_tg(enc, MTLSizeMake(K / 32u, N, 1), MTLSizeMake(32, 1, 1));
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return dw;
    }
}

static DenseWeight load_q80p_head(MetalCtx& mtl, const SafetensorsRepo& repo, const std::string& name, uint32_t N, uint32_t K) {
    DenseWeight dw; dw.N = N; dw.K = K; dw.mode = 1u;
    const size_t raw_bytes = size_t(N) * K * 2ULL;
    @autoreleasepool {
        id<MTLBuffer> stg = mtl.alloc_staging(raw_bytes);
        if (!repo.read_tensor(name, [stg contents], raw_bytes)) {
            std::fprintf(stderr, "[m5x] Failed reading Q80P head tensor %s\n", name.c_str());
            std::abort();
        }
        dw.w     = mtl.alloc_private_ro(size_t(N) * (K / 2u));
        dw.w_lo4 = mtl.alloc_private_ro(size_t(N) * (K / 2u));
        dw.s     = mtl.alloc_private_ro(size_t(N) * (K / 32u) * 2u);
        const uint32_t chunk_r = 32768u;
        for (uint32_t r0 = 0; r0 < N; r0 += chunk_r) {
            uint32_t rc = std::min(chunk_r, N - r0);
            GemmParams QP{1u, rc, K, 0u};
            id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            mtl.set_pso(enc, PSO_quantize_bf16_to_q80p);
            mtl.set_buf(enc, stg,      size_t(r0) * K * 2ULL, 0);
            mtl.set_buf(enc, dw.w,     size_t(r0) * (K / 2u), 1);
            mtl.set_buf(enc, dw.w_lo4, size_t(r0) * (K / 2u), 2);
            mtl.set_buf(enc, dw.s,     size_t(r0) * (K / 32u) * 2u, 3);
            mtl.set_bytes(enc, &QP, sizeof(QP), 4);
            mtl.disp_tg(enc, MTLSizeMake(K / 32u, rc, 1), MTLSizeMake(32, 1, 1));
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
    }
    return dw;
}

static void load_mxfp4_expert_tensor(
    MetalCtx& mtl, const SafetensorsRepo& repo,
    const std::string& prefix, const std::string& suffix,
    uint32_t E, uint32_t N, uint32_t K,
    uint32_t target_mode, // 0=MXFP4, 1=QH3, 2=QH2
    __strong id<MTLBuffer>& out_w, __strong id<MTLBuffer>& out_s
) {
    const size_t w_item = size_t(N) * (K / 2u);
    const size_t s_item = size_t(N) * (K / 32u);
    std::vector<std::string> w_names(E), s_names(E);
    for (uint32_t e = 0; e < E; ++e) {
        w_names[e] = prefix + ".experts." + std::to_string(e) + "." + suffix + ".weight";
        s_names[e] = prefix + ".experts." + std::to_string(e) + "." + suffix + ".weight_scale";
    }
    @autoreleasepool {
        id<MTLBuffer> stg_w = mtl.alloc_staging(size_t(E) * w_item);
        id<MTLBuffer> stg_s = mtl.alloc_staging(size_t(E) * s_item);
        if (!repo.read_stacked_parallel(w_names, [stg_w contents], w_item, 8) ||
            !repo.read_stacked_parallel(s_names, [stg_s contents], s_item, 8)) {
            std::fprintf(stderr, "[m5x] Failed reading stacked MXFP4 experts %s.%s\n", prefix.c_str(), suffix.c_str());
            std::abort();
        }
        if (target_mode == 0) {
            out_w = mtl.upload_private_ro(stg_w, size_t(E) * w_item);
            out_s = mtl.upload_private_ro(stg_s, size_t(E) * s_item);
            return;
        }
        // Quantize on GPU in chunks of 64 experts to keep TG y-grid <= 65535
        const uint32_t Kb = K / 32u;
        if (target_mode == 1) {
            // QH3: [E, N, Kb * 3] uint32 + [E, N, Kb] half
            out_w = mtl.alloc_private_ro(size_t(E) * N * Kb * 3u * sizeof(uint32_t));
            out_s = mtl.alloc_private_ro(size_t(E) * N * Kb * sizeof(uint16_t));
            const uint32_t chunk_e = std::max<uint32_t>(1u, 32768u / N);
            for (uint32_t e0 = 0; e0 < E; e0 += chunk_e) {
                uint32_t ec = std::min(chunk_e, E - e0);
                uint32_t rows = ec * N;
                static float g_q3_gain = [](){ const char* e = std::getenv("M5X_QH3_GAIN"); return e ? std::strtof(e, nullptr) : 1.0f; }();
                static float g_q3_unshrink = [](){
                    const char* e = std::getenv("M5X_QH3_UNSHRINK");
                    if (!e) e = std::getenv("M5X_UNSHRINK");
                    return e ? std::strtof(e, nullptr) : 1.0f;
                }();
                uint32_t g_bits = 0u; std::memcpy(&g_bits, &g_q3_gain, 4);
                uint32_t u_bits = 0u; std::memcpy(&u_bits, &g_q3_unshrink, 4);
                GemmParams QP{u_bits, rows, K, g_bits};
                id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                mtl.set_pso(enc, PSO_quantize_mxfp4_to_qh3);
                mtl.set_buf(enc, stg_w, size_t(e0) * w_item, 0);
                mtl.set_buf(enc, stg_s, size_t(e0) * s_item, 1);
                mtl.set_buf(enc, out_w, size_t(e0) * N * Kb * 3u * 4u, 2);
                mtl.set_buf(enc, out_s, size_t(e0) * N * Kb * 2u, 3);
                mtl.set_bytes(enc, &QP, sizeof(QP), 4);
                mtl.disp_tg(enc, MTLSizeMake(Kb, rows, 1), MTLSizeMake(32, 1, 1));
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        } else {
            // QH2: [E, N, K/4] uchar + [E, N, Kb] half
            out_w = mtl.alloc_private_ro(size_t(E) * N * (K / 4u));
            out_s = mtl.alloc_private_ro(size_t(E) * N * Kb * sizeof(uint16_t));
            const uint32_t chunk_e = std::max<uint32_t>(1u, 32768u / N);
            for (uint32_t e0 = 0; e0 < E; e0 += chunk_e) {
                uint32_t ec = std::min(chunk_e, E - e0);
                uint32_t rows = ec * N;
                static float g_q2_gain = [](){ const char* e = std::getenv("M5X_QH2_GAIN"); return e ? std::strtof(e, nullptr) : 1.0f; }();
                static float g_q2_unshrink = [](){
                    const char* e = std::getenv("M5X_QH2_UNSHRINK");
                    if (!e) e = std::getenv("M5X_UNSHRINK");
                    return e ? std::strtof(e, nullptr) : 0.0f;
                }();
                uint32_t g_bits = 0u; std::memcpy(&g_bits, &g_q2_gain, 4);
                uint32_t u_bits = 0u; std::memcpy(&u_bits, &g_q2_unshrink, 4);
                GemmParams QP{u_bits, rows, K, g_bits};
                id<MTLCommandBuffer> cb = [mtl.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                mtl.set_pso(enc, PSO_quantize_mxfp4_to_qh2);
                mtl.set_buf(enc, stg_w, size_t(e0) * w_item, 0);
                mtl.set_buf(enc, stg_s, size_t(e0) * s_item, 1);
                mtl.set_buf(enc, out_w, size_t(e0) * N * (K / 4u), 2);
                mtl.set_buf(enc, out_s, size_t(e0) * N * Kb * 2u, 3);
                mtl.set_bytes(enc, &QP, sizeof(QP), 4);
                mtl.disp_tg(enc, MTLSizeMake(Kb, rows, 1), MTLSizeMake(32, 1, 1));
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    }
}

} // namespace m5x

// ----------------------------------------------------------------------------
// M5xEngine Main Struct & Implementation
// ----------------------------------------------------------------------------
struct M5xEngine {
    m5x::MetalCtx mtl;
    m5x::SafetensorsRepo repo;

    // Architecture config
    uint32_t D = 0, hidden_dim = 0, V = 0;
    uint32_t n_heads = 0, n_kv_heads = 1, head_dim = 256;
    float    norm_eps = 1e-5f, relu2_clamp = 16.0f;
    uint32_t num_residuals = 3;
    float    wide_max_forget = 0.1f;

    uint32_t gdp_H = 0, gdp_K = 128, gdp_V = 64, gdp_conv_k = 4, gdp_hh = 3;
    uint32_t gdp_q_dim = 0, gdp_k_dim = 0, gdp_v_dim = 0, gdp_o_dim = 0, gdp_conv_dim = 0;
    bool     gdp_has_lb = false;
    float    gdp_lb = -1e9f;

    uint32_t dsa_topk = 2048, dsa_idx_H = 4, dsa_idx_D = 128;
    float    dsa_idx_eps = 1e-6f;

    uint32_t moe_E = 512, moe_topk = 10, moe_H = 4096, moe_latent = 768;
    float    moe_routed_scale = 3.16f;
    bool     moe_bias_on_logits = false;

    uint32_t max_seq = 65536, max_chunk = 2048;
    uint32_t dense_quant = 0, head_quant = 0, moe_quant = 0;
    float    swift_thresh = 0.0f;
    uint32_t kv_mode = 0; // 0=BF16, 1=INT8, 2=H256-K8V5, 3=H256-QH4
    size_t kv_k_row_bytes() const {
        if (kv_mode == 0) return size_t(head_dim) * 2u;
        if (kv_mode == 3) return size_t(head_dim) / 2u; // 128 B
        return size_t(head_dim);                        // 256 B (INT8 / K8V5 K)
    }
    size_t kv_v_row_bytes() const {
        if (kv_mode == 0) return size_t(head_dim) * 2u;
        if (kv_mode == 1) return size_t(head_dim);      // 256 B
        if (kv_mode == 2) return 160u;                  // 128 B nibbles + 32 B 5th bits (Q5_1)
        return size_t(head_dim) / 2u;                   // 128 B (QH4)
    }
    size_t kv_k_sc_elems() const { return kv_mode == 0 ? 0u : (kv_mode == 1 ? 1u : 8u); }
    size_t kv_v_sc_elems() const { return kv_mode == 0 ? 0u : (kv_mode == 1 ? 1u : (kv_mode == 2 ? 16u : 8u)); }
    size_t kv_idx_row_bytes() const { return kv_mode == 0 ? (size_t(dsa_idx_D) * 2u) : size_t(dsa_idx_D); }
    size_t kv_idx_sc_elems() const { return kv_mode == 0 ? 0u : 1u; }
    bool     use_nax_dsa = true;
    bool     use_gdp_mega = true;
    uint32_t safe_draft_k = 0u;
    uint32_t next_tree_b_slot = 0u;
    bool     next_commit_branch_b = false;
    bool     enable_profile = false;
    uint32_t n_gdp_layers = 0, n_dsa_layers = 0;
    uint32_t max_spec_M = 128;

    // Weights
    id<MTLBuffer> tok_embeddings = nil;
    id<MTLBuffer> wide_readout_logit = nil;
    id<MTLBuffer> final_norm = nil;
    m5x::DenseWeight lm_head;
    std::vector<m5x::BlockWeights> blocks;
    m5x::MtpWeights mtp;

    // Persistent KV & Recurrent State Buffers
    id<MTLBuffer> all_gdp_S = nil;      // [n_gdp, H, 64, 128] FP32 (Shared for fast snapshot/reset!)
    id<MTLBuffer> all_gdp_conv = nil;   // [n_gdp, 3, C_conv] BF16 (Shared)
    // ReplaySSM compact staging buffers (Private RW)
    id<MTLBuffer> all_rep_k = nil;      // [n_gdp, max_spec_M, gdp_k_dim] BF16
    id<MTLBuffer> all_rep_v = nil;      // [n_gdp, max_spec_M, gdp_v_dim] BF16
    id<MTLBuffer> all_rep_g = nil;      // [n_gdp, max_spec_M, gdp_H] FP32
    id<MTLBuffer> all_rep_beta = nil;   // [n_gdp, max_spec_M, gdp_H*3] FP32
    id<MTLBuffer> all_conv_win = nil;   // [n_gdp, 3 + max_spec_M, C_conv] BF16

    std::vector<m5x::DsaKVCache> dsa_kv;
    m5x::DsaKVCache mtp_kv;

    // Scratch Activation Buffers (sized for max_chunk!)
    id<MTLBuffer> tok_ids_buf = nil;    // [max_chunk] int32 (Shared)
    id<MTLBuffer> streams_buf = nil;    // [max_chunk, 3, D] BF16
    id<MTLBuffer> norm_a = nil, norm_ah = nil;     // [max_chunk, D]
    id<MTLBuffer> norm_b = nil, norm_bh = nil;     // [max_chunk, D] (shortcut / ffn)
    id<MTLBuffer> mixer_out = nil;                 // [max_chunk, D]
    id<MTLBuffer> ffn_out = nil, shared_out = nil; // [max_chunk, D]
    id<MTLBuffer> last_hidden = nil;               // [max_chunk, D] BF16 (saved for MTP!)

    // GDP scratch
    id<MTLBuffer> gdp_qkv_gate = nil;   // [max_chunk, gdp_conv_dim + gdp_o_dim] BF16
    id<MTLBuffer> gdp_qkv_conv = nil;   // [max_chunk, gdp_conv_dim] BF16 (prefill out)
    id<MTLBuffer> gdp_dec_beta = nil;   // [max_chunk, gdp_H * 4] BF16
    id<MTLBuffer> gdp_g_buf = nil;      // [max_chunk, gdp_H] FP32
    id<MTLBuffer> gdp_b_buf = nil;      // [max_chunk, gdp_H * 3] FP32
    id<MTLBuffer> gdp_o_buf = nil;      // [max_chunk, gdp_o_dim] BF16
    id<MTLBuffer> gdp_y_buf = nil, gdp_yh_buf = nil; // [max_chunk, gdp_o_dim] BF16

    // DSA scratch
    id<MTLBuffer> dsa_qkv_buf = nil;    // [max_chunk, n_heads*256 + 512] BF16
    id<MTLBuffer> dsa_o_buf = nil, dsa_oh_buf = nil; // [max_chunk, n_heads*256] BF16
    id<MTLBuffer> dsa_part_O = nil;     // [max_chunk, n_heads, 20, 256] FP32 (for M<=12) or [max_chunk, n_heads, 1, 256]
    id<MTLBuffer> dsa_part_ml = nil;    // [max_chunk, n_heads, 20, 2] FP32
    id<MTLBuffer> idx_qn_buf = nil, idx_qnh_buf = nil; // [max_chunk, D] BF16
    id<MTLBuffer> idx_q_buf = nil;      // [max_chunk, idx_H*128] BF16
    id<MTLBuffer> idx_wk_buf = nil;     // [max_chunk, 128 + idx_H] BF16
    id<MTLBuffer> idx_scores = nil;     // [max_chunk_idx, max_seq] FP32 (allocated lazily or capped)
    id<MTLBuffer> idx_topk = nil;       // [max_chunk, dsa_topk] int32

    // Dense FFN / Shared Expert scratch
    id<MTLBuffer> dense_mid = nil, dense_mid_h = nil; // [max_chunk, hidden_dim] BF16

    // MoE scratch
    id<MTLBuffer> moe_logits = nil;     // [max_chunk, 512] FP32
    id<MTLBuffer> moe_pair_tok = nil, moe_pair_exp = nil, moe_pair_w = nil;
    id<MTLBuffer> moe_sort_tok = nil, moe_sort_pid = nil, moe_sort_w = nil;
    id<MTLBuffer> moe_dedup = nil;      // [120] DedupExp
    id<MTLBuffer> moe_pair_act = nil;   // [120] uchar
    id<MTLBuffer> moe_tiles32 = nil, moe_tiles16 = nil;
    id<MTLBuffer> moe_ind = nil;        // 6 x uint32[3] indirect dispatch buffers
    id<MTLBuffer> moe_z_in = nil, moe_z_inh = nil;    // [max_chunk, moe_latent] BF16
    id<MTLBuffer> moe_H_buf = nil, moe_H_hbuf = nil;  // [max_chunk * 10, moe_H] BF16
    id<MTLBuffer> moe_Y_pair = nil;                   // [max_chunk * 10, moe_latent] BF16
    id<MTLBuffer> moe_z_out = nil, moe_z_outh = nil;  // [max_chunk, moe_latent] BF16

    // MTP scratch
    id<MTLBuffer> mtp_cat = nil, mtp_cath = nil; // [max_chunk, 2*D] BF16
    id<MTLBuffer> mtp_res = nil;                 // [max_chunk, D] BF16
    id<MTLBuffer> mtp_h_cur = nil;               // [1, D] BF16 (chained draft hidden)
    id<MTLBuffer> mtp_tok_buf = nil;             // [max_chunk] int32 (Shared)

    // LM Head & Output Buffers (Shared)
    id<MTLBuffer> logits_buf = nil;     // [12, V] FP32 (Shared)
    id<MTLBuffer> tg_vals_buf = nil;    // [12, ceil(V/16)] FP32
    id<MTLBuffer> tg_idxs_buf = nil;    // [12, ceil(V/16)] int32
    id<MTLBuffer> tg_lse_buf  = nil;    // [ceil(V/16)] FP32 (for MTP online-softmax conf)
    id<MTLBuffer> argmax_id_buf = nil;  // [12] int32 (Shared)
    id<MTLBuffer> argmax_val_buf = nil; // [12] FP32 (Shared)
    id<MTLBuffer> mtp_chain_tok = nil;  // [16] int32 (Shared, GPU-chained draft tok)
    id<MTLBuffer> draft_ids_buf = nil;  // [16] int32 (Shared)
    id<MTLBuffer> draft_conf_buf = nil; // [16] FP32 (Shared)
    id<MTLBuffer> mtp_state_buf  = nil; // [16] uint32 (Shared: ind_head[3], active, cum_conf, tau)
    id<MTLBuffer> q80p_xsum_buf  = nil; // [12, K/32] FP32
    id<MTLBuffer> q80p_xabs_buf  = nil; // [12, K/32] FP32
    id<MTLBuffer> tg_lb_buf      = nil; // [12, max_head_tgs] FP32

    // On-GPU Coupled Gumbel-Max + min_p sampler config
    bool     gumbel_active = false;
    float    gumbel_inv_T  = 1.0f;
    float    gumbel_minp_delta = -1e29f;
    uint32_t gumbel_seed_lo = 0u;
    uint32_t gumbel_seed_hi = 0u;

    // Snapshots & Profile
    std::vector<m5x::PrefixSnapshot> snapshots;
    M5xProfile last_profile{};

    // Helper: dispatch DenseWeight (BF16 / Q8_0 / QH4, M=1..12 GEMV vs M>=13 NAX!)
    void dispatch_dense(
        id<MTLComputeCommandEncoder> enc,
        const m5x::DenseWeight& dw,
        id<MTLBuffer> x_plain,
        id<MTLBuffer> x_h32,
        id<MTLBuffer> y_out,
        uint32_t M
    ) {
        m5x::GemmParams gp{M, dw.N, dw.K, 0u};
        if (M <= 12u) {
            if (dw.mode == 0) {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_bf16_gemv_m1 + (M - 1u)));
                mtl.set_buf(enc, x_plain, 0, 0);
                mtl.set_buf(enc, dw.w, 0, 1);
                mtl.set_buf(enc, y_out, 0, 2);
                mtl.set_bytes(enc, &gp, sizeof(gp), 3);
            } else if (dw.mode == 1) {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_q8_gemv_m1 + (M - 1u)));
                mtl.set_buf(enc, x_plain, 0, 0);
                mtl.set_buf(enc, dw.w, 0, 1);
                mtl.set_buf(enc, dw.s, 0, 2);
                mtl.set_buf(enc, y_out, 0, 3);
                mtl.set_bytes(enc, &gp, sizeof(gp), 4);
            } else {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_qh4_gemv_m1 + (M - 1u)));
                mtl.set_buf(enc, x_h32, 0, 0);
                mtl.set_buf(enc, dw.w, 0, 1);
                mtl.set_buf(enc, dw.s, 0, 2);
                mtl.set_buf(enc, y_out, 0, 3);
                mtl.set_bytes(enc, &gp, sizeof(gp), 4);
            }
            uint32_t gx = (dw.N + 7u) / 8u;
            mtl.disp_tg(enc, MTLSizeMake(gx, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            if (dw.mode == 0) {
                mtl.set_pso(enc, m5x::PSO_bf16_gemm_prefill_nax_64x128);
                mtl.set_buf(enc, x_plain, 0, 0);
                mtl.set_buf(enc, dw.w, 0, 1);
                mtl.set_buf(enc, y_out, 0, 2);
                mtl.set_bytes(enc, &gp, sizeof(gp), 3);
            } else if (dw.mode == 1) {
                mtl.set_pso(enc, m5x::PSO_q8_gemm_prefill_nax_64x128);
                mtl.set_buf(enc, x_plain, 0, 0);
                mtl.set_buf(enc, dw.w, 0, 1);
                mtl.set_buf(enc, dw.s, 0, 2);
                mtl.set_buf(enc, y_out, 0, 3);
                mtl.set_bytes(enc, &gp, sizeof(gp), 4);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh4_gemm_prefill_nax_64x128);
                mtl.set_buf(enc, x_h32, 0, 0);
                mtl.set_buf(enc, dw.w, 0, 1);
                mtl.set_buf(enc, dw.s, 0, 2);
                mtl.set_buf(enc, y_out, 0, 3);
                mtl.set_bytes(enc, &gp, sizeof(gp), 4);
            }
            mtl.disp_tg(enc, MTLSizeMake((dw.N + 127u) / 128u, (M + 63u) / 64u, 1), MTLSizeMake(256, 1, 1));
        }
    }

    bool can_fuse_w1_relu2(const m5x::DenseWeight& w1, uint32_t w2_mode, uint32_t M) const {
        if (M > 12u) return false;
        if (w1.mode == 1u && w2_mode != 2u) return true; // Q8_0: 8 rows/TG, always wins!
        if (w1.mode == 2u && w1.N >= 8192u) return true; // QH4: 32 rows/TG, zero tail-wave on N>=8192!
        return false;
    }

    void dispatch_dense_relu2(
        id<MTLComputeCommandEncoder> enc,
        const m5x::DenseWeight& w1,
        uint32_t w2_mode,
        id<MTLBuffer> x_plain, id<MTLBuffer> x_h32,
        id<MTLBuffer> mid_plain, id<MTLBuffer> mid_h32,
        uint32_t M
    ) {
        if (M <= 12u && w1.mode == 2u && w1.N >= 8192u) {
            m5x::GemmParams gp{M, w1.N, w1.K, (w2_mode == 2u) ? 1u : 0u};
            float cp[2] = {relu2_clamp, 1.0f / relu2_clamp};
            mtl.set_pso(enc, m5x::PsoId(m5x::PSO_qh4_gemv_relu2_h32_m1 + (M - 1u)));
            mtl.set_buf(enc, x_h32, 0, 0);
            mtl.set_buf(enc, w1.w, 0, 1);
            mtl.set_buf(enc, w1.s, 0, 2);
            mtl.set_buf(enc, mid_plain, 0, 3);
            mtl.set_buf(enc, mid_h32, 0, 4);
            mtl.set_bytes(enc, &gp, sizeof(gp), 5);
            mtl.set_bytes(enc, cp, sizeof(cp), 6);
            mtl.disp_tg(enc, MTLSizeMake((w1.N + 31u) / 32u, 1, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        if (M <= 12u && w1.mode == 1u && w2_mode != 2u) {
            m5x::GemmParams gp{M, w1.N, w1.K, 0u};
            float cp[2] = {relu2_clamp, 1.0f / relu2_clamp};
            mtl.set_pso(enc, m5x::PsoId(m5x::PSO_q8_gemv_relu2_m1 + (M - 1u)));
            mtl.set_buf(enc, x_plain, 0, 0);
            mtl.set_buf(enc, w1.w, 0, 1);
            mtl.set_buf(enc, w1.s, 0, 2);
            mtl.set_buf(enc, mid_plain, 0, 3);
            mtl.set_bytes(enc, &gp, sizeof(gp), 4);
            mtl.set_bytes(enc, cp, sizeof(cp), 5);
            mtl.disp_tg(enc, MTLSizeMake((w1.N + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
            return;
        }
        dispatch_dense(enc, w1, x_plain, x_h32, mid_plain, M);
        mtl.barrier(enc);
        uint32_t numel = M * w1.N;
        m5x::ClampRelu2Params cp{numel, relu2_clamp, 1.0f / relu2_clamp, (w2_mode == 2u) ? 1u : 0u};
        mtl.set_pso(enc, m5x::PSO_clamped_relu2_bf16);
        mtl.set_buf(enc, mid_plain, 0, 0);
        mtl.set_buf(enc, mid_h32, 0, 1);
        mtl.set_bytes(enc, &cp, sizeof(cp), 2);
        mtl.disp_tg(enc, MTLSizeMake((numel + 511u) / 512u, 1, 1), MTLSizeMake(128, 1, 1));
    }

    // Helper: dispatch BF16 -> BF16 (for small unquantized projections like decay_beta, idx_wk_w)
    void dispatch_bf16_small(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> w, uint32_t N, uint32_t K,
                             id<MTLBuffer> x, id<MTLBuffer> y, uint32_t M) {
        m5x::GemmParams gp{M, N, K, 0u};
        if (M <= 12u) {
            mtl.set_pso(enc, m5x::PsoId(m5x::PSO_bf16_gemv_m1 + (M - 1u)));
            mtl.set_buf(enc, x, 0, 0); mtl.set_buf(enc, w, 0, 1);
            mtl.set_buf(enc, y, 0, 2); mtl.set_bytes(enc, &gp, sizeof(gp), 3);
            mtl.disp_tg(enc, MTLSizeMake((N + 7u) / 8u, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            mtl.set_pso(enc, m5x::PSO_bf16_gemm_prefill_nax_64x64);
            mtl.set_buf(enc, x, 0, 0); mtl.set_buf(enc, w, 0, 1);
            mtl.set_buf(enc, y, 0, 2); mtl.set_bytes(enc, &gp, sizeof(gp), 3);
            mtl.disp_tg(enc, MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
        }
    }

    // Helper: staged Routed MoE kernels (M <= 12) for zero-barrier Shortcut MoE + Mixer overlap!
    void moe_stage_prep(id<MTLComputeCommandEncoder> enc, const m5x::MoeLayerWeights& moe,
                        id<MTLBuffer> x_plain, id<MTLBuffer> x_h32, uint32_t M) {
        m5x::GemmParams gp{M, moe_E, D, 0u};
        mtl.set_pso(enc, m5x::PSO_bf16_gemv_multi_f32);
        mtl.set_buf(enc, x_plain, 0, 0);
        mtl.set_buf(enc, moe.gate_w, 0, 1);
        mtl.set_buf(enc, moe_logits, 0, 2);
        mtl.set_bytes(enc, &gp, sizeof(gp), 3);
        mtl.disp_tg(enc, MTLSizeMake((moe_E + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
        dispatch_dense(enc, moe.down_proj, x_plain, x_h32, moe_z_in, M);
    }

    void moe_stage_route(id<MTLComputeCommandEncoder> enc, const m5x::MoeLayerWeights& moe,
                         uint32_t M, bool allow_swift) {
        if (moe.moe_mode != 0u) {
            m5x::NormParams hp{M, moe_latent, 0.0f, 0u};
            mtl.set_pso(enc, m5x::PSO_hadamard32_bf16_to_f16);
            mtl.set_buf(enc, moe_z_in, 0, 0);
            mtl.set_buf(enc, moe_z_inh, 0, 1);
            mtl.set_bytes(enc, &hp, sizeof(hp), 2);
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        }
        m5x::MoeGateParams mgp{
            M, moe_E, D, moe_topk, moe_routed_scale,
            allow_swift ? swift_thresh : 0.0f,
            moe_bias_on_logits ? 1u : 0u,
            (allow_swift && M >= 2u) ? ((safe_draft_k >= 100u && next_tree_b_slot == 3u) ? (safe_draft_k + 100u) : safe_draft_k) : 0u
        };
        if (M == 1u) {
            mtl.set_pso(enc, m5x::PSO_moe_gate_select_topk);
            mtl.set_buf(enc, moe_logits, 0, 0);
            mtl.set_buf(enc, moe.router_bias, 0, 1);
            mtl.set_buf(enc, moe_pair_tok, 0, 2);
            mtl.set_buf(enc, moe_pair_exp, 0, 3);
            mtl.set_buf(enc, moe_pair_w, 0, 4);
            mtl.set_bytes(enc, &mgp, sizeof(mgp), 5);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
        } else {
            uint32_t gx[2] = {(moe_H + 7u) / 8u, (moe_latent + 7u) / 8u};
            mtl.set_pso(enc, m5x::PSO_moe_gate_select_and_dedup);
            mtl.set_buf(enc, moe_logits, 0, 0);
            mtl.set_buf(enc, moe.router_bias, 0, 1);
            mtl.set_buf(enc, moe_dedup, 0, 2);
            mtl.set_buf(enc, moe_ind, 0, 3);
            mtl.set_buf(enc, moe_ind, 16, 4);
            mtl.set_buf(enc, moe_pair_act, 0, 5);
            mtl.set_bytes(enc, &mgp, sizeof(mgp), 6);
            mtl.set_bytes(enc, gx, sizeof(gx), 7);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
        }
    }

    void moe_stage_w1(id<MTLComputeCommandEncoder> enc, const m5x::MoeLayerWeights& moe, uint32_t M) {
        const uint32_t num_pairs = M * moe_topk;
        m5x::MoeParams mp1{M, moe_H, moe_latent, moe_topk, num_pairs, relu2_clamp, 1.0f / relu2_clamp, 0u};
        if (M == 1u) {
            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w1_relu2_m1);
                mtl.set_buf(enc, moe_z_in, 0, 0);
            } else if (moe.moe_mode == 1u) {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w1_relu2_m1);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh2_moe_w1_relu2_m1);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w1, 0, 1);
            mtl.set_buf(enc, moe.exp_s1, 0, 2);
            mtl.set_buf(enc, moe_pair_exp, 0, 3);
            mtl.set_buf(enc, moe_H_buf, 0, 4);
            mtl.set_bytes(enc, &mp1, sizeof(mp1), 5);
            mtl.disp_tg(enc, MTLSizeMake((moe_H + 7u) / 8u, moe_topk, 1), MTLSizeMake(128, 1, 1));
        } else {
            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w1_relu2_dedup);
                mtl.set_buf(enc, moe_z_in, 0, 0);
            } else if (moe.moe_mode == 1u) {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w1_relu2_dedup);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh2_moe_w1_relu2_dedup);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w1, 0, 1);
            mtl.set_buf(enc, moe.exp_s1, 0, 2);
            mtl.set_buf(enc, moe_dedup, 0, 3);
            mtl.set_buf(enc, moe_H_buf, 0, 4);
            mtl.set_bytes(enc, &mp1, sizeof(mp1), 5);
            mtl.disp_ind(enc, moe_ind, 0, MTLSizeMake(128, 1, 1));
        }
    }

    void moe_stage_h32_mid(id<MTLComputeCommandEncoder> enc, const m5x::MoeLayerWeights& moe, uint32_t M) {
        if (moe.moe_mode != 0u) {
            const uint32_t num_pairs = M * moe_topk;
            m5x::NormParams hp{num_pairs, moe_H, 0.0f, 0u};
            mtl.set_pso(enc, m5x::PSO_hadamard32_bf16_to_f16);
            mtl.set_buf(enc, moe_H_buf, 0, 0);
            mtl.set_buf(enc, moe_H_hbuf, 0, 1);
            mtl.set_bytes(enc, &hp, sizeof(hp), 2);
            mtl.disp_tg(enc, MTLSizeMake(num_pairs, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }

    void moe_stage_w2(id<MTLComputeCommandEncoder> enc, const m5x::MoeLayerWeights& moe, uint32_t M) {
        const uint32_t num_pairs = M * moe_topk;
        m5x::MoeParams mp2{M, moe_latent, moe_H, moe_topk, num_pairs, relu2_clamp, 1.0f / relu2_clamp, 0u};
        if (M == 1u) {
            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w2_reduce_m1);
                mtl.set_buf(enc, moe_H_buf, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w2_reduce_m1);
                mtl.set_buf(enc, moe_H_hbuf, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w2, 0, 1);
            mtl.set_buf(enc, moe.exp_s2, 0, 2);
            mtl.set_buf(enc, moe_pair_exp, 0, 3);
            mtl.set_buf(enc, moe_pair_w, 0, 4);
            mtl.set_buf(enc, moe_z_out, 0, 5);
            mtl.set_bytes(enc, &mp2, sizeof(mp2), 6);
            uint32_t w2_gx = moe_latent;
            mtl.disp_tg(enc, MTLSizeMake(w2_gx, 1, 1), MTLSizeMake(128, 1, 1));
        } else {
            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w2_dedup);
                mtl.set_buf(enc, moe_H_buf, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w2_dedup);
                mtl.set_buf(enc, moe_H_hbuf, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w2, 0, 1);
            mtl.set_buf(enc, moe.exp_s2, 0, 2);
            mtl.set_buf(enc, moe_dedup, 0, 3);
            mtl.set_buf(enc, moe_Y_pair, 0, 4);
            mtl.set_bytes(enc, &mp2, sizeof(mp2), 5);
            mtl.disp_ind(enc, moe_ind, 16, MTLSizeMake(128, 1, 1));
        }
    }

    void moe_stage_norm(id<MTLComputeCommandEncoder> enc, const m5x::MoeLayerWeights& moe, uint32_t M) {
        if (M == 1u) {
            m5x::NormParams rnp{1u, moe_latent, norm_eps, (moe.up_proj.mode == 2) ? 1u : 0u};
            mtl.set_pso(enc, m5x::PSO_rmsnorm_bf16);
            mtl.set_buf(enc, moe_z_out, 0, 0);
            mtl.set_buf(enc, moe.routed_norm, 0, 1);
            mtl.set_buf(enc, moe_z_out, 0, 2);
            mtl.set_buf(enc, moe_z_outh, 0, 3);
            mtl.set_bytes(enc, &rnp, sizeof(rnp), 4);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            uint32_t rflags = ((moe.up_proj.mode == 2) ? 1u : 0u) | 2u;
            m5x::MoeReduceParams mrp{M, moe_latent, moe_topk, norm_eps, rflags, 0u};
            mtl.set_pso(enc, m5x::PSO_moe_reduce_latent_norm);
            mtl.set_buf(enc, moe_Y_pair, 0, 0);
            mtl.set_buf(enc, moe_pair_act, 0, 1);
            mtl.set_buf(enc, moe.routed_norm, 0, 2);
            mtl.set_buf(enc, moe_z_out, 0, 3);
            mtl.set_buf(enc, moe_z_outh, 0, 4);
            mtl.set_bytes(enc, &mrp, sizeof(mrp), 5);
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        }
    }

    void moe_stage_up(id<MTLComputeCommandEncoder> enc, const m5x::MoeLayerWeights& moe,
                      id<MTLBuffer> out_routed, uint32_t M) {
        dispatch_dense(enc, moe.up_proj, moe_z_out, moe_z_outh, out_routed, M);
    }

    // Helper: dispatch DSA Sparse MQA + Lightning Indexer (+ optional overlapped Shortcut MoE!)
    void encode_dsa(
        id<MTLComputeCommandEncoder> enc,
        const m5x::DenseWeight& wqkv, const m5x::DenseWeight& wo,
        bool has_indexer,
        id<MTLBuffer> idx_q_norm_w, id<MTLBuffer> idx_q_norm_b,
        const m5x::DenseWeight& idx_wq_b,
        id<MTLBuffer> idx_wk_w,
        id<MTLBuffer> idx_k_norm_w, id<MTLBuffer> idx_k_norm_b,
        m5x::DsaKVCache& kv,
        id<MTLBuffer> x_plain, id<MTLBuffer> x_h32,
        id<MTLBuffer> out_buf,
        uint32_t M, uint32_t start_pos,
        const m5x::MoeLayerWeights* sc_moe = nullptr,
        id<MTLBuffer> sc_plain = nil, id<MTLBuffer> sc_h32 = nil,
        bool sc_allow_swift = true,
        bool kv_only = false,
        uint32_t reuse_extra_k = 0u
    ) {
        const uint32_t q_dim = n_heads * head_dim;
        const uint32_t kv_dim = head_dim;
        const uint32_t seq_len = start_pos + M;
        const bool need_sparse = !kv_only && has_indexer && (seq_len > dsa_topk);
        const bool run_idx_search = need_sparse && (reuse_extra_k == 0u);

        // Slot 1: QKV + idx_wk_w + idx_q_norm (+ optional Shortcut MoE gate_w & down_proj)
        dispatch_dense(enc, wqkv, x_plain, x_h32, dsa_qkv_buf, M);
        if (has_indexer) {
            dispatch_bf16_small(enc, idx_wk_w, dsa_idx_D + dsa_idx_H, D, x_plain, idx_wk_buf, M);
            if (run_idx_search) {
                m5x::NormParams np{M, D, dsa_idx_eps, (idx_wq_b.mode == 2) ? 1u : 0u};
                mtl.set_pso(enc, m5x::PSO_layernorm_bf16);
                mtl.set_buf(enc, x_plain, 0, 0);
                mtl.set_buf(enc, idx_q_norm_w, 0, 1);
                mtl.set_buf(enc, idx_q_norm_b, 0, 2);
                mtl.set_buf(enc, idx_qn_buf, 0, 3);
                mtl.set_buf(enc, idx_qnh_buf, 0, 4);
                mtl.set_bytes(enc, &np, sizeof(np), 5);
                mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }
        if (sc_moe) moe_stage_prep(enc, *sc_moe, sc_plain, sc_h32, M);
        mtl.barrier(enc);

        // Slot 2: dsa_kv_write + idx_k_norm_write + idx_wq_b (+ optional Shortcut MoE H32 & router select)
        {
            m5x::DsaKvParams kp{M, q_dim, kv_dim, start_pos};
            if (kv_mode == 1u) {
                mtl.set_pso(enc, m5x::PSO_dsa_kv_write_i8);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, kv.k_scale, 0, 3);
                mtl.set_buf(enc, kv.v_scale, 0, 4);
                mtl.set_bytes(enc, &kp, sizeof(kp), 5);
            } else if (kv_mode == 2u) {
                mtl.set_pso(enc, m5x::PSO_dsa_kv_write_k8v5);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, kv.k_scale, 0, 3);
                mtl.set_buf(enc, kv.v_scale, 0, 4);
                mtl.set_bytes(enc, &kp, sizeof(kp), 5);
            } else if (kv_mode == 3u) {
                mtl.set_pso(enc, m5x::PSO_dsa_kv_write_qh4);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, kv.k_scale, 0, 3);
                mtl.set_buf(enc, kv.v_scale, 0, 4);
                mtl.set_bytes(enc, &kp, sizeof(kp), 5);
            } else {
                mtl.set_pso(enc, m5x::PSO_dsa_kv_write);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_bytes(enc, &kp, sizeof(kp), 3);
            }
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(64, 1, 1));
        }
        if (has_indexer) {
            m5x::DsaIdxParams ip{M, dsa_idx_H, dsa_idx_D, seq_len, start_pos, dsa_topk,
                                 1.0f / std::sqrt(float(dsa_idx_D * dsa_idx_H)), M > 12u ? 1u : 0u};
            if (kv_mode > 0u) {
                mtl.set_pso(enc, m5x::PSO_dsa_idx_k_norm_write_i8);
                mtl.set_buf(enc, idx_wk_buf, 0, 0);
                mtl.set_buf(enc, idx_k_norm_w, 0, 1);
                mtl.set_buf(enc, idx_k_norm_b, 0, 2);
                mtl.set_buf(enc, kv.idx_k_cache, 0, 3);
                mtl.set_buf(enc, kv.idx_k_scale, 0, 4);
                mtl.set_bytes(enc, &ip, sizeof(ip), 5);
                mtl.set_bytes(enc, &dsa_idx_eps, sizeof(float), 6);
            } else {
                mtl.set_pso(enc, m5x::PSO_dsa_idx_k_norm_write);
                mtl.set_buf(enc, idx_wk_buf, 0, 0);
                mtl.set_buf(enc, idx_k_norm_w, 0, 1);
                mtl.set_buf(enc, idx_k_norm_b, 0, 2);
                mtl.set_buf(enc, kv.idx_k_cache, 0, 3);
                mtl.set_bytes(enc, &ip, sizeof(ip), 4);
                mtl.set_bytes(enc, &dsa_idx_eps, sizeof(float), 5);
            }
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
            if (run_idx_search) {
                dispatch_dense(enc, idx_wq_b, idx_qn_buf, idx_qnh_buf, idx_q_buf, M);
            } else if (need_sparse && reuse_extra_k > 0u) {
                uint32_t ap_pos[2] = {dsa_topk + reuse_extra_k - 1u, start_pos};
                mtl.set_pso(enc, m5x::PSO_append_idx_topk_pos);
                mtl.set_buf(enc, idx_topk, 0, 0);
                mtl.set_bytes(enc, ap_pos, sizeof(ap_pos), 1);
                mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
            }
        }
        if (sc_moe) moe_stage_route(enc, *sc_moe, M, sc_allow_swift);
        mtl.barrier(enc);
        if (kv_only) return;

        if (run_idx_search) {
            const uint32_t score_batch = 32u;
            for (uint32_t m0 = 0; m0 < M; m0 += score_batch) {
                uint32_t mc = std::min(score_batch, M - m0);
                uint32_t idx_flags = (M > 12u ? 1u : 0u) | ((next_tree_b_slot == 3u && m0 == 0u) ? 2u : 0u);
                m5x::DsaIdxParams bip{mc, dsa_idx_H, dsa_idx_D, seq_len, start_pos + m0, dsa_topk,
                                      1.0f / std::sqrt(float(dsa_idx_D * dsa_idx_H)), idx_flags};
                if (kv_mode > 0u) {
                    mtl.set_pso(enc, m5x::PSO_dsa_idx_score_multi_i8);
                    mtl.set_buf(enc, idx_q_buf, size_t(m0) * dsa_idx_H * dsa_idx_D * 2u, 0);
                    mtl.set_buf(enc, idx_wk_buf, size_t(m0) * (dsa_idx_D + dsa_idx_H) * 2u, 1);
                    mtl.set_buf(enc, kv.idx_k_cache, 0, 2);
                    mtl.set_buf(enc, kv.idx_k_scale, 0, 3);
                    mtl.set_buf(enc, idx_scores, 0, 4);
                    mtl.set_bytes(enc, &bip, sizeof(bip), 5);
                    mtl.disp_tg(enc, MTLSizeMake((seq_len + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
                } else {
                    mtl.set_pso(enc, m5x::PSO_dsa_idx_score_multi);
                    mtl.set_buf(enc, idx_q_buf, size_t(m0) * dsa_idx_H * dsa_idx_D * 2u, 0);
                    mtl.set_buf(enc, idx_wk_buf, size_t(m0) * (dsa_idx_D + dsa_idx_H) * 2u, 1);
                    mtl.set_buf(enc, kv.idx_k_cache, 0, 2);
                    mtl.set_buf(enc, idx_scores, 0, 3);
                    mtl.set_bytes(enc, &bip, sizeof(bip), 4);
                    mtl.disp_tg(enc, MTLSizeMake((seq_len + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
                }
                mtl.barrier(enc);

                mtl.set_pso(enc, m5x::PSO_dsa_idx_select_topk);
                mtl.set_buf(enc, idx_scores, 0, 0);
                mtl.set_buf(enc, idx_topk, size_t(m0) * dsa_topk * sizeof(int32_t), 1);
                mtl.set_bytes(enc, &bip, sizeof(bip), 2);
                mtl.disp_tg(enc, MTLSizeMake(mc, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }
        }

        // Slot 3 & 4: Metal 4.1 NAX Prefill Attention (M >= 13, ALL KV modes!) OR Split-KV Flash-Decoding
        uint32_t eff_topk = dsa_topk + (need_sparse ? reuse_extra_k : 0u);
        uint32_t n_keys_eff = need_sparse ? eff_topk : seq_len;
        uint32_t n_splits = 1u;
        if (M <= 12u && n_keys_eff >= 128u) {
            uint32_t target = (320u + M * (n_heads / 4u) - 1u) / (M * (n_heads / 4u));
            n_splits = std::clamp<uint32_t>(target, 1u, std::min<uint32_t>(20u, n_keys_eff / 64u));
        }
        m5x::DsaAttnParams ap{
            M, n_heads, head_dim, seq_len, start_pos, eff_topk,
            need_sparse ? 1u : 0u, n_splits,
            1.0f / std::sqrt(float(head_dim)),
            (wo.mode == 2) ? 1u : 0u, next_tree_b_slot, kv_mode
        };
        if (use_nax_dsa && M >= 13u) {
            if (kv_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_nax_prefill);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, idx_topk, 0, 3);
                mtl.set_buf(enc, dsa_o_buf, 0, 4);
                mtl.set_buf(enc, dsa_oh_buf, 0, 5);
                mtl.set_bytes(enc, &ap, sizeof(ap), 6);
            } else {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_nax_prefill_kv);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, kv.k_scale, 0, 3);
                mtl.set_buf(enc, kv.v_scale, 0, 4);
                mtl.set_buf(enc, idx_topk, 0, 5);
                mtl.set_buf(enc, dsa_o_buf, 0, 6);
                mtl.set_buf(enc, dsa_oh_buf, 0, 7);
                mtl.set_bytes(enc, &ap, sizeof(ap), 8);
            }
            mtl.disp_tg(enc, MTLSizeMake((n_heads + 15u) / 16u, M, 1), MTLSizeMake(128, 1, 1));
            if (sc_moe) moe_stage_w1(enc, *sc_moe, M);
            mtl.barrier(enc);
            if (sc_moe) {
                if (sc_moe->moe_mode != 0u) moe_stage_h32_mid(enc, *sc_moe, M);
                else moe_stage_w2(enc, *sc_moe, M);
                mtl.barrier(enc);
            }
        } else {
            if (kv_mode == 1u) {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_splitkv_i8);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, kv.k_scale, 0, 3);
                mtl.set_buf(enc, kv.v_scale, 0, 4);
                mtl.set_buf(enc, idx_topk, 0, 5);
                mtl.set_buf(enc, dsa_part_O, 0, 6);
                mtl.set_buf(enc, dsa_part_ml, 0, 7);
                mtl.set_bytes(enc, &ap, sizeof(ap), 8);
            } else if (kv_mode == 2u) {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_splitkv_k8v5);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, kv.k_scale, 0, 3);
                mtl.set_buf(enc, kv.v_scale, 0, 4);
                mtl.set_buf(enc, idx_topk, 0, 5);
                mtl.set_buf(enc, dsa_part_O, 0, 6);
                mtl.set_buf(enc, dsa_part_ml, 0, 7);
                mtl.set_bytes(enc, &ap, sizeof(ap), 8);
            } else if (kv_mode == 3u) {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_splitkv_qh4);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, kv.k_scale, 0, 3);
                mtl.set_buf(enc, kv.v_scale, 0, 4);
                mtl.set_buf(enc, idx_topk, 0, 5);
                mtl.set_buf(enc, dsa_part_O, 0, 6);
                mtl.set_buf(enc, dsa_part_ml, 0, 7);
                mtl.set_bytes(enc, &ap, sizeof(ap), 8);
            } else {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_splitkv);
                mtl.set_buf(enc, dsa_qkv_buf, 0, 0);
                mtl.set_buf(enc, kv.k_cache, 0, 1);
                mtl.set_buf(enc, kv.v_cache, 0, 2);
                mtl.set_buf(enc, idx_topk, 0, 3);
                mtl.set_buf(enc, dsa_part_O, 0, 4);
                mtl.set_buf(enc, dsa_part_ml, 0, 5);
                mtl.set_bytes(enc, &ap, sizeof(ap), 6);
            }
            mtl.disp_tg(enc, MTLSizeMake(n_heads / 4u, n_splits, M), MTLSizeMake(128, 1, 1));
            if (sc_moe) moe_stage_w1(enc, *sc_moe, M);
            mtl.barrier(enc);

            // Slot 4: Split-KV merge (+ inverse H256 when kv_mode >= 2!)
            if (kv_mode >= 2u) {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_splitkv_merge_rot);
                mtl.set_buf(enc, dsa_part_O, 0, 0);
                mtl.set_buf(enc, dsa_part_ml, 0, 1);
                mtl.set_buf(enc, dsa_o_buf, 0, 2);
                mtl.set_buf(enc, dsa_oh_buf, 0, 3);
                mtl.set_bytes(enc, &ap, sizeof(ap), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_heads, M, 1), MTLSizeMake(32, 1, 1));
            } else {
                mtl.set_pso(enc, m5x::PSO_dsa_attn_splitkv_merge);
                mtl.set_buf(enc, dsa_part_O, 0, 0);
                mtl.set_buf(enc, dsa_part_ml, 0, 1);
                mtl.set_buf(enc, dsa_o_buf, 0, 2);
                mtl.set_buf(enc, dsa_oh_buf, 0, 3);
                mtl.set_bytes(enc, &ap, sizeof(ap), 4);
                mtl.disp_tg(enc, MTLSizeMake(n_heads, M, 1), MTLSizeMake(64, 1, 1));
            }
            if (sc_moe) {
                if (sc_moe->moe_mode != 0u) moe_stage_h32_mid(enc, *sc_moe, M);
                else moe_stage_w2(enc, *sc_moe, M);
            }
            mtl.barrier(enc);
        }

        // Slot 5: Output projection wo (+ optional Shortcut MoE routed w2 or routed_norm)
        dispatch_dense(enc, wo, dsa_o_buf, dsa_oh_buf, out_buf, M);
        if (sc_moe) {
            if (sc_moe->moe_mode != 0u) moe_stage_w2(enc, *sc_moe, M);
            else moe_stage_norm(enc, *sc_moe, M);
        }
    }

    // Helper: dispatch Shortcut Latent MoE (Routed Experts + Shared Expert)
    void encode_moe(
        id<MTLComputeCommandEncoder> enc,
        const m5x::MoeLayerWeights& moe,
        id<MTLBuffer> x_routed_plain, id<MTLBuffer> x_routed_h32,
        id<MTLBuffer> x_shared_plain, id<MTLBuffer> x_shared_h32,
        id<MTLBuffer> out_routed, id<MTLBuffer> out_shared,
        uint32_t M, bool allow_swift
    ) {
        // 1. Router gate (always BF16 -> FP32 logits!)
        {
            m5x::GemmParams gp{M, moe_E, D, 0u};
            if (M <= 12u) {
                mtl.set_pso(enc, m5x::PSO_bf16_gemv_multi_f32);
                mtl.set_buf(enc, x_routed_plain, 0, 0);
                mtl.set_buf(enc, moe.gate_w, 0, 1);
                mtl.set_buf(enc, moe_logits, 0, 2);
                mtl.set_bytes(enc, &gp, sizeof(gp), 3);
                mtl.disp_tg(enc, MTLSizeMake((moe_E + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                mtl.set_pso(enc, m5x::PSO_bf16_gemm_prefill_nax_f32);
                mtl.set_buf(enc, x_routed_plain, 0, 0);
                mtl.set_buf(enc, moe.gate_w, 0, 1);
                mtl.set_buf(enc, moe_logits, 0, 2);
                mtl.set_bytes(enc, &gp, sizeof(gp), 3);
                mtl.disp_tg(enc, MTLSizeMake((moe_E + 63u) / 64u, (M + 63u) / 64u, 1), MTLSizeMake(128, 1, 1));
            }
        }
        // 2. Launch down_proj + shared_w1 CONCURRENTLY with router gate (zero conflict -> 1 barrier instead of 3!)
        dispatch_dense(enc, moe.down_proj, x_routed_plain, x_routed_h32, moe_z_in, M);
        dispatch_dense(enc, moe.shared_w1, x_shared_plain, x_shared_h32, dense_mid, M);
        mtl.barrier(enc);

        // 3. Launch ALL small glue kernels concurrently: hadamard32(z_in) + clamped_relu2(shared) + router select!
        if (moe.moe_mode != 0u) {
            m5x::NormParams hp{M, moe_latent, 0.0f, 0u};
            mtl.set_pso(enc, (M <= 12u) ? m5x::PSO_hadamard32_bf16_to_f16 : m5x::PSO_hadamard32_bf16);
            mtl.set_buf(enc, moe_z_in, 0, 0);
            mtl.set_buf(enc, moe_z_inh, 0, 1);
            mtl.set_bytes(enc, &hp, sizeof(hp), 2);
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        }
        {
            uint32_t numel = M * moe_H;
            m5x::ClampRelu2Params cp{numel, relu2_clamp, 1.0f / relu2_clamp, (moe.shared_w2.mode == 2) ? 1u : 0u};
            mtl.set_pso(enc, m5x::PSO_clamped_relu2_bf16);
            mtl.set_buf(enc, dense_mid, 0, 0);
            mtl.set_buf(enc, dense_mid_h, 0, 1);
            mtl.set_bytes(enc, &cp, sizeof(cp), 2);
            mtl.disp_tg(enc, MTLSizeMake((numel + 511u) / 512u, 1, 1), MTLSizeMake(128, 1, 1));
        }

        // 4. Routed experts dispatch (M=1 fused, M=2..12 dedup, M>=13 NAX grouped!)
        const uint32_t num_pairs = M * moe_topk;
        m5x::MoeGateParams mgp{
            M, moe_E, D, moe_topk, moe_routed_scale,
            allow_swift ? swift_thresh : 0.0f,
            moe_bias_on_logits ? 1u : 0u,
            (allow_swift && M >= 2u) ? ((safe_draft_k >= 100u && next_tree_b_slot == 3u) ? (safe_draft_k + 100u) : safe_draft_k) : 0u
        };
        m5x::MoeParams mp1{M, moe_H, moe_latent, moe_topk, num_pairs, relu2_clamp, 1.0f / relu2_clamp, 0u};
        m5x::MoeParams mp2{M, moe_latent, moe_H, moe_topk, num_pairs, relu2_clamp, 1.0f / relu2_clamp, 0u};

        if (M == 1u) {
            mtl.set_pso(enc, m5x::PSO_moe_gate_select_topk);
            mtl.set_buf(enc, moe_logits, 0, 0);
            mtl.set_buf(enc, moe.router_bias, 0, 1);
            mtl.set_buf(enc, moe_pair_tok, 0, 2);
            mtl.set_buf(enc, moe_pair_exp, 0, 3);
            mtl.set_buf(enc, moe_pair_w, 0, 4);
            mtl.set_bytes(enc, &mgp, sizeof(mgp), 5);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
            mtl.barrier(enc);
            // Overlap shared_w2 with routed w1 (zero buffer conflict!)
            dispatch_dense(enc, moe.shared_w2, dense_mid, dense_mid_h, out_shared, M);

            // w1 + clamped_relu2
            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w1_relu2_m1);
                mtl.set_buf(enc, moe_z_in, 0, 0);
            } else if (moe.moe_mode == 1u) {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w1_relu2_m1);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh2_moe_w1_relu2_m1);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w1, 0, 1);
            mtl.set_buf(enc, moe.exp_s1, 0, 2);
            mtl.set_buf(enc, moe_pair_exp, 0, 3);
            mtl.set_buf(enc, moe_H_buf, 0, 4);
            mtl.set_bytes(enc, &mp1, sizeof(mp1), 5);
            uint32_t w1_gx = (moe_H + 7u) / 8u;
            mtl.disp_tg(enc, MTLSizeMake(w1_gx, moe_topk, 1), MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            if (moe.moe_mode != 0u) {
                m5x::NormParams hp{moe_topk, moe_H, 0.0f, 0u};
                mtl.set_pso(enc, m5x::PSO_hadamard32_bf16_to_f16);
                mtl.set_buf(enc, moe_H_buf, 0, 0);
                mtl.set_buf(enc, moe_H_hbuf, 0, 1);
                mtl.set_bytes(enc, &hp, sizeof(hp), 2);
                mtl.disp_tg(enc, MTLSizeMake(moe_topk, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }

            // Fused w2 + top-k reduce
            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w2_reduce_m1);
                mtl.set_buf(enc, moe_H_buf, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w2_reduce_m1);
                mtl.set_buf(enc, moe_H_hbuf, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w2, 0, 1);
            mtl.set_buf(enc, moe.exp_s2, 0, 2);
            mtl.set_buf(enc, moe_pair_exp, 0, 3);
            mtl.set_buf(enc, moe_pair_w, 0, 4);
            mtl.set_buf(enc, moe_z_out, 0, 5);
            mtl.set_bytes(enc, &mp2, sizeof(mp2), 6);
            uint32_t w2_gx = moe_latent;
            mtl.disp_tg(enc, MTLSizeMake(w2_gx, 1, 1), MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            // routed_expert_norm (+ optional H32 for up_proj)
            m5x::NormParams rnp{1u, moe_latent, norm_eps, (moe.up_proj.mode == 2) ? 1u : 0u};
            mtl.set_pso(enc, m5x::PSO_rmsnorm_bf16);
            mtl.set_buf(enc, moe_z_out, 0, 0);
            mtl.set_buf(enc, moe.routed_norm, 0, 1);
            mtl.set_buf(enc, moe_z_out, 0, 2);
            mtl.set_buf(enc, moe_z_outh, 0, 3);
            mtl.set_bytes(enc, &rnp, sizeof(rnp), 4);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            mtl.barrier(enc);
        } else if (M <= 12u) {
            uint32_t gx[2] = {(moe_H + 7u) / 8u, (moe_latent + 7u) / 8u};
            mtl.set_pso(enc, m5x::PSO_moe_gate_select_and_dedup);
            mtl.set_buf(enc, moe_logits, 0, 0);
            mtl.set_buf(enc, moe.router_bias, 0, 1);
            mtl.set_buf(enc, moe_dedup, 0, 2);
            mtl.set_buf(enc, moe_ind, 0, 3);
            mtl.set_buf(enc, moe_ind, 16, 4);
            mtl.set_buf(enc, moe_pair_act, 0, 5);
            mtl.set_bytes(enc, &mgp, sizeof(mgp), 6);
            mtl.set_bytes(enc, gx, sizeof(gx), 7);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
            mtl.barrier(enc);
            // Overlap shared_w2 with routed w1_dedup (zero buffer conflict!)
            dispatch_dense(enc, moe.shared_w2, dense_mid, dense_mid_h, out_shared, M);

            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w1_relu2_dedup);
                mtl.set_buf(enc, moe_z_in, 0, 0);
            } else if (moe.moe_mode == 1u) {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w1_relu2_dedup);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh2_moe_w1_relu2_dedup);
                mtl.set_buf(enc, moe_z_inh, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w1, 0, 1);
            mtl.set_buf(enc, moe.exp_s1, 0, 2);
            mtl.set_buf(enc, moe_dedup, 0, 3);
            mtl.set_buf(enc, moe_H_buf, 0, 4);
            mtl.set_bytes(enc, &mp1, sizeof(mp1), 5);
            mtl.disp_ind(enc, moe_ind, 0, MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            if (moe.moe_mode != 0u) {
                m5x::NormParams hp{num_pairs, moe_H, 0.0f, 0u};
                mtl.set_pso(enc, m5x::PSO_hadamard32_bf16_to_f16);
                mtl.set_buf(enc, moe_H_buf, 0, 0);
                mtl.set_buf(enc, moe_H_hbuf, 0, 1);
                mtl.set_bytes(enc, &hp, sizeof(hp), 2);
                mtl.disp_tg(enc, MTLSizeMake(num_pairs, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }

            if (moe.moe_mode == 0u) {
                mtl.set_pso(enc, m5x::PSO_mxfp4_moe_w2_dedup);
                mtl.set_buf(enc, moe_H_buf, 0, 0);
            } else {
                mtl.set_pso(enc, m5x::PSO_qh3_moe_w2_dedup);
                mtl.set_buf(enc, moe_H_hbuf, 0, 0);
            }
            mtl.set_buf(enc, moe.exp_w2, 0, 1);
            mtl.set_buf(enc, moe.exp_s2, 0, 2);
            mtl.set_buf(enc, moe_dedup, 0, 3);
            mtl.set_buf(enc, moe_Y_pair, 0, 4);
            mtl.set_bytes(enc, &mp2, sizeof(mp2), 5);
            mtl.disp_ind(enc, moe_ind, 16, MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            uint32_t rflags = ((moe.up_proj.mode == 2) ? 1u : 0u) | 2u; // check pair_active!
            m5x::MoeReduceParams mrp{M, moe_latent, moe_topk, norm_eps, rflags, 0u};
            mtl.set_pso(enc, m5x::PSO_moe_reduce_latent_norm);
            mtl.set_buf(enc, moe_Y_pair, 0, 0);
            mtl.set_buf(enc, moe_pair_act, 0, 1);
            mtl.set_buf(enc, moe.routed_norm, 0, 2);
            mtl.set_buf(enc, moe_z_out, 0, 3);
            mtl.set_buf(enc, moe_z_outh, 0, 4);
            mtl.set_bytes(enc, &mrp, sizeof(mrp), 5);
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
            mtl.barrier(enc);
        } else {
            // M >= 13: Grouped Metal 4.1 NAX prefill!
            mtl.set_pso(enc, m5x::PSO_moe_gate_select_topk);
            mtl.set_buf(enc, moe_logits, 0, 0);
            mtl.set_buf(enc, moe.router_bias, 0, 1);
            mtl.set_buf(enc, moe_pair_tok, 0, 2);
            mtl.set_buf(enc, moe_pair_exp, 0, 3);
            mtl.set_buf(enc, moe_pair_w, 0, 4);
            mtl.set_bytes(enc, &mgp, sizeof(mgp), 5);
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(32, 1, 1));
            mtl.barrier(enc);

            uint32_t bp[4] = {num_pairs, moe_E, (moe_H + 63u) / 64u, (moe_latent + 63u) / 64u};
            mtl.set_pso(enc, m5x::PSO_moe_build_buckets_and_tiles);
            mtl.set_buf(enc, moe_pair_tok, 0, 0);
            mtl.set_buf(enc, moe_pair_exp, 0, 1);
            mtl.set_buf(enc, moe_pair_w, 0, 2);
            mtl.set_buf(enc, moe_sort_tok, 0, 3);
            mtl.set_buf(enc, moe_sort_pid, 0, 4);
            mtl.set_buf(enc, moe_sort_w, 0, 5);
            mtl.set_buf(enc, moe_tiles32, 0, 6);
            mtl.set_buf(enc, moe_tiles16, 0, 7);
            mtl.set_buf(enc, moe_ind, 0, 8);
            mtl.set_buf(enc, moe_ind, 16, 9);
            mtl.set_buf(enc, moe_ind, 32, 10);
            mtl.set_buf(enc, moe_ind, 48, 11);
            mtl.set_bytes(enc, bp, sizeof(bp), 12);
            mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            mtl.barrier(enc);
            // Overlap shared_w2 with routed w1 NAX!
            dispatch_dense(enc, moe.shared_w2, dense_mid, dense_mid_h, out_shared, M);

            // w1 NAX 32 + 16
            id<MTLBuffer> xw1 = (moe.moe_mode == 0u) ? moe_z_in : moe_z_inh;
            m5x::PsoId p32 = (moe.moe_mode == 0u) ? m5x::PSO_mxfp4_grouped_w1_relu2_nax_32
                           : (moe.moe_mode == 1u) ? m5x::PSO_qh3_grouped_w1_relu2_nax_32
                                                  : m5x::PSO_qh2_grouped_w1_relu2_nax_32;
            m5x::PsoId p16 = (moe.moe_mode == 0u) ? m5x::PSO_mxfp4_grouped_w1_relu2_nax_16
                           : (moe.moe_mode == 1u) ? m5x::PSO_qh3_grouped_w1_relu2_nax_16
                                                  : m5x::PSO_qh2_grouped_w1_relu2_nax_16;
            mtl.set_pso(enc, p32);
            mtl.set_buf(enc, xw1, 0, 0); mtl.set_buf(enc, moe.exp_w1, 0, 1); mtl.set_buf(enc, moe.exp_s1, 0, 2);
            mtl.set_buf(enc, moe_sort_tok, 0, 3); mtl.set_buf(enc, moe_tiles32, 0, 4); mtl.set_buf(enc, moe_H_buf, 0, 5);
            mtl.set_bytes(enc, &mp1, sizeof(mp1), 6);
            mtl.disp_ind(enc, moe_ind, 0, MTLSizeMake(128, 1, 1));

            mtl.set_pso(enc, p16);
            mtl.set_buf(enc, xw1, 0, 0); mtl.set_buf(enc, moe.exp_w1, 0, 1); mtl.set_buf(enc, moe.exp_s1, 0, 2);
            mtl.set_buf(enc, moe_sort_tok, 0, 3); mtl.set_buf(enc, moe_tiles16, 0, 4); mtl.set_buf(enc, moe_H_buf, 0, 5);
            mtl.set_bytes(enc, &mp1, sizeof(mp1), 6);
            mtl.disp_ind(enc, moe_ind, 16, MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            if (moe.moe_mode != 0u) {
                m5x::NormParams hp{num_pairs, moe_H, 0.0f, 0u};
                mtl.set_pso(enc, m5x::PSO_hadamard32_bf16);
                mtl.set_buf(enc, moe_H_buf, 0, 0);
                mtl.set_buf(enc, moe_H_hbuf, 0, 1);
                mtl.set_bytes(enc, &hp, sizeof(hp), 2);
                mtl.disp_tg(enc, MTLSizeMake(num_pairs, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);
            }

            // w2 NAX 32 + 16
            id<MTLBuffer> hw2 = (moe.moe_mode == 0u) ? moe_H_buf : moe_H_hbuf;
            m5x::PsoId q32 = (moe.moe_mode == 0u) ? m5x::PSO_mxfp4_grouped_w2_nax_32 : m5x::PSO_qh3_grouped_w2_nax_32;
            m5x::PsoId q16 = (moe.moe_mode == 0u) ? m5x::PSO_mxfp4_grouped_w2_nax_16 : m5x::PSO_qh3_grouped_w2_nax_16;
            mtl.set_pso(enc, q32);
            mtl.set_buf(enc, hw2, 0, 0); mtl.set_buf(enc, moe.exp_w2, 0, 1); mtl.set_buf(enc, moe.exp_s2, 0, 2);
            mtl.set_buf(enc, moe_sort_pid, 0, 3); mtl.set_buf(enc, moe_sort_w, 0, 4); mtl.set_buf(enc, moe_tiles32, 0, 5);
            mtl.set_buf(enc, moe_Y_pair, 0, 6); mtl.set_bytes(enc, &mp2, sizeof(mp2), 7);
            mtl.disp_ind(enc, moe_ind, 32, MTLSizeMake(128, 1, 1));

            mtl.set_pso(enc, q16);
            mtl.set_buf(enc, hw2, 0, 0); mtl.set_buf(enc, moe.exp_w2, 0, 1); mtl.set_buf(enc, moe.exp_s2, 0, 2);
            mtl.set_buf(enc, moe_sort_pid, 0, 3); mtl.set_buf(enc, moe_sort_w, 0, 4); mtl.set_buf(enc, moe_tiles16, 0, 5);
            mtl.set_buf(enc, moe_Y_pair, 0, 6); mtl.set_bytes(enc, &mp2, sizeof(mp2), 7);
            mtl.disp_ind(enc, moe_ind, 48, MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            uint32_t rflags = (moe.up_proj.mode == 2) ? 1u : 0u;
            m5x::MoeReduceParams mrp{M, moe_latent, moe_topk, norm_eps, rflags, 0u};
            mtl.set_pso(enc, m5x::PSO_moe_reduce_latent_norm);
            mtl.set_buf(enc, moe_Y_pair, 0, 0);
            mtl.set_buf(enc, moe_pair_act, 0, 1);
            mtl.set_buf(enc, moe.routed_norm, 0, 2);
            mtl.set_buf(enc, moe_z_out, 0, 3);
            mtl.set_buf(enc, moe_z_outh, 0, 4);
            mtl.set_bytes(enc, &mrp, sizeof(mrp), 5);
            mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
            mtl.barrier(enc);
        }

        // 5. Latent up projection (moe_latent -> D)
        dispatch_dense(enc, moe.up_proj, moe_z_out, moe_z_outh, out_routed, M);
    }

    // Helper: dispatch LM Head (full or shortlist, greedy argmax or full FP32 logits)
    void encode_lm_head(
        id<MTLComputeCommandEncoder> enc,
        const m5x::DenseWeight& head,
        id<MTLBuffer> h_plain, id<MTLBuffer> h_h32,
        uint32_t M_logits, uint32_t h_row_offset,
        bool greedy_only,
        uint32_t sample_base_pos = 0u,
        uint32_t out_slot_offset = 0u
    ) {
        const uint32_t n_tgs = (head.N + 15u) / 16u;
        m5x::GemmParams hp{M_logits, head.N, D, 0u};
        const size_t x_off = size_t(h_row_offset) * D * 2u;
        const size_t id_off = size_t(out_slot_offset) * sizeof(int32_t);
        const size_t val_off = size_t(out_slot_offset) * sizeof(float);
        const size_t log_off = greedy_only ? 0u : size_t(out_slot_offset) * head.N * sizeof(float);
        const bool use_gpu_gumbel = greedy_only && gumbel_active;

        if (greedy_only && !use_gpu_gumbel) {
            if (head.mode == 1u && head.w_lo4 != nil) {
                // Bit-Plane Screened Q80P LM Head (52.9% bytes in Pass 1 + exact survivor rescore!)
                mtl.set_pso(enc, m5x::PSO_q80p_prep_xmeta);
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, q80p_xsum_buf, 0, 1);
                mtl.set_buf(enc, q80p_xabs_buf, 0, 2);
                mtl.set_bytes(enc, &hp, sizeof(hp), 3);
                mtl.disp_tg(enc, MTLSizeMake(M_logits, 1, 1), MTLSizeMake(256, 1, 1));
                mtl.barrier(enc);

                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_q80p_head_screen_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, q80p_xsum_buf, 0, 1);
                mtl.set_buf(enc, q80p_xabs_buf, 0, 2);
                mtl.set_buf(enc, head.w, 0, 3);
                mtl.set_buf(enc, head.s, 0, 4);
                mtl.set_buf(enc, logits_buf, 0, 5);
                mtl.set_buf(enc, tg_lb_buf, 0, 6);
                mtl.set_buf(enc, tg_vals_buf, 0, 7);
                mtl.set_buf(enc, tg_idxs_buf, 0, 8);
                mtl.set_bytes(enc, &hp, sizeof(hp), 9);
                mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
                mtl.barrier(enc);

                uint32_t sp[4] = {head.N, D, n_tgs, M_logits};
                mtl.set_pso(enc, m5x::PSO_q80p_select_and_rescore);
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, head.w_lo4, 0, 2);
                mtl.set_buf(enc, head.s, 0, 3);
                mtl.set_buf(enc, logits_buf, 0, 4);
                mtl.set_buf(enc, tg_lb_buf, 0, 5);
                mtl.set_buf(enc, tg_vals_buf, 0, 6);
                mtl.set_buf(enc, tg_idxs_buf, 0, 7);
                mtl.set_buf(enc, argmax_id_buf, id_off, 8);
                mtl.set_buf(enc, argmax_val_buf, val_off, 9);
                mtl.set_bytes(enc, sp, sizeof(sp), 10);
                mtl.disp_tg(enc, MTLSizeMake(M_logits, 1, 1), MTLSizeMake(256, 1, 1));
                return;
            }
            if (head.mode == 0) {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_bf16_head_argmax_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, tg_vals_buf, 0, 2);
                mtl.set_buf(enc, tg_idxs_buf, 0, 3);
                mtl.set_bytes(enc, &hp, sizeof(hp), 4);
            } else if (head.mode == 1) {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_q8_head_argmax_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, head.s, 0, 2);
                mtl.set_buf(enc, tg_vals_buf, 0, 3);
                mtl.set_buf(enc, tg_idxs_buf, 0, 4);
                mtl.set_bytes(enc, &hp, sizeof(hp), 5);
            } else {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_qh4_head_argmax_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_h32, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, head.s, 0, 2);
                mtl.set_buf(enc, tg_vals_buf, 0, 3);
                mtl.set_buf(enc, tg_idxs_buf, 0, 4);
                mtl.set_bytes(enc, &hp, sizeof(hp), 5);
            }
            mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            uint32_t rp[2] = {n_tgs, M_logits};
            mtl.set_pso(enc, m5x::PSO_reduce_tg_argmax_multi);
            mtl.set_buf(enc, tg_vals_buf, 0, 0);
            mtl.set_buf(enc, tg_idxs_buf, 0, 1);
            mtl.set_buf(enc, argmax_id_buf, id_off, 2);
            mtl.set_buf(enc, argmax_val_buf, val_off, 3);
            mtl.set_bytes(enc, rp, sizeof(rp), 4);
            mtl.disp_tg(enc, MTLSizeMake(M_logits, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            if (head.mode == 0) {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_bf16_head_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, logits_buf, log_off, 2);
                mtl.set_bytes(enc, &hp, sizeof(hp), 3);
            } else if (head.mode == 1 && head.w_lo4 != nil) {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_q80p_head_full_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, head.w_lo4, 0, 2);
                mtl.set_buf(enc, head.s, 0, 3);
                mtl.set_buf(enc, logits_buf, log_off, 4);
                mtl.set_bytes(enc, &hp, sizeof(hp), 5);
            } else if (head.mode == 1) {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_q8_head_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_plain, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, head.s, 0, 2);
                mtl.set_buf(enc, logits_buf, log_off, 3);
                mtl.set_bytes(enc, &hp, sizeof(hp), 4);
            } else {
                mtl.set_pso(enc, m5x::PsoId(m5x::PSO_qh4_head_m1 + (M_logits - 1u)));
                mtl.set_buf(enc, h_h32, x_off, 0);
                mtl.set_buf(enc, head.w, 0, 1);
                mtl.set_buf(enc, head.s, 0, 2);
                mtl.set_buf(enc, logits_buf, log_off, 3);
                mtl.set_bytes(enc, &hp, sizeof(hp), 4);
            }
            mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
            mtl.barrier(enc);

            if (use_gpu_gumbel) {
                m5x::GumbelParams gp{head.N, M_logits, gumbel_inv_T, gumbel_minp_delta,
                                     gumbel_seed_lo, gumbel_seed_hi, sample_base_pos, 0u};
                mtl.set_pso(enc, m5x::PSO_logits_sample_gumbel_minp);
                mtl.set_buf(enc, logits_buf, log_off, 0);
                mtl.set_buf(enc, argmax_id_buf, id_off, 1);
                mtl.set_bytes(enc, &gp, sizeof(gp), 2);
                mtl.disp_tg(enc, MTLSizeMake(M_logits, 1, 1), MTLSizeMake(256, 1, 1));
            } else {
                uint32_t ap[2] = {head.N, M_logits};
                mtl.set_pso(enc, m5x::PSO_logits_argmax);
                mtl.set_buf(enc, logits_buf, log_off, 0);
                mtl.set_buf(enc, argmax_id_buf, id_off, 1);
                mtl.set_bytes(enc, ap, sizeof(ap), 2);
                mtl.disp_tg(enc, MTLSizeMake(M_logits, 1, 1), MTLSizeMake(256, 1, 1));
            }
        }
    }
};

// ============================================================================
// C API Implementation
// ============================================================================
extern "C" {

M5xEngine* m5x_create(const M5xConfig* cfg) {
    auto t0 = std::chrono::steady_clock::now();
    M5xEngine* eng = new M5xEngine();

    eng->D = cfg->dim;
    eng->hidden_dim = cfg->hidden_dim;
    eng->V = cfg->vocab_size;
    eng->n_heads = cfg->n_heads;
    eng->n_kv_heads = cfg->n_kv_heads;
    eng->head_dim = cfg->head_dim;
    eng->norm_eps = cfg->norm_eps;
    eng->relu2_clamp = cfg->relu2_clamp_scale;
    eng->num_residuals = cfg->num_residuals;
    eng->wide_max_forget = cfg->wide_max_forget;

    eng->gdp_H = cfg->gdp_n_heads;
    eng->gdp_K = cfg->gdp_qk_dim;
    eng->gdp_V = cfg->gdp_v_dim;
    eng->gdp_conv_k = cfg->gdp_conv_k;
    eng->gdp_hh = cfg->gdp_num_hh;
    eng->gdp_q_dim = eng->gdp_H * eng->gdp_K;
    eng->gdp_k_dim = eng->gdp_H * eng->gdp_hh * eng->gdp_K;
    eng->gdp_v_dim = eng->gdp_H * eng->gdp_hh * eng->gdp_V;
    eng->gdp_o_dim = eng->gdp_H * eng->gdp_V;
    eng->gdp_conv_dim = eng->gdp_q_dim + eng->gdp_k_dim + eng->gdp_v_dim;
    eng->gdp_has_lb = cfg->gdp_has_decay_lb;
    eng->gdp_lb = cfg->gdp_decay_lb;

    eng->dsa_topk = cfg->dsa_topk;
    eng->dsa_idx_H = cfg->dsa_idx_heads;
    eng->dsa_idx_D = cfg->dsa_idx_dim;
    eng->dsa_idx_eps = cfg->dsa_idx_norm_eps;

    eng->moe_E = cfg->moe_num_experts;
    eng->moe_topk = cfg->moe_topk;
    eng->moe_routed_scale = cfg->moe_routed_scale;
    eng->moe_H = cfg->moe_hidden_dim;
    eng->moe_latent = cfg->moe_latent_dim;
    eng->moe_bias_on_logits = cfg->moe_router_bias_on_logits;

    eng->max_seq = cfg->max_seq_len;
    eng->max_chunk = cfg->max_chunk;
    eng->dense_quant = cfg->dense_quant_mode;
    eng->head_quant = cfg->head_quant_mode;
    eng->moe_quant = cfg->moe_quant_mode;
    eng->swift_thresh = cfg->swift_thresh;
    eng->kv_mode = cfg->kv_mode;
    {
        const char* no_nax = std::getenv("M5X_NO_NAX_DSA");
        eng->use_nax_dsa = !(no_nax && no_nax[0] == '1');
        const char* no_gdp = std::getenv("M5X_NO_GDP_MEGA");
        eng->use_gdp_mega = !(no_gdp && no_gdp[0] == '1');
        const char* sdk = std::getenv("M5X_SAFE_DRAFT_K");
        eng->safe_draft_k = sdk ? uint32_t(std::atoi(sdk)) : cfg->safe_draft_k;
    }
    eng->enable_profile = cfg->enable_profile;

    if (!eng->mtl.init(cfg->shader_dir, cfg->cache_dir ? cfg->cache_dir : "")) {
        delete eng; return nullptr;
    }
    if (!eng->repo.load_index(cfg->model_dir)) {
        delete eng; return nullptr;
    }

    const char* dq_str = (eng->dense_quant == 0) ? "BF16(lossless)" : (eng->dense_quant == 1) ? "Q8_0" : "QH4";
    const char* hq_str = (eng->head_quant == 0)  ? "BF16(lossless)" : (eng->head_quant == 1)  ? "Q8_0" : "QH4";
    const char* mq_str = (eng->moe_quant == 0)   ? "MXFP4(lossless)": (eng->moe_quant == 1)   ? "QH3"  : "QH25";
    const char* kv_str = (eng->kv_mode == 3u) ? "H256-QH4" : (eng->kv_mode == 2u) ? "H256-K8V5" : (eng->kv_mode == 1u) ? "INT8" : "BF16";
    std::fprintf(stderr, "[m5x] Loading D=%u blocks=%u | dense=%s head=%s moe=%s kv=%s swift=%.2f safeK=%u ctx=%u\n",
                 eng->D, cfg->n_blocks, dq_str, hq_str, mq_str, kv_str, eng->swift_thresh, eng->safe_draft_k, eng->max_seq);

    // 1. Embeddings, Wide Readout, Final Norm, LM Head
    eng->tok_embeddings = m5x::load_buf_ro(eng->mtl, eng->repo, "tok_embeddings.weight");
    eng->wide_readout_logit = m5x::load_buf_ro(eng->mtl, eng->repo, "wide_residual_readout.read_logit");
    eng->final_norm = m5x::load_buf_ro(eng->mtl, eng->repo, "norm.weight");
    if (eng->head_quant == 1u) {
        eng->lm_head = m5x::load_q80p_head(eng->mtl, eng->repo, "output.weight", eng->V, eng->D);
    } else {
        eng->lm_head = m5x::load_dense_stacked(eng->mtl, eng->repo, {"output.weight"}, eng->V, eng->D, eng->head_quant);
    }

    // 2. Load all decoder blocks layer-by-layer (streaming staging inside @autoreleasepool!)
    eng->blocks.resize(cfg->n_blocks);
    for (uint32_t bi = 0; bi < cfg->n_blocks; ++bi) {
        auto& blk = eng->blocks[bi];
        blk.spec = cfg->blocks[bi];
        std::string mp = "layers." + std::to_string(blk.spec.mixer_sublayer_idx);
        std::string fp = "layers." + std::to_string(blk.spec.ffn_sublayer_idx);

        blk.attn_read_logit  = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention_connection.reader.read_logit");
        blk.attn_write_logit = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention_connection.writer.write_logit");
        blk.attn_ret_logit   = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention_connection.writer.discount.retention_logit");
        blk.attn_norm        = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention_norm.weight");

        if (blk.spec.mixer_kind == 0) {
            blk.gdp_slot = int(eng->n_gdp_layers++);
            blk.gdp_wqkv_gate = m5x::load_dense_stacked(
                eng->mtl, eng->repo,
                {mp + ".attention.wq.weight", mp + ".attention.wk.weight",
                 mp + ".attention.wv.weight", mp + ".attention.wo_gate.weight"},
                eng->gdp_conv_dim + eng->gdp_o_dim, eng->D, eng->dense_quant
            );
            blk.gdp_w_decay_beta = m5x::load_stacked_bf16_ro(
                eng->mtl, eng->repo,
                {mp + ".attention.w_decay.weight", mp + ".attention.w_beta.weight"},
                size_t(eng->gdp_H * (1u + eng->gdp_hh)) * eng->D * 2u
            );
            blk.gdp_conv_w = m5x::load_stacked_bf16_ro(
                eng->mtl, eng->repo,
                {mp + ".attention.q_conv1d.weight", mp + ".attention.k_conv1d.weight", mp + ".attention.v_conv1d.weight"},
                size_t(eng->gdp_conv_dim) * eng->gdp_conv_k * 2u
            );
            blk.gdp_A_log   = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention.decay.A_log");
            blk.gdp_dt_bias = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention.decay.dt_bias");
            blk.gdp_o_norm  = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention.o_norm.weight");
            blk.gdp_wo = m5x::load_dense_stacked(eng->mtl, eng->repo, {mp + ".attention.wo.weight"}, eng->D, eng->gdp_o_dim, eng->dense_quant);
        } else {
            blk.dsa_slot = int(eng->n_dsa_layers++);
            uint32_t q_dim = eng->n_heads * eng->head_dim;
            blk.dsa_wqkv = m5x::load_dense_stacked(
                eng->mtl, eng->repo,
                {mp + ".attention.wq.weight", mp + ".attention.wk.weight", mp + ".attention.wv.weight"},
                q_dim + 2u * eng->head_dim, eng->D, eng->dense_quant
            );
            blk.dsa_wo = m5x::load_dense_stacked(eng->mtl, eng->repo, {mp + ".attention.wo.weight"}, eng->D, q_dim, eng->dense_quant);
            if (blk.spec.has_indexer) {
                blk.idx_q_norm_w = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention.indexer.q_input_norm.weight");
                blk.idx_q_norm_b = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention.indexer.q_input_norm.bias");
                blk.idx_wq_b = m5x::load_dense_stacked(eng->mtl, eng->repo, {mp + ".attention.indexer.wq_b.weight"},
                                                       eng->dsa_idx_H * eng->dsa_idx_D, eng->D, eng->dense_quant);
                blk.idx_wk_w = m5x::load_stacked_bf16_ro(
                    eng->mtl, eng->repo,
                    {mp + ".attention.indexer.wk.weight", mp + ".attention.indexer.weights_proj.weight"},
                    size_t(eng->dsa_idx_D + eng->dsa_idx_H) * eng->D * 2u
                );
                blk.idx_k_norm_w = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention.indexer.k_norm.weight");
                blk.idx_k_norm_b = m5x::load_buf_ro(eng->mtl, eng->repo, mp + ".attention.indexer.k_norm.bias");
            }
        }

        if (blk.spec.ffn_kind != 0) {
            blk.ffn_read_logit  = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".ffn_connection.reader.read_logit");
            blk.ffn_write_logit = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".ffn_connection.writer.write_logit");
            blk.ffn_ret_logit   = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".ffn_connection.writer.discount.retention_logit");
            blk.ffn_norm        = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".ffn_norm.weight");

            if (blk.spec.ffn_kind == 1) {
                blk.dense_w1 = m5x::load_dense_stacked(eng->mtl, eng->repo, {fp + ".ffn.ffn.w1.weight"}, eng->hidden_dim, eng->D, eng->dense_quant);
                blk.dense_w2 = m5x::load_dense_stacked(eng->mtl, eng->repo, {fp + ".ffn.ffn.w2.weight"}, eng->D, eng->hidden_dim, eng->dense_quant);
            } else {
                auto& m = blk.moe;
                m.moe_mode = eng->moe_quant;
                m.shortcut_read_logit = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".shortcut_moe_reader.read_logit");
                m.shortcut_pre_norm   = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".shortcut_moe_pre_norm.weight");
                m.gate_w              = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".gate.weight");
                m.router_bias         = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".router_biases");
                m.down_proj   = m5x::load_dense_stacked(eng->mtl, eng->repo, {fp + ".routed_expert_down_proj.weight"}, eng->moe_latent, eng->D, eng->dense_quant);
                m.routed_norm = m5x::load_buf_ro(eng->mtl, eng->repo, fp + ".routed_expert_norm.weight");
                m.up_proj     = m5x::load_dense_stacked(eng->mtl, eng->repo, {fp + ".routed_expert_up_proj.weight"}, eng->D, eng->moe_latent, eng->dense_quant);
                m.shared_w1   = m5x::load_dense_stacked(eng->mtl, eng->repo, {fp + ".shared_experts.w1.weight"}, eng->moe_H, eng->D, eng->dense_quant);
                m.shared_w2   = m5x::load_dense_stacked(eng->mtl, eng->repo, {fp + ".shared_experts.w2.weight"}, eng->D, eng->moe_H, eng->dense_quant);

                uint32_t w1_t = (eng->moe_quant == 0) ? 0u : (eng->moe_quant == 1) ? 1u : 2u;
                uint32_t w2_t = (eng->moe_quant == 0) ? 0u : 1u; // QH3 for w2 in both QH3 & QH25!
                m5x::load_mxfp4_expert_tensor(eng->mtl, eng->repo, fp, "w1", eng->moe_E, eng->moe_H, eng->moe_latent, w1_t, m.exp_w1, m.exp_s1);
                m5x::load_mxfp4_expert_tensor(eng->mtl, eng->repo, fp, "w2", eng->moe_E, eng->moe_latent, eng->moe_H, w2_t, m.exp_w2, m.exp_s2);
            }
        }
        if ((bi + 1) % 10 == 0 || bi + 1 == cfg->n_blocks) {
            std::fprintf(stderr, "[m5x] Loaded block %u/%u...\n", bi + 1, cfg->n_blocks);
        }
    }

    // 3. Load MTP layer if enabled & present in checkpoint (keep MTP MoE 100% lossless MXFP4!)
    if (cfg->enable_mtp && eng->repo.has("mtp_linear.weight")) {
        auto& mtp = eng->mtp;
        mtp.loaded = true;
        mtp.has_shortcut = cfg->mtp_has_shortcut;
        mtp.norm_e   = m5x::load_buf_ro(eng->mtl, eng->repo, "mtp_norm_e.weight");
        mtp.norm_h   = m5x::load_buf_ro(eng->mtl, eng->repo, "mtp_norm_h.weight");
        mtp.norm_out = m5x::load_buf_ro(eng->mtl, eng->repo, "mtp_norm.weight");
        mtp.mtp_linear = m5x::load_dense_stacked(eng->mtl, eng->repo, {"mtp_linear.weight"}, eng->D, 2u * eng->D, eng->dense_quant);

        std::string p = "mtp_layers.0";
        mtp.attn_norm = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".attention_norm.weight");
        mtp.ffn_norm  = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".ffn_norm.weight");
        uint32_t q_dim = eng->n_heads * eng->head_dim;
        mtp.dsa_wqkv = m5x::load_dense_stacked(
            eng->mtl, eng->repo,
            {p + ".attention.wq.weight", p + ".attention.wk.weight", p + ".attention.wv.weight"},
            q_dim + 2u * eng->head_dim, eng->D, eng->dense_quant
        );
        mtp.dsa_wo = m5x::load_dense_stacked(eng->mtl, eng->repo, {p + ".attention.wo.weight"}, eng->D, q_dim, eng->dense_quant);
        mtp.idx_q_norm_w = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".attention.indexer.q_input_norm.weight");
        mtp.idx_q_norm_b = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".attention.indexer.q_input_norm.bias");
        mtp.idx_wq_b = m5x::load_dense_stacked(eng->mtl, eng->repo, {p + ".attention.indexer.wq_b.weight"},
                                               eng->dsa_idx_H * eng->dsa_idx_D, eng->D, eng->dense_quant);
        mtp.idx_wk_w = m5x::load_stacked_bf16_ro(
            eng->mtl, eng->repo,
            {p + ".attention.indexer.wk.weight", p + ".attention.indexer.weights_proj.weight"},
            size_t(eng->dsa_idx_D + eng->dsa_idx_H) * eng->D * 2u
        );
        mtp.idx_k_norm_w = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".attention.indexer.k_norm.weight");
        mtp.idx_k_norm_b = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".attention.indexer.k_norm.bias");

        auto& m = mtp.moe;
        m.moe_mode = 0u; // ALWAYS lossless native MXFP4 for MTP to protect draft acceptance!
        if (mtp.has_shortcut) {
            m.shortcut_pre_norm = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".shortcut_moe_pre_norm.weight");
        }
        m.gate_w      = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".gate.weight");
        m.router_bias = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".router_biases");
        m.down_proj   = m5x::load_dense_stacked(eng->mtl, eng->repo, {p + ".routed_expert_down_proj.weight"}, eng->moe_latent, eng->D, eng->dense_quant);
        m.routed_norm = m5x::load_buf_ro(eng->mtl, eng->repo, p + ".routed_expert_norm.weight");
        m.up_proj     = m5x::load_dense_stacked(eng->mtl, eng->repo, {p + ".routed_expert_up_proj.weight"}, eng->D, eng->moe_latent, eng->dense_quant);
        m.shared_w1   = m5x::load_dense_stacked(eng->mtl, eng->repo, {p + ".shared_experts.w1.weight"}, eng->moe_H, eng->D, eng->dense_quant);
        m.shared_w2   = m5x::load_dense_stacked(eng->mtl, eng->repo, {p + ".shared_experts.w2.weight"}, eng->D, eng->moe_H, eng->dense_quant);
        m5x::load_mxfp4_expert_tensor(eng->mtl, eng->repo, p, "w1", eng->moe_E, eng->moe_H, eng->moe_latent, 0u, m.exp_w1, m.exp_s1);
        m5x::load_mxfp4_expert_tensor(eng->mtl, eng->repo, p, "w2", eng->moe_E, eng->moe_latent, eng->moe_H, 0u, m.exp_w2, m.exp_s2);

        // Build fast truncated draft vocab head if shortlist provided!
        if (cfg->shortlist_ids && cfg->shortlist_len > 0) {
            mtp.shortlist_len = cfg->shortlist_len;
            mtp.shortlist_ids.assign(cfg->shortlist_ids, cfg->shortlist_ids + cfg->shortlist_len);
            @autoreleasepool {
                size_t sl_b = size_t(mtp.shortlist_len) * sizeof(int32_t);
                id<MTLBuffer> stg_sl = eng->mtl.alloc_staging(sl_b);
                std::memcpy([stg_sl contents], mtp.shortlist_ids.data(), sl_b);
                mtp.shortlist_ids_gpu = eng->mtl.upload_private_ro(stg_sl, sl_b);
            }
            @autoreleasepool {
                size_t raw_bytes = size_t(eng->V) * eng->D * 2ULL;
                id<MTLBuffer> stg_full = eng->mtl.alloc_staging(raw_bytes);
                eng->repo.read_tensor("output.weight", [stg_full contents], raw_bytes);
                id<MTLBuffer> stg_short = eng->mtl.alloc_staging(size_t(mtp.shortlist_len) * eng->D * 2ULL);
                const uint8_t* src_p = (const uint8_t*)[stg_full contents];
                uint8_t* dst_p = (uint8_t*)[stg_short contents];
                size_t row_b = size_t(eng->D) * 2ULL;
                for (uint32_t i = 0; i < mtp.shortlist_len; ++i) {
                    std::memcpy(dst_p + size_t(i) * row_b, src_p + size_t(mtp.shortlist_ids[i]) * row_b, row_b);
                }
                // Always quantize shortlist draft head to QH4 (4.5 bpw -> 4x faster MTP head, 100% lossless target!)
                // Or match head_quant if user wants BF16
                uint32_t smode = 2u; // Always QH4 for fast MTP draft shortlist (verified losslessly by target!)
                mtp.shortlist_head.N = mtp.shortlist_len;
                mtp.shortlist_head.K = eng->D;
                mtp.shortlist_head.mode = smode;
                if (smode == 2u) {
                    mtp.shortlist_head.w = eng->mtl.alloc_private_ro(size_t(mtp.shortlist_len) * (eng->D / 2u));
                    mtp.shortlist_head.s = eng->mtl.alloc_private_ro(size_t(mtp.shortlist_len) * (eng->D / 32u) * 2u);
                    m5x::GemmParams QP{0u, mtp.shortlist_len, eng->D, 0u};
                    id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    eng->mtl.set_pso(enc, m5x::PSO_quantize_bf16_to_qh4);
                    eng->mtl.set_buf(enc, stg_short, 0, 0);
                    eng->mtl.set_buf(enc, mtp.shortlist_head.w, 0, 1);
                    eng->mtl.set_buf(enc, mtp.shortlist_head.s, 0, 2);
                    eng->mtl.set_bytes(enc, &QP, sizeof(QP), 3);
                    eng->mtl.disp_tg(enc, MTLSizeMake(eng->D / 32u, mtp.shortlist_len, 1), MTLSizeMake(32, 1, 1));
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                } else {
                    mtp.shortlist_head.w = eng->mtl.upload_private_ro(stg_short, size_t(mtp.shortlist_len) * row_b);
                }
            }
            std::fprintf(stderr, "[m5x] Loaded MTP layer (shortcut=%d) + %u-token QH4 draft shortlist\n",
                         int(mtp.has_shortcut), mtp.shortlist_len);
        } else {
            std::fprintf(stderr, "[m5x] Loaded MTP layer (shortcut=%d, full vocab head)\n", int(mtp.has_shortcut));
        }
    }

    // Close safetensors fds now that all weights are in GPU memory!
    eng->repo.close_fds();

    // 4. Allocate Persistent State Buffers (GDP + ReplaySSM + DSA KV + MTP KV)
    eng->all_gdp_S    = eng->mtl.alloc_shared(size_t(eng->n_gdp_layers) * eng->gdp_H * 64u * 128u * sizeof(float));
    eng->all_gdp_conv = eng->mtl.alloc_shared(size_t(eng->n_gdp_layers) * 3u * eng->gdp_conv_dim * 2u);
    eng->all_rep_k    = eng->mtl.alloc_private_rw(size_t(eng->n_gdp_layers) * eng->max_spec_M * eng->gdp_k_dim * sizeof(float));
    eng->all_rep_v    = eng->mtl.alloc_private_rw(size_t(eng->n_gdp_layers) * eng->max_spec_M * eng->gdp_v_dim * 2u);
    eng->all_rep_g    = eng->mtl.alloc_private_rw(size_t(eng->n_gdp_layers) * eng->max_spec_M * eng->gdp_H * sizeof(float));
    eng->all_rep_beta = eng->mtl.alloc_private_rw(size_t(eng->n_gdp_layers) * eng->max_spec_M * eng->gdp_H * eng->gdp_hh * sizeof(float));
    eng->all_conv_win = eng->mtl.alloc_private_rw(size_t(eng->n_gdp_layers) * (3u + eng->max_spec_M) * eng->gdp_conv_dim * 2u);

    const size_t k_rb = eng->kv_k_row_bytes();
    const size_t v_rb = eng->kv_v_row_bytes();
    const size_t i_rb = eng->kv_idx_row_bytes();
    const size_t k_sc = eng->kv_k_sc_elems();
    const size_t v_sc = eng->kv_v_sc_elems();
    const size_t i_sc = eng->kv_idx_sc_elems();
    eng->dsa_kv.resize(eng->n_dsa_layers);
    for (uint32_t i = 0; i < eng->n_dsa_layers; ++i) {
        eng->dsa_kv[i].k_cache     = eng->mtl.alloc_shared(size_t(eng->max_seq) * k_rb);
        eng->dsa_kv[i].v_cache     = eng->mtl.alloc_shared(size_t(eng->max_seq) * v_rb);
        eng->dsa_kv[i].idx_k_cache = eng->mtl.alloc_shared(size_t(eng->max_seq) * i_rb);
        if (eng->kv_mode > 0u) {
            eng->dsa_kv[i].k_scale     = eng->mtl.alloc_shared(size_t(eng->max_seq) * k_sc * 2u);
            eng->dsa_kv[i].v_scale     = eng->mtl.alloc_shared(size_t(eng->max_seq) * v_sc * 2u);
            eng->dsa_kv[i].idx_k_scale = eng->mtl.alloc_shared(size_t(eng->max_seq) * i_sc * 2u);
        }
    }
    if (eng->mtp.loaded) {
        eng->mtp_kv.k_cache     = eng->mtl.alloc_shared(size_t(eng->max_seq) * k_rb);
        eng->mtp_kv.v_cache     = eng->mtl.alloc_shared(size_t(eng->max_seq) * v_rb);
        eng->mtp_kv.idx_k_cache = eng->mtl.alloc_shared(size_t(eng->max_seq) * i_rb);
        if (eng->kv_mode > 0u) {
            eng->mtp_kv.k_scale     = eng->mtl.alloc_shared(size_t(eng->max_seq) * k_sc * 2u);
            eng->mtp_kv.v_scale     = eng->mtl.alloc_shared(size_t(eng->max_seq) * v_sc * 2u);
            eng->mtp_kv.idx_k_scale = eng->mtl.alloc_shared(size_t(eng->max_seq) * i_sc * 2u);
        }
    }

    // 5. Allocate Scratch Buffers
    const size_t mc = eng->max_chunk;
    eng->tok_ids_buf = eng->mtl.alloc_shared(mc * sizeof(int32_t));
    eng->streams_buf = eng->mtl.alloc_private_rw(mc * eng->num_residuals * eng->D * 2u);
    eng->norm_a      = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->norm_ah     = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->norm_b      = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->norm_bh     = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->mixer_out   = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->ffn_out     = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->shared_out  = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->last_hidden = eng->mtl.alloc_private_rw(mc * eng->D * 2u);

    eng->gdp_qkv_gate = eng->mtl.alloc_private_rw(mc * (eng->gdp_conv_dim + eng->gdp_o_dim) * 2u);
    eng->gdp_qkv_conv = eng->mtl.alloc_private_rw(mc * eng->gdp_conv_dim * 2u);
    eng->gdp_dec_beta = eng->mtl.alloc_private_rw(mc * eng->gdp_H * (1u + eng->gdp_hh) * 2u);
    eng->gdp_g_buf    = eng->mtl.alloc_private_rw(mc * eng->gdp_H * sizeof(float));
    eng->gdp_b_buf    = eng->mtl.alloc_private_rw(mc * eng->gdp_H * eng->gdp_hh * sizeof(float));
    eng->gdp_o_buf    = eng->mtl.alloc_private_rw(mc * eng->gdp_o_dim * 2u);
    eng->gdp_y_buf    = eng->mtl.alloc_private_rw(mc * eng->gdp_o_dim * 2u);
    eng->gdp_yh_buf   = eng->mtl.alloc_private_rw(mc * eng->gdp_o_dim * 2u);

    eng->dsa_qkv_buf  = eng->mtl.alloc_private_rw(mc * (eng->n_heads * eng->head_dim + 2u * eng->head_dim) * 2u);
    eng->dsa_o_buf    = eng->mtl.alloc_private_rw(mc * eng->n_heads * eng->head_dim * 2u);
    eng->dsa_oh_buf   = eng->mtl.alloc_private_rw(mc * eng->n_heads * eng->head_dim * 2u);
    // Size split-KV partials for max(mc * 1, 12 * 20)
    size_t max_sp_slots = std::max<size_t>(mc, 12u * 20u);
    eng->dsa_part_O   = eng->mtl.alloc_private_rw(max_sp_slots * eng->n_heads * eng->head_dim * sizeof(float));
    eng->dsa_part_ml  = eng->mtl.alloc_private_rw(max_sp_slots * eng->n_heads * 2u * sizeof(float));
    eng->idx_qn_buf   = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->idx_qnh_buf  = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->idx_q_buf    = eng->mtl.alloc_private_rw(mc * eng->dsa_idx_H * eng->dsa_idx_D * 2u);
    eng->idx_wk_buf   = eng->mtl.alloc_private_rw(mc * (eng->dsa_idx_D + eng->dsa_idx_H) * 2u);
    eng->idx_scores   = eng->mtl.alloc_private_rw(32ULL * eng->max_seq * sizeof(float));
    eng->idx_topk     = eng->mtl.alloc_private_rw(mc * (eng->dsa_topk + 16u) * sizeof(int32_t));

    eng->dense_mid    = eng->mtl.alloc_private_rw(mc * std::max(eng->hidden_dim, eng->moe_H) * 2u);
    eng->dense_mid_h  = eng->mtl.alloc_private_rw(mc * std::max(eng->hidden_dim, eng->moe_H) * 2u);

    size_t max_pairs  = mc * eng->moe_topk;
    eng->moe_logits   = eng->mtl.alloc_private_rw(mc * eng->moe_E * sizeof(float));
    eng->moe_pair_tok = eng->mtl.alloc_private_rw(max_pairs * sizeof(uint32_t));
    eng->moe_pair_exp = eng->mtl.alloc_private_rw(max_pairs * sizeof(uint32_t));
    eng->moe_pair_w   = eng->mtl.alloc_private_rw(max_pairs * sizeof(float));
    eng->moe_sort_tok = eng->mtl.alloc_private_rw(max_pairs * sizeof(uint32_t));
    eng->moe_sort_pid = eng->mtl.alloc_private_rw(max_pairs * sizeof(uint32_t));
    eng->moe_sort_w   = eng->mtl.alloc_private_rw(max_pairs * sizeof(float));
    eng->moe_dedup    = eng->mtl.alloc_private_rw(120u * sizeof(m5x::DedupExp));
    eng->moe_pair_act = eng->mtl.alloc_private_rw(120u * sizeof(uint8_t));
    eng->moe_tiles32  = eng->mtl.alloc_private_rw((max_pairs / 16u + eng->moe_E) * sizeof(m5x::MoeTile));
    eng->moe_tiles16  = eng->mtl.alloc_private_rw((max_pairs + eng->moe_E) * sizeof(m5x::MoeTile));
    eng->moe_ind      = eng->mtl.alloc_private_rw(128u);
    eng->moe_z_in     = eng->mtl.alloc_private_rw(mc * eng->moe_latent * 2u);
    eng->moe_z_inh    = eng->mtl.alloc_private_rw(mc * eng->moe_latent * 2u);
    eng->moe_H_buf    = eng->mtl.alloc_private_rw(max_pairs * eng->moe_H * 2u);
    eng->moe_H_hbuf   = eng->mtl.alloc_private_rw(max_pairs * eng->moe_H * 2u);
    eng->moe_Y_pair   = eng->mtl.alloc_private_rw(max_pairs * eng->moe_latent * 2u);
    eng->moe_z_out    = eng->mtl.alloc_private_rw(mc * eng->moe_latent * 2u);
    eng->moe_z_outh   = eng->mtl.alloc_private_rw(mc * eng->moe_latent * 2u);

    eng->mtp_cat      = eng->mtl.alloc_private_rw(mc * 2u * eng->D * 2u);
    eng->mtp_cath     = eng->mtl.alloc_private_rw(mc * 2u * eng->D * 2u);
    eng->mtp_res      = eng->mtl.alloc_private_rw(mc * eng->D * 2u);
    eng->mtp_h_cur    = eng->mtl.alloc_private_rw(eng->D * 2u);
    eng->mtp_tok_buf  = eng->mtl.alloc_shared(mc * sizeof(int32_t));

    uint32_t max_head_tgs = (eng->V + 15u) / 16u;
    eng->logits_buf     = eng->mtl.alloc_shared(32ULL * eng->V * sizeof(float));
    eng->tg_vals_buf    = eng->mtl.alloc_private_rw(12ULL * max_head_tgs * sizeof(float));
    eng->tg_idxs_buf    = eng->mtl.alloc_private_rw(12ULL * max_head_tgs * sizeof(int32_t));
    eng->argmax_id_buf  = eng->mtl.alloc_shared(size_t(eng->max_spec_M) * sizeof(int32_t));
    eng->argmax_val_buf = eng->mtl.alloc_shared(size_t(eng->max_spec_M) * sizeof(float));
    eng->tg_lse_buf     = eng->mtl.alloc_private_rw(((eng->V + 15u) / 16u) * sizeof(float));
    eng->mtp_chain_tok  = eng->mtl.alloc_shared(16u * sizeof(int32_t));
    eng->draft_ids_buf  = eng->mtl.alloc_shared(16u * sizeof(int32_t));
    eng->draft_conf_buf = eng->mtl.alloc_shared(16u * sizeof(float));
    ((int32_t*)[eng->draft_ids_buf contents])[12] = -1;
    ((float*)[eng->draft_conf_buf contents])[12] = 100.0f;
    eng->mtp_state_buf  = eng->mtl.alloc_shared(16u * sizeof(uint32_t));
    eng->q80p_xsum_buf  = eng->mtl.alloc_private_rw(12ULL * (eng->D / 32u) * sizeof(float));
    eng->q80p_xabs_buf  = eng->mtl.alloc_private_rw(12ULL * (eng->D / 32u) * sizeof(float));
    eng->tg_lb_buf      = eng->mtl.alloc_private_rw(12ULL * max_head_tgs * sizeof(float));

    // Pin all allocations in MTLResidencySet + 750ms keepalive!
    eng->mtl.commit_residency();
    m5x_reset_state(eng);

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[m5x] Ready in %.2fs (%.2f GiB pinned)\n",
                 secs, double(eng->mtl.pinned_bytes) / (1024.0 * 1024.0 * 1024.0));
    return eng;
}

void m5x_destroy(M5xEngine* eng) {
    delete eng;
}

void m5x_reset_state(M5xEngine* eng) {
    std::memset([eng->all_gdp_S contents], 0, [eng->all_gdp_S length]);
    std::memset([eng->all_gdp_conv contents], 0, [eng->all_gdp_conv length]);
}

bool m5x_has_mtp(const M5xEngine* eng) {
    return eng && eng->mtp.loaded;
}

double m5x_pinned_gib(const M5xEngine* eng) {
    return eng ? (double(eng->mtl.pinned_bytes) / (1024.0 * 1024.0 * 1024.0)) : 0.0;
}


static bool g_prof_enabled() {
    static int v = -1;
    if (v < 0) { const char* e = std::getenv("M5X_PROFILE"); v = (e && e[0] == '1') ? 1 : 0; }
    return v == 1;
}
static double flush_and_time(M5xEngine* eng, __strong id<MTLCommandBuffer>& cb, __strong id<MTLComputeCommandEncoder>& enc) {
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    return ms;
}

int32_t m5x_forward(
    M5xEngine* eng,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t start_pos,
    bool return_all_logits,
    bool is_spec_verify,
    bool greedy_only,
    double* gpu_ms_out
) {
    if (!eng || M == 0 || M > eng->max_chunk || start_pos + M > eng->max_seq) return -1;
    std::memcpy([eng->tok_ids_buf contents], token_ids, M * sizeof(int32_t));

    const bool h32_dense = (eng->dense_quant == 2u);
    const bool h32_head  = (eng->head_quant == 2u);
    const uint32_t n_blocks = uint32_t(eng->blocks.size());

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
        static int use_ser = -1;
        if (use_ser < 0) { const char* s = std::getenv("M5X_SERIAL"); use_ser = (s && s[0] == '1') ? 1 : 0; }
        id<MTLComputeCommandEncoder> enc = use_ser ? [cb computeCommandEncoder] : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 0. Embedding -> 3 wide residual streams
        {
            m5x::WideParams wp{M, eng->D, eng->num_residuals, 0u, 0.0f, 0.0f, 0.0f, 0u};
            eng->mtl.set_pso(enc, m5x::PSO_embed_init_wide);
            eng->mtl.set_buf(enc, eng->tok_ids_buf, 0, 0);
            eng->mtl.set_buf(enc, eng->tok_embeddings, 0, 1);
            eng->mtl.set_buf(enc, eng->streams_buf, 0, 2);
            eng->mtl.set_bytes(enc, &wp, sizeof(wp), 3);
            eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
            eng->mtl.barrier(enc);
        }

        // Initial read for Block 0 (attn_norm + optional shortcut_moe_pre_norm)
        {
            const auto& b0 = eng->blocks[0];
            uint32_t flags = 4u | (h32_dense ? 16u : 0u);
            if (b0.spec.ffn_kind == 2) flags |= 8u | (h32_dense ? 32u : 0u);
            m5x::WideParams wp{M, eng->D, eng->num_residuals, flags, eng->norm_eps, eng->norm_eps, eng->wide_max_forget, 0u};
            eng->mtl.set_pso(enc, m5x::PSO_wide_write_read_norm);
            eng->mtl.set_buf(enc, eng->streams_buf, 0, 0);
            eng->mtl.set_buf(enc, eng->mixer_out, 0, 1);
            eng->mtl.set_buf(enc, eng->shared_out, 0, 2);
            eng->mtl.set_buf(enc, b0.attn_write_logit, 0, 3);
            eng->mtl.set_buf(enc, b0.attn_ret_logit, 0, 4);
            eng->mtl.set_buf(enc, b0.attn_read_logit, 0, 5);
            eng->mtl.set_buf(enc, b0.attn_norm, 0, 6);
            eng->mtl.set_buf(enc, eng->norm_a, 0, 7);
            eng->mtl.set_buf(enc, eng->norm_ah, 0, 8);
            eng->mtl.set_buf(enc, (b0.spec.ffn_kind == 2) ? b0.moe.shortcut_read_logit : b0.attn_read_logit, 0, 9);
            eng->mtl.set_buf(enc, (b0.spec.ffn_kind == 2) ? b0.moe.shortcut_pre_norm   : b0.attn_norm, 0, 10);
            eng->mtl.set_buf(enc, eng->norm_b, 0, 11);
            eng->mtl.set_buf(enc, eng->norm_bh, 0, 12);
            eng->mtl.set_bytes(enc, &wp, sizeof(wp), 13);
            eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
            eng->mtl.barrier(enc);
        }

        const bool do_prof = g_prof_enabled() && (M <= 12u);
        static int no_overlap_env = -1;
        if (no_overlap_env < 0) { const char* e = std::getenv("M5X_NO_OVERLAP"); no_overlap_env = (e && e[0] == '1') ? 1 : 0; }
        double t_wide=0, t_gdp_proj=0, t_gdp_state=0, t_dsa_proj=0, t_dsa_attn=0, t_dense_ffn=0, t_moe_dense=0, t_moe_w1=0, t_moe_w2=0, t_head=0;
        if (do_prof) t_wide += flush_and_time(eng, cb, enc);
        // Loop over all blocks (40 Nano / 52 Flash)
        for (uint32_t bi = 0; bi < n_blocks; ++bi) {
            const auto& blk = eng->blocks[bi];
            const bool sc_ov = (blk.spec.ffn_kind == 2) && (M <= 12u) && !do_prof && !no_overlap_env;
            int moe_done = 5; // 1=after w1, 2=after h32_mid, 3=after w2, 4=after norm, 5=after up (finished)
            auto advance_moe = [&]() {
                if (!sc_ov || moe_done >= 5) return;
                if (moe_done == 1) {
                    if (blk.moe.moe_mode != 0u) { eng->moe_stage_h32_mid(enc, blk.moe, M); moe_done = 2; return; }
                    moe_done = 2;
                }
                if (moe_done == 2) { eng->moe_stage_w2(enc, blk.moe, M); moe_done = 3; return; }
                if (moe_done == 3) { eng->moe_stage_norm(enc, blk.moe, M); moe_done = 4; return; }
                if (moe_done == 4) { eng->moe_stage_up(enc, blk.moe, eng->ffn_out, M); moe_done = 5; return; }
            };

            // --- MIXER (GDP or DSA) + Overlapped Shortcut Routed MoE! ---
            if (blk.spec.mixer_kind == 0) {
                const uint32_t gslot = uint32_t(blk.gdp_slot);
                const uint32_t row_stride = eng->gdp_conv_dim + eng->gdp_o_dim;

                // Slot 1: Stacked wqkv_gate + stacked w_decay_beta (+ Shortcut MoE gate_w & down_proj)
                eng->dispatch_dense(enc, blk.gdp_wqkv_gate, eng->norm_a, eng->norm_ah, eng->gdp_qkv_gate, M);
                eng->dispatch_bf16_small(enc, blk.gdp_w_decay_beta, eng->gdp_H * (1u + eng->gdp_hh), eng->D,
                                         eng->norm_a, eng->gdp_dec_beta, M);
                if (sc_ov) eng->moe_stage_prep(enc, blk.moe, eng->norm_b, eng->norm_bh, M);
                eng->mtl.barrier(enc);
                if (do_prof) t_gdp_proj += flush_and_time(eng, cb, enc);

                size_t conv_off = size_t(gslot) * 3u * eng->gdp_conv_dim * 2u;
                size_t cwin_off = size_t(gslot) * (3u + eng->max_spec_M) * eng->gdp_conv_dim * 2u;
                size_t s_off    = size_t(gslot) * eng->gdp_H * 64u * 128u * sizeof(float);
                size_t rk_off   = size_t(gslot) * eng->max_spec_M * eng->gdp_k_dim * sizeof(float);
                size_t rv_off   = size_t(gslot) * eng->max_spec_M * eng->gdp_v_dim * 2u;
                size_t rg_off   = size_t(gslot) * eng->max_spec_M * eng->gdp_H * sizeof(float);
                size_t rb_off   = size_t(gslot) * eng->max_spec_M * eng->gdp_H * eng->gdp_hh * sizeof(float);

                if (M <= 12u && eng->use_gdp_mega) {
                    // Layer-Wise Fused GDP Core Megakernel (conv1d+SiLU+decay_beta+Householder3+Mamba2RMSNorm+H32)!
                    // Eliminates 3 kernels + 2 full-chip barriers per GDP layer + all gdp_g/gdp_b/gdp_o DRAM traffic!
                    m5x::GdpFusedParams fp{
                        M, eng->gdp_H, eng->gdp_hh, eng->gdp_q_dim, eng->gdp_k_dim, eng->gdp_v_dim,
                        eng->gdp_conv_dim, row_stride,
                        1.0f / std::sqrt(float(eng->gdp_K)), eng->gdp_lb, eng->norm_eps,
                        eng->gdp_has_lb ? 1u : 0u, is_spec_verify ? 1u : 0u,
                        (blk.gdp_wo.mode == 2) ? 1u : 0u, eng->next_tree_b_slot, 0u
                    };
                    eng->mtl.set_pso(enc, m5x::PSO_gdp_fused_core_decode);
                    eng->mtl.set_buf(enc, eng->gdp_qkv_gate, 0, 0);
                    eng->mtl.set_buf(enc, blk.gdp_conv_w, 0, 1);
                    eng->mtl.set_buf(enc, eng->all_gdp_conv, conv_off, 2);
                    eng->mtl.set_buf(enc, eng->all_conv_win, cwin_off, 3);
                    eng->mtl.set_buf(enc, eng->gdp_dec_beta, 0, 4);
                    eng->mtl.set_buf(enc, blk.gdp_A_log, 0, 5);
                    eng->mtl.set_buf(enc, blk.gdp_dt_bias, 0, 6);
                    eng->mtl.set_buf(enc, eng->all_gdp_S, s_off, 7);
                    eng->mtl.set_buf(enc, blk.gdp_o_norm, 0, 8);
                    eng->mtl.set_buf(enc, eng->gdp_y_buf, 0, 9);
                    eng->mtl.set_buf(enc, eng->gdp_yh_buf, 0, 10);
                    eng->mtl.set_buf(enc, eng->all_rep_k, rk_off, 11);
                    eng->mtl.set_buf(enc, eng->all_rep_v, rv_off, 12);
                    eng->mtl.set_buf(enc, eng->all_rep_g, rg_off, 13);
                    eng->mtl.set_buf(enc, eng->all_rep_beta, rb_off, 14);
                    eng->mtl.set_bytes(enc, &fp, sizeof(fp), 15);
                    eng->mtl.disp_tg(enc, MTLSizeMake(eng->gdp_H, 1, 1), MTLSizeMake(256, 1, 1));
                    if (sc_ov) eng->moe_stage_route(enc, blk.moe, M, true);
                    eng->mtl.barrier(enc);
                    if (do_prof) t_gdp_state += flush_and_time(eng, cb, enc);

                    // Slot 3: GDP output projection wo (+ Shortcut MoE routed w1!)
                    eng->dispatch_dense(enc, blk.gdp_wo, eng->gdp_y_buf, eng->gdp_yh_buf, eng->mixer_out, M);
                    if (sc_ov) { eng->moe_stage_w1(enc, blk.moe, M); moe_done = 1; }
                    if (do_prof) t_gdp_proj += flush_and_time(eng, cb, enc);
                } else {
                    // Legacy multi-kernel GDP path (prefill M>=13 or M5X_NO_GDP_MEGA=1)
                    id<MTLBuffer> recur_qkv_in = eng->gdp_qkv_gate;
                    uint32_t recur_stride = row_stride;
                    if (M <= 12u || is_spec_verify) {
                        m5x::GdpConvParams cp{M, eng->gdp_conv_dim, eng->gdp_conv_k, is_spec_verify ? 1u : 0u};
                        eng->mtl.set_pso(enc, m5x::PSO_gdp_conv1d_silu_decode);
                        eng->mtl.set_buf(enc, eng->gdp_qkv_gate, 0, 0);
                        eng->mtl.set_buf(enc, blk.gdp_conv_w, 0, 1);
                        eng->mtl.set_buf(enc, eng->all_gdp_conv, conv_off, 2);
                        eng->mtl.set_buf(enc, eng->all_conv_win, cwin_off, 3);
                        eng->mtl.set_bytes(enc, &cp, sizeof(cp), 4);
                        eng->mtl.set_bytes(enc, &row_stride, sizeof(uint32_t), 5);
                        eng->mtl.disp_tg(enc, MTLSizeMake((eng->gdp_conv_dim + 127u) / 128u, 1, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        m5x::GdpConvParams cp{M, eng->gdp_conv_dim, eng->gdp_conv_k, 0u};
                        eng->mtl.set_pso(enc, m5x::PSO_gdp_conv1d_silu_prefill);
                        eng->mtl.set_buf(enc, eng->gdp_qkv_gate, 0, 0);
                        eng->mtl.set_buf(enc, eng->gdp_qkv_conv, 0, 1);
                        eng->mtl.set_buf(enc, blk.gdp_conv_w, 0, 2);
                        eng->mtl.set_buf(enc, eng->all_gdp_conv, conv_off, 3);
                        eng->mtl.set_bytes(enc, &cp, sizeof(cp), 4);
                        eng->mtl.set_bytes(enc, &row_stride, sizeof(uint32_t), 5);
                        eng->mtl.disp_tg(enc, MTLSizeMake((eng->gdp_conv_dim + 127u) / 128u, (M + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
                        eng->mtl.barrier(enc);

                        eng->mtl.set_pso(enc, m5x::PSO_gdp_conv1d_save_state);
                        eng->mtl.set_buf(enc, eng->gdp_qkv_gate, 0, 0);
                        eng->mtl.set_buf(enc, eng->all_gdp_conv, conv_off, 1);
                        eng->mtl.set_bytes(enc, &cp, sizeof(cp), 2);
                        eng->mtl.set_bytes(enc, &row_stride, sizeof(uint32_t), 3);
                        eng->mtl.disp_tg(enc, MTLSizeMake((eng->gdp_conv_dim + 127u) / 128u, 1, 1), MTLSizeMake(128, 1, 1));
                        recur_qkv_in = eng->gdp_qkv_conv;
                        recur_stride = eng->gdp_conv_dim;
                    }
                    {
                        m5x::GdpDecayParams dp{M, eng->gdp_H, eng->gdp_hh, eng->gdp_has_lb ? 1u : 0u, eng->gdp_lb, 0u};
                        eng->mtl.set_pso(enc, m5x::PSO_gdp_decay_beta);
                        eng->mtl.set_buf(enc, eng->gdp_dec_beta, 0, 0);
                        eng->mtl.set_buf(enc, blk.gdp_A_log, 0, 1);
                        eng->mtl.set_buf(enc, blk.gdp_dt_bias, 0, 2);
                        eng->mtl.set_buf(enc, eng->gdp_g_buf, 0, 3);
                        eng->mtl.set_buf(enc, eng->gdp_b_buf, 0, 4);
                        eng->mtl.set_bytes(enc, &dp, sizeof(dp), 5);
                        eng->mtl.disp_tg(enc, MTLSizeMake((M * eng->gdp_H + 127u) / 128u, 1, 1), MTLSizeMake(128, 1, 1));
                    }
                    if (sc_ov) eng->moe_stage_route(enc, blk.moe, M, true);
                    eng->mtl.barrier(enc);

                    {
                        m5x::GdpRecurParams rp{
                            M, eng->gdp_H, eng->gdp_K, eng->gdp_V, eng->gdp_hh,
                            eng->gdp_q_dim, eng->gdp_k_dim, eng->gdp_v_dim,
                            is_spec_verify ? 1u : 0u,
                            1.0f / std::sqrt(float(eng->gdp_K)), 0u, 0u
                        };
                        eng->mtl.set_pso(enc, m5x::PSO_gdp_recurrence);
                        eng->mtl.set_buf(enc, recur_qkv_in, 0, 0);
                        eng->mtl.set_buf(enc, eng->gdp_g_buf, 0, 1);
                        eng->mtl.set_buf(enc, eng->gdp_b_buf, 0, 2);
                        eng->mtl.set_buf(enc, eng->all_gdp_S, s_off, 3);
                        eng->mtl.set_buf(enc, eng->gdp_o_buf, 0, 4);
                        eng->mtl.set_buf(enc, eng->all_rep_k, rk_off, 5);
                        eng->mtl.set_buf(enc, eng->all_rep_v, rv_off, 6);
                        eng->mtl.set_buf(enc, eng->all_rep_g, rg_off, 7);
                        eng->mtl.set_buf(enc, eng->all_rep_beta, rb_off, 8);
                        eng->mtl.set_bytes(enc, &rp, sizeof(rp), 9);
                        eng->mtl.set_bytes(enc, &recur_stride, sizeof(uint32_t), 10);
                        eng->mtl.disp_tg(enc, MTLSizeMake(eng->gdp_H, 4, 1), MTLSizeMake(128, 1, 1));
                    }
                    if (sc_ov) { eng->moe_stage_w1(enc, blk.moe, M); moe_done = 1; }
                    eng->mtl.barrier(enc);

                    {
                        m5x::GdpONormParams onp{M, eng->gdp_H, eng->gdp_V, eng->norm_eps, (blk.gdp_wo.mode == 2) ? 1u : 0u, 0u};
                        uint32_t gi[2] = {eng->gdp_conv_dim, row_stride};
                        eng->mtl.set_pso(enc, m5x::PSO_gdp_o_norm_mamba2);
                        eng->mtl.set_buf(enc, eng->gdp_o_buf, 0, 0);
                        eng->mtl.set_buf(enc, eng->gdp_qkv_gate, 0, 1);
                        eng->mtl.set_buf(enc, blk.gdp_o_norm, 0, 2);
                        eng->mtl.set_buf(enc, eng->gdp_y_buf, 0, 3);
                        eng->mtl.set_buf(enc, eng->gdp_yh_buf, 0, 4);
                        eng->mtl.set_bytes(enc, &onp, sizeof(onp), 5);
                        eng->mtl.set_bytes(enc, gi, sizeof(gi), 6);
                        eng->mtl.disp_tg(enc, MTLSizeMake((eng->gdp_H + 7u) / 8u, M, 1), MTLSizeMake(128, 1, 1));
                    }
                    advance_moe();
                    eng->mtl.barrier(enc);

                    if (do_prof) t_gdp_state += flush_and_time(eng, cb, enc);
                    eng->dispatch_dense(enc, blk.gdp_wo, eng->gdp_y_buf, eng->gdp_yh_buf, eng->mixer_out, M);
                    advance_moe();
                    if (do_prof) t_gdp_proj += flush_and_time(eng, cb, enc);
                }
            } else {
                // DSA Sparse MQA (+ optional overlapped Shortcut Routed MoE!)
                eng->encode_dsa(
                    enc, blk.dsa_wqkv, blk.dsa_wo, blk.spec.has_indexer,
                    blk.idx_q_norm_w, blk.idx_q_norm_b, blk.idx_wq_b,
                    blk.idx_wk_w, blk.idx_k_norm_w, blk.idx_k_norm_b,
                    eng->dsa_kv[blk.dsa_slot],
                    eng->norm_a, eng->norm_ah, eng->mixer_out, M, start_pos,
                    sc_ov ? &blk.moe : nullptr, eng->norm_b, eng->norm_bh, true
                );
                if (sc_ov) moe_done = (blk.moe.moe_mode != 0u) ? 3 : 4;
                if (do_prof) t_dsa_attn += flush_and_time(eng, cb, enc);
            }
            eng->mtl.barrier(enc);

            // --- FFN (None, Dense, or Shortcut MoE) + Fused Wide Residual Write/Next-Read ---
            id<MTLBuffer> final_write_logit = blk.attn_write_logit;
            id<MTLBuffer> final_ret_logit   = blk.attn_ret_logit;
            id<MTLBuffer> final_upd1        = eng->mixer_out;
            bool final_has_extra = false;

            if (blk.spec.ffn_kind != 0) {
                // Write mixer_out to streams + read ffn_norm -> norm_a/norm_ah (+ next overlapped MoE stage!)
                uint32_t wflags = 1u | 4u | (h32_dense ? 16u : 0u);
                m5x::WideParams wp{M, eng->D, eng->num_residuals, wflags, eng->norm_eps, eng->norm_eps, eng->wide_max_forget, 0u};
                eng->mtl.set_pso(enc, m5x::PSO_wide_write_read_norm);
                eng->mtl.set_buf(enc, eng->streams_buf, 0, 0);
                eng->mtl.set_buf(enc, eng->mixer_out, 0, 1);
                eng->mtl.set_buf(enc, eng->shared_out, 0, 2);
                eng->mtl.set_buf(enc, blk.attn_write_logit, 0, 3);
                eng->mtl.set_buf(enc, blk.attn_ret_logit, 0, 4);
                eng->mtl.set_buf(enc, blk.ffn_read_logit, 0, 5);
                eng->mtl.set_buf(enc, blk.ffn_norm, 0, 6);
                eng->mtl.set_buf(enc, eng->norm_a, 0, 7);
                eng->mtl.set_buf(enc, eng->norm_ah, 0, 8);
                eng->mtl.set_buf(enc, blk.ffn_read_logit, 0, 9);
                eng->mtl.set_buf(enc, blk.ffn_norm, 0, 10);
                eng->mtl.set_buf(enc, eng->norm_a, 0, 11);
                eng->mtl.set_buf(enc, eng->norm_ah, 0, 12);
                eng->mtl.set_bytes(enc, &wp, sizeof(wp), 13);
                eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
                advance_moe();
                eng->mtl.barrier(enc);

                if (blk.spec.ffn_kind == 1) {
                    // Dense Clamped ReLU^2 FFN (fused w1+relu2 for Q8_0 or QH4 N>=8192!)
                    eng->dispatch_dense_relu2(enc, blk.dense_w1, blk.dense_w2.mode, eng->norm_a, eng->norm_ah, eng->dense_mid, eng->dense_mid_h, M);
                    eng->mtl.barrier(enc);
                    eng->dispatch_dense(enc, blk.dense_w2, eng->dense_mid, eng->dense_mid_h, eng->ffn_out, M);
                    eng->mtl.barrier(enc);

                    final_write_logit = blk.ffn_write_logit;
                    final_ret_logit   = blk.ffn_ret_logit;
                    final_upd1        = eng->ffn_out;
                } else if (sc_ov) {
                    const bool f_sh = eng->can_fuse_w1_relu2(blk.moe.shared_w1, blk.moe.shared_w2.mode, M);
                    if (f_sh) {
                        eng->dispatch_dense_relu2(enc, blk.moe.shared_w1, blk.moe.shared_w2.mode, eng->norm_a, eng->norm_ah, eng->dense_mid, eng->dense_mid_h, M);
                        advance_moe();
                        eng->mtl.barrier(enc);
                    } else {
                        eng->dispatch_dense(enc, blk.moe.shared_w1, eng->norm_a, eng->norm_ah, eng->dense_mid, M);
                        advance_moe();
                        eng->mtl.barrier(enc);
                        uint32_t numel = M * eng->moe_H;
                        m5x::ClampRelu2Params cp{numel, eng->relu2_clamp, 1.0f / eng->relu2_clamp, (blk.moe.shared_w2.mode == 2) ? 1u : 0u};
                        eng->mtl.set_pso(enc, m5x::PSO_clamped_relu2_bf16);
                        eng->mtl.set_buf(enc, eng->dense_mid, 0, 0);
                        eng->mtl.set_buf(enc, eng->dense_mid_h, 0, 1);
                        eng->mtl.set_bytes(enc, &cp, sizeof(cp), 2);
                        eng->mtl.disp_tg(enc, MTLSizeMake((numel + 511u) / 512u, 1, 1), MTLSizeMake(128, 1, 1));
                        advance_moe();
                        eng->mtl.barrier(enc);
                    }
                    eng->dispatch_dense(enc, blk.moe.shared_w2, eng->dense_mid, eng->dense_mid_h, eng->shared_out, M);
                    advance_moe();
                    eng->mtl.barrier(enc);
                    while (moe_done < 5) { advance_moe(); eng->mtl.barrier(enc); }

                    final_write_logit = blk.ffn_write_logit;
                    final_ret_logit   = blk.ffn_ret_logit;
                    final_upd1        = eng->ffn_out;
                    final_has_extra   = true;
                } else {
                    // Shortcut Latent MoE non-overlapped path (prefill M>=13 or profiling)
                    eng->encode_moe(
                        enc, blk.moe,
                        eng->norm_b, eng->norm_bh,
                        eng->norm_a, eng->norm_ah,
                        eng->ffn_out, eng->shared_out,
                        M, true
                    );
                    eng->mtl.barrier(enc);

                    final_write_logit = blk.ffn_write_logit;
                    final_ret_logit   = blk.ffn_ret_logit;
                    final_upd1        = eng->ffn_out;
                    final_has_extra   = true;
                }
                if (do_prof) t_moe_w1 += flush_and_time(eng, cb, enc);
            }

            // Fuse end-of-block wide write with NEXT block's read(s) (or final readout on last block!)
            if (bi + 1 < n_blocks) {
                const auto& nxt = eng->blocks[bi + 1];
                uint32_t flags = 1u | (final_has_extra ? 2u : 0u) | 4u | (h32_dense ? 16u : 0u);
                if (nxt.spec.ffn_kind == 2) flags |= 8u | (h32_dense ? 32u : 0u);
                m5x::WideParams wp{M, eng->D, eng->num_residuals, flags, eng->norm_eps, eng->norm_eps, eng->wide_max_forget, 0u};
                eng->mtl.set_pso(enc, m5x::PSO_wide_write_read_norm);
                eng->mtl.set_buf(enc, eng->streams_buf, 0, 0);
                eng->mtl.set_buf(enc, final_upd1, 0, 1);
                eng->mtl.set_buf(enc, eng->shared_out, 0, 2);
                eng->mtl.set_buf(enc, final_write_logit, 0, 3);
                eng->mtl.set_buf(enc, final_ret_logit, 0, 4);
                eng->mtl.set_buf(enc, nxt.attn_read_logit, 0, 5);
                eng->mtl.set_buf(enc, nxt.attn_norm, 0, 6);
                eng->mtl.set_buf(enc, eng->norm_a, 0, 7);
                eng->mtl.set_buf(enc, eng->norm_ah, 0, 8);
                eng->mtl.set_buf(enc, (nxt.spec.ffn_kind == 2) ? nxt.moe.shortcut_read_logit : nxt.attn_read_logit, 0, 9);
                eng->mtl.set_buf(enc, (nxt.spec.ffn_kind == 2) ? nxt.moe.shortcut_pre_norm   : nxt.attn_norm, 0, 10);
                eng->mtl.set_buf(enc, eng->norm_b, 0, 11);
                eng->mtl.set_buf(enc, eng->norm_bh, 0, 12);
                eng->mtl.set_bytes(enc, &wp, sizeof(wp), 13);
                eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
                eng->mtl.barrier(enc);
            } else {
                // Final block -> fuse write + wide_residual_readout + final_norm -> last_hidden (& norm_ah for QH4 head!)
                uint32_t flags = 1u | (final_has_extra ? 2u : 0u) | 4u | (h32_head ? 16u : 0u);
                m5x::WideParams wp{M, eng->D, eng->num_residuals, flags, eng->norm_eps, eng->norm_eps, eng->wide_max_forget, 0u};
                eng->mtl.set_pso(enc, m5x::PSO_wide_write_read_norm);
                eng->mtl.set_buf(enc, eng->streams_buf, 0, 0);
                eng->mtl.set_buf(enc, final_upd1, 0, 1);
                eng->mtl.set_buf(enc, eng->shared_out, 0, 2);
                eng->mtl.set_buf(enc, final_write_logit, 0, 3);
                eng->mtl.set_buf(enc, final_ret_logit, 0, 4);
                eng->mtl.set_buf(enc, eng->wide_readout_logit, 0, 5);
                eng->mtl.set_buf(enc, eng->final_norm, 0, 6);
                eng->mtl.set_buf(enc, eng->last_hidden, 0, 7);
                eng->mtl.set_buf(enc, eng->norm_ah, 0, 8);
                eng->mtl.set_buf(enc, eng->wide_readout_logit, 0, 9);
                eng->mtl.set_buf(enc, eng->final_norm, 0, 10);
                eng->mtl.set_buf(enc, eng->last_hidden, 0, 11);
                eng->mtl.set_buf(enc, eng->norm_ah, 0, 12);
                eng->mtl.set_bytes(enc, &wp, sizeof(wp), 13);
                eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
                eng->mtl.barrier(enc);
            }
            if (do_prof) t_moe_dense += flush_and_time(eng, cb, enc);
        }

        // LM Head (last 1 token or all M<=32 tokens for wide speculative verification!)
        uint32_t M_logits = (return_all_logits && M <= eng->max_spec_M) ? M : 1u;
        uint32_t h_off = (M_logits == 1u) ? (M - 1u) : 0u;
        for (uint32_t m0 = 0u; m0 < M_logits; m0 += 12u) {
            uint32_t mc = std::min<uint32_t>(12u, M_logits - m0);
            if (m0 > 0u) eng->mtl.barrier(enc);
            eng->encode_lm_head(enc, eng->lm_head, eng->last_hidden, eng->norm_ah,
                                mc, h_off + m0, greedy_only, start_pos + h_off + m0 + 1u, m0);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        double tail_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        if (do_prof) {
            t_head += tail_ms;
            double t_ffn = t_moe_w1 + t_moe_dense;
            double tot = t_wide + t_gdp_proj + t_gdp_state + t_dsa_attn + t_ffn + t_head;
            static int pcnt = 0;
            if (start_pos > 0 && ++pcnt <= 8) {
                fprintf(stderr, "[prof M=%u pos=%u] total=%.2fms | wide=%.2f gdp_proj=%.2f gdp_state=%.2f dsa=%.2f ffn+moe=%.2f head=%.2f\n",
                        M, start_pos, tot, t_wide, t_gdp_proj, t_gdp_state, t_dsa_attn, t_ffn, t_head);
            }
        }
        static int log_raw = -1;
        if (log_raw < 0) { const char* s = std::getenv("M5X_LOG_RAW"); log_raw = (s && s[0] == '1') ? 1 : 0; }
        if (log_raw && !do_prof && start_pos > 0 && M <= 12u) {
            static int rc = 0;
            if (++rc <= 12) fprintf(stderr, "[raw M=%u pos=%u spec=%d] gpu=%.2fms\n", M, start_pos, (int)is_spec_verify, tail_ms);
        }
        if (gpu_ms_out) {
            *gpu_ms_out = tail_ms;
        }
    }

    eng->next_tree_b_slot = 0u;
    const int32_t* ids = (const int32_t*)[eng->argmax_id_buf contents];
    uint32_t last_slot = (return_all_logits && M <= eng->max_spec_M) ? (M - 1u) : 0u;
    return ids[last_slot];
}

void m5x_commit_spec(M5xEngine* eng, uint32_t n_keep) {
    if (!eng || n_keep == 0 || eng->n_gdp_layers == 0) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        m5x::GdpCommitParams cp{
            eng->n_gdp_layers, n_keep, eng->gdp_H, eng->gdp_K, eng->gdp_V, eng->gdp_hh,
            eng->gdp_conv_dim, eng->gdp_conv_k, eng->max_spec_M, 0u, 0u, 0u
        };
        eng->mtl.set_pso(enc, m5x::PSO_gdp_replay_commit_ssm);
        eng->mtl.set_buf(enc, eng->all_gdp_S, 0, 0);
        eng->mtl.set_buf(enc, eng->all_rep_k, 0, 1);
        eng->mtl.set_buf(enc, eng->all_rep_v, 0, 2);
        eng->mtl.set_buf(enc, eng->all_rep_g, 0, 3);
        eng->mtl.set_buf(enc, eng->all_rep_beta, 0, 4);
        eng->mtl.set_bytes(enc, &cp, sizeof(cp), 5);
        eng->mtl.disp_tg(enc, MTLSizeMake(eng->gdp_H, 4, eng->n_gdp_layers), MTLSizeMake(128, 1, 1));

        eng->mtl.set_pso(enc, m5x::PSO_gdp_replay_commit_conv);
        eng->mtl.set_buf(enc, eng->all_gdp_conv, 0, 0);
        eng->mtl.set_buf(enc, eng->all_conv_win, 0, 1);
        eng->mtl.set_bytes(enc, &cp, sizeof(cp), 2);
        eng->mtl.disp_tg(enc, MTLSizeMake((eng->gdp_conv_dim + 127u) / 128u, eng->n_gdp_layers, 1), MTLSizeMake(128, 1, 1));

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

static void encode_mtp_layer(
    M5xEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> tok_buf,
    id<MTLBuffer> h_in,
    id<MTLBuffer> h_out,
    id<MTLBuffer> h_out_h32,
    uint32_t M,
    uint32_t start_pos,
    bool h32_for_head,
    bool kv_only = false,
    uint32_t reuse_extra_k = 0u
) {
    const auto& mtp = eng->mtp;
    const bool h32_d = (eng->dense_quant == 2u);

    // 1. Concat [RMSNorm(embed(tok), norm_e), RMSNorm(h_in, norm_h)] -> mtp_cat
    {
        m5x::NormParams np{M, eng->D, eng->norm_eps, h32_d ? 1u : 0u};
        eng->mtl.set_pso(enc, m5x::PSO_mtp_concat_norm);
        eng->mtl.set_buf(enc, tok_buf, 0, 0);
        eng->mtl.set_buf(enc, eng->tok_embeddings, 0, 1);
        eng->mtl.set_buf(enc, h_in, 0, 2);
        eng->mtl.set_buf(enc, mtp.norm_e, 0, 3);
        eng->mtl.set_buf(enc, mtp.norm_h, 0, 4);
        eng->mtl.set_buf(enc, eng->mtp_cat, 0, 5);
        eng->mtl.set_buf(enc, eng->mtp_cath, 0, 6);
        eng->mtl.set_bytes(enc, &np, sizeof(np), 7);
        eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        eng->mtl.barrier(enc);
    }

    // 2. mtp_linear (2*D -> D) -> mtp_res
    eng->dispatch_dense(enc, mtp.mtp_linear, eng->mtp_cat, eng->mtp_cath, eng->mtp_res, M);
    eng->mtl.barrier(enc);

    // 3. input_layernorm (and optional shortcut_moe_pre_norm BEFORE attention!)
    {
        m5x::NormParams np{M, eng->D, eng->norm_eps, h32_d ? 1u : 0u};
        eng->mtl.set_pso(enc, m5x::PSO_rmsnorm_bf16);
        eng->mtl.set_buf(enc, eng->mtp_res, 0, 0);
        eng->mtl.set_buf(enc, mtp.attn_norm, 0, 1);
        eng->mtl.set_buf(enc, eng->norm_a, 0, 2);
        eng->mtl.set_buf(enc, eng->norm_ah, 0, 3);
        eng->mtl.set_bytes(enc, &np, sizeof(np), 4);
        eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));

        if (mtp.has_shortcut && !kv_only) {
            eng->mtl.set_pso(enc, m5x::PSO_rmsnorm_bf16);
            eng->mtl.set_buf(enc, eng->mtp_res, 0, 0);
            eng->mtl.set_buf(enc, mtp.moe.shortcut_pre_norm, 0, 1);
            eng->mtl.set_buf(enc, eng->norm_b, 0, 2);
            eng->mtl.set_buf(enc, eng->norm_bh, 0, 3);
            eng->mtl.set_bytes(enc, &np, sizeof(np), 4);
            eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        }
        eng->mtl.barrier(enc);
    }

    // 4. MTP SparseMQA Attention (kv_only skips attn + wo + 512-expert MoE!)
    eng->encode_dsa(
        enc, mtp.dsa_wqkv, mtp.dsa_wo, true,
        mtp.idx_q_norm_w, mtp.idx_q_norm_b, mtp.idx_wq_b,
        mtp.idx_wk_w, mtp.idx_k_norm_w, mtp.idx_k_norm_b,
        eng->mtp_kv, eng->norm_a, eng->norm_ah, eng->mixer_out, M, start_pos,
        nullptr, nil, nil, false, kv_only, reuse_extra_k
    );
    if (kv_only) return;
    eng->mtl.barrier(enc);

    // 5. Residual add + post_attention_layernorm -> norm_a/norm_ah
    {
        m5x::NormParams np{M, eng->D, eng->norm_eps, h32_d ? 1u : 0u};
        eng->mtl.set_pso(enc, m5x::PSO_rmsnorm_add_bf16);
        eng->mtl.set_buf(enc, eng->mtp_res, 0, 0);
        eng->mtl.set_buf(enc, eng->mixer_out, 0, 1);
        eng->mtl.set_buf(enc, eng->shared_out, 0, 2);
        eng->mtl.set_buf(enc, mtp.ffn_norm, 0, 3);
        eng->mtl.set_buf(enc, eng->norm_a, 0, 4);
        eng->mtl.set_buf(enc, eng->norm_ah, 0, 5);
        eng->mtl.set_bytes(enc, &np, sizeof(np), 6);
        eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        eng->mtl.barrier(enc);
    }

    // 6. MTP Latent MoE (shortcut on Nano, non-shortcut on Flash; NO Swift pruning!)
    id<MTLBuffer> r_in  = mtp.has_shortcut ? eng->norm_b  : eng->norm_a;
    id<MTLBuffer> r_inh = mtp.has_shortcut ? eng->norm_bh : eng->norm_ah;
    eng->encode_moe(enc, mtp.moe, r_in, r_inh, eng->norm_a, eng->norm_ah, eng->ffn_out, eng->shared_out, M, false);
    eng->mtl.barrier(enc);

    // 7. Final residual add (ffn_out + shared_out) + mtp_norm -> h_out (& h_out_h32)
    {
        uint32_t fl = 2u | (h32_for_head ? 1u : 0u);
        m5x::NormParams np{M, eng->D, eng->norm_eps, fl};
        eng->mtl.set_pso(enc, m5x::PSO_rmsnorm_add_bf16);
        eng->mtl.set_buf(enc, eng->mtp_res, 0, 0);
        eng->mtl.set_buf(enc, eng->ffn_out, 0, 1);
        eng->mtl.set_buf(enc, eng->shared_out, 0, 2);
        eng->mtl.set_buf(enc, mtp.norm_out, 0, 3);
        eng->mtl.set_buf(enc, h_out, 0, 4);
        eng->mtl.set_buf(enc, h_out_h32, 0, 5);
        eng->mtl.set_bytes(enc, &np, sizeof(np), 6);
        eng->mtl.disp_tg(enc, MTLSizeMake(M, 1, 1), MTLSizeMake(256, 1, 1));
        eng->mtl.barrier(enc);
    }
}

void m5x_mtp_ingest(M5xEngine* eng, const int32_t* next_tokens, uint32_t n_toks, uint32_t start_pos) {
    if (!eng || !eng->mtp.loaded || n_toks == 0 || start_pos + n_toks > eng->max_seq) return;
    std::memcpy([eng->mtp_tok_buf contents], next_tokens, n_toks * sizeof(int32_t));
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_mtp_layer(eng, enc, eng->mtp_tok_buf, eng->last_hidden, eng->norm_a, eng->norm_ah, n_toks, start_pos, false, true);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

static void encode_gpu_chained_mtp_steps(
    M5xEngine* eng,
    id<MTLComputeCommandEncoder> enc,
    const m5x::DenseWeight& head,
    bool use_sl,
    uint32_t start_pos,
    uint32_t k_steps
) {
    const uint32_t n_tgs = (head.N + 15u) / 16u;
    m5x::GemmParams hp{1u, head.N, eng->D, 0u};
    id<MTLBuffer> sl_buf = use_sl ? eng->mtp.shortlist_ids_gpu : eng->mtp_chain_tok;

    static float g_early_tau = [](){ const char* e = std::getenv("M5X_DRAFT_TAU"); return e ? std::strtof(e, nullptr) : 0.0f; }();
    uint32_t* st = (uint32_t*)[eng->mtp_state_buf contents];
    st[0] = n_tgs; st[1] = 1u; st[2] = 1u; st[3] = 1u;
    float one = 1.0f; std::memcpy(&st[4], &one, 4);
    std::memcpy(&st[5], &g_early_tau, 4);

    const bool step0_sparse = (start_pos + 1u > eng->dsa_topk);
    const bool use_gumbel = eng->gumbel_active;

    for (uint32_t step = 0; step < k_steps; ++step) {
        if (start_pos + step >= eng->max_seq) break;
        uint32_t reuse_k = (step0_sparse && step > 0u) ? step : 0u;
        encode_mtp_layer(eng, enc, eng->mtp_chain_tok, eng->mtp_h_cur, eng->mtp_h_cur, eng->norm_ah, 1u, start_pos + step, true, false, reuse_k);

        if (use_gumbel) {
            eng->mtl.set_pso(enc, m5x::PSO_qh4_head_m1);
            eng->mtl.set_buf(enc, eng->norm_ah, 0, 0);
            eng->mtl.set_buf(enc, head.w, 0, 1);
            eng->mtl.set_buf(enc, head.s, 0, 2);
            eng->mtl.set_buf(enc, eng->logits_buf, 0, 3);
            eng->mtl.set_bytes(enc, &hp, sizeof(hp), 4);
            if (step == 0u) eng->mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
            else            eng->mtl.disp_ind(enc, eng->mtp_state_buf, 0, MTLSizeMake(128, 1, 1));
            eng->mtl.barrier(enc);

            m5x::GumbelParams gp{head.N, step, eng->gumbel_inv_T, eng->gumbel_minp_delta,
                                 eng->gumbel_seed_lo, eng->gumbel_seed_hi, start_pos + 2u, use_sl ? 1u : 0u};
            eng->mtl.set_pso(enc, m5x::PSO_mtp_sample_gumbel_minp);
            eng->mtl.set_buf(enc, eng->logits_buf,     0, 0);
            eng->mtl.set_buf(enc, sl_buf,              0, 1);
            eng->mtl.set_buf(enc, eng->draft_ids_buf,  0, 2);
            eng->mtl.set_buf(enc, eng->draft_conf_buf, 0, 3);
            eng->mtl.set_buf(enc, eng->mtp_chain_tok,  0, 4);
            eng->mtl.set_buf(enc, eng->mtp_state_buf,  0, 5);
            eng->mtl.set_bytes(enc, &gp, sizeof(gp), 6);
            eng->mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            eng->mtl.set_pso(enc, m5x::PSO_qh4_head_argmax_conf_m1);
            eng->mtl.set_buf(enc, eng->norm_ah, 0, 0);
            eng->mtl.set_buf(enc, head.w, 0, 1);
            eng->mtl.set_buf(enc, head.s, 0, 2);
            eng->mtl.set_buf(enc, eng->tg_vals_buf, 0, 3);
            eng->mtl.set_buf(enc, eng->tg_idxs_buf, 0, 4);
            eng->mtl.set_buf(enc, eng->tg_lse_buf,  0, 5);
            eng->mtl.set_bytes(enc, &hp, sizeof(hp), 6);
            if (step == 0u) eng->mtl.disp_tg(enc, MTLSizeMake(n_tgs, 1, 1), MTLSizeMake(128, 1, 1));
            else            eng->mtl.disp_ind(enc, eng->mtp_state_buf, 0, MTLSizeMake(128, 1, 1));
            eng->mtl.barrier(enc);

            uint32_t rp[4] = {n_tgs, use_sl ? 1u : 0u, step, 0u};
            eng->mtl.set_pso(enc, m5x::PSO_reduce_tg_argmax_conf);
            eng->mtl.set_buf(enc, eng->tg_vals_buf, 0, 0);
            eng->mtl.set_buf(enc, eng->tg_idxs_buf, 0, 1);
            eng->mtl.set_buf(enc, eng->tg_lse_buf,  0, 2);
            eng->mtl.set_buf(enc, sl_buf,           0, 3);
            eng->mtl.set_buf(enc, eng->draft_ids_buf,  0, 4);
            eng->mtl.set_buf(enc, eng->draft_conf_buf, 0, 5);
            eng->mtl.set_buf(enc, eng->mtp_chain_tok,  0, 6);
            eng->mtl.set_buf(enc, eng->mtp_state_buf,  0, 7);
            eng->mtl.set_bytes(enc, rp, sizeof(rp), 8);
            eng->mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (step + 1u < k_steps) eng->mtl.barrier(enc);
    }
}

void m5x_mtp_draft(
    M5xEngine* eng,
    int32_t last_tok,
    uint32_t start_pos,
    uint32_t k_steps,
    bool use_shortlist,
    int32_t* out_drafts,
    float* out_conf,
    double* gpu_ms_out
) {
    if (!eng || !eng->mtp.loaded || k_steps == 0) return;
    k_steps = std::min<uint32_t>(k_steps, 12u);
    const bool use_sl = use_shortlist && (eng->mtp.shortlist_len > 0);
    const m5x::DenseWeight& head = use_sl ? eng->mtp.shortlist_head : eng->lm_head;

    if (head.mode == 2u) {
        // Fast path: ALL k_steps chained ON GPU in ONE single Metal command buffer!
        *(int32_t*)[eng->mtp_chain_tok contents] = last_tok;
        double gpu_ms = 0.0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_gpu_chained_mtp_steps(eng, enc, head, use_sl, start_pos, k_steps);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }
        const int32_t* ids = (const int32_t*)[eng->draft_ids_buf contents];
        const float*   cfs = (const float*)[eng->draft_conf_buf contents];
        for (uint32_t s = 0; s < k_steps; ++s) {
            out_drafts[s] = ids[s];
            if (out_conf) out_conf[s] = cfs[s];
        }
        if (gpu_ms_out) *gpu_ms_out = gpu_ms;
        return;
    }

    // Fallback (BF16/Q8 full-vocab draft head): step-by-step
    ((int32_t*)[eng->draft_ids_buf contents])[12] = -1;
    ((float*)[eng->draft_conf_buf contents])[12] = 100.0f;
    const bool h32_h = (head.mode == 2u);
    double total_gpu_ms = 0.0;
    int32_t cur_tok = last_tok;
    for (uint32_t step = 0; step < k_steps; ++step) {
        if (start_pos + step >= eng->max_seq) break;
        *(int32_t*)[eng->mtp_tok_buf contents] = cur_tok;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_mtp_layer(eng, enc, eng->mtp_tok_buf, eng->mtp_h_cur, eng->mtp_h_cur, eng->norm_ah, 1u, start_pos + step, h32_h);
            eng->encode_lm_head(enc, head, eng->mtp_h_cur, eng->norm_ah, 1u, 0u, true);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            total_gpu_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        }
        int32_t raw_id = *(const int32_t*)[eng->argmax_id_buf contents];
        int32_t mapped = use_sl ? eng->mtp.shortlist_ids[uint32_t(raw_id)] : raw_id;
        out_drafts[step] = mapped;
        if (out_conf) out_conf[step] = 0.75f;
        cur_tok = mapped;
    }
    if (gpu_ms_out) *gpu_ms_out = total_gpu_ms;
}

void m5x_commit_and_draft_mtp(
    M5xEngine* eng,
    uint32_t n_keep,
    const int32_t* accepted_drafts,
    uint32_t n_acc_drafts,
    uint32_t cur_pos,
    int32_t next_tok,
    uint32_t k_steps,
    bool use_shortlist,
    int32_t* out_drafts,
    float* out_conf,
    double* gpu_ms_out
) {
    if (!eng || n_keep == 0) return;
    k_steps = std::min<uint32_t>(k_steps, 12u);
    const bool use_sl = use_shortlist && (eng->mtp.shortlist_len > 0);
    const m5x::DenseWeight& head = use_sl ? eng->mtp.shortlist_head : eng->lm_head;
    const bool can_chain_gpu = eng->mtp.loaded && (k_steps > 0) && (head.mode == 2u);

    if (n_acc_drafts > 0 && eng->mtp.loaded && accepted_drafts) {
        std::memcpy([eng->mtp_tok_buf contents], accepted_drafts, n_acc_drafts * sizeof(int32_t));
    }
    if (can_chain_gpu) {
        *(int32_t*)[eng->mtp_chain_tok contents] = next_tok;
    }
    const bool branch_b = eng->next_commit_branch_b;
    eng->next_commit_branch_b = false;
    if (branch_b && cur_pos + 3u < eng->max_seq) {
        const size_t k_row = eng->kv_k_row_bytes();
        const size_t v_row = eng->kv_v_row_bytes();
        const size_t idx_row = eng->kv_idx_row_bytes();
        const size_t k_sc = eng->kv_k_sc_elems();
        const size_t v_sc = eng->kv_v_sc_elems();
        const size_t i_sc = eng->kv_idx_sc_elems();
        for (uint32_t i = 0; i < eng->n_dsa_layers; ++i) {
            uint8_t* kp = (uint8_t*)[eng->dsa_kv[i].k_cache contents];
            uint8_t* vp = (uint8_t*)[eng->dsa_kv[i].v_cache contents];
            uint8_t* ip = (uint8_t*)[eng->dsa_kv[i].idx_k_cache contents];
            std::memcpy(kp + size_t(cur_pos + 1u) * k_row, kp + size_t(cur_pos + 3u) * k_row, k_row);
            std::memcpy(vp + size_t(cur_pos + 1u) * v_row, vp + size_t(cur_pos + 3u) * v_row, v_row);
            std::memcpy(ip + size_t(cur_pos + 1u) * idx_row, ip + size_t(cur_pos + 3u) * idx_row, idx_row);
            if (eng->kv_mode > 0u) {
                uint16_t* ks = (uint16_t*)[eng->dsa_kv[i].k_scale contents];
                uint16_t* vs = (uint16_t*)[eng->dsa_kv[i].v_scale contents];
                uint16_t* is = (uint16_t*)[eng->dsa_kv[i].idx_k_scale contents];
                std::memcpy(ks + size_t(cur_pos + 1u) * k_sc, ks + size_t(cur_pos + 3u) * k_sc, k_sc * 2u);
                std::memcpy(vs + size_t(cur_pos + 1u) * v_sc, vs + size_t(cur_pos + 3u) * v_sc, v_sc * 2u);
                std::memcpy(is + size_t(cur_pos + 1u) * i_sc, is + size_t(cur_pos + 3u) * i_sc, i_sc * 2u);
            }
        }
    }

    double gpu_ms = 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

        // 1. ReplaySSM commit across ALL GDP layers (independent of MTP!)
        if (eng->n_gdp_layers > 0) {
            m5x::GdpCommitParams cp{
                eng->n_gdp_layers, n_keep, eng->gdp_H, eng->gdp_K, eng->gdp_V, eng->gdp_hh,
                eng->gdp_conv_dim, eng->gdp_conv_k, eng->max_spec_M, branch_b ? 1u : 0u, 0u, 0u
            };
            eng->mtl.set_pso(enc, m5x::PSO_gdp_replay_commit_ssm);
            eng->mtl.set_buf(enc, eng->all_gdp_S, 0, 0);
            eng->mtl.set_buf(enc, eng->all_rep_k, 0, 1);
            eng->mtl.set_buf(enc, eng->all_rep_v, 0, 2);
            eng->mtl.set_buf(enc, eng->all_rep_g, 0, 3);
            eng->mtl.set_buf(enc, eng->all_rep_beta, 0, 4);
            eng->mtl.set_bytes(enc, &cp, sizeof(cp), 5);
            eng->mtl.disp_tg(enc, MTLSizeMake(eng->gdp_H, 4, eng->n_gdp_layers), MTLSizeMake(128, 1, 1));

            eng->mtl.set_pso(enc, m5x::PSO_gdp_replay_commit_conv);
            eng->mtl.set_buf(enc, eng->all_gdp_conv, 0, 0);
            eng->mtl.set_buf(enc, eng->all_conv_win, 0, 1);
            eng->mtl.set_bytes(enc, &cp, sizeof(cp), 2);
            eng->mtl.disp_tg(enc, MTLSizeMake((eng->gdp_conv_dim + 127u) / 128u, eng->n_gdp_layers, 1), MTLSizeMake(128, 1, 1));
        }

        // 2. Simultaneously: copy last_hidden[slot] -> mtp_h_cur + ingest accepted MTP KV!
        if (eng->mtp.loaded) {
            uint32_t rp[2] = {eng->D, branch_b ? 3u : (n_keep - 1u)};
            eng->mtl.set_pso(enc, m5x::PSO_copy_bf16_row);
            eng->mtl.set_buf(enc, eng->last_hidden, 0, 0);
            eng->mtl.set_buf(enc, eng->mtp_h_cur,   0, 1);
            eng->mtl.set_bytes(enc, rp, sizeof(rp), 2);
            eng->mtl.disp_tg(enc, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

            if (n_acc_drafts > 0 && cur_pos + n_acc_drafts <= eng->max_seq) {
                encode_mtp_layer(eng, enc, eng->mtp_tok_buf, eng->last_hidden, eng->norm_a, eng->norm_ah, n_acc_drafts, cur_pos, false, true);
            }
        }

        // 3. Chain ALL k_steps of MTP drafting inside the EXACT SAME command buffer!
        if (can_chain_gpu) {
            eng->mtl.barrier(enc);
            encode_gpu_chained_mtp_steps(eng, enc, head, use_sl, cur_pos + n_keep - 1u, k_steps);
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        gpu_ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    }

    if (can_chain_gpu) {
        const int32_t* ids = (const int32_t*)[eng->draft_ids_buf contents];
        const float*   cfs = (const float*)[eng->draft_conf_buf contents];
        for (uint32_t s = 0; s < k_steps; ++s) {
            out_drafts[s] = ids[s];
            if (out_conf) out_conf[s] = cfs[s];
        }
        if (gpu_ms_out) *gpu_ms_out = gpu_ms;
    } else if (k_steps > 0 && eng->mtp.loaded) {
        double d_ms = 0.0;
        m5x_mtp_draft(eng, next_tok, cur_pos + n_keep - 1u, k_steps, use_shortlist, out_drafts, out_conf, &d_ms);
        if (gpu_ms_out) *gpu_ms_out = gpu_ms + d_ms;
    } else {
        if (gpu_ms_out) *gpu_ms_out = gpu_ms;
    }
}

// Helper to copy last_hidden[slot] -> mtp_h_cur before drafting
void m5x_set_mtp_hidden_slot(M5xEngine* eng, uint32_t slot) {
    if (!eng || !eng->mtp.loaded) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:eng->last_hidden sourceOffset:size_t(slot) * eng->D * 2u
                  toBuffer:eng->mtp_h_cur destinationOffset:0 size:size_t(eng->D) * 2u];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

uint32_t m5x_shortlist_len(const M5xEngine* eng) {
    return (eng && eng->mtp.loaded) ? eng->mtp.shortlist_len : 0u;
}

const int32_t* m5x_shortlist_ids(const M5xEngine* eng) {
    return (eng && eng->mtp.loaded && !eng->mtp.shortlist_ids.empty()) ? eng->mtp.shortlist_ids.data() : nullptr;
}

int32_t m5x_mtp_draft_step(
    M5xEngine* eng,
    int32_t tok,
    uint32_t pos,
    bool use_shortlist,
    bool greedy_only,
    uint32_t* out_vocab_len,
    double* gpu_ms_out
) {
    if (!eng || !eng->mtp.loaded || pos >= eng->max_seq) return 0;
    const bool use_sl = use_shortlist && (eng->mtp.shortlist_len > 0);
    const m5x::DenseWeight& head = use_sl ? eng->mtp.shortlist_head : eng->lm_head;
    const bool h32_h = (head.mode == 2u);
    if (out_vocab_len) *out_vocab_len = head.N;

    *(int32_t*)[eng->mtp_tok_buf contents] = tok;
    double ms = 0.0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_mtp_layer(eng, enc, eng->mtp_tok_buf, eng->mtp_h_cur, eng->mtp_h_cur, eng->norm_ah, 1u, pos, h32_h);
        eng->encode_lm_head(enc, head, eng->mtp_h_cur, eng->norm_ah, 1u, 0u, greedy_only);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
    }
    if (gpu_ms_out) *gpu_ms_out = ms;
    int32_t raw_id = *(const int32_t*)[eng->argmax_id_buf contents];
    return use_sl ? eng->mtp.shortlist_ids[uint32_t(raw_id)] : raw_id;
}

void m5x_commit_and_seed_mtp(
    M5xEngine* eng,
    uint32_t n_keep,
    const int32_t* accepted_drafts,
    uint32_t n_acc_drafts,
    uint32_t cur_pos
) {
    if (!eng || n_keep == 0) return;
    if (n_acc_drafts > 0 && eng->mtp.loaded && accepted_drafts) {
        std::memcpy([eng->mtp_tok_buf contents], accepted_drafts, n_acc_drafts * sizeof(int32_t));
    }
    const bool branch_b = eng->next_commit_branch_b;
    eng->next_commit_branch_b = false;
    if (branch_b && cur_pos + 3u < eng->max_seq) {
        const size_t k_row = eng->kv_k_row_bytes();
        const size_t v_row = eng->kv_v_row_bytes();
        const size_t idx_row = eng->kv_idx_row_bytes();
        const size_t k_sc = eng->kv_k_sc_elems();
        const size_t v_sc = eng->kv_v_sc_elems();
        const size_t i_sc = eng->kv_idx_sc_elems();
        for (uint32_t i = 0; i < eng->n_dsa_layers; ++i) {
            uint8_t* kp = (uint8_t*)[eng->dsa_kv[i].k_cache contents];
            uint8_t* vp = (uint8_t*)[eng->dsa_kv[i].v_cache contents];
            uint8_t* ip = (uint8_t*)[eng->dsa_kv[i].idx_k_cache contents];
            std::memcpy(kp + size_t(cur_pos + 1u) * k_row, kp + size_t(cur_pos + 3u) * k_row, k_row);
            std::memcpy(vp + size_t(cur_pos + 1u) * v_row, vp + size_t(cur_pos + 3u) * v_row, v_row);
            std::memcpy(ip + size_t(cur_pos + 1u) * idx_row, ip + size_t(cur_pos + 3u) * idx_row, idx_row);
            if (eng->kv_mode > 0u) {
                uint16_t* ks = (uint16_t*)[eng->dsa_kv[i].k_scale contents];
                uint16_t* vs = (uint16_t*)[eng->dsa_kv[i].v_scale contents];
                uint16_t* is = (uint16_t*)[eng->dsa_kv[i].idx_k_scale contents];
                std::memcpy(ks + size_t(cur_pos + 1u) * k_sc, ks + size_t(cur_pos + 3u) * k_sc, k_sc * 2u);
                std::memcpy(vs + size_t(cur_pos + 1u) * v_sc, vs + size_t(cur_pos + 3u) * v_sc, v_sc * 2u);
                std::memcpy(is + size_t(cur_pos + 1u) * i_sc, is + size_t(cur_pos + 3u) * i_sc, i_sc * 2u);
            }
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [eng->mtl.queue commandBufferWithUnretainedReferences];
        // 1. ReplaySSM commit + optional MTP ingest in ONE compute encoder!
        if (eng->n_gdp_layers > 0 || (n_acc_drafts > 0 && eng->mtp.loaded)) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (eng->n_gdp_layers > 0) {
                m5x::GdpCommitParams cp{
                    eng->n_gdp_layers, n_keep, eng->gdp_H, eng->gdp_K, eng->gdp_V, eng->gdp_hh,
                    eng->gdp_conv_dim, eng->gdp_conv_k, eng->max_spec_M, branch_b ? 1u : 0u, 0u, 0u
                };
                eng->mtl.set_pso(enc, m5x::PSO_gdp_replay_commit_ssm);
                eng->mtl.set_buf(enc, eng->all_gdp_S, 0, 0);
                eng->mtl.set_buf(enc, eng->all_rep_k, 0, 1);
                eng->mtl.set_buf(enc, eng->all_rep_v, 0, 2);
                eng->mtl.set_buf(enc, eng->all_rep_g, 0, 3);
                eng->mtl.set_buf(enc, eng->all_rep_beta, 0, 4);
                eng->mtl.set_bytes(enc, &cp, sizeof(cp), 5);
                eng->mtl.disp_tg(enc, MTLSizeMake(eng->gdp_H, 4, eng->n_gdp_layers), MTLSizeMake(128, 1, 1));

                eng->mtl.set_pso(enc, m5x::PSO_gdp_replay_commit_conv);
                eng->mtl.set_buf(enc, eng->all_gdp_conv, 0, 0);
                eng->mtl.set_buf(enc, eng->all_conv_win, 0, 1);
                eng->mtl.set_bytes(enc, &cp, sizeof(cp), 2);
                eng->mtl.disp_tg(enc, MTLSizeMake((eng->gdp_conv_dim + 127u) / 128u, eng->n_gdp_layers, 1), MTLSizeMake(128, 1, 1));
            }
            if (n_acc_drafts > 0 && eng->mtp.loaded && cur_pos + n_acc_drafts <= eng->max_seq) {
                encode_mtp_layer(eng, enc, eng->mtp_tok_buf, eng->last_hidden, eng->norm_a, eng->norm_ah, n_acc_drafts, cur_pos, false, true);
            }
            [enc endEncoding];
        }
        // 2. Blit last_hidden[slot] -> mtp_h_cur in the SAME command buffer!
        if (eng->mtp.loaded) {
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            [bl copyFromBuffer:eng->last_hidden sourceOffset:size_t(branch_b ? 3u : (n_keep - 1u)) * eng->D * 2u
                      toBuffer:eng->mtp_h_cur destinationOffset:0 size:size_t(eng->D) * 2u];
            [bl endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
    }
}


int32_t m5x_argmax_slot(const M5xEngine* eng, uint32_t slot) {
    if (!eng || slot >= eng->max_spec_M) return -1;
    return ((const int32_t*)[eng->argmax_id_buf contents])[slot];
}

const float* m5x_logits_ptr(const M5xEngine* eng, uint32_t slot) {
    if (!eng || slot >= eng->max_spec_M) return nullptr;
    return ((const float*)[eng->logits_buf contents]) + size_t(slot) * eng->V;
}

static inline uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Exact Mistral 5 sampler: greedy if temperature <= 0, else temperature + min_p + top_p!
void m5x_set_tree_mode(M5xEngine* eng, uint32_t tree_b_slot) {
    if (!eng) return;
    eng->next_tree_b_slot = (eng->use_gdp_mega && tree_b_slot == 3u) ? 3u : 0u;
}

void m5x_set_next_commit_branch_b(M5xEngine* eng, bool branch_b) {
    if (!eng) return;
    eng->next_commit_branch_b = branch_b;
}

int32_t m5x_last_draft_runner_up(const M5xEngine* eng, float* out_margin) {
    if (out_margin) *out_margin = 100.0f;
    if (!eng || !eng->draft_ids_buf || !eng->draft_conf_buf) return -1;
    const int32_t* ids = (const int32_t*)[eng->draft_ids_buf contents];
    const float*   cfs = (const float*)[eng->draft_conf_buf contents];
    if (out_margin) *out_margin = cfs[12];
    return ids[12];
}

void m5x_set_gpu_sampler(M5xEngine* eng, float temperature, float min_p, uint64_t seed) {
    if (!eng) return;
    if (temperature > 1e-5f) {
        eng->gumbel_active     = true;
        eng->gumbel_inv_T      = 1.0f / temperature;
        eng->gumbel_minp_delta = (min_p > 0.0f) ? (temperature * std::log(min_p)) : -1e29f;
        eng->gumbel_seed_lo    = uint32_t(seed & 0xFFFFFFFFULL);
        eng->gumbel_seed_hi    = uint32_t((seed >> 32) & 0xFFFFFFFFULL);
    } else {
        eng->gumbel_active = false;
    }
}

int32_t m5x_sample_logits(M5xEngine* eng, uint32_t slot, float temperature, float top_p, float min_p, uint64_t* rng_state) {
    if (!eng || slot >= eng->max_spec_M) return -1;
    if (temperature <= 1e-5f) return m5x_argmax_slot(eng, slot);

    const float* logits = m5x_logits_ptr(eng, slot);
    const uint32_t V = eng->V;
    const float inv_t = 1.0f / temperature;

    // 1. Find max logit
    float max_l = -1e30f;
    for (uint32_t i = 0; i < V; ++i) {
        if (logits[i] > max_l) max_l = logits[i];
    }

    // 2. Apply min_p cutoff in logit space: p_i >= min_p * p_max <=> (l_i - max_l)/T >= log(min_p)
    float min_logit_thresh = (min_p > 0.0f) ? (max_l + temperature * std::log(min_p)) : -1e30f;
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(256);
    double sum_p = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        float l = logits[i];
        if (l >= min_logit_thresh) {
            float p = std::exp((l - max_l) * inv_t);
            cands.emplace_back(p, int32_t(i));
            sum_p += double(p);
        }
    }
    if (cands.empty()) return m5x_argmax_slot(eng, slot);

    if (top_p < 0.9999f) {
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += double(cands[keep].first);
            if (cum >= double(top_p) * sum_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
        sum_p = cum;
    }

    double u = double(splitmix64(rng_state) >> 11) * (1.0 / 9007199254740992.0) * sum_p;
    double acc = 0.0;
    for (const auto& kv : cands) {
        acc += double(kv.first);
        if (acc >= u) return kv.second;
    }
    return cands.back().second;
}

void m5x_save_snapshot(M5xEngine* eng, const int32_t* seq, uint32_t len, bool mtp_seeded, bool pinned) {
    if (!eng || len == 0 || len > eng->max_seq) return;
    // Deduplicate exact token-sequence snapshots (preserve pinned flag)
    for (auto& s : eng->snapshots) {
        if (s.tokens.size() == len && std::memcmp(s.tokens.data(), seq, size_t(len) * sizeof(int32_t)) == 0) {
            if (pinned) s.pinned = true;
            if (mtp_seeded) s.has_mtp_kv = true;
            return;
        }
    }
    // Limit pool to 12 snapshots (evict oldest unpinned first)
    if (eng->snapshots.size() >= 12) {
        bool erased = false;
        for (auto it = eng->snapshots.begin(); it != eng->snapshots.end(); ++it) {
            if (!it->pinned) { eng->snapshots.erase(it); erased = true; break; }
        }
        if (!erased) eng->snapshots.erase(eng->snapshots.begin());
    }
    m5x::PrefixSnapshot snap;
    snap.tokens.assign(seq, seq + len);
    snap.has_mtp_kv = mtp_seeded;
    snap.pinned = pinned;

    size_t s_elems = size_t(eng->n_gdp_layers) * eng->gdp_H * 64u * 128u;
    snap.gdp_S.resize(s_elems);
    std::memcpy(snap.gdp_S.data(), [eng->all_gdp_S contents], s_elems * sizeof(float));

    size_t c_elems = size_t(eng->n_gdp_layers) * 3u * eng->gdp_conv_dim;
    snap.gdp_conv.resize(c_elems);
    std::memcpy(snap.gdp_conv.data(), [eng->all_gdp_conv contents], c_elems * sizeof(uint16_t));

    const size_t k_rb = eng->kv_k_row_bytes();
    const size_t v_rb = eng->kv_v_row_bytes();
    const size_t i_rb = eng->kv_idx_row_bytes();
    const size_t k_sc = eng->kv_k_sc_elems();
    const size_t v_sc = eng->kv_v_sc_elems();
    const size_t i_sc = eng->kv_idx_sc_elems();
    snap.dsa_k.resize(eng->n_dsa_layers);
    snap.dsa_v.resize(eng->n_dsa_layers);
    snap.dsa_idx_k.resize(eng->n_dsa_layers);
    if (eng->kv_mode > 0u) {
        snap.dsa_k_sc.resize(eng->n_dsa_layers);
        snap.dsa_v_sc.resize(eng->n_dsa_layers);
        snap.dsa_idx_k_sc.resize(eng->n_dsa_layers);
    }
    for (uint32_t i = 0; i < eng->n_dsa_layers; ++i) {
        snap.dsa_k[i].resize(size_t(len) * k_rb);
        snap.dsa_v[i].resize(size_t(len) * v_rb);
        snap.dsa_idx_k[i].resize(size_t(len) * i_rb);
        std::memcpy(snap.dsa_k[i].data(), [eng->dsa_kv[i].k_cache contents], snap.dsa_k[i].size());
        std::memcpy(snap.dsa_v[i].data(), [eng->dsa_kv[i].v_cache contents], snap.dsa_v[i].size());
        std::memcpy(snap.dsa_idx_k[i].data(), [eng->dsa_kv[i].idx_k_cache contents], snap.dsa_idx_k[i].size());
        if (eng->kv_mode > 0u) {
            snap.dsa_k_sc[i].resize(size_t(len) * k_sc);
            snap.dsa_v_sc[i].resize(size_t(len) * v_sc);
            snap.dsa_idx_k_sc[i].resize(size_t(len) * i_sc);
            std::memcpy(snap.dsa_k_sc[i].data(), [eng->dsa_kv[i].k_scale contents], snap.dsa_k_sc[i].size() * 2u);
            std::memcpy(snap.dsa_v_sc[i].data(), [eng->dsa_kv[i].v_scale contents], snap.dsa_v_sc[i].size() * 2u);
            std::memcpy(snap.dsa_idx_k_sc[i].data(), [eng->dsa_kv[i].idx_k_scale contents], snap.dsa_idx_k_sc[i].size() * 2u);
        }
    }
    if (eng->mtp.loaded && mtp_seeded && len > 1) {
        uint32_t mlen = len - 1;
        snap.mtp_k.resize(size_t(mlen) * k_rb);
        snap.mtp_v.resize(size_t(mlen) * v_rb);
        snap.mtp_idx_k.resize(size_t(mlen) * i_rb);
        std::memcpy(snap.mtp_k.data(), [eng->mtp_kv.k_cache contents], snap.mtp_k.size());
        std::memcpy(snap.mtp_v.data(), [eng->mtp_kv.v_cache contents], snap.mtp_v.size());
        std::memcpy(snap.mtp_idx_k.data(), [eng->mtp_kv.idx_k_cache contents], snap.mtp_idx_k.size());
        if (eng->kv_mode > 0u) {
            snap.mtp_k_sc.resize(size_t(mlen) * k_sc);
            snap.mtp_v_sc.resize(size_t(mlen) * v_sc);
            snap.mtp_idx_k_sc.resize(size_t(mlen) * i_sc);
            std::memcpy(snap.mtp_k_sc.data(), [eng->mtp_kv.k_scale contents], snap.mtp_k_sc.size() * 2u);
            std::memcpy(snap.mtp_v_sc.data(), [eng->mtp_kv.v_scale contents], snap.mtp_v_sc.size() * 2u);
            std::memcpy(snap.mtp_idx_k_sc.data(), [eng->mtp_kv.idx_k_scale contents], snap.mtp_idx_k_sc.size() * 2u);
        }
    }
    eng->snapshots.push_back(std::move(snap));
}

uint32_t m5x_restore_best_prefix(M5xEngine* eng, const int32_t* prompt_ids, uint32_t len, bool* out_mtp_seeded) {
    if (out_mtp_seeded) *out_mtp_seeded = false;
    if (!eng || len == 0) return 0;

    // Exact prefix match ONLY (GDP recurrent state requires exact token match up to snap.tokens.size()!)
    int best_idx = -1;
    uint32_t best_len = 0;
    for (size_t i = 0; i < eng->snapshots.size(); ++i) {
        const auto& s = eng->snapshots[i];
        // Leave at least 1 token to forward so we get fresh logits & last_hidden!
        if (s.tokens.size() >= len || s.tokens.size() <= best_len) continue;
        if (std::memcmp(s.tokens.data(), prompt_ids, s.tokens.size() * sizeof(int32_t)) == 0) {
            best_len = uint32_t(s.tokens.size());
            best_idx = int(i);
        }
    }
    if (best_idx < 0) {
        m5x_reset_state(eng);
        return 0;
    }

    const auto& snap = eng->snapshots[best_idx];
    std::memcpy([eng->all_gdp_S contents], snap.gdp_S.data(), snap.gdp_S.size() * sizeof(float));
    std::memcpy([eng->all_gdp_conv contents], snap.gdp_conv.data(), snap.gdp_conv.size() * sizeof(uint16_t));
    for (uint32_t i = 0; i < eng->n_dsa_layers; ++i) {
        std::memcpy([eng->dsa_kv[i].k_cache contents], snap.dsa_k[i].data(), snap.dsa_k[i].size());
        std::memcpy([eng->dsa_kv[i].v_cache contents], snap.dsa_v[i].data(), snap.dsa_v[i].size());
        std::memcpy([eng->dsa_kv[i].idx_k_cache contents], snap.dsa_idx_k[i].data(), snap.dsa_idx_k[i].size());
        if (eng->kv_mode > 0u && i < snap.dsa_k_sc.size()) {
            std::memcpy([eng->dsa_kv[i].k_scale contents], snap.dsa_k_sc[i].data(), snap.dsa_k_sc[i].size() * 2u);
            std::memcpy([eng->dsa_kv[i].v_scale contents], snap.dsa_v_sc[i].data(), snap.dsa_v_sc[i].size() * 2u);
            std::memcpy([eng->dsa_kv[i].idx_k_scale contents], snap.dsa_idx_k_sc[i].data(), snap.dsa_idx_k_sc[i].size() * 2u);
        }
    }
    if (eng->mtp.loaded && snap.has_mtp_kv && !snap.mtp_k.empty()) {
        std::memcpy([eng->mtp_kv.k_cache contents], snap.mtp_k.data(), snap.mtp_k.size());
        std::memcpy([eng->mtp_kv.v_cache contents], snap.mtp_v.data(), snap.mtp_v.size());
        std::memcpy([eng->mtp_kv.idx_k_cache contents], snap.mtp_idx_k.data(), snap.mtp_idx_k.size());
        if (eng->kv_mode > 0u && !snap.mtp_k_sc.empty()) {
            std::memcpy([eng->mtp_kv.k_scale contents], snap.mtp_k_sc.data(), snap.mtp_k_sc.size() * 2u);
            std::memcpy([eng->mtp_kv.v_scale contents], snap.mtp_v_sc.data(), snap.mtp_v_sc.size() * 2u);
            std::memcpy([eng->mtp_kv.idx_k_scale contents], snap.mtp_idx_k_sc.data(), snap.mtp_idx_k_sc.size() * 2u);
        }
        if (out_mtp_seeded) *out_mtp_seeded = true;
    }
    return best_len;
}

void m5x_get_last_profile(const M5xEngine* eng, M5xProfile* out) {
    if (eng && out) *out = eng->last_profile;
}

} // extern "C"
