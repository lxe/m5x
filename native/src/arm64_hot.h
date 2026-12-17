#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace dsx {

// Build 256-entry FP8 E4M3FN -> float32 LUT (exact match to DeepSeek-V4.1 F8_E4M3)
inline const float* fp8_e4m3_f32_lut() {
    static float lut[256];
    static bool init = false;
    if (!init) {
        for (int u = 0; u < 256; ++u) {
            uint32_t sign = (uint32_t(u) & 0x80u) << 24;
            uint32_t exp4 = (uint32_t(u) >> 3) & 0xFu;
            uint32_t mant = uint32_t(u) & 0x7u;
            if (exp4 == 0u) {
                if (mant == 0u) {
                    uint32_t z = sign;
                    std::memcpy(&lut[u], &z, 4);
                } else {
                    float v = float(mant) * (1.0f / 512.0f);
                    lut[u] = sign ? -v : v;
                }
            } else if (exp4 == 15u && mant == 7u) {
                lut[u] = 0.0f;
            } else {
                uint32_t f32 = sign | ((exp4 + 120u) << 23) | (mant << 20);
                std::memcpy(&lut[u], &f32, 4);
            }
        }
        init = true;
    }
    return lut;
}

inline float decode_e8m0_cpu(uint8_t s) {
    if (s == 0u) {
        float v; uint32_t bits = 0x00400000u; std::memcpy(&v, &bits, 4); return v;
    }
    if (s == 255u) return 0.0f;
    float v; uint32_t bits = uint32_t(s) << 23; std::memcpy(&v, &bits, 4); return v;
}

// ARMv8.6-A bfcvtn / bfcvtn2 NEON FP8 E4M3 + E8M0 (32-block) -> BF16 dequant for Engram 256-dim rows!
inline void arm64_dequant_fp8_row256_to_bf16(const uint8_t* src_fp8, const uint8_t* src_scales, uint16_t* dst_bf16) {
    const float* lut = fp8_e4m3_f32_lut();
    for (int blk = 0; blk < 8; ++blk) {
        const float sc = decode_e8m0_cpu(src_scales[blk]);
        const uint8_t* p = src_fp8 + blk * 32;
        uint16_t* out = dst_bf16 + blk * 32;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        float32x4_t vsc = vdupq_n_f32(sc);
        for (int i = 0; i < 32; i += 8) {
            float a[4] = {lut[p[i+0]], lut[p[i+1]], lut[p[i+2]], lut[p[i+3]]};
            float b[4] = {lut[p[i+4]], lut[p[i+5]], lut[p[i+6]], lut[p[i+7]]};
            float32x4_t va = vmulq_f32(vld1q_f32(a), vsc);
            float32x4_t vb = vmulq_f32(vld1q_f32(b), vsc);
            bfloat16x8_t lo = vcvtq_low_bf16_f32(va);
            bfloat16x8_t full = vcvtq_high_bf16_f32(lo, vb);
            vst1q_u16(out + i, vreinterpretq_u16_bf16(full));
        }
#else
        for (int i = 0; i < 32; ++i) {
            float v = lut[p[i]] * sc;
            uint32_t bits; std::memcpy(&bits, &v, 4);
            uint32_t rb = bits + 0x7FFFu + ((bits >> 16) & 1u);
            out[i] = uint16_t(rb >> 16);
        }
#endif
    }
}

// 3-pass 10-bit LSD Radix Sort for Engram row indices (key: uint32_t row_id, val: uint32_t req_idx)
struct EngramKeyVal {
    uint32_t row;
    uint32_t req;
};

inline void arm64_radix_sort_engram(std::vector<EngramKeyVal>& a, std::vector<EngramKeyVal>& tmp) {
    const size_t n = a.size();
    if (n <= 64) {
        std::sort(a.begin(), a.end(), [](const EngramKeyVal& x, const EngramKeyVal& y) { return x.row < y.row; });
        return;
    }
    tmp.resize(n);
    uint32_t cnt[1024];
    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t shift = uint32_t(pass) * 10u;
        std::memset(cnt, 0, sizeof(cnt));
        for (size_t i = 0; i < n; ++i) ++cnt[(a[i].row >> shift) & 1023u];
        uint32_t acc = 0;
        for (int b = 0; b < 1024; ++b) { uint32_t c = cnt[b]; cnt[b] = acc; acc += c; }
        for (size_t i = 0; i < n; ++i) tmp[cnt[(a[i].row >> shift) & 1023u]++] = a[i];
        a.swap(tmp);
    }
}

inline uint64_t splitmix64_next(uint64_t* st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Fast NEON Top-P + Temperature Sampler over 129,280 logits
inline int32_t arm64_sample_top_p(const float* logits, uint32_t V, float temperature, float top_p, uint64_t* rng_state) {
    if (temperature <= 1e-4f) {
        float bv = -1e30f; int32_t bi = 0;
        for (uint32_t i = 0; i < V; ++i) if (logits[i] > bv) { bv = logits[i]; bi = int32_t(i); }
        return bi;
    }
    const float inv_t = 1.0f / temperature;
    float mx = -1e30f;
#if defined(__aarch64__)
    float32x4_t vmax = vdupq_n_f32(-1e30f);
    uint32_t i = 0;
    for (; i + 4 <= V; i += 4) vmax = vmaxq_f32(vmax, vld1q_f32(logits + i));
    mx = vmaxvq_f32(vmax);
    for (; i < V; ++i) if (logits[i] > mx) mx = logits[i];
#else
    for (uint32_t i = 0; i < V; ++i) if (logits[i] > mx) mx = logits[i];
#endif

    // Filter logits within 18.0 * T of max (exp(-18) < 1.5e-8) for super-fast exact top-p!
    const float thresh = mx - 18.0f * temperature;
    struct Cand { float p; int32_t id; };
    thread_local std::vector<Cand> cands;
    cands.clear();
    double sum = 0.0;
    for (uint32_t idx = 0; idx < V; ++idx) {
        float v = logits[idx];
        if (v >= thresh) {
            float p = std::exp((v - mx) * inv_t);
            cands.push_back(Cand{p, int32_t(idx)});
            sum += double(p);
        }
    }
    if (cands.empty()) return 0;
    if (top_p < 0.9999f && cands.size() > 1) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });
        double cum = 0.0;
        double limit = double(top_p) * sum;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += double(cands[keep].p);
            if (cum >= limit) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
        sum = cum;
    }
    double u = (double(splitmix64_next(rng_state) >> 11) * (1.0 / 9007199254740992.0)) * sum;
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += double(c.p);
        if (acc >= u) return c.id;
    }
    return cands.back().id;
}

} // namespace dsx
