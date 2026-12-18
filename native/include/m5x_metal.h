#pragma once
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct M5xEngine M5xEngine;

typedef struct {
    uint32_t block_idx;
    uint32_t mixer_sublayer_idx;
    uint32_t ffn_sublayer_idx;
    uint32_t mixer_kind;     // 0 = GDP, 1 = DSA
    uint32_t ffn_kind;       // 0 = None, 1 = Dense, 2 = MoE
    bool     has_indexer;
} M5xBlockSpec;

typedef struct {
    const char* model_dir;
    const char* shader_dir;
    const char* cache_dir;

    // Architecture dimensions parsed from params.json
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t vocab_size;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float    norm_eps;
    float    relu2_clamp_scale;

    // Wide residual
    uint32_t num_residuals;
    float    wide_max_forget;

    // GDP linear attention
    uint32_t gdp_n_heads;
    uint32_t gdp_qk_dim;
    uint32_t gdp_v_dim;
    uint32_t gdp_conv_k;
    uint32_t gdp_num_hh;
    bool     gdp_has_decay_lb;
    float    gdp_decay_lb;

    // DSA sparse attention
    uint32_t dsa_topk;
    uint32_t dsa_idx_heads;
    uint32_t dsa_idx_dim;
    float    dsa_idx_norm_eps;

    // MoE
    uint32_t moe_num_experts;
    uint32_t moe_topk;
    float    moe_routed_scale;
    uint32_t moe_hidden_dim;
    uint32_t moe_latent_dim;
    bool     moe_router_bias_on_logits;

    // MTP
    bool     enable_mtp;
    uint32_t mtp_depth;
    bool     mtp_has_shortcut;

    // Block list
    const M5xBlockSpec* blocks;
    uint32_t n_blocks;

    // Runtime & quantization config
    uint32_t max_seq_len;
    uint32_t max_chunk;
    uint32_t dense_quant_mode; // 0=BF16 lossless, 1=Q8_0 (8.5bpw), 2=QH4 (4.5bpw)
    uint32_t head_quant_mode;  // 0=BF16 lossless, 1=Q8_0, 2=QH4
    uint32_t moe_quant_mode;   // 0=MXFP4 lossless (4.25bpw), 1=QH3 (3.5bpw), 2=QH25 (w1=QH2, w2=QH3)
    float    swift_thresh;     // 0.0=off; >0=Verify-Consensus singleton-tail pruning
    uint32_t safe_draft_k;     // 0=off; 1..10=SafeHighK(10/k); 100+k=distance-decaying SafeHighK
    uint32_t kv_mode;          // 0=BF16, 1=INT8, 2=H256-K8V5 (Q8_0 K + Q5_1 V), 3=H256-QH4 (4.5bpw)
    bool     enable_profile;

    // Optional calibrated draft vocabulary shortlist for fast MTP head
    const int32_t* shortlist_ids;
    uint32_t shortlist_len;
} M5xConfig;

typedef struct {
    double wide_ms;
    double gdp_proj_ms;
    double gdp_core_ms;
    double dsa_proj_ms;
    double dsa_idx_ms;
    double dsa_attn_ms;
    double ffn_dense_ms;
    double moe_gate_ms;
    double moe_routed_ms;
    double moe_shared_ms;
    double head_ms;
    double total_gpu_ms;
} M5xProfile;

M5xEngine* m5x_create(const M5xConfig* cfg);
void       m5x_destroy(M5xEngine* eng);
void       m5x_reset_state(M5xEngine* eng);
bool       m5x_has_mtp(const M5xEngine* eng);
double     m5x_pinned_gib(const M5xEngine* eng);

// Forward M tokens starting at start_pos.
// If is_spec_verify == true (M >= 2), GDP states are NOT overwritten in-place;
// instead compact replay rows are saved so m5x_commit_spec(eng, n_keep) commits 0..n_keep-1.
// Returns argmax token for position M-1 (or -1 on error).
int32_t m5x_forward(
    M5xEngine* eng,
    const int32_t* token_ids,
    uint32_t M,
    uint32_t start_pos,
    bool return_all_logits,
    bool is_spec_verify,
    bool greedy_only,
    double* gpu_ms_out
);

// Commit n_keep accepted tokens (1 <= n_keep <= last_verify_M) to GDP states & conv history.
void m5x_commit_spec(M5xEngine* eng, uint32_t n_keep);

// Seed/advance MTP KV cache for accepted tokens (tokens[0..n_toks-1] at positions start_pos..).
// Uses saved final hidden states from the preceding target forward pass.
void m5x_set_mtp_hidden_slot(M5xEngine* eng, uint32_t slot);

// Single-CB fused ReplaySSM commit + MTP KV ingest + hidden seed + K-step GPU-chained draft!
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
);

// Single-step MTP draft returning argmax (and writing full/shortlist FP32 logits to logits_buf[0] when !greedy_only)
int32_t m5x_mtp_draft_step(
    M5xEngine* eng,
    int32_t tok,
    uint32_t pos,
    bool use_shortlist,
    bool greedy_only,
    uint32_t* out_vocab_len,
    double* gpu_ms_out
);

// Access MTP shortlist token ID mapping (length = m5x_shortlist_len)
uint32_t m5x_shortlist_len(const M5xEngine* eng);
const int32_t* m5x_shortlist_ids(const M5xEngine* eng);

// Fused ReplaySSM commit + MTP KV ingest + hidden slot seed in ONE command buffer!
void m5x_commit_and_seed_mtp(
    M5xEngine* eng,
    uint32_t n_keep,
    const int32_t* accepted_drafts,
    uint32_t n_acc_drafts,
    uint32_t cur_pos
);

void m5x_mtp_ingest(M5xEngine* eng, const int32_t* next_tokens, uint32_t n_toks, uint32_t start_pos);

// Run K-step chained MTP draft from last accepted token (at pos = start_pos) -> K draft tokens + confidences.
void m5x_mtp_draft(
    M5xEngine* eng,
    int32_t last_tok,
    uint32_t start_pos,
    uint32_t k_steps,
    bool use_shortlist,
    int32_t* out_drafts,
    float* out_conf,
    double* gpu_ms_out
);

// Sample from logits[slot] with temperature, top_p, and min_p (Mistral 5 default: T=1.0, top_p=1.0, min_p=0.005).
void m5x_set_gpu_sampler(M5xEngine* eng, float temperature, float min_p, uint64_t seed);
void m5x_set_tree_mode(M5xEngine* eng, uint32_t tree_b_slot);
void m5x_set_next_commit_branch_b(M5xEngine* eng, bool branch_b);
int32_t m5x_last_draft_runner_up(const M5xEngine* eng, float* out_margin);
int32_t m5x_sample_logits(M5xEngine* eng, uint32_t slot, float temperature, float top_p, float min_p, uint64_t* rng_state);
int32_t m5x_argmax_slot(const M5xEngine* eng, uint32_t slot);
const float* m5x_logits_ptr(const M5xEngine* eng, uint32_t slot);

// Prefix snapshot pool (saves DSA KV length + GDP FP32 states + conv1d histories + MTP KV length)
void     m5x_save_snapshot(M5xEngine* eng, const int32_t* seq, uint32_t len, bool mtp_seeded, bool pinned);
uint32_t m5x_restore_best_prefix(M5xEngine* eng, const int32_t* prompt_ids, uint32_t len, bool* out_mtp_seeded);

void m5x_get_last_profile(const M5xEngine* eng, M5xProfile* out);

#ifdef __cplusplus
}
#endif

