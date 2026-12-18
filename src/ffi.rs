#![allow(dead_code)]
//! Safe Rust wrapper around the bare-metal Apple M5 Ultra Metal 4.1 C++ engine.

use std::ffi::CString;
use std::path::Path;

use crate::config::ModelConfig;

#[repr(C)]
struct RawBlockSpec {
    block_idx: u32,
    mixer_sublayer_idx: u32,
    ffn_sublayer_idx: u32,
    mixer_kind: u32,
    ffn_kind: u32,
    has_indexer: bool,
}

#[repr(C)]
struct RawConfig {
    model_dir: *const std::ffi::c_char,
    shader_dir: *const std::ffi::c_char,
    cache_dir: *const std::ffi::c_char,
    dim: u32,
    hidden_dim: u32,
    vocab_size: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    norm_eps: f32,
    relu2_clamp_scale: f32,
    num_residuals: u32,
    wide_max_forget: f32,
    gdp_n_heads: u32,
    gdp_qk_dim: u32,
    gdp_v_dim: u32,
    gdp_conv_k: u32,
    gdp_num_hh: u32,
    gdp_has_decay_lb: bool,
    gdp_decay_lb: f32,
    dsa_topk: u32,
    dsa_idx_heads: u32,
    dsa_idx_dim: u32,
    dsa_idx_norm_eps: f32,
    moe_num_experts: u32,
    moe_topk: u32,
    moe_routed_scale: f32,
    moe_hidden_dim: u32,
    moe_latent_dim: u32,
    moe_router_bias_on_logits: bool,
    enable_mtp: bool,
    mtp_depth: u32,
    mtp_has_shortcut: bool,
    blocks: *const RawBlockSpec,
    n_blocks: u32,
    max_seq_len: u32,
    max_chunk: u32,
    dense_quant_mode: u32,
    head_quant_mode: u32,
    moe_quant_mode: u32,
    swift_thresh: f32,
    safe_draft_k: u32,
    kv_int8: bool,
    enable_profile: bool,
    shortlist_ids: *const i32,
    shortlist_len: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub struct M5xProfile {
    pub wide_ms: f64,
    pub gdp_proj_ms: f64,
    pub gdp_core_ms: f64,
    pub dsa_proj_ms: f64,
    pub dsa_idx_ms: f64,
    pub dsa_attn_ms: f64,
    pub ffn_dense_ms: f64,
    pub moe_gate_ms: f64,
    pub moe_routed_ms: f64,
    pub moe_shared_ms: f64,
    pub head_ms: f64,
    pub total_gpu_ms: f64,
}

enum RawEngine {}

unsafe extern "C" {
    fn m5x_create(cfg: *const RawConfig) -> *mut RawEngine;
    fn m5x_destroy(eng: *mut RawEngine);
    fn m5x_reset_state(eng: *mut RawEngine);
    fn m5x_has_mtp(eng: *const RawEngine) -> bool;
    fn m5x_pinned_gib(eng: *const RawEngine) -> f64;
    fn m5x_forward(
        eng: *mut RawEngine,
        token_ids: *const i32,
        m: u32,
        start_pos: u32,
        return_all_logits: bool,
        is_spec_verify: bool,
        greedy_only: bool,
        gpu_ms_out: *mut f64,
    ) -> i32;
    fn m5x_commit_spec(eng: *mut RawEngine, n_keep: u32);
    fn m5x_set_mtp_hidden_slot(eng: *mut RawEngine, slot: u32);
    fn m5x_mtp_draft_step(
        eng: *mut RawEngine,
        tok: i32,
        pos: u32,
        use_shortlist: bool,
        greedy_only: bool,
        out_vocab_len: *mut u32,
        gpu_ms_out: *mut f64,
    ) -> i32;
    fn m5x_shortlist_len(eng: *const RawEngine) -> u32;
    fn m5x_shortlist_ids(eng: *const RawEngine) -> *const i32;
    fn m5x_commit_and_draft_mtp(
        eng: *mut RawEngine,
        n_keep: u32,
        accepted_drafts: *const i32,
        n_acc_drafts: u32,
        cur_pos: u32,
        next_tok: i32,
        k_steps: u32,
        use_shortlist: bool,
        out_drafts: *mut i32,
        out_conf: *mut f32,
        gpu_ms_out: *mut f64,
    );
    fn m5x_commit_and_seed_mtp(
        eng: *mut RawEngine,
        n_keep: u32,
        accepted_drafts: *const i32,
        n_acc_drafts: u32,
        cur_pos: u32,
    );
    fn m5x_mtp_ingest(eng: *mut RawEngine, next_tokens: *const i32, n_toks: u32, start_pos: u32);
    fn m5x_mtp_draft(
        eng: *mut RawEngine,
        last_tok: i32,
        start_pos: u32,
        k_steps: u32,
        use_shortlist: bool,
        out_drafts: *mut i32,
        out_conf: *mut f32,
        gpu_ms_out: *mut f64,
    );
    fn m5x_set_tree_mode(eng: *mut RawEngine, tree_b_slot: u32);
    fn m5x_set_next_commit_branch_b(eng: *mut RawEngine, branch_b: bool);
    fn m5x_last_draft_runner_up(eng: *const RawEngine, out_margin: *mut f32) -> i32;
    fn m5x_set_gpu_sampler(eng: *mut RawEngine, temperature: f32, min_p: f32, seed: u64);
    fn m5x_sample_logits(
        eng: *mut RawEngine,
        slot: u32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng_state: *mut u64,
    ) -> i32;
    fn m5x_argmax_slot(eng: *const RawEngine, slot: u32) -> i32;
    fn m5x_logits_ptr(eng: *const RawEngine, slot: u32) -> *const f32;
    fn m5x_save_snapshot(
        eng: *mut RawEngine,
        seq: *const i32,
        len: u32,
        mtp_seeded: bool,
        pinned: bool,
    );
    fn m5x_restore_best_prefix(
        eng: *mut RawEngine,
        prompt_ids: *const i32,
        len: u32,
        out_mtp_seeded: *mut bool,
    ) -> u32;
    fn m5x_get_last_profile(eng: *const RawEngine, out: *mut M5xProfile);
}

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub max_seq_len: u32,
    pub max_chunk: u32,
    pub enable_mtp: bool,
    pub dense_quant_mode: u32,
    pub head_quant_mode: u32,
    pub moe_quant_mode: u32,
    pub swift_thresh: f32,
    pub safe_draft_k: u32,
    pub kv_int8: bool,
    pub enable_profile: bool,
}

pub struct M5xEngine {
    ptr: *mut RawEngine,
    pub dim: u32,
    pub max_seq_len: u32,
    pub max_chunk: u32,
    pub vocab_size: usize,
    pub mtp_depth: u32,
}

unsafe impl Send for M5xEngine {}

impl M5xEngine {
    pub fn new(
        model_dir: &Path,
        shader_dir: &Path,
        cache_dir: &Path,
        model_cfg: &ModelConfig,
        opts: &EngineOptions,
        shortlist: Option<&[i32]>,
    ) -> Result<Self, String> {
        let c_model = CString::new(model_dir.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let c_shader = CString::new(shader_dir.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
        let c_cache = CString::new(cache_dir.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;

        let raw_blocks: Vec<RawBlockSpec> = model_cfg
            .blocks
            .iter()
            .map(|b| RawBlockSpec {
                block_idx: b.block_idx,
                mixer_sublayer_idx: b.mixer_sublayer_idx,
                ffn_sublayer_idx: b.ffn_sublayer_idx,
                mixer_kind: b.mixer as u32,
                ffn_kind: b.ffn as u32,
                has_indexer: b.has_indexer,
            })
            .collect();

        let (sl_ptr, sl_len) = match shortlist {
            Some(s) if !s.is_empty() => (s.as_ptr(), s.len() as u32),
            _ => (std::ptr::null(), 0),
        };
        let mtp_depth = model_cfg.raw.mtp.as_ref().map(|m| m.depth).unwrap_or(3);

        let raw_cfg = RawConfig {
            model_dir: c_model.as_ptr(),
            shader_dir: c_shader.as_ptr(),
            cache_dir: c_cache.as_ptr(),
            dim: model_cfg.raw.dim,
            hidden_dim: model_cfg.raw.hidden_dim,
            vocab_size: model_cfg.raw.vocab_size,
            n_heads: model_cfg.raw.n_heads,
            n_kv_heads: model_cfg.raw.n_kv_heads,
            head_dim: model_cfg.raw.head_dim,
            norm_eps: model_cfg.raw.norm_eps,
            relu2_clamp_scale: model_cfg.raw.squared_relu_tanh_clamp_scale,
            num_residuals: model_cfg.raw.residual.wide_residual.num_residuals,
            wide_max_forget: model_cfg.raw.residual.wide_residual.retention.max_forget,
            gdp_n_heads: model_cfg.raw.gdp.n_v_heads,
            gdp_qk_dim: model_cfg.raw.gdp.qk_head_dim,
            gdp_v_dim: model_cfg.raw.gdp.v_head_dim,
            gdp_conv_k: model_cfg.raw.gdp.conv_kernel_size,
            gdp_num_hh: model_cfg.raw.gdp.num_householder,
            gdp_has_decay_lb: model_cfg.gdp_has_decay_lb,
            gdp_decay_lb: model_cfg.gdp_decay_lb,
            dsa_topk: model_cfg.raw.dsa.topk,
            dsa_idx_heads: model_cfg.raw.dsa.n_heads,
            dsa_idx_dim: model_cfg.raw.dsa.head_dim,
            dsa_idx_norm_eps: model_cfg.raw.dsa.norm_eps.unwrap_or(1e-6),
            moe_num_experts: model_cfg.raw.moe.num_experts,
            moe_topk: model_cfg.raw.moe.num_experts_per_tok,
            moe_routed_scale: model_cfg.raw.moe.routed_scale,
            moe_hidden_dim: model_cfg.raw.moe.expert_hidden_dim,
            moe_latent_dim: model_cfg.raw.moe.expert_latent_dim,
            moe_router_bias_on_logits: model_cfg.router_bias_on_logits,
            enable_mtp: opts.enable_mtp,
            mtp_depth,
            mtp_has_shortcut: model_cfg.mtp_has_shortcut,
            blocks: raw_blocks.as_ptr(),
            n_blocks: raw_blocks.len() as u32,
            max_seq_len: opts.max_seq_len,
            max_chunk: opts.max_chunk,
            dense_quant_mode: opts.dense_quant_mode,
            head_quant_mode: opts.head_quant_mode,
            moe_quant_mode: opts.moe_quant_mode,
            swift_thresh: opts.swift_thresh,
            safe_draft_k: opts.safe_draft_k,
            kv_int8: opts.kv_int8,
            enable_profile: opts.enable_profile,
            shortlist_ids: sl_ptr,
            shortlist_len: sl_len,
        };

        let ptr = unsafe { m5x_create(&raw_cfg) };
        if ptr.is_null() {
            return Err("m5x_create returned null".into());
        }
        Ok(Self {
            ptr,
            dim: model_cfg.raw.dim,
            max_seq_len: opts.max_seq_len,
            max_chunk: opts.max_chunk,
            vocab_size: model_cfg.raw.vocab_size as usize,
            mtp_depth,
        })
    }

    pub fn reset_state(&mut self) {
        unsafe { m5x_reset_state(self.ptr) }
    }

    pub fn has_mtp(&self) -> bool {
        unsafe { m5x_has_mtp(self.ptr) }
    }

    pub fn pinned_gib(&self) -> f64 {
        unsafe { m5x_pinned_gib(self.ptr) }
    }

    pub fn forward(
        &mut self,
        tokens: &[i32],
        start_pos: u32,
        return_all_logits: bool,
        is_spec_verify: bool,
        greedy_only: bool,
    ) -> (i32, f64) {
        let mut gpu_ms = 0.0f64;
        let tok = unsafe {
            m5x_forward(
                self.ptr,
                tokens.as_ptr(),
                tokens.len() as u32,
                start_pos,
                return_all_logits,
                is_spec_verify,
                greedy_only,
                &mut gpu_ms,
            )
        };
        (tok, gpu_ms)
    }

    pub fn commit_spec(&mut self, n_keep: u32) {
        unsafe { m5x_commit_spec(self.ptr, n_keep) }
    }

    pub fn set_mtp_hidden_slot(&mut self, slot: u32) {
        unsafe { m5x_set_mtp_hidden_slot(self.ptr, slot) }
    }

    pub fn commit_and_draft_mtp(
        &mut self,
        n_keep: u32,
        accepted_drafts: &[i32],
        cur_pos: u32,
        next_tok: i32,
        k_steps: u32,
        use_shortlist: bool,
    ) -> (Vec<i32>, Vec<f32>, f64) {
        let k = k_steps as usize;
        let mut drafts = vec![0i32; k];
        let mut conf = vec![0.0f32; k];
        let mut gpu_ms = 0.0f64;
        unsafe {
            m5x_commit_and_draft_mtp(
                self.ptr,
                n_keep,
                if accepted_drafts.is_empty() { std::ptr::null() } else { accepted_drafts.as_ptr() },
                accepted_drafts.len() as u32,
                cur_pos,
                next_tok,
                k_steps,
                use_shortlist,
                drafts.as_mut_ptr(),
                conf.as_mut_ptr(),
                &mut gpu_ms,
            );
        }
        (drafts, conf, gpu_ms)
    }

    pub fn commit_and_seed_mtp(&mut self, n_keep: u32, accepted_drafts: &[i32], cur_pos: u32) {
        unsafe {
            m5x_commit_and_seed_mtp(
                self.ptr,
                n_keep,
                if accepted_drafts.is_empty() { std::ptr::null() } else { accepted_drafts.as_ptr() },
                accepted_drafts.len() as u32,
                cur_pos,
            );
        }
    }

    pub fn shortlist_ids(&self) -> &[i32] {
        unsafe {
            let n = m5x_shortlist_len(self.ptr) as usize;
            let p = m5x_shortlist_ids(self.ptr);
            if n == 0 || p.is_null() { &[] } else { std::slice::from_raw_parts(p, n) }
        }
    }

    pub fn mtp_draft_step(
        &mut self,
        tok: i32,
        pos: u32,
        use_shortlist: bool,
        greedy_only: bool,
    ) -> (i32, usize, f64) {
        let mut vlen = 0u32;
        let mut gpu_ms = 0.0f64;
        let id = unsafe {
            m5x_mtp_draft_step(self.ptr, tok, pos, use_shortlist, greedy_only, &mut vlen, &mut gpu_ms)
        };
        (id, vlen as usize, gpu_ms)
    }

    pub fn logits_slice_len(&self, slot: u32, len: usize) -> &[f32] {
        unsafe {
            let p = m5x_logits_ptr(self.ptr, slot);
            std::slice::from_raw_parts(p, len)
        }
    }

    pub fn mtp_ingest(&mut self, next_tokens: &[i32], start_pos: u32) {
        if next_tokens.is_empty() {
            return;
        }
        unsafe {
            m5x_mtp_ingest(self.ptr, next_tokens.as_ptr(), next_tokens.len() as u32, start_pos)
        }
    }

    pub fn mtp_draft(
        &mut self,
        last_tok: i32,
        start_pos: u32,
        k_steps: u32,
        use_shortlist: bool,
    ) -> (Vec<i32>, Vec<f32>, f64) {
        let k = k_steps as usize;
        let mut drafts = vec![0i32; k];
        let mut conf = vec![0.0f32; k];
        let mut gpu_ms = 0.0f64;
        unsafe {
            m5x_mtp_draft(
                self.ptr,
                last_tok,
                start_pos,
                k_steps,
                use_shortlist,
                drafts.as_mut_ptr(),
                conf.as_mut_ptr(),
                &mut gpu_ms,
            );
        }
        (drafts, conf, gpu_ms)
    }

    pub fn set_tree_mode(&mut self, tree_b_slot: u32) {
        unsafe { m5x_set_tree_mode(self.ptr, tree_b_slot) }
    }

    pub fn set_next_commit_branch_b(&mut self, branch_b: bool) {
        unsafe { m5x_set_next_commit_branch_b(self.ptr, branch_b) }
    }

    pub fn last_draft_runner_up(&self) -> (i32, f32) {
        let mut margin = 100.0f32;
        let id = unsafe { m5x_last_draft_runner_up(self.ptr, &mut margin) };
        (id, margin)
    }

    pub fn set_gpu_sampler(&mut self, temperature: f32, min_p: f32, seed: u64) {
        unsafe { m5x_set_gpu_sampler(self.ptr, temperature, min_p, seed) }
    }

    pub fn sample_logits(
        &mut self,
        slot: u32,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        rng_state: &mut u64,
    ) -> i32 {
        unsafe { m5x_sample_logits(self.ptr, slot, temperature, top_p, min_p, rng_state) }
    }

    pub fn argmax_slot(&self, slot: u32) -> i32 {
        unsafe { m5x_argmax_slot(self.ptr, slot) }
    }

    pub fn logits_slice(&self, slot: u32) -> &[f32] {
        unsafe {
            let p = m5x_logits_ptr(self.ptr, slot);
            std::slice::from_raw_parts(p, self.vocab_size)
        }
    }

    pub fn save_snapshot(&mut self, seq: &[i32], mtp_seeded: bool, pinned: bool) {
        unsafe { m5x_save_snapshot(self.ptr, seq.as_ptr(), seq.len() as u32, mtp_seeded, pinned) }
    }

    pub fn restore_best_prefix(&mut self, prompt: &[i32]) -> (u32, bool) {
        let mut mtp_seeded = false;
        let n = unsafe {
            m5x_restore_best_prefix(self.ptr, prompt.as_ptr(), prompt.len() as u32, &mut mtp_seeded)
        };
        (n, mtp_seeded)
    }

    pub fn last_profile(&self) -> M5xProfile {
        let mut out = M5xProfile::default();
        unsafe { m5x_get_last_profile(self.ptr, &mut out) };
        out
    }
}

impl Drop for M5xEngine {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { m5x_destroy(self.ptr) }
        }
    }
}
