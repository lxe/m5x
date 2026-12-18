//! High-throughput generation loop with Prefix Caching, Native Chained MTP
//! Speculation, ReplaySSM Commit, Context N-gram Copy Drafter, and Online
//! Monotone EMA Draft-Length Scheduling.

use std::collections::HashMap;
use std::time::Instant;

use crate::burst::{BurstDrafter, BurstSource, json_escape_shadow, prefix_lines_shadow};
use crate::ffi::M5xEngine;
use crate::tekken::{TOK_END_AVAILABLE_TOOLS, TOK_END_SYSTEM_PROMPT, TOK_EOS};

#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub use_mtp: bool,
    pub use_shortlist: bool,
    pub use_ngram: bool,
    pub burst_edit: bool,
    pub use_prefix_cache: bool,
    pub mtp_steps: u32,
    pub digit0_id: i32,
    pub shadow_views: Vec<Vec<i32>>,
    pub prediction: Vec<i32>,
    pub prediction_esc: Vec<i32>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.005,
            seed: 42,
            use_mtp: true,
            use_shortlist: true,
            use_ngram: true,
            burst_edit: true,
            use_prefix_cache: true,
            mtp_steps: 3,
            digit0_id: 1048,
            shadow_views: Vec::new(),
            prediction: Vec::new(),
            prediction_esc: Vec::new(),
        }
    }
}

/// Build lazy shadow token views (JSON-escaped, `+`-prefixed diff, space-prefixed diff)
/// when prompt has enough tokens (>= 128) so agentic write/edit tool calls hit verbatim copies!
pub fn build_shadow_views(tok: &crate::tekken::TekkenTokenizer, prompt_ids: &[i32]) -> Vec<Vec<i32>> {
    if prompt_ids.len() < 128 {
        return Vec::new();
    }
    let slice = if prompt_ids.len() > 32_768 {
        &prompt_ids[prompt_ids.len() - 32_768..]
    } else {
        prompt_ids
    };
    let text = tok.decode_tokens(slice, true);
    if text.len() < 128 {
        return Vec::new();
    }
    let json_esc = json_escape_shadow(&text);
    let plus_diff = prefix_lines_shadow(&text, '+');
    let sp_diff = prefix_lines_shadow(&text, ' ');
    vec![
        tok.encode_text(&json_esc),
        tok.encode_text(&plus_diff),
        tok.encode_text(&sp_diff),
    ]
}

#[derive(Debug, Default, Clone)]
pub struct GenStats {
    pub prompt_tokens: u32,
    pub cached_tokens: u32,
    pub generated_tokens: u32,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub verify_steps: u32,
    pub ngram_hits: u32,
    pub burst_steps: u32,
    pub burst_drafted: u32,
    pub burst_accepted: u32,
    pub mtp_draft_ms: f64,
}

impl GenStats {
    pub fn prefill_tok_s(&self) -> f64 {
        let computed = self.prompt_tokens.saturating_sub(self.cached_tokens);
        if self.prefill_ms > 0.0 && computed > 0 {
            (computed as f64) * 1000.0 / self.prefill_ms
        } else {
            0.0
        }
    }

    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms > 0.0 && self.generated_tokens > 0 {
            (self.generated_tokens as f64) * 1000.0 / self.decode_ms
        } else {
            0.0
        }
    }

    pub fn avg_tokens_per_step(&self) -> f64 {
        if self.verify_steps > 0 {
            self.generated_tokens as f64 / self.verify_steps as f64
        } else {
            1.0
        }
    }
}

/// True O(N) Suffix Automaton with Shadow Views (raw + JSON-escaped + diff-prefixed)
/// for exact longest-suffix verbatim copy drafting (up to 31 tokens for wide NAX verify!).
#[derive(Clone)]
struct SamState {
    len: usize,
    link: i32,
    last_pos: usize, // most recent end position in `corpus`
    prev_pos: usize, // second-most-recent end position (so live self-tail never masks prompt/shadow match!)
    next: HashMap<i32, usize>,
}

struct NgramIndex {
    corpus: Vec<i32>,
    states: Vec<SamState>,
    last: usize,
    raw_len: usize,
}

impl NgramIndex {
    fn new(cap: usize) -> Self {
        let mut states = Vec::with_capacity(cap.saturating_mul(2).max(64));
        states.push(SamState {
            len: 0,
            link: -1,
            last_pos: 0,
            prev_pos: usize::MAX,
            next: HashMap::new(),
        });
        Self {
            corpus: Vec::with_capacity(cap),
            states,
            last: 0,
            raw_len: 0,
        }
    }

    fn push_one(&mut self, tok: i32, is_raw: bool) {
        let pos = self.corpus.len();
        self.corpus.push(tok);
        if is_raw {
            self.raw_len = pos + 1;
        }
        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: 0,
            last_pos: pos,
            prev_pos: usize::MAX,
            next: HashMap::new(),
        });
        let mut p = self.last as i32;
        while p != -1 {
            let pu = p as usize;
            if self.states[pu].next.contains_key(&tok) {
                break;
            }
            self.states[pu].next.insert(tok, cur);
            p = self.states[pu].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let pu = p as usize;
            let q = self.states[pu].next[&tok];
            if self.states[pu].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut cloned = self.states[q].clone();
                cloned.len = self.states[pu].len + 1;
                self.states.push(cloned);
                let mut pp = p;
                while pp != -1 {
                    let ppu = pp as usize;
                    if self.states[ppu].next.get(&tok).copied() == Some(q) {
                        self.states[ppu].next.insert(tok, clone);
                        pp = self.states[ppu].link;
                    } else {
                        break;
                    }
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        // Propagate most recent end-position up a bounded suffix-link chain (fast O(1) amortized)
        let mut up = self.states[cur].link;
        let mut hops = 0u32;
        while up > 0 && hops < 24 {
            let uu = up as usize;
            let old_p = self.states[uu].last_pos;
            if old_p != pos {
                self.states[uu].prev_pos = old_p;
                self.states[uu].last_pos = pos;
            }
            up = self.states[uu].link;
            hops += 1;
        }
        self.last = cur;
    }

    fn ingest_shadow(&mut self, views: &[Vec<i32>]) {
        for v in views {
            if v.len() < 4 { continue; }
            self.push_one(i32::MAX, false);
            for &t in v {
                self.push_one(t, false);
            }
        }
        if !views.is_empty() {
            self.push_one(i32::MAX, false);
        }
    }

    fn ingest(&mut self, seq: &[i32], start: usize) {
        for &t in &seq[start.min(seq.len())..] {
            self.push_one(t, true);
        }
    }

    /// Find longest suffix match of `seq` in the SAM (raw + shadow views), returning `(match_len, continuation)`.
    fn lookup_scored(&self, seq: &[i32], max_len: usize) -> (usize, Vec<i32>) {
        if seq.len() < 4 || max_len == 0 || self.corpus.len() < 4 {
            return (0, Vec::new());
        }
        // Walk backwards from tail (up to 64 tokens) to find the longest suffix present with a valid continuation!
        let max_probe = seq.len().min(64);
        let tail = &seq[seq.len() - max_probe..];
        let mut best_match = 0usize;
        let mut best_pos = 0usize;

        // Try longest suffixes first: walk from start offset `s` to end of `tail`
        // Even faster: run SAM forward over `tail` tracking matched state & len at the final token!
        let mut st = 0usize;
        let mut mlen = 0usize;
        for &tok in tail {
            while st != 0 && !self.states[st].next.contains_key(&tok) {
                st = self.states[st].link as usize;
                mlen = self.states[st].len;
            }
            if let Some(&nxt) = self.states[st].next.get(&tok) {
                st = nxt;
                mlen += 1;
            } else {
                st = 0;
                mlen = 0;
            }
        }
        // Walk suffix links from `st` until we find a state whose `last_pos` has a valid continuation (not self-tail, not sentinel!)
        let mut cur = st as i32;
        while cur > 0 {
            let cu = cur as usize;
            let eff_len = mlen.min(self.states[cu].len);
            if eff_len < 3 { break; }
            let cand = if self.states[cu].last_pos + 1 == self.raw_len {
                self.states[cu].prev_pos
            } else {
                self.states[cu].last_pos
            };
            if cand != usize::MAX
                && cand + 1 < self.corpus.len()
                && self.corpus[cand + 1] != i32::MAX
                && (cand + 1 != self.raw_len)
            {
                best_match = eff_len;
                best_pos = cand;
                break;
            }
            cur = self.states[cu].link;
            if cur > 0 {
                mlen = self.states[cur as usize].len;
            }
        }
        if best_match >= 3 {
            let mut out = Vec::with_capacity(max_len);
            let mut p = best_pos + 1;
            while p < self.corpus.len() && out.len() < max_len {
                let t = self.corpus[p];
                if t == i32::MAX { break; }
                // Stop if we hit the live generation boundary
                if p == self.raw_len { break; }
                out.push(t);
                p += 1;
            }
            if !out.is_empty() {
                return (best_match, out);
            }
        }
        (0, Vec::new())
    }
}

#[inline]
fn next_u01(state: &mut u64) -> f32 {
    let mut x = *state;
    if x == 0 { x = 0x9E3779B97F4A7C15; }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let r = x.wrapping_mul(0x2545F4914F6CDD1D);
    ((r >> 40) as f32) * (1.0f32 / 16777216.0f32)
}

/// Build exact filtered probability distribution (temperature + min_p + top_p)
/// as a compact list of (global_token_id, prob) summing to 1.0.
fn build_filtered_dist(
    logits: &[f32],
    id_map: Option<&[i32]>,
    temperature: f32,
    top_p: f32,
    min_p: f32,
) -> Vec<(i32, f32)> {
    let inv_t = 1.0f32 / temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_l { max_l = v; }
    }
    let cutoff = if min_p > 0.0 {
        max_l + temperature * min_p.ln()
    } else {
        max_l - 18.0 * temperature
    };

    let mut items: Vec<(i32, f32)> = Vec::with_capacity(64);
    let mut sum = 0.0f32;
    for (i, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            let p = ((v - max_l) * inv_t).exp();
            if p > 0.0 {
                let gid = match id_map {
                    Some(m) => m[i],
                    None => i as i32,
                };
                items.push((gid, p));
                sum += p;
            }
        }
    }
    if items.is_empty() || sum <= 0.0 {
        let mut best_i = 0usize;
        for (i, &v) in logits.iter().enumerate() {
            if v == max_l { best_i = i; break; }
        }
        let gid = match id_map { Some(m) => m[best_i], None => best_i as i32 };
        return vec![(gid, 1.0)];
    }

    if top_p > 0.0 && top_p < 0.9999 && items.len() > 1 {
        items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let thresh = sum * top_p;
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &items {
            cum += p;
            keep += 1;
            if cum >= thresh { break; }
        }
        items.truncate(keep.max(1));
        sum = cum;
    }

    let inv_sum = 1.0f32 / sum;
    for it in &mut items {
        it.1 *= inv_sum;
    }
    items
}

fn sample_from_dist(dist: &[(i32, f32)], rng: &mut u64) -> i32 {
    let u = next_u01(rng);
    let mut cum = 0.0f32;
    for &(id, p) in dist {
        cum += p;
        if u <= cum { return id; }
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}

#[inline]
fn lookup_prob(dist: &[(i32, f32)], tok: i32) -> f32 {
    for &(id, p) in dist {
        if id == tok { return p; }
    }
    0.0
}

fn sample_residual(p_dist: &[(i32, f32)], q_dist: &[(i32, f32)], rng: &mut u64) -> i32 {
    let mut res: Vec<(i32, f32)> = Vec::with_capacity(p_dist.len());
    let mut sum = 0.0f32;
    for &(id, p) in p_dist {
        let q = lookup_prob(q_dist, id);
        let d = (p - q).max(0.0);
        if d > 0.0 {
            res.push((id, d));
            sum += d;
        }
    }
    if sum <= 1e-12 || res.is_empty() {
        return sample_from_dist(p_dist, rng);
    }
    let inv = 1.0f32 / sum;
    let u = next_u01(rng);
    let mut cum = 0.0f32;
    for &(id, d) in &res {
        cum += d * inv;
        if u <= cum { return id; }
    }
    res.last().map(|x| x.0).unwrap_or_else(|| sample_from_dist(p_dist, rng))
}

pub fn run_generation_with_ready<FR, FT>(
    eng: &mut M5xEngine,
    prompt_ids: &[i32],
    params: &GenParams,
    mut on_ready: FR,
    mut on_token: FT,
) -> (Vec<i32>, GenStats)
where
    FR: FnMut(u32),
    FT: FnMut(i32) -> bool, // return false to stop early
{
    let mut stats = GenStats {
        prompt_tokens: prompt_ids.len() as u32,
        ..Default::default()
    };
    if prompt_ids.is_empty() || params.max_tokens == 0 {
        on_ready(0);
        return (Vec::new(), stats);
    }

    let greedy = params.temperature <= 1e-5;
    let gpu_gumbel = !greedy && params.top_p >= 0.9999;
    let gpu_fast_path = greedy || gpu_gumbel;
    let use_mtp = params.use_mtp && eng.has_mtp();
    if gpu_gumbel {
        eng.set_gpu_sampler(params.temperature, params.min_p, params.seed);
    } else {
        eng.set_gpu_sampler(0.0, 0.0, 0);
    }

    let mut rng_state = params.seed.wrapping_add(0x9E3779B97F4A7C15);

    // 1. Prefix cache restore
    let t_pf0 = Instant::now();
    let (cached_len, mut mtp_seeded) = if params.use_prefix_cache {
        eng.restore_best_prefix(prompt_ids)
    } else {
        eng.reset_state();
        (0, false)
    };
    stats.cached_tokens = cached_len;

    // 2. Chunked prefill of remaining prompt tokens
    let total_prompt = prompt_ids.len() as u32;
    let mut pos = cached_len;
    let chunk_cap = eng.max_chunk.max(1);

    // If MTP is enabled and prefix wasn't MTP-seeded, reset & prefill cleanly so MTP KV is complete
    // (or only enable MTP if mtp_seeded || cached_len == 0).
    let active_mtp = use_mtp && (cached_len == 0 || mtp_seeded);

    // Multi-anchor prompt-boundary checkpoint: pin a snapshot right after [/AVAILABLE_TOOLS]
    // (or [/SYSTEM_PROMPT]) so divergent conversations, retries, and parallel subagents share
    // instant TTFT on the system+tools prefix!
    let sys_anchor: Option<u32> = if params.use_prefix_cache && cached_len < total_prompt {
        prompt_ids
            .iter()
            .rposition(|&t| t == TOK_END_AVAILABLE_TOOLS)
            .or_else(|| prompt_ids.iter().rposition(|&t| t == TOK_END_SYSTEM_PROMPT))
            .map(|i| (i + 1) as u32)
            .filter(|&a| a > cached_len && a >= 64 && a + 16 < total_prompt)
    } else {
        None
    };

    let mut first_tok: i32 = TOK_EOS;
    while pos < total_prompt {
        let mut end = (pos + chunk_cap).min(total_prompt);
        if let Some(a) = sys_anchor {
            if pos < a && a < end {
                end = a;
            }
        }
        let is_last_chunk = end == total_prompt;
        let slice = &prompt_ids[pos as usize..end as usize];
        let (tok, _gpu_ms) = eng.forward(
            slice,
            pos,
            false,
            false,
            gpu_fast_path || !is_last_chunk,
        );

        // Maintain MTP KV cache completeness across prefill chunks!
        // For positions [pos..end-1]: next token is prompt_ids[p+1] (for p < total_prompt - 1).
        if active_mtp {
            let ingest_end = end.min(total_prompt - 1);
            if ingest_end > pos {
                let n_ing = (ingest_end - pos) as usize;
                // Note: last_hidden[0..n_ing-1] holds target hidden states for positions [pos..pos+n_ing-1]!
                eng.mtp_ingest(&prompt_ids[(pos as usize + 1)..(pos as usize + 1 + n_ing)], pos);
                mtp_seeded = true;
            }
            if is_last_chunk {
                // Save hidden state of the final prompt token (at slot slice.len()-1) for first MTP draft!
                eng.set_mtp_hidden_slot((slice.len() - 1) as u32);
            }
        }

        if sys_anchor == Some(end) {
            eng.save_snapshot(&prompt_ids[..end as usize], active_mtp && mtp_seeded, true);
        }

        if is_last_chunk {
            first_tok = if gpu_fast_path {
                tok
            } else {
                eng.sample_logits(0, params.temperature, params.top_p, params.min_p, &mut rng_state)
            };
        }
        pos = end;
    }

    stats.prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;
    on_ready(cached_len);

    // Save prompt prefix snapshot for multi-turn instant TTFT!
    if params.use_prefix_cache && prompt_ids.len() >= 16 && cached_len < total_prompt {
        eng.save_snapshot(prompt_ids, active_mtp && mtp_seeded, false);
    }

    // 3. Emit first generated token
    let mut seq: Vec<i32> = Vec::with_capacity(prompt_ids.len() + params.max_tokens as usize);
    seq.extend_from_slice(prompt_ids);

    let mut generated: Vec<i32> = Vec::with_capacity(params.max_tokens as usize);
    let t_dec0 = Instant::now();

    generated.push(first_tok);
    seq.push(first_tok);
    stats.generated_tokens = 1;
    stats.verify_steps = 1;

    if first_tok == TOK_EOS || !on_token(first_tok) || params.max_tokens == 1 {
        eng.set_gpu_sampler(0.0, 0.0, 0);
        stats.decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        return (generated, stats);
    }

    let use_burst = params.burst_edit && (params.use_ngram || !params.prediction.is_empty());
    let mut ngram = NgramIndex::new(if !use_burst && params.use_ngram { prompt_ids.len() + 256 } else { 0 });
    if !use_burst && params.use_ngram {
        if !params.shadow_views.is_empty() {
            ngram.ingest_shadow(&params.shadow_views);
        }
        ngram.ingest(&seq, 0);
    }
    let mut burst = BurstDrafter::new(params.digit0_id, prompt_ids.len());
    if use_burst {
        if !params.prediction.is_empty() {
            let esc = if params.prediction_esc.is_empty() { None } else { Some(params.prediction_esc.as_slice()) };
            burst.set_prediction(&params.prediction, esc);
        }
        if !params.shadow_views.is_empty() {
            burst.set_shadow_views(&params.shadow_views);
        }
    }

    // Online-calibrated monotone EMA verify-latency cost model (ms for M=1..12)
    // + calibrated MTP confidence + cursor-locked suffix copy drafter!
    let mut cur_pos = total_prompt; // position where `first_tok` will be fed!
    let mut last_tok = first_tok;
    let base_k = params.mtp_steps.clamp(1, 8);
    let mut ema_fwd = [0.0f64; 13];
    for m in 1..=12 {
        ema_fwd[m] = 8.0 + 1.4 * ((m - 1) as f64);
    }
    let mut fwd_seen = [0u32; 13];
    let mut spec_round: u32 = 0;
    let mut ema_draft_ms: f64 = 1.8;
    let mut ema_acc: f32 = 2.5;
    // Exact Basalt DraftPolicy::chance_rate (src/spec/draft_policy.cpp):
    // 9 fine bins near 1.0 + continuous stated-probability Bayesian shrinkage prior (weight 10, decay 0.98)
    // + stale-window probing when joint acceptance >= 0.85.
    const CHANCE_EDGES: [f32; 8] = [0.30, 0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.995];
    const CHANCE_PRIOR_N: f64 = 10.0;
    const CHANCE_DECAY: f64 = 0.98;
    let mut bin_ok = [0.0f64; 9];
    let mut bin_n = [0.0f64; 9];
    let conf_bin = |p: f32| -> usize {
        let mut b = 0usize;
        while b < 8 && p >= CHANCE_EDGES[b] {
            b += 1;
        }
        b
    };
    let mut copy_lock: u32 = 0;

    // Pre-drafted MTP buffer from fused commit_and_draft_mtp (eliminates 3-5 GPU syncs/step!)
    let mut pending_mtp: Option<(Vec<i32>, Vec<f32>)> = None;
    let default_tree_thresh: f32 = if eng.dim < 4096 { 2.2 } else { 1.0 };
    let tree_thresh: f32 = std::env::var("M5X_TREE_THRESH")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(default_tree_thresh);

    while generated.len() < params.max_tokens as usize && (cur_pos + 1) < eng.max_seq_len {
        let rem = (params.max_tokens as usize - generated.len()).min((eng.max_seq_len - cur_pos - 1) as usize);

        if active_mtp && rem >= 2 {
            // Adaptive draft horizon: escalate when model acceptance is high!
            let adapt_k: u32 = if ema_acc >= 4.2 {
                (base_k + 2).min(8)
            } else if ema_acc >= 3.0 {
                (base_k + 1).min(7)
            } else {
                base_k
            };
            let k_want = adapt_k.min((rem - 1) as u32).min(8);

            let (drafts, n_acc_drafts, bonus_tok, used_ngram) = if gpu_fast_path {
                let hist_prefix = &seq[..seq.len() - 1];
                let max_burst_k = 127usize.min(rem - 1).min((eng.max_seq_len.saturating_sub(cur_pos + 1)) as usize);
                let mut burst_meta: Option<(BurstSource, usize, usize)> = None;
                let mut normal_lk_meta: Option<(BurstSource, usize, usize, usize)> = None;

                let (mut drafts, used_ng, used_conf): (Vec<i32>, bool, Vec<f32>) = if use_burst {
                    if let Some(bp) = burst.plan_burst(hist_prefix, last_tok, max_burst_k) {
                        let _ = pending_mtp.take();
                        stats.ngram_hits += 1;
                        burst_meta = Some((bp.src, bp.pos, bp.match_len));
                        (bp.draft, true, Vec::new())
                    } else if let Some(ip) = burst.draft_inline(hist_prefix, last_tok, 11.min(rem - 1)) {
                        let _ = pending_mtp.take();
                        stats.ngram_hits += 1;
                        normal_lk_meta = Some((ip.src, ip.pos, ip.match_len, 0));
                        (ip.draft, true, Vec::new())
                    } else {
                        let (mtp_drafts, mtp_conf) = match pending_mtp.take() {
                            Some(p) if !p.0.is_empty() => p,
                            _ => {
                                let (d, c, d_ms) = eng.mtp_draft(last_tok, cur_pos - 1, k_want, params.use_shortlist);
                                stats.mtp_draft_ms += d_ms;
                                if d_ms > 0.2 && d_ms < 40.0 {
                                    ema_draft_ms = 0.85 * ema_draft_ms + 0.15 * d_ms;
                                }
                                (d, c)
                            }
                        };
                        let max_d = mtp_drafts.len().min(rem - 1).min(11);
                        let mut cum_p = 1.0f64;
                        let mut exp_tok = 1.0f64;
                        let mut best_k: usize = 1;
                        let mut best_rate = 0.0f64;
                        let mut cum_arr = [0.0f64; 12];
                        for k in 0..max_d {
                            let c = (mtp_conf[k] as f64).clamp(0.02, 0.995);
                            let bi = conf_bin(mtp_conf[k]);
                            let pk = ((bin_ok[bi] + CHANCE_PRIOR_N * c) / (bin_n[bi] + CHANCE_PRIOR_N)).clamp(0.02, 0.995);
                            cum_p *= pk;
                            cum_arr[k] = cum_p;
                            exp_tok += cum_p;
                            let m_tot = (k + 2).min(12);
                            let rate = exp_tok / (ema_draft_ms + ema_fwd[m_tot]);
                            if rate > best_rate {
                                best_rate = rate;
                                best_k = k + 1;
                            }
                        }
                        if best_k < max_d && best_k + 2 <= 12 {
                            let m_next = best_k + 2;
                            let stale = fwd_seen[m_next] == 0 || spec_round.saturating_sub(fwd_seen[m_next]) > 64;
                            if stale && cum_arr[best_k] >= 0.85 {
                                best_k += 1;
                            }
                        }
                        let mut dvec = mtp_drafts[..best_k].to_vec();
                        let cvec = mtp_conf[..best_k].to_vec();
                        // Hybrid MTP + Burst lookup extension: re-lock onto warm forward window in ONE step!
                        let off = dvec.len();
                        if let Some((esrc, epos, elen)) = burst.extend_neural_draft(hist_prefix, last_tok, &mut dvec, 11.min(rem - 1)) {
                            stats.ngram_hits += 1;
                            normal_lk_meta = Some((esrc, epos, elen, off));
                            (dvec, true, cvec)
                        } else {
                            (dvec, false, cvec)
                        }
                    }
                } else {
                    // Legacy NgramIndex path (when --no-burst-edit)
                    let ng_cand = if params.use_ngram {
                        let max_ng = 31.min(rem - 1);
                        let (mlen, mut ng) = ngram.lookup_scored(&seq, max_ng);
                        let allow_wide = greedy && ((mlen >= 10 && ng.len() >= 12) || (copy_lock > 0 && mlen >= 6 && ng.len() >= 12));
                        if !allow_wide && ng.len() > 11 {
                            ng.truncate(11);
                        }
                        if (greedy && ((mlen >= 6 && ng.len() >= 4) || (copy_lock > 0 && ng.len() >= 4))) || (gpu_gumbel && mlen >= 10 && ng.len() >= 6) {
                            Some(ng)
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    if let Some(ng) = ng_cand {
                        let _ = pending_mtp.take();
                        stats.ngram_hits += 1;
                        (ng, true, Vec::new())
                    } else {
                        let (mtp_drafts, mtp_conf) = match pending_mtp.take() {
                            Some(p) if !p.0.is_empty() => p,
                            _ => {
                                let (d, c, d_ms) = eng.mtp_draft(last_tok, cur_pos - 1, k_want, params.use_shortlist);
                                stats.mtp_draft_ms += d_ms;
                                if d_ms > 0.2 && d_ms < 40.0 {
                                    ema_draft_ms = 0.85 * ema_draft_ms + 0.15 * d_ms;
                                }
                                (d, c)
                            }
                        };
                        let ng_ext = if greedy && params.use_ngram && mtp_drafts.len() >= 2 {
                            let (mlen, ng) = ngram.lookup_scored(&seq, 11.min(rem - 1));
                            if ng.len() > mtp_drafts.len()
                                && ng[0] == mtp_drafts[0]
                                && (ng[1] == mtp_drafts[1] || mlen >= 4)
                            {
                                Some(ng)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(ng) = ng_ext {
                            stats.ngram_hits += 1;
                            (ng, true, Vec::new())
                        } else {
                            let max_d = mtp_drafts.len().min(rem - 1).min(11);
                            let mut cum_p = 1.0f64;
                            let mut exp_tok = 1.0f64;
                            let mut best_k: usize = 1;
                            let mut best_rate = 0.0f64;
                            let mut cum_arr = [0.0f64; 12];
                            for k in 0..max_d {
                                let c = (mtp_conf[k] as f64).clamp(0.02, 0.995);
                                let bi = conf_bin(mtp_conf[k]);
                                let pk = ((bin_ok[bi] + CHANCE_PRIOR_N * c) / (bin_n[bi] + CHANCE_PRIOR_N)).clamp(0.02, 0.995);
                                cum_p *= pk;
                                cum_arr[k] = cum_p;
                                exp_tok += cum_p;
                                let m_tot = (k + 2).min(12);
                                let rate = exp_tok / (ema_draft_ms + ema_fwd[m_tot]);
                                if rate > best_rate {
                                    best_rate = rate;
                                    best_k = k + 1;
                                }
                            }
                            if best_k < max_d && best_k + 2 <= 12 {
                                let m_next = best_k + 2;
                                let stale = fwd_seen[m_next] == 0 || spec_round.saturating_sub(fwd_seen[m_next]) > 64;
                                if stale && cum_arr[best_k] >= 0.85 {
                                    best_k += 1;
                                }
                            }
                            (mtp_drafts[..best_k].to_vec(), false, mtp_conf[..best_k].to_vec())
                        }
                    }
                };

                let k_eff = drafts.len().min(127).min(rem - 1).min((eng.max_seq_len.saturating_sub(cur_pos + 1)) as usize);
                let (runner_up_tok, top2_margin) = if greedy && !used_ng && tree_thresh > 0.0 {
                    eng.last_draft_runner_up()
                } else {
                    (-1, 100.0f32)
                };
                let use_tree = greedy
                    && !used_ng
                    && tree_thresh > 0.0
                    && k_eff >= 2
                    && k_eff <= 3
                    && rem >= 3
                    && cur_pos + 3 < eng.max_seq_len
                    && runner_up_tok >= 0
                    && runner_up_tok != drafts[0]
                    && top2_margin < tree_thresh;

                let mut verify_in = Vec::with_capacity(if use_tree { 4 } else { 1 + k_eff });
                verify_in.push(last_tok);
                if use_tree {
                    verify_in.push(drafts[0]);
                    verify_in.push(drafts[1]);
                    verify_in.push(runner_up_tok);
                    eng.set_tree_mode(3);
                } else {
                    verify_in.extend_from_slice(&drafts[..k_eff]);
                }
                let m_ver = verify_in.len();

                let (_last_arg, v_ms) = eng.forward(&verify_in, cur_pos, true, true, true);
                stats.verify_steps += 1;

                // Update monotone EMA verify-latency curve!
                spec_round = spec_round.saturating_add(1);
                if m_ver <= 12 && v_ms > 1.0 && v_ms < 250.0 {
                    fwd_seen[m_ver] = spec_round;
                    ema_fwd[m_ver] = 0.80 * ema_fwd[m_ver] + 0.20 * v_ms;
                    for j in (m_ver + 1)..=12 {
                        if ema_fwd[j] < ema_fwd[j - 1] + 0.6 {
                            ema_fwd[j] = ema_fwd[j - 1] + 0.6;
                        }
                    }
                    for j in (1..m_ver).rev() {
                        if ema_fwd[j] > ema_fwd[j + 1] {
                            ema_fwd[j] = ema_fwd[j + 1];
                        }
                    }
                }

                let mut n_acc = 0usize;
                let mut bonus = eng.argmax_slot(0);
                let mut hit_branch_b = false;
                if use_tree {
                    let pred0 = eng.argmax_slot(0);
                    if pred0 == drafts[0] {
                        n_acc = 1;
                        let pred1 = eng.argmax_slot(1);
                        if pred1 == drafts[1] {
                            n_acc = 2;
                            bonus = eng.argmax_slot(2);
                        } else {
                            bonus = pred1;
                        }
                    } else if pred0 == runner_up_tok {
                        n_acc = 1;
                        drafts = vec![runner_up_tok];
                        bonus = eng.argmax_slot(3);
                        hit_branch_b = true;
                        eng.set_next_commit_branch_b(true);
                    } else {
                        bonus = pred0;
                    }
                } else {
                    for i in 0..k_eff {
                        let pred = eng.argmax_slot(i as u32);
                        if pred == drafts[i] {
                            n_acc += 1;
                            bonus = eng.argmax_slot((i + 1) as u32);
                        } else {
                            bonus = pred;
                            break;
                        }
                    }
                }

                // Update BurstDrafter AIMD & warm cursor state
                if use_burst {
                    if let Some((bsrc, bpos, blen)) = burst_meta {
                        burst.on_burst_result(bsrc, bpos, blen, k_eff, n_acc, bonus, 127);
                        stats.burst_steps += 1;
                        stats.burst_drafted += k_eff as u32;
                        stats.burst_accepted += n_acc as u32;
                    } else {
                        burst.on_normal_result(k_eff, n_acc, bonus, normal_lk_meta);
                    }
                }

                // Update confidence calibration & acceptance EMA
                if !used_ng {
                    ema_acc = 0.85 * ema_acc + 0.15 * ((1 + n_acc) as f32);
                    if !hit_branch_b {
                        let eval_n = (n_acc + 1).min(used_conf.len()).min(if use_tree { 2 } else { 12 });
                        for k in 0..eval_n {
                            let bi = conf_bin(used_conf[k]);
                            let hit = if k < n_acc { 1.0f64 } else { 0.0f64 };
                            bin_ok[bi] = CHANCE_DECAY * bin_ok[bi] + hit;
                            bin_n[bi] = CHANCE_DECAY * bin_n[bi] + 1.0;
                        }
                    } else if !used_conf.is_empty() {
                        let bi = conf_bin(used_conf[0]);
                        bin_ok[bi] = CHANCE_DECAY * bin_ok[bi];
                        bin_n[bi] = CHANCE_DECAY * bin_n[bi] + 1.0;
                    }
                }
                if !use_burst {
                    if used_ng && n_acc >= 4 {
                        copy_lock = 3;
                    } else if copy_lock > 0 {
                        copy_lock -= 1;
                    }
                }

                (drafts, n_acc, bonus, used_ng)
            } else {
                // 100% mathematically lossless Leviathan/Chen stochastic speculative decoding
                // with cumulative-probability early stop!
                let sl_ids = eng.shortlist_ids().to_vec();
                let use_sl = params.use_shortlist && !sl_ids.is_empty();
                let mut drafts: Vec<i32> = Vec::with_capacity(k_want as usize);
                let mut q_dists: Vec<Vec<(i32, f32)>> = Vec::with_capacity(k_want as usize);
                let mut cur_tok = last_tok;
                let mut cum_p = 1.0f32;

                for step in 0..k_want {
                    let (_arg, vlen, d_ms) = eng.mtp_draft_step(cur_tok, cur_pos - 1 + step, use_sl, false);
                    stats.mtp_draft_ms += d_ms;
                    let logits = eng.logits_slice_len(0, vlen);
                    let id_map = if use_sl { Some(sl_ids.as_slice()) } else { None };
                    let qd = build_filtered_dist(logits, id_map, params.temperature, params.top_p, params.min_p);
                    let dt = sample_from_dist(&qd, &mut rng_state);
                    let p_dt = lookup_prob(&qd, dt);
                    drafts.push(dt);
                    q_dists.push(qd);
                    cur_tok = dt;
                    cum_p *= p_dt;
                    if step >= 1 && cum_p < 0.18 {
                        break;
                    }
                }

                let k_eff = drafts.len();
                let mut verify_in = Vec::with_capacity(1 + k_eff);
                verify_in.push(last_tok);
                verify_in.extend_from_slice(&drafts);

                let (_last_arg, _v_ms) = eng.forward(&verify_in, cur_pos, true, true, false);
                stats.verify_steps += 1;

                let mut n_acc = 0usize;
                let mut bonus: Option<i32> = None;
                for i in 0..k_eff {
                    let p_dist = build_filtered_dist(
                        eng.logits_slice(i as u32),
                        None,
                        params.temperature,
                        params.top_p,
                        params.min_p,
                    );
                    let d_tok = drafts[i];
                    let p_val = lookup_prob(&p_dist, d_tok);
                    let q_val = lookup_prob(&q_dists[i], d_tok).max(1e-12);
                    let u = next_u01(&mut rng_state);
                    if u * q_val <= p_val {
                        n_acc += 1;
                    } else {
                        bonus = Some(sample_residual(&p_dist, &q_dists[i], &mut rng_state));
                        break;
                    }
                }
                let bonus_tok = match bonus {
                    Some(b) => b,
                    None => {
                        let p_last = build_filtered_dist(
                            eng.logits_slice(k_eff as u32),
                            None,
                            params.temperature,
                            params.top_p,
                            params.min_p,
                        );
                        sample_from_dist(&p_last, &mut rng_state)
                    }
                };
                (drafts, n_acc, bonus_tok, false)
            };

            let n_keep = (1 + n_acc_drafts) as u32;
            let commit_pos = cur_pos;
            cur_pos += n_keep;

            // Emit accepted draft tokens + bonus token FIRST so we know whether to pre-draft next step!
            let mut stop = false;
            for i in 0..n_acc_drafts {
                let t = drafts[i];
                generated.push(t);
                seq.push(t);
                stats.generated_tokens += 1;
                if t == TOK_EOS || !on_token(t) || generated.len() >= params.max_tokens as usize {
                    stop = true;
                    break;
                }
            }
            if !stop {
                generated.push(bonus_tok);
                seq.push(bonus_tok);
                stats.generated_tokens += 1;
                last_tok = bonus_tok;
                if !use_burst && params.use_ngram {
                    ngram.ingest(&seq, seq.len().saturating_sub(n_acc_drafts + 1));
                }
                if bonus_tok == TOK_EOS || !on_token(bonus_tok) || generated.len() >= params.max_tokens as usize {
                    stop = true;
                }
            }

            let rem_after = (params.max_tokens as usize).saturating_sub(generated.len())
                .min((eng.max_seq_len.saturating_sub(cur_pos + 1)) as usize);

            // Fused 1-CB commit + MTP KV ingest + hidden seed + next GPU-chained draft!
            // Skip redundant MTP pre-draft when BurstDrafter is locked onto a warm cursor!
            let skip_mtp_predraft = copy_lock > 0 || (use_burst && burst.is_burst_hot());
            if !stop && gpu_fast_path && rem_after >= 2 && !skip_mtp_predraft {
                let next_k: u32 = if ema_acc >= 4.2 {
                    (base_k + 2).min(8)
                } else if ema_acc >= 3.0 {
                    (base_k + 1).min(7)
                } else {
                    base_k
                };
                let k_next = next_k.min((rem_after - 1) as u32).min(8);
                let (nd, nc, d_ms) = eng.commit_and_draft_mtp(
                    n_keep,
                    &drafts[..n_acc_drafts],
                    commit_pos,
                    bonus_tok,
                    k_next,
                    params.use_shortlist,
                );
                stats.mtp_draft_ms += d_ms;
                if d_ms > 0.2 && d_ms < 40.0 {
                    ema_draft_ms = 0.85 * ema_draft_ms + 0.15 * d_ms;
                }
                pending_mtp = Some((nd, nc));
            } else {
                eng.commit_and_seed_mtp(n_keep, &drafts[..n_acc_drafts], commit_pos);
                let _ = used_ngram;
                pending_mtp = None;
            }

            if stop {
                break;
            }
        } else {
            // Exact M=1 decode (used for T > 0 sampling or --no-mtp)
            let (tok, _gpu_ms) = eng.forward(&[last_tok], cur_pos, false, false, gpu_fast_path);
            stats.verify_steps += 1;
            let next_tok = if gpu_fast_path {
                tok
            } else {
                eng.sample_logits(0, params.temperature, params.top_p, params.min_p, &mut rng_state)
            };
            cur_pos += 1;
            generated.push(next_tok);
            seq.push(next_tok);
            stats.generated_tokens += 1;
            last_tok = next_tok;
            if next_tok == TOK_EOS || !on_token(next_tok) {
                break;
            }
        }
    }

    eng.set_gpu_sampler(0.0, 0.0, 0);
    stats.decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
    // Save end-of-turn prefix snapshot (for tokens already committed to GDP + DSA KV = cur_pos)
    // so multi-turn follow-ups hit instant prefix cache!
    if params.use_prefix_cache && cur_pos >= 16 && (cur_pos as usize) <= seq.len() {
        eng.save_snapshot(&seq[..cur_pos as usize], active_mtp, false);
    }
    (generated, stats)
}
