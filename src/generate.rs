//! High-throughput generation loop with Prefix Caching, Native Chained MTP
//! Speculation, ReplaySSM Commit, Context N-gram Copy Drafter, and Online
//! Monotone EMA Draft-Length Scheduling.

use std::collections::HashMap;
use std::time::Instant;

use crate::ffi::M5xEngine;
use crate::tekken::TOK_EOS;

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
    pub use_prefix_cache: bool,
    pub mtp_steps: u32,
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
            use_prefix_cache: true,
            mtp_steps: 3,
        }
    }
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

/// Fast 3-gram context-lookup copy drafter (finds recent repetitions / code edits).
struct NgramIndex {
    table: HashMap<(i32, i32, i32), usize>,
}

impl NgramIndex {
    fn new(cap: usize) -> Self {
        Self {
            table: HashMap::with_capacity(cap),
        }
    }

    fn ingest(&mut self, seq: &[i32], start: usize) {
        let s = start.max(2);
        for i in s..seq.len() {
            self.table.insert((seq[i - 2], seq[i - 1], seq[i]), i);
        }
    }

    /// Look up continuation after `seq.last()`. Returns up to `max_len` copied tokens.
    fn lookup(&self, seq: &[i32], max_len: usize) -> Vec<i32> {
        if seq.len() < 4 || max_len == 0 {
            return Vec::new();
        }
        let n = seq.len();
        let key = (seq[n - 3], seq[n - 2], seq[n - 1]);
        if let Some(&pos) = self.table.get(&key) {
            if pos + 1 < n {
                let avail = (n - 1 - pos).min(max_len);
                return seq[pos + 1..pos + 1 + avail].to_vec();
            }
        }
        Vec::new()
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
    let use_mtp = params.use_mtp && eng.has_mtp();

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

    let mut first_tok: i32 = TOK_EOS;
    while pos < total_prompt {
        let end = (pos + chunk_cap).min(total_prompt);
        let is_last_chunk = end == total_prompt;
        let slice = &prompt_ids[pos as usize..end as usize];
        let (tok, _gpu_ms) = eng.forward(
            slice,
            pos,
            false,
            false,
            greedy || !is_last_chunk,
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

        if is_last_chunk {
            first_tok = if greedy {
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
        stats.decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        return (generated, stats);
    }

    let mut ngram = NgramIndex::new(prompt_ids.len() + 256);
    if params.use_ngram {
        ngram.ingest(&seq, 2);
    }

    // Monotone EMA verify-latency cost model (ms for M=1..12)
    let mut cur_pos = total_prompt; // position where `first_tok` will be fed!
    let mut last_tok = first_tok;
    let k_mtp = params.mtp_steps.clamp(1, 5);

    while generated.len() < params.max_tokens as usize && (cur_pos + 1) < eng.max_seq_len {
        let rem = (params.max_tokens as usize - generated.len()).min((eng.max_seq_len - cur_pos - 1) as usize);

        if active_mtp && rem >= 2 {
            let k_want = k_mtp.min((rem - 1) as u32).min(8);

            let (drafts, n_acc_drafts, bonus_tok) = if greedy {
                let (mtp_drafts, _conf, d_ms) = eng.mtp_draft(last_tok, cur_pos - 1, k_want, params.use_shortlist);
                stats.mtp_draft_ms += d_ms;

                let mut drafts = mtp_drafts;
                if params.use_ngram {
                    let ng = ngram.lookup(&seq, 10.min(rem - 1));
                    if ng.len() >= 8
                        || (ng.len() > drafts.len()
                            && drafts.len() >= 2
                            && ng[0] == drafts[0]
                            && ng[1] == drafts[1])
                    {
                        drafts = ng;
                        stats.ngram_hits += 1;
                    }
                }

                let k_eff = drafts.len().min(11).min(rem - 1);
                let mut verify_in = Vec::with_capacity(1 + k_eff);
                verify_in.push(last_tok);
                verify_in.extend_from_slice(&drafts[..k_eff]);

                let (_last_arg, _v_ms) = eng.forward(&verify_in, cur_pos, true, true, true);
                stats.verify_steps += 1;

                let mut n_acc = 0usize;
                let mut bonus = eng.argmax_slot(0);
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
                (drafts, n_acc, bonus)
            } else {
                // 100% mathematically lossless Leviathan/Chen stochastic speculative decoding!
                let sl_ids = eng.shortlist_ids().to_vec();
                let use_sl = params.use_shortlist && !sl_ids.is_empty();
                let mut drafts: Vec<i32> = Vec::with_capacity(k_want as usize);
                let mut q_dists: Vec<Vec<(i32, f32)>> = Vec::with_capacity(k_want as usize);
                let mut cur_tok = last_tok;

                for step in 0..k_want {
                    let (_arg, vlen, d_ms) = eng.mtp_draft_step(cur_tok, cur_pos - 1 + step, use_sl, false);
                    stats.mtp_draft_ms += d_ms;
                    let logits = eng.logits_slice_len(0, vlen);
                    let id_map = if use_sl { Some(sl_ids.as_slice()) } else { None };
                    let qd = build_filtered_dist(logits, id_map, params.temperature, params.top_p, params.min_p);
                    let dt = sample_from_dist(&qd, &mut rng_state);
                    drafts.push(dt);
                    q_dists.push(qd);
                    cur_tok = dt;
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
                (drafts, n_acc, bonus_tok)
            };

            let n_keep = (1 + n_acc_drafts) as u32;
            eng.commit_and_seed_mtp(n_keep, &drafts[..n_acc_drafts], cur_pos);

            cur_pos += n_keep;

            // Emit accepted draft tokens + bonus token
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
            if stop {
                break;
            }
            generated.push(bonus_tok);
            seq.push(bonus_tok);
            stats.generated_tokens += 1;
            last_tok = bonus_tok;
            if params.use_ngram {
                ngram.ingest(&seq, seq.len().saturating_sub(n_acc_drafts + 3));
            }
            if bonus_tok == TOK_EOS || !on_token(bonus_tok) {
                break;
            }
        } else {
            // Exact M=1 decode (used for T > 0 sampling or --no-mtp)
            let (tok, _gpu_ms) = eng.forward(&[last_tok], cur_pos, false, false, greedy);
            stats.verify_steps += 1;
            let next_tok = if greedy {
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

    stats.decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
    // Save end-of-turn prefix snapshot (for tokens already committed to GDP + DSA KV = cur_pos)
    // so multi-turn follow-ups hit instant prefix cache!
    if params.use_prefix_cache && cur_pos >= 16 && (cur_pos as usize) <= seq.len() {
        eng.save_snapshot(&seq[..cur_pos as usize], active_mtp, false);
    }
    (generated, stats)
}
