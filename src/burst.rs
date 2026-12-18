//! Burst Speculative Editing (`--burst-edit`, ported from `q4x`):
//! - Flat zero-allocation intrusive 3-gram hash index (`FlatNgramIndex`)
//! - Warm forward-cursor re-locking (+16 score boost inside `[cursor, cursor + 512]`)
//! - AIMD adaptive burst sizing (`63 -> 127` tokens verified in a single Metal 4.1 NAX pass!)
//! - Hybrid inline MTP + Burst lookup extension (`extend_neural_draft`)
//! - Explicit OpenAI `prediction` buffers (with automatic JSON-escaped mirror)
//! - Lazy JSON-escaped + unified-diff (`+` / ` `) shadow views
//! - Degree 0..3 backward-difference polynomial numeric progression drafter

pub const BURST_SENTINEL: i32 = i32::MAX;
const BURST_N: usize = 3;
const BURST_LONG_N: usize = 8; // Dual-order 8-gram index (from Basalt suffix_drafter.hpp) prevents common 3-grams from evicting long-range matches!
const BURST_CAND: usize = 64;
const BURST_LONG_CAND: usize = 16;
const BURST_MAXLEN: usize = 64;
const BURST_NONE: u32 = u32::MAX;
const BURST_HSIZE: usize = 1 << 19; // 512K buckets (2 MiB, lazily allocated)
const BURST_HMASK: usize = BURST_HSIZE - 1;
const SHADOW_MAX_TOKENS: usize = 32_768;

/// Escape raw text the way JSON string literals (`"content": "..."` in `write_file`/`edit_file`)
/// serialize it, without outer quotes.
pub fn json_escape_shadow(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + raw.len() / 8 + 16);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Prefix every line of `raw` with `prefix` (e.g. `'+'` or `' '` for unified diffs).
pub fn prefix_lines_shadow(raw: &str, prefix: char) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(raw.len() + raw.len() / 16 + 10);
    out.push('\n');
    out.push(prefix);
    let bytes = raw.as_bytes();
    for (i, ch) in raw.char_indices() {
        out.push(ch);
        if ch == '\n' && i + 1 < bytes.len() {
            out.push(prefix);
        }
    }
    out
}

// ============================================================================
// Degree 0..3 Polynomial Numeric Progression Drafter
// ============================================================================

#[derive(Clone, Copy, Default)]
struct ColFit {
    ok: bool,
    deg: usize,
    at: usize,
    tab: [i64; 4],
}

impl ColFit {
    fn advance(&mut self) -> i64 {
        for k in (0..self.deg).rev() {
            self.tab[k] = self.tab[k].saturating_add(self.tab[k + 1]);
        }
        self.tab[0]
    }
}

fn fit_poly_column(v: &[i64]) -> Option<ColFit> {
    let t = v.len();
    if !(3..=8).contains(&t) {
        return None;
    }
    let mut lvl = [[0i64; 8]; 4];
    let mut len = [0usize; 4];
    for i in 0..t {
        lvl[0][i] = v[i];
    }
    len[0] = t;
    for k in 1..4 {
        len[k] = len[k - 1].saturating_sub(1);
        for i in 0..len[k] {
            lvl[k][i] = lvl[k - 1][i + 1].saturating_sub(lvl[k - 1][i]);
        }
    }
    for deg in 0..4 {
        let need = if deg == 0 { 3 } else { deg + 2 };
        if t < need || len[deg] < 2 {
            continue;
        }
        let c0 = lvl[deg][0];
        if (1..len[deg]).all(|i| lvl[deg][i] == c0) {
            let mut f = ColFit {
                ok: true,
                deg,
                at: 0,
                tab: [0; 4],
            };
            for k in 0..=deg {
                f.tab[k] = lvl[k][len[k] - 1];
            }
            return Some(f);
        }
    }
    None
}

/// Predicts repeating numeric tables, numbered lists, IDs, and coordinate arrays when digits
/// `'0'..'9'` map to consecutive token IDs `digit0_id..digit0_id + 9` (Tekken v15: `1048..=1057`).
pub fn numeric_progression_draft(
    history: &[i32],
    last_token: i32,
    digit0_id: i32,
    max_k: usize,
) -> Vec<i32> {
    if max_k == 0 || digit0_id < 0 || history.len() < 7 {
        return Vec::new();
    }
    let w = (history.len() + 1).min(400);
    let h_start = (history.len() + 1) - w;
    let mut h: Vec<i32> = Vec::with_capacity(w);
    h.extend_from_slice(&history[h_start..]);
    h.push(last_token);

    let isd = |t: i32| t >= digit0_id && t < digit0_id + 10;
    let n = h.len();
    let mut segs: Vec<(usize, usize, bool)> = Vec::with_capacity(96);
    let mut i = 0;
    while i < n {
        let d = isd(h[i]);
        let mut j = i + 1;
        while j < n && isd(h[j]) == d {
            j += 1;
        }
        segs.push((i, j, d));
        i = j;
    }
    if segs.len() > 1 {
        segs.remove(0);
    }
    let ns: Vec<usize> = segs
        .iter()
        .enumerate()
        .filter_map(|(k, &(_, _, d))| if d { Some(k) } else { None })
        .collect();
    let m = ns.len();
    if m < 4 {
        return Vec::new();
    }
    let ends_num = segs.last().map(|s| s.2).unwrap_or(false);
    let kn = if ends_num { m - 1 } else { m };
    let mut val = vec![-1i64; kn];
    for idx in 0..kn {
        let (s, e, _) = segs[ns[idx]];
        if e - s > 12 {
            continue;
        }
        let mut x = 0i64;
        for j in s..e {
            x = x * 10 + (h[j] - digit0_id) as i64;
        }
        val[idx] = x;
    }

    let sep_slice = |num_idx: usize| -> &[i32] {
        let (s, e, _) = segs[ns[num_idx] + 1];
        &h[s..e]
    };

    for p in 1..=8usize {
        if m < 3 * p + 1 {
            break;
        }
        let mut same = true;
        for idx in (m - 1 - 2 * p)..=(m - 2) {
            if sep_slice(idx) != sep_slice(idx - p) {
                same = false;
                break;
            }
        }
        if !same {
            continue;
        }
        let tsep = |c: usize| -> Option<usize> {
            let mut j = m as isize - 2;
            while j >= 0 && (j as usize) % p != c {
                j -= 1;
            }
            if j >= 0 { Some(j as usize) } else { None }
        };

        let mut fits = [ColFit::default(); 8];
        for c in 0..p {
            let mut v = Vec::with_capacity(6);
            let mut last_idx: Option<usize> = None;
            for idx in (0..kn).rev() {
                if v.len() >= 6 {
                    break;
                }
                if idx % p == c {
                    if val[idx] < 0 {
                        v.clear();
                        break;
                    }
                    if last_idx.is_none() {
                        last_idx = Some(idx);
                    }
                    v.push(val[idx]);
                }
            }
            v.reverse();
            if let (Some(li), Some(mut fit)) = (last_idx, fit_poly_column(&v)) {
                fit.at = li;
                fits[c] = fit;
            }
        }

        let mut number_at = |idx: usize| -> Option<i64> {
            let c = idx % p;
            if !fits[c].ok {
                return None;
            }
            let mut x = fits[c].tab[0];
            while fits[c].at < idx {
                x = fits[c].advance();
                fits[c].at += p;
            }
            if x >= 0 { Some(x) } else { None }
        };

        let mut toks: Vec<i32> = Vec::with_capacity(max_k + 16);
        let mut idx = m - 1;
        if ends_num {
            let Some(x) = number_at(idx) else { continue };
            let d = x.to_string();
            let (gs, ge, _) = *segs.last().unwrap();
            let lp = ge - gs;
            if d.len() < lp {
                continue;
            }
            let db = d.as_bytes();
            if !(0..lp).all(|j| (db[j] - b'0') as i32 == h[gs + j] - digit0_id) {
                continue;
            }
            for &ch in &db[lp..] {
                toks.push(digit0_id + (ch - b'0') as i32);
            }
            let Some(t) = tsep(idx % p) else { continue };
            toks.extend_from_slice(sep_slice(t));
        } else {
            let Some(t) = tsep(idx % p) else { continue };
            let tmpl = sep_slice(t);
            let (gs, ge, _) = *segs.last().unwrap();
            let lp = ge - gs;
            if lp > tmpl.len() || &h[gs..ge] != &tmpl[..lp] {
                continue;
            }
            toks.extend_from_slice(&tmpl[lp..]);
        }

        while toks.len() < max_k {
            idx += 1;
            let Some(x) = number_at(idx) else { break };
            for ch in x.to_string().bytes() {
                toks.push(digit0_id + (ch - b'0') as i32);
            }
            let Some(t) = tsep(idx % p) else { break };
            toks.extend_from_slice(sep_slice(t));
        }
        if !toks.is_empty() {
            toks.truncate(max_k);
            return toks;
        }
    }
    Vec::new()
}

// ============================================================================
// Flat Zero-Allocation 3-Gram Index + Warm Forward Cursor
// ============================================================================

#[derive(Default)]
pub struct FlatNgramIndex {
    head: Vec<u32>,
    prev: Vec<u32>,
    head8: Vec<u32>,
    prev8: Vec<u32>,
    pub tok: Vec<i32>,
}

impl FlatNgramIndex {
    #[inline]
    fn hash_slice(t: &[i32]) -> u64 {
        let mut h = 1469598103934665603u64;
        for &tok in t {
            h ^= (tok as u32) as u64;
            h = h.wrapping_mul(1099598103934665603u64 ^ 0x9e37_79b9_7f4a_7c15);
        }
        h
    }

    #[inline]
    fn bucket_of(t: &[i32]) -> usize {
        let h = Self::hash_slice(&t[..BURST_N]);
        ((h ^ (h >> 32)) as usize) & BURST_HMASK
    }

    #[inline]
    fn bucket_of_long(t: &[i32]) -> usize {
        let h = Self::hash_slice(&t[..BURST_LONG_N]);
        ((h ^ (h >> 32)) as usize) & BURST_HMASK
    }

    #[inline]
    fn has_sentinel_slice(t: &[i32]) -> bool {
        t.contains(&BURST_SENTINEL)
    }

    pub fn is_empty(&self) -> bool {
        self.tok.is_empty()
    }

    pub fn clear(&mut self) {
        if !self.head.is_empty() {
            self.head.fill(BURST_NONE);
        }
        if !self.head8.is_empty() {
            self.head8.fill(BURST_NONE);
        }
        self.prev.clear();
        self.prev8.clear();
        self.tok.clear();
    }

    pub fn truncate(&mut self, c: usize) {
        if c >= self.tok.len() {
            return;
        }
        if !self.head.is_empty() {
            let lo = c.max(BURST_N);
            for p in (lo..self.tok.len()).rev() {
                if !Self::has_sentinel_slice(&self.tok[p - BURST_N..p]) {
                    let b = Self::bucket_of(&self.tok[p - BURST_N..p]);
                    if self.head[b] == p as u32 {
                        self.head[b] = self.prev[p];
                    }
                }
                if p >= BURST_LONG_N && !Self::has_sentinel_slice(&self.tok[p - BURST_LONG_N..p]) {
                    let b8 = Self::bucket_of_long(&self.tok[p - BURST_LONG_N..p]);
                    if self.head8[b8] == p as u32 {
                        self.head8[b8] = self.prev8[p];
                    }
                }
            }
        }
        self.tok.truncate(c);
        self.prev.truncate(c);
        self.prev8.truncate(c);
    }

    pub fn sync(&mut self, src: &[i32], check_prefix: bool) {
        let mut c = self.tok.len().min(src.len());
        if check_prefix {
            let mut k = 0usize;
            while k < c && self.tok[k] == src[k] {
                k += 1;
            }
            c = k;
        }
        if c < self.tok.len() {
            self.truncate(c);
        }
        if src.len() > self.tok.len() {
            if self.head.is_empty() {
                self.head.resize(BURST_HSIZE, BURST_NONE);
                self.head8.resize(BURST_HSIZE, BURST_NONE);
            }
            let old_sz = self.tok.len();
            self.tok.extend_from_slice(&src[old_sz..]);
            self.prev.resize(src.len(), BURST_NONE);
            self.prev8.resize(src.len(), BURST_NONE);
            for p in old_sz.max(BURST_N)..src.len() {
                if !Self::has_sentinel_slice(&self.tok[p - BURST_N..p]) {
                    let b = Self::bucket_of(&self.tok[p - BURST_N..p]);
                    self.prev[p] = self.head[b];
                    self.head[b] = p as u32;
                }
                if p >= BURST_LONG_N && !Self::has_sentinel_slice(&self.tok[p - BURST_LONG_N..p]) {
                    let b8 = Self::bucket_of_long(&self.tok[p - BURST_LONG_N..p]);
                    self.prev8[p] = self.head8[b8];
                    self.head8[b8] = p as u32;
                }
            }
        }
    }

    pub fn build(&mut self, src: &[i32]) {
        self.clear();
        self.sync(src, false);
    }

    pub fn find(
        &self,
        tail: &[i32],
        cursor: Option<usize>,
        fwd_win: usize,
    ) -> Option<(usize, usize, bool)> {
        if tail.len() < BURST_N || self.head.is_empty() || self.tok.is_empty() {
            return None;
        }
        let tail_key = &tail[tail.len() - BURST_N..];
        if Self::has_sentinel_slice(tail_key) {
            return None;
        }

        // 1) O(1) fast path: check exact cursor continuation first.
        if let Some(cur) = cursor {
            if cur >= BURST_N && cur < self.tok.len() && self.tok[cur] != BURST_SENTINEL {
                let mut m = 0usize;
                let max_m = BURST_MAXLEN.min(cur).min(tail.len());
                while m < max_m
                    && self.tok[cur - 1 - m] != BURST_SENTINEL
                    && self.tok[cur - 1 - m] == tail[tail.len() - 1 - m]
                {
                    m += 1;
                }
                if m >= BURST_N {
                    return Some((cur, m, true));
                }
            }
        }

        // 2) Scan up to BURST_CAND most-recent occurrences in the 3-gram hash bucket.
        let b = Self::bucket_of(tail_key);
        let mut best_pos: Option<usize> = None;
        let mut best_len = 0usize;
        let mut best_score = 0usize;
        let mut best_dist = usize::MAX;
        let mut best_fwd = false;

        let mut p_u32 = self.head[b];
        let mut seen = 0usize;
        while p_u32 != BURST_NONE && seen < BURST_CAND {
            let p = p_u32 as usize;
            p_u32 = self.prev[p];
            seen += 1;

            if p >= self.tok.len() || self.tok[p] == BURST_SENTINEL {
                continue;
            }
            let mut m = 0usize;
            let max_m = BURST_MAXLEN.min(p).min(tail.len());
            while m < max_m
                && self.tok[p - 1 - m] != BURST_SENTINEL
                && self.tok[p - 1 - m] == tail[tail.len() - 1 - m]
            {
                m += 1;
            }
            if m < BURST_N {
                continue;
            }

            let in_fwd = cursor.is_some_and(|c| p >= c && p <= c.saturating_add(fwd_win));
            let dist = if in_fwd { p - cursor.unwrap() } else { usize::MAX };
            let score = m + if in_fwd { 16 } else { 0 };

            let better = if score > best_score {
                true
            } else if score == best_score {
                if in_fwd && best_fwd {
                    dist < best_dist
                } else {
                    m > best_len
                }
            } else {
                false
            };

            if better {
                best_pos = Some(p);
                best_len = m;
                best_score = score;
                best_dist = dist;
                best_fwd = in_fwd;
            }
        }

        // 3) Dual-order 8-gram fallback/extension: recovers long-range file matches whose
        //    3-gram bucket was evicted by >64 intervening boilerplate repetitions!
        if tail.len() >= BURST_LONG_N && !self.head8.is_empty() {
            let lkey = &tail[tail.len() - BURST_LONG_N..];
            if !Self::has_sentinel_slice(lkey) {
                let b8 = Self::bucket_of_long(lkey);
                let mut p_u32 = self.head8[b8];
                let mut seen8 = 0usize;
                while p_u32 != BURST_NONE && seen8 < BURST_LONG_CAND {
                    let p = p_u32 as usize;
                    p_u32 = self.prev8[p];
                    seen8 += 1;
                    if p >= self.tok.len() || self.tok[p] == BURST_SENTINEL {
                        continue;
                    }
                    let mut m = 0usize;
                    let max_m = BURST_MAXLEN.min(p).min(tail.len());
                    while m < max_m
                        && self.tok[p - 1 - m] != BURST_SENTINEL
                        && self.tok[p - 1 - m] == tail[tail.len() - 1 - m]
                    {
                        m += 1;
                    }
                    if m < BURST_LONG_N {
                        continue;
                    }
                    let in_fwd = cursor.is_some_and(|c| p >= c && p <= c.saturating_add(fwd_win));
                    let dist = if in_fwd { p - cursor.unwrap() } else { usize::MAX };
                    let score = m + if in_fwd { 16 } else { 0 };
                    let better = if score > best_score {
                        true
                    } else if score == best_score {
                        if in_fwd && best_fwd { dist < best_dist } else { m > best_len }
                    } else {
                        false
                    };
                    if better {
                        best_pos = Some(p);
                        best_len = m;
                        best_score = score;
                        best_dist = dist;
                        best_fwd = in_fwd;
                    }
                }
            }
        }

        best_pos.map(|p| (p, best_len, best_fwd))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstSource {
    None,
    Pred,
    Hist,
    Shadow,
    Numeric,
}

#[derive(Clone, Copy, Debug)]
pub struct BurstMatch {
    pub src: BurstSource,
    pub pos: usize,
    pub len: usize,
    pub fwd_hit: bool,
}

#[derive(Clone, Debug)]
pub struct BurstPlan {
    pub src: BurstSource,
    pub pos: usize,
    pub match_len: usize,
    pub draft: Vec<i32>,
}

pub struct BurstDrafter {
    digit0_id: i32,
    prompt_len: usize,

    pub pred_idx: FlatNgramIndex,
    pub hist_idx: FlatNgramIndex,
    pub shadow_idx: FlatNgramIndex,

    hist_rate: [f64; 4],
    pred_rate: [f64; 4],

    cursor_src: BurstSource,
    cursor_pos: Option<usize>,
    cursor_age: usize,
    pub burst_bet: usize,
    cooldown: usize,
    good: usize,
    bursts_seen: usize,
    clean_bursts: usize,

    fwd_win: usize,
    max_cursor_age: usize,
    hist_smin: usize,
    pred_smin: usize,
}

impl BurstDrafter {
    pub fn new(digit0_id: i32, prompt_len: usize) -> Self {
        Self {
            digit0_id,
            prompt_len,
            pred_idx: FlatNgramIndex::default(),
            hist_idx: FlatNgramIndex::default(),
            shadow_idx: FlatNgramIndex::default(),
            hist_rate: [0.30, 0.50, 0.70, 0.85],
            pred_rate: [0.75, 0.85, 0.92, 0.96],
            cursor_src: BurstSource::None,
            cursor_pos: None,
            cursor_age: 0,
            burst_bet: 63,
            cooldown: 0,
            good: 0,
            bursts_seen: 0,
            clean_bursts: 0,
            fwd_win: 512,
            max_cursor_age: 512,
            hist_smin: 4,
            pred_smin: 4,
        }
    }

    #[inline]
    fn bucket(len: usize) -> usize {
        if len <= 4 { 0 } else if len <= 8 { 1 } else if len <= 16 { 2 } else { 3 }
    }

    pub fn has_prediction(&self) -> bool {
        !self.pred_idx.is_empty()
    }

    /// True when the next step is almost certainly going to fire a burst (skip redundant MTP pre-draft!).
    pub fn is_burst_hot(&self) -> bool {
        self.cooldown == 0 && self.good >= self.hist_smin && self.cursor_pos.is_some() && self.cursor_age == 0
    }

    /// Install an explicit OpenAI `prediction` token buffer (raw + optional JSON-escaped mirror).
    pub fn set_prediction(&mut self, pred_tokens: &[i32], json_esc_mirror: Option<&[i32]>) {
        self.pred_idx.clear();
        if pred_tokens.is_empty() {
            return;
        }
        let raw_slice = &pred_tokens[..pred_tokens.len().min(SHADOW_MAX_TOKENS)];
        let mut buf: Vec<i32> = Vec::with_capacity(raw_slice.len() * 2 + 2);
        if let Some(esc) = json_esc_mirror {
            if !esc.is_empty() {
                buf.extend_from_slice(&esc[..esc.len().min(SHADOW_MAX_TOKENS)]);
                buf.push(BURST_SENTINEL);
            }
        }
        let raw_start = buf.len();
        buf.extend_from_slice(raw_slice);
        self.pred_idx.build(&buf);
        self.cursor_src = BurstSource::Pred;
        self.cursor_pos = Some(raw_start);
        self.cursor_age = 0;
        self.burst_bet = 63;
    }

    /// Install pre-tokenized shadow views (JSON-escaped, `+` diff, `' '` diff).
    pub fn set_shadow_views(&mut self, views: &[Vec<i32>]) {
        self.shadow_idx.clear();
        let mut buf: Vec<i32> = Vec::new();
        for v in views {
            if v.is_empty() {
                continue;
            }
            if !buf.is_empty() {
                buf.push(BURST_SENTINEL);
            }
            buf.extend_from_slice(v);
        }
        if !buf.is_empty() {
            self.shadow_idx.build(&buf);
        }
    }

    fn buf_of(&self, src: BurstSource) -> &[i32] {
        match src {
            BurstSource::Pred => &self.pred_idx.tok,
            BurstSource::Hist => &self.hist_idx.tok,
            BurstSource::Shadow => &self.shadow_idx.tok,
            BurstSource::None | BurstSource::Numeric => &[],
        }
    }

    fn build_tail(history: &[i32], last_token: i32, extra: &[i32]) -> Vec<i32> {
        let keep = BURST_MAXLEN.saturating_sub(1 + extra.len());
        let start = history.len().saturating_sub(keep);
        let mut tail = Vec::with_capacity(history.len() - start + 1 + extra.len());
        tail.extend_from_slice(&history[start..]);
        tail.push(last_token);
        tail.extend_from_slice(extra);
        tail
    }

    pub fn find_tail(&self, tail: &[i32]) -> Option<BurstMatch> {
        let cursor_warm = self.cursor_pos.is_some() && self.cursor_age <= self.max_cursor_age;

        let pm = if self.has_prediction() {
            let c = if cursor_warm && self.cursor_src == BurstSource::Pred { self.cursor_pos } else { None };
            self.pred_idx.find(tail, c, self.fwd_win).map(|(pos, len, fwd_hit)| BurstMatch {
                src: BurstSource::Pred, pos, len, fwd_hit,
            })
        } else {
            None
        };

        let hm = if !self.hist_idx.is_empty() {
            let c = if cursor_warm && self.cursor_src == BurstSource::Hist { self.cursor_pos } else { None };
            self.hist_idx.find(tail, c, self.fwd_win).map(|(pos, len, fwd_hit)| BurstMatch {
                src: BurstSource::Hist, pos, len, fwd_hit,
            })
        } else {
            None
        };

        let sm = if !self.shadow_idx.is_empty() {
            let c = if cursor_warm && self.cursor_src == BurstSource::Shadow { self.cursor_pos } else { None };
            self.shadow_idx.find(tail, c, self.fwd_win).map(|(pos, len, fwd_hit)| BurstMatch {
                src: BurstSource::Shadow, pos, len, fwd_hit,
            })
        } else {
            None
        };

        let best_hs = match (hm, sm) {
            (Some(h), Some(s)) => {
                let hs = h.len + if h.fwd_hit { 16 } else { 0 };
                let ss = s.len + if s.fwd_hit { 16 } else { 0 };
                if ss > hs { Some(s) } else { Some(h) }
            }
            (Some(h), None) => Some(h),
            (None, Some(s)) => Some(s),
            (None, None) => None,
        };

        if let Some(p) = pm {
            match best_hs {
                None => return Some(p),
                Some(h) if p.fwd_hit || p.len + 4 >= h.len => return Some(p),
                Some(h) => return Some(h),
            }
        }
        best_hs
    }

    fn emit_from_buf(&self, src: BurstSource, start: usize, max_toks: usize) -> Vec<i32> {
        let buf = self.buf_of(src);
        let end = (start + max_toks).min(buf.len());
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for &t in &buf[start..end] {
            if t == BURST_SENTINEL {
                break;
            }
            out.push(t);
        }
        out
    }

    /// Decide whether to fire a wide Metal 4.1 NAX burst verification (`16..=max_k` drafts, up to `127`).
    pub fn plan_burst(
        &mut self,
        history: &[i32],
        last_token: i32,
        max_k: usize,
    ) -> Option<BurstPlan> {
        if self.cooldown > 0 || max_k < 16 {
            return None;
        }
        self.hist_idx.sync(history, false);

        let min_draft = 16usize;
        let tail = Self::build_tail(history, last_token, &[]);
        if let Some(m) = self.find_tail(&tail) {
            let trigger = match m.src {
                BurstSource::Pred => m.len >= 10 || (self.good >= self.pred_smin && m.len >= 4),
                BurstSource::Hist | BurstSource::Shadow => {
                    let b = Self::bucket(m.len);
                    self.prompt_len >= 128
                        && ((self.good >= self.hist_smin && m.len >= 4)
                            || (m.len >= 10 && self.hist_rate[b] >= 0.45)
                            || m.len >= 16)
                }
                BurstSource::None | BurstSource::Numeric => false,
            };

            if trigger {
                let target_k = self.burst_bet.clamp(63.min(max_k), max_k);
                let draft = self.emit_from_buf(m.src, m.pos, target_k);
                if draft.len() >= min_draft {
                    return Some(BurstPlan {
                        src: m.src,
                        pos: m.pos,
                        match_len: m.len,
                        draft,
                    });
                }
            }
        }

        let num_cap = self.burst_bet.clamp(min_draft, max_k.min(63));
        let num_d = numeric_progression_draft(history, last_token, self.digit0_id, num_cap);
        if num_d.len() >= min_draft {
            return Some(BurstPlan {
                src: BurstSource::Numeric,
                pos: 0,
                match_len: 8,
                draft: num_d,
            });
        }
        None
    }

    /// Inline `M <= 12` probe on prediction matches, warm forward-cursor re-locks, or strong history hits.
    pub fn draft_inline(
        &mut self,
        history: &[i32],
        last_token: i32,
        max_k: usize,
    ) -> Option<BurstPlan> {
        if max_k < 5 {
            return None;
        }
        self.hist_idx.sync(history, false);
        let tail = Self::build_tail(history, last_token, &[]);
        if let Some(m) = self.find_tail(&tail) {
            let strong = match m.src {
                BurstSource::Pred => (m.fwd_hit && m.len >= 4) || m.len >= 6,
                BurstSource::Hist | BurstSource::Shadow => {
                    (self.bursts_seen > 0 && m.fwd_hit && m.len >= 4)
                        || (self.prompt_len >= 128 && m.len >= 6)
                        || m.len >= 9
                }
                BurstSource::None | BurstSource::Numeric => false,
            };
            if strong {
                let draft = self.emit_from_buf(m.src, m.pos, max_k);
                if draft.len() >= 5 {
                    return Some(BurstPlan {
                        src: m.src,
                        pos: m.pos,
                        match_len: m.len,
                        draft,
                    });
                }
            }
        }
        None
    }

    /// Hybrid MTP + Burst lookup extension within `M <= 12`: activates ONLY during active edit
    /// sessions (`bursts_seen > 0 || has_prediction()`) so pure greenfield codegen has zero overhead!
    pub fn extend_neural_draft(
        &mut self,
        history: &[i32],
        last_token: i32,
        draft: &mut Vec<i32>,
        max_total: usize,
    ) -> Option<(BurstSource, usize, usize)> {
        if draft.len() >= max_total || (self.bursts_seen == 0 && !self.has_prediction()) {
            return None;
        }
        self.hist_idx.sync(history, false);
        let tail = Self::build_tail(history, last_token, draft);
        let m = self.find_tail(&tail)?;
        let ok = match m.src {
            BurstSource::Pred => m.len >= 3,
            BurstSource::Hist | BurstSource::Shadow => m.fwd_hit && m.len >= 3,
            BurstSource::None | BurstSource::Numeric => false,
        };
        if !ok {
            return None;
        }
        let room = max_total - draft.len();
        let ext = self.emit_from_buf(m.src, m.pos, room);
        if ext.is_empty() {
            return None;
        }
        draft.extend_from_slice(&ext);
        Some((m.src, m.pos, m.len))
    }

    fn update_rate(&mut self, src: BurstSource, match_len: usize, accepted: bool) {
        let b = Self::bucket(match_len);
        let r = match src {
            BurstSource::Pred => &mut self.pred_rate[b],
            BurstSource::Hist | BurstSource::Shadow => &mut self.hist_rate[b],
            BurstSource::None | BurstSource::Numeric => return,
        };
        *r = 0.9 * *r + 0.1 * if accepted { 1.0 } else { 0.0 };
    }

    pub fn on_burst_result(
        &mut self,
        src: BurstSource,
        start_pos: usize,
        match_len: usize,
        drafted: usize,
        accepted: usize,
        bonus_token: i32,
        max_k: usize,
    ) {
        let full = accepted == drafted;
        if src != BurstSource::Numeric {
            self.update_rate(src, match_len, accepted >= 8 || full);
        }

        if full {
            if src != BurstSource::Numeric && src != BurstSource::None {
                let buf = self.buf_of(src);
                let mut next_pos = start_pos + accepted;
                if next_pos < buf.len() && buf[next_pos] == bonus_token {
                    next_pos += 1;
                }
                self.cursor_src = src;
                self.cursor_pos = Some(next_pos);
                self.cursor_age = 0;
            }
            self.good += accepted;
            self.bursts_seen += 1;
            self.clean_bursts += 1;
            let next_bet = if self.clean_bursts >= 2 { max_k } else { 63.min(max_k) };
            self.burst_bet = next_bet.min(max_k);
            self.cooldown = 0;
        } else if accepted >= 12 {
            if src != BurstSource::Numeric && src != BurstSource::None {
                self.cursor_src = src;
                self.cursor_pos = Some(start_pos + accepted);
                self.cursor_age = 1;
            }
            self.good = 0;
            self.bursts_seen += 1;
            self.clean_bursts = 0;
            self.burst_bet = 63.min(max_k);
            self.cooldown = 0;
        } else {
            if accepted > 0 && src != BurstSource::Numeric && src != BurstSource::None {
                self.cursor_src = src;
                self.cursor_pos = Some(start_pos + accepted);
            }
            self.cursor_age = self.cursor_age.saturating_add(accepted + 1);
            self.good = 0;
            self.clean_bursts = 0;
            self.burst_bet = 63.min(max_k);
            self.cooldown = if accepted == 0 { 2 } else { 1 };
        }
    }

    pub fn on_normal_result(
        &mut self,
        drafted: usize,
        accepted: usize,
        bonus_token: i32,
        lookup_info: Option<(BurstSource, usize, usize, usize)>,
    ) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }
        if let Some((src, start_pos, match_len, offset)) = lookup_info {
            if accepted > offset && src != BurstSource::None && src != BurstSource::Numeric {
                let lk_acc = accepted - offset;
                self.good += lk_acc;
                let buf = self.buf_of(src);
                let mut next_pos = start_pos + lk_acc;
                if accepted == drafted && next_pos < buf.len() && buf[next_pos] == bonus_token {
                    next_pos += 1;
                    self.good += 1;
                }
                self.cursor_src = src;
                self.cursor_pos = Some(next_pos);
                self.cursor_age = 0;
                self.update_rate(src, match_len, true);
                if accepted < drafted {
                    self.good = 0;
                }
                return;
            }
            if accepted == offset && src != BurstSource::None && src != BurstSource::Numeric {
                self.update_rate(src, match_len, false);
            }
        }
        self.cursor_age = self.cursor_age.saturating_add(accepted + 1);
        self.good = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_ngram_forward_cursor_beats_distant_duplicate() {
        let mut doc: Vec<i32> = (1000..2000).collect();
        doc[50..58].copy_from_slice(&[10, 11, 12, 13, 200, 201, 202, 203]);
        doc[900..909].copy_from_slice(&[9, 10, 11, 12, 13, 999, 998, 997, 996]);

        let mut idx = FlatNgramIndex::default();
        idx.build(&doc);

        let tail = vec![9, 10, 11, 12, 13];
        let (p_no, l_no, fwd_no) = idx.find(&tail, None, 512).unwrap();
        assert_eq!((p_no, l_no, fwd_no), (905, 5, false));

        let (p_cur, l_cur, fwd_yes) = idx.find(&tail, Some(40), 512).unwrap();
        assert_eq!((p_cur, l_cur, fwd_yes), (54, 4, true));
        assert_eq!(doc[p_cur], 200);
    }

    #[test]
    fn burst_drafter_multi_hunk_relock_aimd_and_extend() {
        let file: Vec<i32> = (100..500).collect();
        let mut bd = BurstDrafter::new(1048, file.len());

        let mut hist = file.clone();
        hist.extend_from_slice(&[9000, 100, 101, 102, 103, 104, 105, 106, 107, 108]);
        let bp1 = bd.plan_burst(&hist, 109, 127).expect("initial burst");
        assert_eq!(bp1.draft.len(), 63);
        assert_eq!(bp1.draft[0], 110);

        bd.on_burst_result(bp1.src, bp1.pos, bp1.match_len, 63, 63, 173, 127);
        assert_eq!(bd.burst_bet, 63);
        hist.push(109);
        hist.extend_from_slice(&bp1.draft);
        let bp1b = bd.plan_burst(&hist, 173, 127).expect("second burst");
        bd.on_burst_result(bp1b.src, bp1b.pos, bp1b.match_len, 63, 63, 237, 127);
        assert_eq!(bd.burst_bet, 127);

        hist.push(173);
        hist.extend_from_slice(&bp1b.draft);
        let bp2 = bd.plan_burst(&hist, 237, 127).expect("third burst");
        assert_eq!(bp2.draft.len(), 127);
        bd.on_burst_result(bp2.src, bp2.pos, bp2.match_len, 127, 20, 7777, 127);
        assert_eq!(bd.burst_bet, 63);

        hist.push(237);
        hist.extend_from_slice(&bp2.draft[..20]);
        hist.extend_from_slice(&[7777, 7778]);
        let mut mtp = vec![7780, 265, 266, 267];
        let ext = bd.extend_neural_draft(&hist, 7779, &mut mtp, 11);
        assert!(ext.is_some());
        assert_eq!(&mtp[..7], &[7780, 265, 266, 267, 268, 269, 270]);
    }

    #[test]
    fn dual_order_8gram_survives_3gram_eviction() {
        let mut doc: Vec<i32> = Vec::new();
        // Original unique 8-gram match followed by target continuation [888, 889]
        doc.extend_from_slice(&[50, 51, 52, 53, 54, 10, 11, 12, 888, 889]);
        // Flood the 3-gram [10, 11, 12] bucket with 80 unrelated repetitions (> BURST_CAND=64)!
        for i in 0..80 {
            doc.extend_from_slice(&[2000 + i, 10, 11, 12, 3000 + i]);
        }
        let mut idx = FlatNgramIndex::default();
        idx.build(&doc);
        let tail = vec![50, 51, 52, 53, 54, 10, 11, 12];
        let (pos, mlen, _) = idx.find(&tail, None, 512).expect("8-gram must recover evicted 3-gram");
        assert_eq!(mlen, 8);
        assert_eq!(doc[pos], 888);
    }

    #[test]
    fn numeric_progression_tekken_digits() {
        let d0 = 1048i32;
        let sep = 900i32;
        let hist = vec![800, d0 + 1, sep, d0 + 2, sep, d0 + 3, sep, d0 + 4, sep, d0 + 5];
        let out = numeric_progression_draft(&hist, sep, d0, 10);
        assert_eq!(out, vec![d0 + 6, sep, d0 + 7, sep, d0 + 8, sep, d0 + 9, sep, d0 + 1, d0]);
    }
}
