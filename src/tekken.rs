#![allow(dead_code)]
//! Pure-Rust Tekken v15 BPE tokenizer, Mistral 5 chat encoder, and streaming
//! `[THINK]` / `[TOOL_CALLS]` / `[ARGS]` parser.

use base64::Engine as _;
use fancy_regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub const TOK_UNK: i32 = 0;
pub const TOK_BOS: i32 = 1;
pub const TOK_EOS: i32 = 2;
pub const TOK_INST: i32 = 3;
pub const TOK_END_INST: i32 = 4;
pub const TOK_AVAILABLE_TOOLS: i32 = 5;
pub const TOK_END_AVAILABLE_TOOLS: i32 = 6;
pub const TOK_TOOL_RESULTS: i32 = 7;
pub const TOK_END_TOOL_RESULTS: i32 = 8;
pub const TOK_TOOL_CALLS: i32 = 9;
pub const TOK_IMG: i32 = 10;
pub const TOK_PAD: i32 = 11;
pub const TOK_SYSTEM_PROMPT: i32 = 17;
pub const TOK_END_SYSTEM_PROMPT: i32 = 18;
pub const TOK_TOOL_CONTENT: i32 = 19;
pub const TOK_ARGS: i32 = 32;
pub const TOK_CALL_ID: i32 = 33;
pub const TOK_THINK: i32 = 34;
pub const TOK_END_THINK: i32 = 35;
pub const TOK_MODEL_SETTINGS: i32 = 36;
pub const TOK_END_MODEL_SETTINGS: i32 = 37;

#[derive(Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    #[serde(default)]
    special_tokens: Vec<TekkenSpecialEntry>,
}

#[derive(Deserialize)]
struct TekkenConfig {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Deserialize)]
struct TekkenSpecialEntry {
    rank: u32,
    token_str: String,
}

pub struct TekkenTokenizer {
    regex: Regex,
    num_special: u32,
    vocab_size: usize,
    encoder: HashMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_strs: Vec<String>,
}

impl TekkenTokenizer {
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path)
            .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        let tf: TekkenFile = serde_json::from_slice(&data)
            .map_err(|e| format!("Failed parsing tekken.json: {e}"))?;

        let regex = Regex::new(&tf.config.pattern)
            .map_err(|e| format!("Failed compiling Tekken regex: {e}"))?;
        let num_special = tf.config.default_num_special_tokens as u32;
        let vocab_size = tf.config.default_vocab_size;
        let max_inner = vocab_size.saturating_sub(num_special as usize);

        let mut encoder = HashMap::with_capacity(max_inner);
        let mut decoder: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        let mut special_strs: Vec<String> = vec![String::new(); num_special as usize];

        for st in tf.special_tokens {
            let idx = st.rank as usize;
            if idx < special_strs.len() {
                decoder[idx] = st.token_str.as_bytes().to_vec();
                special_strs[idx] = st.token_str;
            }
        }

        let b64 = base64::engine::general_purpose::STANDARD;
        for entry in tf.vocab {
            if (entry.rank as usize) >= max_inner {
                continue;
            }
            let bytes = b64
                .decode(&entry.token_bytes)
                .map_err(|e| format!("Invalid base64 at rank {}: {e}", entry.rank))?;
            let tid = (entry.rank + num_special) as usize;
            if tid < vocab_size {
                decoder[tid] = bytes.clone();
            }
            encoder.insert(bytes, entry.rank);
        }

        Ok(Self {
            regex,
            num_special,
            vocab_size,
            encoder,
            decoder,
            special_strs,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_special(&self) -> u32 {
        self.num_special
    }

    pub fn encode_text(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 8);
        for m in self.regex.find_iter(text) {
            let Ok(mat) = m else { continue };
            let piece = mat.as_str().as_bytes();
            if let Some(&rank) = self.encoder.get(piece) {
                out.push((rank + self.num_special) as i32);
                continue;
            }
            self.byte_pair_encode(piece, &mut out);
        }
        out
    }

    fn byte_pair_encode(&self, piece: &[u8], out: &mut Vec<i32>) {
        if piece.is_empty() {
            return;
        }
        if piece.len() == 1 {
            if let Some(&rank) = self.encoder.get(piece) {
                out.push((rank + self.num_special) as i32);
            }
            return;
        }
        let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
        for i in 0..piece.len() {
            parts.push((i, u32::MAX));
        }
        parts.push((piece.len(), u32::MAX));

        let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
            if i + 2 >= parts.len() {
                return u32::MAX;
            }
            let slice = &piece[parts[i].0..parts[i + 2].0];
            self.encoder.get(slice).copied().unwrap_or(u32::MAX)
        };

        for i in 0..parts.len().saturating_sub(2) {
            parts[i].1 = get_rank(&parts, i);
        }

        loop {
            let mut min_rank = u32::MAX;
            let mut min_idx = usize::MAX;
            for (i, &(_, r)) in parts.iter().enumerate() {
                if r < min_rank {
                    min_rank = r;
                    min_idx = i;
                }
            }
            if min_rank == u32::MAX {
                break;
            }
            parts.remove(min_idx + 1);
            parts[min_idx].1 = get_rank(&parts, min_idx);
            if min_idx > 0 {
                parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
            }
        }

        for i in 0..parts.len() - 1 {
            let slice = &piece[parts[i].0..parts[i + 1].0];
            if let Some(&rank) = self.encoder.get(slice) {
                out.push((rank + self.num_special) as i32);
            }
        }
    }

    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id < 0 || (id as usize) >= self.decoder.len() {
            return &[];
        }
        &self.decoder[id as usize]
    }

    pub fn decode_tokens(&self, ids: &[i32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 || (id as usize) >= self.decoder.len() {
                continue;
            }
            if skip_special && (id as u32) < self.num_special {
                continue;
            }
            bytes.extend_from_slice(&self.decoder[id as usize]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Build a calibrated draft vocabulary shortlist for fast MTP LM-head scoring.
    /// Includes all 1000 special tokens + all 256 single-byte fallback tokens +
    /// top general BPE tokens + high-frequency ASCII/code tokens.
    pub fn build_draft_shortlist(&self, target_size: usize) -> Vec<i32> {
        let target = target_size.min(self.vocab_size);
        let mut ids: Vec<i32> = Vec::with_capacity(target);
        let mut seen = vec![false; self.vocab_size];

        for id in 0..self.num_special as usize {
            ids.push(id as i32);
            seen[id] = true;
        }
        for id in (self.num_special as usize)..(self.num_special as usize + 256).min(self.vocab_size) {
            if !seen[id] {
                ids.push(id as i32);
                seen[id] = true;
            }
        }
        let general_budget = (target / 2).min(self.vocab_size);
        for id in (self.num_special as usize + 256)..general_budget {
            if ids.len() >= target {
                break;
            }
            if !seen[id] {
                ids.push(id as i32);
                seen[id] = true;
            }
        }
        for id in general_budget..self.vocab_size {
            if ids.len() >= target {
                break;
            }
            if seen[id] {
                continue;
            }
            let b = &self.decoder[id];
            if !b.is_empty()
                && b.iter()
                    .all(|&c| c == b'\n' || c == b'\r' || c == b'\t' || (0x20..=0x7E).contains(&c))
            {
                ids.push(id as i32);
                seen[id] = true;
            }
        }
        for id in 0..self.vocab_size {
            if ids.len() >= target {
                break;
            }
            if !seen[id] {
                ids.push(id as i32);
                seen[id] = true;
            }
        }
        ids
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
}

impl ReasoningEffort {
    pub fn from_opt(s: Option<&str>) -> Self {
        match s.map(|x| x.to_ascii_lowercase()).as_deref() {
            Some("low") | Some("minimal") | Some("none") => Self::Low,
            Some("max") | Some("xhigh") => Self::Max,
            _ => Self::High,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

pub fn encode_chat_v15(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
) -> Vec<i32> {
    let mut ids: Vec<i32> = Vec::with_capacity(256);
    ids.push(TOK_BOS);

    let mut idx = 0usize;
    let mut sys_parts: Vec<&str> = Vec::new();
    while idx < messages.len()
        && (messages[idx].role == "system" || messages[idx].role == "developer")
    {
        if !messages[idx].content.is_empty() {
            sys_parts.push(&messages[idx].content);
        }
        idx += 1;
    }
    if !sys_parts.is_empty() {
        ids.push(TOK_SYSTEM_PROMPT);
        let sys_joined = sys_parts.join("\n\n");
        ids.extend(tok.encode_text(&sys_joined));
        ids.push(TOK_END_SYSTEM_PROMPT);
    }

    if let Some(tlist) = tools {
        if !tlist.is_empty() {
            ids.push(TOK_AVAILABLE_TOOLS);
            let serialized = format_json_python_style(&Value::Array(tlist.to_vec()));
            ids.extend(tok.encode_text(&serialized));
            ids.push(TOK_END_AVAILABLE_TOOLS);
        }
    }

    ids.push(TOK_MODEL_SETTINGS);
    let settings = format!("{{\"reasoning_effort\": \"{}\"}}", effort.as_str());
    ids.extend(tok.encode_text(&settings));
    ids.push(TOK_END_MODEL_SETTINGS);

    for msg in &messages[idx..] {
        match msg.role.as_str() {
            "user" => {
                ids.push(TOK_INST);
                ids.extend(tok.encode_text(&msg.content));
                ids.push(TOK_END_INST);
            }
            "assistant" => {
                if let Some(ref think) = msg.reasoning {
                    if !think.is_empty() {
                        ids.push(TOK_THINK);
                        ids.extend(tok.encode_text(think));
                        ids.push(TOK_END_THINK);
                    }
                }
                if !msg.content.is_empty() {
                    ids.extend(tok.encode_text(&msg.content));
                }
                for tc in &msg.tool_calls {
                    ids.push(TOK_TOOL_CALLS);
                    ids.extend(tok.encode_text(&tc.name));
                    ids.push(TOK_ARGS);
                    let args_str = match serde_json::from_str::<Value>(&tc.arguments) {
                        Ok(v) => format_json_python_style(&v),
                        Err(_) => tc.arguments.clone(),
                    };
                    ids.extend(tok.encode_text(&args_str));
                }
                ids.push(TOK_EOS);
            }
            "tool" => {
                ids.push(TOK_TOOL_RESULTS);
                ids.extend(tok.encode_text(&msg.content));
                ids.push(TOK_END_TOOL_RESULTS);
            }
            _ => {
                ids.push(TOK_INST);
                ids.extend(tok.encode_text(&msg.content));
                ids.push(TOK_END_INST);
            }
        }
    }

    ids
}

fn format_json_python_style(val: &Value) -> String {
    match val {
        Value::Null => "null".into(),
        Value::Bool(b) => if *b { "true" } else { "false" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into()),
        Value::Array(arr) => {
            let mut s = String::from("[");
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&format_json_python_style(item));
            }
            s.push(']');
            s
        }
        Value::Object(map) => {
            let mut s = String::from("{");
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    s.push_str(", ");
                }
                s.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".into()));
                s.push_str(": ");
                s.push_str(&format_json_python_style(v));
            }
            s.push('}');
            s
        }
    }
}

#[derive(Debug, Clone)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCallStart { index: usize, id: String, name: String },
    ToolCallArgs { index: usize, args_delta: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Content,
    Thinking,
    ToolName,
    ToolArgs,
}

pub struct MistralStreamParser {
    state: ParseState,
    utf8_buf: Vec<u8>,
    tool_name_buf: String,
    tool_index: usize,
    tool_counter: u64,
    has_tool_calls: bool,
}

impl MistralStreamParser {
    pub fn new() -> Self {
        Self {
            state: ParseState::Content,
            utf8_buf: Vec::new(),
            tool_name_buf: String::new(),
            tool_index: 0,
            tool_counter: 0,
            has_tool_calls: false,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.has_tool_calls
    }

    fn flush_utf8(&mut self) -> String {
        if self.utf8_buf.is_empty() {
            return String::new();
        }
        match std::str::from_utf8(&self.utf8_buf) {
            Ok(s) => {
                let out = s.to_string();
                self.utf8_buf.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(std::str::from_utf8(&self.utf8_buf[..valid_up_to]).unwrap_or(""));
                    self.utf8_buf.drain(..valid_up_to);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    self.utf8_buf.drain(..err_len);
                }
                out
            }
        }
    }

    fn gen_mistral_tool_id(&mut self) -> String {
        const ALPH: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        self.tool_counter = self.tool_counter.wrapping_add(1);
        let mut x = self.tool_counter.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xA5A55A5A12345678;
        let mut out = String::with_capacity(9);
        for _ in 0..9 {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let idx = (x.wrapping_mul(0x2545F4914F6CDD1D) as usize) % ALPH.len();
            out.push(ALPH[idx] as char);
        }
        out
    }

    pub fn push_token(&mut self, tok: &TekkenTokenizer, id: i32) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        match id {
            TOK_EOS => {
                let rem = self.flush_utf8();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut deltas);
                }
                return deltas;
            }
            TOK_THINK => {
                let rem = self.flush_utf8();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut deltas);
                }
                self.state = ParseState::Thinking;
                return deltas;
            }
            TOK_END_THINK => {
                let rem = self.flush_utf8();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut deltas);
                }
                self.state = ParseState::Content;
                return deltas;
            }
            TOK_TOOL_CALLS => {
                let rem = self.flush_utf8();
                if !rem.is_empty() {
                    self.emit_text(&rem, &mut deltas);
                }
                if self.has_tool_calls {
                    self.tool_index += 1;
                }
                self.has_tool_calls = true;
                self.tool_name_buf.clear();
                self.state = ParseState::ToolName;
                return deltas;
            }
            TOK_ARGS => {
                let rem = self.flush_utf8();
                if !rem.is_empty() {
                    self.tool_name_buf.push_str(&rem);
                }
                let name = self.tool_name_buf.trim().to_string();
                let call_id = self.gen_mistral_tool_id();
                deltas.push(StreamDelta::ToolCallStart {
                    index: self.tool_index,
                    id: call_id,
                    name,
                });
                self.state = ParseState::ToolArgs;
                return deltas;
            }
            other if (other as u32) < tok.num_special() => {
                return deltas;
            }
            _ => {}
        }

        let b = tok.token_bytes(id);
        self.utf8_buf.extend_from_slice(b);
        let text = self.flush_utf8();
        if !text.is_empty() {
            self.emit_text(&text, &mut deltas);
        }
        deltas
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut deltas = Vec::new();
        if !self.utf8_buf.is_empty() {
            let s = String::from_utf8_lossy(&self.utf8_buf).into_owned();
            self.utf8_buf.clear();
            self.emit_text(&s, &mut deltas);
        }
        deltas
    }

    fn emit_text(&mut self, text: &str, deltas: &mut Vec<StreamDelta>) {
        match self.state {
            ParseState::Content => deltas.push(StreamDelta::Content(text.to_string())),
            ParseState::Thinking => deltas.push(StreamDelta::Reasoning(text.to_string())),
            ParseState::ToolName => self.tool_name_buf.push_str(text),
            ParseState::ToolArgs => deltas.push(StreamDelta::ToolCallArgs {
                index: self.tool_index,
                args_delta: text.to_string(),
            }),
        }
    }
}
