//! Drop-in OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) +
//! Anthropic (`/v1/messages`) + llama.cpp (`/health`, `/props`, `/slots`, WebUI `/`)
//! Axum HTTP Server for Mistral 5 (Nano & Flash) on Apple M5 Ultra.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::burst::{BURST_SENTINEL, json_escape_shadow};
use crate::ffi::M5xEngine;
use crate::generate::{GenParams, build_shadow_views, run_generation_with_ready};
use crate::tekken::{
    ChatMessage, ChatToolCall, MistralStreamParser, ReasoningEffort, StreamDelta, TOK_EOS,
    TekkenTokenizer, encode_chat_v15,
};
use crate::webui::serve_webui;

#[derive(Debug, Default, Clone)]
pub struct LiveTelemetry {
    pub state: String,
    pub decoded_tokens: u64,
    pub decode_tok_per_sec: f64,
    pub instant_tok_per_sec: f64,
    pub prefill_tok_per_sec: f64,
    pub last_cached_tokens: u32,
    pub total_requests: u64,
}

pub struct ServerState {
    pub engine: Mutex<M5xEngine>,
    pub tokenizer: Arc<TekkenTokenizer>,
    pub model_name: String,
    pub ctx_limit: u32,
    pub default_mtp: bool,
    pub default_shortlist: bool,
    pub default_mtp_steps: u32,
    pub default_burst_edit: bool,
    pub webui_dir: Option<PathBuf>,
    pub telemetry: Mutex<LiveTelemetry>,
    pub req_counter: std::sync::atomic::AtomicU64,
}

impl ServerState {
    fn next_req_id(&self, prefix: &str) -> String {
        let n = self.req_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let ts = unix_ts();
        format!("{prefix}-{ts}-{n}")
    }
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/props", get(props_handler))
        .route("/slots", get(slots_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/responses", post(responses_handler))
        .route("/v1/messages", post(anthropic_messages_handler))
        .fallback(get(webui_fallback))
        .with_state(state)
}

async fn webui_fallback(State(st): State<Arc<ServerState>>, uri: Uri) -> Response {
    serve_webui(uri, st.webui_dir.clone()).await
}

async fn health_handler() -> impl IntoResponse {
    Json(json!({"status": "ok"}))
}

async fn props_handler(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "default_generation_settings": {
            "n_ctx": st.ctx_limit,
            "params": {
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
            }
        },
        "total_slots": 1,
        "model_path": st.model_name,
        "modalities": { "vision": false, "audio": false },
        "chat_template": "mistral-v15"
    }))
}

async fn slots_handler(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    let tel = st.telemetry.lock().unwrap().clone();
    let is_processing = tel.state == "prefill" || tel.state == "decode";
    Json(json!([{
        "id": 0,
        "is_processing": is_processing,
        "state": tel.state,
        "n_ctx": st.ctx_limit,
        "decoded_tokens": tel.decoded_tokens,
        "decode_tok_per_sec": tel.decode_tok_per_sec,
        "instant_tok_per_sec": tel.instant_tok_per_sec,
        "prefill_tok_per_sec": tel.prefill_tok_per_sec,
        "last_cached_tokens": tel.last_cached_tokens,
        "total_requests": tel.total_requests,
    }]))
}

async fn models_handler(State(st): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_name,
            "model": st.model_name,
            "object": "model",
            "created": unix_ts(),
            "owned_by": "m5x",
            "context_window": st.ctx_limit,
            "status": { "value": "loaded" }
        }]
    }))
}

// ============================================================================
// OpenAI /v1/chat/completions
// ============================================================================
#[derive(Debug, Deserialize)]
struct OpenAiChatReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<i64>,
    #[serde(default)]
    max_completion_tokens: Option<i64>,
    #[serde(default)]
    n_predict: Option<i64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    /// OpenAI Predicted Outputs (`{"type": "content", "content": "..."}`, array of parts, or string).
    #[serde(default)]
    prediction: Option<Value>,
    /// Per-request Burst Speculative Editing override.
    #[serde(default)]
    burst_edit: Option<bool>,
}

fn parse_openai_prediction(pred: Option<&Value>, tok: &TekkenTokenizer) -> (Vec<i32>, Vec<i32>) {
    let Some(val) = pred else { return (Vec::new(), Vec::new()); };
    let mut texts: Vec<String> = Vec::new();
    fn collect_text(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) if !s.is_empty() => out.push(s.clone()),
            Value::Array(arr) => { for item in arr { collect_text(item, out); } }
            Value::Object(map) => {
                if let Some(c) = map.get("content") { collect_text(c, out); }
                else if let Some(t) = map.get("text") { collect_text(t, out); }
            }
            _ => {}
        }
    }
    collect_text(val, &mut texts);
    if texts.is_empty() { return (Vec::new(), Vec::new()); }
    let mut raw_out: Vec<i32> = Vec::new();
    let mut esc_out: Vec<i32> = Vec::new();
    const MAX_PRED: usize = 32_768;
    for t in &texts {
        let ids = tok.encode_text(t);
        if ids.is_empty() { continue; }
        if !raw_out.is_empty() {
            if raw_out.len() + 1 >= MAX_PRED { break; }
            raw_out.push(BURST_SENTINEL);
        }
        let room = MAX_PRED.saturating_sub(raw_out.len());
        if room == 0 { break; }
        raw_out.extend_from_slice(&ids[..ids.len().min(room)]);

        if t.len() >= 16 {
            let esc = json_escape_shadow(t);
            if esc != *t {
                let eids = tok.encode_text(&esc);
                if !eids.is_empty() {
                    if !esc_out.is_empty() && esc_out.len() + 1 < MAX_PRED {
                        esc_out.push(BURST_SENTINEL);
                    }
                    let eroom = MAX_PRED.saturating_sub(esc_out.len());
                    esc_out.extend_from_slice(&eids[..eids.len().min(eroom)]);
                }
            }
        }
    }
    (raw_out, esc_out)
}

fn parse_openai_messages(raw: &[Value]) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(raw.len());
    for m in raw {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
        let content = extract_text_content(m.get("content"));
        let reasoning = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let mut tool_calls = Vec::new();
        if let Some(arr) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in arr {
                let id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                if let Some(func) = tc.get("function") {
                    let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let arguments = match func.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) => v.to_string(),
                        None => "{}".into(),
                    };
                    tool_calls.push(ChatToolCall { id, name, arguments });
                }
            }
        }
        let tool_call_id = m.get("tool_call_id").and_then(|v| v.as_str()).map(|s| s.to_string());
        let name = m.get("name").and_then(|v| v.as_str()).map(|s| s.to_string());
        out.push(ChatMessage {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
            name,
        });
    }
    out
}

fn extract_text_content(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut buf = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    buf.push_str(t);
                }
            }
            buf
        }
        _ => String::new(),
    }
}

fn resolve_max_tokens(a: Option<i64>, b: Option<i64>, c: Option<i64>, prompt_len: usize, ctx: u32) -> u32 {
    let req = a.or(b).or(c).filter(|&n| n > 0).map(|n| n as u32).unwrap_or(8192);
    let avail = (ctx as usize).saturating_sub(prompt_len + 1) as u32;
    req.min(avail).max(1)
}

enum GenEvent {
    Delta(StreamDelta),
    Done {
        finish_reason: String,
        prompt_tokens: u32,
        cached_tokens: u32,
        completion_tokens: u32,
        timings: Value,
    },
}

fn spawn_generation_stream(
    st: Arc<ServerState>,
    prompt_ids: Vec<i32>,
    mut params: GenParams,
    req_id: String,
) -> mpsc::UnboundedReceiver<GenEvent> {
    let (tx, rx) = mpsc::unbounded_channel::<GenEvent>();
    tokio::task::spawn_blocking(move || {
        let mut eng = st.engine.lock().unwrap();
        let tok = Arc::clone(&st.tokenizer);
        let t0 = Instant::now();
        {
            let mut tel = st.telemetry.lock().unwrap();
            tel.state = "prefill".into();
            tel.decoded_tokens = 0;
            tel.instant_tok_per_sec = 0.0;
            tel.decode_tok_per_sec = 0.0;
            tel.prefill_tok_per_sec = 0.0;
            tel.total_requests += 1;
        }
        let mut parser = MistralStreamParser::new();
        let mut t_dec0: Option<Instant> = None;
        let mut recent: VecDeque<Instant> = VecDeque::with_capacity(64);
        let mut dec_count = 0u64;

        if params.shadow_views.is_empty() && params.use_ngram {
            params.shadow_views = build_shadow_views(&tok, &prompt_ids);
        }
        let (out_ids, stats) = run_generation_with_ready(
            &mut eng,
            &prompt_ids,
            &params,
            |cached| {
                let mut tel = st.telemetry.lock().unwrap();
                tel.last_cached_tokens = cached;
                let pf_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let computed = prompt_ids.len().saturating_sub(cached as usize);
                if pf_ms > 0.0 && computed > 0 {
                    tel.prefill_tok_per_sec = (computed as f64) * 1000.0 / pf_ms;
                }
                tel.state = "decode".into();
            },
            |tid| {
                let now = Instant::now();
                let d0 = *t_dec0.get_or_insert(now);
                dec_count += 1;
                recent.push_back(now);
                while recent.len() > 32 {
                    recent.pop_front();
                }
                if dec_count % 4 == 0 {
                    let mut tel = st.telemetry.lock().unwrap();
                    tel.decoded_tokens = dec_count;
                    let dt = now.duration_since(d0).as_secs_f64();
                    if dt > 0.001 {
                        tel.decode_tok_per_sec = dec_count as f64 / dt;
                    }
                    if let Some(&old) = recent.front() {
                        let wdt = now.duration_since(old).as_secs_f64();
                        if wdt > 0.001 && recent.len() > 1 {
                            tel.instant_tok_per_sec = (recent.len() - 1) as f64 / wdt;
                        }
                    }
                }
                for d in parser.push_token(&tok, tid) {
                    if tx.send(GenEvent::Delta(d)).is_err() {
                        return false;
                    }
                }
                true
            },
        );

        for d in parser.finish() {
            let _ = tx.send(GenEvent::Delta(d));
        }

        {
            let mut tel = st.telemetry.lock().unwrap();
            tel.state = "idle".into();
            tel.decoded_tokens = stats.generated_tokens as u64;
            tel.decode_tok_per_sec = stats.decode_tok_s();
            tel.prefill_tok_per_sec = stats.prefill_tok_s();
        }

        let hit_eos = out_ids.last() == Some(&TOK_EOS);
        let finish_reason = if parser.has_tool_calls() {
            "tool_calls".to_string()
        } else if hit_eos {
            "stop".to_string()
        } else {
            "length".to_string()
        };

        let computed = stats.prompt_tokens.saturating_sub(stats.cached_tokens);
        let timings = json!({
            "cache_n": stats.cached_tokens,
            "prompt_n": computed,
            "prompt_ms": stats.prefill_ms,
            "prompt_per_token_ms": if computed > 0 { stats.prefill_ms / computed as f64 } else { 0.0 },
            "prompt_per_second": stats.prefill_tok_s(),
            "predicted_n": stats.generated_tokens,
            "predicted_ms": stats.decode_ms,
            "predicted_per_token_ms": if stats.generated_tokens > 0 { stats.decode_ms / stats.generated_tokens as f64 } else { 0.0 },
            "predicted_per_second": stats.decode_tok_s(),
            "burst_steps": stats.burst_steps,
            "burst_drafted": stats.burst_drafted,
            "burst_accepted": stats.burst_accepted,
        });

        eprintln!(
            "[req {}] prompt={} (cached={}) {:.1}ms ({:.0} t/s) | gen={} {:.1}ms ({:.1} t/s, {:.2} tok/step, ngram={}, burst={}({}/{}))",
            req_id,
            stats.prompt_tokens,
            stats.cached_tokens,
            stats.prefill_ms,
            stats.prefill_tok_s(),
            stats.generated_tokens,
            stats.decode_ms,
            stats.decode_tok_s(),
            stats.avg_tokens_per_step(),
            stats.ngram_hits,
            stats.burst_steps,
            stats.burst_accepted,
            stats.burst_drafted
        );

        let _ = tx.send(GenEvent::Done {
            finish_reason,
            prompt_tokens: stats.prompt_tokens,
            cached_tokens: stats.cached_tokens,
            completion_tokens: stats.generated_tokens,
            timings,
        });
    });
    rx
}

async fn chat_completions_handler(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<OpenAiChatReq>,
) -> Response {
    let msgs = parse_openai_messages(&req.messages);
    let effort = ReasoningEffort::from_opt(req.reasoning_effort.as_deref());
    let prompt_ids = encode_chat_v15(&st.tokenizer, &msgs, req.tools.as_deref(), effort);
    let max_tokens = resolve_max_tokens(req.max_completion_tokens, req.max_tokens, req.n_predict, prompt_ids.len(), st.ctx_limit);

    let (prediction, prediction_esc) = parse_openai_prediction(req.prediction.as_ref(), &st.tokenizer);
    let burst_edit = req.burst_edit.unwrap_or(st.default_burst_edit || !prediction.is_empty());
    let params = GenParams {
        max_tokens,
        temperature: req.temperature.unwrap_or(1.0),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.005),
        seed: req.seed.filter(|&s| s >= 0).map(|s| s as u64).unwrap_or_else(unix_ts),
        use_mtp: st.default_mtp,
        use_shortlist: st.default_shortlist,
        use_ngram: true,
        burst_edit,
        use_prefix_cache: true,
        mtp_steps: st.default_mtp_steps,
        prediction,
        prediction_esc,
        ..Default::default()
    };

    let req_id = st.next_req_id("chatcmpl");
    let model = req.model.unwrap_or_else(|| st.model_name.clone());
    let created = unix_ts();
    let mut rx = spawn_generation_stream(Arc::clone(&st), prompt_ids, params, req_id.clone());

    if req.stream {
        let rid = req_id.clone();
        let mdl = model.clone();
        let stream = UnboundedReceiverStream::new(rx).map(move |ev| {
            let chunk = match ev {
                GenEvent::Delta(StreamDelta::Reasoning(r)) => format!(
                    "data: {}\n\n",
                    json!({
                        "id": rid, "object": "chat.completion.chunk", "created": created, "model": mdl,
                        "choices": [{"index": 0, "delta": {"reasoning_content": r, "reasoning": r}, "finish_reason": null}]
                    })
                ),
                GenEvent::Delta(StreamDelta::Content(c)) => format!(
                    "data: {}\n\n",
                    json!({
                        "id": rid, "object": "chat.completion.chunk", "created": created, "model": mdl,
                        "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": null}]
                    })
                ),
                GenEvent::Delta(StreamDelta::ToolCallStart { index, id, name }) => format!(
                    "data: {}\n\n",
                    json!({
                        "id": rid, "object": "chat.completion.chunk", "created": created, "model": mdl,
                        "choices": [{"index": 0, "delta": {"tool_calls": [{"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}, "finish_reason": null}]
                    })
                ),
                GenEvent::Delta(StreamDelta::ToolCallArgs { index, args_delta }) => format!(
                    "data: {}\n\n",
                    json!({
                        "id": rid, "object": "chat.completion.chunk", "created": created, "model": mdl,
                        "choices": [{"index": 0, "delta": {"tool_calls": [{"index": index, "function": {"arguments": args_delta}}]}, "finish_reason": null}]
                    })
                ),
                GenEvent::Done { finish_reason, prompt_tokens, cached_tokens, completion_tokens, timings } => format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    json!({
                        "id": rid, "object": "chat.completion.chunk", "created": created, "model": mdl,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": { "cached_tokens": cached_tokens }
                        },
                        "timings": timings
                    })
                ),
            };
            Ok::<_, std::io::Error>(chunk)
        });
        sse_response(stream)
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<ChatToolCall> = Vec::new();
        let mut finish_reason = "stop".to_string();
        let mut p_tok = 0u32;
        let mut c_tok = 0u32;
        let mut cached = 0u32;
        let mut timings = Value::Null;

        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Delta(StreamDelta::Reasoning(r)) => reasoning.push_str(&r),
                GenEvent::Delta(StreamDelta::Content(c)) => content.push_str(&c),
                GenEvent::Delta(StreamDelta::ToolCallStart { index, id, name }) => {
                    while tool_calls.len() <= index {
                        tool_calls.push(ChatToolCall { id: String::new(), name: String::new(), arguments: String::new() });
                    }
                    tool_calls[index].id = id;
                    tool_calls[index].name = name;
                }
                GenEvent::Delta(StreamDelta::ToolCallArgs { index, args_delta }) => {
                    if let Some(tc) = tool_calls.get_mut(index) {
                        tc.arguments.push_str(&args_delta);
                    }
                }
                GenEvent::Done { finish_reason: fr, prompt_tokens, cached_tokens, completion_tokens, timings: t } => {
                    finish_reason = fr;
                    p_tok = prompt_tokens;
                    cached = cached_tokens;
                    c_tok = completion_tokens;
                    timings = t;
                }
            }
        }
        let mut msg = json!({
            "role": "assistant",
            "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { json!(content) },
        });
        if !reasoning.is_empty() {
            msg["reasoning_content"] = json!(reasoning);
            msg["reasoning"] = json!(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = json!(tool_calls.into_iter().map(|tc| json!({
                "id": tc.id, "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments}
            })).collect::<Vec<_>>());
        }
        Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "prompt_tokens_details": { "cached_tokens": cached }
            },
            "timings": timings
        })).into_response()
    }
}

// ============================================================================
// OpenAI /v1/responses
// ============================================================================
#[derive(Debug, Deserialize)]
struct ResponsesReq {
    #[serde(default)]
    model: Option<String>,
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_output_tokens: Option<i64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    reasoning: Option<Value>,
    #[serde(default)]
    prediction: Option<Value>,
    #[serde(default)]
    burst_edit: Option<bool>,
}

async fn responses_handler(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<ResponsesReq>,
) -> Response {
    let mut msgs = Vec::new();
    if let Some(inst) = req.instructions {
        msgs.push(ChatMessage { role: "system".into(), content: inst, reasoning: None, tool_calls: vec![], tool_call_id: None, name: None });
    }
    match &req.input {
        Value::String(s) => msgs.push(ChatMessage { role: "user".into(), content: s.clone(), reasoning: None, tool_calls: vec![], tool_call_id: None, name: None }),
        Value::Array(arr) => msgs.extend(parse_openai_messages(arr)),
        _ => {}
    }
    let effort_str = req.reasoning.as_ref().and_then(|r| r.get("effort")).and_then(|v| v.as_str());
    let effort = ReasoningEffort::from_opt(effort_str);
    let prompt_ids = encode_chat_v15(&st.tokenizer, &msgs, req.tools.as_deref(), effort);
    let max_tokens = resolve_max_tokens(req.max_output_tokens, None, None, prompt_ids.len(), st.ctx_limit);

    let (prediction, prediction_esc) = parse_openai_prediction(req.prediction.as_ref(), &st.tokenizer);
    let burst_edit = req.burst_edit.unwrap_or(st.default_burst_edit || !prediction.is_empty());
    let params = GenParams {
        max_tokens,
        temperature: req.temperature.unwrap_or(1.0),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.005),
        seed: unix_ts(),
        use_mtp: st.default_mtp,
        use_shortlist: st.default_shortlist,
        use_ngram: true,
        burst_edit,
        use_prefix_cache: true,
        mtp_steps: st.default_mtp_steps,
        prediction,
        prediction_esc,
        ..Default::default()
    };

    let req_id = st.next_req_id("resp");
    let model = req.model.unwrap_or_else(|| st.model_name.clone());
    let mut rx = spawn_generation_stream(Arc::clone(&st), prompt_ids, params, req_id.clone());

    if req.stream {
        let rid = req_id.clone();
        let mdl = model.clone();
        let stream = UnboundedReceiverStream::new(rx).map(move |ev| {
            let s = match ev {
                GenEvent::Delta(StreamDelta::Reasoning(r)) => format!(
                    "event: response.reasoning_summary_text.delta\ndata: {}\n\n",
                    json!({"type": "response.reasoning_summary_text.delta", "delta": r})
                ),
                GenEvent::Delta(StreamDelta::Content(c)) => format!(
                    "event: response.output_text.delta\ndata: {}\n\n",
                    json!({"type": "response.output_text.delta", "delta": c})
                ),
                GenEvent::Done { prompt_tokens, completion_tokens, .. } => format!(
                    "event: response.completed\ndata: {}\n\n",
                    json!({
                        "type": "response.completed",
                        "response": {
                            "id": rid, "object": "response", "status": "completed", "model": mdl,
                            "usage": {"input_tokens": prompt_tokens, "output_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}
                        }
                    })
                ),
                _ => String::new(),
            };
            Ok::<_, std::io::Error>(s)
        });
        sse_response(stream)
    } else {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut p_tok = 0u32;
        let mut c_tok = 0u32;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Delta(StreamDelta::Reasoning(r)) => reasoning.push_str(&r),
                GenEvent::Delta(StreamDelta::Content(c)) => content.push_str(&c),
                GenEvent::Done { prompt_tokens, completion_tokens, .. } => { p_tok = prompt_tokens; c_tok = completion_tokens; }
                _ => {}
            }
        }
        let mut output = Vec::new();
        if !reasoning.is_empty() {
            output.push(json!({"type": "reasoning", "summary": [{"type": "summary_text", "text": reasoning}]}));
        }
        output.push(json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": content}]}));
        Json(json!({
            "id": req_id,
            "object": "response",
            "status": "completed",
            "model": model,
            "output": output,
            "output_text": content,
            "usage": {"input_tokens": p_tok, "output_tokens": c_tok, "total_tokens": p_tok + c_tok}
        })).into_response()
    }
}

// ============================================================================
// Anthropic /v1/messages
// ============================================================================
#[derive(Debug, Deserialize)]
struct AnthropicReq {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<Value>,
    #[serde(default)]
    system: Option<Value>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<i64>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    output_config: Option<Value>,
    #[serde(default)]
    burst_edit: Option<bool>,
}

async fn anthropic_messages_handler(
    State(st): State<Arc<ServerState>>,
    Json(req): Json<AnthropicReq>,
) -> Response {
    let mut msgs = Vec::new();
    if let Some(sys) = req.system {
        let s = extract_text_content(Some(&sys));
        if !s.is_empty() {
            msgs.push(ChatMessage { role: "system".into(), content: s, reasoning: None, tool_calls: vec![], tool_call_id: None, name: None });
        }
    }
    for m in &req.messages {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        if let Some(Value::Array(blocks)) = m.get("content") {
            let mut text = String::new();
            let mut think = String::new();
            let mut tcs = Vec::new();
            let mut tool_results = Vec::new();
            for b in blocks {
                match b.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                    "text" => { if let Some(t) = b.get("text").and_then(|v| v.as_str()) { text.push_str(t); } }
                    "thinking" => { if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) { think.push_str(t); } }
                    "tool_use" => {
                        let id = b.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                        let arguments = b.get("input").map(|v| v.to_string()).unwrap_or_else(|| "{}".into());
                        tcs.push(ChatToolCall { id, name, arguments });
                    }
                    "tool_result" => {
                        let c = extract_text_content(b.get("content"));
                        tool_results.push(c);
                    }
                    _ => {}
                }
            }
            if !tool_results.is_empty() {
                for tr in tool_results {
                    msgs.push(ChatMessage { role: "tool".into(), content: tr, reasoning: None, tool_calls: vec![], tool_call_id: None, name: None });
                }
            }
            if !text.is_empty() || !think.is_empty() || !tcs.is_empty() {
                msgs.push(ChatMessage {
                    role: role.into(),
                    content: text,
                    reasoning: if think.is_empty() { None } else { Some(think) },
                    tool_calls: tcs,
                    tool_call_id: None,
                    name: None,
                });
            }
        } else {
            msgs.push(ChatMessage {
                role: role.into(),
                content: extract_text_content(m.get("content")),
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            });
        }
    }

    // Convert Anthropic tool schemas to OpenAI/Mistral function schemas
    let openai_tools: Option<Vec<Value>> = req.tools.map(|ts| {
        ts.into_iter().map(|t| {
            let name = t.get("name").cloned().unwrap_or(json!(""));
            let desc = t.get("description").cloned().unwrap_or(json!(""));
            let params = t.get("input_schema").cloned().unwrap_or(json!({"type": "object", "properties": {}}));
            json!({"type": "function", "function": {"name": name, "description": desc, "parameters": params}})
        }).collect()
    });

    let effort_str = req.output_config.as_ref().and_then(|o| o.get("effort")).and_then(|v| v.as_str())
        .or_else(|| req.thinking.as_ref().and_then(|t| t.get("type")).and_then(|v| v.as_str()).map(|k| if k == "disabled" { "low" } else { "high" }));
    let effort = ReasoningEffort::from_opt(effort_str);
    let prompt_ids = encode_chat_v15(&st.tokenizer, &msgs, openai_tools.as_deref(), effort);
    let max_tokens = resolve_max_tokens(req.max_tokens, None, None, prompt_ids.len(), st.ctx_limit);

    let burst_edit = req.burst_edit.unwrap_or(st.default_burst_edit);
    let params = GenParams {
        max_tokens,
        temperature: req.temperature.unwrap_or(1.0),
        top_p: req.top_p.unwrap_or(1.0),
        min_p: req.min_p.unwrap_or(0.005),
        seed: unix_ts(),
        use_mtp: st.default_mtp,
        use_shortlist: st.default_shortlist,
        use_ngram: true,
        burst_edit,
        use_prefix_cache: true,
        mtp_steps: st.default_mtp_steps,
        ..Default::default()
    };

    let req_id = st.next_req_id("msg");
    let model = req.model.unwrap_or_else(|| st.model_name.clone());
    let prompt_len = prompt_ids.len() as u32;
    let mut rx = spawn_generation_stream(Arc::clone(&st), prompt_ids, params, req_id.clone());

    if req.stream {
        let (stx, srx) = mpsc::unbounded_channel::<Result<String, std::io::Error>>();
        let rid = req_id.clone();
        let mdl = model.clone();
        tokio::spawn(async move {
            let _ = stx.send(Ok(format!(
                "event: message_start\ndata: {}\n\n",
                json!({"type": "message_start", "message": {"id": rid, "type": "message", "role": "assistant", "model": mdl, "content": [], "stop_reason": null, "usage": {"input_tokens": prompt_len, "output_tokens": 0}}})
            )));
            let mut cur_block_kind: Option<&'static str> = None;
            let mut cur_idx: usize = 0;

            let close_block = |kind: &mut Option<&'static str>, idx: &mut usize, stx: &mpsc::UnboundedSender<Result<String, std::io::Error>>| {
                if kind.is_some() {
                    let _ = stx.send(Ok(format!("event: content_block_stop\ndata: {}\n\n", json!({"type": "content_block_stop", "index": *idx}))));
                    *idx += 1;
                    *kind = None;
                }
            };

            while let Some(ev) = rx.recv().await {
                match ev {
                    GenEvent::Delta(StreamDelta::Reasoning(r)) => {
                        if cur_block_kind != Some("thinking") {
                            close_block(&mut cur_block_kind, &mut cur_idx, &stx);
                            cur_block_kind = Some("thinking");
                            let _ = stx.send(Ok(format!("event: content_block_start\ndata: {}\n\n", json!({"type": "content_block_start", "index": cur_idx, "content_block": {"type": "thinking", "thinking": ""}}))));
                        }
                        let _ = stx.send(Ok(format!("event: content_block_delta\ndata: {}\n\n", json!({"type": "content_block_delta", "index": cur_idx, "delta": {"type": "thinking_delta", "thinking": r}}))));
                    }
                    GenEvent::Delta(StreamDelta::Content(c)) => {
                        if cur_block_kind != Some("text") {
                            close_block(&mut cur_block_kind, &mut cur_idx, &stx);
                            cur_block_kind = Some("text");
                            let _ = stx.send(Ok(format!("event: content_block_start\ndata: {}\n\n", json!({"type": "content_block_start", "index": cur_idx, "content_block": {"type": "text", "text": ""}}))));
                        }
                        let _ = stx.send(Ok(format!("event: content_block_delta\ndata: {}\n\n", json!({"type": "content_block_delta", "index": cur_idx, "delta": {"type": "text_delta", "text": c}}))));
                    }
                    GenEvent::Delta(StreamDelta::ToolCallStart { id, name, .. }) => {
                        close_block(&mut cur_block_kind, &mut cur_idx, &stx);
                        cur_block_kind = Some("tool_use");
                        let _ = stx.send(Ok(format!("event: content_block_start\ndata: {}\n\n", json!({"type": "content_block_start", "index": cur_idx, "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}))));
                    }
                    GenEvent::Delta(StreamDelta::ToolCallArgs { args_delta, .. }) => {
                        let _ = stx.send(Ok(format!("event: content_block_delta\ndata: {}\n\n", json!({"type": "content_block_delta", "index": cur_idx, "delta": {"type": "input_json_delta", "partial_json": args_delta}}))));
                    }
                    GenEvent::Done { finish_reason, completion_tokens, .. } => {
                        close_block(&mut cur_block_kind, &mut cur_idx, &stx);
                        let sr = match finish_reason.as_str() {
                            "tool_calls" => "tool_use",
                            "length" => "max_tokens",
                            _ => "end_turn",
                        };
                        let _ = stx.send(Ok(format!("event: message_delta\ndata: {}\n\n", json!({"type": "message_delta", "delta": {"stop_reason": sr, "stop_sequence": null}, "usage": {"output_tokens": completion_tokens}}))));
                        let _ = stx.send(Ok(format!("event: message_stop\ndata: {}\n\n", json!({"type": "message_stop"}))));
                    }
                }
            }
        });
        sse_response(UnboundedReceiverStream::new(srx))
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<ChatToolCall> = Vec::new();
        let mut finish_reason = "end_turn".to_string();
        let mut p_tok = 0u32;
        let mut c_tok = 0u32;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Delta(StreamDelta::Reasoning(r)) => reasoning.push_str(&r),
                GenEvent::Delta(StreamDelta::Content(c)) => content.push_str(&c),
                GenEvent::Delta(StreamDelta::ToolCallStart { index, id, name }) => {
                    while tool_calls.len() <= index {
                        tool_calls.push(ChatToolCall { id: String::new(), name: String::new(), arguments: String::new() });
                    }
                    tool_calls[index].id = id;
                    tool_calls[index].name = name;
                }
                GenEvent::Delta(StreamDelta::ToolCallArgs { index, args_delta }) => {
                    if let Some(tc) = tool_calls.get_mut(index) {
                        tc.arguments.push_str(&args_delta);
                    }
                }
                GenEvent::Done { finish_reason: fr, prompt_tokens, completion_tokens, .. } => {
                    finish_reason = match fr.as_str() {
                        "tool_calls" => "tool_use",
                        "length" => "max_tokens",
                        _ => "end_turn",
                    }.into();
                    p_tok = prompt_tokens;
                    c_tok = completion_tokens;
                }
            }
        }
        let mut blocks = Vec::new();
        if !reasoning.is_empty() {
            blocks.push(json!({"type": "thinking", "thinking": reasoning}));
        }
        if !content.is_empty() {
            blocks.push(json!({"type": "text", "text": content}));
        }
        for tc in tool_calls {
            let input: Value = serde_json::from_str(&tc.arguments).unwrap_or(json!({}));
            blocks.push(json!({"type": "tool_use", "id": tc.id, "name": tc.name, "input": input}));
        }
        Json(json!({
            "id": req_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": blocks,
            "stop_reason": finish_reason,
            "stop_sequence": null,
            "usage": {"input_tokens": p_tok, "output_tokens": c_tok}
        })).into_response()
    }
}

fn sse_response<S>(stream: S) -> Response
where
    S: futures::Stream<Item = Result<String, std::io::Error>> + Send + 'static,
{
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    headers.insert(header::CONNECTION, HeaderValue::from_static("keep-alive"));
    (StatusCode::OK, headers, axum::body::Body::from_stream(stream)).into_response()
}
