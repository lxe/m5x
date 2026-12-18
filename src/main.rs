//! m5x — Bare-metal Rust + Metal 4.1 NAX inference engine for Mistral 5
//! (NemoChonk Nano 95B-A7B & Flash 422B-A24B) on Apple M5 Ultra.

mod burst;
mod config;
mod ffi;
mod generate;
mod server;
mod tekken;
mod webui;

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use clap::{Parser, Subcommand};

use crate::config::ModelConfig;
use crate::ffi::{EngineOptions, M5xEngine};
use crate::generate::{GenParams, build_shadow_views, run_generation_with_ready};
use crate::server::{LiveTelemetry, ServerState, build_router};
use crate::tekken::{
    ChatMessage, MistralStreamParser, ReasoningEffort, StreamDelta, TekkenTokenizer,
    encode_chat_v15,
};

#[derive(Parser, Debug)]
#[command(name = "m5x", about = "Bare-metal Rust + Metal 4.1 NAX engine for Mistral 5 (Nano & Flash) on Apple M5 Ultra")]
struct Cli {
    /// Path to Mistral 5 Nano or Flash model directory (containing params.json, tekken.json, safetensors)
    #[arg(long, default_value = "~/models/NemoChonk-Nano-95B-A7B-Preview")]
    model_dir: PathBuf,

    /// Path to Metal 4.1 shaders directory
    #[arg(long, default_value = "./shaders")]
    shader_dir: PathBuf,

    /// Directory for MTLBinaryArchive PSO cache
    #[arg(long, default_value = "~/.cache/m5x")]
    cache_dir: PathBuf,

    /// Maximum context length (default 65536; supports up to 1048576)
    #[arg(long, default_value_t = 65536)]
    ctx: u32,

    /// Maximum prefill chunk size
    #[arg(long, default_value_t = 2048)]
    max_chunk: u32,

    /// Disable native MTP speculative decoding
    #[arg(long, default_value_t = false)]
    no_mtp: bool,

    /// Disable truncated draft vocabulary shortlist for MTP
    #[arg(long, default_value_t = false)]
    no_shortlist: bool,

    /// Truncated draft vocabulary shortlist size for MTP (default 65536; verified losslessly by full target head)
    #[arg(long, default_value_t = 65536)]
    shortlist_len: usize,

    /// Maximum chained MTP draft horizon per verify step (1..8; adaptive optimizer trims automatically)
    #[arg(long, default_value_t = 5)]
    mtp_steps: u32,

    /// Dense projection quantization: none (BF16 lossless), q8 (Q8_0 8.5bpw), qh4 (H32 Lloyd-Max 4.5bpw)
    #[arg(long, default_value = "none")]
    quant_dense: String,

    /// LM head quantization: auto (matches quant-dense), none (BF16), q8 (Q8_0), qh4 (QH4)
    #[arg(long, default_value = "auto")]
    quant_head: String,

    /// MoE expert quantization: none (native MXFP4 lossless), qh3 (3.5bpw), qh25 (w1=QH2/w2=QH3)
    #[arg(long, default_value = "none")]
    moe_quant: String,

    /// Optional Verify-Consensus singleton-tail Swift routing threshold (0.0=off)
    #[arg(long, default_value_t = 0.0)]
    swift_k: f32,

    /// Asymmetric draft MoE routing (0=off; 1..10=SafeHighK(10/k); 100+k=distance-decaying SafeHighK, 100% exact Top-10 anchor)
    #[arg(long, default_value_t = 0)]
    safe_draft_k: u32,

    /// Fast near-lossless preset: --quant-dense qh4 (native MXFP4 MoE)
    #[arg(long, default_value_t = false)]
    fast: bool,

    /// Max-throughput preset: --quant-dense qh4 --moe-quant qh3/qh25 --safe-draft-k 104(Nano)/103(Flash)
    #[arg(long, default_value_t = false)]
    turbo: bool,

    /// DSA & MTP KV cache format: bf16 (lossless), int8 (2x smaller), k8v5 (Basalt Hadamard-256 Q8_0 K + Q5_1 V, 2.2x smaller), qh4 (Hadamard-256 Gaussian 4-bit, 3.6x smaller)
    #[arg(long, default_value = "bf16")]
    kv: String,

    /// Legacy alias for --kv int8
    #[arg(long, default_value_t = false)]
    kv_int8: bool,

    /// Disable Burst Speculative Editing (M<=128 NAX burst verify, warm forward-cursor re-locking, numeric progression)
    #[arg(long, default_value_t = false)]
    no_burst_edit: bool,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Start OpenAI + Anthropic + WebUI HTTP server
    Serve {
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        #[arg(long)]
        model_name: Option<String>,
        #[arg(long)]
        webui_dir: Option<PathBuf>,
    },
    /// Generate a response from a prompt on stdout
    Generate {
        #[arg(short, long)]
        prompt: String,
        #[arg(long, default_value_t = 512)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0.005)]
        min_p: f32,
        #[arg(long, default_value = "high")]
        effort: String,
    },
    /// Verify 3-way batch invariance (M=1x16 == M=4x4 == M=16x1) and serial vs MTP parity
    Verify {
        #[arg(long, default_value = "Write a Python function to compute the nth Fibonacci number using matrix exponentiation, and explain its time complexity briefly.")]
        prompt: String,
        #[arg(long, default_value_t = 96)]
        max_tokens: u32,
    },
    /// Benchmark prefill, M=1 decode, and MTP speculative decode throughput
    Bench {
        #[arg(long, default_value_t = 2048)]
        prompt_len: usize,
        #[arg(long, default_value_t = 256)]
        gen_tokens: u32,
    },
    /// Dump exact FP32 logits for a prompt to a binary file (for exact parity & KL eval)
    DumpLogits {
        #[arg(long)]
        prompt: String,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "high")]
        effort: String,
    },
    /// Self-test Tekken v15 tokenizer & chat template without loading GPU weights
    TestTekken,
}

fn resolve_shader_dir(given: &Path) -> PathBuf {
    if given.exists() {
        return given.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for cand in [dir.join("shaders"), dir.join("../shaders"), dir.join("../../shaders")] {
                if cand.exists() {
                    return cand;
                }
            }
        }
    }
    given.to_path_buf()
}

fn parse_dense_mode(s: &str) -> u32 {
    match s.to_lowercase().as_str() {
        "none" | "bf16" | "lossless" => 0,
        "q8" | "q8_0" => 1,
        "qh4" | "h32" => 2,
        other => panic!("Invalid dense quant mode '{other}' (expected: none, q8, qh4)"),
    }
}

fn parse_moe_mode(s: &str) -> u32 {
    match s.to_lowercase().as_str() {
        "none" | "mxfp4" | "lossless" => 0,
        "qh3" => 1,
        "qh25" | "qh2.5" => 2,
        other => panic!("Invalid moe quant mode '{other}' (expected: none, qh3, qh25)"),
    }
}

fn expand_tilde(p: &PathBuf) -> PathBuf {
    if let Some(s) = p.to_str() {
        if let Some(rest) = s.strip_prefix("~/") {
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home).join(rest);
            }
        }
    }
    p.clone()
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let mut cli = Cli::parse();
    cli.model_dir = expand_tilde(&cli.model_dir);
    cli.shader_dir = expand_tilde(&cli.shader_dir);
    if !cli.shader_dir.exists() {
        let fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("shaders");
        if fallback.exists() {
            cli.shader_dir = fallback;
        }
    }
    cli.cache_dir = expand_tilde(&cli.cache_dir);
    let tok = Arc::new(
        TekkenTokenizer::from_file(&cli.model_dir.join("tekken.json"))
            .expect("Failed to load tekken.json"),
    );

    if matches!(cli.cmd, Command::TestTekken) {
        let msgs = vec![
            ChatMessage { role: "system".into(), content: "You are helpful.".into(), reasoning: None, tool_calls: vec![], tool_call_id: None, name: None },
            ChatMessage { role: "user".into(), content: "Hi".into(), reasoning: None, tool_calls: vec![], tool_call_id: None, name: None },
        ];
        for eff in [ReasoningEffort::Low, ReasoningEffort::High, ReasoningEffort::Max] {
            let ids = encode_chat_v15(&tok, &msgs, None, eff);
            println!("effort={:?}: {:?}", eff, ids);
        }
        let cfg = ModelConfig::load(&cli.model_dir).expect("load params.json");
        println!(
            "Model: {} | D={} blocks={} (GDP={} DSA={} Dense={} MoE={}) router_bias_on_logits={} gdp_lb={:?} mtp_shortcut={}",
            cfg.inferred_name(),
            cfg.raw.dim,
            cfg.blocks.len(),
            cfg.n_gdp_layers,
            cfg.n_dsa_layers,
            cfg.n_dense_layers,
            cfg.n_moe_layers,
            cfg.router_bias_on_logits,
            if cfg.gdp_has_decay_lb { Some(cfg.gdp_decay_lb) } else { None },
            cfg.mtp_has_shortcut
        );
        return;
    }

    let model_cfg = ModelConfig::load(&cli.model_dir).expect("Failed to load params.json");
    let shader_dir = resolve_shader_dir(&cli.shader_dir);

    let dense_quant = if cli.turbo || cli.fast {
        if cli.quant_dense == "none" { 2 } else { parse_dense_mode(&cli.quant_dense) }
    } else {
        parse_dense_mode(&cli.quant_dense)
    };
    let head_quant = if cli.quant_head == "auto" {
        dense_quant
    } else {
        parse_dense_mode(&cli.quant_head)
    };
    let moe_quant = if cli.turbo && cli.moe_quant == "none" {
        if model_cfg.raw.dim >= 4096 { 2 } else { 1 } // QH25 on Flash (422B), QH3 on Nano (95B)!
    } else {
        parse_moe_mode(&cli.moe_quant)
    };
    let safe_draft_k = if cli.safe_draft_k > 0 {
        cli.safe_draft_k
    } else if cli.turbo && cli.swift_k <= 0.0 {
        if model_cfg.raw.dim >= 4096 { 103 } else { 104 }
    } else {
        0
    };
    let swift_thresh = if cli.swift_k > 0.0 {
        cli.swift_k
    } else {
        0.0
    };

    let shortlist = if !cli.no_mtp && !cli.no_shortlist {
        Some(tok.build_draft_shortlist(cli.shortlist_len))
    } else {
        None
    };

    let kv_mode: u32 = if cli.kv_int8 {
        1
    } else {
        match cli.kv.to_ascii_lowercase().as_str() {
            "bf16" | "fp16" | "none" => 0,
            "int8" | "q8" => 1,
            "k8v5" => 2,
            "qh4" | "fp4" | "k4v4" => 3,
            other => {
                eprintln!("Unknown --kv mode '{}'; expected bf16|int8|k8v5|qh4", other);
                std::process::exit(1);
            }
        }
    };

    let opts = EngineOptions {
        max_seq_len: cli.ctx,
        max_chunk: cli.max_chunk,
        enable_mtp: !cli.no_mtp,
        dense_quant_mode: dense_quant,
        head_quant_mode: head_quant,
        moe_quant_mode: moe_quant,
        swift_thresh,
        safe_draft_k,
        kv_mode,
        enable_profile: false,
    };

    let mut engine = M5xEngine::new(
        &cli.model_dir,
        &shader_dir,
        &cli.cache_dir,
        &model_cfg,
        &opts,
        shortlist.as_deref(),
    )
    .expect("Failed to initialize M5xEngine");

    match cli.cmd {
        Command::TestTekken => unreachable!(),
        Command::Serve { host, port, model_name, webui_dir } => {
            let mname = model_name.unwrap_or_else(|| model_cfg.inferred_name().to_string());
            let state = Arc::new(ServerState {
                engine: Mutex::new(engine),
                tokenizer: tok,
                model_name: mname.clone(),
                ctx_limit: cli.ctx,
                default_mtp: !cli.no_mtp,
                default_shortlist: !cli.no_shortlist,
                default_mtp_steps: cli.mtp_steps,
                default_burst_edit: !cli.no_burst_edit,
                webui_dir,
                telemetry: Mutex::new(LiveTelemetry { state: "idle".into(), ..Default::default() }),
                req_counter: std::sync::atomic::AtomicU64::new(0),
            });
            let app = build_router(state);
            let addr = format!("{host}:{port}");
            eprintln!("[m5x] Serving {mname} on http://{addr} (WebUI at /, OpenAI /v1/chat/completions, /v1/responses, Anthropic /v1/messages)");
            let listener = tokio::net::TcpListener::bind(&addr).await.expect("bind");
            axum::serve(listener, app).await.expect("serve");
        }
        Command::Generate { prompt, max_tokens, temperature, top_p, min_p, effort } => {
            let msgs = vec![ChatMessage {
                role: "user".into(),
                content: prompt,
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            }];
            let prompt_ids = encode_chat_v15(&tok, &msgs, None, ReasoningEffort::from_opt(Some(&effort)));
            let params = GenParams {
                max_tokens,
                temperature,
                top_p,
                min_p,
                seed: 42,
                use_mtp: !cli.no_mtp,
                use_shortlist: !cli.no_shortlist,
                use_ngram: true,
                burst_edit: !cli.no_burst_edit,
                use_prefix_cache: false,
                mtp_steps: cli.mtp_steps,
                shadow_views: build_shadow_views(&tok, &prompt_ids),
                ..Default::default()
            };
            let mut parser = MistralStreamParser::new();
            let mut in_think = false;
            let (_ids, stats) = run_generation_with_ready(
                &mut engine,
                &prompt_ids,
                &params,
                |_| {},
                |tid| {
                    for d in parser.push_token(&tok, tid) {
                        match d {
                            StreamDelta::Reasoning(r) => {
                                if !in_think { print!("\x1b[90m[THINK]\n"); in_think = true; }
                                print!("{r}");
                            }
                            StreamDelta::Content(c) => {
                                if in_think { print!("\n[/THINK]\x1b[0m\n"); in_think = false; }
                                print!("{c}");
                            }
                            StreamDelta::ToolCallStart { name, .. } => {
                                if in_think { print!("\n[/THINK]\x1b[0m\n"); in_think = false; }
                                print!("\n[TOOL_CALL:{name}]");
                            }
                            StreamDelta::ToolCallArgs { args_delta, .. } => print!("{args_delta}"),
                        }
                        let _ = io::stdout().flush();
                    }
                    true
                },
            );
            if in_think { print!("\x1b[0m"); }
            println!(
                "\n\n--- m5x stats: prompt={} ({:.1} ms, {:.0} t/s) | gen={} ({:.1} ms, {:.1} t/s, {:.2} tok/step, ngram={}, burst={}({}/{})) | pinned={:.2} GiB ---",
                stats.prompt_tokens,
                stats.prefill_ms,
                stats.prefill_tok_s(),
                stats.generated_tokens,
                stats.decode_ms,
                stats.decode_tok_s(),
                stats.avg_tokens_per_step(),
                stats.ngram_hits,
                stats.burst_steps,
                stats.burst_accepted,
                stats.burst_drafted,
                engine.pinned_gib()
            );
        }
        Command::Verify { prompt, max_tokens } => {
            let msgs = vec![ChatMessage {
                role: "user".into(),
                content: prompt.clone(),
                reasoning: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
            }];
            let prompt_ids = encode_chat_v15(&tok, &msgs, None, ReasoningEffort::Low);
            println!("=== Gate 1: 3-Way Batch Invariance (M=1x16 vs M=4x4 vs M=16x1) ===");
            let seq16: Vec<i32> = prompt_ids.iter().copied().cycle().take(16).collect();
            let mut logits_m1 = Vec::new();
            let mut logits_m4 = Vec::new();
            let logits_m16;

            // M=1 x 16
            engine.reset_state();
            let mut tok_m1 = 0;
            for i in 0..16 {
                let (t, _) = engine.forward(&seq16[i..i + 1], i as u32, false, false, false);
                if i == 15 { tok_m1 = t; logits_m1 = engine.logits_slice(0).to_vec(); }
            }
            // M=4 x 4
            engine.reset_state();
            let mut tok_m4 = 0;
            for c in 0..4 {
                let (t, _) = engine.forward(&seq16[c * 4..(c + 1) * 4], (c * 4) as u32, false, false, false);
                if c == 3 { tok_m4 = t; logits_m4 = engine.logits_slice(0).to_vec(); }
            }
            // M=16 x 1 (triggers NAX prefill path!)
            engine.reset_state();
            let (tok_m16, _) = engine.forward(&seq16, 0, false, false, false);
            logits_m16 = engine.logits_slice(0).to_vec();

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            println!(
                "  M=1x16 top1={} | M=4x4 top1={} (max_diff={:.5}) | M=16x1 top1={} (max_diff={:.5})",
                tok_m1, tok_m4, max_diff(&logits_m1, &logits_m4), tok_m16, max_diff(&logits_m1, &logits_m16)
            );

            println!("=== Gate 2: Serial M=1 vs MTP+ReplaySSM Greedy Parity ({max_tokens} tokens) ===");
            let p_serial = GenParams { max_tokens, temperature: 0.0, use_mtp: false, use_ngram: false, use_prefix_cache: false, ..Default::default() };
            let (ids_serial, st_serial) = run_generation_with_ready(&mut engine, &prompt_ids, &p_serial, |_| {}, |_| true);

            let p_mtp = GenParams { max_tokens, temperature: 0.0, use_mtp: true, use_shortlist: !cli.no_shortlist, use_ngram: true, use_prefix_cache: false, mtp_steps: cli.mtp_steps, ..Default::default() };
            let (ids_mtp, st_mtp) = run_generation_with_ready(&mut engine, &prompt_ids, &p_mtp, |_| {}, |_| true);

            let mut first_diff = None;
            for i in 0..ids_serial.len().min(ids_mtp.len()) {
                if ids_serial[i] != ids_mtp[i] {
                    first_diff = Some(i);
                    break;
                }
            }
            println!(
                "  Serial M=1: {:.1} tok/s ({} toks) | MTP: {:.1} tok/s ({:.2} tok/step, {:.2}x speedup)",
                st_serial.decode_tok_s(), ids_serial.len(),
                st_mtp.decode_tok_s(), st_mtp.avg_tokens_per_step(),
                st_mtp.decode_tok_s() / st_serial.decode_tok_s().max(1e-6)
            );
            match first_diff {
                None if ids_serial.len() == ids_mtp.len() => println!("  PARITY: 100% EXACT BIT-FOR-BIT TOKEN MATCH ({} / {})!", ids_mtp.len(), ids_serial.len()),
                Some(idx) => println!("  PARITY DIFF at token {}: serial={} vs mtp={}", idx, ids_serial[idx], ids_mtp[idx]),
                None => println!("  PARITY LENGTH DIFF: serial={} vs mtp={}", ids_serial.len(), ids_mtp.len()),
            }
            println!("=== Sample Output ===\n{}", tok.decode_tokens(&ids_mtp, false));
        }
        Command::Bench { prompt_len, gen_tokens } => {
            // Warmup M5 Ultra GPU clocks first!
            let warm: Vec<i32> = vec![1, 3, 25415, 4];
            for _ in 0..10 {
                engine.reset_state();
                engine.forward(&warm, 0, false, false, true);
            }

            let base_prompt = "Write a clean, well-structured Rust implementation of a lock-free ring buffer with detailed explanation of memory ordering semantics, cache-line padding to prevent false sharing, and unit tests. ";
            let mut prompt_ids = vec![1, 3];
            let chunk = tok.encode_text(base_prompt);
            while prompt_ids.len() + chunk.len() + 1 < prompt_len {
                prompt_ids.extend_from_slice(&chunk);
            }
            prompt_ids.push(4);

            // 1. Cold prefill + M=1 serial decode
            let p_m1 = GenParams { max_tokens: gen_tokens, temperature: 0.0, use_mtp: false, use_ngram: false, use_prefix_cache: false, ..Default::default() };
            let (_i1, s1) = run_generation_with_ready(&mut engine, &prompt_ids, &p_m1, |_| {}, |_| true);

            // 2. Cold prefill + MTP speculative decode
            let p_mtp = GenParams { max_tokens: gen_tokens, temperature: 0.0, use_mtp: !cli.no_mtp, use_shortlist: !cli.no_shortlist, use_ngram: true, use_prefix_cache: false, mtp_steps: cli.mtp_steps, ..Default::default() };
            let (_i2, s2) = run_generation_with_ready(&mut engine, &prompt_ids, &p_mtp, |_| {}, |_| true);

            println!("============================================================");
            println!("m5x Benchmark: {} | Pinned: {:.2} GiB", model_cfg.inferred_name(), engine.pinned_gib());
            println!("  Prefill ({} tok): {:.1} ms -> {:.1} tok/s", s1.prompt_tokens, s1.prefill_ms, s1.prefill_tok_s());
            println!("  Decode M=1 ({} tok): {:.1} ms -> {:.1} tok/s ({:.2} ms/tok)", s1.generated_tokens, s1.decode_ms, s1.decode_tok_s(), s1.decode_ms / s1.generated_tokens.max(1) as f64);
            println!("  Decode MTP ({} tok): {:.1} ms -> {:.1} tok/s ({:.2} tok/step, {:.2}x speedup)", s2.generated_tokens, s2.decode_ms, s2.decode_tok_s(), s2.avg_tokens_per_step(), s2.decode_tok_s() / s1.decode_tok_s().max(1e-6));
            println!("============================================================");
        }
        Command::DumpLogits { prompt, out, effort } => {
            let msgs = vec![ChatMessage { role: "user".into(), content: prompt, reasoning: None, tool_calls: vec![], tool_call_id: None, name: None }];
            let prompt_ids = encode_chat_v15(&tok, &msgs, None, ReasoningEffort::from_opt(Some(&effort)));
            engine.reset_state();
            let t0 = Instant::now();
            let (top1, gpu_ms) = engine.forward(&prompt_ids, 0, false, false, false);
            let logits = engine.logits_slice(0);
            let bytes: &[u8] = unsafe { std::slice::from_raw_parts(logits.as_ptr() as *const u8, logits.len() * 4) };
            std::fs::write(&out, bytes).expect("write logits");
            println!(
                "Dumped {} FP32 logits to {} | top1={} ({:?}) | gpu={:.2}ms wall={:.2}ms",
                logits.len(),
                out.display(),
                top1,
                tok.decode_tokens(&[top1], false),
                gpu_ms,
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
    }
}
