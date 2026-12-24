//! tidelm-server entrypoint for NemoChonk (Mistral 5 hybrid: 3-stream wide residual + GDP-3 +
//! DSA Sparse MQA + clamped-ReLU^2 Shortcut LatentMoE + Native MTP + Pixtral Vision) EXL3 checkpoints.
//!
//! Supports both CLI smoke/benchmark mode (`--smoke-tokens` / `--bench-prefill`) and full
//! OpenAI-compatible HTTP/1.1 serving (`/health`, `/v1/models`, `/v1/chat/completions`,
//! `/v1/completions`) with continuous multi-session batching (up to 6+ concurrent sessions,
//! 1M-token shared paged KV pool) and Pixtral multimodal vision.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tidelm_cuda::DeviceBuffer;
use tidelm_image::pixtral::{prepare_pixtral, PixtralPrepared};
use tidelm_nemochonk::config::{is_nemochonk_dir, load_config};
use tidelm_nemochonk::forward::{configure_kernels, MtpStats, NemoChonkEngine, ProfileStats, VisionSpan};
use tidelm_nemochonk::DFlashSampleParams;
use tidelm_nemochonk::pack::PackLayout;
use tidelm_nemochonk::vision::PixtralVisionWeights;
use tidelm_nemochonk::weights::NemoChonkWeights;
use tidelm_text::tekken::{
    TekkenStreamDecoder, TekkenTokenizer, TOK_ARGS, TOK_AVAIL_TOOLS, TOK_AVAIL_TOOLS_END, TOK_BOS,
    TOK_EOS, TOK_IMG, TOK_IMG_BREAK, TOK_IMG_END, TOK_INST, TOK_INST_END, TOK_MODEL_SETTINGS,
    TOK_MODEL_SETTINGS_END, TOK_SYS, TOK_SYS_END, TOK_THINK, TOK_THINK_END, TOK_TOOL_CALLS,
    TOK_TOOL_RES, TOK_TOOL_RES_END,
};

use crate::arg;

pub fn is_nemochonk(model_dir: &Path) -> bool {
    is_nemochonk_dir(model_dir)
}

// ============================================================================
// Sampling (exact greedy when temperature <= 0, seeded top-k/top-p otherwise)
// ============================================================================

#[derive(Clone, Debug)]
struct SampleParams {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    seed: u64,
}

impl SampleParams {
    fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }
}

struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e3779b97f4a7c15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// The canonical sampling law (the same as the GPU sampler nc_canon_sample_rows and the DFlash2
/// rejection sampler nc_spec_accept): temperature, then top_k (0 = off; NO implicit cap), top_p on the
/// top-k-renormalised distribution, min_p relative to the max; every filter keeps { x >= threshold }
/// (ties kept). Used on the host only for the first token after prefill.
fn sample_logits(logits: &[f32], p: &SampleParams, rng: &mut Rng64) -> u32 {
    let mut mx = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > mx {
            mx = v;
            best_i = i;
        }
    }
    if p.is_greedy() || !mx.is_finite() {
        return best_i as u32;
    }
    let t = p.temperature;
    // candidates sorted by value desc (elements more than 40 nats below the max carry < 1e-17 of the
    // mass each and can never be inside a top_p / min_p threshold that matters)
    let mut vals: Vec<f32> = logits.iter().copied().filter(|v| v.is_finite() && (v - mx) / t > -40.0).collect();
    vals.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut thr = f32::NEG_INFINITY;
    let mut zk_end = vals.len();
    if p.top_k > 0 && p.top_k < logits.len() {
        let kth = if p.top_k <= vals.len() { vals[p.top_k - 1] } else { f32::NEG_INFINITY };
        thr = thr.max(kth);
        zk_end = vals.iter().position(|&v| v < kth).unwrap_or(vals.len());
    }
    if p.top_p > 0.0 && p.top_p < 1.0 {
        let w: Vec<f64> = vals[..zk_end].iter().map(|&v| (((v - mx) / t) as f64).exp()).collect();
        let zk: f64 = w.iter().sum();
        let target = p.top_p as f64 * zk;
        let mut cum = 0.0f64;
        let mut tp = vals[0];
        let mut j = 0;
        while j < zk_end {
            // a whole tie group at once (ties are kept)
            let v = vals[j];
            while j < zk_end && vals[j] == v {
                cum += w[j];
                j += 1;
            }
            tp = v;
            if cum >= target {
                break;
            }
        }
        thr = thr.max(tp);
    }
    if p.min_p > 0.0 {
        thr = thr.max(if p.min_p >= 1.0 { mx } else { mx + t * p.min_p.ln() });
    }
    let mut total = 0.0f64;
    for &v in logits {
        if v.is_finite() && v >= thr {
            total += (((v - mx) / t) as f64).exp();
        }
    }
    let mut r = rng.next_f32() as f64 * total;
    let mut last = best_i;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v >= thr {
            let w = (((v - mx) / t) as f64).exp();
            last = i;
            if r < w {
                return i as u32;
            }
            r -= w;
        }
    }
    last as u32
}

// ============================================================================
// Image loading & Mistral v15 Multimodal Chat Template
// ============================================================================

fn decode_b64_bytes(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte {b}")),
        };
        buf = (buf << 6) | (v as u32);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

fn fetch_image_bytes(url: &str) -> Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or("malformed data URL")?;
        if !meta.starts_with("image/") || !meta.contains(";base64") {
            return Err(format!("unsupported data URL media type: {meta}"));
        }
        return decode_b64_bytes(data);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        let resp = ureq::get(url).call().map_err(|e| format!("image fetch failed: {e}"))?;
        let mut buf = Vec::new();
        resp.into_reader()
            .take(32 * 1024 * 1024)
            .read_to_end(&mut buf)
            .map_err(|e| format!("image read failed: {e}"))?;
        return Ok(buf);
    }
    Err(format!("unsupported image_url scheme (expected data:image/...;base64, or http(s)://)"))
}

struct PreparedImagePlacement {
    img: PixtralPrepared,
    image_hash: [u8; 32],
    /// For each row r in 0..img.llm_h, the prompt token offset where that row's `llm_w` `[IMG]` tokens begin.
    row_token_offsets: Vec<usize>,
}

fn hash_image_bytes(raw_bytes: &[u8], vision_max_edge: usize) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update((vision_max_edge as u64).to_le_bytes());
    h.update(raw_bytes);
    h.finalize().into()
}

fn build_mistral_v15_prompt(
    tok: &TekkenTokenizer,
    messages: &[Value],
    tools: Option<&[Value]>,
    model_settings: Option<&Value>,
    vision_enabled: bool,
    vision_max_edge: usize,
    patch_size: usize,
    merge_size: usize,
) -> Result<(Vec<u32>, Vec<PreparedImagePlacement>), String> {
    let mut ids: Vec<u32> = Vec::with_capacity(256);
    let mut images: Vec<PreparedImagePlacement> = Vec::new();
    ids.push(TOK_BOS);

    // Collect leading system messages (if any) into [SYSTEM_PROMPT] ... [/SYSTEM_PROMPT]
    let mut idx = 0usize;
    let mut sys_parts: Vec<String> = Vec::new();
    while idx < messages.len() && messages[idx]["role"].as_str() == Some("system") {
        if let Some(s) = messages[idx]["content"].as_str() {
            sys_parts.push(s.to_string());
        } else if let Some(arr) = messages[idx]["content"].as_array() {
            for p in arr {
                if let Some(t) = p["text"].as_str() {
                    sys_parts.push(t.to_string());
                }
            }
        }
        idx += 1;
    }
    if !sys_parts.is_empty() {
        ids.push(TOK_SYS);
        let sys_text = sys_parts.join("\n\n");
        ids.extend(tok.encode(&sys_text).map_err(|e| e.to_string())?);
        ids.push(TOK_SYS_END);
    }

    let mut emitted_tools_settings = false;
    while idx < messages.len() {
        let msg = &messages[idx];
        let role = msg["role"].as_str().unwrap_or("user");
        match role {
            "user" => {
                if !emitted_tools_settings {
                    emitted_tools_settings = true;
                    if let Some(tools_arr) = tools {
                        if !tools_arr.is_empty() {
                            ids.push(TOK_AVAIL_TOOLS);
                            let tools_json = serde_json::to_string(tools_arr).map_err(|e| e.to_string())?;
                            ids.extend(tok.encode(&tools_json).map_err(|e| e.to_string())?);
                            ids.push(TOK_AVAIL_TOOLS_END);
                        }
                    }
                    if let Some(ms) = model_settings {
                        ids.push(TOK_MODEL_SETTINGS);
                        let ms_json = serde_json::to_string(ms).map_err(|e| e.to_string())?;
                        ids.extend(tok.encode(&ms_json).map_err(|e| e.to_string())?);
                        ids.push(TOK_MODEL_SETTINGS_END);
                    }
                }
                ids.push(TOK_INST);
                if let Some(s) = msg["content"].as_str() {
                    ids.extend(tok.encode(s).map_err(|e| e.to_string())?);
                } else if let Some(arr) = msg["content"].as_array() {
                    for part in arr {
                        let ptype = part["type"].as_str().unwrap_or("text");
                        match ptype {
                            "text" => {
                                if let Some(t) = part["text"].as_str() {
                                    ids.extend(tok.encode(t).map_err(|e| e.to_string())?);
                                }
                            }
                            "image_url" => {
                                if !vision_enabled {
                                    return Err("vision is disabled on this server (start with --vision 1)".into());
                                }
                                let url = part["image_url"]["url"]
                                    .as_str()
                                    .or_else(|| part["image_url"].as_str())
                                    .ok_or("image_url part missing url")?;
                                let raw_bytes = fetch_image_bytes(url)?;
                                let prep = prepare_pixtral(&raw_bytes, vision_max_edge, patch_size, merge_size)?;
                                let mut row_offsets = Vec::with_capacity(prep.llm_h);
                                for r in 0..prep.llm_h {
                                    row_offsets.push(ids.len());
                                    ids.extend(std::iter::repeat_n(TOK_IMG, prep.llm_w));
                                    if r + 1 < prep.llm_h {
                                        ids.push(TOK_IMG_BREAK);
                                    } else {
                                        ids.push(TOK_IMG_END);
                                    }
                                }
                                images.push(PreparedImagePlacement { img: prep, image_hash: hash_image_bytes(&raw_bytes, vision_max_edge), row_token_offsets: row_offsets });
                            }
                            other => {
                                return Err(format!("unsupported message content part type: {other}"));
                            }
                        }
                    }
                }
                ids.push(TOK_INST_END);
            }
            "assistant" => {
                if let Some(rc) = msg["reasoning_content"].as_str() {
                    if !rc.is_empty() {
                        ids.push(TOK_THINK);
                        ids.extend(tok.encode(rc).map_err(|e| e.to_string())?);
                        ids.push(TOK_THINK_END);
                    }
                }
                if let Some(s) = msg["content"].as_str() {
                    if !s.is_empty() {
                        ids.extend(tok.encode(s).map_err(|e| e.to_string())?);
                    }
                } else if let Some(arr) = msg["content"].as_array() {
                    for part in arr {
                        if let Some(t) = part["text"].as_str() {
                            ids.extend(tok.encode(t).map_err(|e| e.to_string())?);
                        }
                    }
                }
                if let Some(tcs) = msg["tool_calls"].as_array() {
                    for tc in tcs {
                        let name = tc["function"]["name"].as_str().unwrap_or("");
                        let args_str = if let Some(a) = tc["function"]["arguments"].as_str() {
                            if a.is_empty() { "{}".to_string() } else { a.to_string() }
                        } else if !tc["function"]["arguments"].is_null() {
                            serde_json::to_string(&tc["function"]["arguments"]).unwrap_or_else(|_| "{}".to_string())
                        } else {
                            "{}".to_string()
                        };
                        ids.push(TOK_TOOL_CALLS);
                        ids.extend(tok.encode(name).map_err(|e| e.to_string())?);
                        ids.push(TOK_ARGS);
                        ids.extend(tok.encode(&args_str).map_err(|e| e.to_string())?);
                    }
                }
                ids.push(TOK_EOS);
            }
            "tool" => {
                ids.push(TOK_TOOL_RES);
                if let Some(s) = msg["content"].as_str() {
                    ids.extend(tok.encode(s).map_err(|e| e.to_string())?);
                } else if let Some(arr) = msg["content"].as_array() {
                    for part in arr {
                        let ptype = part["type"].as_str().unwrap_or("text");
                        if ptype == "text" {
                            if let Some(t) = part["text"].as_str() {
                                ids.extend(tok.encode(t).map_err(|e| e.to_string())?);
                            }
                        } else if ptype == "image_url" && vision_enabled {
                            if let Some(url) = part["image_url"]["url"].as_str().or_else(|| part["image_url"].as_str()) {
                                let raw_bytes = fetch_image_bytes(url)?;
                                let prep = prepare_pixtral(&raw_bytes, vision_max_edge, patch_size, merge_size)?;
                                let mut row_offsets = Vec::with_capacity(prep.llm_h);
                                for r in 0..prep.llm_h {
                                    row_offsets.push(ids.len());
                                    ids.extend(std::iter::repeat_n(TOK_IMG, prep.llm_w));
                                    if r + 1 < prep.llm_h {
                                        ids.push(TOK_IMG_BREAK);
                                    } else {
                                        ids.push(TOK_IMG_END);
                                    }
                                }
                                images.push(PreparedImagePlacement { img: prep, image_hash: hash_image_bytes(&raw_bytes, vision_max_edge), row_token_offsets: row_offsets });
                            }
                        }
                    }
                }
                ids.push(TOK_TOOL_RES_END);
            }
            "system" => {
                ids.push(TOK_SYS);
                if let Some(s) = msg["content"].as_str() {
                    ids.extend(tok.encode(s).map_err(|e| e.to_string())?);
                }
                ids.push(TOK_SYS_END);
            }
            _ => {}
        }
        idx += 1;
    }

    Ok((ids, images))
}

// ============================================================================
// Continuous-Batching Multi-Session Scheduler
// ============================================================================

enum NcEvent {
    Token(u32),
    Done {
        finish_reason: &'static str,
        prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        decode_tok_s: f64,
        prefill_tok_s: f64,
    },
    Error(String),
}

struct NcJob {
    id: u64,
    prompt: Vec<u32>,
    images: Vec<PreparedImagePlacement>,
    max_tokens: usize,
    sample: SampleParams,
    stop_seqs: Vec<String>,
    tx: mpsc::Sender<NcEvent>,
    submitted_at: Instant,
}

struct HealthMetrics {
    kv_tokens: AtomicUsize,
    free_kv_tokens: AtomicUsize,
    max_sessions: AtomicUsize,
    active_sessions: AtomicUsize,
    pending_sessions: AtomicUsize,
    cached_prefixes: AtomicUsize,
    cached_prefix_tokens: AtomicUsize,
    vision: bool,
    mtp_k: usize,
    dflash_block_size: usize,
}

impl HealthMetrics {
    fn new(kv_tokens: usize, max_sessions: usize, vision: bool, mtp_k: usize, dflash_block_size: usize) -> Self {
        Self {
            kv_tokens: AtomicUsize::new(kv_tokens),
            free_kv_tokens: AtomicUsize::new(kv_tokens),
            max_sessions: AtomicUsize::new(max_sessions),
            active_sessions: AtomicUsize::new(0),
            pending_sessions: AtomicUsize::new(0),
            cached_prefixes: AtomicUsize::new(0),
            cached_prefix_tokens: AtomicUsize::new(0),
            vision,
            mtp_k,
            dflash_block_size,
        }
    }

    fn update(&self, free_kv_tokens: usize, active: usize, pending: usize, cached_prefixes: usize, cached_tokens: usize) {
        self.free_kv_tokens.store(free_kv_tokens, Ordering::Relaxed);
        self.active_sessions.store(active, Ordering::Relaxed);
        self.pending_sessions.store(pending, Ordering::Relaxed);
        self.cached_prefixes.store(cached_prefixes, Ordering::Relaxed);
        self.cached_prefix_tokens.store(cached_tokens, Ordering::Relaxed);
    }
}

enum NcCmd {
    Submit(NcJob),
    Cancel(u64),
}

struct ActiveSession {
    id: u64,
    slot: usize,
    last_token: u32,
    generated: usize,
    max_tokens: usize,
    prompt_tokens: usize,
    sample: SampleParams,
    rng: Rng64,
    stop_seqs: Vec<String>,
    accum_text: String,
    tx: mpsc::Sender<NcEvent>,
    first_tok_at: Instant,
    ttft_ms: f64,
    prefill_tok_s: f64,
    spec_label: Option<&'static str>,
    spec_rounds: usize,
    spec_proposed: usize,
    spec_accepted: usize,
    df_stats: tidelm_nemochonk::DFlashRoundStats,
}

impl ActiveSession {
    fn emit_and_check(&mut self, tok: u32, tokenizer: &TekkenTokenizer) -> Option<&'static str> {
        if tok == TOK_EOS {
            return Some("stop");
        }
        self.generated += 1;
        if self.tx.send(NcEvent::Token(tok)).is_err() {
            return Some("cancelled");
        }
        if !self.stop_seqs.is_empty() {
            let piece = tokenizer.decode(&[tok], true);
            self.accum_text.push_str(&piece);
            for s in &self.stop_seqs {
                if self.accum_text.ends_with(s.as_str()) {
                    return Some("stop");
                }
            }
            if self.accum_text.len() > 512 {
                let keep = self.accum_text.len() - 256;
                let mut cut = keep; while cut < self.accum_text.len() && !self.accum_text.is_char_boundary(cut) { cut += 1; }
                self.accum_text.drain(..cut);
            }
        }
        if self.generated >= self.max_tokens {
            return Some("length");
        }
        None
    }

    fn finish(self, reason: &'static str) {
        let decode_ms = self.first_tok_at.elapsed().as_secs_f64() * 1000.0;
        let decode_toks = self.generated.saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && decode_toks > 0 {
            decode_toks as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        if let Some(lbl) = self.spec_label {
            if self.spec_rounds > 0 {
                let acc_pct = if self.spec_proposed > 0 {
                    100.0 * (self.spec_accepted as f64) / (self.spec_proposed as f64)
                } else {
                    0.0
                };
                let avg_tpr = (self.spec_accepted + self.spec_rounds) as f64 / (self.spec_rounds as f64);
                eprintln!(
                    "[nemochonk] req={} spec={} rounds={} proposed={} accepted={} ({:.1}%) avg_tok/round={:.2} decode_tok_s={:.2} gen={}",
                    self.id, lbl, self.spec_rounds, self.spec_proposed, self.spec_accepted, acc_pct, avg_tpr, decode_tok_s, self.generated
                );
                if self.df_stats.rounds > 0 {
                    eprintln!("[dflash2-stats] req={} {}", self.id, self.df_stats.report());
                }
            }
        }
        let _ = self.tx.send(NcEvent::Done {
            finish_reason: reason,
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.generated,
            ttft_ms: self.ttft_ms,
            decode_tok_s,
            prefill_tok_s: self.prefill_tok_s,
        });
    }
}

struct VitEmbedCache {
    max_entries: usize,
    entries: HashMap<[u8; 32], (Arc<DeviceBuffer<u16>>, u64)>,
    clock: u64,
}

impl VitEmbedCache {
    fn new(max_entries: usize) -> Self {
        Self { max_entries, entries: HashMap::new(), clock: 0 }
    }

    fn get(&mut self, key: &[u8; 32]) -> Option<Arc<DeviceBuffer<u16>>> {
        if let Some((buf, ts)) = self.entries.get_mut(key) {
            self.clock += 1;
            *ts = self.clock;
            return Some(Arc::clone(buf));
        }
        None
    }

    fn insert(&mut self, key: [u8; 32], buf: Arc<DeviceBuffer<u16>>) {
        if self.max_entries == 0 {
            return;
        }
        if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
            if let Some(victim) = self.entries.iter().min_by_key(|(_, (_, ts))| *ts).map(|(k, _)| *k) {
                self.entries.remove(&victim);
            }
        }
        self.clock += 1;
        self.entries.insert(key, (buf, self.clock));
    }
}

struct PrefillingSession {
    job: NcJob,
    slot: usize,
    matched_prefix: usize,
    offset: usize,
    gpu_imgs: Vec<(Arc<DeviceBuffer<u16>>, usize, Vec<usize>)>,
    prime_mtp: bool,
    t_pf: Instant,
}

fn run_scheduler(
    mut engine: NemoChonkEngine,
    tokenizer: Arc<TekkenTokenizer>,
    rx: mpsc::Receiver<NcCmd>,
    mtp_k: usize,
    health: Arc<HealthMetrics>,
) {
    let mut active: Vec<ActiveSession> = Vec::new();
    let mut pending: VecDeque<NcJob> = VecDeque::new();
    let mut prefilling: Option<PrefillingSession> = None;
    let mut vit_cache = VitEmbedCache::new(16);

    let sync_health = |eng: &NemoChonkEngine, act: &[ActiveSession], pf: &Option<PrefillingSession>, pend: &VecDeque<NcJob>| {
        health.update(
            eng.free_kv_tokens(),
            act.len() + usize::from(pf.is_some()),
            pend.len(),
            eng.prefix_cache_len(),
            eng.prefix_cache_tokens(),
        );
    };

    loop {
        sync_health(&engine, &active, &prefilling, &pending);
        // 1. Receive commands (block if idle, non-blocking drain otherwise)
        if active.is_empty() && prefilling.is_none() && pending.is_empty() {
            match rx.recv() {
                Ok(cmd) => handle_cmd(cmd, &mut engine, &mut active, &mut prefilling, &mut pending),
                Err(_) => break,
            }
        }
        while let Ok(cmd) = rx.try_recv() {
            handle_cmd(cmd, &mut engine, &mut active, &mut prefilling, &mut pending);
        }
        sync_health(&engine, &active, &prefilling, &pending);

        // 2. Admit one pending job into chunked prefill if slot + KV available
        if prefilling.is_none() && active.len() < engine.max_sessions() {
            if let Some(front) = pending.front() {
                let need_kv = front.prompt.len() + 256;
                if engine.free_kv_tokens_with_eviction() < need_kv {
                    if active.is_empty() {
                        let job = pending.pop_front().unwrap();
                        let _ = job.tx.send(NcEvent::Error(format!(
                            "prompt length {} exceeds available KV pool {}",
                            job.prompt.len(),
                            engine.free_kv_tokens_with_eviction()
                        )));
                    }
                } else if let Some(slot) = engine.alloc_session() {
                    let job = pending.pop_front().unwrap();
                    let t_pf = Instant::now();

                    // Encode images on GPU (with SHA-256 LRU ViT cache)
                    let mut gpu_imgs: Vec<(Arc<DeviceBuffer<u16>>, usize, Vec<usize>)> = Vec::with_capacity(job.images.len());
                    let mut img_err: Option<String> = None;
                    for imp in &job.images {
                        if let Some(cached) = vit_cache.get(&imp.image_hash) {
                            gpu_imgs.push((cached, imp.img.llm_w, imp.row_token_offsets.clone()));
                        } else {
                            match engine.encode_image(imp.img.vit_h, imp.img.vit_w, &imp.img.patches_bf16) {
                                Ok(buf) => {
                                    let arc_buf = Arc::new(buf);
                                    vit_cache.insert(imp.image_hash, Arc::clone(&arc_buf));
                                    gpu_imgs.push((arc_buf, imp.img.llm_w, imp.row_token_offsets.clone()));
                                }
                                Err(e) => {
                                    img_err = Some(e.to_string());
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(e) = img_err {
                        let _ = engine.free_session(slot);
                        let _ = job.tx.send(NcEvent::Error(format!("vision encode failed: {e}")));
                    } else {
                        let matched_prefix = match engine.try_restore_prefix(slot, &job.prompt, !job.images.is_empty()) {
                            Ok(m) => m,
                            Err(e) => {
                                eprintln!("[nemochonk] prefix restore failed (falling back to cold prefill): {e}");
                                0
                            }
                        };
                        let prime_mtp = mtp_k > 0 && job.sample.is_greedy() && active.is_empty() && pending.is_empty();
                        prefilling = Some(PrefillingSession {
                            job,
                            slot,
                            matched_prefix,
                            offset: matched_prefix,
                            gpu_imgs,
                            prime_mtp,
                            t_pf,
                        });
                    }
                }
            }
        }

        // 3. Advance chunked prefill by ONE chunk (interleaved with active decode below!)
        if let Some(mut pf) = prefilling.take() {
            let chunk = engine.chunk_size.max(1);
            let prompt_len = pf.job.prompt.len();
            let end = (pf.offset + chunk).min(prompt_len);
            let is_last = end >= prompt_len;
            let slice = &pf.job.prompt[pf.offset..end];

            let mut spans: Vec<VisionSpan<'_>> = Vec::new();
            for (buf, llm_w, row_offsets) in &pf.gpu_imgs {
                for (r, &tok_off) in row_offsets.iter().enumerate() {
                    spans.push(VisionSpan {
                        token_offset: tok_off,
                        embed_offset: r * llm_w,
                        count: *llm_w,
                        embeds: buf.as_ref(),
                    });
                }
            }

            let step_res = engine.prefill_session_chunk(
                pf.slot,
                slice,
                pf.offset,
                &spans,
                pf.prime_mtp,
                is_last,
            );
            drop(spans);

            match step_res {
                Ok(Some(logits)) => {
                    if pf.job.images.is_empty() {
                        if let Err(e) = engine.save_prefix_snapshot(pf.slot, true) {
                            eprintln!("[nemochonk] prefix save (post-prefill) skipped: {e}");
                        }
                    }
                    let pf_s = pf.t_pf.elapsed().as_secs_f64();
                    if pf.matched_prefix > 0 {
                        eprintln!(
                            "[nemochonk] req={} prefix_hit={}/{} ({:.1}%) suffix={} prefill={:.1}ms",
                            pf.job.id,
                            pf.matched_prefix,
                            prompt_len,
                            100.0 * pf.matched_prefix as f64 / prompt_len.max(1) as f64,
                            prompt_len - pf.matched_prefix,
                            pf_s * 1000.0,
                        );
                    }
                    let ttft_ms = pf.job.submitted_at.elapsed().as_secs_f64() * 1000.0;
                    let prefill_tok_s = if pf_s > 0.0 { prompt_len as f64 / pf_s } else { 0.0 };
                    let mut rng = Rng64::new(pf.job.sample.seed ^ pf.job.id);
                    let first_tok = sample_logits(&logits, &pf.job.sample, &mut rng);

                    let mut sess = ActiveSession {
                        id: pf.job.id,
                        slot: pf.slot,
                        last_token: first_tok,
                        generated: 0,
                        max_tokens: pf.job.max_tokens,
                        prompt_tokens: prompt_len,
                        sample: pf.job.sample,
                        rng,
                        stop_seqs: pf.job.stop_seqs,
                        accum_text: String::new(),
                        tx: pf.job.tx,
                        first_tok_at: Instant::now(),
                        ttft_ms,
                        prefill_tok_s,
                        spec_label: None,
                        spec_rounds: 0,
                        spec_proposed: 0,
                        spec_accepted: 0,
                        df_stats: Default::default(),
                    };

                    if let Some(reason) = sess.emit_and_check(first_tok, &tokenizer) {
                        let _ = engine.save_prefix_snapshot(pf.slot, false);
                        let _ = engine.free_session(pf.slot);
                        sess.finish(reason);
                    } else {
                        active.push(sess);
                    }
                }
                Ok(None) => {
                    pf.offset = end;
                    prefilling = Some(pf);
                }
                Err(e) => {
                    let _ = engine.free_session(pf.slot);
                    let _ = pf.job.tx.send(NcEvent::Error(format!("prefill failed: {e}")));
                }
            }
        }

        if active.is_empty() {
            continue;
        }

        // 4. Decode step: solo DFlash2 (greedy & stochastic) or solo MTP CUDA Graph (greedy), else batched decode
        if active.len() == 1
            && prefilling.is_none()
            && engine.has_dflash()
            && engine.session_dflash_ready(active[0].slot)
        {
            let rem = active[0].max_tokens.saturating_sub(active[0].generated);
            let b = engine.dflash_block_size().min(rem.max(2));
            let slot = active[0].slot;
            let cur = active[0].last_token;
            let sp = DFlashSampleParams {
                temperature: active[0].sample.temperature,
                top_p: active[0].sample.top_p,
                top_k: active[0].sample.top_k,
                min_p: active[0].sample.min_p,
            };
            let seed = active[0].rng.next_u64();
            match engine.decode_session_dflash(slot, cur, b, &sp, seed) {
                Ok((committed, acc)) => {
                    active[0].spec_label = Some("dflash2");
                    active[0].spec_rounds += 1;
                    active[0].spec_proposed += b.saturating_sub(1);
                    active[0].spec_accepted += acc;
                    if let Some(st) = engine.dflash_take_stats() {
                        active[0].df_stats.merge(&st);
                    }
                    let mut done_reason: Option<&'static str> = None;
                    for (tid, _val) in committed {
                        let t = tid as u32;
                        active[0].last_token = t;
                        if let Some(r) = active[0].emit_and_check(t, &tokenizer) {
                            done_reason = Some(r);
                            break;
                        }
                    }
                    if let Some(reason) = done_reason {
                        let sess = active.remove(0);
                        let _ = engine.free_session(sess.slot);
                        sess.finish(reason);
                    }
                }
                Err(e) => {
                    let sess = active.remove(0);
                    let _ = engine.free_session(sess.slot);
                    let _ = sess.tx.send(NcEvent::Error(format!("decode_dflash failed: {e}")));
                }
            }
        } else if active.len() == 1
            && prefilling.is_none()
            && mtp_k > 0
            && active[0].sample.is_greedy()
            && engine.session_mtp_ready(active[0].slot)
        {
            let rem = active[0].max_tokens.saturating_sub(active[0].generated);
            let k = mtp_k.min(rem.saturating_sub(1).max(1));
            let slot = active[0].slot;
            let cur = active[0].last_token;
            match engine.decode_session_mtp(slot, cur, k) {
                Ok((committed, acc)) => {
                    active[0].spec_label = Some("mtp");
                    active[0].spec_rounds += 1;
                    active[0].spec_proposed += k;
                    active[0].spec_accepted += acc;
                    let mut done_reason: Option<&'static str> = None;
                    for (tid, _val) in committed {
                        let t = tid as u32;
                        active[0].last_token = t;
                        if let Some(r) = active[0].emit_and_check(t, &tokenizer) {
                            done_reason = Some(r);
                            break;
                        }
                    }
                    if let Some(reason) = done_reason {
                        let sess = active.remove(0);
                        let _ = engine.save_prefix_snapshot(sess.slot, false);
                        let _ = engine.free_session(sess.slot);
                        sess.finish(reason);
                    }
                }
                Err(e) => {
                    let sess = active.remove(0);
                    let _ = engine.free_session(sess.slot);
                    let _ = sess.tx.send(NcEvent::Error(format!("decode_mtp failed: {e}")));
                }
            }
        } else {
            let slots: Vec<usize> = active.iter().map(|s| s.slot).collect();
            let toks: Vec<u32> = active.iter().map(|s| s.last_token).collect();
            let all_greedy = active.iter().all(|s| s.sample.is_greedy());
            // one canonical law on the GPU for every stochastic row (no CPU fallback, no top_k cap)
            let can_gpu_sample = !all_greedy;
            if all_greedy {
                match engine.decode_batch_argmax(&slots, &toks) {
                    Ok(next_toks) => {
                        let mut finished: Vec<(usize, &'static str)> = Vec::new();
                        for (i, &next_tok) in next_toks.iter().enumerate() {
                            active[i].last_token = next_tok;
                            if let Some(reason) = active[i].emit_and_check(next_tok, &tokenizer) {
                                finished.push((i, reason));
                            }
                        }
                        for (idx, reason) in finished.into_iter().rev() {
                            let sess = active.remove(idx);
                            let _ = engine.save_prefix_snapshot(sess.slot, false);
                            let _ = engine.free_session(sess.slot);
                            sess.finish(reason);
                        }
                    }
                    Err(e) => {
                        let msg = format!("decode_batch_argmax failed: {e}");
                        for sess in active.drain(..) {
                            let _ = engine.free_session(sess.slot);
                            let _ = sess.tx.send(NcEvent::Error(msg.clone()));
                        }
                    }
                }
            } else if can_gpu_sample {
                let temps: Vec<f32> = active.iter().map(|s| s.sample.temperature).collect();
                let top_ps: Vec<f32> = active.iter().map(|s| s.sample.top_p).collect();
                let top_ks: Vec<i32> = active.iter().map(|s| s.sample.top_k.min(i32::MAX as usize) as i32).collect();
                let min_ps: Vec<f32> = active.iter().map(|s| s.sample.min_p).collect();
                let seeds: Vec<u64> = active.iter_mut().map(|s| s.rng.next_u64()).collect();
                match engine.decode_batch_sample(&slots, &toks, &temps, &top_ps, &top_ks, &min_ps, &seeds) {
                    Ok(next_toks) => {
                        let mut finished: Vec<(usize, &'static str)> = Vec::new();
                        for (i, &next_tok) in next_toks.iter().enumerate() {
                            active[i].last_token = next_tok;
                            if let Some(reason) = active[i].emit_and_check(next_tok, &tokenizer) {
                                finished.push((i, reason));
                            }
                        }
                        for (idx, reason) in finished.into_iter().rev() {
                            let sess = active.remove(idx);
                            let _ = engine.save_prefix_snapshot(sess.slot, false);
                            let _ = engine.free_session(sess.slot);
                            sess.finish(reason);
                        }
                    }
                    Err(e) => {
                        let msg = format!("decode_batch_sample failed: {e}");
                        for sess in active.drain(..) {
                            let _ = engine.free_session(sess.slot);
                            let _ = sess.tx.send(NcEvent::Error(msg.clone()));
                        }
                    }
                }
            } else {
                match engine.decode_batch(&slots, &toks) {
                    Ok(batch_logits) => {
                        let mut finished: Vec<(usize, &'static str)> = Vec::new();
                        for (i, logits) in batch_logits.iter().enumerate() {
                            let sc = active[i].sample.clone();
                            let next_tok = sample_logits(logits, &sc, &mut active[i].rng);
                            active[i].last_token = next_tok;
                            if let Some(reason) = active[i].emit_and_check(next_tok, &tokenizer) {
                                finished.push((i, reason));
                            }
                        }
                        for (idx, reason) in finished.into_iter().rev() {
                            let sess = active.remove(idx);
                            let _ = engine.save_prefix_snapshot(sess.slot, false);
                            let _ = engine.free_session(sess.slot);
                            sess.finish(reason);
                        }
                    }
                    Err(e) => {
                        let msg = format!("decode_batch failed: {e}");
                        for sess in active.drain(..) {
                            let _ = engine.free_session(sess.slot);
                            let _ = sess.tx.send(NcEvent::Error(msg.clone()));
                        }
                    }
                }
            }
        }
    }
}

fn handle_cmd(
    cmd: NcCmd,
    engine: &mut NemoChonkEngine,
    active: &mut Vec<ActiveSession>,
    prefilling: &mut Option<PrefillingSession>,
    pending: &mut VecDeque<NcJob>,
) {
    match cmd {
        NcCmd::Submit(job) => pending.push_back(job),
        NcCmd::Cancel(id) => {
            pending.retain(|j| j.id != id);
            if let Some(ref pf) = prefilling {
                if pf.job.id == id {
                    let pf = prefilling.take().unwrap();
                    let _ = engine.free_session(pf.slot);
                    return;
                }
            }
            if let Some(pos) = active.iter().position(|s| s.id == id) {
                let sess = active.remove(pos);
                let _ = engine.free_session(sess.slot);
            }
        }
    }
}

// ============================================================================
// HTTP/1.1 Server (OpenAI /health, /v1/models, /v1/chat/completions, /v1/completions)
// ============================================================================

struct NcServerCtx {
    model_name: String,
    tokenizer: Arc<TekkenTokenizer>,
    tx: mpsc::Sender<NcCmd>,
    next_id: AtomicU64,
    max_seq: usize,
    default_max_tokens: usize,
    vision_enabled: bool,
    vision_max_edge: usize,
    patch_size: usize,
    merge_size: usize,
    api_keys: Vec<String>,
    health: Arc<HealthMetrics>,
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn write_json(stream: &mut TcpStream, status: u16, body: &Value) {
    let payload = serde_json::to_string(body).unwrap_or_else(|_| "{}".into());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    };
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(hdr.as_bytes());
    let _ = stream.write_all(payload.as_bytes());
    let _ = stream.flush();
}

fn write_sse_start(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    )?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn handle_connection(mut stream: TcpStream, ctx: Arc<NcServerCtx>) {
    let mut reader = match stream.try_clone() {
        Ok(s) => BufReader::new(s),
        Err(_) => return,
    };
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_target = parts.next().unwrap_or("");
    let path = raw_target.split('?').next().unwrap_or("").trim_end_matches('/');

    let mut content_len = 0usize;
    let mut sent_keys: Vec<String> = Vec::new();
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            let (k, v) = (k.trim(), v.trim());
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.parse().unwrap_or(0);
            } else if k.eq_ignore_ascii_case("authorization") {
                if let Some((scheme, tok)) = v.split_once(' ') {
                    if scheme.eq_ignore_ascii_case("bearer") {
                        sent_keys.push(tok.trim().to_string());
                    }
                }
            } else if k.eq_ignore_ascii_case("x-api-key") {
                sent_keys.push(v.to_string());
            }
        }
    }

    if !ctx.api_keys.is_empty() && !(method == "GET" && (path == "/health" || path.is_empty())) {
        if !sent_keys.iter().any(|k| ctx.api_keys.iter().any(|ok| ok == k)) {
            write_json(&mut stream, 401, &json!({"error": {"message": "Unauthorized", "type": "auth_error"}}));
            return;
        }
    }

    let mut body = vec![0u8; content_len.min(64 * 1024 * 1024)];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        write_json(&mut stream, 400, &json!({"error": {"message": "failed to read request body"}}));
        return;
    }

    match (method.as_str(), path) {
        ("GET", "/health" | "") => {
            write_json(
                &mut stream,
                200,
                &json!({
                    "status": "ok",
                    "model": ctx.model_name,
                    "max_seq": ctx.max_seq,
                    "kv_tokens": ctx.health.kv_tokens.load(Ordering::Relaxed),
                    "free_kv_tokens": ctx.health.free_kv_tokens.load(Ordering::Relaxed),
                    "max_sessions": ctx.health.max_sessions.load(Ordering::Relaxed),
                    "active_sessions": ctx.health.active_sessions.load(Ordering::Relaxed),
                    "pending_sessions": ctx.health.pending_sessions.load(Ordering::Relaxed),
                    "cached_prefixes": ctx.health.cached_prefixes.load(Ordering::Relaxed),
                    "cached_prefix_tokens": ctx.health.cached_prefix_tokens.load(Ordering::Relaxed),
                    "vision": ctx.health.vision,
                    "mtp": ctx.health.mtp_k,
                    "dflash_block_size": ctx.health.dflash_block_size,
                }),
            );
        }
        ("GET", "/v1/models") => {
            write_json(
                &mut stream,
                200,
                &json!({
                    "object": "list",
                    "data": [{
                        "id": ctx.model_name,
                        "object": "model",
                        "created": now_unix(),
                        "owned_by": "tidelm",
                        "max_model_len": ctx.max_seq,
                    }]
                }),
            );
        }
        ("POST", "/v1/chat/completions") => handle_chat_completions(&mut stream, &ctx, &body),
        ("POST", "/v1/completions") => handle_text_completions(&mut stream, &ctx, &body),
        _ => write_json(&mut stream, 404, &json!({"error": {"message": format!("not found: {method} {path}")}})),
    }
}

fn parse_stop(v: &Value) -> Vec<String> {
    if let Some(s) = v.as_str() {
        vec![s.to_string()]
    } else if let Some(arr) = v.as_array() {
        arr.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
    } else {
        Vec::new()
    }
}

fn parse_sample(req: &Value) -> SampleParams {
    SampleParams {
        temperature: req["temperature"].as_f64().unwrap_or(0.0) as f32,
        top_p: req["top_p"].as_f64().unwrap_or(1.0) as f32,
        top_k: req["top_k"].as_u64().unwrap_or(0) as usize,
        min_p: req["min_p"].as_f64().unwrap_or(0.0) as f32,
        seed: req["seed"].as_u64().unwrap_or(42),
    }
}

fn handle_chat_completions(stream: &mut TcpStream, ctx: &NcServerCtx, body: &[u8]) {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_json(stream, 400, &json!({"error": {"message": format!("invalid JSON: {e}")}}));
            return;
        }
    };
    let Some(messages) = req["messages"].as_array() else {
        write_json(stream, 400, &json!({"error": {"message": "missing messages array"}}));
        return;
    };

    let tools_slice = req["tools"].as_array().map(|v| v.as_slice());
    let model_settings = {
        let enable_thinking = req["chat_template_kwargs"]["enable_thinking"].as_bool()
            .or_else(|| req["enable_thinking"].as_bool());
        let effort = req["reasoning_effort"].as_str()
            .or_else(|| req["chat_template_kwargs"]["reasoning_effort"].as_str());
        if enable_thinking == Some(false) || effort == Some("none") {
            Some(json!({"reasoning_effort": "none"}))
        } else if let Some(eff) = effort {
            if matches!(eff, "low" | "medium" | "high") {
                Some(json!({"reasoning_effort": eff}))
            } else {
                None
            }
        } else {
            None
        }
    };
    let (prompt, images) = match build_mistral_v15_prompt(
        &ctx.tokenizer,
        messages,
        tools_slice,
        model_settings.as_ref(),
        ctx.vision_enabled,
        ctx.vision_max_edge,
        ctx.patch_size,
        ctx.merge_size,
    ) {
        Ok(p) => p,
        Err(e) => {
            write_json(stream, 400, &json!({"error": {"message": e}}));
            return;
        }
    };

    if prompt.len() >= ctx.max_seq {
        write_json(
            stream,
            400,
            &json!({"error": {"message": format!("prompt length {} >= max_seq {}", prompt.len(), ctx.max_seq)}}),
        );
        return;
    }

    let max_tokens = req["max_completion_tokens"]
        .as_u64()
        .or_else(|| req["max_tokens"].as_u64())
        .map(|v| v as usize)
        .unwrap_or(ctx.default_max_tokens)
        .min(ctx.max_seq.saturating_sub(prompt.len()).max(1));

    let do_stream = req["stream"].as_bool().unwrap_or(false);
    let include_usage = req["stream_options"]["include_usage"].as_bool().unwrap_or(true);
    let sample = parse_sample(&req);
    let stop_seqs = parse_stop(&req["stop"]);

    let req_id = ctx.next_id.fetch_add(1, Ordering::Relaxed);
    let cmpl_id = format!("chatcmpl-nc-{req_id}");
    let created = now_unix();

    let (etx, erx) = mpsc::channel();
    if ctx
        .tx
        .send(NcCmd::Submit(NcJob {
            id: req_id,
            prompt,
            images,
            max_tokens,
            sample,
            stop_seqs,
            tx: etx,
            submitted_at: Instant::now(),
        }))
        .is_err()
    {
        write_json(stream, 503, &json!({"error": {"message": "engine unavailable"}}));
        return;
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum OutMode {
        Content,
        Think,
        ToolName,
        ToolArgs,
    }

    let mut dec = TekkenStreamDecoder::default();
    let mut mode = OutMode::Content;
    let mut tc_index: usize = 0;
    let mut has_tool_calls = false;
    let mut cur_tc_id = String::new();
    let mut cur_tc_name = String::new();
    let mut cur_tc_args = String::new();
    let mut tc_header_sent = false;

    if do_stream {
        if write_sse_start(stream).is_err() {
            let _ = ctx.tx.send(NcCmd::Cancel(req_id));
            return;
        }
        let init_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": ctx.model_name,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        });
        if write_sse_data(stream, &init_chunk.to_string()).is_err() {
            let _ = ctx.tx.send(NcCmd::Cancel(req_id));
            return;
        }

        let send_delta = |stream: &mut TcpStream, delta: Value| -> bool {
            let chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": ctx.model_name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
            });
            write_sse_data(stream, &chunk.to_string()).is_ok()
        };

        while let Ok(ev) = erx.recv() {
            match ev {
                NcEvent::Token(tid) => {
                    if tid == TOK_THINK {
                        let rem = dec.flush();
                        if !rem.is_empty() && mode == OutMode::Content {
                            if !send_delta(stream, json!({"content": rem})) {
                                let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                return;
                            }
                        }
                        mode = OutMode::Think;
                        continue;
                    }
                    if tid == TOK_THINK_END {
                        let rem = dec.flush();
                        if !rem.is_empty() && mode == OutMode::Think {
                            if !send_delta(stream, json!({"reasoning_content": rem})) {
                                let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                return;
                            }
                        }
                        mode = OutMode::Content;
                        continue;
                    }
                    if tid == TOK_TOOL_CALLS {
                        let rem = dec.flush();
                        match mode {
                            OutMode::Content if !rem.is_empty() => {
                                if !send_delta(stream, json!({"content": rem})) {
                                    let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                    return;
                                }
                            }
                            OutMode::Think if !rem.is_empty() => {
                                if !send_delta(stream, json!({"reasoning_content": rem})) {
                                    let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                    return;
                                }
                            }
                            OutMode::ToolArgs => {
                                if !rem.is_empty() {
                                    if !send_delta(stream, json!({"tool_calls": [{"index": tc_index, "function": {"arguments": rem}}]})) {
                                        let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                        return;
                                    }
                                }
                                tc_index += 1;
                            }
                            OutMode::ToolName => {
                                cur_tc_name.push_str(&rem);
                                if !tc_header_sent && !cur_tc_name.trim().is_empty() {
                                    let _ = send_delta(stream, json!({"tool_calls": [{"index": tc_index, "id": cur_tc_id, "type": "function", "function": {"name": cur_tc_name.trim(), "arguments": "{}"}}]}));
                                }
                                tc_index += 1;
                            }
                            _ => {}
                        }
                        has_tool_calls = true;
                        cur_tc_id = format!("c{:08x}", (req_id.wrapping_mul(131)) ^ (tc_index as u64 + 1));
                        cur_tc_name.clear();
                        cur_tc_args.clear();
                        tc_header_sent = false;
                        mode = OutMode::ToolName;
                        continue;
                    }
                    if tid == TOK_ARGS {
                        let rem = dec.flush();
                        if mode == OutMode::ToolName {
                            cur_tc_name.push_str(&rem);
                            let name_trimmed = cur_tc_name.trim().to_string();
                            tc_header_sent = true;
                            if !send_delta(stream, json!({"tool_calls": [{"index": tc_index, "id": cur_tc_id, "type": "function", "function": {"name": name_trimmed, "arguments": ""}}]})) {
                                let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                return;
                            }
                        }
                        mode = OutMode::ToolArgs;
                        continue;
                    }
                    let txt = dec.push(&ctx.tokenizer, tid);
                    if txt.is_empty() {
                        continue;
                    }
                    match mode {
                        OutMode::Think => {
                            if !send_delta(stream, json!({"reasoning_content": txt})) {
                                let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                return;
                            }
                        }
                        OutMode::Content => {
                            if !send_delta(stream, json!({"content": txt})) {
                                let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                return;
                            }
                        }
                        OutMode::ToolName => {
                            cur_tc_name.push_str(&txt);
                        }
                        OutMode::ToolArgs => {
                            if !send_delta(stream, json!({"tool_calls": [{"index": tc_index, "function": {"arguments": txt}}]})) {
                                let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                                return;
                            }
                        }
                    }
                }
                NcEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    ttft_ms,
                    decode_tok_s,
                    prefill_tok_s,
                } => {
                    let rem = dec.flush();
                    match mode {
                        OutMode::Think if !rem.is_empty() => {
                            let _ = send_delta(stream, json!({"reasoning_content": rem}));
                        }
                        OutMode::Content if !rem.is_empty() => {
                            let _ = send_delta(stream, json!({"content": rem}));
                        }
                        OutMode::ToolName => {
                            cur_tc_name.push_str(&rem);
                            if !tc_header_sent && !cur_tc_name.trim().is_empty() {
                                let _ = send_delta(stream, json!({"tool_calls": [{"index": tc_index, "id": cur_tc_id, "type": "function", "function": {"name": cur_tc_name.trim(), "arguments": "{}"}}]}));
                            }
                        }
                        OutMode::ToolArgs if !rem.is_empty() => {
                            let _ = send_delta(stream, json!({"tool_calls": [{"index": tc_index, "function": {"arguments": rem}}]}));
                        }
                        _ => {}
                    }
                    let eff_finish = if has_tool_calls && finish_reason == "stop" {
                        "tool_calls"
                    } else {
                        finish_reason
                    };
                    let mut final_chunk = json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": ctx.model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": eff_finish}]
                    });
                    if include_usage {
                        final_chunk["usage"] = json!({
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        });
                        final_chunk["x_engine_stats"] = json!({
                            "ttft_ms": ttft_ms,
                            "prefill_tok_s": prefill_tok_s,
                            "decode_tok_s": decode_tok_s,
                        });
                    }
                    let _ = write_sse_data(stream, &final_chunk.to_string());
                    let _ = write_sse_data(stream, "[DONE]");
                    break;
                }
                NcEvent::Error(e) => {
                    let err_chunk = json!({"error": {"message": e}});
                    let _ = write_sse_data(stream, &err_chunk.to_string());
                    let _ = write_sse_data(stream, "[DONE]");
                    break;
                }
            }
        }
    } else {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls_out: Vec<Value> = Vec::new();
        let mut finish_reason = "stop";
        let mut prompt_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut ttft_ms = 0.0f64;
        let mut decode_tok_s = 0.0f64;
        let mut prefill_tok_s = 0.0f64;

        let push_tc = |out: &mut Vec<Value>, id: &str, name: &str, args: &str| {
            let n = name.trim();
            if n.is_empty() { return; }
            let a = if args.trim().is_empty() { "{}" } else { args.trim() };
            out.push(json!({
                "id": id,
                "type": "function",
                "function": {"name": n, "arguments": a}
            }));
        };

        while let Ok(ev) = erx.recv() {
            match ev {
                NcEvent::Token(tid) => {
                    if tid == TOK_THINK {
                        let rem = dec.flush();
                        if mode == OutMode::Content { content.push_str(&rem); }
                        mode = OutMode::Think;
                        continue;
                    }
                    if tid == TOK_THINK_END {
                        let rem = dec.flush();
                        if mode == OutMode::Think { reasoning.push_str(&rem); }
                        mode = OutMode::Content;
                        continue;
                    }
                    if tid == TOK_TOOL_CALLS {
                        let rem = dec.flush();
                        match mode {
                            OutMode::Content => content.push_str(&rem),
                            OutMode::Think => reasoning.push_str(&rem),
                            OutMode::ToolName => {
                                cur_tc_name.push_str(&rem);
                                push_tc(&mut tool_calls_out, &cur_tc_id, &cur_tc_name, "{}");
                                tc_index += 1;
                            }
                            OutMode::ToolArgs => {
                                cur_tc_args.push_str(&rem);
                                push_tc(&mut tool_calls_out, &cur_tc_id, &cur_tc_name, &cur_tc_args);
                                tc_index += 1;
                            }
                        }
                        has_tool_calls = true;
                        cur_tc_id = format!("c{:08x}", (req_id.wrapping_mul(131)) ^ (tc_index as u64 + 1));
                        cur_tc_name.clear();
                        cur_tc_args.clear();
                        mode = OutMode::ToolName;
                        continue;
                    }
                    if tid == TOK_ARGS {
                        let rem = dec.flush();
                        if mode == OutMode::ToolName { cur_tc_name.push_str(&rem); }
                        mode = OutMode::ToolArgs;
                        continue;
                    }
                    let txt = dec.push(&ctx.tokenizer, tid);
                    match mode {
                        OutMode::Think => reasoning.push_str(&txt),
                        OutMode::Content => content.push_str(&txt),
                        OutMode::ToolName => cur_tc_name.push_str(&txt),
                        OutMode::ToolArgs => cur_tc_args.push_str(&txt),
                    }
                }
                NcEvent::Done {
                    finish_reason: fr,
                    prompt_tokens: pt,
                    completion_tokens: ct,
                    ttft_ms: tm,
                    decode_tok_s: dt,
                    prefill_tok_s: pf,
                } => {
                    let rem = dec.flush();
                    match mode {
                        OutMode::Think => reasoning.push_str(&rem),
                        OutMode::Content => content.push_str(&rem),
                        OutMode::ToolName => {
                            cur_tc_name.push_str(&rem);
                            push_tc(&mut tool_calls_out, &cur_tc_id, &cur_tc_name, "{}");
                        }
                        OutMode::ToolArgs => {
                            cur_tc_args.push_str(&rem);
                            push_tc(&mut tool_calls_out, &cur_tc_id, &cur_tc_name, &cur_tc_args);
                        }
                    }
                    finish_reason = fr;
                    prompt_tokens = pt;
                    completion_tokens = ct;
                    ttft_ms = tm;
                    decode_tok_s = dt;
                    prefill_tok_s = pf;
                    break;
                }
                NcEvent::Error(e) => {
                    write_json(stream, 500, &json!({"error": {"message": e}}));
                    return;
                }
            }
        }

        let eff_finish = if !tool_calls_out.is_empty() && finish_reason == "stop" {
            "tool_calls"
        } else {
            finish_reason
        };
        let mut msg_obj = if !tool_calls_out.is_empty() && content.is_empty() {
            json!({"role": "assistant", "content": null, "tool_calls": tool_calls_out})
        } else if !tool_calls_out.is_empty() {
            json!({"role": "assistant", "content": content, "tool_calls": tool_calls_out})
        } else {
            json!({"role": "assistant", "content": content})
        };
        if !reasoning.is_empty() {
            msg_obj["reasoning_content"] = json!(reasoning);
        }
        write_json(
            stream,
            200,
            &json!({
                "id": cmpl_id,
                "object": "chat.completion",
                "created": created,
                "model": ctx.model_name,
                "choices": [{
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": eff_finish,
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "x_engine_stats": {
                    "ttft_ms": ttft_ms,
                    "prefill_tok_s": prefill_tok_s,
                    "decode_tok_s": decode_tok_s,
                }
            }),
        );
    }
}

fn handle_text_completions(stream: &mut TcpStream, ctx: &NcServerCtx, body: &[u8]) {
    let req: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            write_json(stream, 400, &json!({"error": {"message": format!("invalid JSON: {e}")}}));
            return;
        }
    };
    let Some(prompt_str) = req["prompt"].as_str() else {
        write_json(stream, 400, &json!({"error": {"message": "missing prompt string"}}));
        return;
    };
    let mut prompt = vec![TOK_BOS];
    match ctx.tokenizer.encode(prompt_str) {
        Ok(ids) => prompt.extend(ids),
        Err(e) => {
            write_json(stream, 400, &json!({"error": {"message": format!("tokenize failed: {e}")}}));
            return;
        }
    }
    let max_tokens = req["max_tokens"]
        .as_u64()
        .map(|v| v as usize)
        .unwrap_or(ctx.default_max_tokens)
        .min(ctx.max_seq.saturating_sub(prompt.len()).max(1));
    let do_stream = req["stream"].as_bool().unwrap_or(false);
    let sample = parse_sample(&req);
    let stop_seqs = parse_stop(&req["stop"]);

    let req_id = ctx.next_id.fetch_add(1, Ordering::Relaxed);
    let cmpl_id = format!("cmpl-nc-{req_id}");
    let created = now_unix();
    let (etx, erx) = mpsc::channel();
    if ctx
        .tx
        .send(NcCmd::Submit(NcJob {
            id: req_id,
            prompt,
            images: Vec::new(),
            max_tokens,
            sample,
            stop_seqs,
            tx: etx,
            submitted_at: Instant::now(),
        }))
        .is_err()
    {
        write_json(stream, 503, &json!({"error": {"message": "engine unavailable"}}));
        return;
    }

    let mut dec = TekkenStreamDecoder::default();
    if do_stream {
        if write_sse_start(stream).is_err() {
            let _ = ctx.tx.send(NcCmd::Cancel(req_id));
            return;
        }
        while let Ok(ev) = erx.recv() {
            match ev {
                NcEvent::Token(tid) => {
                    let txt = dec.push(&ctx.tokenizer, tid);
                    if txt.is_empty() { continue; }
                    let chunk = json!({
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": ctx.model_name,
                        "choices": [{"index": 0, "text": txt, "finish_reason": null}]
                    });
                    if write_sse_data(stream, &chunk.to_string()).is_err() {
                        let _ = ctx.tx.send(NcCmd::Cancel(req_id));
                        return;
                    }
                }
                NcEvent::Done { finish_reason, prompt_tokens, completion_tokens, .. } => {
                    let rem = dec.flush();
                    let chunk = json!({
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": ctx.model_name,
                        "choices": [{"index": 0, "text": rem, "finish_reason": finish_reason}],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        }
                    });
                    let _ = write_sse_data(stream, &chunk.to_string());
                    let _ = write_sse_data(stream, "[DONE]");
                    break;
                }
                NcEvent::Error(e) => {
                    let _ = write_sse_data(stream, &json!({"error": {"message": e}}).to_string());
                    let _ = write_sse_data(stream, "[DONE]");
                    break;
                }
            }
        }
    } else {
        let mut text = String::new();
        let mut finish_reason = "stop";
        let mut pt = 0usize;
        let mut ct = 0usize;
        while let Ok(ev) = erx.recv() {
            match ev {
                NcEvent::Token(tid) => text.push_str(&dec.push(&ctx.tokenizer, tid)),
                NcEvent::Done { finish_reason: fr, prompt_tokens, completion_tokens, .. } => {
                    text.push_str(&dec.flush());
                    finish_reason = fr;
                    pt = prompt_tokens;
                    ct = completion_tokens;
                    break;
                }
                NcEvent::Error(e) => {
                    write_json(stream, 500, &json!({"error": {"message": e}}));
                    return;
                }
            }
        }
        write_json(
            stream,
            200,
            &json!({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": ctx.model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
            }),
        );
    }
}

// ============================================================================
// CLI Smoke/Bench Helpers + Main Entrypoint
// ============================================================================

fn run_mtp_decode(
    engine: &mut NemoChonkEngine,
    first_tok: usize,
    first_logit: f32,
    steps: usize,
    mtp_k: usize,
) -> tidelm_engine::Result<(Vec<(usize, f32)>, MtpStats, f64)> {
    let mut gen = Vec::with_capacity(steps);
    gen.push((first_tok, first_logit));
    let mut stats = MtpStats::default();
    let mut cur = first_tok as u32;
    let t0 = Instant::now();
    while gen.len() < steps {
        let rem = steps - gen.len();
        let k = mtp_k.min(rem.saturating_sub(1).max(1));
        let (committed, acc) = engine.decode_mtp_round(cur, k)?;
        stats.rounds += 1;
        stats.proposed += k;
        stats.accepted += acc;
        for &(tid, l) in &committed {
            if gen.len() < steps {
                gen.push((tid, l));
                stats.emitted += 1;
            }
            cur = tid as u32;
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((gen, stats, ms))
}

fn run_dflash_decode(
    engine: &mut NemoChonkEngine,
    first_tok: usize,
    first_logit: f32,
    steps: usize,
    block_size: usize,
) -> tidelm_engine::Result<(Vec<(usize, f32)>, MtpStats, f64)> {
    let mut gen = Vec::with_capacity(steps);
    gen.push((first_tok, first_logit));
    let mut cur = first_tok as u32;
    let mut stats = MtpStats::default();
    let sample = DFlashSampleParams::greedy();
    let t_dec = Instant::now();
    while gen.len() < steps {
        let rem = steps - gen.len();
        let b = block_size.min(rem + 1).max(2);
        let (committed, acc) = engine.decode_session_dflash(0, cur, b, &sample, 42)?;
        stats.rounds += 1;
        stats.proposed += b - 1;
        stats.accepted += acc;
        for (tid, val) in committed {
            if gen.len() >= steps {
                break;
            }
            gen.push((tid, val));
            cur = tid as u32;
            stats.emitted += 1;
        }
    }
    let ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    Ok((gen, stats, ms))
}

pub fn main(args: &[String], model_dir: PathBuf) -> tidelm_engine::Result<()> {
    const VALUED: [&str; 23] = [
        "--model-dir", "--max-seq", "--kv-tokens", "--lanes", "--max-sessions", "--chunk",
        "--host", "--port", "--served-model-name", "--vision", "--vision-max-edge",
        "--mtp", "--dflash-dir", "--dflash-block-size",
        "--smoke-tokens", "--smoke-steps", "--pdl", "--evict-first", "--graph",
        "--profile", "--bench-prefill", "--default-max-tokens", "--api-key",
    ];
    let mut i = 1;
    while i < args.len() {
        let a = args[i].as_str();
        if VALUED.contains(&a) {
            i += 2;
        } else if a == "--graphs" {
            i += 1;
        } else {
            return Err(format!("tidelm-server (NemoChonk): unknown argument {a}").into());
        }
    }

    let num = |name: &str, d: usize| -> tidelm_engine::Result<usize> {
        Ok(arg(args, name)
            .map(|v| v.parse::<usize>())
            .transpose()
            .map_err(|e| format!("{name}: {e}"))?
            .unwrap_or(d))
    };

    let smoke_mode = arg(args, "--smoke-tokens").is_some() || arg(args, "--bench-prefill").is_some();
    let max_seq = num("--max-seq", if smoke_mode { 32768 } else { 1_048_576 })?;
    let kv_tokens = num("--kv-tokens", max_seq)?;
    let max_sessions = arg(args, "--max-sessions")
        .or_else(|| arg(args, "--lanes"))
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|e| format!("--lanes/--max-sessions: {e}"))?
        .unwrap_or(if smoke_mode { 1 } else { 6 });
    let chunk = num("--chunk", 1024)?;
    let vision_flag = num("--vision", if smoke_mode { 0 } else { 1 })?;
    let vision_max_edge = num("--vision-max-edge", 1540)?;
    let dflash_dir = arg(args, "--dflash-dir").map(PathBuf::from);
    let dflash_block_size = arg(args, "--dflash-block-size")
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|e| format!("--dflash-block-size: {e}"))?;
    let explicit_mtp = arg(args, "--mtp")
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|e| format!("--mtp: {e}"))?;
    if dflash_dir.is_some() && explicit_mtp.unwrap_or(0) > 0 {
        return Err("--dflash-dir and --mtp > 0 cannot be combined; pass --mtp 0 or omit --mtp when using --dflash-dir".into());
    }
    let mtp_k = if dflash_dir.is_some() { 0 } else { explicit_mtp.unwrap_or(3) };
    let pdl = num("--pdl", 1)?;
    let evict_first = num("--evict-first", 1)?;
    let use_graph = num("--graph", 1)? != 0;
    let profile = num("--profile", 0)? != 0;
    let bench_prefill = num("--bench-prefill", 0)?;
    let default_max_tokens = num("--default-max-tokens", 4096)?;

    configure_kernels(pdl != 0, evict_first != 0);

    let t0 = Instant::now();
    let cfg = load_config(&model_dir)?;
    let pack = PackLayout::discover(&model_dir)?;
    let weights = NemoChonkWeights::load(&cfg, &pack)?;
    let vision_weights = if vision_flag != 0 {
        PixtralVisionWeights::load(&cfg, &pack)?
    } else {
        None
    };
    let has_mtp = weights.mtp.is_some();
    let active_mtp = if has_mtp { mtp_k } else { 0 };
    let has_vision = vision_weights.is_some();
    let (patch_size, merge_size) = cfg
        .vision
        .as_ref()
        .map(|v| (v.patch_size, v.spatial_merge_size))
        .unwrap_or((14, 2));

    eprintln!(
        "[nemochonk] config: {} blocks ({} GDP-3, {} SparseMQA/DSA, {} MoE, {} Dense), hidden={}, vocab={}, shards={}, pdl={}, ef={}, graph={}, mtp={}, vision={}, max_seq={}, kv_tokens={}, max_sessions={}",
        cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_smqa_layers, cfg.num_moe_layers,
        cfg.num_dense_layers, cfg.hidden_size, cfg.vocab_size, pack.expert_shards.len(),
        pdl, evict_first, use_graph as u8, active_mtp, has_vision as u8,
        max_seq, kv_tokens, max_sessions
    );

    let mut engine = NemoChonkEngine::new_multi(cfg, weights, vision_weights, max_seq, kv_tokens, chunk, max_sessions)?;
    engine.use_cuda_graph = use_graph;
    if let Some(ref df_dir) = dflash_dir {
        engine.attach_dflash(df_dir, dflash_block_size)?;
    }
    eprintln!(
        "[nemochonk] loaded weights + paged KV ({} pages / {} tokens) in {:.2}s",
        engine.kv_pool.num_pages,
        engine.kv_pool.total_tokens,
        t0.elapsed().as_secs_f64()
    );

    // ---- Benchmark prefill mode ----
    if bench_prefill > 0 {
        let prompt: Vec<u32> = (0..bench_prefill).map(|i| ((i * 7 + 13) % 50000 + 1000) as u32).collect();
        engine.reset()?;
        let t_pf = Instant::now();
        let (tok, logit) = engine.prefill_tokens(&prompt, None)?;
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[nemochonk] bench_prefill len={} chunk={} -> {:.1} ms ({:.1} tok/s) first=({tok}, {logit:.4})",
            bench_prefill, chunk, pf_ms, bench_prefill as f64 / (pf_ms / 1000.0)
        );
        return Ok(());
    }

    // ---- Smoke test mode ----
    if let Some(toks_s) = arg(args, "--smoke-tokens") {
        let prompt: Vec<u32> = toks_s
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse::<u32>())
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| format!("--smoke-tokens: {e}"))?;
        let steps = num("--smoke-steps", 16)?;

        let t_pf = Instant::now();
        let (first_tok, first_logit) = if active_mtp > 0 && !profile {
            engine.prefill_for_mtp(&prompt)?
        } else {
            engine.prefill_tokens(&prompt, None)?
        };
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let (gen, dec_ms, mtp_stats) = if engine.has_dflash() && !profile {
            let b = engine.dflash_block_size();
            let (g, st, ms) = run_dflash_decode(&mut engine, first_tok, first_logit, steps, b)?;
            (g, ms, Some(st))
        } else if active_mtp > 0 && !profile {
            let (g, st, ms) = run_mtp_decode(&mut engine, first_tok, first_logit, steps, active_mtp)?;
            (g, ms, Some(st))
        } else {
            let mut gen = Vec::with_capacity(steps);
            gen.push((first_tok, first_logit));
            let mut cur = first_tok as u32;
            let mut prof = if profile { Some(ProfileStats::default()) } else { None };
            let t_dec = Instant::now();
            for _ in 1..steps {
                let (nt, nl) = engine.decode_step(cur, prof.as_mut())?;
                gen.push((nt, nl));
                cur = nt as u32;
            }
            let ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if let Some(ref p) = prof {
                eprintln!("[profile] steps={} {:#?}", steps.saturating_sub(1), p);
            }
            (gen, ms, None)
        };

        let gen_ids: Vec<String> = gen.iter().map(|(t, _)| t.to_string()).collect();
        let dec_toks = gen.len().saturating_sub(1);
        let dec_tps = if dec_ms > 0.0 && dec_toks > 0 { dec_toks as f64 / (dec_ms / 1000.0) } else { 0.0 };
        eprintln!(
            "[nemochonk] prefill {} tok in {:.1} ms ({:.1} tok/s); decode {} tok in {:.1} ms ({:.2} tok/s)",
            prompt.len(), pf_ms, prompt.len() as f64 / (pf_ms / 1000.0), dec_toks, dec_ms, dec_tps
        );
        if let Some(st) = mtp_stats {
            let label = if engine.has_dflash() {
                format!("DFlash2(B={})", engine.dflash_block_size())
            } else {
                format!("MTP(k={active_mtp})")
            };
            eprintln!(
                "[nemochonk] {label}: rounds={}, proposed={}, accepted={} ({:.1}%), avg_tok/round={:.2}",
                st.rounds, st.proposed, st.accepted,
                if st.proposed > 0 { 100.0 * st.accepted as f64 / st.proposed as f64 } else { 0.0 },
                if st.rounds > 0 { st.emitted as f64 / st.rounds as f64 } else { 0.0 },
            );
        }
        if let Some(st) = engine.dflash_take_stats() {
            if st.rounds > 0 {
                eprintln!("[dflash2-stats] cli {}", st.report());
            }
        }
        println!("TOKENS: {}", gen_ids.join(","));
        println!("FIRST_LOGIT: {:.4}", first_logit);
        return Ok(());
    }

    // ---- Production OpenAI HTTP/1.1 Server Mode ----
    let tokenizer = Arc::new(TekkenTokenizer::load(&model_dir)?);
    let host = arg(args, "--host").unwrap_or_else(|| "0.0.0.0".into());
    let port = arg(args, "--port").unwrap_or_else(|| "8083".into());
    let model_name = arg(args, "--served-model-name").unwrap_or_else(|| "nemochonk-95b".into());
    let mut api_keys: Vec<String> = Vec::new();
    if let Some(k) = arg(args, "--api-key") {
        if !k.is_empty() { api_keys.push(k); }
    }
    if let Ok(env_k) = std::env::var("TIDELM_API_KEY") {
        for k in env_k.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            api_keys.push(k.to_string());
        }
    }

    let health = Arc::new(HealthMetrics::new(
        engine.kv_pool.total_tokens,
        engine.max_sessions(),
        engine.has_vision(),
        active_mtp,
        engine.dflash_block_size(),
    ));
    let (tx, rx) = mpsc::channel::<NcCmd>();
    let tok_for_sched = Arc::clone(&tokenizer);
    let health_for_sched = Arc::clone(&health);
    std::thread::Builder::new()
        .name("nemochonk-sched".into())
        .spawn(move || run_scheduler(engine, tok_for_sched, rx, active_mtp, health_for_sched))?;

    let ctx = Arc::new(NcServerCtx {
        model_name: model_name.clone(),
        tokenizer,
        tx,
        next_id: AtomicU64::new(1),
        max_seq,
        default_max_tokens,
        vision_enabled: has_vision,
        vision_max_edge,
        patch_size,
        merge_size,
        api_keys,
        health,
    });

    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)?;
    eprintln!(
        "[nemochonk] serving OpenAI HTTP on http://{bind_addr} (model={model_name}, max_seq={max_seq}, kv_tokens={kv_tokens}, max_sessions={max_sessions}, vision={has_vision}, mtp={active_mtp})"
    );

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let c = Arc::clone(&ctx);
                std::thread::spawn(move || handle_connection(stream, c));
            }
            Err(e) => eprintln!("[nemochonk] accept error: {e}"),
        }
    }
    Ok(())
}
