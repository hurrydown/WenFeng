//! `wenfeng-serve`: Zero-Dependency Production HTTP/1.1 + SSE Inference Server
//! Supporting OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/v1/responses`),
//! Anthropic (`/v1/messages`), `/health`, and Prometheus `/metrics` with built-in `ThinkingGuard`,
//! 0-ULP GPU Prefix KV Caching, Fair Condvar FIFO Queue, and instant TCP-abort KV slot reclamation.

pub mod context_intel;
pub mod gpu_worker;
pub mod grammar;
pub mod img_decode;
pub mod json;
pub mod scheduler;
pub mod swarm_ctrl;
pub mod tokenizer;
pub mod tool_stream;
pub mod vision;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wenfeng_guard::{TOKEN_EOS, TOKEN_THINK_END};
use wenfeng_model::plugins::{load_glp_safetensors, load_peft_lora_dir_with_clamp};
use wenfeng_model::resident::PREFIX_BLOCK_TOKENS;
use wenfeng_model::resident_engine::{
    default_state_snapshot_dir, validate_snapshot_name, ResidentClusterEngine, SlotSampleCfg,
};
use gpu_worker::{spawn_gpu_coordinator, GlpShieldVocab, GpuCommand, GpuJob, GpuTokenEvent};
use grammar::{JsonGrammarFsm, JsonVocabTable};
use json::{json_escape, parse_json, JsonObj, JsonVal};
use scheduler::{
    probe_gpu_telemetry_once, AcquireError, BatchScheduler, GpuTelemetry, PluginBinding, PluginRegistry,
    SamplingParams, ServerConfig, SlotLease, StatePinError, MAX_MODEL_CONTEXT,
};
use context_intel::{distill_context_fail_closed, strip_ambient_noise, DEFAULT_NOISE_TAU_BPB};
use swarm_ctrl::{
    build_confidence_audit, ct_eq_bytes, hmac_sha256_hex, redact_secrets, sha256_hex,
    vision_box_2d_schema, ConfidenceAuditSummary, EventBus, PluginRoutingMeta, ProfilePreset,
    RequestPriority,
};
use tokenizer::{BpeTokenizer, ChatMessage, Utf8StreamDecoder, IMG_SENTINEL};
use tool_stream::{strip_leading_dsml_closing_wrappers, StreamToolParser};
use vision::{prepare_image, ImageSource, PreparedImage, VisionConfig};

const DEFAULT_HTTP_BODY_MIB: usize = 256; // 256 MiB default (covers 1M+ prompts & 67-image multimodal payloads cleanly)
const MAX_HTTP_LINE_BYTES: usize = 8192;
const MAX_HTTP_HEADERS: usize = 128;
const MAX_HTTP_HEADER_BYTES: usize = 65536;
const HTTP_HEADER_TIMEOUT_SECS: u64 = 15;
const HTTP_BODY_TIMEOUT_SECS: u64 = 120;
const KEEP_ALIVE_MAX_REQS: usize = 128;
const KEEP_ALIVE_IDLE_SECS: u64 = 15;

fn http_max_body_bytes() -> usize {
    static LIM: OnceLock<usize> = OnceLock::new();
    *LIM.get_or_init(|| {
        let mib = std::env::var("WENFENG_MAX_HTTP_BODY_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(16, 1024))
            .unwrap_or(DEFAULT_HTTP_BODY_MIB);
        mib * 1024 * 1024
    })
}

/// Non-blocking TCP peer liveness probe used during non-streaming generation so disconnected
/// clients cancel GPU work promptly instead of burning full prefill + decode compute.
fn peer_socket_alive(stream: &TcpStream) -> bool {
    let _ = stream.set_nonblocking(true);
    let mut probe = [0u8; 1];
    let alive = match stream.peek(&mut probe) {
        Ok(0) => false, // peer closed (TCP FIN)
        Ok(_) => true,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock || e.kind() == std::io::ErrorKind::Interrupted => true,
        Err(_) => false, // RST / EPIPE / ECONNRESET
    };
    let _ = stream.set_nonblocking(false);
    alive
}

static NEXT_REQ_SEQ: AtomicU64 = AtomicU64::new(1);
static ACTIVE_HTTP_CONNS: AtomicUsize = AtomicUsize::new(0);
static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_shutdown_signal(_sig: i32) {
    SHUTDOWN_REQUESTED.store(true, Ordering::Relaxed);
}

#[cfg(unix)]
fn install_shutdown_signal_handlers() {
    extern "C" {
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    unsafe {
        let _ = signal(SIGINT, handle_shutdown_signal);
        let _ = signal(SIGTERM, handle_shutdown_signal);
    }
}

#[cfg(not(unix))]
fn install_shutdown_signal_handlers() {}

thread_local! {
    static CONN_KEEP_ALIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CONN_IS_HEAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_GEN_LOOP_DETECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn next_unique_id(prefix: &str) -> String {
    let seq = NEXT_REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{seq:06x}", unix_ts())
}

struct ActiveConnGuard;
impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        ACTIVE_HTTP_CONNS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Mixes optional request-level `cache_salt` or `prompt_cache_key` into `plugin.kv_salt`
/// so distinct salts isolate both Radix prefix cache lookups and short-prompt cache hits
/// with zero cross-contamination.
fn apply_request_cache_salt(val: &JsonVal, plugin: &mut PluginBinding) {
    let salt_str = val
        .get("cache_salt")
        .and_then(|v| v.as_str())
        .or_else(|| val.get("prompt_cache_key").and_then(|v| v.as_str()));
    if let Some(s) = salt_str {
        if !s.is_empty() {
            let mut h: u64 = 0xcbf29ce484222325 ^ plugin.kv_salt.wrapping_mul(0x9e3779b97f4a7c15);
            for &b in s.as_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51afd7ed558ccd);
            h ^= h >> 33;
            plugin.kv_salt = if h == 0 { 0x5A17_5A17_u64 } else { h };
        }
    }
}

fn extract_routing_query_text(val: &JsonVal) -> String {
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr.iter().rev() {
            if m.get("role").and_then(|v| v.as_str()) == Some("user") {
                let s = extract_content_text(m.get("content"));
                if !s.trim().is_empty() {
                    return s;
                }
            }
        }
    }
    if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        return p.to_string();
    }
    if let Some(inp) = val.get("input") {
        let s = extract_content_text(Some(inp));
        if !s.trim().is_empty() {
            return s;
        }
    }
    String::new()
}

fn is_auto_route_model(req_m: &str, configured: &str) -> bool {
    let r = req_m.trim();
    r.eq_ignore_ascii_case("auto")
        || r.eq_ignore_ascii_case(&format!("{configured}:auto"))
        || r.to_ascii_lowercase().ends_with(":auto")
}

fn resolve_model_openai(
    stream: &mut TcpStream,
    state: &AppState,
    val: &JsonVal,
) -> Result<(String, PluginBinding), std::io::Result<()>> {
    let req_m = val.get("model").and_then(|v| v.as_str()).unwrap_or("");
    if is_auto_route_model(req_m, &state.sched.cfg.model_name) {
        let query = extract_routing_query_text(val);
        let reg = state.plugins.lock().unwrap();
        let (model, mut plugin, _) = reg.route_auto_model(&query, &state.sched.cfg.model_name, 0.24);
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let reg = state.plugins.lock().unwrap();
    if let Some((model, mut plugin)) = reg.resolve_model(req_m, &state.sched.cfg.model_name) {
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let avail = reg.active_model_ids(&state.sched.cfg.model_name).join("', '");
    drop(reg);
    let err = format!(
        "{{\"error\":{{\"message\":\"The model '{}' does not exist (available: '{}').\",\"type\":\"invalid_request_error\",\"param\":\"model\",\"code\":\"model_not_found\"}}}}",
        json_escape(req_m),
        json_escape(&avail)
    );
    Err(send_http(stream, "404 Not Found", "application/json", &err))
}

fn resolve_model_anthropic(
    stream: &mut TcpStream,
    state: &AppState,
    val: &JsonVal,
) -> Result<(String, PluginBinding), std::io::Result<()>> {
    let req_m = val.get("model").and_then(|v| v.as_str()).unwrap_or("");
    if is_auto_route_model(req_m, &state.sched.cfg.model_name) {
        let query = extract_routing_query_text(val);
        let reg = state.plugins.lock().unwrap();
        let (model, mut plugin, _) = reg.route_auto_model(&query, &state.sched.cfg.model_name, 0.24);
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let reg = state.plugins.lock().unwrap();
    if let Some((model, mut plugin)) = reg.resolve_model(req_m, &state.sched.cfg.model_name) {
        drop(reg);
        apply_request_cache_salt(val, &mut plugin);
        return Ok((model, plugin));
    }
    let avail = reg.active_model_ids(&state.sched.cfg.model_name).join("', '");
    drop(reg);
    let err = format!(
        "{{\"type\":\"error\",\"error\":{{\"type\":\"not_found_error\",\"message\":\"model: '{}' not found (available: '{}')\"}}}}",
        json_escape(req_m),
        json_escape(&avail)
    );
    Err(send_http(stream, "404 Not Found", "application/json", &err))
}

/// Bounded LRU history store for stateful `/v1/responses` (`previous_response_id`, `GET`, `DELETE`).
struct StoredResponseEntry {
    id: String,
    response_json: String,
    messages: Vec<ChatMessage>,
    byte_size: usize,
    last_used: u64,
}

struct ResponseHistoryStore {
    entries: HashMap<String, StoredResponseEntry>,
    total_bytes: usize,
    tick: u64,
    max_entries: usize,
    max_bytes: usize,
}

impl ResponseHistoryStore {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            total_bytes: 0,
            tick: 0,
            max_entries: 256,
            max_bytes: 32 * 1024 * 1024,
        }
    }

    fn get_messages(&mut self, id: &str) -> Option<Vec<ChatMessage>> {
        if let Some(e) = self.entries.get_mut(id) {
            self.tick = self.tick.wrapping_add(1);
            e.last_used = self.tick;
            return Some(e.messages.clone());
        }
        None
    }

    fn get_json(&mut self, id: &str) -> Option<String> {
        if let Some(e) = self.entries.get_mut(id) {
            self.tick = self.tick.wrapping_add(1);
            e.last_used = self.tick;
            return Some(e.response_json.clone());
        }
        None
    }

    fn insert(&mut self, id: String, response_json: String, messages: Vec<ChatMessage>) {
        let msg_bytes: usize = messages
            .iter()
            .map(|m| {
                let img_b: usize = m.images.iter().map(|im| im.patches_bf16.len().saturating_mul(2)).sum();
                m.content.len().saturating_add(m.role.len()).saturating_add(img_b).saturating_add(64)
            })
            .sum();
        let sz = response_json.len().saturating_add(msg_bytes).saturating_add(id.len());
        if sz > self.max_bytes / 2 {
            return;
        }
        if let Some(old) = self.entries.remove(&id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
        }
        while (self.entries.len() >= self.max_entries || self.total_bytes.saturating_add(sz) > self.max_bytes)
            && !self.entries.is_empty()
        {
            if let Some(vk) = self.entries.iter().min_by_key(|(_, e)| e.last_used).map(|(k, _)| k.clone()) {
                if let Some(old) = self.entries.remove(&vk) {
                    self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
                }
            } else {
                break;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.total_bytes = self.total_bytes.saturating_add(sz);
        self.entries.insert(
            id.clone(),
            StoredResponseEntry {
                id,
                response_json,
                messages,
                byte_size: sz,
                last_used: self.tick,
            },
        );
    }

    fn delete(&mut self, id: &str) -> bool {
        if let Some(old) = self.entries.remove(id) {
            self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
            let _ = old.id;
            true
        } else {
            false
        }
    }
}

struct AppState {
    sched: BatchScheduler,
    tok: BpeTokenizer,
    gpu_tx: Option<Sender<GpuCommand>>,
    has_vision: bool,
    gpu_telemetry: Arc<std::sync::Mutex<GpuTelemetry>>,
    plugins: Arc<std::sync::Mutex<PluginRegistry>>,
    plugin_op_lock: Arc<std::sync::Mutex<()>>,
    response_store: Arc<std::sync::Mutex<ResponseHistoryStore>>,
    events: Arc<EventBus>,
}

fn cors_headers() -> String {
    match std::env::var("WENFENG_CORS_ORIGIN") {
        Ok(origin) if !origin.trim().is_empty() => format!(
            "Access-Control-Allow-Origin: {}\r\nAccess-Control-Allow-Methods: GET, HEAD, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta, openai-beta, x-stainless-lang, x-stainless-package-version, x-stainless-os, x-stainless-arch, x-stainless-runtime, x-stainless-runtime-version\r\n",
            origin.trim().replace(['\r', '\n'], "")
        ),
        _ => String::new(),
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_request_auth(path: &str, method: &str, presented: Option<&str>) -> bool {
    if method == "OPTIONS" || path == "/health" {
        return true;
    }
    let is_admin = path.starts_with("/v1/plugins")
        || path.starts_with("/v1/state")
        || path.starts_with("/v1/cache");
    let required = if is_admin {
        std::env::var("WENFENG_ADMIN_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| std::env::var("WENFENG_API_KEY").ok().filter(|s| !s.trim().is_empty()))
    } else {
        std::env::var("WENFENG_API_KEY").ok().filter(|s| !s.trim().is_empty())
    };
    let Some(expected) = required else {
        return true;
    };
    let Some(tok) = presented else {
        return false;
    };
    constant_time_eq(tok.trim().as_bytes(), expected.trim().as_bytes())
}

fn validate_plugin_path_allowed(raw_path: &str) -> Result<String, String> {
    if raw_path.trim().is_empty() || raw_path.contains('\0') {
        return Err("invalid plugin path".into());
    }
    if let Ok(root) = std::env::var("WENFENG_PLUGIN_ROOT") {
        let root_trim = root.trim();
        if !root_trim.is_empty() {
            let root_canon = std::fs::canonicalize(root_trim)
                .map_err(|_| "configured WENFENG_PLUGIN_ROOT is not accessible".to_string())?;
            let path_canon = std::fs::canonicalize(raw_path)
                .map_err(|_| "plugin path not found or not accessible".to_string())?;
            if !path_canon.starts_with(&root_canon) {
                return Err("plugin path is outside WENFENG_PLUGIN_ROOT".into());
            }
            return Ok(path_canon.to_string_lossy().into_owned());
        }
    }
    Ok(raw_path.to_string())
}

fn default_chat_thinking() -> bool {
    // OpenAI /v1/chat/completions defaults to non-thinking (`false`) for instant TTFT and clean
    // compatibility with standard benchmarks & agents; clients opt-in via `enable_thinking: true`,
    // `thinking: true|{"type":"enabled"}`, `chat_template_kwargs.thinking: true`, or `reasoning_effort`,
    // or operators can set `WENFENG_DEFAULT_THINKING=1` for global default-on thinking.
    std::env::var("WENFENG_DEFAULT_THINKING").as_deref() == Ok("1")
}

/// Ensures GPU coordinator immediately cancels and frees `SlotLease` on ANY HTTP error or TCP abort!
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn unix_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn send_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) -> std::io::Result<()> {
    if status.starts_with('5') {
        CONN_KEEP_ALIVE.with(|c| c.set(false));
    }
    let ka = CONN_KEEP_ALIVE.with(|c| c.get());
    let conn_hdr = if ka {
        format!("Connection: keep-alive\r\nKeep-Alive: timeout={KEEP_ALIVE_IDLE_SECS}, max={KEEP_ALIVE_MAX_REQS}")
    } else {
        "Connection: close".to_string()
    };
    let cors = cors_headers();
    let is_head = CONN_IS_HEAD.with(|c| c.get());
    let resp = if status.starts_with("204") {
        // RFC 9110 §8.6 / §15.3.5: 204 No Content must not include Content-Length or message body.
        format!("HTTP/1.1 {status}\r\n{conn_hdr}\r\n{cors}\r\n")
    } else if is_head {
        // RFC 9110 §9.3.2: HEAD responses MUST omit the message body on all statuses (including 401/404).
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{conn_hdr}\r\n{cors}\r\n",
            body.len()
        )
    } else {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{conn_hdr}\r\n{cors}\r\n{body}",
            body.len()
        )
    };
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_http_head_only(stream: &mut TcpStream, status: &str, content_type: &str) -> std::io::Result<()> {
    let ka = CONN_KEEP_ALIVE.with(|c| c.get());
    let conn_hdr = if ka {
        format!("Connection: keep-alive\r\nKeep-Alive: timeout={KEEP_ALIVE_IDLE_SECS}, max={KEEP_ALIVE_MAX_REQS}")
    } else {
        "Connection: close".to_string()
    };
    let cors = cors_headers();
    let resp = format!("HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\n{conn_hdr}\r\n{cors}\r\n");
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn start_sse(stream: &mut TcpStream) -> std::io::Result<()> {
    CONN_KEEP_ALIVE.with(|c| c.set(false));
    let cors = cors_headers();
    let hdr = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{cors}\r\n"
    );
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, payload: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(payload.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_sse_keepalive(stream: &mut TcpStream) -> std::io::Result<()> {
    stream.write_all(b": keepalive\n\n")?;
    stream.flush()
}

/// Rolling stop-sequence filter for both SSE streaming (zero leaked stop prefixes) and non-streaming.
/// Deterministic & chunk-boundary invariant: earliest match position wins, ties broken by shortest stop.
struct StopFilter {
    stops: Vec<String>,
    max_len: usize,
    buf: String,
    stopped: bool,
    matched: Option<String>,
}

impl StopFilter {
    fn new(stops: &[String]) -> Self {
        let max_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            stops: stops.to_vec(),
            max_len,
            buf: String::new(),
            stopped: false,
            matched: None,
        }
    }

    fn earliest_match(&self) -> Option<(usize, &str)> {
        let mut best: Option<(usize, &str)> = None;
        for s in &self.stops {
            if let Some(pos) = self.buf.find(s.as_str()) {
                let better = match best {
                    None => true,
                    Some((bp, bs)) => pos < bp || (pos == bp && s.len() < bs.len()),
                };
                if better {
                    best = Some((pos, s.as_str()));
                }
            }
        }
        best
    }

    fn matched_stop(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Pushes a decoded UTF-8 piece and returns `(safe_to_emit, hit_stop)`.
    fn push(&mut self, piece: &str) -> (String, bool) {
        if self.stops.is_empty() {
            return (piece.to_string(), false);
        }
        self.buf.push_str(piece);
        if let Some((pos, stop_s)) = self.earliest_match() {
            let stop_owned = stop_s.to_string();
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            self.matched = Some(stop_owned);
            return (emit, true);
        }
        let hold = self.max_len.saturating_sub(1);
        if self.buf.len() <= hold {
            return (String::new(), false);
        }
        let mut split_at = self.buf.len() - hold;
        while split_at > 0 && !self.buf.is_char_boundary(split_at) {
            split_at -= 1;
        }
        if split_at == 0 {
            return (String::new(), false);
        }
        let emit = self.buf[..split_at].to_string();
        self.buf.drain(..split_at);
        (emit, false)
    }

    fn finish(&mut self) -> String {
        if self.stopped {
            self.buf.clear();
            return String::new();
        }
        if let Some((pos, stop_s)) = self.earliest_match() {
            let stop_owned = stop_s.to_string();
            let emit = self.buf[..pos].to_string();
            self.buf.clear();
            self.stopped = true;
            self.matched = Some(stop_owned);
            return emit;
        }
        std::mem::take(&mut self.buf)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedToolOutput {
    pub(crate) calls: Vec<ParsedToolCall>,
    pub(crate) residual_content: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolChoiceMode {
    Auto,
    None,
    Required,
    Function(String),
}

fn parse_tool_choice(val: &JsonVal) -> ToolChoiceMode {
    let Some(tc) = val.get("tool_choice") else {
        return ToolChoiceMode::Auto;
    };
    if let Some(s) = tc.as_str() {
        return match s.to_ascii_lowercase().as_str() {
            "none" => ToolChoiceMode::None,
            "required" | "any" => ToolChoiceMode::Required,
            _ => ToolChoiceMode::Auto,
        };
    }
    if let Some(t) = tc.get("type").and_then(|v| v.as_str()) {
        match t.to_ascii_lowercase().as_str() {
            "none" => return ToolChoiceMode::None,
            "required" | "any" => return ToolChoiceMode::Required,
            "function" | "tool" => {
                if let Some(name) = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .or_else(|| tc.get("name").and_then(|v| v.as_str()))
                {
                    if !name.is_empty() {
                        return ToolChoiceMode::Function(name.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(name) = tc
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .or_else(|| tc.get("name").and_then(|v| v.as_str()))
    {
        if !name.is_empty() {
            return ToolChoiceMode::Function(name.to_string());
        }
    }
    ToolChoiceMode::Auto
}

fn qualified_tool_name(name: &str, ns_val: Option<&JsonVal>) -> String {
    let ns_str = ns_val.and_then(|v| {
        v.as_str()
            .or_else(|| v.get("name").and_then(|n| n.as_str()))
    });
    if name.contains("::") {
        return name.to_string();
    }
    match ns_str {
        Some(ns) if !ns.is_empty() => format!("{ns}::{name}"),
        _ => name.to_string(),
    }
}

fn extract_tool_names(tools_arr: &[JsonVal]) -> Vec<String> {
    let mut names = Vec::new();
    for item in tools_arr {
        let fn_obj = item.get("function").unwrap_or(item);
        let ns_val = item.get("namespace").or_else(|| fn_obj.get("namespace"));
        if let Some(raw_n) = fn_obj
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| item.get("name").and_then(|v| v.as_str()))
        {
            if !raw_n.is_empty() {
                let qn = qualified_tool_name(raw_n, ns_val);
                if !names.contains(&qn) {
                    names.push(qn);
                }
            }
        }
    }
    names
}

fn val_contains_image_part(v: Option<&JsonVal>) -> bool {
    let Some(val) = v else { return false; };
    if let Some(arr) = val.as_arr() {
        for part in arr {
            if let Some(t) = part.get("type").and_then(|x| x.as_str()) {
                if matches!(t, "image_url" | "input_image" | "image") {
                    return true;
                }
            }
            if part.get("image_url").is_some() {
                return true;
            }
            if val_contains_image_part(part.get("content")) {
                return true;
            }
        }
    }
    false
}

fn request_has_image_input(val: &JsonVal) -> bool {
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            if val_contains_image_part(m.get("content")) {
                return true;
            }
        }
    }
    val_contains_image_part(val.get("input"))
}

fn unescape_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn extract_xml_attr(header: &str, attr_name: &str) -> Option<String> {
    let bytes = header.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = header[pos..].find(attr_name) {
        let start = pos + rel;
        let boundary_ok = start == 0
            || bytes[start - 1].is_ascii_whitespace()
            || matches!(bytes[start - 1], b'<' | b':' | b'|');
        let after_name = start + attr_name.len();
        if boundary_ok && after_name < header.len() {
            let rest = header[after_name..].trim_start();
            if let Some(after_eq) = rest.strip_prefix('=') {
                let v = after_eq.trim_start();
                if let Some(q) = v.chars().next() {
                    if q == '"' || q == '\'' {
                        let inner = &v[q.len_utf8()..];
                        let mut out = String::new();
                        let mut escaped = false;
                        for ch in inner.chars() {
                            if escaped {
                                out.push(ch);
                                escaped = false;
                            } else if ch == '\\' {
                                escaped = true;
                            } else if ch == q {
                                return Some(unescape_xml_entities(&out));
                            } else {
                                out.push(ch);
                            }
                        }
                    } else {
                        let end = v
                            .find(|c: char| c.is_whitespace() || c == '>' || c == '/')
                            .unwrap_or(v.len());
                        if end > 0 {
                            return Some(unescape_xml_entities(&v[..end]));
                        }
                    }
                }
            }
        }
        pos = after_name;
    }
    None
}

const DSML_OPEN_PREFIXES: [&str; 5] = ["<｜DSML｜", "<|DSML|", "< | DSML |", "< ｜ DSML ｜", "<dsml:"];
const DSML_CLOSE_PREFIXES: [&str; 5] = ["</｜DSML｜", "</|DSML|", "</ | DSML |", "</ ｜ DSML ｜", "</dsml:"];

fn find_next_dsml_tag(s: &str, from: usize, close: bool) -> Option<(usize, usize)> {
    let prefixes = if close { &DSML_CLOSE_PREFIXES } else { &DSML_OPEN_PREFIXES };
    let mut best: Option<(usize, usize)> = None;
    for p in prefixes {
        if let Some(rel) = s[from..].find(p) {
            let idx = from + rel;
            if best.map(|(b, _)| idx < b).unwrap_or(true) {
                best = Some((idx, idx + p.len()));
            }
        }
    }
    best
}

fn find_matching_dsml_close(s: &str, from: usize, tag_aliases: &[&str]) -> Option<(usize, usize)> {
    let mut pos = from;
    let mut depth = 0usize;
    while pos < s.len() {
        let next_open = find_next_dsml_tag(s, pos, false);
        let next_close = find_next_dsml_tag(s, pos, true);
        let (is_close, t_start, after_pfx) = match (next_open, next_close) {
            (Some((os, oa)), Some((cs, ca))) => {
                if os < cs { (false, os, oa) } else { (true, cs, ca) }
            }
            (Some((os, oa)), None) => (false, os, oa),
            (None, Some((cs, ca))) => (true, cs, ca),
            (None, None) => break,
        };
        let Some(gt_rel) = s[after_pfx..].find('>') else { break; };
        let tag_end = after_pfx + gt_rel + 1;
        let hdr = s[after_pfx..after_pfx + gt_rel].trim();
        let word_end = hdr.find(|c: char| c.is_whitespace() || c == '/').unwrap_or(hdr.len());
        let tname = hdr[..word_end].to_ascii_lowercase();
        if tag_aliases.iter().any(|a| *a == tname) {
            if !is_close {
                if !hdr.ends_with('/') {
                    depth += 1;
                }
            } else if depth == 0 {
                return Some((t_start, tag_end));
            } else {
                depth -= 1;
            }
        }
        pos = tag_end;
    }
    None
}

fn dsml_param_value_to_json(raw_val: &str, string_attr: Option<&str>) -> String {
    match string_attr.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("true") => format!("\"{}\"", json_escape(raw_val)),
        Some("false") => {
            let t = raw_val.trim();
            if !t.is_empty() && parse_json(t).is_ok() {
                t.to_string()
            } else {
                format!("\"{}\"", json_escape(raw_val))
            }
        }
        _ => {
            let t = raw_val.trim();
            if !t.is_empty()
                && (t.starts_with('{')
                    || t.starts_with('[')
                    || t == "true"
                    || t == "false"
                    || t == "null"
                    || t.parse::<i64>().is_ok()
                    || t.parse::<f64>().is_ok())
                && parse_json(t).is_ok()
            {
                t.to_string()
            } else {
                format!("\"{}\"", json_escape(raw_val))
            }
        }
    }
}

/// Strips all hallucinated DSML / `<tool_call>` / legacy `<｜tool▁call...｜>` tool-call blocks
/// and orphan closing wrappers from model output when no tools are enabled (`!has_tools`),
/// while preserving all surrounding prose verbatim.
pub(crate) fn strip_dsml_tool_blocks(s: &str) -> String {
    if !(s.contains("DSML")
        || s.contains("<dsml:")
        || s.contains("</dsml:")
        || s.contains("<tool_call")
        || s.contains("</tool_call")
        || s.contains("tool▁call")
        || s.contains("tool_call"))
    {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut pos = 0usize;
    let mut stripped_any = false;
    while pos < s.len() {
        // Find the earliest tool-call / DSML marker (open or orphan close) from `pos`.
        let mut best: Option<(usize, u8)> = None; // (idx, kind: 0=dsml_open, 1=dsml_close, 2=xml_tc_open, 3=xml_tc_close, 4=legacy)
        if let Some((i, _)) = find_next_dsml_tag(s, pos, false) {
            best = Some((i, 0));
        }
        if let Some((i, _)) = find_next_dsml_tag(s, pos, true) {
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, 1));
            }
        }
        if let Some(rel) = s[pos..].find("<tool_call") {
            let i = pos + rel;
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, 2));
            }
        }
        if let Some(rel) = s[pos..].find("</tool_call>") {
            let i = pos + rel;
            if best.map_or(true, |(b, _)| i < b) {
                best = Some((i, 3));
            }
        }
        for pat in [
            "<｜tool▁calls▁begin｜>",
            "<|tool_calls_begin|>",
            "<｜tool▁call▁begin｜>",
            "<|tool_call_begin|>",
            "<｜tool▁calls▁end｜>",
            "<|tool_calls_end|>",
            "<｜tool▁call▁end｜>",
            "<|tool_call_end|>",
        ] {
            if let Some(rel) = s[pos..].find(pat) {
                let i = pos + rel;
                if best.map_or(true, |(b, _)| i < b) {
                    best = Some((i, 4));
                }
            }
        }
        let Some((idx, kind)) = best else {
            out.push_str(&s[pos..]);
            break;
        };
        out.push_str(&s[pos..idx]);
        stripped_any = true;
        match kind {
            0 => {
                // Open DSML tag: consume through matching closing tag (or end-of-string if truncated).
                let Some((_, after_pfx)) = find_next_dsml_tag(s, idx, false) else {
                    break;
                };
                let Some(gt_rel) = s[after_pfx..].find('>') else {
                    break;
                };
                let header_end = after_pfx + gt_rel;
                let trimmed_hdr = s[after_pfx..header_end].trim();
                let word_end = trimmed_hdr
                    .find(|c: char| c.is_whitespace() || c == '/')
                    .unwrap_or(trimmed_hdr.len());
                let tag_word = trimmed_hdr[..word_end].to_ascii_lowercase();
                let self_closing = trimmed_hdr.ends_with('/');
                let body_start = header_end + 1;
                if self_closing {
                    pos = body_start;
                } else if matches!(tag_word.as_str(), "function_calls" | "calls" | "tool_calls") {
                    pos = find_matching_dsml_close(s, body_start, &["function_calls", "calls", "tool_calls"])
                        .map(|(_, nxt)| nxt)
                        .unwrap_or(s.len());
                } else if matches!(tag_word.as_str(), "invoke" | "call" | "function") {
                    pos = find_matching_dsml_close(s, body_start, &["invoke", "call", "function"])
                        .map(|(_, nxt)| nxt)
                        .unwrap_or(s.len());
                } else if matches!(tag_word.as_str(), "parameter" | "param" | "arg") {
                    pos = find_matching_dsml_close(s, body_start, &["parameter", "param", "arg"])
                        .map(|(_, nxt)| nxt)
                        .unwrap_or(s.len());
                } else {
                    pos = body_start;
                }
            }
            1 => {
                // Orphan DSML closing tag: skip through '>'.
                let Some((_, after_pfx)) = find_next_dsml_tag(s, idx, true) else {
                    break;
                };
                if let Some(gt_rel) = s[after_pfx..].find('>') {
                    pos = after_pfx + gt_rel + 1;
                } else {
                    break;
                }
            }
            2 => {
                if let Some(rel_end) = s[idx..].find("</tool_call>") {
                    pos = idx + rel_end + "</tool_call>".len();
                } else {
                    break;
                }
            }
            3 => {
                pos = idx + "</tool_call>".len();
            }
            _ => {
                // Legacy DeepSeek tool call block/marker
                let rest = &s[idx..];
                if rest.starts_with("<｜tool▁calls▁begin｜>") || rest.starts_with("<|tool_calls_begin|>") {
                    if let Some(rel) = rest.find("<｜tool▁calls▁end｜>") {
                        pos = idx + rel + "<｜tool▁calls▁end｜>".len();
                    } else if let Some(rel) = rest.find("<|tool_calls_end|>") {
                        pos = idx + rel + "<|tool_calls_end|>".len();
                    } else {
                        break;
                    }
                } else if rest.starts_with("<｜tool▁call▁begin｜>") || rest.starts_with("<|tool_call_begin|>") {
                    if let Some(rel) = rest.find("<｜tool▁call▁end｜>") {
                        pos = idx + rel + "<｜tool▁call▁end｜>".len();
                    } else if let Some(rel) = rest.find("<|tool_call_end|>") {
                        pos = idx + rel + "<|tool_call_end|>".len();
                    } else {
                        break;
                    }
                } else if let Some(gt) = rest.find('>') {
                    pos = idx + gt + 1;
                } else {
                    break;
                }
            }
        }
    }
    if stripped_any {
        out.trim().to_string()
    } else {
        out
    }
}

fn parse_dsml_invoke_body(body: &str) -> String {
    let mut params: Vec<(String, String)> = Vec::new();
    let mut pos = 0usize;
    while let Some((_t_start, after_pfx)) = find_next_dsml_tag(body, pos, false) {
        let Some(gt_rel) = body[after_pfx..].find('>') else { break; };
        let header_end = after_pfx + gt_rel;
        let header_raw = &body[after_pfx..header_end];
        let trimmed_hdr = header_raw.trim();
        let tag_word_end = trimmed_hdr
            .find(|c: char| c.is_whitespace() || c == '/')
            .unwrap_or(trimmed_hdr.len());
        let tag_word = trimmed_hdr[..tag_word_end].to_ascii_lowercase();
        let self_closing = trimmed_hdr.ends_with('/');
        let content_start = header_end + 1;
        if matches!(tag_word.as_str(), "parameter" | "param" | "arg") {
            let pname = extract_xml_attr(trimmed_hdr, "name").unwrap_or_default();
            let string_attr = extract_xml_attr(trimmed_hdr, "string");
            if self_closing {
                if !pname.is_empty() {
                    let v = if string_attr.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("false")) {
                        "null".to_string()
                    } else {
                        "\"\"".to_string()
                    };
                    params.push((pname, v));
                }
                pos = content_start;
                continue;
            }
            let Some((val_end, next_pos)) = find_matching_dsml_close(body, content_start, &["parameter", "param", "arg"]) else {
                // Never swallow remaining parameters or truncated content into an unclosed parameter!
                break;
            };
            let raw_val = &body[content_start..val_end];
            if !pname.is_empty() {
                let json_v = dsml_param_value_to_json(raw_val, string_attr.as_deref());
                params.push((pname, json_v));
            }
            pos = next_pos;
        } else {
            pos = content_start;
        }
    }
    if !params.is_empty() {
        let mut obj = String::from("{");
        for (i, (k, v)) in params.into_iter().enumerate() {
            if i > 0 {
                obj.push(',');
            }
            obj.push('"');
            obj.push_str(&json_escape(&k));
            obj.push_str("\":");
            obj.push_str(&v);
        }
        obj.push('}');
        return obj;
    }
    // Fallback: direct JSON body inside <invoke>...</invoke>
    let trimmed = body.trim();
    let candidate = if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest.find('\n').map(|i| &rest[i + 1..]).unwrap_or(rest);
        after_lang.strip_suffix("```").unwrap_or(after_lang).trim()
    } else {
        trimmed
    };
    if candidate.starts_with('{') && parse_json(candidate).is_ok() {
        return candidate.to_string();
    }
    "{}".to_string()
}

fn parse_dsml_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    let (first_dsml, _) = find_next_dsml_tag(content, 0, false)?;
    let mut calls: Vec<ParsedToolCall> = Vec::new();
    let mut pos = first_dsml;
    let mut last_dsml_end = first_dsml;
    let mut container_inner_spans: Vec<(usize, usize)> = Vec::new();

    while let Some((_tag_start, after_pfx)) = find_next_dsml_tag(content, pos, false) {
        let Some(gt_rel) = content[after_pfx..].find('>') else { break; };
        let header_end = after_pfx + gt_rel;
        let header_raw = &content[after_pfx..header_end];
        let trimmed_hdr = header_raw.trim();
        let tag_word_end = trimmed_hdr
            .find(|c: char| c.is_whitespace() || c == '/')
            .unwrap_or(trimmed_hdr.len());
        let tag_word = trimmed_hdr[..tag_word_end].to_ascii_lowercase();
        let self_closing = trimmed_hdr.ends_with('/');
        let body_start = header_end + 1;

        if matches!(tag_word.as_str(), "invoke" | "call" | "function") {
            let fname = extract_xml_attr(trimmed_hdr, "name")
                .or_else(|| extract_xml_attr(trimmed_hdr, "function"))
                .unwrap_or_default();
            let name_allowed = !fname.is_empty()
                && (valid_tool_names.is_empty() || valid_tool_names.iter().any(|n| n == &fname));
            if self_closing {
                if name_allowed {
                    calls.push(ParsedToolCall {
                        name: fname,
                        arguments_json: "{}".to_string(),
                    });
                }
                last_dsml_end = last_dsml_end.max(body_start);
                pos = body_start;
                continue;
            }
            let Some((body_end, next_pos)) =
                find_matching_dsml_close(content, body_start, &["invoke", "call", "function"])
            else {
                // Never salvage a partially truncated invoke (e.g. {"file_path": ...} missing "content" at max_tokens)!
                last_dsml_end = content.len();
                break;
            };
            if name_allowed {
                let args_json = parse_dsml_invoke_body(&content[body_start..body_end]);
                calls.push(ParsedToolCall {
                    name: fname,
                    arguments_json: args_json,
                });
            }
            last_dsml_end = last_dsml_end.max(next_pos);
            pos = next_pos;
        } else if matches!(tag_word.as_str(), "function_calls" | "calls" | "tool_calls") {
            let (c_end, c_next) =
                find_matching_dsml_close(content, body_start, &["function_calls", "calls", "tool_calls"])
                    .unwrap_or((content.len(), content.len()));
            container_inner_spans.push((body_start, c_end));
            last_dsml_end = last_dsml_end.max(c_next);
            pos = body_start;
        } else {
            pos = body_start;
        }
    }

    // Hybrid fallback: model wrapped JSON tool_calls inside `<｜DSML｜ calls> ... </｜DSML｜ calls>`!
    if calls.is_empty() {
        for (s, e) in container_inner_spans {
            if let Some(parsed) = parse_json_tool_calls(&content[s..e], valid_tool_names) {
                calls.extend(parsed.calls);
            }
        }
    }
    if calls.is_empty() {
        return None;
    }
    let lead = content[..first_dsml].trim();
    let tail = if last_dsml_end < content.len() {
        strip_leading_dsml_closing_wrappers(&content[last_dsml_end..]).trim()
    } else {
        ""
    };
    let residual_content = match (lead.is_empty(), tail.is_empty()) {
        (true, true) => None,
        (false, true) => Some(lead.to_string()),
        (true, false) => Some(tail.to_string()),
        (false, false) => Some(format!("{lead}\n{tail}")),
    };
    Some(ParsedToolOutput {
        calls,
        residual_content,
    })
}

fn parse_legacy_deepseek_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    let call_begins = ["<｜tool▁call▁begin｜>", "<|tool_call_begin|>"];
    let call_ends = ["<｜tool▁call▁end｜>", "<|tool_call_end|>"];
    let seps = ["<｜tool▁sep｜>", "<|tool_sep|>"];
    let outer_begins = ["<｜tool▁calls▁begin｜>", "<|tool_calls_begin|>"];

    let mut first_pos: Option<usize> = None;
    for m in outer_begins.iter().chain(call_begins.iter()) {
        if let Some(p) = content.find(m) {
            first_pos = Some(first_pos.map(|b| b.min(p)).unwrap_or(p));
        }
    }
    let first_marker = first_pos?;
    let mut calls = Vec::new();
    let mut pos = first_marker;
    loop {
        let mut next_call: Option<(usize, usize)> = None;
        for b in &call_begins {
            if let Some(rel) = content[pos..].find(b) {
                let idx = pos + rel;
                if next_call.map(|(cur, _)| idx < cur).unwrap_or(true) {
                    next_call = Some((idx, idx + b.len()));
                }
            }
        }
        let Some((_, body_start)) = next_call else { break; };
        let mut end_match: Option<(usize, usize)> = None;
        for e in &call_ends {
            if let Some(rel) = content[body_start..].find(e) {
                let idx = body_start + rel;
                if end_match.map(|(cur, _)| idx < cur).unwrap_or(true) {
                    end_match = Some((idx, idx + e.len()));
                }
            }
        }
        let Some((body_end, next_pos)) = end_match else {
            // Never salvage an unclosed/truncated legacy tool call!
            break;
        };
        let blk = &content[body_start..body_end];
        let mut sep_after = None;
        for sp in &seps {
            if let Some(sp_i) = blk.find(sp) {
                sep_after = Some(&blk[sp_i + sp.len()..]);
                break;
            }
        }
        if let Some(after_sep) = sep_after {
            let nl = after_sep.find('\n').unwrap_or(after_sep.len());
            let name = after_sep[..nl].trim();
            let rest = after_sep[nl..].trim();
            let name_allowed = !name.is_empty()
                && (valid_tool_names.is_empty() || valid_tool_names.iter().any(|n| n == name));
            let args_json = if let (Some(a), Some(b)) = (rest.find('{'), rest.rfind('}')) {
                if b >= a && parse_json(&rest[a..=b]).is_ok() {
                    rest[a..=b].to_string()
                } else {
                    "{}".to_string()
                }
            } else {
                "{}".to_string()
            };
            if name_allowed {
                calls.push(ParsedToolCall {
                    name: name.to_string(),
                    arguments_json: args_json,
                });
            }
        }
        pos = next_pos;
    }
    if calls.is_empty() {
        return None;
    }
    let lead = content[..first_marker].trim();
    Some(ParsedToolOutput {
        calls,
        residual_content: if lead.is_empty() { None } else { Some(lead.to_string()) },
    })
}

fn extract_calls_from_json_val(val: &JsonVal, valid_tool_names: &[String], out: &mut Vec<ParsedToolCall>) {
    let mut push_item = |item: &JsonVal, require_known_name: bool| {
        let Some(name) = item
            .get("name")
            .and_then(|v| v.as_str())
            .or_else(|| item.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()))
        else {
            return;
        };
        if name.is_empty() {
            return;
        }
        if require_known_name
            && !valid_tool_names.is_empty()
            && !valid_tool_names.iter().any(|n| n == name)
        {
            return;
        }
        let args_val = item
            .get("arguments")
            .or_else(|| item.get("input"))
            .or_else(|| item.get("function").and_then(|f| f.get("arguments")));
        let arguments_json = match args_val {
            Some(JsonVal::Str(s)) => {
                let t = s.trim();
                if parse_json(t).is_ok() {
                    t.to_string()
                } else {
                    format!("{{\"value\":\"{}\"}}", json_escape(s))
                }
            }
            Some(other) => other.to_json_string(),
            None => "{}".to_string(),
        };
        out.push(ParsedToolCall {
            name: name.to_string(),
            arguments_json,
        });
    };

    if let Some(arr) = val.get("tool_calls").and_then(|v| v.as_arr()) {
        for item in arr {
            push_item(item, !valid_tool_names.is_empty());
        }
    } else if val.get("name").and_then(|v| v.as_str()).is_some()
        && (val.get("arguments").is_some()
            || val.get("input").is_some()
            || valid_tool_names.is_empty()
            || val
                .get("name")
                .and_then(|v| v.as_str())
                .map(|n| valid_tool_names.iter().any(|vn| vn == n))
                .unwrap_or(false))
    {
        push_item(val, !valid_tool_names.is_empty());
    }
}

/// Balanced JSON object scanner: finds every top-level `{...}` span in `text` (handles prose + multiple objects).
pub(crate) fn find_top_level_json_objects(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    let mut obj_start = 0usize;
    for (idx, ch) in text.char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => {
                if depth == 0 {
                    obj_start = idx;
                }
                depth += 1;
            }
            '}' => {
                if depth > 0 {
                    depth -= 1;
                    if depth == 0 {
                        spans.push((obj_start, idx + 1));
                    }
                }
            }
            _ => {}
        }
    }
    spans
}

fn parse_json_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    let mut calls = Vec::new();
    let mut first_span_start: Option<usize> = None;
    for (s, e) in find_top_level_json_objects(content) {
        if let Ok(val) = parse_json(&content[s..e]) {
            let before = calls.len();
            extract_calls_from_json_val(&val, valid_tool_names, &mut calls);
            if calls.len() > before && first_span_start.is_none() {
                first_span_start = Some(s);
            }
        }
    }
    if calls.is_empty() {
        return None;
    }
    let lead_raw = &content[..first_span_start.unwrap_or(0)];
    // Strip trailing markdown fence opener (` ```json ` or ` ``` `) if model wrapped JSON in code fences
    let lead = lead_raw
        .trim()
        .strip_suffix("```json")
        .or_else(|| lead_raw.trim().strip_suffix("```"))
        .unwrap_or(lead_raw.trim())
        .trim();
    Some(ParsedToolOutput {
        calls,
        residual_content: if lead.is_empty() { None } else { Some(lead.to_string()) },
    })
}

fn parse_xml_tool_call_tags(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    let first = content.find("<tool_call>")?;
    let mut pos = first;
    let mut calls = Vec::new();
    while let Some(rel) = content[pos..].find("<tool_call>") {
        let s = pos + rel + "<tool_call>".len();
        let end = content[s..].find("</tool_call>").map(|e| s + e)?;
        let inner = content[s..end].trim();
        if let Ok(val) = parse_json(inner) {
            extract_calls_from_json_val(&val, valid_tool_names, &mut calls);
        }
        pos = end + "</tool_call>".len();
    }
    if calls.is_empty() {
        return None;
    }
    let lead = content[..first].trim();
    Some(ParsedToolOutput {
        calls,
        residual_content: if lead.is_empty() { None } else { Some(lead.to_string()) },
    })
}

/// Unified multi-format tool-call parser: handles `<tool_call>`, DeepSeek native DSML (`<｜DSML｜...>`, `<dsml:...>`,
/// `<｜DSML｜ calls>`), legacy `<｜tool▁calls▁begin｜>`, and JSON `{"tool_calls":[...]}` / multi-JSON!
pub(crate) fn parse_model_tool_calls(content: &str, valid_tool_names: &[String]) -> Option<ParsedToolOutput> {
    if let Some(xml) = parse_xml_tool_call_tags(content, valid_tool_names) {
        return Some(xml);
    }
    if let Some(dsml) = parse_dsml_tool_calls(content, valid_tool_names) {
        return Some(dsml);
    }
    if let Some(leg) = parse_legacy_deepseek_tool_calls(content, valid_tool_names) {
        return Some(leg);
    }
    parse_json_tool_calls(content, valid_tool_names)
}

fn format_openai_tool_calls(calls: &[ParsedToolCall], call_prefix: &str, include_index: bool) -> String {
    let mut out = String::from("[");
    for (idx, c) in calls.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        if include_index {
            out.push_str(&format!(
                "{{\"index\":{idx},\"id\":\"{call_prefix}_{idx}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                json_escape(&c.name),
                json_escape(&c.arguments_json)
            ));
        } else {
            out.push_str(&format!(
                "{{\"id\":\"{call_prefix}_{idx}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                json_escape(&c.name),
                json_escape(&c.arguments_json)
            ));
        }
    }
    out.push(']');
    out
}

fn template_marker_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for m in ["<｜DSML｜>", "<think>", "</think>"] {
        let mut from = 0usize;
        while let Some(p) = text[from..].find(m) {
            let a = from + p;
            out.push((a, a + m.len()));
            from = a + m.len();
        }
    }
    out.sort_unstable();
    out
}

fn inject_system_note_ex_ranges(
    messages: &mut Vec<ChatMessage>,
    note: &str,
    note_ranges: &[(usize, usize)],
    has_template_specials: bool,
) {
    if let Some(sys_msg) = messages.iter_mut().find(|m| m.role == "system" || m.role == "developer") {
        // The official template always separates the system text from an injected
        // `## Tools` / `## Response Format` block with a blank line; when there is no
        // system text at all this is a leading `\n\n` after `<｜System｜>`.
        sys_msg.content.push_str("\n\n");
        let note_start = sys_msg.content.len();
        sys_msg.content.push_str(note);
        for &(a, b) in note_ranges {
            let a = (note_start + a).min(sys_msg.content.len());
            let b = (note_start + b).min(sys_msg.content.len());
            if b > a {
                sys_msg.template_special_ranges.push((a, b));
            }
        }
        if has_template_specials {
            sys_msg.has_template_specials = true;
        }
    } else {
        let mut content = String::with_capacity(note.len() + 2);
        content.push_str("\n\n");
        content.push_str(note);
        let mut msg = ChatMessage::text("system", content);
        msg.has_template_specials = has_template_specials;
        msg.template_special_ranges = note_ranges
            .iter()
            .filter_map(|&(a, b)| {
                let a = a + 2;
                let b = b + 2;
                if b > a { Some((a, b)) } else { None }
            })
            .collect();
        messages.insert(0, msg);
    }
}

fn inject_system_note_ex(messages: &mut Vec<ChatMessage>, note: &str, has_template_specials: bool) {
    let ranges = if has_template_specials { template_marker_ranges(note) } else { Vec::new() };
    inject_system_note_ex_ranges(messages, note, &ranges, has_template_specials);
}

fn inject_system_note(messages: &mut Vec<ChatMessage>, note: &str) {
    inject_system_note_ex(messages, note, false);
}

fn prepend_system_note(messages: &mut Vec<ChatMessage>, note: &str, trailing_blank_if_solo: bool) {
    if let Some(sys_msg) = messages.iter_mut().find(|m| m.role == "system" || m.role == "developer") {
        if sys_msg.content.is_empty() {
            sys_msg.content = if trailing_blank_if_solo {
                format!("{note}\n\n")
            } else {
                note.to_string()
            };
            sys_msg.template_special_ranges.clear();
        } else {
            let prefix = format!("{note}\n\n");
            let shift = prefix.len();
            sys_msg.content = format!("{prefix}{}", sys_msg.content);
            for r in &mut sys_msg.template_special_ranges {
                r.0 += shift;
                r.1 += shift;
            }
        }
    } else {
        let content = if trailing_blank_if_solo {
            format!("{note}\n\n")
        } else {
            note.to_string()
        };
        messages.insert(0, ChatMessage::text("system", content));
    }
}

/// Renders assistant `tool_calls` history in official DeepSeek-V4.1 `<｜DSML｜ calls>` format,
/// preserving exact JSON key insertion order, Python `json.dumps` spacing, and `namespace::name`.
/// Also returns the ordered list of `tool_call` IDs so following `tool` results can be sorted to match.
fn format_dsml_assistant_calls(tc_arr: &[JsonVal]) -> (String, Vec<String>) {
    let mut blocks = Vec::new();
    let mut ids = Vec::new();
    for tc in tc_arr {
        let fn_obj = tc.get("function").unwrap_or(tc);
        let id_str = tc
            .get("id")
            .and_then(|v| v.as_str())
            .or_else(|| fn_obj.get("id").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();
        ids.push(id_str);
        let Some(raw_name) = fn_obj.get("name").and_then(|v| v.as_str()) else { continue; };
        let ns_val = tc.get("namespace").or_else(|| fn_obj.get("namespace"));
        let name = qualified_tool_name(raw_name, ns_val);
        let args_parsed = match fn_obj.get("arguments") {
            Some(JsonVal::Str(s)) => {
                // Official template tolerates a JSON string that contains a JSON object
                // (double-encoded tool arguments); unwrap one extra layer.
                let first = parse_json(s).ok();
                match first {
                    Some(JsonVal::Str(inner)) => parse_json(&inner).ok().or(Some(JsonVal::Str(inner))),
                    other => other,
                }
            }
            Some(other) => Some(other.clone()),
            None => None,
        };
        let mut params = Vec::new();
        match args_parsed {
            Some(JsonVal::Obj(map)) => {
                for (k, v) in map.iter() {
                    let (is_str, rendered) = match v {
                        JsonVal::Str(s) => ("true", s.clone()),
                        other => ("false", other.to_python_json_string()),
                    };
                    params.push(format!(
                        "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{rendered}</｜DSML｜ parameter>"
                    ));
                }
            }
            Some(other) => {
                // Official fallback for non-object arguments (arrays/scalars): wrap the
                // parsed value under a single `arguments` parameter.
                let rendered = other.to_python_json_string();
                params.push(format!(
                    "<｜DSML｜ parameter name=\"arguments\" string=\"true\">{rendered}</｜DSML｜ parameter>"
                ));
            }
            None => {}
        }
        blocks.push(format!(
            "<｜DSML｜ invoke name=\"{name}\">\n{}\n</｜DSML｜ invoke>",
            params.join("\n")
        ));
    }
    if blocks.is_empty() {
        (String::new(), ids)
    } else {
        (format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", blocks.join("\n")), ids)
    }
}

/// Renders already-parsed tool calls into native `<｜DSML｜ calls>` for multi-turn state retention.
fn format_dsml_parsed_calls(calls: &[ParsedToolCall]) -> String {
    let mut blocks = Vec::with_capacity(calls.len());
    for c in calls {
        let mut params = Vec::new();
        if let Ok(parsed) = parse_json(&c.arguments_json) {
            match parsed {
                JsonVal::Obj(map) => {
                    for (k, v) in map.iter() {
                        let (is_str, rendered) = match v {
                            JsonVal::Str(s) => ("true", s.clone()),
                            other => ("false", other.to_python_json_string()),
                        };
                        params.push(format!(
                            "<｜DSML｜ parameter name=\"{k}\" string=\"{is_str}\">{rendered}</｜DSML｜ parameter>"
                        ));
                    }
                }
                other => {
                    let rendered = other.to_python_json_string();
                    params.push(format!(
                        "<｜DSML｜ parameter name=\"arguments\" string=\"true\">{rendered}</｜DSML｜ parameter>"
                    ));
                }
            }
        }
        blocks.push(format!(
            "<｜DSML｜ invoke name=\"{}\">\n{}\n</｜DSML｜ invoke>",
            c.name,
            params.join("\n")
        ));
    }
    if blocks.is_empty() {
        String::new()
    } else {
        format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", blocks.join("\n"))
    }
}

/// Merges two `<｜DSML｜ calls>...</｜DSML｜ calls>` blocks into a single container so consecutive
/// `/v1/responses` `function_call` history items preserve official single-container DSML fidelity.
fn merge_dsml_calls(existing: &str, added: &str) -> String {
    let close = "</｜DSML｜ calls>";
    let open = "<｜DSML｜ calls>";
    if let (Some(left), Some(right)) = (
        existing.trim_end().strip_suffix(close),
        added.trim_start().strip_prefix(open),
    ) {
        format!("{}\n{}\n{close}", left.trim_end(), right.trim())
    } else {
        format!("{existing}\n{added}")
    }
}

/// Computes the 128-token-aligned split position right after the leading system+tools section
/// (before the first `<｜User｜>` token) so the first cold Agent pass saves a 0-ULP SWA-128
/// snapshot at that boundary for ~95-100% prefix cache reuse across turns & concurrent peers.
#[inline]
fn compute_sys_prefix_split_pos(prompt_ids: &[i32]) -> usize {
    let Some(user_pos) = prompt_ids.iter().position(|&id| id == tokenizer::TOK_USER) else {
        return 0;
    };
    let aligned = (user_pos / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    let max_prefix = (prompt_ids.len().saturating_sub(1) / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
    if aligned >= PREFIX_BLOCK_TOKENS && aligned < max_prefix {
        aligned
    } else {
        0
    }
}

fn configure_tools_for_request(
    val: &JsonVal,
    messages: &mut Vec<ChatMessage>,
) -> (bool, Vec<String>) {
    let tc_mode = parse_tool_choice(val);
    let tools_arr = val.get("tools").and_then(|v| v.as_arr()).filter(|a| !a.is_empty());
    let Some(arr) = tools_arr else {
        if tc_mode == ToolChoiceMode::None {
            inject_system_note(
                messages,
                "Tool calling is disabled for this turn (tool_choice=\"none\"). Do NOT call any tools or output any tool_calls JSON or DSML tags; answer the user directly in plain text.",
            );
        }
        return (false, Vec::new());
    };
    let valid_names = extract_tool_names(arr);
    // Always render the exact same `## Tools` schemas in the system prompt even when
    // `tool_choice == "none"`, preserving 100% of the system+tools KV prefix cache across turns!
    // Exact Official DeepSeek-V4.1-Flash-1214 `chat_template.jinja` `## Tools` + `<｜DSML｜ calls>` schema format,
    // supporting tool/function `namespace` (string or `{name, description}` dict), Anthropic `input_schema` -> `parameters`,
    // and Python `json.dumps` formatting:
    let mut flat_schemas = Vec::with_capacity(arr.len());
    for item in arr {
        let fn_val = item.get("function").unwrap_or(item);
        let ns_val = item.get("namespace").or_else(|| fn_val.get("namespace"));
        if let Some(fn_obj) = fn_val.as_obj() {
            let has_params = fn_obj.get("parameters").is_some();
            let mut schema = JsonObj::new();
            for (k, v) in fn_obj.iter() {
                if k == "namespace" {
                    continue;
                }
                if k == "input_schema" && !has_params {
                    schema.insert("parameters".to_string(), v.clone());
                } else {
                    schema.insert(k.clone(), v.clone());
                }
            }
            if let Some(raw_name) = fn_obj.get("name").and_then(|v| v.as_str()) {
                schema.insert("name".into(), JsonVal::Str(qualified_tool_name(raw_name, ns_val)));
            }
            if let Some(ns_desc) = ns_val
                .and_then(|n| n.get("description"))
                .and_then(|d| d.as_str())
                .filter(|s| !s.is_empty())
            {
                let orig_desc = fn_obj.get("description").and_then(|d| d.as_str()).unwrap_or("");
                schema.insert("description".into(), JsonVal::Str(format!("{ns_desc}\n{orig_desc}")));
            }
            flat_schemas.push(JsonVal::Obj(schema).to_python_json_string());
        } else {
            flat_schemas.push(fn_val.to_python_json_string());
        }
    }
    let directive = match &tc_mode {
        ToolChoiceMode::Required => {
            "You MUST strictly follow the above defined tool name and parameter schemas and MUST invoke at least one of the tools above inside a <｜DSML｜ calls> block."
                .to_string()
        }
        ToolChoiceMode::Function(fname) => {
            format!(
                "You MUST strictly follow the above defined tool name and parameter schemas and MUST invoke the exact tool \"{fname}\" inside a <｜DSML｜ calls> block."
            )
        }
        _ => "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls."
            .to_string(),
    };
    let header = "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n";
    let schemas = flat_schemas.join("\n");
    let footer = format!("\n\n{directive}\n");
    let tool_sys = format!("{header}{schemas}{footer}");
    // Only the generated preamble/directive are template specials; user system text and
    // the embedded tool schemas (which may themselves mention <think>/</think>/｜DSML｜)
    // must stay literal.
    // Keep the `\n\n` separator glued to the preceding schema text so BPE can
    // merge across the boundary exactly like the official single-string encode.
    let footer_special_start = (header.len() + schemas.len() + 2).min(tool_sys.len());
    let ranges = vec![(0, header.len()), (footer_special_start, tool_sys.len())];
    inject_system_note_ex_ranges(messages, &tool_sys, &ranges, true);
    if tc_mode == ToolChoiceMode::None {
        // Keep the leading system+tools prefix 100% byte-identical for KV cache reuse; append the
        // per-turn no-tool reminder to the trailing user message (if present) and forbid tool calls.
        let note = "\n\n[Tool calling is disabled for this turn (tool_choice=\"none\"). Do NOT invoke any tools or output DSML tags; answer directly in plain text.]";
        if let Some(last_u) = messages.iter_mut().rev().find(|m| m.role == "user") {
            last_u.content.push_str(note);
        } else {
            inject_system_note(messages, note.trim());
        }
        return (false, Vec::new());
    }
    (true, valid_names)
}

struct ParsedHttpRequest {
    method: String,
    path: String,
    query: String,
    body: String,
    keep_alive: bool,
    auth_token: Option<String>,
}

enum HttpReadResult {
    Ok(ParsedHttpRequest),
    BadRequest(&'static str),
    TooLarge,
    Closed,
}

fn read_line_bounded<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Option<String>, &'static str> {
    let mut buf = Vec::new();
    loop {
        let avail = reader.fill_buf().map_err(|_| "io")?;
        if avail.is_empty() {
            if buf.is_empty() {
                return Ok(None);
            }
            return String::from_utf8(buf).map(Some).map_err(|_| "invalid utf-8 in HTTP header");
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if buf.len() + take > max_bytes {
                return Err("HTTP header line exceeds 8 KiB limit");
            }
            buf.extend_from_slice(&avail[..take]);
            reader.consume(take);
            return String::from_utf8(buf).map(Some).map_err(|_| "invalid utf-8 in HTTP header");
        }
        let len = avail.len();
        if buf.len() + len > max_bytes {
            return Err("HTTP header line exceeds 8 KiB limit");
        }
        buf.extend_from_slice(avail);
        reader.consume(len);
    }
}

fn read_chunked_body_bounded<R: BufRead, F: FnMut(Duration)>(
    reader: &mut R,
    max_body: usize,
    body_deadline: Option<Instant>,
    set_timeout: &mut F,
) -> Result<Vec<u8>, Result<&'static str, bool>> {
    let mut out = Vec::new();
    loop {
        if let Some(dl) = body_deadline {
            let now = Instant::now();
            if now >= dl {
                return Err(Err(false));
            }
            set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
        }
        let sz_line = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
            Ok(Some(l)) => l,
            Ok(None) => return Err(Err(false)),
            Err("io") => return Err(Err(false)),
            Err(msg) => return Err(Ok(msg)),
        };
        let hex = sz_line.trim().split(';').next().unwrap_or("").trim();
        if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Ok("invalid chunked transfer size"));
        }
        let chunk_len = usize::from_str_radix(hex, 16).map_err(|_| Ok("chunk size overflow"))?;
        if chunk_len == 0 {
            // Drain all optional chunk trailers until empty CRLF line (bounded).
            let mut trailer_bytes = 0usize;
            for _ in 0..MAX_HTTP_HEADERS {
                if let Some(dl) = body_deadline {
                    let now = Instant::now();
                    if now >= dl {
                        return Err(Err(false));
                    }
                    set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
                }
                let trail = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
                    Ok(Some(l)) => l,
                    Ok(None) => return Err(Err(false)),
                    Err("io") => return Err(Err(false)),
                    Err(msg) => return Err(Ok(msg)),
                };
                trailer_bytes += trail.len();
                if trailer_bytes > MAX_HTTP_HEADER_BYTES {
                    return Err(Ok("chunked trailers exceed limit"));
                }
                let trail = trail.strip_suffix('\n').unwrap_or(&trail);
                let trail = trail.strip_suffix('\r').unwrap_or(trail);
                if trail.is_empty() {
                    return Ok(out);
                }
                if trail.starts_with(' ') || trail.starts_with('\t') {
                    return Err(Ok("obs-fold / leading whitespace in chunked trailer"));
                }
                let Some(colon) = trail.find(':') else {
                    return Err(Ok("malformed chunked trailer"));
                };
                let name = &trail[..colon];
                if name.is_empty()
                    || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
                {
                    return Err(Ok("invalid chunked trailer field name"));
                }
            }
            return Err(Ok("too many chunked trailer lines"));
        }
        if out.len().saturating_add(chunk_len) > max_body {
            return Err(Err(true));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        let mut got = 0usize;
        while got < chunk_len {
            if let Some(dl) = body_deadline {
                let now = Instant::now();
                if now >= dl {
                    return Err(Err(false));
                }
                set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
            }
            match reader.read(&mut out[start + got..start + chunk_len]) {
                Ok(0) => return Err(Err(false)),
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(Err(false)),
            }
        }
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| Err(false))?;
        if crlf != [b'\r', b'\n'] {
            return Err(Ok("malformed chunked terminator"));
        }
    }
}

#[cfg(test)]
fn read_http_request<R: BufRead>(reader: &mut R) -> HttpReadResult {
    read_http_request_bounded(reader, http_max_body_bytes(), None, None, &mut |_| {}, &mut || Ok(()))
}

fn read_http_request_bounded<R, F, C>(
    reader: &mut R,
    max_body: usize,
    header_deadline: Option<Instant>,
    body_timeout: Option<Duration>,
    set_timeout: &mut F,
    on_expect_continue: &mut C,
) -> HttpReadResult
where
    R: BufRead,
    F: FnMut(Duration),
    C: FnMut() -> std::io::Result<()>,
{
    if let Some(dl) = header_deadline {
        let now = Instant::now();
        if now >= dl {
            return HttpReadResult::Closed;
        }
        set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
    }
    let req_line = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
        Ok(Some(l)) => l,
        Ok(None) => return HttpReadResult::Closed,
        Err("io") => return HttpReadResult::Closed,
        Err(msg) => return HttpReadResult::BadRequest(msg),
    };
    let mut parts = req_line.split_whitespace();
    let Some(method) = parts.next().map(str::to_string) else { return HttpReadResult::BadRequest("missing HTTP method"); };
    let Some(raw_target) = parts.next() else {
        return HttpReadResult::BadRequest("missing HTTP path");
    };
    let (path_s, query_s) = raw_target.split_once('?').unwrap_or((raw_target, ""));
    let path = path_s.to_string();
    let query = query_s.to_string();
    let version = parts.next().unwrap_or("HTTP/1.1");
    if parts.next().is_some() || (!version.eq_ignore_ascii_case("HTTP/1.1") && !version.eq_ignore_ascii_case("HTTP/1.0")) {
        return HttpReadResult::BadRequest("malformed HTTP request line");
    }
    let mut keep_alive = version.eq_ignore_ascii_case("HTTP/1.1");

    let mut content_len: Option<usize> = None;
    let mut has_te = false;
    let mut is_chunked = false;
    let mut expect_continue = false;
    let mut auth_token: Option<String> = None;
    let mut total_hdr_bytes = req_line.len();
    let mut hdr_count = 0usize;
    loop {
        if let Some(dl) = header_deadline {
            let now = Instant::now();
            if now >= dl {
                return HttpReadResult::Closed;
            }
            set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
        }
        let line = match read_line_bounded(reader, MAX_HTTP_LINE_BYTES) {
            Ok(Some(l)) => l,
            Ok(None) => return HttpReadResult::Closed,
            Err("io") => return HttpReadResult::Closed,
            Err(msg) => return HttpReadResult::BadRequest(msg),
        };
        total_hdr_bytes += line.len();
        if total_hdr_bytes > MAX_HTTP_HEADER_BYTES {
            return HttpReadResult::BadRequest("HTTP headers exceed 64 KiB limit");
        }
        // RFC 9112 §5.2: reject obs-fold / leading whitespace instead of trimming it into a
        // normal header, and reject any field-name whitespace before ':' (e.g.
        // `Content-Length : 5` / `Transfer-Encoding\t: chunked`). Such variants otherwise
        // bypass the CL+TE / duplicate-header checks below and create a desync surface.
        let line = line.strip_suffix('\n').unwrap_or(&line);
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() { break; }
        if line.starts_with(' ') || line.starts_with('\t') {
            return HttpReadResult::BadRequest("obs-fold / leading whitespace in HTTP header");
        }
        hdr_count += 1;
        if hdr_count > MAX_HTTP_HEADERS {
            return HttpReadResult::BadRequest("too many HTTP headers");
        }
        let Some(colon) = line.find(':') else {
            return HttpReadResult::BadRequest("malformed HTTP header");
        };
        let k = &line[..colon];
        if k.is_empty()
            || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
        {
            return HttpReadResult::BadRequest("invalid HTTP header field name");
        }
        let v_trim = line[colon + 1..].trim_matches(|c| c == ' ' || c == '\t');
        if k.eq_ignore_ascii_case("content-length") {
            if content_len.is_some() {
                return HttpReadResult::BadRequest("duplicate Content-Length header");
            }
            if v_trim.is_empty() || !v_trim.bytes().all(|b| b.is_ascii_digit()) {
                return HttpReadResult::BadRequest("invalid Content-Length header");
            }
            let Ok(parsed) = v_trim.parse::<usize>() else {
                return HttpReadResult::BadRequest("Content-Length overflow");
            };
            content_len = Some(parsed);
        } else if k.eq_ignore_ascii_case("transfer-encoding") {
            if has_te {
                return HttpReadResult::BadRequest("duplicate Transfer-Encoding header");
            }
            has_te = true;
            if v_trim.eq_ignore_ascii_case("chunked") {
                is_chunked = true;
            } else {
                return HttpReadResult::BadRequest("unsupported Transfer-Encoding");
            }
        } else if k.eq_ignore_ascii_case("expect") {
            if v_trim.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        } else if k.eq_ignore_ascii_case("connection") {
            let vl = v_trim.to_ascii_lowercase();
            if vl.contains("close") {
                keep_alive = false;
            } else if vl.contains("keep-alive") {
                keep_alive = true;
            }
        } else if k.eq_ignore_ascii_case("authorization") {
            if let Some(rest) = v_trim.strip_prefix("Bearer ").or_else(|| v_trim.strip_prefix("bearer ")) {
                auth_token = Some(rest.trim().to_string());
            } else {
                auth_token = Some(v_trim.to_string());
            }
        } else if k.eq_ignore_ascii_case("x-api-key") && auth_token.is_none() {
            auth_token = Some(v_trim.to_string());
        }
    }
    // RFC 9112 §6.3: strictly reject Content-Length + Transfer-Encoding coexistence (prevents CL.TE / TE.CL smuggling).
    if has_te && content_len.is_some() {
        return HttpReadResult::BadRequest("Content-Length and Transfer-Encoding cannot coexist");
    }
    if !is_chunked {
        let cl = content_len.unwrap_or(0);
        if cl > max_body {
            return HttpReadResult::TooLarge;
        }
    }
    if expect_continue && (is_chunked || content_len.unwrap_or(0) > 0) {
        if on_expect_continue().is_err() {
            return HttpReadResult::Closed;
        }
    }
    let body_deadline = body_timeout.map(|d| Instant::now() + d);
    if is_chunked {
        return match read_chunked_body_bounded(reader, max_body, body_deadline, set_timeout) {
            Ok(body) => {
                let body_str = String::from_utf8(body)
                    .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
                HttpReadResult::Ok(ParsedHttpRequest {
                    method,
                    path,
                    query,
                    body: body_str,
                    keep_alive,
                    auth_token,
                })
            }
            Err(Ok(msg)) => HttpReadResult::BadRequest(msg),
            Err(Err(true)) => HttpReadResult::TooLarge,
            Err(Err(false)) => HttpReadResult::Closed,
        };
    }
    let cl = content_len.unwrap_or(0);
    let mut body = vec![0u8; cl];
    let mut got = 0usize;
    while got < cl {
        if let Some(dl) = body_deadline {
            let now = Instant::now();
            if now >= dl {
                return HttpReadResult::Closed;
            }
            set_timeout(dl.saturating_duration_since(now).max(Duration::from_millis(1)));
        }
        match reader.read(&mut body[got..cl]) {
            Ok(0) => return HttpReadResult::Closed,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return HttpReadResult::Closed,
        }
    }
    let body_str = String::from_utf8(body)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned());
    HttpReadResult::Ok(ParsedHttpRequest {
        method,
        path,
        query,
        body: body_str,
        keep_alive,
        auth_token,
    })
}

fn resolve_thinking_flag(
    explicit_thinking: Option<bool>,
    effort_str: Option<&str>,
    default_thinking: bool,
) -> bool {
    match explicit_thinking {
        Some(b) => b,
        None => match effort_str {
            Some("none" | "off" | "disabled" | "") => false,
            Some(_) => true,
            None => default_thinking,
        },
    }
}

fn map_reasoning_effort(s: &str) -> u32 {
    match s {
        "none" | "off" | "disabled" => 0,
        "minimal" => 10,
        "low" => 25,
        "medium" => 50,
        "high" | "xhigh" => 85,
        "max" => 100,
        _ => 50,
    }
}

/// Strict request-parameter validator shared across OpenAI & Anthropic endpoints.
/// Returns `Err((param, msg))` so callers emit a standards-compliant HTTP 400 instead of silently clamping.
const DEFAULT_MAX_OUTPUT_TOKENS: u32 = 200_000;

fn max_output_tokens_limit() -> u32 {
    static LIM: OnceLock<u32> = OnceLock::new();
    *LIM.get_or_init(|| {
        std::env::var("WENFENG_MAX_OUTPUT_TOKENS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| v >= 1 && v <= MAX_MODEL_CONTEXT as u32)
            .unwrap_or(DEFAULT_MAX_OUTPUT_TOKENS)
    })
}

fn validate_sampling_request(val: &JsonVal, require_max_tokens: bool) -> Result<(), (&'static str, &'static str)> {
    validate_sampling_request_ex(val, require_max_tokens, false)
}

// Pure resolver for the `text.format` /
// `response_format` directive shared by the chat and responses handlers, so the
// schema-presence matrix is unit-testable. The two endpoints historically differ
// in schema-field precedence (chat: `json_schema.schema` first with top-level
// `schema` as fallback; responses: top-level `schema` first) — the resolver keeps
// both precedence orders, so unifying resolution affects only malformed requests
// carrying both fields; well-formed requests are byte-for-byte unchanged.
enum FormatDirective<'a> {
    /// No directive, or `type` missing/non-string/not a JSON type — callers do nothing.
    NotSet,
    /// `json_object`: strict generic JSON grammar; no schema involved.
    GenericJson(&'a JsonVal),
    /// `json_schema`: `schema` is `None` when no schema object is provided at all
    /// (the responses endpoint must reject that with 400; chat keeps its historical
    /// skip-and-degrade behavior). `schema: Some(_)` includes `null`/scalar values —
    /// those stay rejected downstream by the non-object schema check.
    JsonSchema {
        rf: &'a JsonVal,
        schema: Option<&'a JsonVal>,
    },
}

fn resolve_format_directive(val: &JsonVal, responses_endpoint: bool) -> FormatDirective<'_> {
    let rf = if responses_endpoint {
        val.get("text")
            .and_then(|t| t.get("format"))
            .or_else(|| val.get("response_format"))
    } else {
        val.get("response_format")
    };
    let Some(rf) = rf else {
        return FormatDirective::NotSet;
    };
    let Some(rft) = rf.get("type").and_then(|v| v.as_str()) else {
        return FormatDirective::NotSet;
    };
    match rft {
        "json_object" => FormatDirective::GenericJson(rf),
        "json_schema" => {
            let top = rf.get("schema");
            let inner = rf.get("json_schema").and_then(|js| js.get("schema"));
            let schema = if responses_endpoint {
                top.or(inner)
            } else {
                inner.or(top)
            };
            FormatDirective::JsonSchema { rf, schema }
        }
        _ => FormatDirective::NotSet,
    }
}

fn validate_sampling_request_ex(
    val: &JsonVal,
    require_max_tokens: bool,
    allow_zero_max_tokens: bool,
) -> Result<(), (&'static str, &'static str)> {
    if let Some(tv) = val.get("temperature") {
        if !matches!(tv, JsonVal::Null) {
            let Some(t) = tv.as_f64() else {
                return Err(("temperature", "temperature must be a number between 0.0 and 2.0"));
            };
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(("temperature", "temperature must be a finite number between 0.0 and 2.0"));
            }
        }
    }
    if let Some(pv) = val.get("top_p") {
        if !matches!(pv, JsonVal::Null) {
            let Some(p) = pv.as_f64() else {
                return Err(("top_p", "top_p must be a number in [0.0, 1.0]"));
            };
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(("top_p", "top_p must be a finite number in [0.0, 1.0]"));
            }
        }
    }
    for (pk, def_v) in [("presence_penalty", 0.0f64), ("frequency_penalty", 0.0f64), ("repetition_penalty", 1.0f64)] {
        if let Some(pv) = val.get(pk) {
            if !matches!(pv, JsonVal::Null) {
                let Some(v) = pv.as_f64() else {
                    return Err((pk, "penalty parameter must be a finite number"));
                };
                if !v.is_finite() || (v - def_v).abs() > 1e-6 {
                    return Err((pk, "non-default logit penalties are unsupported in lossless mode (pass default 0.0 / 1.0 or omit)"));
                }
            }
        }
    }
    // For Anthropic `/v1/messages` (`require_max_tokens=true`), require explicit `max_tokens` (do not allow
    // OpenAI-only aliases to bypass it). For OpenAI endpoints, pick the first non-null alias so
    // `{"max_tokens": null, "max_output_tokens": 64}` validates against the real limit.
    let mt_field = if require_max_tokens {
        val.get("max_tokens")
            .filter(|v| !matches!(v, JsonVal::Null))
            .map(|v| ("max_tokens", v))
    } else {
        ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .iter()
            .find_map(|k| val.get(*k).filter(|v| !matches!(v, JsonVal::Null)).map(|v| (*k, v)))
    };
    if let Some((pname, mv)) = mt_field {
        let Some(mf) = mv.as_f64() else {
            return Err((pname, "max_tokens must be a positive integer"));
        };
        let min_mt = if allow_zero_max_tokens { 0.0 } else { 1.0 };
        if !mf.is_finite() || mf.fract() != 0.0 || mf < min_mt || mf > (u32::MAX as f64) {
            let err_msg = if allow_zero_max_tokens {
                "max_tokens must be a non-negative integer >= 0"
            } else {
                "max_tokens must be a positive integer >= 1"
            };
            return Err((pname, err_msg));
        }
        if mf > (max_output_tokens_limit() as f64) {
            return Err((pname, "max_tokens exceeds maximum allowed output tokens"));
        }
    } else if require_max_tokens {
        return Err(("max_tokens", "max_tokens is required and must be a positive integer"));
    }
    if let Some(rf) = val.get("response_format") {
        if !matches!(rf, JsonVal::Null) {
            let Some(rft) = rf.get("type").and_then(|v| v.as_str()) else {
                return Err(("response_format", "response_format must be an object with string 'type'"));
            };
            if !matches!(rft, "text" | "json_object" | "json_schema" | "vision_box_2d") {
                return Err(("response_format", "unsupported response_format.type (expected text, json_object, json_schema, or vision_box_2d)"));
            }
            if rft == "json_schema" {
                // Fail-closed (issue #19): the schema must be present AND a JSON
                // object. `schema:null`/scalar used to pass this presence check and then
                // silently degrade to the generic JSON grammar (no 400).
                let schema_val = rf
                    .get("json_schema")
                    .and_then(|js| js.get("schema"))
                    .or_else(|| rf.get("schema"));
                match schema_val {
                    None => {
                        return Err(("response_format", "response_format type 'json_schema' requires a schema object"));
                    }
                    Some(sv) if !matches!(sv, JsonVal::Obj(_)) => {
                        return Err(("response_format", "response_format json_schema 'schema' must be a JSON object"));
                    }
                    _ => {}
                }
            }
        }
    }
    if let Some(tv) = val.get("tools") {
        if !matches!(tv, JsonVal::Null) {
            let Some(arr) = tv.as_arr() else {
                return Err(("tools", "tools must be an array"));
            };
            // Validation used to be array-only, so malformed elements
            // (scalars, or objects whose 'function'/top-level 'name' is missing,
            // empty or non-string) were interpolated verbatim into the "## Tools"
            // prompt block while silently missing from valid_tool_names. Fail
            // closed with 400 instead. Both accepted shapes stay accepted:
            // OpenAI {"type":"function","function":{...,"name":...}} and flat/
            // Anthropic-style {"name":..., ...} with a non-empty string name.
            for item in arr {
                if item.as_obj().is_none() {
                    return Err((
                        "tools",
                        "each tools element must be a JSON object",
                    ));
                }
                let fn_val = item.get("function").unwrap_or(item);
                let has_name = fn_val
                    .get("name")
                    .and_then(|v| v.as_str())
                    .is_some_and(|n| !n.is_empty());
                if !has_name {
                    return Err((
                        "tools",
                        "each tools element requires a non-empty string 'name' (inside 'function' or at top level)",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn extract_sampling(val: &JsonVal, state: &AppState, default_thinking: bool) -> (SamplingParams, Option<String>) {
    let profile_defaults = val
        .get("profile")
        .and_then(|v| v.as_str())
        .and_then(ProfilePreset::parse)
        .map(|p| p.defaults());
    let temp = val
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or_else(|| profile_defaults.map_or(0.0, |d| d.temperature));
    let top_p = val.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let top_k = val.get("top_k").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
    let seed = val.get("seed").and_then(|v| v.as_i64()).map(|v| v as u64);
    // Match the validator: skip null aliases so `{"max_tokens": null, "max_output_tokens": 64}`
    // actually uses 64 instead of silently falling back to the 4096 default.
    let max_tokens = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .find_map(|k| val.get(*k).and_then(|v| v.as_i64()))
        .unwrap_or(4096)
        .clamp(1, u32::MAX as i64) as u32;
    let effort_str = val
        .get("reasoning_effort")
        .and_then(|v| v.as_str().map(str::to_string).or_else(|| v.as_i64().map(|n| n.to_string())))
        .or_else(|| {
            val.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|v| v.as_str().map(str::to_string).or_else(|| v.as_i64().map(|n| n.to_string())))
        })
        .or_else(|| profile_defaults.map(|d| d.reasoning_effort.to_string()))
        .map(|s| s.to_ascii_lowercase());
    let explicit_thinking = val
        .get("chat_template_kwargs")
        .and_then(|k| {
            k.get("thinking")
                .or_else(|| k.get("enable_thinking"))
                .or_else(|| k.get("thinking_mode"))
        })
        .and_then(|v| {
            v.as_bool().or_else(|| {
                v.as_str().and_then(|s| match s.to_ascii_lowercase().as_str() {
                    "thinking" | "enabled" | "on" | "true" | "1" => Some(true),
                    "none" | "disabled" | "off" | "false" | "0" => Some(false),
                    _ => None,
                })
            })
        })
        .or_else(|| {
            val.get("thinking").and_then(|t| {
                t.as_bool().or_else(|| {
                    t.get("type")
                        .and_then(|s| s.as_str())
                        .map(|s| s == "enabled")
                })
            })
        })
        .or_else(|| val.get("enable_thinking").and_then(|v| v.as_bool()))
        .or_else(|| profile_defaults.map(|d| d.thinking));
    let thinking = resolve_thinking_flag(explicit_thinking, effort_str.as_deref(), default_thinking);
    let explicit_budget = val
        .get("max_thinking_tokens")
        .and_then(|v| v.as_i64())
        .or_else(|| {
            val.get("thinking")
                .and_then(|t| t.get("budget_tokens"))
                .and_then(|v| v.as_i64())
        })
        .map(|v| v.clamp(1, u32::MAX as i64) as u32)
        .or_else(|| profile_defaults.and_then(|d| d.max_thinking_tokens));
    let effort = effort_str.as_deref().map(map_reasoning_effort);
    let mut stop = Vec::new();
    for key in ["stop", "stop_sequences"] {
        if let Some(sv) = val.get(key) {
            if let Some(s) = sv.as_str() {
                if !s.is_empty() { stop.push(s.to_string()); }
            } else if let Some(arr) = sv.as_arr() {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        if !s.is_empty() { stop.push(s.to_string()); }
                    }
                }
            }
        }
    }

    let ignore_eos = val.get("ignore_eos").and_then(|v| v.as_bool()).unwrap_or(false);
    let priority = val
        .get("priority")
        .and_then(|v| v.as_str().and_then(RequestPriority::parse))
        .unwrap_or_else(|| profile_defaults.map_or(RequestPriority::Interactive, |d| d.priority));
    let confidence_audit = val
        .get("confidence_audit")
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| profile_defaults.map_or(false, |d| d.confidence_audit));
    let loop_guard = val.get("loop_guard").and_then(|v| v.as_bool()).unwrap_or(true);
    let mut sp = SamplingParams::normalized(
        temp, top_p, top_k, seed, max_tokens, thinking, effort, explicit_budget, stop, &state.sched.cfg.guard_cfg,
    );
    sp.ignore_eos = ignore_eos;
    sp.priority = priority;
    sp.confidence_audit = confidence_audit;
    sp.loop_guard = loop_guard;
    (sp, effort_str)
}

fn apply_explicit_effort_hint(effort_str: Option<&str>, thinking: bool, messages: &mut Vec<ChatMessage>) {
    if !thinking {
        return;
    }
    // Exact Official DeepSeek-V4.1-Flash-1214 native `Reasoning Effort:` header (`chat_template.jinja`)
    let budget: u32 = match effort_str {
        Some("minimal") | Some("low") => 50,
        Some("medium") | Some("high") | Some("xhigh") => 75,
        Some("max") => 100,
        Some(s) => s.parse::<u32>().ok().filter(|&n| (1..=100).contains(&n)).unwrap_or(75),
        None => 75,
    };
    prepend_system_note(
        messages,
        &format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)"),
        true,
    );
}

/// Extracts plain text from either a JSON string `"content": "..."` OR an OpenAI/Anthropic
/// multi-part array `"content": [{"type":"text","text":"..."}]`.
fn extract_content_text(v: Option<&JsonVal>) -> String {
    let Some(val) = v else { return String::new(); };
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(t) = val.get("text").and_then(|x| x.as_str()) {
        return t.to_string();
    }
    if let Some(arr) = val.as_arr() {
        let mut out = String::new();
        for part in arr {
            if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                if !out.is_empty() { out.push('\n'); }
                out.push_str(t);
            } else if let Some(s) = part.as_str() {
                if !out.is_empty() { out.push('\n'); }
                out.push_str(s);
            }
        }
        return out;
    }
    String::new()
}

fn parse_image_url_str(url: &str) -> ImageSource {
    if url.starts_with("data:") {
        ImageSource::DataUrl(url.to_string())
    } else {
        ImageSource::HttpUrl(url.to_string())
    }
}

fn extract_image_source_from_part(part: &JsonVal) -> Option<ImageSource> {
    let ptype = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if ptype == "image_url" || ptype == "input_image" || part.get("image_url").is_some() {
        if let Some(iu) = part.get("image_url") {
            if let Some(u) = iu.as_str() {
                return Some(parse_image_url_str(u));
            }
            if let Some(u) = iu.get("url").and_then(|v| v.as_str()) {
                return Some(parse_image_url_str(u));
            }
        }
        if let Some(u) = part.get("url").and_then(|v| v.as_str()) {
            return Some(parse_image_url_str(u));
        }
    }
    if ptype == "image" {
        if let Some(src) = part.get("source") {
            let stype = src.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if stype == "base64" {
                if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
                    return Some(ImageSource::Base64(data.to_string()));
                }
            } else if stype == "url" {
                if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
                    return Some(parse_image_url_str(u));
                }
            }
        }
        if let Some(u) = part.get("url").and_then(|v| v.as_str()) {
            return Some(parse_image_url_str(u));
        }
    }
    None
}

/// Rejects only spoofed internal `IMG_SENTINEL` markers; ordinary user text containing literal
/// `"[图像]"` or `"<｜deepseek_image｜>"` is tokenized strictly as literal BPE text and never produces
/// `TOK_DEEPSEEK_IMAGE` (`129_264`).
fn has_image_special_token(s: &str) -> bool {
    s.contains(IMG_SENTINEL)
}

fn extract_multimodal_content(
    v: Option<&JsonVal>,
    allow_vision: bool,
) -> Result<(String, Vec<PreparedImage>), String> {
    let Some(val) = v else {
        return Ok((String::new(), Vec::new()));
    };
    if let Some(s) = val.as_str() {
        if has_image_special_token(s) {
            return Err("Message content contains image special token '[图像]'. Images should be provided as image content blocks.".into());
        }
        return Ok((s.to_string(), Vec::new()));
    }
    let Some(arr) = val.as_arr() else {
        return Ok((String::new(), Vec::new()));
    };
    let vc = VisionConfig::default();
    let mut out = String::new();
    let mut images = Vec::new();
    for part in arr {
        if let Some(src) = extract_image_source_from_part(part) {
            if !allow_vision {
                return Err("Image/vision inputs are not supported by this deployment (vision tensors not loaded).".into());
            }
            let prep = prepare_image(&src, &vc)?;
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(IMG_SENTINEL);
            images.push(prep);
            continue;
        }
        if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
            if has_image_special_token(t) {
                return Err("Text block contains image placeholder '[图像]': images must be provided as image content blocks.".into());
            }
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(t);
        } else if let Some(s) = part.as_str() {
            if has_image_special_token(s) {
                return Err("Message content contains image special token '[图像]'. Images should be provided as image content blocks.".into());
            }
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(s);
        }
    }
    Ok((out, images))
}

fn send_http_retry(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    CONN_KEEP_ALIVE.with(|c| c.set(false));
    let cors = cors_headers();
    let resp = format!(
        "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_http_503_retry(stream: &mut TcpStream, body: &str) -> std::io::Result<()> {
    CONN_KEEP_ALIVE.with(|c| c.set(false));
    let cors = cors_headers();
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 2\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
        body.len()
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn send_acquire_error_openai(stream: &mut TcpStream, err: AcquireError) -> std::io::Result<()> {
    match err {
        AcquireError::ContextLengthExceeded { prompt_tokens, max_context } => {
            let body = format!(
                "{{\"error\":{{\"message\":\"This model's maximum context length is {max_context} tokens. However, your messages resulted in {prompt_tokens} tokens. Please reduce the length of the messages.\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"context_length_exceeded\"}}}}"
            );
            send_http(stream, "400 Bad Request", "application/json", &body)
        }
        AcquireError::Overloaded(msg) => {
            let body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\",\"param\":null,\"code\":\"rate_limit_exceeded\"}}}}",
                json_escape(msg)
            );
            send_http_retry(stream, &body)
        }
        AcquireError::MemoryUnavailable(msg) => {
            let body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\",\"param\":null,\"code\":\"insufficient_memory\"}}}}",
                json_escape(msg)
            );
            send_http_503_retry(stream, &body)
        }
    }
}

fn send_acquire_error_anthropic(stream: &mut TcpStream, err: AcquireError) -> std::io::Result<()> {
    match err {
        AcquireError::ContextLengthExceeded { prompt_tokens, max_context } => {
            let body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"prompt is too long: {prompt_tokens} tokens > {max_context} maximum\"}}}}"
            );
            send_http(stream, "400 Bad Request", "application/json", &body)
        }
        AcquireError::Overloaded(msg) => {
            let body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":\"{}\"}}}}",
                json_escape(msg)
            );
            send_http_retry(stream, &body)
        }
        AcquireError::MemoryUnavailable(msg) => {
            let body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"overloaded_error\",\"message\":\"{}\"}}}}",
                json_escape(msg)
            );
            send_http_503_retry(stream, &body)
        }
    }
}

/// Unified token stream driver: runs either live 4-node GPU coordinator (`gpu_tx = Some`)
/// or deterministic `--dry-verify` mode (`gpu_tx = None`), calling `on_tok(tok)` for each emitted token,
/// `check_alive()` every 250ms/500ms for instant client-disconnect cancellation (including during `<think>`,
/// `StreamToolParser` buffering, and long prefills!), and `on_idle()` every 5s for SSE `: keepalive`.
fn run_generation_with_idle<F, I, A>(
    state: &AppState,
    lease: SlotLease,
    prompt_ids: Vec<i32>,
    vision_images: Vec<(usize, PreparedImage)>,
    params: &SamplingParams,
    sys_prefix_split_pos: usize,
    loop_test: bool,
    on_tok: F,
    on_idle: I,
    check_alive: A,
) -> (u32, bool)
where
    F: FnMut(i32) -> bool,
    I: FnMut() -> bool,
    A: FnMut() -> bool,
{
    run_generation_with_idle_paced(
        state,
        lease,
        prompt_ids,
        vision_images,
        params,
        sys_prefix_split_pos,
        loop_test,
        true,
        on_tok,
        on_idle,
        check_alive,
    )
}

fn run_generation_with_idle_paced<F, I, A>(
    state: &AppState,
    mut lease: SlotLease,
    prompt_ids: Vec<i32>,
    vision_images: Vec<(usize, PreparedImage)>,
    params: &SamplingParams,
    sys_prefix_split_pos: usize,
    loop_test: bool,
    pace_sse: bool,
    mut on_tok: F,
    mut on_idle: I,
    mut check_alive: A,
) -> (u32, bool)
where
    F: FnMut(i32) -> bool,
    I: FnMut() -> bool,
    A: FnMut() -> bool,
{
    let mut comp_toks = 0u32;
    LAST_GEN_LOOP_DETECTED.with(|c| c.set(false));
    let slot_id_ev = lease.slot_id;
    let prompt_len_ev = prompt_ids.len();
    let cached_ev = lease.prefix_match.matched_tokens;
    let prio_ev = params.priority.as_str();
    state.events.publish(
        "slot_start",
        format!(
            "{{\"slot\":{slot_id_ev},\"prompt_tokens\":{prompt_len_ev},\"cached_tokens\":{cached_ev},\"priority\":\"{prio_ev}\"}}"
        ),
    );
    let t_gen = Instant::now();
    if let Some(ref gpu_tx) = state.gpu_tx {
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
        let (out_tx, out_rx) = mpsc::channel();
        let req_seed = params.seed.unwrap_or_else(|| {
            let ns = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x517C_C1B7_2722_0A95);
            let seq = state.sched.metrics.requests_total.load(Ordering::Relaxed);
            ns ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        });
        let plugin = lease.plugin;
        let job = GpuJob {
            lease,
            prompt_ids,
            vision_images,
            max_tokens: params.max_tokens,
            sample_cfg: SlotSampleCfg {
                temperature: params.temperature,
                top_p: params.top_p,
                top_k: params.top_k,
                seed: req_seed,
            },
            cancel,
            out_tx,
            json_fsm: if let Some(ref sc) = params.json_schema {
                Some(JsonGrammarFsm::with_schema(Arc::clone(sc), params.thinking))
            } else if params.json_strict {
                Some(JsonGrammarFsm::new(true, params.thinking))
            } else {
                None
            },
            prefill_only_state: false,
            plugin,
            has_tools: params.has_tools,
            ignore_eos: params.ignore_eos,
            sys_prefix_split_pos,
            priority: params.priority,
            loop_guard: params.loop_guard,
        };
        if gpu_tx.send(GpuCommand::Infer(job)).is_err() {
            return (0, true);
        }
        let pace_ms: u64 = std::env::var("WENFENG_SSE_PACE_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(4)
            .min(50);
        let mut pending_burst: std::collections::VecDeque<GpuTokenEvent> = std::collections::VecDeque::new();
        let mut last_alive_chk = Instant::now();
        let mut last_keepalive = Instant::now();
        loop {
            let ev = if let Some(queued) = pending_burst.pop_front() {
                if pace_sse
                    && pace_ms > 0
                    && matches!(queued, GpuTokenEvent::Token(_))
                    && state.sched.metrics.active_prefills.load(Ordering::Relaxed) > 0
                {
                    thread::sleep(Duration::from_millis(pace_ms));
                }
                Ok(queued)
            } else {
                out_rx.recv_timeout(Duration::from_millis(500))
            };
            match ev {
                Ok(GpuTokenEvent::Token(tok)) => {
                    if pace_sse
                        && pace_ms > 0
                        && pending_burst.is_empty()
                        && state.sched.metrics.active_prefills.load(Ordering::Relaxed) > 0
                    {
                        for _ in 0..5 {
                            match out_rx.try_recv() {
                                Ok(e) => {
                                    let is_end = !matches!(e, GpuTokenEvent::Token(_));
                                    pending_burst.push_back(e);
                                    if is_end {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    }
                    // Universal 250ms peer liveness check (both streaming and non-streaming!) so
                    // disconnected clients cancel GPU work immediately even during silent `<think>`
                    // or `StreamToolParser` buffering.
                    if last_alive_chk.elapsed() >= Duration::from_millis(250) {
                        last_alive_chk = Instant::now();
                        if !check_alive() {
                            return (comp_toks, true);
                        }
                    }
                    // Periodic SSE keepalive even while tokens arrive (prevents client/proxy idle
                    // timeouts during long buffered DSML write_file calls or `/v1/responses` `<think>`).
                    if last_keepalive.elapsed() >= Duration::from_secs(5) {
                        last_keepalive = Instant::now();
                        if !on_idle() {
                            return (comp_toks, true);
                        }
                    }
                    comp_toks += 1;
                    state.sched.metrics.tokens_generated.fetch_add(1, Ordering::Relaxed);
                    if !on_tok(tok) {
                        return (comp_toks, true);
                    }
                }
                Ok(GpuTokenEvent::LoopDetected) => {
                    LAST_GEN_LOOP_DETECTED.with(|c| c.set(true));
                    state.events.publish(
                        "loop_detected",
                        format!("{{\"slot\":{slot_id_ev},\"completion_tokens\":{comp_toks}}}"),
                    );
                    break;
                }
                Ok(GpuTokenEvent::Done) | Ok(GpuTokenEvent::StateReady(_)) => break,
                Ok(GpuTokenEvent::Error) => return (comp_toks, true),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    last_alive_chk = Instant::now();
                    if !check_alive() {
                        return (comp_toks, true);
                    }
                    if last_keepalive.elapsed() >= Duration::from_secs(5) {
                        last_keepalive = Instant::now();
                        if !on_idle() {
                            return (comp_toks, true);
                        }
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => return (comp_toks, true),
            }
        }
        state.events.publish(
            "slot_done",
            format!(
                "{{\"slot\":{slot_id_ev},\"completion_tokens\":{comp_toks},\"wall_ms\":{:.1},\"loop_detected\":{}}}",
                t_gen.elapsed().as_secs_f64() * 1e3,
                LAST_GEN_LOOP_DETECTED.with(|c| c.get())
            ),
        );
        (comp_toks, false)
    } else {
        for step in 0..params.max_tokens {
            if lease.reserve(prompt_ids.len() + step as usize + 1).is_err() {
                return (comp_toks, true);
            }
            let mut tok = BatchScheduler::dry_verify_step_token(step, params.thinking, loop_test);
            let trig = lease.filter_committed_token(&mut tok, &state.sched.metrics);
            if !params.ignore_eos && tok == TOKEN_EOS {
                if params.loop_guard && trig == wenfeng_guard::GuardTrigger::LoopDetected {
                    LAST_GEN_LOOP_DETECTED.with(|c| c.set(true));
                }
                break;
            }
            comp_toks += 1;
            state.sched.metrics.tokens_generated.fetch_add(1, Ordering::Relaxed);
            if !on_tok(tok) {
                return (comp_toks, true);
            }
            if loop_test {
                thread::sleep(Duration::from_millis(1));
            }
        }
        state.events.publish(
            "slot_done",
            format!(
                "{{\"slot\":{slot_id_ev},\"completion_tokens\":{comp_toks},\"wall_ms\":{:.1},\"loop_detected\":{}}}",
                t_gen.elapsed().as_secs_f64() * 1e3,
                LAST_GEN_LOOP_DETECTED.with(|c| c.get())
            ),
        );
        (comp_toks, false)
    }
}

fn run_generation<F>(
    stream: &TcpStream,
    state: &AppState,
    lease: SlotLease,
    prompt_ids: Vec<i32>,
    vision_images: Vec<(usize, PreparedImage)>,
    params: &SamplingParams,
    sys_prefix_split_pos: usize,
    loop_test: bool,
    on_tok: F,
) -> (u32, bool)
where
    F: FnMut(i32) -> bool,
{
    run_generation_with_idle_paced(
        state,
        lease,
        prompt_ids,
        vision_images,
        params,
        sys_prefix_split_pos,
        loop_test,
        false,
        on_tok,
        || peer_socket_alive(stream),
        || peer_socket_alive(stream),
    )
}

fn handle_health(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let (avail_mib, swap_mib) = BatchScheduler::host_mem_mib();
    let (active, used_p, free_p, cached_blks, p_hits, bridge_hits, p_saved, radix_leaves) = {
        let p = state.sched.kv_pool.lock().unwrap();
        (
            p.active_slots(), p.used_pages(), p.free_pages(),
            p.cached_prefix_blocks(), p.prefix_hits_total, p.swa_bridge_hits,
            p.prefix_tokens_saved, p.radix_leaf_count(),
        )
    };
    let live_gpu = state.gpu_tx.is_some();
    let m = &state.sched.metrics;
    let waiting = m.waiting_requests.load(Ordering::Relaxed);
    let wd_tripped = m.watchdog_tripped.load(Ordering::Relaxed);
    let wd_trips = m.watchdog_total_trips.load(Ordering::Relaxed);
    let total_pages = state.sched.cfg.max_kv_pages;
    let gt = state.gpu_telemetry.lock().map(|g| g.clone()).unwrap_or_default();
    let temp_json = match gt.gpu_temp_c {
        Some(t) => format!("{t:.1}"),
        None => "null".to_string(),
    };
    let clk_json = match gt.gpu_clock_mhz {
        Some(c) => format!("{c}"),
        None => "null".to_string(),
    };
    let body = format!(
        "{{\"status\":\"ok\",\"engine\":\"WenFeng\",\"live_gpu\":{},\"gpu_name\":\"{}\",\"gpu_temp_c\":{},\"gpu_clock_mhz\":{},\"vision\":{},\"mode\":\"{}\",\"max_concurrency\":{},\"active_slots\":{},\"waiting_requests\":{},\"kv_pages_used\":{},\"kv_pages_free\":{},\"kv_pool_used_pages\":{},\"kv_pool_total_pages\":{},\"prefix_cached_blocks\":{},\"prefix_hits\":{},\"swa_bridge_hits\":{},\"prefix_tokens_saved\":{},\"radix_leaves\":{},\"watchdog_tripped\":{},\"watchdog_total_trips\":{},\"mem_available_mib\":{},\"swap_used_mib\":{},\"vocab_size\":{}}}",
        live_gpu, json_escape(&gt.gpu_name), temp_json, clk_json,
        state.has_vision, state.sched.cfg.mode.label(), state.sched.cfg.max_concurrency,
        active, waiting, used_p, free_p, used_p, total_pages, cached_blks, p_hits, bridge_hits, p_saved, radix_leaves,
        wd_tripped, wd_trips, avail_mib, swap_mib, state.tok.vocab_size()
    );
    send_http(stream, "200 OK", "application/json", &body)
}

fn handle_metrics(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let (avail_mib, swap_mib) = BatchScheduler::host_mem_mib();
    let (active, used_p, free_p, cached_blks, p_hits, bridge_hits, p_saved, p_evict, radix_leaves) = {
        let p = state.sched.kv_pool.lock().unwrap();
        (
            p.active_slots(), p.used_pages(), p.free_pages(),
            p.cached_prefix_blocks(), p.prefix_hits_total, p.swa_bridge_hits,
            p.prefix_tokens_saved, p.prefix_evictions, p.radix_leaf_count(),
        )
    };
    let m = &state.sched.metrics;
    let waiting = m.waiting_requests.load(Ordering::Relaxed);
    let wd_tripped = usize::from(m.watchdog_tripped.load(Ordering::Relaxed));
    let wd_trips = m.watchdog_total_trips.load(Ordering::Relaxed);
    let total_pages = state.sched.cfg.max_kv_pages;
    let gt = state.gpu_telemetry.lock().map(|g| g.clone()).unwrap_or_default();
    let mut body = format!(
        concat!(
            "wenfeng_active_slots {}\n",
            "wenfeng_waiting_requests {}\n",
            "wenfeng_max_concurrency {}\n",
            "wenfeng_kv_pages_used {}\n",
            "wenfeng_kv_pages_free {}\n",
            "wenfeng_kv_pool_used_pages {}\n",
            "wenfeng_kv_pool_total_pages {}\n",
            "wenfeng_prefix_cached_blocks {}\n",
            "wenfeng_prefix_hits_total {}\n",
            "wenfeng_swa_bridge_hits_total {}\n",
            "wenfeng_prefix_tokens_saved {}\n",
            "wenfeng_prefix_evictions_total {}\n",
            "wenfeng_radix_leaves {}\n",
            "wenfeng_requests_total {}\n",
            "wenfeng_requests_completed {}\n",
            "wenfeng_requests_aborted {}\n",
            "wenfeng_requests_backpressured {}\n",
            "wenfeng_tokens_generated {}\n",
            "wenfeng_guard_budget_triggers {}\n",
            "wenfeng_guard_loop_triggers {}\n",
            "wenfeng_watchdog_tripped {}\n",
            "wenfeng_watchdog_total_trips {}\n",
            "wenfeng_mem_available_mib {}\n",
            "wenfeng_swap_used_mib {}\n"
        ),
        active, waiting, state.sched.cfg.max_concurrency, used_p, free_p, used_p, total_pages,
        cached_blks, p_hits, bridge_hits, p_saved, p_evict, radix_leaves,
        m.requests_total.load(Ordering::Relaxed),
        m.requests_completed.load(Ordering::Relaxed),
        m.requests_aborted.load(Ordering::Relaxed),
        m.requests_backpressured.load(Ordering::Relaxed),
        m.tokens_generated.load(Ordering::Relaxed),
        m.guard_budget_triggers.load(Ordering::Relaxed),
        m.guard_loop_triggers.load(Ordering::Relaxed),
        wd_tripped, wd_trips, avail_mib, swap_mib
    );
    if let Some(t) = gt.gpu_temp_c {
        body.push_str(&format!("wenfeng_gpu_temp_celsius {t:.1}\n"));
    }
    if let Some(c) = gt.gpu_clock_mhz {
        body.push_str(&format!("wenfeng_gpu_clock_mhz {c}\n"));
    }
    send_http(stream, "200 OK", "text/plain; version=0.0.4", &body)
}

fn handle_models(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let modalities = if state.has_vision { "[\"text\",\"image\"]" } else { "[\"text\"]" };
    let vis_flag = if state.has_vision { "true" } else { "false" };
    let ids = state.plugins.lock().unwrap().active_model_ids(&state.sched.cfg.model_name);
    let max_out = max_output_tokens_limit();
    let items: Vec<String> = ids
        .iter()
        .map(|id| {
            format!(
                "{{\"id\":\"{}\",\"object\":\"model\",\"created\":1766188800,\"owned_by\":\"WenFeng\",\"max_model_len\":{MAX_MODEL_CONTEXT},\"context_length\":{MAX_MODEL_CONTEXT},\"context_window\":{MAX_MODEL_CONTEXT},\"max_input_tokens\":{MAX_MODEL_CONTEXT},\"max_output_tokens\":{max_out},\"input_modalities\":{modalities},\"modalities\":{modalities},\"supported_thinking_params\":[\"enable_thinking\",\"thinking\",\"reasoning_effort\",\"max_thinking_tokens\",\"chat_template_kwargs.thinking\"],\"capabilities\":{{\"tools\":true,\"tool_choice\":[\"none\",\"auto\",\"required\",\"function\"],\"thinking\":true,\"reasoning\":true,\"vision\":{vis_flag},\"streaming\":true,\"json_mode\":true,\"vision_box_2d\":true,\"lora\":true,\"lora_trust_audit\":true,\"glp\":true,\"swarm_fanout\":true,\"priority_queue\":true,\"prefix_pin_ttl\":true,\"confidence_audit\":true,\"context_intel\":true,\"state_hmac_isolation\":true,\"events_sse\":true}}}}",
                json_escape(id)
            )
        })
        .collect();
    let body = format!("{{\"object\":\"list\",\"data\":[{}]}}", items.join(","));
    send_http(stream, "200 OK", "application/json", &body)
}

/// Strictly opt-in 3-Regime noise stripping (`context_guard: "strip_noise"`, OFF by default).
/// Skips any message carrying `template_special_ranges` (tool/system preambles) so byte offsets
/// recorded by `configure_tools_for_request` / `inject_system_note` are never invalidated.
fn apply_opt_in_context_guard(val: &JsonVal, messages: &mut [ChatMessage]) {
    if !matches!(
        val.get("context_guard").and_then(|v| v.as_str()),
        Some("strip_noise") | Some("regime3")
    ) {
        return;
    }
    for m in messages.iter_mut() {
        if m.images.is_empty() && m.template_special_ranges.is_empty() && m.content.len() >= 1024 {
            let rep = strip_ambient_noise(&m.content, DEFAULT_NOISE_TAU_BPB);
            if rep.removed_bytes > 0 {
                m.content = rep.cleaned_text;
            }
        }
    }
}

/// Strictly opt-in fail-closed overflow distillation (`context_overflow: "distill"`, OFF by default).
/// Iteratively tightens byte budget (up to 3 rounds, handling dense CJK/code token ratios) while
/// never touching messages that hold `template_special_ranges` or images.
fn apply_opt_in_context_overflow(
    val: &JsonVal,
    state: &AppState,
    messages: &mut [ChatMessage],
    prompt_ids: &mut Vec<i32>,
    vision_images: &mut Vec<(usize, PreparedImage)>,
    thinking: bool,
    reserved_prefix_tokens: usize,
) {
    if !vision_images.is_empty()
        || !matches!(
            val.get("context_overflow").and_then(|v| v.as_str()),
            Some("distill") | Some("fail_closed")
        )
    {
        return;
    }
    let max_body_tokens = MAX_MODEL_CONTEXT.saturating_sub(reserved_prefix_tokens);
    let mut bytes_per_tok_est = 3.0f64;
    for _round in 0..3 {
        if prompt_ids.len() <= max_body_tokens {
            break;
        }
        let eligible_bytes: usize = messages
            .iter()
            .filter(|m| m.template_special_ranges.is_empty() && m.content.len() > 2048)
            .map(|m| m.content.len())
            .sum();
        if eligible_bytes == 0 {
            break;
        }
        let target_total_bytes = ((max_body_tokens.saturating_sub(4096)) as f64 * bytes_per_tok_est) as usize;
        for m in messages.iter_mut() {
            if m.template_special_ranges.is_empty() && m.content.len() > 2048 {
                let share = ((m.content.len() as u128 * target_total_bytes as u128) / eligible_bytes as u128) as usize;
                let rep = distill_context_fail_closed(&m.content, share.max(1024), &[]);
                m.content = rep.distilled_text;
            }
        }
        let (d_ids, d_imgs) = state.tok.apply_chat_template_multimodal(messages, thinking);
        *prompt_ids = d_ids;
        *vision_images = d_imgs;
        bytes_per_tok_est *= 0.65;
    }
}

/// Concatenates resident `state_id` tokens ahead of `prompt_ids` without duplicating leading BOS (`0`).
fn prepend_state_tokens_dedup_bos(
    st_toks: &[i32],
    prompt_ids: &mut Vec<i32>,
    vision_images: &mut [(usize, PreparedImage)],
) {
    if !prompt_ids.starts_with(st_toks) {
        let drop_bos = if !st_toks.is_empty() && prompt_ids.first() == Some(&0) { 1 } else { 0 };
        let shift = st_toks.len().saturating_sub(drop_bos);
        let mut combined = Vec::with_capacity(st_toks.len() + prompt_ids.len() - drop_bos);
        combined.extend_from_slice(st_toks);
        combined.extend_from_slice(&prompt_ids[drop_bos..]);
        *prompt_ids = combined;
        for (pos, _) in vision_images.iter_mut() {
            *pos = pos.saturating_add(shift);
        }
    }
}

fn handle_chat_completions(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid json\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_json\"}}");
    };
    let (resolved_model, plugin) = match resolve_model_openai(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    if !state.has_vision && request_has_image_input(&val) {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\\\"text\\\"]).\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"unsupported_modality\"}}",
        );
    }
    let mut messages = Vec::new();
    let mut loop_test = false;
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let (content, images) = match extract_multimodal_content(m.get("content"), state.has_vision) {
                Ok(x) => x,
                Err(e) => {
                    let err_body = format!(
                        "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"invalid_image\"}}}}",
                        json_escape(&e)
                    );
                    return send_http(stream, "400 Bad Request", "application/json", &err_body);
                }
            };
            let reasoning_content = if role == "assistant" {
                m.get("reasoning_content")
                    .or_else(|| m.get("thinking"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            } else {
                None
            };
            if let Some(ref rc) = reasoning_content {
                if has_image_special_token(rc) {
                    return send_http(
                        stream,
                        "400 Bad Request",
                        "application/json",
                        "{\"error\":{\"message\":\"reasoning_content contains image special token '[图像]'\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"image_special_token\"}}",
                    );
                }
            }
            let tool_call_id = if role == "tool" {
                m.get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            } else {
                None
            };
            let mut dsml_calls = None;
            let mut tool_call_ids = Vec::new();
            // Preserve multi-turn `assistant.tool_calls` in native `<｜DSML｜ calls>` format!
            if role == "assistant" {
                if let Some(tc_val) = m.get("tool_calls") {
                    if let Some(tc_arr) = tc_val.as_arr() {
                        let (dsml, ids) = format_dsml_assistant_calls(tc_arr);
                        tool_call_ids = ids;
                        if !dsml.is_empty() {
                            dsml_calls = Some(dsml);
                        }
                    }
                }
            }
            if content.contains("__LOOP_TEST__") { loop_test = true; }
            messages.push(ChatMessage {
                role,
                content,
                images,
                reasoning_content,
                tool_call_id,
                tool_call_ids,
                dsml_calls,
                has_template_specials: false,
                template_special_ranges: Vec::new(),
            });
        }
    } else if let Some(prompt_s) = val.get("prompt").and_then(|v| v.as_str()) {
        if !prompt_s.is_empty() {
            messages.push(ChatMessage::text("user", prompt_s));
        }
    }
    if messages.is_empty() {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"messages must be a non-empty array\",\"type\":\"invalid_request_error\",\"param\":\"messages\",\"code\":\"empty_messages\"}}",
        );
    }
    // Native OpenAI `tools` + `tool_choice` (`none` / `auto` / `required` / specific function)
    let (has_tools, valid_tool_names) = configure_tools_for_request(&val, &mut messages);
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if let Err((param, msg)) = validate_sampling_request(&val, false) {
        let err_body = format!(
            "{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"param\":\"{param}\",\"code\":\"invalid_parameter\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let (mut params, effort_str) = extract_sampling(&val, state, default_chat_thinking());
    params.has_tools = has_tools;
    // Parse OpenAI `response_format` (`json_object` / `json_schema` / `vision_box_2d`) and align to official `## Response Format:` section!
    // v1.14.1 added `vision_box_2d` — handled before the shared resolver below
    // (resolve_format_directive returns NotSet for any other type, so the two
    // branches never both fire).
    // (Directive/schema resolution shared with the responses endpoint via
    // `resolve_format_directive`; chat behavior unchanged, including the historical
    // skip when a `json_schema` request carries no schema.)
    if let Some(rf) = val.get("response_format") {
        if rf.get("type").and_then(|v| v.as_str()) == Some("vision_box_2d") {
            params.json_strict = true;
            params.json_schema = vision_box_2d_schema();
            let note = "## Response Format:\n\nReturn ONLY a JSON object with fields {\"status\":\"DETECTED\"|\"NOT_DETECTED\",\"summary\":string,\"items\":[{\"label\":string,\"box_2d\":[y_min,x_min,y_max,x_max],\"confidence\":number}]}. Coordinates MUST be integers normalized to 0..1000 (top-left origin). If the target is absent, return status=\"NOT_DETECTED\" and items=[].";
            inject_system_note(&mut messages, note);
        }
    }
    match resolve_format_directive(&val, false) {
        FormatDirective::NotSet => {}
        FormatDirective::GenericJson(rf) => {
            params.json_strict = true;
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
        FormatDirective::JsonSchema { rf, schema } => {
            params.json_strict = true;
            if let Some(sv) = schema {
                // Fail-closed (issue #19): schemas the byte-level constraint
                // FSM cannot faithfully enforce are rejected with 400 instead of
                // silently degrading to the generic JSON grammar.
                match crate::grammar::JsonSchemaSpec::validate_strict(sv) {
                    Ok(compiled) => params.json_schema = Some(Arc::new(compiled)),
                    Err(reason) => {
                        let err_body = format!(
                            "{{\"error\":{{\"message\":\"Unsupported json_schema: {}. The strict constraint engine supports flat object schemas with 1-64 properties, per-property type and all-string enum; nested constraints, $ref and non-string enums are rejected rather than silently ignored.\",\"type\":\"invalid_request_error\",\"param\":\"response_format\",\"code\":\"invalid_json_schema\"}}}}",
                            json_escape(&reason)
                        );
                        return send_http(stream, "400 Bad Request", "application/json", &err_body);
                    }
                }
            }
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
    }
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    apply_opt_in_context_guard(&val, &mut messages);
    let (mut prompt_ids, mut vision_images) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    let state_toks_opt = if let Some(sid) = val.get("state_id").and_then(|v| v.as_str()) {
        if let Some(st_toks) = state.sched.get_state_tokens(sid) {
            Some(st_toks)
        } else {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"Unknown state_id '{}'\",\"type\":\"invalid_request_error\",\"param\":\"state_id\",\"code\":\"state_not_found\"}}}}",
                json_escape(sid)
            );
            return send_http(stream, "404 Not Found", "application/json", &err_body);
        }
    } else {
        None
    };
    let reserved_prefix = state_toks_opt.as_ref().map(|v| v.len()).unwrap_or(0);
    apply_opt_in_context_overflow(
        &val,
        state,
        &mut messages,
        &mut prompt_ids,
        &mut vision_images,
        params.thinking,
        reserved_prefix,
    );
    if let Some(ref st_toks) = state_toks_opt {
        prepend_state_tokens_dedup_bos(st_toks, &mut prompt_ids, &mut vision_images);
    }
    let prompt_len = prompt_ids.len();
    let sys_prefix_split_pos = compute_sys_prefix_split_pos(&prompt_ids);

    let image_spans = vision::image_span_hashes(&vision_images);
    let lease = match state.sched.acquire_slot_tagged_mm(&params, &prompt_ids, true, plugin, image_spans) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let cached_toks = lease.prefix_match.matched_tokens;
    let req_id = next_unique_id("chatcmpl-wenfeng");
    let call_prefix = next_unique_id("call_wenfeng");
    let model = json_escape(&resolved_model);

    if is_stream {
        if start_sse(stream).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut in_think = params.thinking;
        let mut reasoning_toks = 0u32;
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let io_failed = std::cell::Cell::new(false);
        let mut tool_parser = if has_tools {
            StreamToolParser::new(true, valid_tool_names.clone())
        } else {
            StreamToolParser::new_suppress()
        };
        let mut tool_calls_emitted = false;
        let mut role_sent = false;
        let stream_cell = std::cell::RefCell::new(stream);

        let emit_openai_calls = |st: &mut TcpStream, calls: &[ParsedToolCall], next_idx: &mut usize, role_sent: &mut bool| -> bool {
            if calls.is_empty() {
                return true;
            }
            let mut arr = String::from("[");
            for (k, c) in calls.iter().enumerate() {
                if k > 0 { arr.push(','); }
                let idx = *next_idx;
                *next_idx += 1;
                arr.push_str(&format!(
                    "{{\"index\":{idx},\"id\":\"{call_prefix}_{idx}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                    json_escape(&c.name),
                    json_escape(&c.arguments_json)
                ));
            }
            arr.push(']');
            let role_pfx = if !*role_sent {
                *role_sent = true;
                "\"role\":\"assistant\",\"content\":null,"
            } else {
                ""
            };
            let chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_pfx}\"tool_calls\":{arr}}},\"finish_reason\":null}}]}}",
                unix_ts()
            );
            write_sse_data(st, &chunk).is_ok()
        };

        let emit_openai_text = |st: &mut TcpStream, field: &str, text: &str, role_sent: &mut bool| -> bool {
            if text.is_empty() {
                return true;
            }
            let role_pfx = if !*role_sent {
                *role_sent = true;
                "\"role\":\"assistant\","
            } else {
                ""
            };
            let chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{{role_pfx}\"{field}\":\"{}\"}},\"finish_reason\":null}}]}}",
                unix_ts(),
                json_escape(text)
            );
            write_sse_data(st, &chunk).is_ok()
        };

        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            loop_test,
            |tok| {
                if tok == TOKEN_THINK_END && in_think {
                    let raw_tail = think_dec.finish();
                    let (t_emit, calls) = tool_parser.push_reasoning(&raw_tail);
                    let mut combined = t_emit;
                    combined.push_str(&tool_parser.flush_reasoning_boundary());
                    if !combined.is_empty() {
                        if !emit_openai_text(&mut stream_cell.borrow_mut(), "reasoning_content", &combined, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if !calls.is_empty() {
                        tool_calls_emitted = true;
                        if !emit_openai_calls(&mut stream_cell.borrow_mut(), &calls, &mut tool_parser.next_call_idx, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    in_think = false;
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes(tok);
                if in_think { reasoning_toks += 1; }
                let piece_s = if in_think { think_dec.push_bytes(&raw_b) } else { ans_dec.push_bytes(&raw_b) };
                if piece_s.is_empty() { return true; }
                if in_think {
                    let (t_emit, calls) = tool_parser.push_reasoning(&piece_s);
                    if !t_emit.is_empty() {
                        if !emit_openai_text(&mut stream_cell.borrow_mut(), "reasoning_content", &t_emit, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if !calls.is_empty() {
                        tool_calls_emitted = true;
                        if !emit_openai_calls(&mut stream_cell.borrow_mut(), &calls, &mut tool_parser.next_call_idx, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    true
                } else {
                    let (emit, stopped) = stop_flt.push(&piece_s);
                    if stopped { hit_stop = true; }
                    let (prose_now, calls_now) = tool_parser.push_content(&emit);
                    if !prose_now.is_empty() {
                        if !emit_openai_text(&mut stream_cell.borrow_mut(), "content", &prose_now, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if !calls_now.is_empty() {
                        tool_calls_emitted = true;
                        if !emit_openai_calls(&mut stream_cell.borrow_mut(), &calls_now, &mut tool_parser.next_call_idx, &mut role_sent) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    !stopped
                }
            },
            || {
                if write_sse_keepalive(&mut stream_cell.borrow_mut()).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            if aborted && !hit_stop && !io_failed.get() {
                let _ = write_sse_data(stream, "{\"error\":{\"message\":\"inference aborted (KV/resource limit)\",\"type\":\"server_error\"}}");
                let _ = write_sse_data(stream, "[DONE]");
            }
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let hit_length = !hit_stop && comp_toks >= params.max_tokens;
        if in_think {
            let raw_tail = think_dec.finish();
            let (t1, c1) = tool_parser.push_reasoning(&raw_tail);
            let (t2, c2) = tool_parser.finish_with_length(hit_length);
            let tail = format!("{t1}{t2}");
            if !tail.is_empty() {
                let _ = emit_openai_text(stream, "reasoning_content", &tail, &mut role_sent);
            }
            let mut all_c = c1;
            all_c.extend(c2);
            if !all_c.is_empty() {
                tool_calls_emitted = true;
                let _ = emit_openai_calls(stream, &all_c, &mut tool_parser.next_call_idx, &mut role_sent);
            }
        } else {
            let dec_tail = ans_dec.finish();
            if !dec_tail.is_empty() && !hit_stop {
                let (e1, st1) = stop_flt.push(&dec_tail);
                if st1 { hit_stop = true; }
                let (p1, c1) = tool_parser.push_content(&e1);
                if !p1.is_empty() {
                    let _ = emit_openai_text(stream, "content", &p1, &mut role_sent);
                }
                if !c1.is_empty() {
                    tool_calls_emitted = true;
                    let _ = emit_openai_calls(stream, &c1, &mut tool_parser.next_call_idx, &mut role_sent);
                }
            }
            let flt_tail = stop_flt.finish();
            let (p1, c1) = tool_parser.push_content(&flt_tail);
            let (p2, c2) = tool_parser.finish_with_length(hit_length);
            let rem_prose = format!("{p1}{p2}");
            if !rem_prose.is_empty() {
                let _ = emit_openai_text(stream, "content", &rem_prose, &mut role_sent);
            }
            let mut rem_calls = c1;
            rem_calls.extend(c2);
            if !rem_calls.is_empty() {
                tool_calls_emitted = true;
                let _ = emit_openai_calls(stream, &rem_calls, &mut tool_parser.next_call_idx, &mut role_sent);
            }
        }
        let loop_detected = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
        let fin_reason = if loop_detected {
            "loop_detected"
        } else if !hit_stop && comp_toks >= params.max_tokens {
            "length"
        } else if tool_calls_emitted {
            "tool_calls"
        } else {
            "stop"
        };
        let fin = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{fin_reason}\"}}]}}",
            unix_ts()
        );
        let _ = write_sse_data(stream, &fin);
        if include_usage {
            let usage_chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}}}",
                unix_ts(), prompt_len, comp_toks, reasoning_toks, prompt_len + comp_toks as usize, cached_toks, reasoning_toks
            );
            let _ = write_sse_data(stream, &usage_chunk);
        }
        let _ = write_sse_data(stream, "[DONE]");
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    } else {
        let mut in_think = params.thinking;
        let mut reasoning_toks = 0u32;
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut reasoning = String::new();
        let mut content = String::new();
        let want_audit = params.confidence_audit;
        let prompt_ids_for_audit = if want_audit { Some(prompt_ids.clone()) } else { None };
        let mut gen_tokens_for_audit: Vec<i32> = if want_audit { Vec::with_capacity(256) } else { Vec::new() };
        let (comp_toks, aborted) = run_generation(
            stream,
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            loop_test,
            |tok| {
                if want_audit {
                    gen_tokens_for_audit.push(tok);
                }
                if tok == TOKEN_THINK_END && in_think {
                    reasoning.push_str(&think_dec.finish());
                    in_think = false;
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes(tok);
                if in_think {
                    reasoning_toks += 1;
                    reasoning.push_str(&think_dec.push_bytes(&raw_b));
                    true
                } else {
                    let piece = ans_dec.push_bytes(&raw_b);
                    if piece.is_empty() { return true; }
                    let (emit, stopped) = stop_flt.push(&piece);
                    content.push_str(&emit);
                    if stopped {
                        hit_stop = true;
                        return false;
                    }
                    true
                }
            },
        );
        if aborted && !hit_stop {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"inference aborted\"}");
        }
        reasoning.push_str(&think_dec.finish());
        let rem_ans = ans_dec.finish();
        if !rem_ans.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&rem_ans);
            content.push_str(&e1);
            if st1 { hit_stop = true; }
        }
        content.push_str(&stop_flt.finish());
        let cleaned_content = strip_leading_dsml_closing_wrappers(&content).to_string();
        if cleaned_content.len() != content.len() {
            content = cleaned_content;
        }
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        if has_tools {
            // Scrub stray DSML/XML tool calls emitted inside `<think>` as well as normal answer tool calls (0 DSML leaks!)
            let mut all_calls: Vec<ParsedToolCall> = Vec::new();
            let mut final_content: Option<String> = Some(content.clone());
            if !reasoning.is_empty() {
                if let Some(rp) = parse_dsml_tool_calls(&reasoning, &valid_tool_names)
                    .or_else(|| parse_legacy_deepseek_tool_calls(&reasoning, &valid_tool_names))
                {
                    reasoning = rp.residual_content.unwrap_or_default();
                    all_calls.extend(rp.calls);
                }
            }
            if let Some(parsed) = parse_model_tool_calls(&content, &valid_tool_names) {
                final_content = parsed
                    .residual_content
                    .map(|s| strip_leading_dsml_closing_wrappers(&s).to_string());
                all_calls.extend(parsed.calls);
            }
            if !all_calls.is_empty() {
                let tc_json = format_openai_tool_calls(&all_calls, &call_prefix, false);
                let content_field = match final_content {
                    Some(ref s) if !s.trim().is_empty() => format!("\"{}\"", json_escape(s)),
                    _ => "null".to_string(),
                };
                let loop_det = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
                let tc_finish = if loop_det {
                    "loop_detected"
                } else if !hit_stop && comp_toks >= params.max_tokens {
                    "length"
                } else {
                    "tool_calls"
                };
                let resp = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_field},\"reasoning_content\":\"{}\",\"tool_calls\":{tc_json}}},\"finish_reason\":\"{tc_finish}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}}}",
                    unix_ts(), json_escape(&reasoning),
                    prompt_len, comp_toks, reasoning_toks, prompt_len + comp_toks as usize, cached_toks, reasoning_toks
                );
                return send_http(stream, "200 OK", "application/json", &resp);
            }
            // No complete valid tool calls (e.g., truncated or rejected DSML): scrub raw DSML tags!
            content = strip_dsml_tool_blocks(&content);
            reasoning = strip_dsml_tool_blocks(&reasoning);
        } else {
            // Suppress-mode zero-leak guard: strip any hallucinated DSML/<tool_call> blocks when no tools are active!
            content = strip_dsml_tool_blocks(&content);
            reasoning = strip_dsml_tool_blocks(&reasoning);
        }
        let loop_detected = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
        let fin_reason = if loop_detected {
            "loop_detected"
        } else if !hit_stop && comp_toks >= params.max_tokens {
            "length"
        } else {
            "stop"
        };
        let audit_suffix = if want_audit {
            if let Some(ref pids) = prompt_ids_for_audit {
                if let Some(rep) = compute_confidence_audit_for_reply(state, pids, &gen_tokens_for_audit, plugin) {
                    format!(",\"confidence_audit\":{}", rep.to_json())
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        let resp = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\",\"reasoning_content\":\"{}\"}},\"finish_reason\":\"{fin_reason}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}{audit_suffix}}}",
            unix_ts(), json_escape(&content), json_escape(&reasoning),
            prompt_len, comp_toks, reasoning_toks, prompt_len + comp_toks as usize, cached_toks, reasoning_toks
        );
        send_http(stream, "200 OK", "application/json", &resp)
    }
}

fn handle_tokenize(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let add_special = val
        .get("add_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let prompt = val
        .get("prompt")
        .or_else(|| val.get("content"))
        .map(|v| extract_content_text(Some(v)))
        .unwrap_or_default();
    let ids = state.tok.encode(&prompt, add_special);
    let mut arr = String::with_capacity(ids.len() * 7 + 2);
    arr.push('[');
    for (i, id) in ids.iter().enumerate() {
        if i > 0 { arr.push(','); }
        use std::fmt::Write as _;
        let _ = write!(arr, "{id}");
    }
    arr.push(']');
    let resp = format!(
        "{{\"count\":{},\"max_model_len\":1048576,\"tokens\":{arr}}}",
        ids.len()
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_completions(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let (resolved_model, plugin) = match resolve_model_openai(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let want_echo = val.get("echo").and_then(|v| v.as_bool()).unwrap_or(false);
    let want_logprobs = val
        .get("logprobs")
        .and_then(|v| v.as_i64().map(|n| n > 0).or_else(|| v.as_bool()))
        .unwrap_or(false);
    let want_prompt_lp = val
        .get("prompt_logprobs")
        .and_then(|v| v.as_bool().or_else(|| v.as_i64().map(|n| n > 0)))
        .unwrap_or(false);
    let add_special = val
        .get("add_special_tokens")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let allow_zero_mt = want_echo || want_prompt_lp;
    if let Err((param, msg)) = validate_sampling_request_ex(&val, false, allow_zero_mt) {
        let err_body = format!(
            "{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"param\":\"{param}\",\"code\":\"invalid_parameter\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let explicit_zero_mt = allow_zero_mt
        && ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .iter()
            .find_map(|k| val.get(*k).and_then(|v| v.as_i64()))
            == Some(0);
    let (params, _) = extract_sampling(&val, state, false);
    let (prompt_ids, raw_prompt_text) = if let Some(arr) = val.get("prompt").and_then(|v| v.as_arr()) {
        if let Some(first) = arr.first() {
            if first.as_i64().is_some() {
                (
                    arr.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect::<Vec<i32>>(),
                    None,
                )
            } else if let Some(inner) = first.as_arr() {
                if inner.first().and_then(|x| x.as_i64()).is_some() {
                    (
                        inner.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect::<Vec<i32>>(),
                        None,
                    )
                } else {
                    let s = extract_content_text(val.get("prompt"));
                    (state.tok.encode(&s, add_special), Some(s))
                }
            } else {
                let s = extract_content_text(val.get("prompt"));
                (state.tok.encode(&s, add_special), Some(s))
            }
        } else {
            (Vec::new(), Some(String::new()))
        }
    } else {
        let s = extract_content_text(val.get("prompt"));
        (state.tok.encode(&s, add_special), Some(s))
    };
    let prompt_len = prompt_ids.len();
    if prompt_len == 0 {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"empty prompt\"}");
    }
    let vocab_limit = state.tok.vocab_size() as i32;
    if prompt_ids.iter().any(|&id| id < 0 || id >= vocab_limit) {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"prompt contains out-of-range token id\"}");
    }
    let req_id = next_unique_id("cmpl-wenfeng");
    let model = json_escape(&resolved_model);

    // OpenAI exact prompt-logprob evaluation (`echo: true, logprobs: 1` or `prompt_logprobs`, including `max_tokens: 0`)
    if !is_stream && ((want_echo && want_logprobs) || want_prompt_lp) {
        let Some(ref gpu_tx) = state.gpu_tx else {
            return send_http(stream, "503 Service Unavailable", "application/json", "{\"error\":\"live GPU cluster required\"}");
        };
        let mut lp_params = params.clone();
        lp_params.max_tokens = if explicit_zero_mt { 1 } else { params.max_tokens.min(16) };
        // Private cold slot lease (0 prefix-cache mutation for exact teacher-forced NLL, exact length!)
        let mut cold_alloc = vec![-1i32; prompt_len];
        cold_alloc[0] = -999_998;
        let lease = match state.sched.acquire_slot_tagged(&lp_params, &cold_alloc, false, plugin) {
            Ok(l) => l,
            Err(e) => return send_acquire_error_openai(stream, e),
        };
        let prompt_ids_copy = prompt_ids.clone();
        let (reply_tx, reply_rx) = mpsc::channel();
        if gpu_tx
            .send(GpuCommand::EvalPromptLogprobs {
                lease,
                prompt_ids,
                plugin,
                reply_tx,
            })
            .is_err()
        {
            return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"gpu channel closed\"}");
        }
        return match reply_rx.recv_timeout(Duration::from_secs(900)) {
            Ok(Ok((lps, next_tok, next_tok_lp))) => {
                use std::fmt::Write as _;
                let include_next = !explicit_zero_mt;
                let mut tok_pieces: Vec<String> = Vec::with_capacity(prompt_len + usize::from(include_next));
                let mut lp_vals: Vec<Option<f64>> = Vec::with_capacity(prompt_len + usize::from(include_next));
                for (i, &tid) in prompt_ids_copy.iter().enumerate() {
                    tok_pieces.push(state.tok.decode_token(tid));
                    lp_vals.push(lps.get(i).copied().flatten());
                }
                let mut gen_dec = Utf8StreamDecoder::default();
                let gen_b = state.tok.decode_token_bytes(next_tok);
                let mut gen_txt = gen_dec.push_bytes(&gen_b);
                gen_txt.push_str(&gen_dec.finish());
                if include_next {
                    tok_pieces.push(state.tok.decode_token(next_tok));
                    lp_vals.push(next_tok_lp.is_finite().then_some(next_tok_lp));
                }
                let mut toks_arr = String::with_capacity(tok_pieces.len() * 8 + 2);
                let mut lp_arr = String::with_capacity(lp_vals.len() * 12 + 2);
                let mut top_arr = String::with_capacity(lp_vals.len() * 24 + 2);
                let mut off_arr = String::with_capacity(tok_pieces.len() * 6 + 2);
                toks_arr.push('[');
                lp_arr.push('[');
                top_arr.push('[');
                off_arr.push('[');
                let mut char_off = 0usize;
                for (i, (piece, lp)) in tok_pieces.iter().zip(lp_vals.iter()).enumerate() {
                    if i > 0 {
                        toks_arr.push(',');
                        lp_arr.push(',');
                        top_arr.push(',');
                        off_arr.push(',');
                    }
                    let esc = json_escape(piece);
                    let _ = write!(toks_arr, "\"{esc}\"");
                    let _ = write!(off_arr, "{char_off}");
                    char_off += piece.chars().count();
                    match lp {
                        Some(v) if v.is_finite() => {
                            let _ = write!(lp_arr, "{v:.6}");
                            let _ = write!(top_arr, "{{\"{esc}\":{v:.6}}}");
                        }
                        _ => {
                            lp_arr.push_str("null");
                            top_arr.push_str("null");
                        }
                    }
                }
                toks_arr.push(']');
                lp_arr.push(']');
                top_arr.push(']');
                off_arr.push(']');
                let echo_txt = match raw_prompt_text {
                    Some(p) => p,
                    None => state.tok.decode(&prompt_ids_copy),
                };
                let full_text = if want_echo {
                    if include_next {
                        format!("{echo_txt}{gen_txt}")
                    } else {
                        echo_txt
                    }
                } else if include_next {
                    gen_txt
                } else {
                    String::new()
                };
                let comp_toks = usize::from(include_next);
                state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
                let resp = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"logprobs\":{{\"tokens\":{toks_arr},\"token_logprobs\":{lp_arr},\"top_logprobs\":{top_arr},\"text_offset\":{off_arr}}},\"finish_reason\":\"length\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":0}}}}}}",
                    unix_ts(), json_escape(&full_text), prompt_len, comp_toks, prompt_len + comp_toks
                );
                send_http(stream, "200 OK", "application/json", &resp)
            }
            Ok(Err(e)) => {
                let resp = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                send_http(stream, "500 Internal Server Error", "application/json", &resp)
            }
            Err(_) => send_http(stream, "504 Gateway Timeout", "application/json", "{\"error\":\"prompt logprobs timeout\"}"),
        };
    }

    let lease = match state.sched.acquire_slot_tagged(&params, &prompt_ids, true, plugin) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let cached_toks = lease.prefix_match.matched_tokens;

    if is_stream {
        if start_sse(stream).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let io_failed = std::cell::Cell::new(false);
        let stream_cell = std::cell::RefCell::new(stream);
        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            Vec::new(),
            &params,
            0,
            false,
            |tok| {
                if tok == TOKEN_THINK_END { return true; }
                let raw_b = state.tok.decode_token_bytes(tok);
                let piece = dec.push_bytes(&raw_b);
                if piece.is_empty() { return true; }
                let (emit, stopped) = stop_flt.push(&piece);
                if stopped { hit_stop = true; }
                if !emit.is_empty() {
                    let chunk = format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
                        unix_ts(), json_escape(&emit)
                    );
                    if write_sse_data(&mut stream_cell.borrow_mut(), &chunk).is_err() {
                        io_failed.set(true);
                        return false;
                    }
                }
                !stopped
            },
            || {
                if write_sse_keepalive(&mut stream_cell.borrow_mut()).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            if aborted && !hit_stop && !io_failed.get() {
                let _ = write_sse_data(stream, "{\"error\":{\"message\":\"inference aborted (KV/resource limit)\",\"type\":\"server_error\"}}");
                let _ = write_sse_data(stream, "[DONE]");
            }
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let dec_tail = dec.finish();
        if !dec_tail.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&dec_tail);
            if st1 { hit_stop = true; }
            if !e1.is_empty() {
                let chunk = format!(
                    "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
                    unix_ts(), json_escape(&e1)
                );
                let _ = write_sse_data(stream, &chunk);
            }
        }
        let flt_tail = stop_flt.finish();
        if !flt_tail.is_empty() {
            let chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
                unix_ts(), json_escape(&flt_tail)
            );
            let _ = write_sse_data(stream, &chunk);
        }
        let fin_reason = if !hit_stop && comp_toks >= params.max_tokens { "length" } else { "stop" };
        let fin = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"{fin_reason}\"}}]}}",
            unix_ts()
        );
        let _ = write_sse_data(stream, &fin);
        if include_usage {
            let usage_chunk = format!(
                "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}",
                unix_ts(), prompt_len, comp_toks, prompt_len + comp_toks as usize, cached_toks
            );
            let _ = write_sse_data(stream, &usage_chunk);
        }
        let _ = write_sse_data(stream, "[DONE]");
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    } else {
        let mut dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut text = String::new();
        let (comp_toks, aborted) = run_generation(stream, state, lease, prompt_ids, Vec::new(), &params, 0, false, |tok| {
            if tok == TOKEN_THINK_END { return true; }
            let raw_b = state.tok.decode_token_bytes(tok);
            let piece = dec.push_bytes(&raw_b);
            if piece.is_empty() { return true; }
            let (emit, stopped) = stop_flt.push(&piece);
            text.push_str(&emit);
            if stopped {
                hit_stop = true;
                return false;
            }
            true
        });
        if aborted && !hit_stop {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"inference aborted\"}");
        }
        let rem = dec.finish();
        if !rem.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&rem);
            text.push_str(&e1);
            if st1 { hit_stop = true; }
        }
        text.push_str(&stop_flt.finish());
        let fin_reason = if !hit_stop && comp_toks >= params.max_tokens { "length" } else { "stop" };
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        let resp = format!(
            "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{model}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":\"{fin_reason}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}}}",
            unix_ts(), json_escape(&text), prompt_len, comp_toks, prompt_len + comp_toks as usize, cached_toks
        );
        send_http(stream, "200 OK", "application/json", &resp)
    }
}

fn write_anthropic_sse(stream: &mut TcpStream, event: &str, data: &str) -> std::io::Result<()> {
    let payload = format!("event: {event}\ndata: {data}\n\n");
    stream.write_all(payload.as_bytes())?;
    stream.flush()
}

/// Parses Anthropic `system` + `messages` array into `Vec<ChatMessage>` (shared by both
/// `/v1/messages` and `/v1/messages/count_tokens` so token counts include `tool_use`, `tool_result`
/// with `is_error` / multimodal images, `thinking`, and `image` blocks accurately).
fn parse_anthropic_messages(val: &JsonVal, has_vision: bool) -> Result<Vec<ChatMessage>, String> {
    let mut messages = Vec::new();
    if let Some(sys_s) = val.get("system") {
        let stxt = extract_content_text(Some(sys_s));
        if !stxt.is_empty() {
            messages.push(ChatMessage::text("system", stxt));
        }
    }
    let vc = VisionConfig::default();
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let mut content = String::new();
            let mut images: Vec<PreparedImage> = Vec::new();
            let mut reasoning_parts: Vec<String> = Vec::new();
            let mut tool_use_calls: Vec<ParsedToolCall> = Vec::new();
            let mut tool_use_ids: Vec<String> = Vec::new();
            let mut tool_result_msgs: Vec<ChatMessage> = Vec::new();
            if let Some(carr) = m.get("content").and_then(|v| v.as_arr()) {
                for blk in carr {
                    let btype = blk.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                    if let Some(src) = extract_image_source_from_part(blk) {
                        if !has_vision {
                            return Err("Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\"text\"]).".into());
                        }
                        let prep = prepare_image(&src, &vc)?;
                        if !content.is_empty() {
                            content.push_str("\n\n");
                        }
                        content.push_str(IMG_SENTINEL);
                        images.push(prep);
                        continue;
                    }
                    match btype {
                        "thinking" => {
                            if let Some(t) = blk.get("thinking").and_then(|v| v.as_str()) {
                                if !t.is_empty() {
                                    reasoning_parts.push(t.to_string());
                                }
                            }
                        }
                        "tool_use" => {
                            let id = blk.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let name = blk.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let inp = blk.get("input").map(|v| v.to_json_string()).unwrap_or_else(|| "{}".into());
                            if !name.is_empty() {
                                tool_use_ids.push(id);
                                tool_use_calls.push(ParsedToolCall { name, arguments_json: inp });
                            }
                        }
                        "tool_result" => {
                            let tid = blk.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
                            let is_err = blk.get("is_error").and_then(|v| v.as_bool()).unwrap_or(false);
                            let (mut body_txt, tr_imgs) = extract_multimodal_content(blk.get("content"), has_vision)?;
                            if is_err {
                                if body_txt.is_empty() {
                                    body_txt = "[Error] Tool execution failed.".to_string();
                                } else if !body_txt.starts_with("[Error]") {
                                    body_txt = format!("[Error] {body_txt}");
                                }
                            }
                            let mut tm = ChatMessage::multimodal("tool", body_txt, tr_imgs);
                            if !tid.is_empty() {
                                tm.tool_call_id = Some(tid);
                            }
                            tool_result_msgs.push(tm);
                        }
                        "text" => {
                            let piece = blk.get("text").and_then(|v| v.as_str()).unwrap_or("");
                            if !piece.is_empty() {
                                if !content.is_empty() {
                                    content.push_str("\n\n");
                                }
                                content.push_str(piece);
                            }
                        }
                        _ => {
                            let piece = blk
                                .get("text")
                                .and_then(|v| v.as_str())
                                .map(str::to_string)
                                .unwrap_or_else(|| extract_content_text(Some(blk)));
                            if !piece.is_empty() {
                                if !content.is_empty() {
                                    content.push_str("\n\n");
                                }
                                content.push_str(&piece);
                            }
                        }
                    }
                }
            } else {
                content = extract_content_text(m.get("content"));
            }
            let had_tool_results = !tool_result_msgs.is_empty();
            if had_tool_results {
                messages.extend(tool_result_msgs);
            }
            if !had_tool_results
                || !content.is_empty()
                || !images.is_empty()
                || !reasoning_parts.is_empty()
                || !tool_use_calls.is_empty()
                || role != "user"
            {
                let mut msg = ChatMessage::multimodal(role, content, images);
                if !reasoning_parts.is_empty() {
                    msg.reasoning_content = Some(reasoning_parts.join("\n"));
                }
                if !tool_use_calls.is_empty() {
                    let dsml = format_dsml_parsed_calls(&tool_use_calls);
                    if !dsml.is_empty() {
                        msg.dsml_calls = Some(dsml);
                        msg.tool_call_ids = tool_use_ids;
                    }
                }
                messages.push(msg);
            }
        }
    }
    Ok(messages)
}

fn ensure_json_object_args(args_json: &str) -> String {
    let t = args_json.trim();
    if t.starts_with('{') && parse_json(t).is_ok() {
        t.to_string()
    } else if !t.is_empty() && parse_json(t).is_ok() {
        format!("{{\"value\":{t}}}")
    } else {
        "{}".to_string()
    }
}

fn handle_anthropic_messages(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"invalid json\"}}");
    };
    let (resolved_model, plugin) = match resolve_model_anthropic(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    if !state.has_vision && request_has_image_input(&val) {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\\\"text\\\"]).\"}}",
        );
    }
    let mut messages = match parse_anthropic_messages(&val, state.has_vision) {
        Ok(m) => m,
        Err(e) => {
            let err_body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{}\"}}}}",
                json_escape(&e)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    if !messages.iter().any(|m| m.role != "system") {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"messages: must be a non-empty array\"}}",
        );
    }
    if let Err((_param, msg)) = validate_sampling_request(&val, true) {
        let err_body = format!(
            "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{msg}\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let (has_tools, valid_tool_names) = configure_tools_for_request(&val, &mut messages);
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (mut params, effort_str) = extract_sampling(&val, state, false);
    params.has_tools = has_tools;
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    apply_opt_in_context_guard(&val, &mut messages);
    let (mut prompt_ids, mut vision_images) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    apply_opt_in_context_overflow(
        &val,
        state,
        &mut messages,
        &mut prompt_ids,
        &mut vision_images,
        params.thinking,
        0,
    );
    let prompt_len = prompt_ids.len();
    let sys_prefix_split_pos = compute_sys_prefix_split_pos(&prompt_ids);
    let image_spans = vision::image_span_hashes(&vision_images);
    let lease = match state.sched.acquire_slot_tagged_mm(&params, &prompt_ids, true, plugin, image_spans) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_anthropic(stream, e),
    };
    let cached_toks = lease.prefix_match.matched_tokens;
    let msg_id = next_unique_id("msg_wenfeng");
    let toolu_prefix = next_unique_id("toolu_wenfeng");
    let sig_prefix = next_unique_id("wenfeng_sig");
    let model = json_escape(&resolved_model);

    if is_stream {
        if start_sse(stream).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let msg_start = format!(
            "{{\"type\":\"message_start\",\"message\":{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"{model}\",\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{prompt_len},\"cache_read_input_tokens\":{cached_toks},\"output_tokens\":0}}}}}}"
        );
        if write_anthropic_sse(stream, "message_start", &msg_start).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut block_idx = 0usize;
        let mut block_open = false;
        let mut in_think = params.thinking;
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut tool_parser = if has_tools {
            StreamToolParser::new(true, valid_tool_names.clone())
        } else {
            StreamToolParser::new_suppress()
        };
        let mut emitted_tool_use = false;
        let io_failed = std::cell::Cell::new(false);
        let stream_cell = std::cell::RefCell::new(stream);

        let open_block = |st: &mut TcpStream, bidx: usize, is_t: bool| -> std::io::Result<()> {
            let blk = if is_t {
                format!("{{\"type\":\"content_block_start\",\"index\":{bidx},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}")
            } else {
                format!("{{\"type\":\"content_block_start\",\"index\":{bidx},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}")
            };
            write_anthropic_sse(st, "content_block_start", &blk)
        };

        let emit_anth_calls = |st: &mut TcpStream,
                               calls: &[ParsedToolCall],
                               bidx: &mut usize,
                               bopen: &mut bool,
                               next_cid: &mut usize|
         -> bool {
            if calls.is_empty() {
                return true;
            }
            if *bopen {
                if write_anthropic_sse(st, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *bidx)).is_err() {
                    return false;
                }
                *bidx += 1;
                *bopen = false;
            }
            for c in calls {
                let cid = *next_cid;
                *next_cid += 1;
                let tid = format!("{toolu_prefix}_{cid}");
                let obj_args = ensure_json_object_args(&c.arguments_json);
                let start_ev = format!(
                    "{{\"type\":\"content_block_start\",\"index\":{},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{{}}}}}}",
                    *bidx, json_escape(&tid), json_escape(&c.name)
                );
                let delta_ev = format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}}}",
                    *bidx, json_escape(&obj_args)
                );
                let stop_ev = format!("{{\"type\":\"content_block_stop\",\"index\":{}}}", *bidx);
                if write_anthropic_sse(st, "content_block_start", &start_ev).is_err()
                    || write_anthropic_sse(st, "content_block_delta", &delta_ev).is_err()
                    || write_anthropic_sse(st, "content_block_stop", &stop_ev).is_err()
                {
                    return false;
                }
                *bidx += 1;
            }
            true
        };

        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            false,
            |tok| {
                if tok == TOKEN_THINK_END && in_think {
                    let raw_tail = think_dec.finish();
                    let (t_emit, calls) = tool_parser.push_reasoning(&raw_tail);
                    let mut combined = t_emit;
                    combined.push_str(&tool_parser.flush_reasoning_boundary());
                    if !combined.is_empty() {
                        if !block_open {
                            if open_block(&mut stream_cell.borrow_mut(), block_idx, true).is_err() {
                                io_failed.set(true);
                                return false;
                            }
                            block_open = true;
                        }
                        let ev = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}",
                            json_escape(&combined)
                        );
                        if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_delta", &ev).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if block_open {
                        let sig = format!("{sig_prefix}_{block_idx}");
                        let sig_ev = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{sig}\"}}}}"
                        );
                        if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_delta", &sig_ev).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                        let stop_ev = format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}");
                        if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_stop", &stop_ev).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                        block_idx += 1;
                        block_open = false;
                    }
                    if !calls.is_empty() {
                        emitted_tool_use = true;
                        if !emit_anth_calls(&mut stream_cell.borrow_mut(), &calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    in_think = false;
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes(tok);
                if in_think {
                    let piece = think_dec.push_bytes(&raw_b);
                    if !piece.is_empty() {
                        let (t_emit, calls) = tool_parser.push_reasoning(&piece);
                        if !t_emit.is_empty() {
                            if !block_open {
                                if open_block(&mut stream_cell.borrow_mut(), block_idx, true).is_err() {
                                    io_failed.set(true);
                                    return false;
                                }
                                block_open = true;
                            }
                            let ev = format!(
                                "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}",
                                json_escape(&t_emit)
                            );
                            if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_delta", &ev).is_err() {
                                io_failed.set(true);
                                return false;
                            }
                        }
                        if !calls.is_empty() {
                            if block_open {
                                let sig = format!("{sig_prefix}_{block_idx}");
                                let sig_ev = format!(
                                    "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{sig}\"}}}}"
                                );
                                if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_delta", &sig_ev).is_err()
                                    || write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}")).is_err()
                                {
                                    io_failed.set(true);
                                    return false;
                                }
                                block_idx += 1;
                                block_open = false;
                            }
                            emitted_tool_use = true;
                            if !emit_anth_calls(&mut stream_cell.borrow_mut(), &calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx) {
                                io_failed.set(true);
                                return false;
                            }
                        }
                    }
                    true
                } else {
                    let piece = ans_dec.push_bytes(&raw_b);
                    if piece.is_empty() { return true; }
                    let (emit, stopped) = stop_flt.push(&piece);
                    if stopped { hit_stop = true; }
                    let (prose_now, calls_now) = tool_parser.push_content(&emit);
                    if !prose_now.is_empty() {
                        if !block_open {
                            if open_block(&mut stream_cell.borrow_mut(), block_idx, false).is_err() {
                                io_failed.set(true);
                                return false;
                            }
                            block_open = true;
                        }
                        let ev = format!(
                            "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}",
                            json_escape(&prose_now)
                        );
                        if write_anthropic_sse(&mut stream_cell.borrow_mut(), "content_block_delta", &ev).is_err() {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    if !calls_now.is_empty() {
                        emitted_tool_use = true;
                        if !emit_anth_calls(&mut stream_cell.borrow_mut(), &calls_now, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx) {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    !stopped
                }
            },
            || {
                if write_sse_keepalive(&mut stream_cell.borrow_mut()).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            if aborted && !hit_stop && !io_failed.get() {
                let _ = write_anthropic_sse(stream, "error", "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"inference aborted (KV/resource limit)\"}}");
            }
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let hit_length = !hit_stop && comp_toks >= params.max_tokens;
        if in_think {
            let raw_tail = think_dec.finish();
            let (t1, c1) = tool_parser.push_reasoning(&raw_tail);
            let (t2, c2) = tool_parser.finish_with_length(hit_length);
            let think_tail = format!("{t1}{t2}");
            let mut think_calls = c1;
            think_calls.extend(c2);
            if !think_tail.is_empty() && !hit_stop {
                if !block_open {
                    let _ = open_block(stream, block_idx, true);
                    block_open = true;
                }
                let ev = format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}",
                    json_escape(&think_tail)
                );
                let _ = write_anthropic_sse(stream, "content_block_delta", &ev);
            }
            if block_open {
                let sig = format!("{sig_prefix}_{block_idx}");
                let sig_ev = format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"{sig}\"}}}}"
                );
                let _ = write_anthropic_sse(stream, "content_block_delta", &sig_ev);
                let _ = write_anthropic_sse(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}"));
                block_idx += 1;
                block_open = false;
            }
            if !think_calls.is_empty() {
                emitted_tool_use = true;
                let _ = emit_anth_calls(stream, &think_calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx);
            }
        } else {
            let ans_tail = ans_dec.finish();
            if !ans_tail.is_empty() && !hit_stop {
                let (e1, st1) = stop_flt.push(&ans_tail);
                if st1 { hit_stop = true; }
                let (p1, c1) = tool_parser.push_content(&e1);
                if !p1.is_empty() {
                    if !block_open {
                        let _ = open_block(stream, block_idx, false);
                        block_open = true;
                    }
                    let ev = format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}",
                        json_escape(&p1)
                    );
                    let _ = write_anthropic_sse(stream, "content_block_delta", &ev);
                }
                if !c1.is_empty() {
                    emitted_tool_use = true;
                    let _ = emit_anth_calls(stream, &c1, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx);
                }
            }
            let flt_tail = stop_flt.finish();
            let (p1, c1) = tool_parser.push_content(&flt_tail);
            let (p2, c2) = tool_parser.finish_with_length(hit_length);
            let rem_prose = format!("{p1}{p2}");
            if !rem_prose.is_empty() {
                if !block_open {
                    let _ = open_block(stream, block_idx, false);
                    block_open = true;
                }
                let ev = format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{block_idx},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}",
                    json_escape(&rem_prose)
                );
                let _ = write_anthropic_sse(stream, "content_block_delta", &ev);
            }
            let mut rem_calls = c1;
            rem_calls.extend(c2);
            if !rem_calls.is_empty() {
                emitted_tool_use = true;
                let _ = emit_anth_calls(stream, &rem_calls, &mut block_idx, &mut block_open, &mut tool_parser.next_call_idx);
            }
            if block_open {
                let _ = write_anthropic_sse(stream, "content_block_stop", &format!("{{\"type\":\"content_block_stop\",\"index\":{block_idx}}}"));
            }
        }
        let stop_reason = if hit_stop {
            "stop_sequence"
        } else if comp_toks >= params.max_tokens {
            "max_tokens"
        } else if emitted_tool_use {
            "tool_use"
        } else {
            "end_turn"
        };
        let stop_seq_json = match stop_flt.matched_stop() {
            Some(s) if stop_reason == "stop_sequence" => format!("\"{}\"", json_escape(s)),
            _ => "null".to_string(),
        };
        let delta_ev = format!(
            "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{stop_reason}\",\"stop_sequence\":{stop_seq_json}}},\"usage\":{{\"output_tokens\":{comp_toks}}}}}"
        );
        let _ = write_anthropic_sse(stream, "message_delta", &delta_ev);
        let _ = write_anthropic_sse(stream, "message_stop", "{\"type\":\"message_stop\"}");
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    } else {
        let mut think_text = String::new();
        let mut out_text = String::new();
        let mut think_dec = Utf8StreamDecoder::default();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut in_think = params.thinking;
        let (comp_toks, aborted) = run_generation(
            stream,
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            false,
            |tok| {
                if tok == TOKEN_THINK_END && in_think {
                    think_text.push_str(&think_dec.finish());
                    in_think = false;
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes(tok);
                if in_think {
                    think_text.push_str(&think_dec.push_bytes(&raw_b));
                    true
                } else {
                    let piece = ans_dec.push_bytes(&raw_b);
                    if piece.is_empty() { return true; }
                    let (emit, stopped) = stop_flt.push(&piece);
                    out_text.push_str(&emit);
                    if stopped {
                        hit_stop = true;
                        return false;
                    }
                    true
                }
            },
        );
        if aborted && !hit_stop {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return send_http(stream, "500 Internal Server Error", "application/json", "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"inference aborted\"}}");
        }
        think_text.push_str(&think_dec.finish());
        let rem = ans_dec.finish();
        if !rem.is_empty() && !hit_stop {
            let (e1, st1) = stop_flt.push(&rem);
            out_text.push_str(&e1);
            if st1 { hit_stop = true; }
        }
        out_text.push_str(&stop_flt.finish());
        let cleaned_out = strip_leading_dsml_closing_wrappers(&out_text).to_string();
        if cleaned_out.len() != out_text.len() {
            out_text = cleaned_out;
        }

        let mut blocks = Vec::new();
        let mut all_calls: Vec<ParsedToolCall> = Vec::new();
        if has_tools && !think_text.is_empty() {
            if let Some(rp) = parse_dsml_tool_calls(&think_text, &valid_tool_names)
                .or_else(|| parse_legacy_deepseek_tool_calls(&think_text, &valid_tool_names))
            {
                think_text = rp.residual_content.unwrap_or_default();
                all_calls.extend(rp.calls);
            } else {
                think_text = strip_dsml_tool_blocks(&think_text);
            }
        } else if !has_tools {
            think_text = strip_dsml_tool_blocks(&think_text);
            out_text = strip_dsml_tool_blocks(&out_text);
        }
        if !think_text.is_empty() {
            let sig = format!("{sig_prefix}_0");
            blocks.push(format!(
                "{{\"type\":\"thinking\",\"thinking\":\"{}\",\"signature\":\"{sig}\"}}",
                json_escape(&think_text)
            ));
        }
        let parsed_tools = if has_tools {
            parse_model_tool_calls(&out_text, &valid_tool_names)
        } else {
            None
        };
        if let Some(ref parsed) = parsed_tools {
            if let Some(ref pre_txt) = parsed.residual_content {
                let pre_clean = strip_leading_dsml_closing_wrappers(pre_txt);
                if !pre_clean.is_empty() {
                    blocks.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(pre_clean)));
                }
            }
            all_calls.extend(parsed.calls.clone());
        } else {
            if has_tools {
                out_text = strip_dsml_tool_blocks(&out_text);
            }
            if !out_text.is_empty() || all_calls.is_empty() {
                blocks.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(&out_text)));
            }
        }
        for (idx, c) in all_calls.iter().enumerate() {
            let tid = format!("{toolu_prefix}_{idx}");
            let obj_args = ensure_json_object_args(&c.arguments_json);
            blocks.push(format!(
                "{{\"type\":\"tool_use\",\"id\":\"{}\",\"name\":\"{}\",\"input\":{obj_args}}}",
                json_escape(&tid), json_escape(&c.name)
            ));
        }
        let stop_reason = if hit_stop {
            "stop_sequence"
        } else if comp_toks >= params.max_tokens {
            "max_tokens"
        } else if !all_calls.is_empty() {
            "tool_use"
        } else {
            "end_turn"
        };
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        let stop_seq_json = match stop_flt.matched_stop() {
            Some(s) if stop_reason == "stop_sequence" => format!("\"{}\"", json_escape(s)),
            _ => "null".to_string(),
        };
        let content_json = blocks.join(",");
        let resp = format!(
            "{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{model}\",\"content\":[{content_json}],\"stop_reason\":\"{stop_reason}\",\"stop_sequence\":{stop_seq_json},\"usage\":{{\"input_tokens\":{prompt_len},\"cache_read_input_tokens\":{cached_toks},\"output_tokens\":{comp_toks}}}}}"
        );
        send_http(stream, "200 OK", "application/json", &resp)
    }
}

fn append_responses_input_messages(
    input_val: &JsonVal,
    has_vision: bool,
    messages: &mut Vec<ChatMessage>,
) -> Result<(), String> {
    if let Some(arr) = input_val.as_arr() {
        if arr.is_empty() {
            return Ok(());
        }
        let is_structured_array = arr.iter().any(|it| {
            it.get("role").is_some()
                || matches!(
                    it.get("type").and_then(|v| v.as_str()),
                    Some("function_call_output" | "function_call" | "message")
                )
        });
        if is_structured_array {
            for item in arr {
                let itype = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                if itype == "function_call_output" {
                    let call_id = item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let out_txt = match item.get("output") {
                        Some(JsonVal::Str(s)) => s.clone(),
                        Some(other) => {
                            let extracted = extract_content_text(Some(other));
                            if !extracted.is_empty() {
                                extracted
                            } else {
                                other.to_json_string()
                            }
                        }
                        None => String::new(),
                    };
                    let mut m = ChatMessage::text("tool", out_txt);
                    if !call_id.is_empty() {
                        m.tool_call_id = Some(call_id);
                    }
                    messages.push(m);
                } else if itype == "function_call" {
                    let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                    let call_id = item
                        .get("call_id")
                        .or_else(|| item.get("id"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args = match item.get("arguments") {
                        Some(JsonVal::Str(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => "{}".to_string(),
                    };
                    if !name.is_empty() {
                        let pc = ParsedToolCall {
                            name,
                            arguments_json: args,
                        };
                        let dsml = format_dsml_parsed_calls(&[pc]);
                        if !dsml.is_empty() {
                            // Merge consecutive `function_call` items (and attach to a preceding assistant
                            // message turn!) inside ONE `<｜DSML｜ calls>` container for exact template fidelity.
                            if let Some(prev) = messages.last_mut().filter(|m| m.role == "assistant") {
                                prev.dsml_calls = Some(match prev.dsml_calls.take() {
                                    Some(existing) => merge_dsml_calls(&existing, &dsml),
                                    None => dsml,
                                });
                                if !call_id.is_empty() {
                                    prev.tool_call_ids.push(call_id);
                                }
                            } else {
                                let mut m = ChatMessage::text("assistant", "");
                                m.dsml_calls = Some(dsml);
                                if !call_id.is_empty() {
                                    m.tool_call_ids.push(call_id);
                                }
                                messages.push(m);
                            }
                        }
                    }
                } else {
                    let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                    let (txt, imgs) = extract_multimodal_content(item.get("content"), has_vision)?;
                    messages.push(ChatMessage::multimodal(role, txt, imgs));
                }
            }
        } else {
            let (txt, imgs) = extract_multimodal_content(Some(input_val), has_vision)?;
            if !txt.is_empty() || !imgs.is_empty() {
                messages.push(ChatMessage::multimodal("user", txt, imgs));
            }
        }
    } else {
        let (txt, imgs) = extract_multimodal_content(Some(input_val), has_vision)?;
        if !txt.is_empty() || !imgs.is_empty() {
            messages.push(ChatMessage::multimodal("user", txt, imgs));
        }
    }
    Ok(())
}

fn handle_responses_api(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid json\",\"type\":\"invalid_request_error\",\"code\":\"invalid_json\"}}");
    };
    let (resolved_model, plugin) = match resolve_model_openai(stream, state, &val) {
        Ok(x) => x,
        Err(res) => return res,
    };
    if !state.has_vision && request_has_image_input(&val) {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"Image/vision inputs are not supported by this deployment (vision tensors not loaded; modalities: [\\\"text\\\"]).\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"unsupported_modality\"}}",
        );
    }
    let mut messages = Vec::new();
    let should_store = val.get("store").and_then(|v| v.as_bool()).unwrap_or(true);
    if let Some(prev_id) = val.get("previous_response_id").and_then(|v| v.as_str()) {
        if !prev_id.is_empty() {
            let prev_msgs = state
                .response_store
                .lock()
                .ok()
                .and_then(|mut s| s.get_messages(prev_id));
            if let Some(pm) = prev_msgs {
                messages.extend(pm);
            } else {
                let err_body = format!(
                    "{{\"error\":{{\"message\":\"Unknown previous_response_id '{}'\",\"type\":\"invalid_request_error\",\"param\":\"previous_response_id\",\"code\":\"response_not_found\"}}}}",
                    json_escape(prev_id)
                );
                return send_http(stream, "404 Not Found", "application/json", &err_body);
            }
        }
    }
    if let Some(inst) = val.get("instructions").and_then(|v| v.as_str()) {
        if !inst.is_empty() {
            if let Some(sys) = messages.iter_mut().find(|m| m.role == "system") {
                sys.content = inst.to_string();
            } else {
                messages.insert(0, ChatMessage::text("system", inst));
            }
        }
    }
    if let Some(inp) = val.get("input") {
        if let Err(e) = append_responses_input_messages(inp, state.has_vision, &mut messages) {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"invalid_input\"}}}}",
                json_escape(&e)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    }
    if !messages.iter().any(|m| m.role != "system") {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":{\"message\":\"input must be non-empty\",\"type\":\"invalid_request_error\",\"param\":\"input\",\"code\":\"empty_input\"}}",
        );
    }
    if let Err((param, msg)) = validate_sampling_request(&val, false) {
        let err_body = format!(
            "{{\"error\":{{\"message\":\"{msg}\",\"type\":\"invalid_request_error\",\"param\":\"{param}\",\"code\":\"invalid_parameter\"}}}}"
        );
        return send_http(stream, "400 Bad Request", "application/json", &err_body);
    }
    let clean_messages = if should_store { Some(messages.clone()) } else { None };
    let (has_tools, valid_tool_names) = configure_tools_for_request(&val, &mut messages);
    let is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (mut params, effort_str) = extract_sampling(&val, state, false);
    params.has_tools = has_tools;
    // Support OpenAI Responses native `text.format` AND `response_format` (`json_object` / `json_schema`)!
    // (Directive/schema resolution shared with the chat endpoint via
    // `resolve_format_directive`.)
    match resolve_format_directive(&val, true) {
        FormatDirective::NotSet => {}
        FormatDirective::GenericJson(rf) => {
            params.json_strict = true;
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
        FormatDirective::JsonSchema { rf, schema } => {
            params.json_strict = true;
            match schema {
                Some(sv) => {
                    // Fail-closed here too (issue #19): this responses-path
                    // call site used the silent from_json_val fallback;
                    // same strict validation + 400 as the chat path above.
                    match crate::grammar::JsonSchemaSpec::validate_strict(sv) {
                        Ok(compiled) => params.json_schema = Some(Arc::new(compiled)),
                        Err(reason) => {
                            let err_body = format!(
                                "{{\"error\":{{\"message\":\"Unsupported json_schema: {}. The strict constraint engine supports flat object schemas with 1-64 properties, per-property type and all-string enum; nested constraints, $ref and non-string enums are rejected rather than silently ignored.\",\"type\":\"invalid_request_error\",\"param\":\"response_format\",\"code\":\"invalid_json_schema\"}}}}",
                                json_escape(&reason)
                            );
                            return send_http(stream, "400 Bad Request", "application/json", &err_body);
                        }
                    }
                }
                None => {
                    // Fail-closed (issue #19) on the responses
                    // endpoint — `json_schema` without any schema object used to skip
                    // validation and silently serve the generic JSON grammar with 200.
                    // Rejected before streaming starts, so even stream=true gets a JSON
                    // 400 instead of an SSE stream. `schema:null`/scalar keep their
                    // existing 400 via the non-object check in validate_strict above.
                    let err_body = "{\"error\":{\"message\":\"Missing json_schema: format type 'json_schema' requires a schema object; rejecting rather than silently degrading to the generic JSON grammar.\",\"type\":\"invalid_request_error\",\"param\":\"text.format\",\"code\":\"invalid_json_schema\"}}";
                    return send_http(stream, "400 Bad Request", "application/json", err_body);
                }
            }
            let note = format!(
                "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                rf.to_python_json_string()
            );
            inject_system_note(&mut messages, &note);
        }
    }
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    apply_opt_in_context_guard(&val, &mut messages);
    let (mut prompt_ids, mut vision_images) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    let resp_state_toks = if let Some(sid) = val.get("state_id").and_then(|v| v.as_str()) {
        if let Some(st_toks) = state.sched.get_state_tokens(sid) {
            Some(st_toks)
        } else {
            let err_body = format!(
                "{{\"error\":{{\"message\":\"Unknown state_id '{}'\",\"type\":\"invalid_request_error\",\"param\":\"state_id\",\"code\":\"state_not_found\"}}}}",
                json_escape(sid)
            );
            return send_http(stream, "404 Not Found", "application/json", &err_body);
        }
    } else {
        None
    };
    let resp_reserved = resp_state_toks.as_ref().map(|v| v.len()).unwrap_or(0);
    apply_opt_in_context_overflow(
        &val,
        state,
        &mut messages,
        &mut prompt_ids,
        &mut vision_images,
        params.thinking,
        resp_reserved,
    );
    if let Some(ref st_toks) = resp_state_toks {
        prepend_state_tokens_dedup_bos(st_toks, &mut prompt_ids, &mut vision_images);
    }
    let prompt_len = prompt_ids.len();
    let sys_prefix_split_pos = compute_sys_prefix_split_pos(&prompt_ids);
    let image_spans = vision::image_span_hashes(&vision_images);
    let lease = match state.sched.acquire_slot_tagged_mm(&params, &prompt_ids, true, plugin, image_spans) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let cached_toks = lease.prefix_match.matched_tokens;
    let resp_id = next_unique_id("resp_wenfeng");
    let item_id = next_unique_id("msg_resp");
    let call_prefix = next_unique_id("fc_wenfeng");
    let model = json_escape(&resolved_model);

    if is_stream {
        if start_sse(stream).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let created_ev = format!(
            "{{\"type\":\"response.created\",\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"status\":\"in_progress\",\"model\":\"{model}\",\"output\":[]}}}}"
        );
        if write_anthropic_sse(stream, "response.created", &created_ev).is_err() {
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let mut think_dec = Utf8StreamDecoder::default();
        let mut think_text = String::new();
        let mut ans_dec = Utf8StreamDecoder::default();
        let mut stop_flt = StopFilter::new(&params.stop);
        let mut hit_stop = false;
        let mut in_think = params.thinking;
        let mut full_text = String::new();
        let mut tool_parser = if has_tools {
            StreamToolParser::new(true, valid_tool_names.clone())
        } else {
            StreamToolParser::new_suppress()
        };
        let mut emitted_calls: Vec<(usize, usize, ParsedToolCall)> = Vec::new(); // (out_idx, cid, call)
        let io_failed = std::cell::Cell::new(false);
        let stream_cell = std::cell::RefCell::new(stream);
        let mut msg_output_idx: Option<usize> = None;
        let mut next_output_idx: usize = 0;

        let emit_resp_calls = |s_ref: &mut TcpStream,
                               calls: Vec<ParsedToolCall>,
                               next_cid: &mut usize,
                               next_oidx: &mut usize,
                               emitted: &mut Vec<(usize, usize, ParsedToolCall)>|
         -> bool {
            for c in calls {
                let cid = *next_cid;
                *next_cid += 1;
                let out_idx = *next_oidx;
                *next_oidx += 1;
                let added_ev = format!(
                    "{{\"type\":\"response.output_item.added\",\"output_index\":{out_idx},\"item\":{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"\",\"status\":\"in_progress\"}}}}",
                    json_escape(&c.name)
                );
                let delta_ev = format!(
                    "{{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"{call_prefix}_{cid}\",\"output_index\":{out_idx},\"delta\":\"{}\"}}",
                    json_escape(&c.arguments_json)
                );
                let fc_ev = format!(
                    "{{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"{call_prefix}_{cid}\",\"call_id\":\"{call_prefix}_{cid}\",\"output_index\":{out_idx},\"name\":\"{}\",\"arguments\":\"{}\"}}",
                    json_escape(&c.name), json_escape(&c.arguments_json)
                );
                let done_ev = format!(
                    "{{\"type\":\"response.output_item.done\",\"output_index\":{out_idx},\"item\":{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}}}",
                    json_escape(&c.name), json_escape(&c.arguments_json)
                );
                if write_anthropic_sse(s_ref, "response.output_item.added", &added_ev).is_err()
                    || write_anthropic_sse(s_ref, "response.function_call_arguments.delta", &delta_ev).is_err()
                    || write_anthropic_sse(s_ref, "response.function_call_arguments.done", &fc_ev).is_err()
                    || write_anthropic_sse(s_ref, "response.output_item.done", &done_ev).is_err()
                {
                    return false;
                }
                emitted.push((out_idx, cid, c));
            }
            true
        };

        let (comp_toks, aborted) = run_generation_with_idle(
            state,
            lease,
            prompt_ids,
            vision_images,
            &params,
            sys_prefix_split_pos,
            false,
            |tok| {
                if tok == TOKEN_THINK_END && in_think {
                    let raw_tail = think_dec.finish();
                    let (t_emit, calls) = tool_parser.push_reasoning(&raw_tail);
                    think_text.push_str(&t_emit);
                    think_text.push_str(&tool_parser.flush_reasoning_boundary());
                    if !calls.is_empty()
                        && !emit_resp_calls(
                            &mut stream_cell.borrow_mut(),
                            calls,
                            &mut tool_parser.next_call_idx,
                            &mut next_output_idx,
                            &mut emitted_calls,
                        )
                    {
                        io_failed.set(true);
                        return false;
                    }
                    in_think = false;
                    return true;
                }
                let raw_b = state.tok.decode_token_bytes(tok);
                if in_think {
                    let piece = think_dec.push_bytes(&raw_b);
                    if !piece.is_empty() {
                        let (t_emit, calls) = tool_parser.push_reasoning(&piece);
                        think_text.push_str(&t_emit);
                        if !calls.is_empty()
                            && !emit_resp_calls(
                                &mut stream_cell.borrow_mut(),
                                calls,
                                &mut tool_parser.next_call_idx,
                                &mut next_output_idx,
                                &mut emitted_calls,
                            )
                        {
                            io_failed.set(true);
                            return false;
                        }
                    }
                    return true;
                }
                let piece = ans_dec.push_bytes(&raw_b);
                if piece.is_empty() { return true; }
                let (emit, stopped) = stop_flt.push(&piece);
                if stopped { hit_stop = true; }
                let (prose, calls) = tool_parser.push_content(&emit);
                if !prose.is_empty() {
                    let midx = match msg_output_idx {
                        Some(i) => i,
                        None => {
                            let i = next_output_idx;
                            next_output_idx += 1;
                            msg_output_idx = Some(i);
                            let m_added = format!(
                                "{{\"type\":\"response.output_item.added\",\"output_index\":{i},\"item\":{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}}}"
                            );
                            if write_anthropic_sse(&mut stream_cell.borrow_mut(), "response.output_item.added", &m_added).is_err() {
                                io_failed.set(true);
                                return false;
                            }
                            i
                        }
                    };
                    full_text.push_str(&prose);
                    let d_ev = format!(
                        "{{\"type\":\"response.output_text.delta\",\"item_id\":\"{item_id}\",\"output_index\":{midx},\"content_index\":0,\"delta\":\"{}\"}}",
                        json_escape(&prose)
                    );
                    if write_anthropic_sse(&mut stream_cell.borrow_mut(), "response.output_text.delta", &d_ev).is_err() {
                        io_failed.set(true);
                        return false;
                    }
                }
                if !calls.is_empty()
                    && !emit_resp_calls(
                        &mut stream_cell.borrow_mut(),
                        calls,
                        &mut tool_parser.next_call_idx,
                        &mut next_output_idx,
                        &mut emitted_calls,
                    )
                {
                    io_failed.set(true);
                    return false;
                }
                !stopped
            },
            || {
                if write_sse_keepalive(&mut stream_cell.borrow_mut()).is_err() {
                    io_failed.set(true);
                    return false;
                }
                true
            },
            || {
                if !peer_socket_alive(&stream_cell.borrow()) {
                    io_failed.set(true);
                    return false;
                }
                true
            },
        );
        let stream = stream_cell.into_inner();
        if io_failed.get() || (aborted && !hit_stop) {
            if aborted && !hit_stop && !io_failed.get() {
                let _ = write_anthropic_sse(stream, "error", "{\"type\":\"error\",\"message\":\"inference aborted (KV/resource limit)\"}");
            }
            state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        let hit_length = !hit_stop && comp_toks >= params.max_tokens;
        let ensure_msg_idx = |msg_idx: &mut Option<usize>, next_idx: &mut usize, s: &mut TcpStream| -> usize {
            if let Some(i) = *msg_idx {
                return i;
            }
            let i = *next_idx;
            *next_idx += 1;
            *msg_idx = Some(i);
            let m_added = format!(
                "{{\"type\":\"response.output_item.added\",\"output_index\":{i},\"item\":{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"in_progress\",\"content\":[]}}}}"
            );
            let _ = write_anthropic_sse(s, "response.output_item.added", &m_added);
            i
        };
        if in_think {
            let raw_t = think_dec.finish();
            let (t1, c1) = tool_parser.push_reasoning(&raw_t);
            let (t2, c2) = tool_parser.finish_with_length(hit_length);
            think_text.push_str(&t1);
            think_text.push_str(&t2);
            let mut all_c = c1;
            all_c.extend(c2);
            if !all_c.is_empty() {
                let _ = emit_resp_calls(stream, all_c, &mut tool_parser.next_call_idx, &mut next_output_idx, &mut emitted_calls);
            }
        } else {
            let mut tail = String::new();
            let dec_tail = ans_dec.finish();
            if !dec_tail.is_empty() && !hit_stop {
                let (e1, st1) = stop_flt.push(&dec_tail);
                if st1 { hit_stop = true; }
                tail.push_str(&e1);
            }
            tail.push_str(&stop_flt.finish());
            let (p1, c1) = tool_parser.push_content(&tail);
            let (p2, c2) = tool_parser.finish_with_length(hit_length);
            let rem = format!("{p1}{p2}");
            if !rem.is_empty() {
                let midx = ensure_msg_idx(&mut msg_output_idx, &mut next_output_idx, stream);
                full_text.push_str(&rem);
                let d_ev = format!(
                    "{{\"type\":\"response.output_text.delta\",\"item_id\":\"{item_id}\",\"output_index\":{midx},\"content_index\":0,\"delta\":\"{}\"}}",
                    json_escape(&rem)
                );
                let _ = write_anthropic_sse(stream, "response.output_text.delta", &d_ev);
            }
            let mut all_c = c1;
            all_c.extend(c2);
            if !all_c.is_empty() {
                let _ = emit_resp_calls(stream, all_c, &mut tool_parser.next_call_idx, &mut next_output_idx, &mut emitted_calls);
            }
        }
        if msg_output_idx.is_some() || emitted_calls.is_empty() {
            let midx = ensure_msg_idx(&mut msg_output_idx, &mut next_output_idx, stream);
            let done_txt = format!(
                "{{\"type\":\"response.output_text.done\",\"item_id\":\"{item_id}\",\"output_index\":{midx},\"content_index\":0,\"text\":\"{}\"}}",
                json_escape(&full_text)
            );
            let m_done = format!(
                "{{\"type\":\"response.output_item.done\",\"output_index\":{midx},\"item\":{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}}}",
                json_escape(&full_text)
            );
            let _ = write_anthropic_sse(stream, "response.output_text.done", &done_txt);
            let _ = write_anthropic_sse(stream, "response.output_item.done", &m_done);
        }
        // Build `output` array in exact streamed `output_index` order!
        let mut ordered_items: Vec<(usize, String)> = Vec::new();
        if let Some(midx) = msg_output_idx {
            ordered_items.push((
                midx,
                format!(
                    "{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}",
                    json_escape(&full_text)
                ),
            ));
        }
        for (out_idx, cid, c) in &emitted_calls {
            ordered_items.push((
                *out_idx,
                format!(
                    "{{\"id\":\"{call_prefix}_{cid}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{cid}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}",
                    json_escape(&c.name), json_escape(&c.arguments_json)
                ),
            ));
        }
        ordered_items.sort_by_key(|(oidx, _)| *oidx);
        let out_items: Vec<String> = ordered_items.into_iter().map(|(_, s)| s).collect();
        let (status_str, incomplete_details) =
            if !hit_stop && comp_toks >= params.max_tokens {
                ("incomplete", "{\"reason\":\"max_output_tokens\"}")
            } else {
                ("completed", "null")
            };
        let resp_json = format!(
            "{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{},\"status\":\"{status_str}\",\"incomplete_details\":{incomplete_details},\"model\":\"{model}\",\"output\":[{}],\"output_text\":\"{}\",\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":{comp_toks},\"total_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{cached_toks}}}}}}}",
            unix_ts(), out_items.join(","), json_escape(&full_text), prompt_len + comp_toks as usize
        );
        if let Some(mut stored_msgs) = clean_messages {
            let mut asst = ChatMessage::text("assistant", &full_text);
            if !think_text.is_empty() {
                asst.reasoning_content = Some(think_text);
            }
            if !emitted_calls.is_empty() {
                let calls_only: Vec<ParsedToolCall> = emitted_calls.iter().map(|(_, _, c)| c.clone()).collect();
                let dsml = format_dsml_parsed_calls(&calls_only);
                if !dsml.is_empty() {
                    asst.dsml_calls = Some(dsml);
                    asst.tool_call_ids = emitted_calls.iter().map(|(_, cid, _)| format!("{call_prefix}_{cid}")).collect();
                }
            }
            stored_msgs.push(asst);
            if let Ok(mut st) = state.response_store.lock() {
                st.insert(resp_id.clone(), resp_json.clone(), stored_msgs);
            }
        }
        let done_ev_name = if status_str == "incomplete" { "response.incomplete" } else { "response.completed" };
        let comp_ev = format!("{{\"type\":\"{done_ev_name}\",\"response\":{resp_json}}}");
        let _ = write_anthropic_sse(stream, done_ev_name, &comp_ev);
        state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
        return Ok(());
    }

    let mut think_text = String::new();
    let mut out_text = String::new();
    let mut think_dec = Utf8StreamDecoder::default();
    let mut ans_dec = Utf8StreamDecoder::default();
    let mut stop_flt = StopFilter::new(&params.stop);
    let mut hit_stop = false;
    let mut in_think = params.thinking;
    let (comp_toks, aborted) = run_generation(
        stream,
        state,
        lease,
        prompt_ids,
        vision_images,
        &params,
        sys_prefix_split_pos,
        false,
        |tok| {
            if tok == TOKEN_THINK_END {
                think_text.push_str(&think_dec.finish());
                in_think = false;
                return true;
            }
            let raw_b = state.tok.decode_token_bytes(tok);
            if in_think {
                think_text.push_str(&think_dec.push_bytes(&raw_b));
            } else {
                let piece = ans_dec.push_bytes(&raw_b);
                if !piece.is_empty() {
                    let (e, st) = stop_flt.push(&piece);
                    out_text.push_str(&e);
                    if st { hit_stop = true; return false; }
                }
            }
            true
        },
    );
    if aborted && !hit_stop {
        state.sched.metrics.requests_aborted.fetch_add(1, Ordering::Relaxed);
        return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":{\"message\":\"inference aborted\",\"type\":\"server_error\"}}");
    }
    think_text.push_str(&think_dec.finish());
    let dec_tail = ans_dec.finish();
    if !dec_tail.is_empty() && !hit_stop {
        let (e1, st1) = stop_flt.push(&dec_tail);
        if st1 { hit_stop = true; }
        out_text.push_str(&e1);
    }
    out_text.push_str(&stop_flt.finish());
    let cleaned_resp_out = strip_leading_dsml_closing_wrappers(&out_text).to_string();
    if cleaned_resp_out.len() != out_text.len() {
        out_text = cleaned_resp_out;
    }
    state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
    let mut out_items = Vec::new();
    let mut stored_calls: Vec<ParsedToolCall> = Vec::new();
    let final_txt;
    if has_tools {
        if !think_text.is_empty() {
            if let Some(rp) = parse_dsml_tool_calls(&think_text, &valid_tool_names)
                .or_else(|| parse_legacy_deepseek_tool_calls(&think_text, &valid_tool_names))
            {
                think_text = rp.residual_content.unwrap_or_default();
                stored_calls.extend(rp.calls);
            } else {
                think_text = strip_dsml_tool_blocks(&think_text);
            }
        }
        if let Some(parsed) = parse_model_tool_calls(&out_text, &valid_tool_names) {
            final_txt = parsed
                .residual_content
                .as_deref()
                .map(strip_leading_dsml_closing_wrappers)
                .unwrap_or("")
                .to_string();
            stored_calls.extend(parsed.calls);
        } else {
            final_txt = strip_dsml_tool_blocks(&out_text);
        }
        if !final_txt.is_empty() || stored_calls.is_empty() {
            out_items.push(format!(
                "{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}",
                json_escape(&final_txt)
            ));
        }
        for (idx, c) in stored_calls.iter().enumerate() {
            out_items.push(format!(
                "{{\"id\":\"{call_prefix}_{idx}\",\"type\":\"function_call\",\"call_id\":\"{call_prefix}_{idx}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}",
                json_escape(&c.name), json_escape(&c.arguments_json)
            ));
        }
    } else {
        think_text = strip_dsml_tool_blocks(&think_text);
        final_txt = strip_dsml_tool_blocks(&out_text);
        out_items.push(format!(
            "{{\"id\":\"{item_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"completed\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}",
            json_escape(&final_txt)
        ));
    }
    let (status_str, incomplete_details) =
        if !hit_stop && comp_toks >= params.max_tokens {
            ("incomplete", "{\"reason\":\"max_output_tokens\"}")
        } else {
            ("completed", "null")
        };
    let resp = format!(
        "{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{},\"status\":\"{status_str}\",\"incomplete_details\":{incomplete_details},\"model\":\"{model}\",\"output\":[{}],\"output_text\":\"{}\",\"usage\":{{\"input_tokens\":{prompt_len},\"output_tokens\":{comp_toks},\"total_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{cached_toks}}}}}}}",
        unix_ts(), out_items.join(","), json_escape(&final_txt), prompt_len + comp_toks as usize
    );
    if let Some(mut stored_msgs) = clean_messages {
        let mut asst = ChatMessage::text("assistant", &final_txt);
        if !think_text.is_empty() {
            asst.reasoning_content = Some(think_text);
        }
        if !stored_calls.is_empty() {
            let dsml = format_dsml_parsed_calls(&stored_calls);
            if !dsml.is_empty() {
                asst.dsml_calls = Some(dsml);
                asst.tool_call_ids = (0..stored_calls.len()).map(|i| format!("{call_prefix}_{i}")).collect();
            }
        }
        stored_msgs.push(asst);
        if let Ok(mut st) = state.response_store.lock() {
            st.insert(resp_id, resp.clone(), stored_msgs);
        }
    }
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_responses_get(stream: &mut TcpStream, state: &AppState, resp_id: &str) -> std::io::Result<()> {
    let found = state.response_store.lock().ok().and_then(|mut s| s.get_json(resp_id));
    if let Some(json) = found {
        send_http(stream, "200 OK", "application/json", &json)
    } else {
        let err = format!(
            "{{\"error\":{{\"message\":\"Response '{}' not found\",\"type\":\"invalid_request_error\",\"code\":\"response_not_found\"}}}}",
            json_escape(resp_id)
        );
        send_http(stream, "404 Not Found", "application/json", &err)
    }
}

fn handle_responses_delete(stream: &mut TcpStream, state: &AppState, resp_id: &str) -> std::io::Result<()> {
    let deleted = state.response_store.lock().ok().map(|mut s| s.delete(resp_id)).unwrap_or(false);
    if deleted {
        let body = format!("{{\"id\":\"{}\",\"object\":\"response\",\"deleted\":true}}", json_escape(resp_id));
        send_http(stream, "200 OK", "application/json", &body)
    } else {
        let err = format!(
            "{{\"error\":{{\"message\":\"Response '{}' not found\",\"type\":\"invalid_request_error\",\"code\":\"response_not_found\"}}}}",
            json_escape(resp_id)
        );
        send_http(stream, "404 Not Found", "application/json", &err)
    }
}

fn handle_anthropic_count_tokens(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"invalid json\"}}",
        );
    };
    if let Err(res) = resolve_model_anthropic(stream, state, &val) {
        return res;
    }
    let mut messages = match parse_anthropic_messages(&val, state.has_vision) {
        Ok(m) => m,
        Err(e) => {
            let err_body = format!(
                "{{\"type\":\"error\",\"error\":{{\"type\":\"invalid_request_error\",\"message\":\"{}\"}}}}",
                json_escape(&e)
            );
            return send_http(stream, "400 Bad Request", "application/json", &err_body);
        }
    };
    let _ = configure_tools_for_request(&val, &mut messages);
    let (params, effort_str) = extract_sampling(&val, state, false);
    apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
    let (prompt_ids, _) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
    let resp = format!("{{\"input_tokens\":{}}}", prompt_ids.len());
    send_http(stream, "200 OK", "application/json", &resp)
}

/// `POST /v1/nll` — Exact 129,280-vocab FP64 LogSumExp NLL / Perplexity verification endpoint.
/// Supports both `decode_ref: true` (pure M=1 sequential native decode gold reference) and
/// `decode_ref: false` (production chunked SP=4/TP=4 prefill) so precision deltas (`ΔNLL`) are 100% auditable!
fn handle_nll(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let prompt_ids: Vec<i32> = if let Some(arr) = val.get("prompt_ids").and_then(|v| v.as_arr()) {
        arr.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect()
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        state.tok.encode(p, true)
    } else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing prompt or prompt_ids\"}");
    };
    let cont_ids: Vec<i32> = if let Some(arr) = val.get("continuation_ids").and_then(|v| v.as_arr()) {
        arr.iter().filter_map(|x| x.as_i64().map(|n| n as i32)).collect()
    } else if let Some(c) = val.get("continuation").and_then(|v| v.as_str()) {
        state.tok.encode(c, false)
    } else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing continuation or continuation_ids\"}");
    };
    if prompt_ids.is_empty() || cont_ids.is_empty() {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"prompt and continuation must be non-empty\"}");
    }
    let vocab_limit = state.tok.vocab_size() as i32;
    if prompt_ids.iter().chain(cont_ids.iter()).any(|&id| id < 0 || id >= vocab_limit) {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"prompt_ids or continuation_ids contain out-of-range token id\"}");
    }
    let decode_ref = val.get("decode_ref").and_then(|v| v.as_bool()).unwrap_or(false);
    let use_ced = val.get("ced").and_then(|v| v.as_bool()).unwrap_or(true);
    let Some(ref gpu_tx) = state.gpu_tx else {
        return send_http(stream, "503 Service Unavailable", "application/json", "{\"error\":\"live GPU cluster required\"}");
    };
    let (mut params, _) = extract_sampling(&val, state, false);
    params.max_tokens = (cont_ids.len() + 16) as u32;
    // Use unique non-matching sentinel token ids so acquire_slot_ex allocates 100% private cold KV pages (0 prefix-cache mutation!)
    let mut cold_alloc = vec![-1i32; prompt_ids.len() + cont_ids.len()];
    cold_alloc[0] = -999_999;
    let lease = match state.sched.acquire_slot_ex(&params, &cold_alloc, false) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::EvalNll {
            lease,
            prompt_ids,
            cont_ids,
            decode_ref,
            use_ced,
            reply_tx,
        })
        .is_err()
    {
        return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"gpu channel closed\"}");
    }
    match reply_rx.recv_timeout(Duration::from_secs(900)) {
        Ok(Ok(r)) => {
            let resp = format!(
                "{{\"prompt_tokens\":{},\"cont_tokens\":{},\"decode_ref\":{},\"ced\":{},\"prefill_ms\":{:.2},\"prefill_tok_s\":{:.1},\"mean_nll\":{:.6},\"ppl\":{:.6},\"first_tok_nll\":{:.6},\"top1_acc\":{:.6},\"first_pred_id\":{},\"first_target_id\":{}}}",
                r.prompt_tokens,
                r.cont_tokens,
                r.decode_ref,
                r.use_ced,
                r.prefill_ms,
                r.prefill_tok_s,
                r.mean_nll,
                r.ppl,
                r.first_tok_nll,
                r.top1_acc,
                r.first_pred_id,
                r.first_target_id
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Ok(Err(e)) => {
            let resp = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            send_http(stream, "500 Internal Server Error", "application/json", &resp)
        }
        Err(_) => send_http(stream, "504 Gateway Timeout", "application/json", "{\"error\":\"nll eval timeout\"}"),
    }
}

fn encode_base64_std(data: &[u8]) -> String {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
    let mut i = 0usize;
    while i + 3 <= data.len() {
        let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8) | (data[i + 2] as u32);
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(TBL[((n >> 6) & 63) as usize] as char);
        out.push(TBL[(n & 63) as usize] as char);
        i += 3;
    }
    match data.len() - i {
        1 => {
            let n = (data[i] as u32) << 16;
            out.push(TBL[((n >> 18) & 63) as usize] as char);
            out.push(TBL[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((data[i] as u32) << 16) | ((data[i + 1] as u32) << 8);
            out.push(TBL[((n >> 18) & 63) as usize] as char);
            out.push(TBL[((n >> 12) & 63) as usize] as char);
            out.push(TBL[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// `POST /v1/probe/hidden` — Captures exact `[40, 5120]` last-token 4-stream mean residual
/// activations on the unmodified base model for analytical LoRA/GLP subspace baking.
fn handle_probe_hidden(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let (mut params, effort_str) = extract_sampling(&val, state, default_chat_thinking());
    let prompt_ids: Vec<i32> = if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        let mut messages = Vec::with_capacity(arr.len());
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("").to_string();
            messages.push(ChatMessage::text(&role, &content));
        }
        if messages.is_empty() {
            return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"messages must be non-empty\"}");
        }
        apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut messages);
        let (ids, _) = state.tok.apply_chat_template_multimodal(&messages, params.thinking);
        ids
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        state.tok.encode(p, true)
    } else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing messages or prompt\"}");
    };
    if prompt_ids.is_empty() || prompt_ids.len() > 512 {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":\"probe prompt length must be in 1..=512 tokens\"}",
        );
    }
    let Some(ref gpu_tx) = state.gpu_tx else {
        return send_http(stream, "503 Service Unavailable", "application/json", "{\"error\":\"live GPU cluster required\"}");
    };
    params.max_tokens = 1;
    let mut cold_alloc = vec![-1i32; prompt_ids.len()];
    cold_alloc[0] = -999_998;
    let lease = match state.sched.acquire_slot_ex(&params, &cold_alloc, false) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let plen = prompt_ids.len();
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::ProbeHidden {
            lease,
            prompt_ids,
            reply_tx,
        })
        .is_err()
    {
        return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"gpu channel closed\"}");
    }
    match reply_rx.recv_timeout(Duration::from_secs(120)) {
        Ok(Ok(vec_f32)) => {
            let mut bytes = Vec::with_capacity(vec_f32.len() * 4);
            for v in &vec_f32 {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let b64 = encode_base64_std(&bytes);
            let resp = format!(
                "{{\"layers\":40,\"hidden_dim\":5120,\"prompt_tokens\":{plen},\"hidden_f32_b64\":\"{b64}\"}}"
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Ok(Err(e)) => {
            let resp = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            send_http(stream, "500 Internal Server Error", "application/json", &resp)
        }
        Err(_) => send_http(stream, "504 Gateway Timeout", "application/json", "{\"error\":\"probe_hidden timeout\"}"),
    }
}

/// Maps state-pin admission errors to clean HTTP statuses:
/// malformed requests -> 400, unknown state -> 404, pinned-state budget / handle-cap / KV
/// capacity rejection -> 503 (never 500 or a panic for budget exhaustion).
fn state_pin_http_status(err: &StatePinError) -> &'static str {
    match err {
        StatePinError::InvalidRequest(_) => "400 Bad Request",
        StatePinError::NotFound(_) => "404 Not Found",
        StatePinError::StateExceedsBudget { .. }
        | StatePinError::BudgetExhausted { .. }
        | StatePinError::TooManyHandles { .. }
        | StatePinError::KvPool(_) => "503 Service Unavailable",
    }
}

fn send_state_pin_error(stream: &mut TcpStream, err: &StatePinError) -> std::io::Result<()> {
    let status = state_pin_http_status(err);
    let msg = format!("{{\"error\":\"{}\"}}", json_escape(&err.to_string()));
    send_http(stream, status, "application/json", &msg)
}

/// `POST /v1/state/snapshot` — prefills prompt (aligned to 128-tok prefix blocks),
/// commits GPU KV + SWA-128 into `prefix_cache` (`share_to_prefix_cache` dual-write!),
/// pins a resident `state_id`, and optionally persists immediately to 4-node parallel NVMe.
fn handle_state_snapshot(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let t0 = Instant::now();
    let mut messages = Vec::new();
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let content = extract_content_text(m.get("content"));
            messages.push(ChatMessage::text(role, content));
        }
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        messages.push(ChatMessage::text("user", p));
    } else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing messages or prompt\"}");
    }
    let (params, _) = extract_sampling(&val, state, false);
    let (mut prompt_ids, _) = state.tok.apply_chat_template_multimodal(&messages, false);
    let n_blocks = prompt_ids.len() / PREFIX_BLOCK_TOKENS;
    if n_blocks == 0 {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":\"state snapshot requires at least 128 prompt tokens (1 prefix block)\"}",
        );
    }
    let aligned_len = n_blocks * PREFIX_BLOCK_TOKENS;
    let aligned_tokens = prompt_ids[..aligned_len].to_vec();
    // Fail fast before acquiring a slot / running prefill if this single state can never fit the
    // pinned-state budget (budget rejection -> clean 503, no GPU work or pin leak).
    if let Err(e) = state.sched.precheck_state_pin_budget(aligned_len) {
        return send_state_pin_error(stream, &e);
    }
    // Trim cleanly to `aligned_len + 1` so `prefix_target == aligned_len` with zero wasted tail tokens!
    if prompt_ids.len() > aligned_len {
        prompt_ids.truncate(aligned_len + 1);
    } else {
        prompt_ids.push(tokenizer::TOK_BOS);
    }
    let lease = match state.sched.acquire_slot_ex(&params, &prompt_ids, true) {
        Ok(l) => l,
        Err(e) => return send_acquire_error_openai(stream, e),
    };
    let Some(ref gpu_tx) = state.gpu_tx else {
        return send_http(stream, "503 Service Unavailable", "application/json", "{\"error\":\"live GPU cluster required\"}");
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
    let (out_tx, out_rx) = mpsc::channel();
    let job = GpuJob {
        lease,
        prompt_ids,
        vision_images: Vec::new(),
        max_tokens: 0,
        sample_cfg: SlotSampleCfg::default(),
        cancel,
        out_tx,
        json_fsm: None,
        prefill_only_state: true,
        plugin: PluginBinding::default(),
        has_tools: false,
        ignore_eos: false,
        sys_prefix_split_pos: 0,
        priority: RequestPriority::Interactive,
        loop_guard: true,
    };
    if gpu_tx.send(GpuCommand::Infer(job)).is_err() {
        return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"gpu channel closed\"}");
    }
    let prefix_hashes = match out_rx.recv_timeout(Duration::from_secs(300)) {
        Ok(GpuTokenEvent::StateReady(h)) => h,
        _ => {
            return send_http(
                stream,
                "500 Internal Server Error",
                "application/json",
                "{\"error\":\"state snapshot prefill failed\"}",
            );
        }
    };
    let (state_id, n_toks, swa_snap_id) = match state.sched.register_state_from_prefix(prefix_hashes, aligned_tokens) {
        Ok(x) => x,
        Err(e) => return send_state_pin_error(stream, &e),
    };
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut persisted_bytes = 0u64;
    let mut persist_ms = 0.0f64;
    let mut persisted_hmac: Option<String> = None;
    if let Some(pname) = val.get("persist_name").and_then(|v| v.as_str()) {
        let tenant_id = val
            .get("tenant_id")
            .or_else(|| val.get("cache_salt"))
            .or_else(|| val.get("repo_id"))
            .and_then(|v| v.as_str());
        let ts = Instant::now();
        match persist_resident_state_to_nvme(state, &state_id, pname, tenant_id) {
            Ok((b, mac_opt)) => {
                persisted_bytes = b;
                persist_ms = ts.elapsed().as_secs_f64() * 1e3;
                persisted_hmac = mac_opt;
            }
            Err(e) => {
                let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                return send_http(stream, "500 Internal Server Error", "application/json", &msg);
            }
        }
    }
    let mac_j = persisted_hmac
        .as_deref()
        .map(|m| format!(",\"tenant_hmac_sha256\":\"{m}\""))
        .unwrap_or_default();
    let resp = format!(
        "{{\"state_id\":\"{}\",\"tokens\":{},\"blocks\":{},\"swa_snap_id\":{},\"shared_to_prefix_cache\":true,\"prefill_ms\":{:.2},\"persisted_bytes\":{},\"persist_ms\":{:.2}{mac_j}}}",
        json_escape(&state_id),
        n_toks,
        n_toks / PREFIX_BLOCK_TOKENS,
        swa_snap_id.unwrap_or(-1),
        prefill_ms,
        persisted_bytes,
        persist_ms
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn dispatch_state_save_command(
    mut export_lease: crate::scheduler::StateExportLease,
    gpu_tx: &std::sync::mpsc::Sender<GpuCommand>,
    snap_name: &str,
    timeout: Duration,
) -> Result<(Vec<i32>, u64), String> {
    let (reply_tx, reply_rx) = mpsc::channel();
    gpu_tx
        .send(GpuCommand::StateSave {
            snap_name: snap_name.to_string(),
            slot: -1,
            snap_id: export_lease.snap_id,
            page_tables: export_lease.page_tables.clone(),
            reply_tx,
        })
        .map_err(|_| "gpu coordinator channel closed".to_string())?;
    let total_bytes = match reply_rx.recv_timeout(timeout) {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => return Err(e),
        Err(_) => {
            // Keep physical KV pages and swa_snap_id pinned until GPU worker completes StateSave.
            std::thread::spawn(move || {
                let _pinned_guard = export_lease;
                let _ = reply_rx.recv();
            });
            return Err("4-node state save timeout".to_string());
        }
    };
    let tokens = std::mem::take(&mut export_lease.tokens);
    drop(export_lease);
    Ok((tokens, total_bytes))
}

fn state_hmac_secret_key() -> &'static [u8] {
    static KEY: OnceLock<Vec<u8>> = OnceLock::new();
    KEY.get_or_init(|| {
        if let Ok(s) = std::env::var("WENFENG_STATE_HMAC_KEY") {
            if !s.is_empty() {
                return s.into_bytes();
            }
        }
        // Generate an ephemeral CSPRNG 32-byte key from OS entropy (never a hardcoded repo literal!)
        let mut buf = [0u8; 32];
        let mut ok = false;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            use std::io::Read;
            if f.read_exact(&mut buf).is_ok() {
                ok = true;
            }
        }
        if !ok {
            let seed = format!(
                "{}:{}:{}",
                std::process::id(),
                unix_ts(),
                Instant::now().elapsed().as_nanos()
            );
            buf = swarm_ctrl::sha256_bytes(seed.as_bytes());
        }
        eprintln!(
            "[WenFeng Security] WENFENG_STATE_HMAC_KEY unset; using ephemeral process HMAC key (set WENFENG_STATE_HMAC_KEY for cross-restart tenant snapshots)."
        );
        buf.to_vec()
    })
}

fn state_hmac_env_configured() -> bool {
    std::env::var("WENFENG_STATE_HMAC_KEY")
        .ok()
        .map(|s| !s.is_empty())
        .unwrap_or(false)
}

fn compute_state_tenant_hmac(
    snap_name: &str,
    model_name: &str,
    tokens_sha256: &str,
    tenant_id: &str,
) -> (String, String) {
    let tid_sha = sha256_hex(tenant_id.as_bytes());
    let payload = format!("WFST2|{snap_name}|{model_name}|{tokens_sha256}|{tid_sha}");
    let mac = hmac_sha256_hex(state_hmac_secret_key(), payload.as_bytes());
    (tid_sha, mac)
}

fn persist_resident_state_to_nvme(
    state: &AppState,
    state_id: &str,
    snap_name: &str,
    tenant_id: Option<&str>,
) -> Result<(u64, Option<String>), String> {
    validate_snapshot_name(snap_name)?;
    let export_lease = state.sched.get_state_export_lease(state_id)?;
    let Some(ref gpu_tx) = state.gpu_tx else {
        return Err("live GPU cluster required".into());
    };
    let (tokens, total_bytes) =
        dispatch_state_save_command(export_lease, gpu_tx, snap_name, Duration::from_secs(120))?;
    // Write Rank 0 manifest.json + tokens.bin atomically
    let dir = format!("{}/{snap_name}", default_state_snapshot_dir());
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
    let mut tok_bytes = Vec::with_capacity(tokens.len() * 4);
    for &t in &tokens {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let tok_tmp = format!("{dir}/tokens.bin.tmp");
    let tok_final = format!("{dir}/tokens.bin");
    std::fs::write(&tok_tmp, &tok_bytes).map_err(|e| format!("write {tok_tmp}: {e}"))?;
    std::fs::rename(&tok_tmp, &tok_final).map_err(|e| format!("rename {tok_final}: {e}"))?;
    let tokens_sha256 = sha256_hex(&tok_bytes);
    let (tenant_fields, returned_hmac) = if let Some(tid) = tenant_id.filter(|s| !s.is_empty()) {
        let (tid_sha, mac) =
            compute_state_tenant_hmac(snap_name, &state.sched.cfg.model_name, &tokens_sha256, tid);
        (
            format!(",\"tenant_id_sha256\":\"{tid_sha}\",\"tenant_hmac_sha256\":\"{mac}\""),
            Some(mac),
        )
    } else {
        (String::new(), None)
    };
    let manifest = format!(
        "{{\"name\":\"{}\",\"model\":\"{}\",\"tokens\":{},\"blocks\":{},\"cluster_bytes\":{},\"tokens_sha256\":\"{}\"{},\"created_ts\":{}}}",
        json_escape(snap_name),
        json_escape(&state.sched.cfg.model_name),
        tokens.len(),
        tokens.len() / PREFIX_BLOCK_TOKENS,
        total_bytes,
        tokens_sha256,
        tenant_fields,
        unix_ts()
    );
    let man_tmp = format!("{dir}/manifest.json.tmp");
    let man_final = format!("{dir}/manifest.json");
    std::fs::write(&man_tmp, manifest.as_bytes()).map_err(|e| format!("write {man_tmp}: {e}"))?;
    std::fs::rename(&man_tmp, &man_final).map_err(|e| format!("rename {man_final}: {e}"))?;
    Ok((total_bytes, returned_hmac))
}

fn handle_state_save(stream: &mut TcpStream, state: &AppState, state_id: &str, body: &str) -> std::io::Result<()> {
    let val = parse_json(body).unwrap_or(JsonVal::Null);
    let snap_name = val
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or(state_id);
    let tenant_id = val
        .get("tenant_id")
        .or_else(|| val.get("cache_salt"))
        .or_else(|| val.get("repo_id"))
        .and_then(|v| v.as_str());
    let t0 = Instant::now();
    match persist_resident_state_to_nvme(state, state_id, snap_name, tenant_id) {
        Ok((total_bytes, mac_opt)) => {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let mac_j = mac_opt
                .as_deref()
                .map(|m| format!(",\"tenant_hmac_sha256\":\"{m}\""))
                .unwrap_or_default();
            let resp = format!(
                "{{\"state_id\":\"{}\",\"name\":\"{}\",\"cluster_bytes\":{},\"save_ms\":{:.2}{mac_j}}}",
                json_escape(state_id),
                json_escape(snap_name),
                total_bytes,
                ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            send_http(stream, "400 Bad Request", "application/json", &msg)
        }
    }
}

fn handle_state_load(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(snap_name) = val.get("name").and_then(|v| v.as_str()) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing snapshot name\"}");
    };
    if let Err(e) = validate_snapshot_name(snap_name) {
        let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
        return send_http(stream, "400 Bad Request", "application/json", &msg);
    }
    let req_tenant = val
        .get("tenant_id")
        .or_else(|| val.get("cache_salt"))
        .or_else(|| val.get("repo_id"))
        .and_then(|v| v.as_str());
    let t0 = Instant::now();
    let dir = format!("{}/{snap_name}", default_state_snapshot_dir());
    let tok_raw = match std::fs::read(format!("{dir}/tokens.bin")) {
        Ok(b) if !b.is_empty() && (b.len() % (PREFIX_BLOCK_TOKENS * 4) == 0) => b,
        Ok(_) => return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid tokens.bin length\"}"),
        Err(e) => {
            let msg = format!("{{\"error\":\"snapshot not found: {}\"}}", json_escape(&e.to_string()));
            return send_http(stream, "404 Not Found", "application/json", &msg);
        }
    };
    // Strictly fail-closed RFC 2104 HMAC-SHA256 tenant isolation & manifest integrity check:
    // Missing/corrupt manifest.json or missing tokens_sha256 ALWAYS rejects with 403 Forbidden.
    let man_str = match std::fs::read_to_string(format!("{dir}/manifest.json")) {
        Ok(s) => s,
        Err(_) => {
            return send_http(
                stream,
                "403 Forbidden",
                "application/json",
                "{\"error\":\"snapshot manifest.json missing (fail-closed integrity check)\"}",
            );
        }
    };
    let Ok(man_val) = parse_json(&man_str) else {
        return send_http(
            stream,
            "403 Forbidden",
            "application/json",
            "{\"error\":\"snapshot manifest.json malformed (fail-closed integrity check)\"}",
        );
    };
    let actual_tok_sha = sha256_hex(&tok_raw);
    let Some(exp_tok_sha) = man_val.get("tokens_sha256").and_then(|v| v.as_str()) else {
        return send_http(
            stream,
            "403 Forbidden",
            "application/json",
            "{\"error\":\"snapshot manifest missing tokens_sha256\"}",
        );
    };
    if !ct_eq_bytes(actual_tok_sha.as_bytes(), exp_tok_sha.as_bytes()) {
        return send_http(
            stream,
            "403 Forbidden",
            "application/json",
            "{\"error\":\"snapshot tokens_sha256 integrity mismatch\"}",
        );
    }
    let man_model = man_val
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or(&state.sched.cfg.model_name);
    let exp_hmac_opt = man_val.get("tenant_hmac_sha256").and_then(|v| v.as_str());
    let req_tid_clean = req_tenant.filter(|s| !s.is_empty());
    if exp_hmac_opt.is_some() || req_tid_clean.is_some() || state_hmac_env_configured() {
        let Some(exp_hmac) = exp_hmac_opt else {
            return send_http(
                stream,
                "403 Forbidden",
                "application/json",
                "{\"error\":\"snapshot lacks tenant_hmac_sha256 (fail-closed isolation)\"}",
            );
        };
        let Some(tid) = req_tid_clean else {
            return send_http(
                stream,
                "403 Forbidden",
                "application/json",
                "{\"error\":\"tenant_id required for HMAC-isolated snapshot\"}",
            );
        };
        let (got_tid_sha, got_hmac) =
            compute_state_tenant_hmac(snap_name, man_model, &actual_tok_sha, tid);
        let tid_ok = man_val
            .get("tenant_id_sha256")
            .and_then(|v| v.as_str())
            .map(|exp_tid| ct_eq_bytes(got_tid_sha.as_bytes(), exp_tid.as_bytes()))
            .unwrap_or(false);
        if !tid_ok || !ct_eq_bytes(got_hmac.as_bytes(), exp_hmac.as_bytes()) {
            return send_http(
                stream,
                "403 Forbidden",
                "application/json",
                "{\"error\":\"cross-tenant HMAC-SHA256 isolation verification failed\"}",
            );
        }
    }
    let tokens: Vec<i32> = tok_raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let n_blocks = tokens.len() / PREFIX_BLOCK_TOKENS;
    // Budget pre-flight: reject a single over-budget snapshot with a clean 503 *before*
    // allocating imported pages or interrupting the GPU cluster with a state load.
    if let Err(e) = state.sched.precheck_state_pin_budget(tokens.len()) {
        return send_state_pin_error(stream, &e);
    }
    let (pts, snap_id) = match state.sched.alloc_import_state_pages(n_blocks) {
        Ok(x) => x,
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            return send_http(stream, "503 Service Unavailable", "application/json", &msg);
        }
    };
    let Some(ref gpu_tx) = state.gpu_tx else {
        state.sched.abort_import_state_pages(&pts, snap_id);
        return send_http(stream, "503 Service Unavailable", "application/json", "{\"error\":\"live GPU cluster required\"}");
    };
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::StateLoad {
            snap_name: snap_name.to_string(),
            slot: -1,
            snap_id,
            page_tables: pts.clone(),
            reply_tx,
        })
        .is_err()
    {
        state.sched.abort_import_state_pages(&pts, snap_id);
        return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"gpu channel closed\"}");
    }
    let total_bytes = match reply_rx.recv_timeout(Duration::from_secs(120)) {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => {
            state.sched.abort_import_state_pages(&pts, snap_id);
            let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            return send_http(stream, "500 Internal Server Error", "application/json", &msg);
        }
        Err(_) => {
            // Do NOT abort/free KV pages while GpuCommand::StateLoad may still be queued or running on GPU
            // (avoids UAF race on pages/snap_id); spawn a tiny reaper to release pages once the worker finishes.
            let kv_pool_c = Arc::clone(&state.sched.kv_pool);
            let pts_c = pts;
            std::thread::spawn(move || {
                let _ = reply_rx.recv();
                kv_pool_c.lock().unwrap().abort_import_pages(&pts_c, snap_id);
            });
            return send_http(stream, "504 Gateway Timeout", "application/json", "{\"error\":\"4-node state load timeout\"}");
        }
    };
    let (state_id, n_toks) = match state.sched.commit_imported_state(tokens, &pts, snap_id, true) {
        Ok(x) => x,
        // `commit_imported_state` reclaims imported pages/snap on budget/handle rejection, so a
        // clean 503 is returned with zero leaked pinned or imported KV pages.
        Err(e) => return send_state_pin_error(stream, &e),
    };
    let reload_ms = t0.elapsed().as_secs_f64() * 1e3;
    let resp = format!(
        "{{\"state_id\":\"{}\",\"name\":\"{}\",\"tokens\":{},\"blocks\":{},\"cluster_bytes\":{},\"shared_to_prefix_cache\":true,\"reload_ms\":{:.2}}}",
        json_escape(&state_id),
        json_escape(snap_name),
        n_toks,
        n_toks / PREFIX_BLOCK_TOKENS,
        total_bytes,
        reload_ms
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_state_saved(stream: &mut TcpStream) -> std::io::Result<()> {
    let base = default_state_snapshot_dir();
    let mut items = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&base) {
        for ent in rd.flatten() {
            let p = ent.path().join("manifest.json");
            if let Ok(raw) = std::fs::read_to_string(&p) {
                if let Ok(v) = parse_json(&raw) {
                    let name = v.get("name").and_then(|x| x.as_str()).unwrap_or("");
                    let model = v.get("model").and_then(|x| x.as_str()).unwrap_or("");
                    let tokens = v.get("tokens").and_then(|x| x.as_i64()).unwrap_or(0);
                    let blocks = v.get("blocks").and_then(|x| x.as_i64()).unwrap_or(0);
                    let cluster_bytes = v.get("cluster_bytes").and_then(|x| x.as_i64()).unwrap_or(0);
                    let created_ts = v.get("created_ts").and_then(|x| x.as_i64()).unwrap_or(0);
                    let tenant_isolated = v.get("tenant_hmac_sha256").and_then(|x| x.as_str()).is_some();
                    items.push(format!(
                        "{{\"name\":\"{}\",\"model\":\"{}\",\"tokens\":{},\"blocks\":{},\"cluster_bytes\":{},\"tenant_isolated\":{},\"created_ts\":{}}}",
                        json_escape(name),
                        json_escape(model),
                        tokens,
                        blocks,
                        cluster_bytes,
                        tenant_isolated,
                        created_ts
                    ));
                }
            }
        }
    }
    let resp = format!("{{\"snapshots\":[{}]}}", items.join(","));
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_state_fork(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(src_id) = val.get("state_id").and_then(|v| v.as_str()) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing state_id\"}");
    };
    match state.sched.fork_state(src_id) {
        Ok((new_id, n_toks, fork_ms)) => {
            let resp = format!(
                "{{\"state_id\":\"{}\",\"parent_state_id\":\"{}\",\"tokens\":{},\"fork_ms\":{:.3}}}",
                json_escape(&new_id),
                json_escape(src_id),
                n_toks,
                fork_ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            send_state_pin_error(stream, &e)
        }
    }
}

fn handle_state_unload(stream: &mut TcpStream, state: &AppState, state_id_arg: Option<&str>, body: &str) -> std::io::Result<()> {
    let sid = if let Some(s) = state_id_arg {
        s.to_string()
    } else {
        let Ok(val) = parse_json(body) else {
            return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
        };
        let Some(s) = val.get("state_id").and_then(|v| v.as_str()) else {
            return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing state_id\"}");
        };
        s.to_string()
    };
    if sid.is_empty() {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"empty state_id\"}");
    }
    match state.sched.unload_state(&sid) {
        Ok(n_toks) => {
            let resp = format!(
                "{{\"status\":\"unloaded\",\"state_id\":\"{}\",\"unpinned_tokens\":{}}}",
                json_escape(&sid),
                n_toks
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            send_http(stream, "404 Not Found", "application/json", &msg)
        }
    }
}

fn load_lora_into_state(
    state: &AppState,
    name: &str,
    path: &str,
    scale_override: Option<f32>,
) -> Result<(scheduler::LoraMeta, f64), String> {
    load_lora_into_state_with_clamp(state, name, path, scale_override, None)
}

fn load_lora_into_state_with_clamp(
    state: &AppState,
    name: &str,
    path: &str,
    scale_override: Option<f32>,
    max_fro_norm: Option<f32>,
) -> Result<(scheduler::LoraMeta, f64), String> {
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let safe_path = validate_plugin_path_allowed(path)?;
    let t0 = Instant::now();
    let bundle = load_peft_lora_dir_with_clamp(name, &safe_path, scale_override, max_fro_norm)?;
    let adapter_id = {
        let reg = state.plugins.lock().unwrap();
        reg.alloc_lora_slot(name)?
    };
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        gpu_tx
            .send(GpuCommand::LoadLora {
                adapter_id,
                bundle: bundle.clone(),
                reply_tx,
            })
            .map_err(|_| "gpu coordinator channel closed".to_string())?;
        reply_rx
            .recv_timeout(Duration::from_secs(120))
            .map_err(|_| "4-node LoRA hot-load timeout".to_string())??;
    }
    let meta = state.plugins.lock().unwrap().register_lora(adapter_id, &bundle);
    Ok((meta, t0.elapsed().as_secs_f64() * 1e3))
}

fn load_glp_into_state(
    state: &AppState,
    name: &str,
    path: &str,
    alpha_override: Option<f32>,
) -> Result<(scheduler::GlpMeta, f64), String> {
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let safe_path = validate_plugin_path_allowed(path)?;
    let t0 = Instant::now();
    let bundle = load_glp_safetensors(name, &safe_path, alpha_override)?;
    let eff_alpha = alpha_override.unwrap_or(bundle.default_alpha);
    let profile_id = {
        let reg = state.plugins.lock().unwrap();
        reg.alloc_glp_slot(name)?
    };
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        gpu_tx
            .send(GpuCommand::LoadGlp {
                profile_id,
                bundle: bundle.clone(),
                reply_tx,
            })
            .map_err(|_| "gpu coordinator channel closed".to_string())?;
        reply_rx
            .recv_timeout(Duration::from_secs(60))
            .map_err(|_| "4-node GLP hot-load timeout".to_string())??;
    }
    let meta = state.plugins.lock().unwrap().register_glp(profile_id, &bundle, eff_alpha);
    Ok((meta, t0.elapsed().as_secs_f64() * 1e3))
}

/// Computes exact 0-ULP per-token logprob confidence audit for a completed reply.
/// On live GPU, reuses the already-resident Radix KV prefix cache via `GpuCommand::EvalPromptLogprobs`
/// so only the generated answer tokens are scored (~20–50ms) with ZERO impact on hot decode CUDA graphs.
fn compute_confidence_audit_for_reply(
    state: &AppState,
    prompt_ids: &[i32],
    gen_tokens: &[i32],
    plugin: PluginBinding,
) -> Option<ConfidenceAuditSummary> {
    if gen_tokens.is_empty() {
        return None;
    }
    let Some(ref gpu_tx) = state.gpu_tx else {
        // Deterministic synthetic audit in --dry-verify mode for end-to-end protocol testing.
        let lps: Vec<Option<f64>> = gen_tokens
            .iter()
            .enumerate()
            .map(|(i, _)| Some(if i % 5 == 3 { -1.8 } else { -0.05 }))
            .collect();
        return Some(build_confidence_audit(gen_tokens, &lps, 0.25, 8, |sl| {
            let mut b = Vec::new();
            for &t in sl {
                b.extend_from_slice(&state.tok.decode_token_bytes(t));
            }
            String::from_utf8_lossy(&b).into_owned()
        }));
    };
    let mut full = Vec::with_capacity(prompt_ids.len() + gen_tokens.len());
    full.extend_from_slice(prompt_ids);
    full.extend_from_slice(gen_tokens);
    let sp = SamplingParams::normalized(
        0.0,
        1.0,
        0,
        None,
        1,
        false,
        None,
        None,
        Vec::new(),
        &state.sched.cfg.guard_cfg,
    );
    let lease = state.sched.acquire_slot_tagged(&sp, &full, true, plugin).ok()?;
    let (reply_tx, reply_rx) = mpsc::channel();
    if gpu_tx
        .send(GpuCommand::EvalPromptLogprobs {
            lease,
            prompt_ids: full,
            plugin,
            reply_tx,
        })
        .is_err()
    {
        return None;
    }
    let (all_lps, _, _) = reply_rx.recv_timeout(Duration::from_secs(60)).ok()?.ok()?;
    let start = prompt_ids.len().min(all_lps.len());
    let gen_lps = &all_lps[start..];
    Some(build_confidence_audit(gen_tokens, gen_lps, 0.25, 8, |sl| {
        let mut b = Vec::new();
        for &t in sl {
            b.extend_from_slice(&state.tok.decode_token_bytes(t));
        }
        String::from_utf8_lossy(&b).into_owned()
    }))
}

fn parse_routing_meta_from_json(val: &JsonVal) -> Option<PluginRoutingMeta> {
    let src = val.get("routing").unwrap_or(val);
    let desc = src.get("description").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let triggers: Vec<String> = src
        .get("triggers")
        .and_then(|v| v.as_arr())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .filter(|s| !s.trim().is_empty())
                .collect()
        })
        .unwrap_or_default();
    let do_not_use_for: Vec<String> = src
        .get("do_not_use_for")
        .and_then(|v| v.as_arr())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .filter(|s| !s.trim().is_empty())
                .collect()
        })
        .unwrap_or_default();
    if desc.is_empty() && triggers.is_empty() && do_not_use_for.is_empty() {
        None
    } else {
        Some(PluginRoutingMeta {
            description: desc,
            triggers,
            do_not_use_for,
        })
    }
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(v);
            }
        }
    }
    None
}

/// `GET /v1/events` — Real-time SSE telemetry stream (`?history=N`, `?once=1` for JSON snapshot).
fn handle_events_sse(stream: &mut TcpStream, state: &AppState, query: &str) -> std::io::Result<()> {
    let history = query_param(query, "history")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(32)
        .min(512);
    let once = query_param(query, "once")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let recent = state.events.recent(history);
    if once {
        let items: Vec<String> = recent
            .iter()
            .map(|e| {
                format!(
                    "{{\"seq\":{},\"ts_ms\":{},\"kind\":\"{}\",\"data\":{}}}",
                    e.seq,
                    e.ts_ms,
                    json_escape(&e.kind),
                    e.payload_json
                )
            })
            .collect();
        let body = format!("{{\"latest_seq\":{},\"events\":[{}]}}", state.events.latest_seq(), items.join(","));
        return send_http(stream, "200 OK", "application/json", &body);
    }
    start_sse(stream)?;
    // When `?history=0` returns empty `recent`, start tailing from `latest_seq()` instead of `0`!
    let mut last_seq = if recent.is_empty() { state.events.latest_seq() } else { 0u64 };
    for ev in recent {
        last_seq = last_seq.max(ev.seq);
        let msg = format!(
            "id: {}\nevent: {}\ndata: {{\"seq\":{},\"ts_ms\":{},\"kind\":\"{}\",\"data\":{}}}\n\n",
            ev.seq,
            ev.kind,
            ev.seq,
            ev.ts_ms,
            json_escape(&ev.kind),
            ev.payload_json
        );
        if stream.write_all(msg.as_bytes()).is_err() || stream.flush().is_err() {
            return Ok(());
        }
    }
    loop {
        if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) || !peer_socket_alive(stream) {
            return Ok(());
        }
        let batch = state.events.wait_after(last_seq, Duration::from_secs(10));
        if batch.is_empty() {
            if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                return Ok(());
            }
            continue;
        }
        for ev in batch {
            last_seq = last_seq.max(ev.seq);
            let msg = format!(
                "id: {}\nevent: {}\ndata: {{\"seq\":{},\"ts_ms\":{},\"kind\":\"{}\",\"data\":{}}}\n\n",
                ev.seq,
                ev.kind,
                ev.seq,
                ev.ts_ms,
                json_escape(&ev.kind),
                ev.payload_json
            );
            if stream.write_all(msg.as_bytes()).is_err() || stream.flush().is_err() {
                return Ok(());
            }
        }
    }
}

/// Shared helper: prefills & pins a >=128-token prefix into a resident `state_id` (both live GPU and `--dry-verify`).
fn create_resident_state_from_tokens(
    state: &AppState,
    mut prompt_ids: Vec<i32>,
    params: &SamplingParams,
    plugin: PluginBinding,
) -> Result<(String, usize, Option<i32>, f64), StatePinError> {
    let t0 = Instant::now();
    let n_blocks = prompt_ids.len() / PREFIX_BLOCK_TOKENS;
    if n_blocks == 0 {
        return Err(StatePinError::InvalidRequest(
            "prefix pinning requires at least 128 tokens (1 prefix block)".into(),
        ));
    }
    let aligned_len = n_blocks * PREFIX_BLOCK_TOKENS;
    let aligned_tokens = prompt_ids[..aligned_len].to_vec();
    state.sched.precheck_state_pin_budget(aligned_len)?;
    if prompt_ids.len() > aligned_len {
        prompt_ids.truncate(aligned_len + 1);
    } else {
        prompt_ids.push(tokenizer::TOK_BOS);
    }
    let lease = state
        .sched
        .acquire_slot_tagged(params, &prompt_ids, true, plugin)
        .map_err(|e| StatePinError::KvPool(format!("{e:?}")))?;
    let prefix_hashes = if let Some(ref gpu_tx) = state.gpu_tx {
        let cancel = Arc::new(AtomicBool::new(false));
        let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
        let (out_tx, out_rx) = mpsc::channel();
        let job = GpuJob {
            lease,
            prompt_ids,
            vision_images: Vec::new(),
            max_tokens: 0,
            sample_cfg: SlotSampleCfg::default(),
            cancel,
            out_tx,
            json_fsm: None,
            prefill_only_state: true,
            plugin,
            has_tools: false,
            ignore_eos: false,
            sys_prefix_split_pos: 0,
            priority: params.priority,
            loop_guard: false,
        };
        if gpu_tx.send(GpuCommand::Infer(job)).is_err() {
            return Err(StatePinError::KvPool("gpu channel closed".into()));
        }
        match out_rx.recv_timeout(Duration::from_secs(300)) {
            Ok(GpuTokenEvent::StateReady(h)) => h,
            _ => return Err(StatePinError::KvPool("state snapshot prefill failed".into())),
        }
    } else {
        // `--dry-verify` mode: commit directly to KV pool so pin/TTL/fanout work cleanly in unit tests!
        let _ = lease.commit_computed_prefix(&aligned_tokens, aligned_len);
        lease.slot_prefix_hashes()
    };
    let (sid, n_toks, swa) = state.sched.register_state_from_prefix(prefix_hashes, aligned_tokens)?;
    Ok((sid, n_toks, swa, t0.elapsed().as_secs_f64() * 1e3))
}

/// `POST /v1/cache/pin` — TTL-backed named prefix pinning for dormant Swarm coordinators & skill cartridges.
fn handle_cache_pin(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let ttl_secs = val
        .get("ttl_secs")
        .or_else(|| val.get("pin_ttl_secs"))
        .and_then(|v| v.as_i64())
        .map(|v| v.clamp(1, 86_400 * 7) as u64)
        .unwrap_or(1800);
    let label = val
        .get("label")
        .or_else(|| val.get("name"))
        .and_then(|v| v.as_str())
        .map(|s| redact_secrets(s));
    if let Some(existing_sid) = val.get("state_id").and_then(|v| v.as_str()) {
        match state
            .sched
            .set_state_ttl_and_label(existing_sid, Some(ttl_secs), label.clone())
        {
            Ok(exp) => {
                state.events.publish(
                    "cache_pin",
                    format!(
                        "{{\"state_id\":\"{}\",\"label\":\"{}\",\"ttl_secs\":{},\"expires_at_ts\":{}}}",
                        json_escape(existing_sid),
                        json_escape(label.as_deref().unwrap_or("")),
                        ttl_secs,
                        exp.unwrap_or(0)
                    ),
                );
                let resp = format!(
                    "{{\"status\":\"pinned\",\"state_id\":\"{}\",\"label\":\"{}\",\"ttl_secs\":{},\"expires_at_ts\":{}}}",
                    json_escape(existing_sid),
                    json_escape(label.as_deref().unwrap_or("")),
                    ttl_secs,
                    exp.unwrap_or(0)
                );
                return send_http(stream, "200 OK", "application/json", &resp);
            }
            Err(e) => {
                let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                return send_http(stream, "404 Not Found", "application/json", &msg);
            }
        }
    }
    let mut messages = Vec::new();
    if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
        for m in arr {
            let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
            let content = extract_content_text(m.get("content"));
            messages.push(ChatMessage::text(role, content));
        }
    } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
        messages.push(ChatMessage::text("user", p));
    } else {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":\"provide state_id, messages, or prompt\"}",
        );
    }
    let (params, _) = extract_sampling(&val, state, false);
    let mut pin_plugin = PluginBinding::default();
    apply_request_cache_salt(&val, &mut pin_plugin);
    let (prompt_ids, _) = state.tok.apply_chat_template_multimodal(&messages, false);
    match create_resident_state_from_tokens(state, prompt_ids, &params, pin_plugin) {
        Ok((sid, n_toks, swa, prefill_ms)) => {
            let exp = state
                .sched
                .set_state_ttl_and_label(&sid, Some(ttl_secs), label.clone())
                .ok()
                .flatten();
            state.events.publish(
                "cache_pin",
                format!(
                    "{{\"state_id\":\"{}\",\"label\":\"{}\",\"tokens\":{},\"ttl_secs\":{},\"expires_at_ts\":{}}}",
                    json_escape(&sid),
                    json_escape(label.as_deref().unwrap_or("")),
                    n_toks,
                    ttl_secs,
                    exp.unwrap_or(0)
                ),
            );
            let resp = format!(
                "{{\"status\":\"pinned\",\"state_id\":\"{}\",\"label\":\"{}\",\"tokens\":{},\"blocks\":{},\"swa_snap_id\":{},\"ttl_secs\":{},\"expires_at_ts\":{},\"prefill_ms\":{:.2}}}",
                json_escape(&sid),
                json_escape(label.as_deref().unwrap_or("")),
                n_toks,
                n_toks / PREFIX_BLOCK_TOKENS,
                swa.unwrap_or(-1),
                ttl_secs,
                exp.unwrap_or(0),
                prefill_ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => send_state_pin_error(stream, &e),
    }
}

fn handle_cache_unpin(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(sid) = val.get("state_id").and_then(|v| v.as_str()) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing state_id\"}");
    };
    match state.sched.unload_state(sid) {
        Ok(n_toks) => {
            state.events.publish(
                "cache_unpin",
                format!("{{\"state_id\":\"{}\",\"unpinned_tokens\":{}}}", json_escape(sid), n_toks),
            );
            let resp = format!(
                "{{\"status\":\"unpinned\",\"state_id\":\"{}\",\"unpinned_tokens\":{}}}",
                json_escape(sid),
                n_toks
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            send_http(stream, "404 Not Found", "application/json", &msg)
        }
    }
}

fn handle_cache_pins_list(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let pins = state.sched.list_pinned_states();
    let now = unix_ts();
    let items: Vec<String> = pins
        .iter()
        .map(|(sid, lbl, toks, created, exp)| {
            let rem = exp.map(|e| e.saturating_sub(now));
            let exp_j = exp.map(|e| e.to_string()).unwrap_or_else(|| "null".to_string());
            let rem_j = rem.map(|r| r.to_string()).unwrap_or_else(|| "null".to_string());
            format!(
                "{{\"state_id\":\"{}\",\"label\":\"{}\",\"tokens\":{},\"blocks\":{},\"created_ts\":{},\"expires_at_ts\":{},\"ttl_remaining_secs\":{}}}",
                json_escape(sid),
                json_escape(lbl.as_deref().unwrap_or("")),
                toks,
                toks / PREFIX_BLOCK_TOKENS,
                created,
                exp_j,
                rem_j
            )
        })
        .collect();
    let resp = format!("{{\"count\":{},\"pins\":[{}]}}", items.len(), items.join(","));
    send_http(stream, "200 OK", "application/json", &resp)
}

/// Fail-closed `json_schema` resolution for one fanout branch's
/// `response_format` — the same strict validator (`validate_strict`) already used
/// by the chat and responses entry points. Pure and unit-testable: the fanout
/// handler itself needs a live `TcpStream`/`AppState`, so the schema decision
/// (and its whole accept/reject matrix) lives here.
///
/// - `Ok(None)` — not a `json_schema` directive (e.g. `json_object`): no schema,
///   generic strict JSON grammar, behaviour unchanged.
/// - `Ok(Some(spec))` — schema passed the strict flat-subset validation
///   (incl. local `$ref`/`$defs` and the keyword allowlists).
/// - `Err(reason)` — fail-closed rejection: missing schema, `null`/scalar schema,
///   or any keyword outside the strict allowlist. The old code path used
///   `from_json_val`, which silently ignored unenforced keywords and degraded to
///   the generic JSON grammar with no signal (fail-open).
fn resolve_fanout_json_schema(
    rf: &JsonVal,
) -> Result<Option<crate::grammar::JsonSchemaSpec>, String> {
    let rft = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
    if rft != "json_schema" {
        return Ok(None);
    }
    // Fanout precedence (unchanged): `json_schema.schema` first, top-level
    // `schema` as fallback — same order `validate_sampling_request` validates.
    let sv = rf
        .get("json_schema")
        .and_then(|js| js.get("schema"))
        .or_else(|| rf.get("schema"));
    let Some(sv) = sv else {
        return Err(
            "Missing json_schema: response_format type 'json_schema' requires a schema object; rejecting rather than silently degrading to the generic JSON grammar."
                .into(),
        );
    };
    crate::grammar::JsonSchemaSpec::validate_strict(sv)
        .map_err(|reason| {
            format!(
                "Unsupported json_schema: {}. The strict constraint engine supports flat object schemas with 1-64 properties, per-property type and all-string enum; nested constraints, $ref and non-string enums are rejected rather than silently ignored.",
                reason
            )
        })
        .map(Some)
}

/// `POST /v1/state/fanout` (and `/v1/swarm/fanout`) — Prefill Once, CoW Fork N, Decode Parallel!
/// Automatically applies waterline-aware wave batching so large N-way fanouts never 429/OOM.
fn handle_state_fanout(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(branches_arr) = val.get("branches").and_then(|v| v.as_arr()) else {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":\"missing 'branches' array\"}",
        );
    };
    if branches_arr.is_empty() || branches_arr.len() > 32 {
        return send_http(
            stream,
            "400 Bad Request",
            "application/json",
            "{\"error\":\"branches must contain 1..=32 entries\"}",
        );
    }

    let t_total = Instant::now();
    let fanout_id = next_unique_id("fanout-wenfeng");
    let pin_ttl_secs = val
        .get("pin_ttl_secs")
        .or_else(|| val.get("ttl_secs"))
        .and_then(|v| v.as_i64())
        .map(|v| v.clamp(1, 86_400 * 7) as u64);
    let requested_wave = val
        .get("max_wave_concurrency")
        .and_then(|v| v.as_i64())
        .map(|v| v.clamp(1, 32) as usize);

    // 1. Resolve or prefill the shared prefix ONCE!
    let mut shared_messages: Vec<ChatMessage> = Vec::new();
    let mut shared_state_id: Option<String> = None;
    let mut shared_tail_toks: Vec<i32> = Vec::new();
    let mut temp_state_created = false;
    let mut shared_tokens_count = 0usize;
    let mut shared_prefill_ms = 0.0f64;

    if let Some(sid) = val.get("state_id").and_then(|v| v.as_str()) {
        let Some(toks) = state.sched.get_state_tokens(sid) else {
            let msg = format!("{{\"error\":\"unknown state_id '{}'\"}}", json_escape(sid));
            return send_http(stream, "404 Not Found", "application/json", &msg);
        };
        shared_tokens_count = toks.len();
        shared_state_id = Some(sid.to_string());
    } else {
        if let Some(arr) = val.get("messages").and_then(|v| v.as_arr()) {
            for m in arr {
                let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                let content = extract_content_text(m.get("content"));
                shared_messages.push(ChatMessage::text(role, content));
            }
        } else if let Some(p) = val.get("prompt").and_then(|v| v.as_str()) {
            shared_messages.push(ChatMessage::text("user", p));
        }
        if !shared_messages.is_empty() {
            apply_opt_in_context_guard(&val, &mut shared_messages);
            let (mut shared_ids, _) = state.tok.apply_chat_template_multimodal(&shared_messages, false);
            // Strip trailing generation prompt (`<｜Assistant｜></think>` or `<｜Assistant｜><think>`)
            // when `shared_messages` ends with a user turn so branch suffixes don't create an
            // unterminated phantom assistant turn mid-prompt.
            if shared_messages.last().map(|m| m.role == "user").unwrap_or(false) && shared_ids.len() >= 2 {
                let tail2 = &shared_ids[shared_ids.len() - 2..];
                if tail2[0] == 128804 && (tail2[1] == 128822 || tail2[1] == 128821) {
                    shared_ids.truncate(shared_ids.len() - 2);
                }
            }
            shared_tokens_count = shared_ids.len();
            // When shared context >= 128 tokens, prefill & pin ONCE into Radix/SWA CoW snapshot!
            // Preserve the unaligned `< 128`-token tail (`shared_tail_toks`) so zero trailing bytes
            // of `shared_messages` are ever dropped between the aligned Radix block and branch suffixes!
            if shared_ids.len() >= PREFIX_BLOCK_TOKENS {
                let (mut sp, _) = extract_sampling(&val, state, false);
                sp.priority = RequestPriority::Critical;
                let mut shared_plugin = PluginBinding::default();
                apply_request_cache_salt(&val, &mut shared_plugin);
                let orig_shared_ids = shared_ids.clone();
                match create_resident_state_from_tokens(state, shared_ids, &sp, shared_plugin) {
                    Ok((sid, n_toks, _, pms)) => {
                        if let Some(ttl) = pin_ttl_secs {
                            let lbl = val
                                .get("label")
                                .and_then(|v| v.as_str())
                                .map(redact_secrets);
                            let _ = state.sched.set_state_ttl_and_label(&sid, Some(ttl), lbl);
                        } else {
                            temp_state_created = true;
                        }
                        if n_toks < orig_shared_ids.len() {
                            shared_tail_toks = orig_shared_ids[n_toks..].to_vec();
                        }
                        shared_tokens_count = n_toks;
                        shared_prefill_ms = pms;
                        shared_state_id = Some(sid);
                    }
                    Err(e) => return send_state_pin_error(stream, &e),
                }
            }
        }
    }

    // 2. Parse all branch specifications upfront so bad inputs fail fast before GPU work.
    struct BranchSpec {
        id: String,
        role: String,
        model: String,
        plugin: PluginBinding,
        params: SamplingParams,
        prompt_ids: Vec<i32>,
    }
    let mut specs: Vec<BranchSpec> = Vec::with_capacity(branches_arr.len());
    let shared_state_toks = shared_state_id
        .as_deref()
        .and_then(|sid| state.sched.get_state_tokens(sid));
    let default_model_str = val.get("model").and_then(|v| v.as_str()).unwrap_or("");
    let mut max_delta_toks = 512usize;

    for (bi, bval) in branches_arr.iter().enumerate() {
        let bid = bval
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("branch-{bi}"));
        let role = bval
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("worker")
            .to_string();
        if let Err((param, msg)) = validate_sampling_request(bval, false) {
            if temp_state_created {
                if let Some(ref sid) = shared_state_id {
                    let _ = state.sched.unload_state(sid);
                }
            }
            let err = format!(
                "{{\"error\":\"branch '{}' invalid {}: {}\"}}",
                json_escape(&bid),
                param,
                msg
            );
            return send_http(stream, "400 Bad Request", "application/json", &err);
        }
        let (mut params, effort_str) = extract_sampling(bval, state, default_chat_thinking());
        if bval.get("priority").is_none() && bval.get("profile").is_none() {
            params.priority = RequestPriority::parse(&role).unwrap_or(RequestPriority::Worker);
        }
        let mut branch_msgs: Vec<ChatMessage> = if shared_state_toks.is_some() {
            Vec::new()
        } else {
            shared_messages.clone()
        };
        if let Some(arr) = bval
            .get("suffix_messages")
            .or_else(|| bval.get("messages"))
            .and_then(|v| v.as_arr())
        {
            for m in arr {
                let r = m.get("role").and_then(|v| v.as_str()).unwrap_or("user").to_string();
                let c = extract_content_text(m.get("content"));
                branch_msgs.push(ChatMessage::text(r, c));
            }
        } else if let Some(p) = bval
            .get("suffix_prompt")
            .or_else(|| bval.get("prompt"))
            .and_then(|v| v.as_str())
        {
            branch_msgs.push(ChatMessage::text("user", p));
        }
        if branch_msgs.is_empty() {
            branch_msgs.push(ChatMessage::text("user", "Proceed with your assigned role."));
        }
        if let Some(rf) = bval.get("response_format") {
            if let Some(rft) = rf.get("type").and_then(|v| v.as_str()) {
                if rft == "vision_box_2d" {
                    params.json_strict = true;
                    params.json_schema = vision_box_2d_schema();
                } else if rft == "json_object" || rft == "json_schema" {
                    params.json_strict = true;
                    if rft == "json_schema" {
                        // Fail-closed — same strict validator as the
                        // chat/responses entry points; missing/null/scalar schema or
                        // any unenforced keyword is a 400 instead of silently
                        // degrading to the generic JSON grammar. (Schema presence
                        // and object-ness were already rejected earlier by
                        // `validate_sampling_request`; this closes the remaining
                        // `from_json_val` silent-ignore gap and activates the
                        // `$ref`/keyword-allowlist semantics at this third entry.)
                        match resolve_fanout_json_schema(rf) {
                            Ok(Some(compiled)) => {
                                params.json_schema = Some(Arc::new(compiled));
                            }
                            Ok(None) => {}
                            Err(reason) => {
                                // Release the temporary pinned shared snapshot like
                                // every other early-return path in this loop.
                                if temp_state_created {
                                    if let Some(ref sid) = shared_state_id {
                                        let _ = state.sched.unload_state(sid);
                                    }
                                }
                                let err_body = format!(
                                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\",\"param\":\"response_format\",\"code\":\"invalid_json_schema\"}}}}",
                                    json_escape(&reason)
                                );
                                return send_http(stream, "400 Bad Request", "application/json", &err_body);
                            }
                        }
                    }
                    let note = format!(
                        "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}",
                        rf.to_python_json_string()
                    );
                    inject_system_note(&mut branch_msgs, &note);
                }
            }
        }
        apply_explicit_effort_hint(effort_str.as_deref(), params.thinking, &mut branch_msgs);
        let (mut prompt_ids, _) = state.tok.apply_chat_template_multimodal(&branch_msgs, params.thinking);
        let delta_len = prompt_ids.len() + params.max_tokens as usize;
        if delta_len > max_delta_toks {
            max_delta_toks = delta_len;
        }
        if let Some(ref st_toks) = shared_state_toks {
            // Avoid duplicating BOS token `0` when appending branch suffix after shared prefix + tail.
            let suffix_slice = if prompt_ids.first() == Some(&0) && !st_toks.is_empty() {
                &prompt_ids[1..]
            } else {
                &prompt_ids[..]
            };
            let mut combined =
                Vec::with_capacity(st_toks.len() + shared_tail_toks.len() + suffix_slice.len());
            combined.extend_from_slice(st_toks);
            combined.extend_from_slice(&shared_tail_toks);
            combined.extend_from_slice(suffix_slice);
            prompt_ids = combined;
        }
        let req_m = bval
            .get("model")
            .and_then(|v| v.as_str())
            .unwrap_or(default_model_str);
        let (resolved_model, mut plugin) = if is_auto_route_model(req_m, &state.sched.cfg.model_name) {
            let q = extract_routing_query_text(bval);
            let reg = state.plugins.lock().unwrap();
            let (m, p, _) = reg.route_auto_model(&q, &state.sched.cfg.model_name, 0.24);
            (m, p)
        } else {
            let reg = state.plugins.lock().unwrap();
            match reg.resolve_model(req_m, &state.sched.cfg.model_name) {
                Some(pair) => pair,
                None => {
                    drop(reg);
                    if temp_state_created {
                        if let Some(ref sid) = shared_state_id {
                            let _ = state.sched.unload_state(sid);
                        }
                    }
                    let err = format!("{{\"error\":\"branch '{}' unknown model '{}'\"}}", json_escape(&bid), json_escape(req_m));
                    return send_http(stream, "404 Not Found", "application/json", &err);
                }
            }
        };
        // Inherit fanout-level tenant `cache_salt` (if any) so all branches hit the shared CoW KV prefix 100%,
        // while still allowing an explicit per-branch `cache_salt` override when full isolation is requested.
        if bval.get("cache_salt").is_some() || bval.get("prompt_cache_key").is_some() {
            apply_request_cache_salt(bval, &mut plugin);
        } else if val.get("cache_salt").is_some() || val.get("prompt_cache_key").is_some() {
            apply_request_cache_salt(&val, &mut plugin);
        }
        specs.push(BranchSpec {
            id: bid,
            role,
            model: resolved_model,
            plugin,
            params,
            prompt_ids,
        });
    }

    // 3. Waterline-aware wave planning: gracefully step down concurrency under tight KV/RAM.
    let wave_size = state
        .sched
        .recommended_fanout_wave_size(specs.len(), max_delta_toks, requested_wave);
    let num_waves = specs.len().div_ceil(wave_size);
    state.events.publish(
        "fanout_start",
        format!(
            "{{\"fanout_id\":\"{}\",\"branches\":{},\"wave_size\":{},\"waves\":{},\"shared_tokens\":{},\"shared_prefill_ms\":{:.2}}}",
            json_escape(&fanout_id),
            specs.len(),
            wave_size,
            num_waves,
            shared_tokens_count,
            shared_prefill_ms
        ),
    );

    // RAII guard ensures temporary pinned shared snapshot is ALWAYS unloaded even on panic!
    struct TempStateGuard<'a> {
        sched: &'a BatchScheduler,
        sid: Option<String>,
    }
    impl<'a> Drop for TempStateGuard<'a> {
        fn drop(&mut self) {
            if let Some(ref sid) = self.sid {
                let _ = self.sched.unload_state(sid);
            }
        }
    }
    let mut temp_guard = TempStateGuard {
        sched: &state.sched,
        sid: if temp_state_created { shared_state_id.clone() } else { None },
    };

    let mut branch_jsons: Vec<String> = Vec::with_capacity(specs.len());
    let mut total_comp_tokens = 0u64;

    for (wave_idx, chunk) in specs.chunks(wave_size).enumerate() {
        state.events.publish(
            "fanout_wave",
            format!(
                "{{\"fanout_id\":\"{}\",\"wave\":{},\"total_waves\":{},\"size\":{}}}",
                json_escape(&fanout_id),
                wave_idx + 1,
                num_waves,
                chunk.len()
            ),
        );
        let wave_results: Vec<(String, u64)> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(chunk.len());
            for sp in chunk {
                let fid_ref = fanout_id.as_str();
                handles.push(s.spawn(move || {
                    let tb = Instant::now();
                    let prompt_len = sp.prompt_ids.len();
                    let sys_split = compute_sys_prefix_split_pos(&sp.prompt_ids);
                    let lease = match state.sched.acquire_slot_tagged(&sp.params, &sp.prompt_ids, true, sp.plugin) {
                        Ok(l) => l,
                        Err(e) => {
                            let j = format!(
                                "{{\"id\":\"{}\",\"role\":\"{}\",\"model\":\"{}\",\"error\":\"{:?}\",\"wall_ms\":{:.2}}}",
                                json_escape(&sp.id),
                                json_escape(&sp.role),
                                json_escape(&sp.model),
                                e,
                                tb.elapsed().as_secs_f64() * 1e3
                            );
                            return (j, 0u64);
                        }
                    };
                    let cached_toks = lease.prefix_match.matched_tokens;
                    let mut in_think = sp.params.thinking;
                    let mut reasoning_toks = 0u32;
                    let mut think_dec = Utf8StreamDecoder::default();
                    let mut ans_dec = Utf8StreamDecoder::default();
                    let mut stop_flt = StopFilter::new(&sp.params.stop);
                    let mut hit_stop = false;
                    let mut reasoning = String::new();
                    let mut content = String::new();
                    let want_audit = sp.params.confidence_audit;
                    let mut gen_toks: Vec<i32> = if want_audit { Vec::with_capacity(256) } else { Vec::new() };
                    let (comp_toks, aborted) = run_generation_with_idle_paced(
                        state,
                        lease,
                        sp.prompt_ids.clone(),
                        Vec::new(),
                        &sp.params,
                        sys_split,
                        false,
                        false,
                        |tok| {
                            if want_audit {
                                gen_toks.push(tok);
                            }
                            if tok == TOKEN_THINK_END {
                                reasoning.push_str(&think_dec.finish());
                                in_think = false;
                                return true;
                            }
                            let raw_b = state.tok.decode_token_bytes(tok);
                            if in_think {
                                reasoning_toks += 1;
                                reasoning.push_str(&think_dec.push_bytes(&raw_b));
                                true
                            } else {
                                let piece = ans_dec.push_bytes(&raw_b);
                                if piece.is_empty() {
                                    return true;
                                }
                                let (emit, stopped) = stop_flt.push(&piece);
                                content.push_str(&emit);
                                if stopped {
                                    hit_stop = true;
                                    return false;
                                }
                                true
                            }
                        },
                        || true,
                        || true,
                    );
                    reasoning.push_str(&think_dec.finish());
                    let rem_ans = ans_dec.finish();
                    if !rem_ans.is_empty() && !hit_stop {
                        let (e1, st1) = stop_flt.push(&rem_ans);
                        content.push_str(&e1);
                        if st1 {
                            hit_stop = true;
                        }
                    }
                    content.push_str(&stop_flt.finish());
                    content = strip_dsml_tool_blocks(strip_leading_dsml_closing_wrappers(&content));
                    reasoning = strip_dsml_tool_blocks(&reasoning);
                    let loop_det = LAST_GEN_LOOP_DETECTED.with(|c| c.get());
                    let fin_reason = if aborted && !hit_stop {
                        "error"
                    } else if loop_det {
                        "loop_detected"
                    } else if !hit_stop && comp_toks >= sp.params.max_tokens {
                        "length"
                    } else {
                        "stop"
                    };
                    let audit_suffix = if want_audit {
                        compute_confidence_audit_for_reply(state, &sp.prompt_ids, &gen_toks, sp.plugin)
                            .map(|rep| format!(",\"confidence_audit\":{}", rep.to_json()))
                            .unwrap_or_default()
                    } else {
                        String::new()
                    };
                    let wall_ms = tb.elapsed().as_secs_f64() * 1e3;
                    state.sched.metrics.requests_completed.fetch_add(1, Ordering::Relaxed);
                    state.events.publish(
                        "fanout_branch_done",
                        format!(
                            "{{\"fanout_id\":\"{}\",\"id\":\"{}\",\"role\":\"{}\",\"priority\":\"{}\",\"cached_tokens\":{},\"completion_tokens\":{},\"finish_reason\":\"{}\",\"wall_ms\":{:.1}}}",
                            json_escape(fid_ref),
                            json_escape(&sp.id),
                            json_escape(&sp.role),
                            sp.params.priority.as_str(),
                            cached_toks,
                            comp_toks,
                            fin_reason,
                            wall_ms
                        ),
                    );
                    let j = format!(
                        "{{\"id\":\"{}\",\"role\":\"{}\",\"model\":\"{}\",\"priority\":\"{}\",\"content\":\"{}\",\"reasoning_content\":\"{}\",\"finish_reason\":\"{}\",\"wall_ms\":{:.2},\"usage\":{{\"prompt_tokens\":{},\"cached_tokens\":{},\"completion_tokens\":{},\"reasoning_tokens\":{}}}{audit_suffix}}}",
                        json_escape(&sp.id),
                        json_escape(&sp.role),
                        json_escape(&sp.model),
                        sp.params.priority.as_str(),
                        json_escape(&content),
                        json_escape(&reasoning),
                        fin_reason,
                        wall_ms,
                        prompt_len,
                        cached_toks,
                        comp_toks,
                        reasoning_toks
                    );
                    (j, comp_toks as u64)
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        ("{\"id\":\"unknown\",\"error\":\"branch worker thread panicked\"}".to_string(), 0u64)
                    })
                })
                .collect()
        });
        for (bj, ct) in wave_results {
            branch_jsons.push(bj);
            total_comp_tokens += ct;
        }
    }

    // Release temporary shared snapshot immediately via RAII guard.
    let returned_sid = if temp_state_created {
        drop(temp_guard);
        None
    } else {
        temp_guard.sid = None;
        shared_state_id
    };

    let total_wall_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let agg_tok_s = if total_wall_ms > 1.0 {
        (total_comp_tokens as f64) * 1000.0 / total_wall_ms
    } else {
        0.0
    };
    state.events.publish(
        "fanout_done",
        format!(
            "{{\"fanout_id\":\"{}\",\"branches\":{},\"waves\":{},\"total_completion_tokens\":{},\"total_wall_ms\":{:.1},\"aggregate_tok_s\":{:.1}}}",
            json_escape(&fanout_id),
            specs.len(),
            num_waves,
            total_comp_tokens,
            total_wall_ms,
            agg_tok_s
        ),
    );
    let sid_json = returned_sid
        .as_deref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let resp = format!(
        "{{\"fanout_id\":\"{}\",\"shared_state_id\":{sid_json},\"shared_tokens\":{},\"shared_prefill_ms\":{:.2},\"wave_size\":{},\"waves\":{},\"total_wall_ms\":{:.2},\"total_completion_tokens\":{},\"aggregate_tok_s\":{:.2},\"branches\":[{}]}}",
        json_escape(&fanout_id),
        shared_tokens_count,
        shared_prefill_ms,
        wave_size,
        num_waves,
        total_wall_ms,
        total_comp_tokens,
        agg_tok_s,
        branch_jsons.join(",")
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_context_analyze(stream: &mut TcpStream, _state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing 'text'\"}");
    };
    let tau = val
        .get("tau_noise_bpb")
        .and_then(|v| v.as_f64())
        .map(|x| (x as f32).clamp(2.5, 7.8))
        .unwrap_or(DEFAULT_NOISE_TAU_BPB);
    let include_cleaned = val
        .get("include_cleaned")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let rep = strip_ambient_noise(text, tau);
    let resp = if include_cleaned {
        let eval = rep.bloom.evaluate(&[]);
        format!(
            "{{\"original_bytes\":{},\"cleaned_bytes\":{},\"removed_bytes\":{},\"noise_shed_ratio\":{:.4},\"structured_ratio\":{:.4},\"noise_spans_removed\":{},\"spill\":{},\"cleaned_text\":\"{}\"}}",
            rep.original_bytes,
            rep.cleaned_bytes,
            rep.removed_bytes,
            rep.noise_shed_ratio,
            rep.structured_ratio,
            rep.noise_spans_removed,
            eval.to_json(),
            json_escape(&rep.cleaned_text)
        )
    } else {
        rep.to_summary_json()
    };
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_context_distill(stream: &mut TcpStream, _state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(text) = val.get("text").and_then(|v| v.as_str()) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing 'text'\"}");
    };
    let target_bytes = val
        .get("target_bytes")
        .and_then(|v| v.as_f64())
        .map(|x| (x.max(256.0) as usize).min(16 * 1024 * 1024))
        .unwrap_or(65536);
    let include_text = val
        .get("include_text")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let mut query_symbols = Vec::new();
    if let Some(arr) = val.get("query_symbols").and_then(|v| v.as_arr()) {
        for item in arr {
            if let Some(s) = item.as_str() {
                query_symbols.push(s.to_string());
            }
        }
    }
    let rep = distill_context_fail_closed(text, target_bytes, &query_symbols);
    send_http(stream, "200 OK", "application/json", &rep.to_json(include_text))
}

fn handle_plugins_route(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let query = val
        .get("query")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .unwrap_or_else(|| extract_routing_query_text(&val));
    let min_score = val
        .get("threshold")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.24)
        .clamp(0.0, 2.0);
    let reg = state.plugins.lock().unwrap();
    let (selected, _, ranked) = reg.route_auto_model(&query, &state.sched.cfg.model_name, min_score);
    let overlaps = reg.overlap_warnings(0.42);
    drop(reg);
    let cands_j: Vec<String> = ranked
        .iter()
        .map(|c| {
            let mt: Vec<String> = c.matched_terms.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            let nh: Vec<String> = c.negative_hits.iter().map(|s| format!("\"{}\"", json_escape(s))).collect();
            format!(
                "{{\"name\":\"{}\",\"score\":{:.4},\"matched_terms\":[{}],\"negative_hits\":[{}]}}",
                json_escape(&c.name),
                c.score,
                mt.join(","),
                nh.join(",")
            )
        })
        .collect();
    let ov_j: Vec<String> = overlaps
        .iter()
        .map(|w| {
            format!(
                "{{\"plugin_a\":\"{}\",\"plugin_b\":\"{}\",\"jaccard\":{:.3}}}",
                json_escape(&w.plugin_a),
                json_escape(&w.plugin_b),
                w.jaccard
            )
        })
        .collect();
    let resp = format!(
        "{{\"selected_model\":\"{}\",\"threshold\":{:.2},\"candidates\":[{}],\"overlap_warnings\":[{}]}}",
        json_escape(&selected),
        min_score,
        cands_j.join(","),
        ov_j.join(",")
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_plugins_list(stream: &mut TcpStream, state: &AppState) -> std::io::Result<()> {
    let reg = state.plugins.lock().unwrap();
    let loras_json: Vec<String> = reg
        .list_loras()
        .iter()
        .map(|m| {
            let ta = &m.trust_audit;
            format!(
                "{{\"id\":{},\"name\":\"{}\",\"path\":\"{}\",\"rank\":{},\"alpha\":{:.3},\"first_layer\":{},\"last_layer\":{},\"targets\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"trust_audit\":{{\"max_fro_norm\":{:.4},\"mean_fro_norm\":{:.4},\"p95_fro_norm\":{:.4},\"max_layer\":{},\"max_tgt_id\":{},\"clamped_targets\":{},\"risk_level\":\"{}\"}},\"description\":\"{}\"}}",
                m.id, json_escape(&m.name), json_escape(&m.path), m.rank, m.alpha,
                m.first_layer, m.last_layer, m.target_count, m.late_layer_swa_fork, m.gpu_bytes,
                ta.max_fro_norm, ta.mean_fro_norm, ta.p95_fro_norm, ta.max_layer, ta.max_tgt_id, ta.clamped_targets, ta.risk_level,
                json_escape(&m.routing.description)
            )
        })
        .collect();
    let glps_json: Vec<String> = reg
        .list_glps()
        .iter()
        .map(|m| {
            format!(
                "{{\"id\":{},\"name\":\"{}\",\"path\":\"{}\",\"version\":{},\"default_alpha\":{:.3},\"relu_mode\":{},\"first_layer\":{},\"last_layer\":{},\"layers\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"description\":\"{}\"}}",
                m.id, json_escape(&m.name), json_escape(&m.path), m.version, m.default_alpha,
                m.relu_mode, m.first_layer, m.last_layer, m.layer_count, m.late_layer_swa_fork, m.gpu_bytes,
                json_escape(&m.routing.description)
            )
        })
        .collect();
    let models_json: Vec<String> = reg
        .active_model_ids(&state.sched.cfg.model_name)
        .iter()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .collect();
    let ov_json: Vec<String> = reg
        .overlap_warnings(0.42)
        .iter()
        .map(|w| {
            format!(
                "{{\"plugin_a\":\"{}\",\"plugin_b\":\"{}\",\"jaccard\":{:.3}}}",
                json_escape(&w.plugin_a),
                json_escape(&w.plugin_b),
                w.jaccard
            )
        })
        .collect();
    let resp = format!(
        "{{\"loras\":[{}],\"glps\":[{}],\"active_models\":[{}],\"overlap_warnings\":[{}]}}",
        loras_json.join(","),
        glps_json.join(","),
        models_json.join(","),
        ov_json.join(",")
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_plugin_lora_load(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(path) = val.get("path").and_then(|v| v.as_str()) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing 'path'\"}");
    };
    let name = val
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("ultra");
    let scale = match val.get("scale") {
        None | Some(JsonVal::Null) => None,
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && (x as f32).is_finite() => Some(x as f32),
            _ => {
                return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"scale must be a finite number\"}");
            }
        },
    };
    let max_fro_norm = match val.get("max_fro_norm") {
        None | Some(JsonVal::Null) => None,
        Some(v) => match v.as_f64() {
            Some(x) if x.is_finite() && x > 0.0 && (x as f32).is_finite() && (x as f32) > 0.0 => Some(x as f32),
            _ => {
                return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"max_fro_norm must be a finite number > 0\"}");
            }
        },
    };
    match load_lora_into_state_with_clamp(state, name, path, scale, max_fro_norm) {
        Ok((m, ms)) => {
            if let Some(rm) = parse_routing_meta_from_json(&val) {
                state.plugins.lock().unwrap().set_lora_routing_meta(&m.name, rm);
            }
            let ta = &m.trust_audit;
            let resp = format!(
                "{{\"status\":\"loaded\",\"id\":{},\"name\":\"{}\",\"rank\":{},\"alpha\":{:.3},\"first_layer\":{},\"last_layer\":{},\"targets\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"trust_audit\":{{\"max_fro_norm\":{:.4},\"mean_fro_norm\":{:.4},\"p95_fro_norm\":{:.4},\"max_layer\":{},\"max_tgt_id\":{},\"clamped_targets\":{},\"risk_level\":\"{}\"}},\"load_ms\":{:.2}}}",
                m.id, json_escape(&m.name), m.rank, m.alpha, m.first_layer, m.last_layer,
                m.target_count, m.late_layer_swa_fork, m.gpu_bytes,
                ta.max_fro_norm, ta.mean_fro_norm, ta.p95_fro_norm, ta.max_layer, ta.max_tgt_id, ta.clamped_targets, ta.risk_level,
                ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            send_http(stream, "400 Bad Request", "application/json", &msg)
        }
    }
}

fn handle_plugin_lora_unload(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let key = val
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| val.get("id").and_then(|v| v.as_f64()).map(|n| (n as i32).to_string()))
        .unwrap_or_default();
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let Some(target) = state.plugins.lock().unwrap().lookup_lora(&key) else {
        return send_http(stream, "404 Not Found", "application/json", "{\"error\":\"lora adapter not found\"}");
    };
    // #24: Gracefully wait up to 2s for active requests holding this LoRA to finish; reject with
    // 409 Conflict if still in-flight so no running request ever silently falls back mid-generation.
    let drain_dl = Instant::now() + Duration::from_secs(2);
    while state.sched.inflight_lora_count(target.id) > 0 && Instant::now() < drain_dl {
        thread::sleep(Duration::from_millis(25));
    }
    let active = state.sched.inflight_lora_count(target.id);
    if active > 0 {
        let msg = format!(
            "{{\"error\":\"lora '{}' has {} active in-flight request(s); retry unload once drained\"}}",
            json_escape(&target.name),
            active
        );
        return send_http(stream, "409 Conflict", "application/json", &msg);
    }
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        if gpu_tx.send(GpuCommand::UnloadLora { adapter_id: target.id, reply_tx }).is_err() {
            return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"gpu coordinator channel closed\"}");
        }
        match reply_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                return send_http(stream, "500 Internal Server Error", "application/json", &msg);
            }
            Err(_) => {
                return send_http(stream, "504 Gateway Timeout", "application/json", "{\"error\":\"4-node LoRA unload timeout\"}");
            }
        }
    }
    let removed = state.plugins.lock().unwrap().remove_lora(&target.id.to_string()).unwrap_or(target);
    let resp = format!(
        "{{\"status\":\"unloaded\",\"id\":{},\"name\":\"{}\",\"freed_bytes\":{}}}",
        removed.id, json_escape(&removed.name), removed.gpu_bytes
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn handle_plugin_glp_load(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let Some(path) = val.get("path").and_then(|v| v.as_str()) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"missing 'path'\"}");
    };
    let name = val
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("uncensored");
    let alpha = match val.get("alpha").and_then(|v| v.as_f64()) {
        Some(x) if !x.is_finite() => {
            return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"alpha must be finite\"}");
        }
        Some(x) => Some(x as f32),
        None => None,
    };
    match load_glp_into_state(state, name, path, alpha) {
        Ok((m, ms)) => {
            if let Some(rm) = parse_routing_meta_from_json(&val) {
                state.plugins.lock().unwrap().set_glp_routing_meta(&m.name, rm);
            }
            let resp = format!(
                "{{\"status\":\"loaded\",\"id\":{},\"name\":\"{}\",\"version\":{},\"default_alpha\":{:.3},\"relu_mode\":{},\"first_layer\":{},\"last_layer\":{},\"layers\":{},\"late_layer_swa_fork\":{},\"gpu_bytes\":{},\"load_ms\":{:.2}}}",
                m.id, json_escape(&m.name), m.version, m.default_alpha, m.relu_mode,
                m.first_layer, m.last_layer, m.layer_count, m.late_layer_swa_fork, m.gpu_bytes, ms
            );
            send_http(stream, "200 OK", "application/json", &resp)
        }
        Err(e) => {
            let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
            send_http(stream, "400 Bad Request", "application/json", &msg)
        }
    }
}

fn handle_plugin_glp_unload(stream: &mut TcpStream, state: &AppState, body: &str) -> std::io::Result<()> {
    let Ok(val) = parse_json(body) else {
        return send_http(stream, "400 Bad Request", "application/json", "{\"error\":\"invalid json\"}");
    };
    let key = val
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .or_else(|| val.get("id").and_then(|v| v.as_f64()).map(|n| (n as i32).to_string()))
        .unwrap_or_default();
    let _op_guard = state.plugin_op_lock.lock().unwrap();
    let Some(target) = state.plugins.lock().unwrap().lookup_glp(&key) else {
        return send_http(stream, "404 Not Found", "application/json", "{\"error\":\"glp profile not found\"}");
    };
    // #24: Gracefully wait up to 2s for active requests holding this GLP profile to finish; reject
    // with 409 Conflict if still in-flight so no running request silently falls back mid-generation.
    let drain_dl = Instant::now() + Duration::from_secs(2);
    while state.sched.inflight_glp_count(target.id) > 0 && Instant::now() < drain_dl {
        thread::sleep(Duration::from_millis(25));
    }
    let active = state.sched.inflight_glp_count(target.id);
    if active > 0 {
        let msg = format!(
            "{{\"error\":\"glp '{}' has {} active in-flight request(s); retry unload once drained\"}}",
            json_escape(&target.name),
            active
        );
        return send_http(stream, "409 Conflict", "application/json", &msg);
    }
    if let Some(ref gpu_tx) = state.gpu_tx {
        let (reply_tx, reply_rx) = mpsc::channel();
        if gpu_tx.send(GpuCommand::UnloadGlp { profile_id: target.id, reply_tx }).is_err() {
            return send_http(stream, "500 Internal Server Error", "application/json", "{\"error\":\"gpu coordinator channel closed\"}");
        }
        match reply_rx.recv_timeout(Duration::from_secs(30)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let msg = format!("{{\"error\":\"{}\"}}", json_escape(&e));
                return send_http(stream, "500 Internal Server Error", "application/json", &msg);
            }
            Err(_) => {
                return send_http(stream, "504 Gateway Timeout", "application/json", "{\"error\":\"4-node GLP unload timeout\"}");
            }
        }
    }
    let removed = state.plugins.lock().unwrap().remove_glp(&target.id.to_string()).unwrap_or(target);
    let resp = format!(
        "{{\"status\":\"unloaded\",\"id\":{},\"name\":\"{}\",\"freed_bytes\":{}}}",
        removed.id, json_escape(&removed.name), removed.gpu_bytes
    );
    send_http(stream, "200 OK", "application/json", &resp)
}

fn dispatch_http_request(
    write_stream: &mut TcpStream,
    state: &AppState,
    req: &ParsedHttpRequest,
) -> std::io::Result<()> {
    let method = req.method.as_str();
    let path = req.path.as_str();
    let body = req.body.as_str();
    if !check_request_auth(path, method, req.auth_token.as_deref()) {
        return send_http(
            write_stream,
            "401 Unauthorized",
            "application/json",
            "{\"error\":{\"message\":\"Missing or invalid API key\",\"type\":\"authentication_error\",\"code\":\"invalid_api_key\"}}",
        );
    }
    match (method, path) {
        ("HEAD", "/health") | ("HEAD", "/v1/models") => send_http_head_only(write_stream, "200 OK", "application/json"),
        ("HEAD", "/metrics") => send_http_head_only(write_stream, "200 OK", "text/plain; version=0.0.4"),
        ("GET", "/health") => handle_health(write_stream, state),
        ("GET", "/metrics") => handle_metrics(write_stream, state),
        ("GET", "/v1/models") => handle_models(write_stream, state),
        ("GET", "/v1/plugins") => handle_plugins_list(write_stream, state),
        ("POST", "/v1/plugins/route") => handle_plugins_route(write_stream, state, body),
        ("POST", "/v1/context/analyze") => handle_context_analyze(write_stream, state, body),
        ("POST", "/v1/context/distill") => handle_context_distill(write_stream, state, body),
        ("GET", "/v1/events") => handle_events_sse(write_stream, state, &req.query),
        ("GET", "/v1/cache/pins") => handle_cache_pins_list(write_stream, state),
        ("POST", "/v1/cache/pin") => handle_cache_pin(write_stream, state, body),
        ("POST", "/v1/cache/unpin") => handle_cache_unpin(write_stream, state, body),
        ("POST", "/v1/state/fanout") | ("POST", "/v1/swarm/fanout") => {
            handle_state_fanout(write_stream, state, body)
        }
        ("GET", "/v1/state/saved") => handle_state_saved(write_stream),
        ("POST", "/v1/chat/completions") => handle_chat_completions(write_stream, state, body),
        ("POST", "/v1/completions") => handle_completions(write_stream, state, body),
        ("POST", "/tokenize") | ("POST", "/v1/tokenize") => handle_tokenize(write_stream, state, body),
        ("POST", "/v1/messages") => handle_anthropic_messages(write_stream, state, body),
        ("POST", "/v1/messages/count_tokens") => handle_anthropic_count_tokens(write_stream, state, body),
        ("POST", "/v1/responses") => handle_responses_api(write_stream, state, body),
        ("GET", p) if p.starts_with("/v1/responses/") => {
            let rid = &p["/v1/responses/".len()..];
            if rid.is_empty() || rid.contains('/') {
                send_http(write_stream, "400 Bad Request", "application/json", "{\"error\":\"invalid response id\"}")
            } else {
                handle_responses_get(write_stream, state, rid)
            }
        }
        ("DELETE", p) if p.starts_with("/v1/responses/") => {
            let rid = &p["/v1/responses/".len()..];
            if rid.is_empty() || rid.contains('/') {
                send_http(write_stream, "400 Bad Request", "application/json", "{\"error\":\"invalid response id\"}")
            } else {
                handle_responses_delete(write_stream, state, rid)
            }
        }
        ("POST", "/v1/nll") => handle_nll(write_stream, state, body),
        ("POST", "/v1/probe/hidden") => handle_probe_hidden(write_stream, state, body),
        ("POST", "/v1/plugins/lora/load") => handle_plugin_lora_load(write_stream, state, body),
        ("POST", "/v1/plugins/lora/unload") => handle_plugin_lora_unload(write_stream, state, body),
        ("POST", "/v1/plugins/glp/load") => handle_plugin_glp_load(write_stream, state, body),
        ("POST", "/v1/plugins/glp/unload") => handle_plugin_glp_unload(write_stream, state, body),
        ("POST", "/v1/state/snapshot") => handle_state_snapshot(write_stream, state, body),
        ("POST", "/v1/state/fork") => handle_state_fork(write_stream, state, body),
        ("POST", "/v1/state/load") => handle_state_load(write_stream, state, body),
        ("POST", "/v1/state/unload") => handle_state_unload(write_stream, state, None, body),
        ("DELETE", p) if p.starts_with("/v1/state/") => {
            let sid = &p["/v1/state/".len()..];
            handle_state_unload(write_stream, state, Some(sid), body)
        }
        ("POST", p) if p.starts_with("/v1/state/") && p.ends_with("/save") => {
            match p.strip_prefix("/v1/state/").and_then(|s| s.strip_suffix("/save")) {
                Some(sid) if !sid.is_empty() && !sid.contains('/') => {
                    handle_state_save(write_stream, state, sid, body)
                }
                _ => send_http(
                    write_stream,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"missing or invalid state_id in /v1/state/{state_id}/save\"}",
                ),
            }
        }
        ("OPTIONS", _) => send_http(write_stream, "204 No Content", "text/plain", ""),
        _ => send_http(write_stream, "404 Not Found", "application/json", "{\"error\":\"not found\"}"),
    }
}

fn handle_connection(stream: TcpStream, state: Arc<AppState>, _guard: ActiveConnGuard) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        handle_connection_inner(stream, state);
    }))
    .map_err(|_| {
        CONN_IS_HEAD.with(|c| c.set(false));
        CONN_KEEP_ALIVE.with(|c| c.set(false));
        eprintln!("[WenFeng Serve] RECOVERED outer panic in HTTP connection worker");
    });
}

fn handle_connection_inner(stream: TcpStream, state: Arc<AppState>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(180)));
    let Ok(mut write_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let max_body = http_max_body_bytes();
    for req_idx in 0..KEEP_ALIVE_MAX_REQS {
        CONN_IS_HEAD.with(|c| c.set(false));
        if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
            return;
        }
        let idle_secs = if req_idx == 0 { HTTP_HEADER_TIMEOUT_SECS } else { KEEP_ALIVE_IDLE_SECS };
        let header_deadline = Instant::now() + Duration::from_secs(idle_secs);
        let Ok(timeout_stream) = reader.get_ref().try_clone() else {
            return;
        };
        let mut set_timeout = |dur: Duration| {
            let _ = timeout_stream.set_read_timeout(Some(dur));
        };
        let mut send_continue = || -> std::io::Result<()> {
            write_stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            write_stream.flush()
        };
        let req = match read_http_request_bounded(
            &mut reader,
            max_body,
            Some(header_deadline),
            Some(Duration::from_secs(HTTP_BODY_TIMEOUT_SECS)),
            &mut set_timeout,
            &mut send_continue,
        ) {
            HttpReadResult::Ok(mut r) => {
                r.keep_alive = r.keep_alive && (req_idx + 1 < KEEP_ALIVE_MAX_REQS);
                r
            }
            HttpReadResult::BadRequest(msg) => {
                CONN_KEEP_ALIVE.with(|c| c.set(false));
                let body = format!("{{\"error\":\"{}\"}}", json_escape(msg));
                let _ = send_http(&mut write_stream, "400 Bad Request", "application/json", &body);
                return;
            }
            HttpReadResult::TooLarge => {
                CONN_KEEP_ALIVE.with(|c| c.set(false));
                let body = format!("{{\"error\":\"payload exceeds {} MiB limit\"}}", max_body / (1024 * 1024));
                let _ = send_http(&mut write_stream, "413 Payload Too Large", "application/json", &body);
                return;
            }
            HttpReadResult::Closed => return,
        };
        CONN_KEEP_ALIVE.with(|c| c.set(req.keep_alive));
        CONN_IS_HEAD.with(|c| c.set(req.method == "HEAD"));
        let dispatched = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            dispatch_http_request(&mut write_stream, &state, &req)
        }));
        match dispatched {
            Ok(Ok(())) => {
                if !CONN_KEEP_ALIVE.with(|c| c.get()) {
                    break;
                }
            }
            Ok(Err(_)) => break,
            Err(_) => {
                eprintln!("[WenFeng Serve] RECOVERED panic in HTTP handler ({} {})", req.method, req.path);
                CONN_KEEP_ALIVE.with(|c| c.set(false));
                let _ = send_http(
                    &mut write_stream,
                    "500 Internal Server Error",
                    "application/json",
                    "{\"error\":{\"message\":\"internal server error\",\"type\":\"server_error\"}}",
                );
                break;
            }
        }
    }
}

pub fn run_server(cfg: ServerConfig) -> Result<(), String> {
    let tok_path = format!("{}/tokenizer.json", cfg.model_dir);
    let tok = BpeTokenizer::from_file(&tok_path)?;
    let json_vocab = Arc::new(JsonVocabTable::from_tokenizer(&tok));
    let shield_vocab = Arc::new(GlpShieldVocab::from_tokenizer(&tok));
    let bind = cfg.bind_addr.clone();
    let mode_lbl = cfg.mode.label();
    let max_c = cfg.max_concurrency;
    let dry = cfg.dry_verify;
    let cluster_cfg = cfg.cluster.clone();

    let model_dir_for_gpu = cfg.model_dir.clone();
    let sched = BatchScheduler::new(cfg);
    let (gpu_tx, has_vision) = if !dry {
        if let Some(cc) = cluster_cfg {
            let engine = ResidentClusterEngine::boot(&cc)?;
            sched.record_post_boot_mem_baseline();
            let hv = engine.has_vision();
            let tx = spawn_gpu_coordinator(
                engine,
                Arc::clone(&sched.kv_pool),
                Arc::clone(&sched.metrics),
                Arc::clone(&json_vocab),
                Arc::clone(&shield_vocab),
                model_dir_for_gpu,
            );
            let tx_wake = tx.clone();
            sched.set_reclaim_waker(Arc::new(move || {
                let _ = tx_wake.send(GpuCommand::ReclaimMemory);
            }));
            (Some(tx), hv)
        } else {
            return Err("Live serve requires --cluster (or pass --dry-verify for scheduler-only tests)".into());
        }
    } else {
        (None, false)
    };

    let gpu_telemetry = Arc::new(std::sync::Mutex::new(probe_gpu_telemetry_once()));
    {
        let gt_bg = Arc::clone(&gpu_telemetry);
        let metrics_bg = Arc::clone(&sched.metrics);
        let _ = thread::Builder::new().name("wenfeng-telemetry".into()).spawn(move || {
            let mut stuck_clk_streak = 0u32;
            let mut last_relock = Instant::now() - Duration::from_secs(60);
            loop {
                thread::sleep(Duration::from_secs(2));
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let snap = probe_gpu_telemetry_once();
                    let tot = metrics_bg.requests_total.load(Ordering::Relaxed);
                    let fin = metrics_bg
                        .requests_completed
                        .load(Ordering::Relaxed)
                        .saturating_add(metrics_bg.requests_aborted.load(Ordering::Relaxed));
                    let active_now = tot.saturating_sub(fin);
                    // Detect GB10 EC-mailbox stuck GPU clock bug (500-850 MHz under active load) & auto-relock!
                    if active_now > 0 {
                        if let Some(clk) = snap.gpu_clock_mhz {
                            if clk > 0 && clk <= 900 {
                                stuck_clk_streak = stuck_clk_streak.saturating_add(1);
                                if stuck_clk_streak >= 3 && last_relock.elapsed() >= Duration::from_secs(30) {
                                    last_relock = Instant::now();
                                    let max_c = std::env::var("WENFENG_GPU_MAX_CLK_MHZ")
                                        .ok()
                                        .and_then(|s| s.parse::<u32>().ok())
                                        .unwrap_or(2200)
                                        .clamp(300, 2200);
                                    eprintln!("[WenFeng ClockGuard] WARN: GPU clock stuck at {clk} MHz under load — re-applying -lgc {max_c},{max_c}");
                                    let _ = std::process::Command::new("nvidia-smi")
                                        .env("LC_ALL", "C")
                                        .args(["-lgc", &format!("{max_c},{max_c}")])
                                        .stdout(std::process::Stdio::null())
                                        .stderr(std::process::Stdio::null())
                                        .status();
                                }
                            } else {
                                stuck_clk_streak = 0;
                            }
                        }
                    } else {
                        stuck_clk_streak = 0;
                    }
                    if let Some(temp) = snap.gpu_temp_c {
                        if temp >= 85.0 {
                            eprintln!("[WenFeng ThermalGuard] WARN: GPU temperature {:.1}C >= 85C — check GB10 airflow/fan curve!", temp);
                        }
                    }
                    if let Ok(mut g) = gt_bg.lock() {
                        *g = snap;
                    }
                }));
            }
        });
    }

    let state = Arc::new(AppState {
        sched,
        tok,
        gpu_tx,
        has_vision,
        gpu_telemetry,
        plugins: Arc::new(std::sync::Mutex::new(PluginRegistry::new())),
        plugin_op_lock: Arc::new(std::sync::Mutex::new(())),
        response_store: Arc::new(std::sync::Mutex::new(ResponseHistoryStore::new())),
        events: Arc::new(EventBus::new(1024)),
    });

    // Optional startup auto-load of PEFT LoRAs (`WENFENG_LORA_DIR=ultra=/path[,name2=/path2]`)
    // and GLP v1-v4 steering vectors (`WENFENG_GLP_PATH=uncensored=/path.safetensors[@0.7]`).
    if let Ok(spec) = std::env::var("WENFENG_LORA_DIR") {
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, rest) = item.split_once('=').unwrap_or(("ultra", item));
            let (path, sc) = if let Some((p, s)) = rest.rsplit_once('@') {
                (p.trim(), s.trim().parse::<f32>().ok())
            } else {
                (rest.trim(), None)
            };
            match load_lora_into_state(&state, name.trim(), path, sc) {
                Ok((m, ms)) => eprintln!(
                    "[WenFeng Plugin] Auto-loaded LoRA '{}' (id={}, r={}, L{}..L{}, late_swa_fork={}, {:.2} MiB in {:.1} ms)",
                    m.name, m.id, m.rank, m.first_layer, m.last_layer, m.late_layer_swa_fork,
                    m.gpu_bytes as f64 / 1_048_576.0, ms
                ),
                Err(e) => eprintln!("[WenFeng Plugin] WARN: failed to auto-load LoRA '{item}': {e}"),
            }
        }
    }
    if let Ok(spec) = std::env::var("WENFENG_GLP_PATH") {
        for item in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (name, rest) = item.split_once('=').unwrap_or(("uncensored", item));
            let (path, al) = if let Some((p, s)) = rest.rsplit_once('@') {
                (p.trim(), s.trim().parse::<f32>().ok())
            } else {
                (rest.trim(), None)
            };
            match load_glp_into_state(&state, name.trim(), path, al) {
                Ok((m, ms)) => eprintln!(
                    "[WenFeng Plugin] Auto-loaded GLP '{}' (id={}, v{}, relu={}, alpha={:.2}, L{}..L{}, {:.2} MiB in {:.1} ms)",
                    m.name, m.id, m.version, m.relu_mode, m.default_alpha, m.first_layer, m.last_layer,
                    m.gpu_bytes as f64 / 1_048_576.0, ms
                ),
                Err(e) => eprintln!("[WenFeng Plugin] WARN: failed to auto-load GLP '{item}': {e}"),
            }
        }
    }
    let max_http_conns = std::env::var("WENFENG_MAX_HTTP_CONNS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|v| v.clamp(16, 4096))
        .unwrap_or(256);
    SHUTDOWN_REQUESTED.store(false, Ordering::Relaxed);
    install_shutdown_signal_handlers();
    let listener = TcpListener::bind(&bind).map_err(|e| format!("bind {bind}: {e}"))?;
    let _ = listener.set_nonblocking(true);
    println!(
        "[WenFeng Serve] listening on http://{bind} | mode={mode_lbl} | max_concurrency={max_c} | max_http_conns={max_http_conns} | keep_alive=on | vocab={} | live_gpu={} | vision={} | dry_verify={dry}",
        state.tok.vocab_size(), state.gpu_tx.is_some(), state.has_vision
    );
    // #25: Explicit startup warning when listening on a non-loopback interface without auth / plugin root
    let is_loopback = bind.starts_with("127.0.0.1:")
        || bind.starts_with("[::1]:")
        || bind.starts_with("localhost:");
    if !is_loopback {
        let has_api = std::env::var("WENFENG_API_KEY").ok().filter(|s| !s.trim().is_empty()).is_some();
        let has_adm = std::env::var("WENFENG_ADMIN_KEY").ok().filter(|s| !s.trim().is_empty()).is_some();
        let has_root = std::env::var("WENFENG_PLUGIN_ROOT").ok().filter(|s| !s.trim().is_empty()).is_some();
        if !has_api || !has_adm || !has_root {
            eprintln!(
                "[WenFeng Security WARN] Non-loopback bind ({bind}) with open defaults: WENFENG_API_KEY={} WENFENG_ADMIN_KEY={} WENFENG_PLUGIN_ROOT={}. For untrusted networks, bind 127.0.0.1 or set WENFENG_API_KEY, WENFENG_ADMIN_KEY, and WENFENG_PLUGIN_ROOT.",
                if has_api { "set" } else { "UNSET" },
                if has_adm { "set" } else { "UNSET" },
                if has_root { "set" } else { "UNSET" },
            );
        }
    }
    loop {
        if SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
            eprintln!("[WenFeng Serve] Shutdown signal received; stopping new accepts and draining active HTTP connections (up to 15s)...");
            let drain_dl = Instant::now() + Duration::from_secs(15);
            while ACTIVE_HTTP_CONNS.load(Ordering::Acquire) > 0 && Instant::now() < drain_dl {
                thread::sleep(Duration::from_millis(50));
            }
            if let Some(ref tx) = state.gpu_tx {
                let (ack_tx, ack_rx) = std::sync::mpsc::channel::<()>();
                let _ = tx.send(GpuCommand::GracefulShutdown(ack_tx));
                let _ = ack_rx.recv_timeout(Duration::from_secs(10));
            }
            eprintln!(
                "[WenFeng Serve] Graceful drain finished (remaining_conns={}); exiting cleanly.",
                ACTIVE_HTTP_CONNS.load(Ordering::Acquire)
            );
            break;
        }
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let prev = ACTIVE_HTTP_CONNS.fetch_add(1, Ordering::AcqRel);
                if prev >= max_http_conns {
                    ACTIVE_HTTP_CONNS.fetch_sub(1, Ordering::AcqRel);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    let cors = cors_headers();
                    let body = "{\"error\":\"http connection limit reached, retry shortly\"}";
                    let resp = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    continue;
                }
                let st = Arc::clone(&state);
                let guard = ActiveConnGuard;
                if let Err(e) = thread::Builder::new()
                    .name("wenfeng-http".into())
                    .spawn(move || handle_connection(stream, st, guard))
                {
                    eprintln!("[WenFeng Serve] thread spawn err: {e}");
                }
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => eprintln!("[WenFeng Serve] accept err: {e}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stop_filter_streaming_and_exact_trim() {
        let stops = vec!["STOP_HERE".to_string(), "END".to_string()];
        let mut f = StopFilter::new(&stops);
        let mut out = String::new();
        for tok in ["Hello ", "wor", "ld ", "STO", "P_HE", "RE extra"] {
            let (e, hit) = f.push(tok);
            out.push_str(&e);
            if hit { break; }
        }
        out.push_str(&f.finish());
        assert_eq!(out, "Hello world ");
    }

    // ---- Validator fail-closed + top_p=0 (issue #19) ----

    #[test]
    fn test_validate_sampling_top_p_and_json_schema() {
        // top_p=0 is valid OpenAI ([0,1]); out-of-range still rejected.
        let ok0 = crate::json::parse_json(r#"{"top_p":0}"#).unwrap();
        assert!(validate_sampling_request(&ok0, false).is_ok());
        let ok1 = crate::json::parse_json(r#"{"top_p":1}"#).unwrap();
        assert!(validate_sampling_request(&ok1, false).is_ok());
        for bad in [r#"{"top_p":-0.1}"#, r#"{"top_p":1.5}"#, r#"{"top_p":"0.5"}"#] {
            let v = crate::json::parse_json(bad).unwrap();
            assert!(validate_sampling_request(&v, false).is_err(), "{bad} must be rejected");
        }
        // json_schema: schema:null / scalar / missing now rejected at validation time.
        for bad in [
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":null}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":"nope"}}}"#,
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s"}}}"#,
        ] {
            let v = crate::json::parse_json(bad).unwrap();
            assert!(validate_sampling_request(&v, false).is_err(), "{bad} must be rejected");
        }
        // A supported flat schema still passes validation.
        let ok = crate::json::parse_json(
            r#"{"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}}}"#,
        ).unwrap();
        assert!(validate_sampling_request(&ok, false).is_ok());
    }

    // ---- Fanout `json_schema` fail-closed via the strict validator ----

    #[test]
    fn test_resolve_fanout_json_schema_fail_closed() {
        let p = |s: &str| crate::json::parse_json(s).unwrap();
        // Non-json_schema directive: unchanged — no schema, generic strict JSON.
        assert!(resolve_fanout_json_schema(&p(r#"{"type":"json_object"}"#))
            .unwrap()
            .is_none());
        // Missing schema → fail-closed Err (never silently degrades).
        let e = resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"name":"s"}}"#,
        ))
        .unwrap_err();
        assert!(e.starts_with("Missing json_schema"), "{e}");
        // `schema:null` / scalar schema → Err (validate_strict non-object check).
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":null}}"#
        ))
        .is_err());
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","schema":"nope"}"#
        ))
        .is_err());
        // Allowlist: unenforced keyword (`pattern`) → Err naming the keyword.
        let e = resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"a":{"type":"string","pattern":"^x"}},"required":["a"]}}}"#,
        ))
        .unwrap_err();
        assert!(e.contains("'pattern' is not supported"), "{e}");
        // Supported flat schema → Ok(Some) with the strict engine active;
        // top-level `schema` fallback (fanout precedence) accepted identically.
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"a":{"type":"string"},"n":{"type":"integer"}},"required":["a"]}}}"#
        ))
        .unwrap()
        .is_some());
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","schema":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}"#
        ))
        .unwrap()
        .is_some());
        // Root `$ref` into a local `$defs` subtree stays accepted (target is
        // strictly validated, not just dereferenced).
        assert!(resolve_fanout_json_schema(&p(
            r##"{"type":"json_schema","json_schema":{"schema":{"$ref":"#/$defs/S","$defs":{"S":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"]}}}}}"##
        ))
        .unwrap()
        .is_some());
        // External/unresolvable `$ref` → Err.
        assert!(resolve_fanout_json_schema(&p(
            r#"{"type":"json_schema","json_schema":{"schema":{"$ref":"https://example.com/s.json"}}}"#
        ))
        .is_err());
    }

    // ---- Responses `text.format` fail-closed matrix (issue #19) ----

    #[test]
    fn test_resolve_format_directive_matrix() {
        let p = |s: &str| crate::json::parse_json(s).unwrap();
        // Missing text / format:null / non-object text / non-JSON type — callers do
        // nothing (behavior unchanged on both endpoints).
        for s in [
            "{}",
            r#"{"text":null}"#,
            r#"{"text":{"format":null}}"#,
            r#"{"text":42}"#,
            r#"{"text":{"format":{"type":"text"}}}"#,
            r#"{"text":{"format":{}}}"#,
        ] {
            assert!(
                matches!(resolve_format_directive(&p(s), true), FormatDirective::NotSet),
                "{s} must be NotSet"
            );
        }
        // json_object — strict generic JSON, no schema involved (unchanged).
        assert!(matches!(
            resolve_format_directive(&p(r#"{"text":{"format":{"type":"json_object"}}}"#), true),
            FormatDirective::GenericJson(_)
        ));
        // json_schema with the schema key missing entirely — schema None (the exact
        // input that used to silently serve generic JSON 200; responses now 400s).
        assert!(matches!(
            resolve_format_directive(&p(r#"{"text":{"format":{"type":"json_schema"}}}"#), true),
            FormatDirective::JsonSchema { schema: None, .. }
        ));
        // json_schema wrapper present but inner schema missing — also None.
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","json_schema":{"name":"s"}}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: None, .. }
        ));
        // schema:null / scalar must still resolve to Some (rejected downstream as a
        // non-object schema — existing 400 behavior preserved).
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","schema":null}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Null), .. }
        ));
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","schema":"nope"}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Str(_)), .. }
        ));
        // A valid flat schema resolves to Some(object).
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"text":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"a":{"type":"string"}}}}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Obj(_)), .. }
        ));
        // Precedence when both fields are present (malformed coexistence): responses
        // prefers top-level `schema`; chat prefers `json_schema.schema`. Both endpoints
        // read `response_format`, so the coexistence fixture lives there.
        let both = p(
            r#"{"response_format":{"type":"json_schema","schema":{"type":"object"},"json_schema":{"name":"s","schema":"inner"}}}"#,
        );
        assert!(matches!(
            resolve_format_directive(&both, true),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Obj(_)), .. }
        ));
        assert!(matches!(
            resolve_format_directive(&both, false),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Str(_)), .. }
        ));
        // Responses falls back to `response_format` when `text.format` is absent
        // (alias behavior unchanged).
        assert!(matches!(
            resolve_format_directive(
                &p(r#"{"response_format":{"type":"json_schema","schema":{"type":"object"}}}"#),
                true
            ),
            FormatDirective::JsonSchema { schema: Some(JsonVal::Obj(_)), .. }
        ));
        // Chat endpoint never looks at `text.format` (unchanged).
        assert!(matches!(
            resolve_format_directive(&p(r#"{"text":{"format":{"type":"json_object"}}}"#), false),
            FormatDirective::NotSet
        ));
    }

    // ---- Tools element shape validation (issue #19) ----

    #[test]
    fn test_validate_tools_element_shape() {
        // Accepted shapes: OpenAI wrapped, flat, and Anthropic-style (name at top level).
        for ok in [
            r#"{"tools":[{"type":"function","function":{"name":"f1","parameters":{"type":"object"}}}]}"#,
            r#"{"tools":[{"name":"f1","description":"d"}]}"#,
            r#"{"tools":[{"type":"function","namespace":{"name":"ns"},"function":{"name":"f1"}}]}"#,
            r#"{"tools":[]}"#,
            r#"{"tools":null}"#,
        ] {
            let v = crate::json::parse_json(ok).unwrap();
            assert!(validate_sampling_request(&v, false).is_ok(), "{ok} must be accepted");
        }
        // Malformed elements must fail closed (400), not be interpolated into the prompt.
        for bad in [
            r#"{"tools":[1,2]}"#,
            r#"{"tools":["get_weather"]}"#,
            r#"{"tools":[{}]}"#,
            r#"{"tools":[{"type":"function"}]}"#,
            r#"{"tools":[{"type":"function","function":{}}]}"#,
            r#"{"tools":[{"type":"function","function":{"name":""}}]}"#,
            r#"{"tools":[{"type":"function","function":{"name":42}}]}"#,
            r#"{"tools":[{"type":"function","function":null,"name":"x"}]}"#,
            r#"{"tools":[{"name":"ok"},{"description":"missing name"}]}"#,
        ] {
            let v = crate::json::parse_json(bad).unwrap();
            assert!(validate_sampling_request(&v, false).is_err(), "{bad} must be rejected");
        }
    }

    #[test]
    fn test_parse_structured_tool_calls() {
        let raw = r#"{"tool_calls":[{"name":"get_cluster_temp","arguments":{"rank":2}}]}"#;
        let parsed = parse_model_tool_calls(raw, &[]).expect("should parse JSON");
        let formatted = format_openai_tool_calls(&parsed.calls, "call_test", true);
        assert!(formatted.contains("\"index\":0"));
        assert!(formatted.contains("\"id\":\"call_test_0\""));
        assert!(formatted.contains("\"name\":\"get_cluster_temp\""));
        assert!(formatted.contains("\"arguments\":\"{\\\"rank\\\":2}\""));
        assert_eq!(parsed.residual_content, None);
    }

    #[test]
    fn test_parse_dsml_all_variants_and_residual() {
        // Variant 1: `<｜DSML｜ calls>` with leading prose + parallel invokes + typed params
        let raw1 = concat!(
            "好的，我先执行命令。\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜invoke name=\"run_pwsh\">\n",
            "<｜DSML｜parameter name=\"command\" string=\"true\">echo hello</｜DSML｜parameter>\n",
            "<｜DSML｜parameter name=\"timeout\" string=\"false\">30</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "<｜DSML｜invoke name=\"read_file\">\n",
            "<｜DSML｜parameter name=\"path\" string=\"true\">/etc/hostname</｜DSML｜parameter>\n",
            "</｜DSML｜invoke>\n",
            "</｜DSML｜ calls>"
        );
        let p1 = parse_model_tool_calls(raw1, &[]).expect("should parse fullwidth DSML calls");
        assert_eq!(p1.calls.len(), 2);
        assert_eq!(p1.calls[0].name, "run_pwsh");
        assert_eq!(p1.calls[0].arguments_json, r#"{"command":"echo hello","timeout":30}"#);
        assert_eq!(p1.calls[1].name, "read_file");
        assert_eq!(p1.calls[1].arguments_json, r#"{"path":"/etc/hostname"}"#);
        assert_eq!(p1.residual_content.as_deref(), Some("好的，我先执行命令。"));

        // Variant 2: `<dsml:function_calls>` + self-closing invoke
        let raw2 = r#"<dsml:function_calls><dsml:invoke name="get_status" /></dsml:function_calls>"#;
        let p2 = parse_model_tool_calls(raw2, &[]).expect("should parse <dsml:>");
        assert_eq!(p2.calls.len(), 1);
        assert_eq!(p2.calls[0].name, "get_status");
        assert_eq!(p2.calls[0].arguments_json, "{}");

        // Variant 3: Hybrid `<｜DSML｜ calls>{"tool_calls":[...]}</｜DSML｜ calls>`
        let raw3 = r#"<｜DSML｜ calls>{"tool_calls":[{"name":"query_db","arguments":{"sql":"SELECT 1"}}]}</｜DSML｜ calls>"#;
        let p3 = parse_model_tool_calls(raw3, &[]).expect("should parse hybrid DSML+JSON");
        assert_eq!(p3.calls.len(), 1);
        assert_eq!(p3.calls[0].name, "query_db");

        // Variant 4: Legacy `<｜tool▁calls▁begin｜>`
        let raw4 = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>ping\n```json\n{\"host\":\"127.0.0.1\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
        let p4 = parse_model_tool_calls(raw4, &[]).expect("should parse legacy tool_calls_begin");
        assert_eq!(p4.calls.len(), 1);
        assert_eq!(p4.calls[0].name, "ping");
        assert_eq!(p4.calls[0].arguments_json, r#"{"host":"127.0.0.1"}"#);
    }

    #[test]
    fn test_reasoning_effort_opt_in_and_explicit_override() {
        assert!(!resolve_thinking_flag(None, None, false));
        assert!(!resolve_thinking_flag(None, Some(""), false));
        assert!(!resolve_thinking_flag(None, Some("none"), false));
        assert!(!resolve_thinking_flag(None, Some("off"), false));
        assert!(!resolve_thinking_flag(None, Some("disabled"), false));
        assert!(resolve_thinking_flag(None, Some("minimal"), false));
        assert!(resolve_thinking_flag(None, Some("low"), false));
        assert!(resolve_thinking_flag(None, Some("medium"), false));
        assert!(resolve_thinking_flag(None, Some("high"), false));
        assert!(resolve_thinking_flag(None, Some("xhigh"), false));
        assert!(resolve_thinking_flag(None, Some("max"), false));

        assert!(!resolve_thinking_flag(Some(false), Some("high"), false));
        assert!(resolve_thinking_flag(Some(true), Some("none"), false));

        assert_eq!(map_reasoning_effort("none"), 0);
        assert_eq!(map_reasoning_effort("low"), 25);
        assert_eq!(map_reasoning_effort("medium"), 50);
        assert_eq!(map_reasoning_effort("high"), 85);
        assert_eq!(map_reasoning_effort("xhigh"), 85);
        assert_eq!(map_reasoning_effort("max"), 100);
    }

    #[test]
    fn test_tool_choice_and_image_detection() {
        let v_none = parse_json(r#"{"tool_choice":"none","tools":[{"type":"function","function":{"name":"f1"}}]}"#).unwrap();
        assert_eq!(parse_tool_choice(&v_none), ToolChoiceMode::None);
        let mut msgs = vec![ChatMessage::text("user", "hi")];
        let (has_t, _) = configure_tools_for_request(&v_none, &mut msgs);
        assert!(!has_t);
        assert!(msgs[0].role == "system" && msgs[0].content.contains("## Tools") && msgs[0].content.contains("f1"));
        assert!(msgs[1].role == "user" && msgs[1].content.contains("tool_choice=\"none\""));

        let v_fn = parse_json(r#"{"tool_choice":{"type":"function","function":{"name":"run_pwsh"}}}"#).unwrap();
        assert_eq!(parse_tool_choice(&v_fn), ToolChoiceMode::Function("run_pwsh".into()));

        let v_img = parse_json(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"desc"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAA"}}]}]}"#).unwrap();
        assert!(request_has_image_input(&v_img));
        let v_txt = parse_json(r#"{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]}"#).unwrap();
        assert!(!request_has_image_input(&v_txt));
    }

    #[test]
    fn test_plugin_registry_aliases_and_late_layer_swa_fork_salts() {
        let mut reg = PluginRegistry::new();
        let base = "DeepSeek-V4.1-Flash";
        // Base stock resolves with kv_salt=0, swa_tag=0
        let (m0, b0) = reg.resolve_model(base, base).expect("base stock");
        assert_eq!(m0, base);
        assert_eq!(b0, PluginBinding::default());
        assert!(reg.resolve_model("DeepSeek-V4.1-Flash-ultra", base).is_none());

        // Register a Late-Layer LoRA (L30..L37 -> first_layer=30 > 20 -> kv_salt MUST be 0!)
        let lora_bundle = wenfeng_model::plugins::LoadedLoraBundle {
            name: "ultra".into(),
            path: "/tmp/ultra".into(),
            rank: 32,
            alpha: 32.0,
            scale: 1.0,
            first_layer: 30,
            last_layer: 37,
            targets: Vec::new(),
            trust_audit: wenfeng_model::plugins::LoraTrustAudit::default(),
        };
        let lid = reg.alloc_lora_slot("ultra").unwrap();
        assert_eq!(lid, 1);
        reg.register_lora(lid, &lora_bundle);

        let (_, bu) = reg.resolve_model("DeepSeek-V4.1-Flash-ultra", base).expect("ultra alias");
        assert_eq!(bu.lora_id, 1);
        assert_eq!(bu.glp_id, 0);
        assert_eq!(bu.kv_salt, 0, "Late-layer LoRA L30..37 must share 100% of 1M CSA2 KV!");
        assert_ne!(bu.swa_tag, 0);

        // Register an Early-Layer GLP (L12..L35 -> first_layer=12 <= 20 -> kv_salt MUST be non-zero!)
        let glp_bundle = wenfeng_model::plugins::LoadedGlpBundle {
            name: "uncensored".into(),
            path: "/tmp/glp.safetensors".into(),
            version: 4,
            default_alpha: 0.7,
            relu_mode: true,
            first_layer: 12,
            last_layer: 35,
            layers: Vec::new(),
        };
        let gid = reg.alloc_glp_slot("uncensored").unwrap();
        reg.register_glp(gid, &glp_bundle, 0.7);

        let (_, bg) = reg.resolve_model("DeepSeek-V4.1-Flash-uncensored", base).expect("uncensored alias");
        assert_eq!(bg.lora_id, 0);
        assert_eq!(bg.glp_id, 1);
        assert_ne!(bg.kv_salt, 0, "Early-layer GLP L12..35 must isolate CSA2 KV tree!");

        // Combined 4-in-1 alias + explicit composition syntax
        let (_, bc) = reg.resolve_model("DeepSeek-V4.1-Flash-ultra-uncensored", base).expect("combo alias");
        assert_eq!(bc.lora_id, 1);
        assert_eq!(bc.glp_id, 1);
        assert_ne!(bc.kv_salt, 0);

        let (_, be) = reg.resolve_model("DeepSeek-V4.1-Flash+lora:ultra@0.5+glp:uncensored@0.9", base).expect("explicit");
        assert_eq!(be.lora_id, 1);
        assert!((be.lora_scale - 0.5).abs() < 1e-5);
        assert_eq!(be.glp_id, 1);
        assert!((be.glp_alpha - 0.9).abs() < 1e-5);
        assert_ne!(be.swa_tag, bc.swa_tag);

        let models = reg.active_model_ids(base);
        assert!(models.contains(&"DeepSeek-V4.1-Flash".to_string()));
        assert!(models.contains(&"DeepSeek-V4.1-Flash-ultra".to_string()));
        assert!(models.contains(&"DeepSeek-V4.1-Flash-uncensored".to_string()));
        assert!(models.contains(&"DeepSeek-V4.1-Flash-ultra-uncensored".to_string()));
    }

    #[test]
    fn test_request_cache_salt_isolation() {
        let v_none = parse_json(r#"{"model":"DeepSeek-V4.1-Flash"}"#).unwrap();
        let v_a = parse_json(r#"{"model":"DeepSeek-V4.1-Flash","cache_salt":"run-a-001"}"#).unwrap();
        let v_b = parse_json(r#"{"model":"DeepSeek-V4.1-Flash","cache_salt":"run-b-002"}"#).unwrap();
        let v_k = parse_json(r#"{"model":"DeepSeek-V4.1-Flash","prompt_cache_key":"tenant-42"}"#).unwrap();
        let mut p_none = PluginBinding::default();
        let mut p_a1 = PluginBinding::default();
        let mut p_a2 = PluginBinding::default();
        let mut p_b = PluginBinding::default();
        let mut p_k = PluginBinding::default();
        apply_request_cache_salt(&v_none, &mut p_none);
        apply_request_cache_salt(&v_a, &mut p_a1);
        apply_request_cache_salt(&v_a, &mut p_a2);
        apply_request_cache_salt(&v_b, &mut p_b);
        apply_request_cache_salt(&v_k, &mut p_k);
        assert_eq!(p_none.kv_salt, 0);
        assert_ne!(p_a1.kv_salt, 0);
        assert_eq!(p_a1.kv_salt, p_a2.kv_salt, "identical cache_salt must match for warm replay");
        assert_ne!(p_a1.kv_salt, p_b.kv_salt, "distinct cache_salt must isolate prefix cache");
        assert_ne!(p_a1.kv_salt, p_k.kv_salt);
    }

    #[test]
    fn test_p0_security_hardening_regression() {
        // P0 #2: Multi-byte UTF-8 model names straddling byte 19 must NEVER panic!
        let reg = PluginRegistry::new();
        assert!(reg.resolve_model("aaaaaaaaaaaaaaaaaa中", "DeepSeek-V4.1-Flash").is_none());
        assert!(reg.resolve_model("中中中中中中中", "DeepSeek-V4.1-Flash").is_none());

        // P0 #3: 20,000 nested '[' must cleanly return Err instead of stack-overflowing!
        let deep = "[".repeat(20_000) + &"]".repeat(20_000);
        assert!(parse_json(&deep).is_err());

        // P0 #4a: PNG invalid bit_depth=255 rejected cleanly
        let mut bad_png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bad_png.extend_from_slice(&13u32.to_be_bytes());
        bad_png.extend_from_slice(b"IHDR");
        bad_png.extend_from_slice(&1000u32.to_be_bytes());
        bad_png.extend_from_slice(&1000u32.to_be_bytes());
        bad_png.extend_from_slice(&[255, 6, 0, 0, 0]);
        bad_png.extend_from_slice(&[0, 0, 0, 0]);
        assert!(img_decode::decode_image_rgb8(&bad_png).is_err());

        // P0 #4b: GIF oversized 65535x65535 frame rejected cleanly before LZW alloc
        let mut bad_gif = b"GIF89a".to_vec();
        bad_gif.extend_from_slice(&[1, 0, 1, 0, 0, 0, 0]); // 1x1 logical screen
        bad_gif.push(0x2C); // Image Descriptor
        bad_gif.extend_from_slice(&[0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0]); // 65535x65535 frame!
        bad_gif.extend_from_slice(&[2, 0, 0x3B]);
        assert!(img_decode::decode_image_rgb8(&bad_gif).is_err());

        // P0 #4c: Progressive JPEG with ns=0 or se=64 rejected cleanly without panic
        let mut bad_jpg = vec![0xFF, 0xD8];
        // SOF2 (progressive) 8x8 1 component
        bad_jpg.extend_from_slice(&[0xFF, 0xC2, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        // SOS with ns=0
        bad_jpg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x06, 0, 0, 0, 0]);
        assert!(img_decode::decode_image_rgb8(&bad_jpg).is_err());
        let mut bad_jpg_se = vec![0xFF, 0xD8];
        bad_jpg_se.extend_from_slice(&[0xFF, 0xC2, 0x00, 0x0B, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
        bad_jpg_se.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0x00, 1, 64, 0]);
        assert!(img_decode::decode_image_rgb8(&bad_jpg_se).is_err());

        // P1 #26: HTTP smuggling (CL+TE), duplicate CL, invalid CL rejected as BadRequest
        let cl_te = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&cl_te[..])), HttpReadResult::BadRequest(_)));
        let dup_cl = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 4\r\n\r\n{}";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&dup_cl[..])), HttpReadResult::BadRequest(_)));
        let bad_cl = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: abc\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&bad_cl[..])), HttpReadResult::BadRequest(_)));
        // RFC 9112 field-name whitespace / obs-fold / trailing-garbage variants must not bypass CL+TE checks.
        let ws_cl = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length : 5\r\n\r\nhello";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&ws_cl[..])), HttpReadResult::BadRequest(_)));
        let ws_te = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding : chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&ws_te[..])), HttpReadResult::BadRequest(_)));
        let obs_fold = b"GET /v1/models HTTP/1.1\r\nX-A: 1\r\n Content-Length: 5\r\n\r\nhello";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&obs_fold[..])), HttpReadResult::BadRequest(_)));
        let bad_trailer = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\nnot-a-header\r\n\r\n";
        assert!(matches!(read_http_request(&mut std::io::Cursor::new(&bad_trailer[..])), HttpReadResult::BadRequest(_)));
        // Valid chunked with multiple trailers drains cleanly
        let chunked = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n2\r\n{}\r\n0\r\nX-Trailer-1: a\r\nX-Trailer-2: b\r\n\r\n";
        match read_http_request(&mut std::io::Cursor::new(&chunked[..])) {
            HttpReadResult::Ok(req) => assert_eq!(req.body, "{}"),
            _ => panic!("valid chunked request with trailers must succeed"),
        }

        // P1 #24: Plugin slot reuse produces distinct generation-mixed swa_tag & kv_salt
        let mut preg = PluginRegistry::new();
        let b1 = wenfeng_model::plugins::LoadedLoraBundle {
            name: "a1".into(), path: "/tmp/a1".into(), rank: 8, alpha: 8.0, scale: 1.0,
            first_layer: 10, last_layer: 30, targets: Vec::new(),
            trust_audit: wenfeng_model::plugins::LoraTrustAudit::default(),
        };
        let id1 = preg.alloc_lora_slot("a1").unwrap();
        preg.register_lora(id1, &b1);
        let (_, bind1) = preg.resolve_model("DeepSeek-V4.1-Flash-a1", "DeepSeek-V4.1-Flash").unwrap();
        preg.remove_lora("a1");
        let id2 = preg.alloc_lora_slot("a2").unwrap();
        assert_eq!(id1, id2);
        let b2 = wenfeng_model::plugins::LoadedLoraBundle { name: "a2".into(), ..b1 };
        preg.register_lora(id2, &b2);
        let (_, bind2) = preg.resolve_model("DeepSeek-V4.1-Flash-a2", "DeepSeek-V4.1-Flash").unwrap();
        assert_ne!(bind1.swa_tag, bind2.swa_tag, "reused plugin slot must get fresh swa_tag");
        assert_ne!(bind1.kv_salt, bind2.kv_salt, "reused plugin slot must get fresh kv_salt");

        // P1 #27: JsonGrammarFsm blocks TOK_EOS while inside `<think>`
        let vtab = JsonVocabTable::from_pieces(&["<s>", "</s>", "{", "}", "</think>"]);
        let fsm = JsonGrammarFsm::new(true, true);
        assert!(fsm.try_step_token(TOKEN_EOS, &vtab).is_none());
        let mask = fsm.build_mask_words(&vtab);
        assert_eq!((mask[0] >> (TOKEN_EOS as usize)) & 1, 0);

        // P1 #28: ThinkingGuard clamps budget_tokens=0 and budget_tokens>=max_tokens (never unlimited!)
        let gcfg = wenfeng_guard::ThinkingGuardConfig::default();
        let mut g_zero = wenfeng_guard::RequestThinkingGuard::new(true, 128, 50, Some(0), &gcfg);
        assert!(g_zero.effective_budget() > 0 && g_zero.effective_budget() < 128);
        let mut tok = 42;
        assert_eq!(g_zero.filter_token(&mut tok), wenfeng_guard::GuardTrigger::BudgetReached);
        assert_eq!(tok, TOKEN_THINK_END);
        let mut g_over = wenfeng_guard::RequestThinkingGuard::new(true, 10, 50, Some(999), &gcfg);
        assert!(g_over.effective_budget() > 0 && g_over.effective_budget() < 10);
        let mut triggered = false;
        for _ in 0..10 {
            let mut t = 42;
            if g_over.filter_token(&mut t) == wenfeng_guard::GuardTrigger::BudgetReached {
                triggered = true;
                break;
            }
        }
        assert!(triggered, "budget_tokens >= max_tokens must still enforce bounded thinking");
    }

    #[test]
    fn test_official_template_parity_tools_namespace_order_and_effort() {
        // P1 #9 & #10: No-system thinking has trailing `\n\n` and `minimal` -> 50
        let mut msgs = vec![ChatMessage::text("user", "hi")];
        apply_explicit_effort_hint(Some("minimal"), true, &mut msgs);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(
            msgs[0].content,
            "Reasoning Effort: 50 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        );

        // P1 #13 & #14 & #17: Insertion-order JSON, Python spacing, namespace::name + dict description, trailing `\n`
        let req = parse_json(
            r#"{"tools":[{"type":"function","namespace":{"name":"inventory","description":"Warehouse API"},"function":{"name":"lookup","description":"Find SKU","parameters":{"type":"object","properties":{"sku":{"type":"string"},"qty":{"type":"integer"}}}}}]}"#,
        ).unwrap();
        let mut tmsgs = vec![ChatMessage::text("user", "check sku")];
        let (has_t, names) = configure_tools_for_request(&req, &mut tmsgs);
        assert!(has_t);
        assert_eq!(names, vec!["inventory::lookup"]);
        assert!(tmsgs[0].content.ends_with("to invoke tool calls.\n"));
        assert!(tmsgs[0].content.contains("\"name\": \"inventory::lookup\""));
        assert!(tmsgs[0].content.contains("\"description\": \"Warehouse API\\nFind SKU\""));
        // Verify insertion order preserved (`sku` before `qty`)
        let p_sku = tmsgs[0].content.find("\"sku\"").unwrap();
        let p_qty = tmsgs[0].content.find("\"qty\"").unwrap();
        assert!(p_sku < p_qty);

        // Assistant tool_calls preserve exact arg insertion order (`unit` before `city`) and Python spacing
        let tc = parse_json(r#"[{"id":"c1","namespace":"inventory","function":{"name":"lookup","arguments":{"unit":"kg","city":"Tokyo","meta":{"z":1,"a":2}}}}]"#).unwrap();
        let (dsml, ids) = format_dsml_assistant_calls(tc.as_arr().unwrap());
        assert_eq!(ids, vec!["c1"]);
        assert!(dsml.contains("invoke name=\"inventory::lookup\""));
        assert!(dsml.find("name=\"unit\"").unwrap() < dsml.find("name=\"city\"").unwrap());
        assert!(dsml.contains("{\"z\": 1, \"a\": 2}"));
    }

    #[test]
    fn test_state_save_pins_physical_pages_against_concurrent_unload_and_timeout() {
        use wenfeng_guard::ThinkingGuardConfig;
        use wenfeng_model::resident::PREFIX_BLOCK_TOKENS;

        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 64;
        let sched = BatchScheduler::new(cfg);
        let params = SamplingParams::normalized(
            0.0,
            1.0,
            0,
            None,
            64,
            false,
            None,
            None,
            Vec::new(),
            &ThinkingGuardConfig::default(),
        );
        let prompt: Vec<i32> = (1000..1000 + (PREFIX_BLOCK_TOKENS as i32) + 16).collect();
        let lease = sched.acquire_slot(&params, &prompt).unwrap();
        let (snap_id, _) = lease.commit_computed_prefix(&prompt, PREFIX_BLOCK_TOKENS);
        assert!(snap_id.is_some());
        let hashes = lease.slot_prefix_hashes();
        let (state_id, _, _) = sched
            .register_state_from_prefix(hashes, prompt[..PREFIX_BLOCK_TOKENS].to_vec())
            .unwrap();
        drop(lease);

        let used_before = sched.kv_pool.lock().unwrap().used_pages();
        assert!(used_before > 0);

        // Case 1: While StateSave is in-flight, unloading state_id must NOT unpin pages for LRU eviction!
        let export_lease = sched.get_state_export_lease(&state_id).unwrap();
        let (gpu_tx, gpu_rx) = mpsc::channel::<GpuCommand>();
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let saver = std::thread::spawn(move || {
            let res = dispatch_state_save_command(export_lease, &gpu_tx, "snap_pin_test", Duration::from_secs(5));
            let _ = done_tx.send(());
            res
        });

        let cmd = gpu_rx.recv().unwrap();
        // Concurrently unload the state handle while GPU save is still running!
        assert_eq!(sched.unload_state(&state_id).unwrap(), PREFIX_BLOCK_TOKENS);
        let evicted_during_save = sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000);
        assert_eq!(evicted_during_save, 0, "physical pages must remain pinned while StateSave is in flight");
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), used_before);

        match cmd {
            GpuCommand::StateSave { reply_tx, .. } => {
                let _ = reply_tx.send(Ok(4096));
            }
            _ => panic!("expected StateSave command"),
        }
        done_rx.recv().unwrap();
        let (saved_toks, saved_bytes) = saver.join().unwrap().unwrap();
        assert_eq!(saved_toks.len(), PREFIX_BLOCK_TOKENS);
        assert_eq!(saved_bytes, 4096);

        // Once StateSave finishes, pages are unpinned and cleanly evictable.
        let evicted_after_save = sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000);
        assert!(evicted_after_save > 0, "pages must unpin after StateSave completes");
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 0);

        // Case 2: On StateSave timeout, pages remain pinned until GPU worker finishes, then reaper unpins!
        let lease2 = sched.acquire_slot(&params, &prompt).unwrap();
        let (snap2, _) = lease2.commit_computed_prefix(&prompt, PREFIX_BLOCK_TOKENS);
        assert!(snap2.is_some());
        let hashes2 = lease2.slot_prefix_hashes();
        let (state_id2, _, _) = sched
            .register_state_from_prefix(hashes2, prompt[..PREFIX_BLOCK_TOKENS].to_vec())
            .unwrap();
        drop(lease2);

        let export_lease2 = sched.get_state_export_lease(&state_id2).unwrap();
        let (gpu_tx2, gpu_rx2) = mpsc::channel::<GpuCommand>();
        let err = dispatch_state_save_command(export_lease2, &gpu_tx2, "snap_timeout_test", Duration::from_millis(20))
            .unwrap_err();
        assert!(err.contains("timeout"));

        let cmd2 = gpu_rx2.recv().unwrap();
        assert_eq!(sched.unload_state(&state_id2).unwrap(), PREFIX_BLOCK_TOKENS);
        assert_eq!(
            sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000),
            0,
            "timed-out StateSave must stay pinned until GPU worker finishes"
        );
        match cmd2 {
            GpuCommand::StateSave { reply_tx, .. } => {
                let _ = reply_tx.send(Ok(1024));
            }
            _ => panic!("expected StateSave command"),
        }
        // Wait briefly for reaper thread to unpin.
        let mut reclaimed = 0usize;
        for _ in 0..50 {
            reclaimed += sched.kv_pool.lock().unwrap().evict_lru_unpinned(1000);
            if reclaimed > 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(reclaimed > 0, "reaper must unpin pages after timed-out StateSave finishes");
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 0);
    }

    #[test]
    fn test_property_fuzz_stop_filter_chunk_invariance_and_response_store() {
        let stops = vec!["END".to_string(), "END_LONG".to_string(), "\n\nUser:".to_string()];
        let full_text = "Alpha beta gamma END_LONG trailing text";
        let mut whole = StopFilter::new(&stops);
        let (mut w_out, w_hit) = whole.push(full_text);
        if !w_hit {
            w_out.push_str(&whole.finish());
        }
        assert!(w_hit);
        assert_eq!(w_out, "Alpha beta gamma ");
        assert_eq!(whole.matched_stop(), Some("END"), "tie at same offset must pick shortest stop");

        // Verify 100% chunk-boundary invariance across step sizes 1..=9
        for step in 1..=9usize {
            let mut f = StopFilter::new(&stops);
            let mut acc = String::new();
            let mut hit = false;
            let bytes = full_text.as_bytes();
            let mut pos = 0;
            while pos < bytes.len() {
                let end = (pos + step).min(bytes.len());
                let (e, st) = f.push(&full_text[pos..end]);
                acc.push_str(&e);
                if st {
                    hit = true;
                    break;
                }
                pos = end;
            }
            if !hit {
                acc.push_str(&f.finish());
            }
            assert_eq!(hit, w_hit);
            assert_eq!(acc, w_out, "StopFilter diverged at chunk size {step}");
            assert_eq!(f.matched_stop(), Some("END"));
        }

        // Verify ResponseHistoryStore chaining, GET, DELETE, and LRU cap
        let mut store = ResponseHistoryStore::new();
        store.insert(
            "resp_1".into(),
            "{\"id\":\"resp_1\"}".into(),
            vec![ChatMessage::text("user", "hi"), ChatMessage::text("assistant", "hello")],
        );
        assert_eq!(store.get_json("resp_1").as_deref(), Some("{\"id\":\"resp_1\"}"));
        assert_eq!(store.get_messages("resp_1").unwrap().len(), 2);
        assert!(store.delete("resp_1"));
        assert!(store.get_json("resp_1").is_none());
    }

    #[test]
    fn test_img_decode_malformed_fuzz_and_deflate_block_cap() {
        // 200 seeded malformed PNG/JPEG/GIF/BMP payloads must NEVER panic
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        let headers: [&[u8]; 4] = [
            b"\x89PNG\r\n\x1a\n",
            b"\xFF\xD8\xFF\xE0",
            b"GIF89a",
            b"BM",
        ];
        for i in 0..200usize {
            let hdr = headers[i % 4];
            let mut buf = hdr.to_vec();
            let extra = ((rng >> 16) as usize % 96) + 4;
            for _ in 0..extra {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                buf.push((rng & 0xFF) as u8);
            }
            let _ = crate::img_decode::decode_image_rgb8(&buf);
        }
    }

    #[test]
    fn test_http_expect_continue_deadline_and_literal_image_text_allowed() {
        // 1. Ordinary Chinese text mentioning `[图像]` or `<｜deepseek_image｜>` must NOT trigger 400!
        assert!(!has_image_special_token("这是一个包含 [图像] 标签的中文技术文档"));
        assert!(!has_image_special_token("code referencing <｜deepseek_image｜> literally"));
        assert!(has_image_special_token(&format!("spoofed {IMG_SENTINEL} marker")));

        // 2. Expect: 100-continue triggers callback before reading body
        let raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 11\r\n\r\n{\"a\":\"bcd\"}";
        let mut cur = std::io::Cursor::new(&raw[..]);
        let mut sent_100 = false;
        let res = read_http_request_bounded(
            &mut cur,
            http_max_body_bytes(),
            Some(Instant::now() + Duration::from_secs(5)),
            Some(Duration::from_secs(5)),
            &mut |_| {},
            &mut || {
                sent_100 = true;
                Ok(())
            },
        );
        assert!(sent_100, "Expect: 100-continue must invoke continuation callback");
        match res {
            HttpReadResult::Ok(req) => assert_eq!(req.body, "{\"a\":\"bcd\"}"),
            _ => panic!("expected HttpReadResult::Ok"),
        }

        // 3. Expired Slowloris header wall-clock deadline closes immediately
        let mut cur2 = std::io::Cursor::new(&raw[..]);
        let expired = Instant::now() - Duration::from_millis(1);
        let res2 = read_http_request_bounded(
            &mut cur2,
            http_max_body_bytes(),
            Some(expired),
            Some(Duration::from_secs(5)),
            &mut |_| {},
            &mut || Ok(()),
        );
        assert!(matches!(res2, HttpReadResult::Closed), "expired header deadline must fail closed");
    }

    #[test]
    fn test_responses_function_call_output_and_empty_input() {
        let mut msgs = Vec::new();
        let empty = parse_json("[]").unwrap();
        append_responses_input_messages(&empty, false, &mut msgs).unwrap();
        assert!(msgs.is_empty(), "empty array input must leave messages empty for 400 rejection");

        let empty_s = parse_json("\"\"").unwrap();
        append_responses_input_messages(&empty_s, false, &mut msgs).unwrap();
        assert!(msgs.is_empty(), "empty string input must leave messages empty for 400 rejection");

        let items = parse_json(
            r#"[
                {"role": "user", "content": "Check Tokyo weather"},
                {"type": "function_call", "call_id": "call_99", "name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"},
                {"type": "function_call_output", "call_id": "call_99", "output": "Sunny 24C"}
            ]"#,
        )
        .unwrap();
        append_responses_input_messages(&items, false, &mut msgs).unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "user");
        assert_eq!(msgs[1].role, "assistant");
        assert!(msgs[1].dsml_calls.as_deref().unwrap_or("").contains("get_weather"));
        assert_eq!(msgs[1].tool_call_ids, vec!["call_99".to_string()]);
        assert_eq!(msgs[2].role, "tool");
        assert_eq!(msgs[2].tool_call_id.as_deref(), Some("call_99"));
        assert_eq!(msgs[2].content, "Sunny 24C");

        // Strict sampling validation rejects out-of-range / wrong-type params cleanly
        let bad_temp = parse_json(r#"{"temperature": 2.5}"#).unwrap();
        assert!(validate_sampling_request(&bad_temp, false).is_err());
        let bad_top_p = parse_json(r#"{"top_p": -0.1}"#).unwrap();
        assert!(validate_sampling_request(&bad_top_p, false).is_err());
        let zero_top_p = parse_json(r#"{"top_p": 0.0}"#).unwrap();
        assert!(validate_sampling_request(&zero_top_p, false).is_ok());
        let bad_mt = parse_json(r#"{"max_tokens": 0}"#).unwrap();
        assert!(validate_sampling_request(&bad_mt, false).is_err());
        let missing_an_mt = parse_json(r#"{"messages": [{"role":"user","content":"hi"}]}"#).unwrap();
        assert!(validate_sampling_request(&missing_an_mt, true).is_err());
        let bad_rf = parse_json(r#"{"response_format": {"type": "xml"}}"#).unwrap();
        assert!(validate_sampling_request(&bad_rf, false).is_err());
        let ok_req = parse_json(r#"{"temperature": 0.7, "top_p": 0.95, "max_tokens": 200000}"#).unwrap();
        assert!(validate_sampling_request(&ok_req, true).is_ok());
        let over_mt = parse_json(r#"{"max_tokens": 200001}"#).unwrap();
        assert!(validate_sampling_request(&over_mt, false).is_err());
        let huge_mt = parse_json(r#"{"max_tokens": 999999}"#).unwrap();
        assert!(validate_sampling_request(&huge_mt, false).is_err());
        let over_mct = parse_json(r#"{"max_completion_tokens": 200001}"#).unwrap();
        assert!(validate_sampling_request(&over_mct, false).is_err());
        // OpenAI `/v1/responses`: max tokens optional; null `max_tokens` must not shadow valid alias.
        let responses_no_max = parse_json(r#"{"model": "base", "input": "hi"}"#).unwrap();
        assert!(validate_sampling_request(&responses_no_max, false).is_ok());
        assert!(validate_sampling_request(&responses_no_max, true).is_err());
        let null_alias = parse_json(r#"{"max_tokens": null, "max_output_tokens": 64}"#).unwrap();
        assert!(validate_sampling_request(&null_alias, false).is_ok());
        // Anthropic `/v1/messages` (`require_max_tokens=true`) must not be bypassed by OpenAI-only aliases.
        assert!(validate_sampling_request(&null_alias, true).is_err());
        let only_null = parse_json(r#"{"max_tokens": null}"#).unwrap();
        assert!(validate_sampling_request(&only_null, true).is_err());
    }

    #[test]
    fn test_state_pin_error_http_mapping_never_500_on_budget_rejection() {
        assert_eq!(
            state_pin_http_status(&StatePinError::InvalidRequest("bad".into())),
            "400 Bad Request"
        );
        assert_eq!(
            state_pin_http_status(&StatePinError::NotFound("st_missing".into())),
            "404 Not Found"
        );
        for err in [
            StatePinError::StateExceedsBudget { requested_tokens: 1_048_576, budget_tokens: 524_288 },
            StatePinError::BudgetExhausted {
                requested_tokens: 128,
                projected_tokens: 256,
                budget_tokens: 128,
                protected_states: 2,
                evicted_states: 0,
            },
            StatePinError::TooManyHandles { max_handles: 64, protected_states: 64 },
            StatePinError::KvPool("KV pool capacity reached during snapshot import".into()),
        ] {
            assert_eq!(
                state_pin_http_status(&err),
                "503 Service Unavailable",
                "budget/capacity rejection must be a clean 503, got: {err}"
            );
        }
        let msg = StatePinError::StateExceedsBudget {
            requested_tokens: 1_048_576,
            budget_tokens: 524_288,
        }
        .to_string();
        assert!(msg.contains("1048576") && msg.contains("524288"));
        assert!(msg.contains("WENFENG_MAX_STATE_PIN_TOKENS"));
    }

    #[test]
    fn test_parse_model_tool_calls_rejects_unclosed_truncated_invoke_and_keeps_tool_choice_none_prefix() {
        let valid = vec!["write_file".to_string()];
        let trunc = "<｜DSML｜ invoke name=\"write_file\"><｜DSML｜ parameter name=\"file_path\" string=\"true\">/tmp/a.svg</｜DSML｜ parameter><｜DSML｜ parameter name=\"content\" string=\"true\"><svg>";
        assert!(parse_model_tool_calls(trunc, &valid).is_none(), "unclosed invoke must not produce partial tool calls");

        let full = "<｜DSML｜ invoke name=\"write_file\"><｜DSML｜ parameter name=\"file_path\" string=\"true\">/tmp/a.svg</｜DSML｜ parameter><｜DSML｜ parameter name=\"content\" string=\"true\"><svg><rect/></svg></｜DSML｜ parameter></｜DSML｜ invoke>";
        let p = parse_model_tool_calls(full, &valid).expect("complete invoke parses");
        assert_eq!(p.calls.len(), 1);
        let v = parse_json(&p.calls[0].arguments_json).expect("valid JSON");
        assert_eq!(v.get("content").and_then(|x| x.as_str()), Some("<svg><rect/></svg>"));

        // Verify tool_choice="none" preserves `## Tools` in system prompt for 100% KV cache hit!
        let req = parse_json(r#"{"tool_choice":"none","tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]}"#).unwrap();
        let mut msgs = vec![ChatMessage::text("system", "You are helpful."), ChatMessage::text("user", "hi")];
        let (has_tools, names) = configure_tools_for_request(&req, &mut msgs);
        assert!(!has_tools && names.is_empty());
        assert!(msgs[0].content.contains("## Tools") && msgs[0].content.contains("read_file"));
        assert!(msgs[1].content.contains("tool_choice=\"none\""));
    }

    #[test]
    fn test_v1_11_dsml_zero_leak_suppress_and_agent_parity() {
        // 1. Non-streaming strip_dsml_tool_blocks strips full, self-closing, truncated DSML & <tool_call>, keeping prose
        let leaked = "Sure, here is the result.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"run_shell\">\n<｜DSML｜ parameter name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\nDone!";
        let cleaned = strip_dsml_tool_blocks(leaked);
        assert!(!cleaned.contains("DSML") && !cleaned.contains("run_shell"));
        assert!(cleaned.contains("Sure, here is the result.") && cleaned.contains("Done!"));

        let trunc = "Answer:\n<｜DSML｜ invoke name=\"bash\"><｜DSML｜ parameter name=\"x\" string=\"true\">echo hi";
        let cleaned_trunc = strip_dsml_tool_blocks(trunc);
        assert_eq!(cleaned_trunc, "Answer:");

        let self_close = "OK <｜DSML｜ invoke name=\"ping\"/> </｜DSML｜ calls> ready.";
        let cleaned_sc = strip_dsml_tool_blocks(self_close);
        assert!(!cleaned_sc.contains("DSML") && cleaned_sc.contains("OK") && cleaned_sc.contains("ready."));

        // 2. Streaming suppress-mode StreamToolParser strips DSML cleanly with zero delay on plain prose/fences
        let mut sp = StreamToolParser::new_suppress();
        let (p1, c1) = sp.push_content("Hello ```rust\nfn main() {}\n```\n<｜DSML｜ calls>\n");
        let (p2, c2) = sp.push_content("<｜DSML｜ invoke name=\"exec\"/></｜DSML｜ calls>\nWorld");
        let (p3, c3) = sp.finish();
        assert!(c1.is_empty() && c2.is_empty() && c3.is_empty());
        let all_p = format!("{p1}{p2}{p3}");
        assert!(!all_p.contains("DSML") && !all_p.contains("exec"));
        assert!(all_p.contains("fn main()") && all_p.contains("World"));

        // 3. RFC 8259 strict json.rs rejects leading zeros, trailing dots, incomplete exponents, and raw control chars
        assert!(parse_json("{\"a\": 01}").is_err());
        assert!(parse_json("{\"a\": 1.}").is_err());
        assert!(parse_json("{\"a\": 1e+}").is_err());
        assert!(parse_json("{\"a\": \"bad\nline\"}").is_err());
        assert!(parse_json("{\"a\": \"ok\\nline\", \"n\": -0.25e+2}").is_ok());

        // 4. validate_sampling_request_ex allows max_tokens=0 ONLY when allow_zero_max_tokens=true
        let mt0 = parse_json(r#"{"max_tokens": 0}"#).unwrap();
        assert!(validate_sampling_request_ex(&mt0, false, false).is_err());
        assert!(validate_sampling_request_ex(&mt0, false, true).is_ok());

        // 5. tool_choice="none" without tools still injects no-tools directive; Anthropic input_schema -> parameters
        let mut msgs_none = vec![ChatMessage::text("user", "hi")];
        let req_none = parse_json(r#"{"tool_choice": "none"}"#).unwrap();
        let (ht_none, _) = configure_tools_for_request(&req_none, &mut msgs_none);
        assert!(!ht_none);
        assert!(msgs_none[0].content.contains("tool_choice=\"none\""));

        let mut msgs_anth = vec![ChatMessage::text("user", "hi")];
        let req_anth = parse_json(
            r#"{"tools": [{"name": "read_file", "description": "Read a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]}"#,
        )
        .unwrap();
        let (ht_anth, names_anth) = configure_tools_for_request(&req_anth, &mut msgs_anth);
        assert!(ht_anth && names_anth == vec!["read_file".to_string()]);
        assert!(msgs_anth[0].content.contains("\"parameters\""));
        assert!(!msgs_anth[0].content.contains("\"input_schema\""));

        // 6. /v1/responses merges consecutive function_call into ONE DSML container attached to preceding assistant message
        let mut rmsgs = Vec::new();
        let r_inp = parse_json(
            r#"[
                {"role": "user", "content": "Run two tools"},
                {"role": "assistant", "content": "Checking both now."},
                {"type": "function_call", "call_id": "c1", "name": "t1", "arguments": "{\"a\":1}"},
                {"type": "function_call", "call_id": "c2", "name": "t2", "arguments": "{\"b\":2}"},
                {"type": "function_call_output", "call_id": "c1", "output": {"ok": true, "rows": 3}}
            ]"#,
        )
        .unwrap();
        append_responses_input_messages(&r_inp, false, &mut rmsgs).unwrap();
        assert_eq!(rmsgs.len(), 3, "assistant message + 2 function_calls must collapse into 1 assistant turn");
        let dsml = rmsgs[1].dsml_calls.as_deref().unwrap();
        assert_eq!(dsml.matches("<｜DSML｜ calls>").count(), 1);
        assert_eq!(dsml.matches("<｜DSML｜ invoke ").count(), 2);
        assert_eq!(rmsgs[1].tool_call_ids, vec!["c1".to_string(), "c2".to_string()]);
        assert!(rmsgs[2].content.contains("\"ok\":true") && rmsgs[2].content.contains("\"rows\":3"));

        // 7. Anthropic tool_result is_error=true prefixes [Error]
        let anth_err = parse_json(
            r#"{"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu1","is_error":true,"content":"Permission denied"}]}]}"#,
        )
        .unwrap();
        let amsgs = parse_anthropic_messages(&anth_err, false).unwrap();
        assert_eq!(amsgs.len(), 1);
        assert_eq!(amsgs[0].role, "tool");
        assert!(amsgs[0].content.starts_with("[Error] Permission denied"));

        // 8. compute_sys_prefix_split_pos aligns to 128-token boundary before first TOK_USER
        let mut pids = vec![tokenizer::TOK_BOS];
        pids.extend(std::iter::repeat(100i32).take(300)); // system+tools = 301 toks -> aligned 256
        pids.push(tokenizer::TOK_USER);
        pids.extend(std::iter::repeat(200i32).take(260)); // total = 562 -> max_prefix = 512
        assert_eq!(compute_sys_prefix_split_pos(&pids), 256);
    }
}
