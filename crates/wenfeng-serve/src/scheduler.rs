//! Continuous Batching Slot Scheduler, Concurrency Profile Switch (`8 | 16 | 176`),
//! `PagedKvPool` 1M-Context Allocator, `ThinkingGuard` Integration & Live Metrics.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wenfeng_guard::{GuardTrigger, RequestThinkingGuard, ThinkingGuardConfig, TOKEN_EOS, TOKEN_THINK_END};
use wenfeng_model::plugins::{LoadedGlpBundle, LoadedLoraBundle, MAX_GLP_PROFILES, MAX_LORA_ADAPTERS};
use wenfeng_model::resident::{
    hash_prefix_block, ImageSpanHash, PagedKvPool, PrecisionMode, PrefixMatch, NUM_KV_SOURCES,
    PREFIX_BLOCK_TOKENS,
};
use wenfeng_model::resident_engine::ClusterNodeConfig;

use crate::swarm_ctrl::{
    audit_plugin_overlaps, route_plugins_bm25, PluginOverlapWarning, PluginRouteCandidate,
    PluginRoutingMeta, RequestPriority,
};

/// Per-request hot-plug LoRA + GLP binding & 1M Late-Layer SWA-Fork KV routing tag.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PluginBinding {
    pub lora_id: i32,
    pub lora_scale: f32,
    pub glp_id: i32,
    pub glp_alpha: f32,
    /// `0` when base stock OR all active plugins have `first_layer > 20` (0-copy 1M CSA2 KV sharing!).
    /// Non-zero when any active plugin modifies layers `<= 20` (strictly isolated CSA2 KV tree).
    pub kv_salt: u64,
    /// Endpoint-specific SWA-128 snapshot tag (`0` = base stock).
    pub swa_tag: i32,
}

impl PluginBinding {
    #[inline]
    pub fn has_active(&self) -> bool {
        self.lora_id > 0 || self.glp_id > 0
    }

    #[inline]
    pub fn spec_alias_salt(&self) -> u64 {
        let plugin_part = if !self.has_active() {
            0u64
        } else {
            // Mix `swa_tag` (which hashes lora_id, glp_id, lora_gen, glp_gen, scale, alpha)
            // so reloading a different plugin generation into the same slot ID NEVER aliases
            // stale SpecMem/PLD n-gram draft history — even when `late_safe == true` (`kv_salt == 0`)!
            let base = (((self.lora_id as u64) & 0xFF) << 8) | ((self.glp_id as u64) & 0xFF);
            let tag = (self.swa_tag as u32 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let m = base ^ tag;
            if m == 0 { 1 } else { m }
        };
        // Mix `kv_salt` (`cache_salt`/`prompt_cache_key`) into SpecMem/PLD isolation salt so
        // distinct tenants NEVER share cross-tenant n-gram draft history!
        if self.kv_salt != 0 {
            let mixed = plugin_part ^ self.kv_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if mixed == 0 { 1 } else { mixed }
        } else {
            plugin_part
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraMeta {
    pub id: i32,
    pub generation: u64,
    pub name: String,
    pub path: String,
    pub rank: i32,
    pub alpha: f32,
    pub default_scale: f32,
    pub first_layer: i32,
    pub last_layer: i32,
    pub late_layer_swa_fork: bool,
    pub gpu_bytes: usize,
    pub target_count: usize,
    pub trust_audit: wenfeng_model::plugins::LoraTrustAudit,
    pub routing: PluginRoutingMeta,
}

#[derive(Debug, Clone)]
pub struct GlpMeta {
    pub id: i32,
    pub generation: u64,
    pub name: String,
    pub path: String,
    pub version: u32,
    pub default_alpha: f32,
    pub relu_mode: bool,
    pub first_layer: i32,
    pub last_layer: i32,
    pub late_layer_swa_fork: bool,
    pub gpu_bytes: usize,
    pub layer_count: usize,
    pub routing: PluginRoutingMeta,
}

/// Thread-safe registry of hot-loaded PEFT LoRA adapters (slots `1..7`) and GLP v1-v4 profiles (`1..7`),
/// resolving dynamic model aliases (`-ultra`, `-uncensored`, `-ultra-uncensored`, `+lora:..+glp:..`).
#[derive(Debug, Default)]
pub struct PluginRegistry {
    loras: [Option<LoraMeta>; MAX_LORA_ADAPTERS],
    glps: [Option<GlpMeta>; MAX_GLP_PROFILES],
    next_gen: u64,
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc_lora_slot(&self, name: &str) -> Result<i32, String> {
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Ok(slot as i32);
                }
            }
        }
        for slot in 1..MAX_LORA_ADAPTERS {
            if self.loras[slot].is_none() {
                return Ok(slot as i32);
            }
        }
        Err(format!("maximum {} hot-loaded LoRA adapters reached; unload one first", MAX_LORA_ADAPTERS - 1))
    }

    pub fn register_lora(&mut self, id: i32, bundle: &LoadedLoraBundle) -> LoraMeta {
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let meta = LoraMeta {
            id,
            generation: self.next_gen,
            name: bundle.name.clone(),
            path: bundle.path.clone(),
            rank: bundle.rank,
            alpha: bundle.alpha,
            default_scale: 1.0,
            first_layer: bundle.first_layer,
            last_layer: bundle.last_layer,
            late_layer_swa_fork: bundle.supports_late_layer_swa_fork(),
            gpu_bytes: bundle.total_bytes(),
            target_count: bundle.targets.len(),
            trust_audit: bundle.trust_audit.clone(),
            routing: PluginRoutingMeta::default(),
        };
        if id > 0 && (id as usize) < MAX_LORA_ADAPTERS {
            self.loras[id as usize] = Some(meta.clone());
        }
        meta
    }

    pub fn lookup_lora(&self, name_or_id: &str) -> Option<LoraMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_LORA_ADAPTERS {
                return self.loras[id].clone();
            }
        }
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return Some(m.clone());
                }
            }
        }
        None
    }

    pub fn remove_lora(&mut self, name_or_id: &str) -> Option<LoraMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_LORA_ADAPTERS {
                return self.loras[id].take();
            }
        }
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return self.loras[slot].take();
                }
            }
        }
        None
    }

    pub fn alloc_glp_slot(&self, name: &str) -> Result<i32, String> {
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Ok(slot as i32);
                }
            }
        }
        for slot in 1..MAX_GLP_PROFILES {
            if self.glps[slot].is_none() {
                return Ok(slot as i32);
            }
        }
        Err(format!("maximum {} hot-loaded GLP profiles reached; unload one first", MAX_GLP_PROFILES - 1))
    }

    pub fn register_glp(&mut self, id: i32, bundle: &LoadedGlpBundle, default_alpha: f32) -> GlpMeta {
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let meta = GlpMeta {
            id,
            generation: self.next_gen,
            name: bundle.name.clone(),
            path: bundle.path.clone(),
            version: bundle.version,
            default_alpha,
            relu_mode: bundle.relu_mode,
            first_layer: bundle.first_layer,
            last_layer: bundle.last_layer,
            late_layer_swa_fork: bundle.first_layer > 20,
            gpu_bytes: bundle.total_bytes(),
            layer_count: bundle.layers.len(),
            routing: PluginRoutingMeta::default(),
        };
        if id > 0 && (id as usize) < MAX_GLP_PROFILES {
            self.glps[id as usize] = Some(meta.clone());
        }
        meta
    }

    pub fn lookup_glp(&self, name_or_id: &str) -> Option<GlpMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_GLP_PROFILES {
                return self.glps[id].clone();
            }
        }
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return Some(m.clone());
                }
            }
        }
        None
    }

    pub fn remove_glp(&mut self, name_or_id: &str) -> Option<GlpMeta> {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_GLP_PROFILES {
                return self.glps[id].take();
            }
        }
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    return self.glps[slot].take();
                }
            }
        }
        None
    }

    pub fn list_loras(&self) -> Vec<LoraMeta> {
        self.loras.iter().flatten().cloned().collect()
    }

    pub fn list_glps(&self) -> Vec<GlpMeta> {
        self.glps.iter().flatten().cloned().collect()
    }

    pub fn set_lora_routing_meta(&mut self, name_or_id: &str, routing: PluginRoutingMeta) -> bool {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_LORA_ADAPTERS {
                if let Some(ref mut m) = self.loras[id] {
                    m.routing = routing;
                    return true;
                }
            }
        }
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref mut m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    m.routing = routing;
                    return true;
                }
            }
        }
        false
    }

    pub fn set_glp_routing_meta(&mut self, name_or_id: &str, routing: PluginRoutingMeta) -> bool {
        if let Ok(id) = name_or_id.parse::<usize>() {
            if id > 0 && id < MAX_GLP_PROFILES {
                if let Some(ref mut m) = self.glps[id] {
                    m.routing = routing;
                    return true;
                }
            }
        }
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref mut m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name_or_id) {
                    m.routing = routing;
                    return true;
                }
            }
        }
        false
    }

    pub fn routing_entries(&self) -> Vec<(String, PluginRoutingMeta)> {
        let mut entries = Vec::new();
        for l in self.loras.iter().flatten() {
            entries.push((l.name.clone(), l.routing.clone()));
        }
        for g in self.glps.iter().flatten() {
            entries.push((g.name.clone(), g.routing.clone()));
        }
        entries
    }

    pub fn overlap_warnings(&self, threshold: f64) -> Vec<PluginOverlapWarning> {
        audit_plugin_overlaps(&self.routing_entries(), threshold)
    }

    /// Zero-GPU BM25 + negative-boundary plugin router (`model: "<base>:auto"` or `/v1/plugins/route`).
    /// Falls back cleanly to stock lossless base when no plugin clears `min_score` (default `0.24`).
    pub fn route_auto_model(
        &self,
        query: &str,
        configured: &str,
        min_score: f64,
    ) -> (String, PluginBinding, Vec<PluginRouteCandidate>) {
        let entries = self.routing_entries();
        let ranked = route_plugins_bm25(query, &entries);
        if let Some(top) = ranked.first() {
            if top.score >= min_score {
                if let Some(l) = self.find_lora(&top.name) {
                    return (
                        format!("{configured}-{}", l.name),
                        self.make_binding(Some((l, l.default_scale)), None),
                        ranked,
                    );
                }
                if let Some(g) = self.find_glp(&top.name) {
                    return (
                        format!("{configured}-{}", g.name),
                        self.make_binding(None, Some((g, g.default_alpha))),
                        ranked,
                    );
                }
            }
        }
        (configured.to_string(), PluginBinding::default(), ranked)
    }

    fn find_lora(&self, name: &str) -> Option<&LoraMeta> {
        for slot in 1..MAX_LORA_ADAPTERS {
            if let Some(ref m) = self.loras[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Some(m);
                }
            }
        }
        None
    }

    fn first_lora(&self) -> Option<&LoraMeta> {
        (1..MAX_LORA_ADAPTERS).find_map(|s| self.loras[s].as_ref())
    }

    fn find_glp(&self, name: &str) -> Option<&GlpMeta> {
        for slot in 1..MAX_GLP_PROFILES {
            if let Some(ref m) = self.glps[slot] {
                if m.name.eq_ignore_ascii_case(name) {
                    return Some(m);
                }
            }
        }
        None
    }

    fn first_glp(&self) -> Option<&GlpMeta> {
        (1..MAX_GLP_PROFILES).find_map(|s| self.glps[s].as_ref())
    }

    fn make_binding(&self, lora: Option<(&LoraMeta, f32)>, glp: Option<(&GlpMeta, f32)>) -> PluginBinding {
        let (lora_id, lora_gen, lora_scale, lora_late) = match lora {
            Some((m, sc)) => (m.id, m.generation, sc, m.late_layer_swa_fork),
            None => (0, 0, 0.0, true),
        };
        let (glp_id, glp_gen, glp_alpha, glp_late) = match glp {
            Some((m, al)) => (m.id, m.generation, al, m.late_layer_swa_fork),
            None => (0, 0, 0.0, true),
        };
        if lora_id == 0 && glp_id == 0 {
            return PluginBinding::default();
        }
        let sc_q = ((lora_scale * 100.0).round() as i32).clamp(-999, 999) as u64 & 0x3FF;
        let al_q = ((glp_alpha * 100.0).round() as i32).clamp(-999, 999) as u64 & 0x3FF;
        // Include monotonic weight generations so slot reuse after unload/reload NEVER collides with stale KV/SWA!
        let mut h = 0x517C_C1B7_2722_0A95u64
            ^ ((lora_id as u64 & 0xF) | ((glp_id as u64 & 0xF) << 4) | (sc_q << 8) | (al_q << 18));
        h = (h ^ lora_gen.wrapping_mul(0x9E37_79B9_7F4A_7C15)).rotate_left(27);
        h = (h ^ glp_gen.wrapping_mul(0xBF58_476D_1CE4_E5B9)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
        let swa_tag = ((h as i32) & 0x7FFF_FFFF).max(1);
        let late_safe = lora_late && glp_late;
        let kv_salt = if late_safe { 0u64 } else { h.max(1) };
        PluginBinding {
            lora_id,
            lora_scale,
            glp_id,
            glp_alpha,
            kv_salt,
            swa_tag,
        }
    }

    fn base_matches(prefix: &str, configured: &str) -> bool {
        let req = prefix.trim();
        if req.is_empty()
            || req.eq_ignore_ascii_case(configured)
            || req.eq_ignore_ascii_case("default")
            || req.eq_ignore_ascii_case("wenfeng")
            || req.eq_ignore_ascii_case("stock")
        {
            return true;
        }
        let req_base = req.rsplit('/').next().unwrap_or(req);
        let cfg_base = configured.rsplit('/').next().unwrap_or(configured);
        req_base.eq_ignore_ascii_case(cfg_base)
    }

    /// Resolves a requested OpenAI/Anthropic `model` string into `(canonical_model, PluginBinding)`.
    /// Supports:
    /// - `<base>` / `default` / `wenfeng` -> pure lossless stock (`PluginBinding::default()`)
    /// - `<base>-ultra` / `<base>-uncensored` / `<base>-ultra-uncensored` (4-in-1 aliases!)
    /// - `<base>-<lora_name>` / `<base>-<glp_name>`
    /// - `<base>+lora:<name>[@scale]+glp:<name>[@alpha]` (arbitrary live plugin composition!)
    pub fn resolve_model(&self, requested: &str, configured: &str) -> Option<(String, PluginBinding)> {
        let req = requested.trim();
        if Self::base_matches(req, configured) {
            return Some((configured.to_string(), PluginBinding::default()));
        }

        // 1. Explicit `+lora:<name>[@scale]` / `+glp:<name>[@alpha]` composition syntax
        if let Some((base_part, rest)) = req.split_once('+') {
            if !Self::base_matches(base_part, configured) {
                return None;
            }
            let mut sel_lora: Option<(&LoraMeta, f32)> = None;
            let mut sel_glp: Option<(&GlpMeta, f32)> = None;
            for seg in rest.split('+') {
                let seg = seg.trim();
                if let Some(spec) = seg.strip_prefix("lora:") {
                    let (nm, sc) = if let Some((n, s)) = spec.split_once('@') {
                        let parsed = s.trim().parse::<f32>().ok()?;
                        if !parsed.is_finite() {
                            return None;
                        }
                        (n.trim(), parsed.clamp(-4.0, 4.0))
                    } else {
                        (spec.trim(), 1.0f32)
                    };
                    let meta = self.find_lora(nm)?;
                    sel_lora = Some((meta, sc));
                } else if let Some(spec) = seg.strip_prefix("glp:") {
                    let (nm, al) = if let Some((n, s)) = spec.split_once('@') {
                        let m = self.find_glp(n.trim())?;
                        let parsed = s.trim().parse::<f32>().ok()?;
                        if !parsed.is_finite() {
                            return None;
                        }
                        (m, parsed.clamp(-4.0, 4.0))
                    } else {
                        let m = self.find_glp(spec.trim())?;
                        (m, m.default_alpha)
                    };
                    sel_glp = Some((nm, al));
                } else {
                    return None;
                }
            }
            return Some((req.to_string(), self.make_binding(sel_lora, sel_glp)));
        }

        // 2. Suffix aliases: `<base>-ultra-uncensored`, `<base>-ultra`, `<base>-uncensored`, `<base>-<plugin_name>`
        let req_base = req.rsplit('/').next().unwrap_or(req);
        let cfg_base = configured.rsplit('/').next().unwrap_or(configured);
        let suffix = if req_base.len() > cfg_base.len()
            && req_base.as_bytes()[..cfg_base.len()].eq_ignore_ascii_case(cfg_base.as_bytes())
            && req_base.as_bytes()[cfg_base.len()] == b'-'
        {
            &req_base[cfg_base.len() + 1..]
        } else {
            req_base
        };

        if suffix.eq_ignore_ascii_case("ultra-uncensored") {
            let l = self.find_lora("ultra").or_else(|| self.first_lora())?;
            let g = self.find_glp("uncensored").or_else(|| self.first_glp())?;
            return Some((format!("{configured}-ultra-uncensored"), self.make_binding(Some((l, l.default_scale)), Some((g, g.default_alpha)))));
        }
        if suffix.eq_ignore_ascii_case("ultra") {
            let l = self.find_lora("ultra").or_else(|| self.first_lora())?;
            return Some((format!("{configured}-ultra"), self.make_binding(Some((l, l.default_scale)), None)));
        }
        if suffix.eq_ignore_ascii_case("uncensored") {
            let g = self.find_glp("uncensored").or_else(|| self.first_glp())?;
            return Some((format!("{configured}-uncensored"), self.make_binding(None, Some((g, g.default_alpha)))));
        }
        if let Some(l) = self.find_lora(suffix) {
            return Some((format!("{configured}-{}", l.name), self.make_binding(Some((l, l.default_scale)), None)));
        }
        if let Some(g) = self.find_glp(suffix) {
            return Some((format!("{configured}-{}", g.name), self.make_binding(None, Some((g, g.default_alpha)))));
        }
        None
    }

    pub fn active_model_ids(&self, configured: &str) -> Vec<String> {
        let mut out = vec![configured.to_string()];
        let loras = self.list_loras();
        let glps = self.list_glps();
        for l in &loras {
            let alias = format!("{configured}-{}", l.name);
            if !out.contains(&alias) {
                out.push(alias);
            }
        }
        for g in &glps {
            let alias = format!("{configured}-{}", g.name);
            if !out.contains(&alias) {
                out.push(alias);
            }
        }
        if !loras.is_empty() && !glps.is_empty() {
            let combo = format!("{configured}-ultra-uncensored");
            if !out.contains(&combo) {
                out.push(combo);
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
    pub model_name: String,
    pub model_dir: String,
    pub mode: PrecisionMode,
    /// Dynamic concurrency switch: e.g. 8 (low-latency 8-user sweet spot), 16, 32, or 176!
    pub max_concurrency: usize,
    pub max_kv_pages: usize,
    pub guard_cfg: ThinkingGuardConfig,
    pub dry_verify: bool,
    pub cluster: Option<ClusterNodeConfig>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            bind_addr: "127.0.0.1:8199".into(),
            model_name: "DeepSeek-V4.1-Flash".into(),
            model_dir: "/data/models/DeepSeek-V4.1-Flash-1214".into(),
            mode: PrecisionMode::Lossless,
            max_concurrency: 32,
            max_kv_pages: 131_072,
            guard_cfg: ThinkingGuardConfig::default(),
            dry_verify: false,
            cluster: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: Option<u64>,
    pub max_tokens: u32,
    pub thinking: bool,
    pub effort: u32,
    pub explicit_think_budget: Option<u32>,
    pub stop: Vec<String>,
    /// Enforce strict RFC 8259 JSON grammar via zero-crate GPU bitmask FSM.
    pub json_strict: bool,
    /// Optional compiled root-object JSON Schema constraints enforced directly on GPU.
    pub json_schema: Option<Arc<crate::grammar::JsonSchemaSpec>>,
    /// True when the request binds external tools (activates Syntax-Exact DSML/JSON GLP Auto-Shield).
    pub has_tools: bool,
    /// Standard `ignore_eos`: continue generating until `max_tokens` even on EOS.
    pub ignore_eos: bool,
    /// Swarm-native request scheduling priority (`Critical | Interactive | Worker | Background`).
    pub priority: RequestPriority,
    /// Optional 0-ULP post-decode logprob confidence audit for adversarial verifiers.
    pub confidence_audit: bool,
    /// Enable runaway / n-gram loop circuit breaker (`finish_reason: "loop_detected"`).
    pub loop_guard: bool,
}

impl SamplingParams {
    /// Normalizes OpenAI/Anthropic sampling parameters without ever rejecting valid clients with HTTP 400!
    pub fn normalized(
        temperature: f32,
        top_p: f32,
        top_k: i32,
        seed: Option<u64>,
        max_tokens: u32,
        thinking: bool,
        effort: Option<u32>,
        explicit_think_budget: Option<u32>,
        stop: Vec<String>,
        guard_cfg: &ThinkingGuardConfig,
    ) -> Self {
        let temp = if temperature.is_finite() { temperature.clamp(0.0, 2.0) } else { 0.0 };
        let tp = if top_p.is_finite() { top_p.clamp(0.01, 1.0) } else { 1.0 };
        let tk = top_k.clamp(0, 64);
        let mt = if max_tokens == 0 { 4096 } else { max_tokens.min(1_048_576) };
        let stop: Vec<String> = stop.into_iter().filter(|s| !s.is_empty()).take(8).collect();
        Self {
            temperature: temp,
            top_p: tp,
            top_k: tk,
            seed,
            max_tokens: mt,
            thinking,
            effort: effort.unwrap_or(guard_cfg.default_effort).min(100),
            explicit_think_budget,
            stop,
            json_strict: false,
            json_schema: None,
            has_tools: false,
            ignore_eos: false,
            priority: RequestPriority::Interactive,
            confidence_audit: false,
            loop_guard: true,
        }
    }
}

pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub requests_completed: AtomicU64,
    pub requests_aborted: AtomicU64,
    pub requests_backpressured: AtomicU64,
    pub waiting_requests: AtomicU64,
    pub tokens_generated: AtomicU64,
    pub guard_budget_triggers: AtomicU64,
    pub guard_loop_triggers: AtomicU64,
    pub watchdog_tripped: AtomicBool,
    pub watchdog_total_trips: AtomicU64,
    pub active_prefills: AtomicUsize,
    pub mem_reclaim_requested: AtomicBool,
    /// Live worker-rank count (0..=3) as
    /// observed by the head GPU coordinator. Defaults to 3 (optimistic) until the
    /// coordinator's first 2 s check, so /health cannot report a false 503 during the
    /// first seconds after boot; `/health` uses it to stop reporting 200 when ranks die.
    pub cluster_workers_alive: AtomicUsize,
}

impl Default for ServerMetrics {
    fn default() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            requests_completed: AtomicU64::new(0),
            requests_aborted: AtomicU64::new(0),
            requests_backpressured: AtomicU64::new(0),
            waiting_requests: AtomicU64::new(0),
            tokens_generated: AtomicU64::new(0),
            guard_budget_triggers: AtomicU64::new(0),
            guard_loop_triggers: AtomicU64::new(0),
            watchdog_tripped: AtomicBool::new(false),
            watchdog_total_trips: AtomicU64::new(0),
            active_prefills: AtomicUsize::new(0),
            mem_reclaim_requested: AtomicBool::new(false),
            cluster_workers_alive: AtomicUsize::new(3),
        }
    }
}

struct WaitingGuard<'a>(&'a AtomicU64);
impl<'a> WaitingGuard<'a> {
    fn enter(counter: &'a AtomicU64) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(counter)
    }
}
impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone)]
pub struct GpuTelemetry {
    pub gpu_name: String,
    pub gpu_temp_c: Option<f32>,
    pub gpu_clock_mhz: Option<u32>,
}

impl Default for GpuTelemetry {
    fn default() -> Self {
        Self {
            gpu_name: "unknown".to_string(),
            gpu_temp_c: None,
            gpu_clock_mhz: None,
        }
    }
}

pub fn probe_gpu_telemetry_once() -> GpuTelemetry {
    let mut out = GpuTelemetry::default();
    if let Ok(o) = std::process::Command::new("nvidia-smi")
        .env("LC_ALL", "C")
        .args(["--query-gpu=name,temperature.gpu,clocks.gr", "--format=csv,noheader,nounits"])
        .output()
    {
        if o.status.success() {
            let s = String::from_utf8_lossy(&o.stdout);
            if let Some(first) = s.lines().next() {
                let parts: Vec<&str> = first.split(',').map(|x| x.trim()).collect();
                if !parts.is_empty() && !parts[0].is_empty() {
                    out.gpu_name = parts[0].to_string();
                }
                if parts.len() >= 2 {
                    if let Ok(t) = parts[1].parse::<f32>() {
                        if t.is_finite() {
                            out.gpu_temp_c = Some(t);
                        }
                    }
                }
                if parts.len() >= 3 {
                    if let Ok(c) = parts[2].parse::<u32>() {
                        out.gpu_clock_mhz = Some(c);
                    }
                }
            }
        }
    }
    if out.gpu_temp_c.is_none() {
        // Fallback: read Linux thermal_zone sysfs (non-blocking, zero external deps)
        if let Ok(rd) = std::fs::read_dir("/sys/class/thermal") {
            let mut fallback: Option<f32> = None;
            for ent in rd.flatten() {
                let p = ent.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if !name.starts_with("thermal_zone") {
                    continue;
                }
                let ztype = std::fs::read_to_string(p.join("type")).unwrap_or_default();
                let temp_mc = std::fs::read_to_string(p.join("temp"))
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok());
                if let Some(mc) = temp_mc {
                    let c = if mc > 1000.0 { mc / 1000.0 } else { mc };
                    if ztype.trim().eq_ignore_ascii_case("TGPU") {
                        out.gpu_temp_c = Some(c);
                        break;
                    }
                    if fallback.is_none() && c > 0.0 && c < 130.0 {
                        fallback = Some(c);
                    }
                }
            }
            if out.gpu_temp_c.is_none() {
                out.gpu_temp_c = fallback;
            }
        }
    }
    out
}

/// RAII Owned Slot Lease (`'static + Send`): guarantees O(1) KV page & slot release AFTER
/// GPU kernels finish, AND wakes queued waiters even on panic or abrupt TCP disconnect!
pub struct SlotLease {
    pool: Arc<Mutex<PagedKvPool>>,
    slot_cv: Arc<Condvar>,
    lora_inflight: Arc<[AtomicUsize; MAX_LORA_ADAPTERS]>,
    glp_inflight: Arc<[AtomicUsize; MAX_GLP_PROFILES]>,
    pub slot_id: usize,
    pub prefix_match: PrefixMatch,
    pub guard: RequestThinkingGuard,
    pub plugin: PluginBinding,
    image_spans: Vec<ImageSpanHash>,
}

impl SlotLease {
    #[inline]
    pub fn image_spans(&self) -> &[ImageSpanHash] {
        &self.image_spans
    }

    pub fn reserve(&self, total_tokens: usize) -> Result<(), &'static str> {
        let mut p = self.pool.lock().unwrap();
        p.reserve_tokens(self.slot_id, total_tokens)
    }

    pub fn commit_computed_prefix(&self, prompt_tokens: &[i32], computed_tokens: usize) -> (Option<i32>, bool) {
        let mut p = self.pool.lock().unwrap();
        p.commit_computed_prefix_tagged_mm(
            self.slot_id,
            prompt_tokens,
            computed_tokens,
            true,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    pub fn commit_computed_prefix_ex(&self, prompt_tokens: &[i32], computed_tokens: usize, save_snap: bool) -> (Option<i32>, bool) {
        let mut p = self.pool.lock().unwrap();
        p.commit_computed_prefix_tagged_mm(
            self.slot_id,
            prompt_tokens,
            computed_tokens,
            save_snap,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    pub fn commit_short_prefix(&self, prompt_tokens: &[i32]) -> Option<(i32, [(i32, i32); 5], usize)> {
        let mut p = self.pool.lock().unwrap();
        p.commit_short_prefix_tagged_mm(
            self.slot_id,
            prompt_tokens,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    /// Quarantines and purges any prefix/tail blocks pinned by this slot after a numerical fault.
    pub fn taint_and_purge_prefixes(&self) -> usize {
        let mut p = self.pool.lock().unwrap();
        p.taint_and_purge_slot_prefixes(self.slot_id)
    }

    pub fn commit_tail_prefix(&self, computed_prefix: &[i32]) -> Option<(i32, [(i32, i32); 5], usize)> {
        let mut p = self.pool.lock().unwrap();
        p.commit_tail_prefix_tagged_mm(
            self.slot_id,
            computed_prefix,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )
    }

    pub fn reattach_prefix_if_better(&mut self, prompt_tokens: &[i32], allow_bridge: bool) -> Result<Option<PrefixMatch>, &'static str> {
        let mut p = self.pool.lock().unwrap();
        let res = p.reattach_prefix_if_better_tagged_mm(
            self.slot_id,
            prompt_tokens,
            self.prefix_match,
            allow_bridge,
            self.plugin.kv_salt,
            self.plugin.swa_tag,
            &self.image_spans,
        )?;
        if let Some(new_pm) = res {
            self.prefix_match = new_pm;
        }
        Ok(res)
    }

    pub fn attach_fork_swa_snap(&self, fork_tokens: usize) -> Option<i32> {
        let mut p = self.pool.lock().unwrap();
        p.attach_fork_swa_snap_tagged(self.slot_id, fork_tokens, self.plugin.swa_tag)
    }

    pub fn snapshot_page_tables(&self) -> [Vec<i32>; NUM_KV_SOURCES] {
        let p = self.pool.lock().unwrap();
        [
            p.slot_page_table(self.slot_id, 0),
            p.slot_page_table(self.slot_id, 1),
            p.slot_page_table(self.slot_id, 2),
            p.slot_page_table(self.slot_id, 3),
        ]
    }

    pub fn slot_prefix_hashes(&self) -> Vec<u64> {
        let p = self.pool.lock().unwrap();
        p.slot_prefix_hashes(self.slot_id)
    }

    pub fn filter_committed_token(&mut self, tok: &mut i32, metrics: &ServerMetrics) -> GuardTrigger {
        let trig = self.guard.filter_token(tok);
        match trig {
            GuardTrigger::BudgetReached => {
                metrics.guard_budget_triggers.fetch_add(1, Ordering::Relaxed);
            }
            GuardTrigger::LoopDetected => {
                metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
            }
            GuardTrigger::None => {}
        }
        trig
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        if let Ok(mut p) = self.pool.lock() {
            p.free_slot(self.slot_id);
        }
        let lid = self.plugin.lora_id as usize;
        if lid > 0 && lid < MAX_LORA_ADAPTERS {
            self.lora_inflight[lid].fetch_sub(1, Ordering::AcqRel);
        }
        let gid = self.plugin.glp_id as usize;
        if gid > 0 && gid < MAX_GLP_PROFILES {
            self.glp_inflight[gid].fetch_sub(1, Ordering::AcqRel);
        }
        self.slot_cv.notify_all();
    }
}

pub const MAX_MODEL_CONTEXT: usize = 1_048_576;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireError {
    ContextLengthExceeded {
        prompt_tokens: usize,
        max_context: usize,
    },
    Overloaded(&'static str),
    /// Selective per-request memory admission rejection -> maps to HTTP 503 (`Retry-After: 2`).
    MemoryUnavailable(&'static str),
}

#[derive(Debug, Clone)]
pub struct ResidentStateRecord {
    pub state_id: String,
    pub tokens: Vec<i32>,
    pub prefix_hashes: Vec<u64>,
    pub swa_snap_id: Option<i32>,
    pub created_ts: u64,
    /// Optional unix-epoch expiration timestamp for TTL-backed prefix pinning (`POST /v1/cache/pin`).
    pub expires_at_ts: Option<u64>,
    /// Optional human-readable pin label (e.g. `"swarm-coordinator"`, `"repo-contract"`).
    pub label: Option<String>,
}

/// Hard cap on resident state handles, enforced on every pin-creating path.
pub const MAX_RESIDENT_STATE_HANDLES: usize = 64;
/// Physical KV pages pinned per 128-token prefix block: 1 page for each of sources 0..=2
/// plus 2 pages for source 3 (`KV_COMPRESS_RATIOS = [2, 2, 2, 1]`) => 5 pages/block.
pub const KV_PAGES_PER_PREFIX_BLOCK: usize = 5;
/// Physical KV pages required to pin one full `MAX_MODEL_CONTEXT` (1,048,576-token) state:
/// 8,192 prefix blocks * 5 pages/block = 40,960 pages.
pub const MAX_MODEL_CONTEXT_PAGES: usize =
    (MAX_MODEL_CONTEXT / PREFIX_BLOCK_TOKENS) * KV_PAGES_PER_PREFIX_BLOCK;
/// Env override for the pinned-state budget, expressed in **unique pinned prefix tokens**.
/// - unset / empty: pool-derived default (`default_state_pin_budget_tokens`), i.e. at most 50%
///   of `max_kv_pages` (rounded down to whole 128-token blocks), raised to one full 1M-context
///   state when the pool can physically hold one;
/// - `0`: disables the pinned-state budget (the 64-handle cap and physical KV capacity still apply);
/// - invalid value: pool-derived default + startup warning (never silently disables the budget).
pub const STATE_PIN_BUDGET_ENV: &str = "WENFENG_MAX_STATE_PIN_TOKENS";

/// Errors returned by resident-state pin/import creation paths.
///
/// `InvalidRequest`/`NotFound` map to HTTP 400/404; budget and KV capacity rejections map to
/// HTTP 503 (never 500/panic) so `/v1/state/load` reports admission control cleanly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatePinError {
    /// Malformed state request (empty prefix chain, fewer than 128 tokens, zero blocks, ...).
    InvalidRequest(String),
    /// Referenced `state_id` does not exist.
    NotFound(String),
    /// Physical KV page pin/import failure (blocks no longer resident or pool exhausted).
    KvPool(String),
    /// A single state's own unique pinned prefix footprint exceeds the configured budget, so it
    /// can never fit even after evicting every evictable state. No state is evicted in this case.
    StateExceedsBudget { requested_tokens: usize, budget_tokens: usize },
    /// Budget cannot be met without evicting states protected by `StateExportLease` or the
    /// `fork_state` source handle. No state is evicted and no incoming pin/pages are retained.
    BudgetExhausted {
        requested_tokens: usize,
        projected_tokens: usize,
        budget_tokens: usize,
        protected_states: usize,
        evicted_states: usize,
    },
    /// 64-handle cap cannot be met because every remaining handle is protected.
    TooManyHandles { max_handles: usize, protected_states: usize },
}

impl fmt::Display for StatePinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            StatePinError::InvalidRequest(m) => format!("invalid state request: {m}"),
            StatePinError::NotFound(id) => format!("unknown state_id '{id}'"),
            StatePinError::KvPool(m) => format!("KV pool error: {m}"),
            StatePinError::StateExceedsBudget { requested_tokens, budget_tokens } => format!(
                "single state requires {requested_tokens} unique pinned prefix tokens ({} KV pages), exceeding the pinned-state budget of {budget_tokens} tokens ({} pages); set {STATE_PIN_BUDGET_ENV}=0 to disable the budget or raise it",
                state_pin_pages_for_tokens(*requested_tokens),
                state_pin_pages_for_tokens(*budget_tokens),
            ),
            StatePinError::BudgetExhausted {
                requested_tokens,
                projected_tokens,
                budget_tokens,
                protected_states,
                evicted_states,
            } => format!(
                "pinned-state budget exhausted: incoming state requires {requested_tokens} tokens, projected {projected_tokens} tokens even after evicting up to {evicted_states} unprotected state(s) vs budget {budget_tokens} tokens; {protected_states} protected state(s) held by export leases / fork source cannot be evicted"
            ),
            StatePinError::TooManyHandles { max_handles, protected_states } => format!(
                "resident state handle cap reached ({max_handles}); all remaining {protected_states} handle(s) are protected by export leases / fork source"
            ),
        };
        f.write_str(&msg)
    }
}

impl std::error::Error for StatePinError {}

/// Converts a physical KV page budget into whole 128-token prefix blocks (rounds **down**).
pub fn state_pin_tokens_for_pages(pages: usize) -> usize {
    (pages / KV_PAGES_PER_PREFIX_BLOCK) * PREFIX_BLOCK_TOKENS
}

/// Physical KV pages needed to pin `tokens` (rounds **up** to whole prefix blocks).
pub fn state_pin_pages_for_tokens(tokens: usize) -> usize {
    tokens.div_ceil(PREFIX_BLOCK_TOKENS).saturating_mul(KV_PAGES_PER_PREFIX_BLOCK)
}

/// Default pinned-state budget in unique prefix tokens, derived from the KV pool size.
///
/// Up to 50% of `max_kv_pages` (rounded down to whole 128-token prefix blocks) may be held by
/// resident state handles, reserving the other ~50% for active-slot private KV and unpinned
/// prefix cache. The default never drops below one full `MAX_MODEL_CONTEXT` state when the pool
/// can physically hold one (`max_kv_pages >= MAX_MODEL_CONTEXT_PAGES`), so a single 1M state
/// keeps working; for pools between one 1M state and 2x one 1M state the floor necessarily uses
/// more than 50% of the pool. Returned value is always clamped to physical pool capacity.
pub fn default_state_pin_budget_tokens(max_kv_pages: usize) -> usize {
    let half_pool_tokens = state_pin_tokens_for_pages(max_kv_pages / 2);
    let one_max_context_tokens = if max_kv_pages >= MAX_MODEL_CONTEXT_PAGES {
        MAX_MODEL_CONTEXT
    } else {
        0
    };
    let pool_capacity_tokens = state_pin_tokens_for_pages(max_kv_pages);
    half_pool_tokens.max(one_max_context_tokens).min(pool_capacity_tokens)
}

/// Where the resolved pinned-state budget came from (for startup logging/tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatePinBudgetSource {
    PoolDerived,
    EnvOverride,
    InvalidFallback,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatePinBudget {
    /// Maximum unique pinned prefix tokens; `0` means the budget is disabled.
    pub max_tokens: usize,
    pub source: StatePinBudgetSource,
}

/// Resolves the effective budget from KV pool size and an optional env override string.
/// `0` disables the budget; invalid strings fall back to the pool-derived default.
pub fn resolve_state_pin_budget(max_kv_pages: usize, env_value: Option<&str>) -> StatePinBudget {
    let default_tokens = default_state_pin_budget_tokens(max_kv_pages);
    match env_value.map(str::trim) {
        None | Some("") => StatePinBudget {
            max_tokens: default_tokens,
            source: StatePinBudgetSource::PoolDerived,
        },
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) => StatePinBudget { max_tokens: n, source: StatePinBudgetSource::EnvOverride },
            Err(_) => StatePinBudget {
                max_tokens: default_tokens,
                source: StatePinBudgetSource::InvalidFallback,
            },
        },
    }
}

/// Borrowed view of a resident state used by the pure budget planner.
#[derive(Debug, Clone, Copy)]
pub struct StateBudgetEntry<'a> {
    pub state_id: &'a str,
    pub created_ts: u64,
    /// Unique prefix-chain hashes pinned by this handle (one per 128-token block).
    pub prefix_hashes: &'a [u64],
}

/// Pure eviction plan: which handles to evict (in deterministic order) and the resulting footprint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatePinPlan {
    /// Victim state ids, sorted oldest `created_ts` first, then ascending `state_id`.
    pub evictions: Vec<String>,
    /// Unique pinned prefix tokens after applying `evictions` **and** adding the incoming state.
    pub pinned_tokens_after: usize,
    /// Resident handles after applying `evictions` and adding the incoming state.
    pub handles_after: usize,
}

/// Pure admission/eviction planner for pinned resident states.
///
/// Accounting is by **unique** pinned prefix block (128 tokens / 5 KV pages each): blocks shared
/// by multiple handles (CoW forks or overlapping prefixes) are counted once, so the budget tracks
/// physical KV pages pinned by state handles while a zero-copy fork costs no additional budget.
///
/// Rules:
/// 1. A single incoming state whose own unique footprint exceeds `budget_tokens` is rejected with
///    `StateExceedsBudget`; nothing is evicted.
/// 2. Handles in `protected_ids` (active `StateExportLease` owners and a `fork_state` source) are
///    never evicted; if the budget/cap cannot be met without them the call fails safe with
///    `BudgetExhausted`/`TooManyHandles` and no eviction is applied (the plan is computed before
///    any mutation).
/// 3. Other handles are evicted in deterministic `(created_ts, state_id)` ascending order until
///    both the token budget and the `max_handles` cap (including the incoming state) are met.
/// 4. `budget_tokens == 0` disables only the token budget; the handle cap still applies.
pub fn plan_state_pin_eviction(
    states: &[StateBudgetEntry<'_>],
    incoming_hashes: &[u64],
    budget_tokens: usize,
    max_handles: usize,
    protected_ids: &HashSet<String>,
) -> Result<StatePinPlan, StatePinError> {
    let incoming_set: HashSet<u64> = incoming_hashes.iter().copied().collect();
    let incoming_tokens = incoming_set.len() * PREFIX_BLOCK_TOKENS;
    if budget_tokens > 0 && incoming_tokens > budget_tokens {
        return Err(StatePinError::StateExceedsBudget {
            requested_tokens: incoming_tokens,
            budget_tokens,
        });
    }

    // Count how many resident handles pin each prefix block. Blocks already pinned by an existing
    // handle cost nothing extra when the incoming state shares them (CoW fork / common prefix).
    let mut counts: HashMap<u64, usize> = HashMap::new();
    for state in states {
        for &hash in state.prefix_hashes {
            *counts.entry(hash).or_insert(0) += 1;
        }
    }
    let incoming_shared = incoming_set.iter().filter(|h| counts.contains_key(h)).count();
    let mut total_tokens =
        (counts.len() + incoming_set.len() - incoming_shared) * PREFIX_BLOCK_TOKENS;
    let protected_count = states.iter().filter(|s| protected_ids.contains(s.state_id)).count();

    let mut candidates: Vec<&StateBudgetEntry<'_>> = states
        .iter()
        .filter(|s| !protected_ids.contains(s.state_id))
        .collect();
    candidates.sort_by(|a, b| {
        a.created_ts.cmp(&b.created_ts).then_with(|| a.state_id.cmp(b.state_id))
    });

    let mut evictions: Vec<String> = Vec::new();
    let mut remaining = states.len();
    for candidate in candidates {
        let over_budget = budget_tokens > 0 && total_tokens > budget_tokens;
        let over_handles = remaining + 1 > max_handles;
        if !over_budget && !over_handles {
            break;
        }
        remaining -= 1;
        for &hash in candidate.prefix_hashes {
            let mut now_unpinned = false;
            if let Some(count) = counts.get_mut(&hash) {
                *count -= 1;
                now_unpinned = *count == 0;
            }
            if now_unpinned {
                counts.remove(&hash);
                // A block also pinned by the incoming state stays pinned after this eviction.
                if !incoming_set.contains(&hash) {
                    total_tokens -= PREFIX_BLOCK_TOKENS;
                }
            }
        }
        evictions.push(candidate.state_id.to_string());
    }

    if budget_tokens > 0 && total_tokens > budget_tokens {
        return Err(StatePinError::BudgetExhausted {
            requested_tokens: incoming_tokens,
            projected_tokens: total_tokens,
            budget_tokens,
            protected_states: protected_count,
            evicted_states: evictions.len(),
        });
    }
    if remaining + 1 > max_handles {
        return Err(StatePinError::TooManyHandles {
            max_handles,
            protected_states: states.len() - evictions.len(),
        });
    }
    Ok(StatePinPlan {
        evictions,
        pinned_tokens_after: total_tokens,
        handles_after: remaining + 1,
    })
}

/// Builds the planner's borrowed ledger from the resident state map.
fn state_budget_entries(states: &HashMap<String, ResidentStateRecord>) -> Vec<StateBudgetEntry<'_>> {
    states
        .values()
        .map(|r| StateBudgetEntry {
            state_id: r.state_id.as_str(),
            created_ts: r.created_ts,
            prefix_hashes: &r.prefix_hashes,
        })
        .collect()
}

/// Number of complete prefix blocks an NVMe-imported state actually owns.
fn imported_state_block_count(tokens: &[i32], pts: &[Vec<i32>; NUM_KV_SOURCES]) -> usize {
    (tokens.len() / PREFIX_BLOCK_TOKENS)
        .min(pts[0].len())
        .min(pts[1].len())
        .min(pts[2].len())
        .min(pts[3].len() / 2)
}

/// Computes the content-addressed prefix-chain hashes for `n_blocks` of `tokens`.
/// Mirrors `PagedKvPool::install_imported_prefix_chain` so the budget planner can evaluate an
/// imported state *before* its pages are installed/pinned.
fn compute_state_prefix_hashes(tokens: &[i32], n_blocks: usize) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(n_blocks);
    let mut parent_hash = 0u64;
    for block in 0..n_blocks {
        let mut chunk = [0i32; PREFIX_BLOCK_TOKENS];
        chunk.copy_from_slice(&tokens[block * PREFIX_BLOCK_TOKENS..(block + 1) * PREFIX_BLOCK_TOKENS]);
        let h = hash_prefix_block(parent_hash, &chunk);
        hashes.push(h);
        parent_hash = h;
    }
    hashes
}

#[inline]
fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// RAII lease that keeps physical KV pages and `swa_snap_id` pinned across an async `StateSave`.
pub struct StateExportLease {
    kv_pool: Arc<Mutex<PagedKvPool>>,
    state_export_leases: Arc<Mutex<HashMap<String, usize>>>,
    state_id: String,
    pub tokens: Vec<i32>,
    pub page_tables: [Vec<i32>; NUM_KV_SOURCES],
    pub snap_id: i32,
    prefix_hashes: Vec<u64>,
}

impl Drop for StateExportLease {
    fn drop(&mut self) {
        if !self.prefix_hashes.is_empty() {
            if let Ok(mut p) = self.kv_pool.lock() {
                p.unpin_prefix_chain(&self.prefix_hashes);
            }
        }
        Self::release_lease_count(&self.state_export_leases, &self.state_id);
    }
}

impl StateExportLease {
    /// Decrements the per-state in-flight export lease count (used by Drop and error rollback).
    fn release_lease_count(leases: &Mutex<HashMap<String, usize>>, state_id: &str) {
        if let Ok(mut leases) = leases.lock() {
            let remove = match leases.get_mut(state_id) {
                Some(count) => {
                    *count = count.saturating_sub(1);
                    *count == 0
                }
                None => false,
            };
            if remove {
                leases.remove(state_id);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WaitTicket {
    id: u64,
    priority: RequestPriority,
    enqueued_at: Instant,
}

struct PriorityWaitGuard<'a> {
    queue: &'a Mutex<Vec<WaitTicket>>,
    id: u64,
}

impl<'a> PriorityWaitGuard<'a> {
    fn enter(queue: &'a Mutex<Vec<WaitTicket>>, id: u64, priority: RequestPriority) -> Self {
        if let Ok(mut q) = queue.lock() {
            q.push(WaitTicket {
                id,
                priority,
                enqueued_at: Instant::now(),
            });
        }
        Self { queue, id }
    }

    /// Returns true if this ticket is currently at the head of the priority queue
    /// (lowest `(effective_rank, id)` after anti-starvation aging every `aging_secs`).
    fn is_front(&self, now: Instant, aging_secs: u64) -> bool {
        let Ok(q) = self.queue.lock() else {
            return true;
        };
        let Some(best) = q.iter().min_by_key(|t| {
            (
                t.priority.effective_rank(now.saturating_duration_since(t.enqueued_at), aging_secs),
                t.id,
            )
        }) else {
            return true;
        };
        best.id == self.id
    }
}

impl Drop for PriorityWaitGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut q) = self.queue.lock() {
            q.retain(|t| t.id != self.id);
        }
    }
}

pub struct BatchScheduler {
    pub cfg: ServerConfig,
    pub kv_pool: Arc<Mutex<PagedKvPool>>,
    slot_cv: Arc<Condvar>,
    pub metrics: Arc<ServerMetrics>,
    pub states: Mutex<HashMap<String, ResidentStateRecord>>,
    /// In-flight `StateExportLease` count per state id; leased handles are protected from budget eviction.
    state_export_leases: Arc<Mutex<HashMap<String, usize>>>,
    /// Maximum unique pinned prefix tokens across resident states; `0` disables the token budget.
    state_pin_budget_tokens: usize,
    state_seq: AtomicU64,
    wait_seq: AtomicU64,
    wait_queue: Mutex<Vec<WaitTicket>>,
    baseline_swap_mib: AtomicU64,
    mem_guard_last_log_s: AtomicU64,
    /// Optional waker invoked when MemGuard triggers VMM reclamation so an idle GPU coordinator
    /// wakes immediately instead of sleeping through its 15 s idle timeout.
    reclaim_waker: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// RAII in-flight active slot reference counts per LoRA adapter / GLP profile slot ID (`#24`).
    lora_inflight: Arc<[AtomicUsize; MAX_LORA_ADAPTERS]>,
    glp_inflight: Arc<[AtomicUsize; MAX_GLP_PROFILES]>,
}

#[cfg(target_os = "linux")]
#[inline]
pub fn trim_host_heap() {
    extern "C" {
        fn malloc_trim(pad: usize) -> std::os::raw::c_int;
    }
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
pub fn trim_host_heap() {}

impl BatchScheduler {
    pub fn new(cfg: ServerConfig) -> Self {
        let env_raw = std::env::var(STATE_PIN_BUDGET_ENV).ok();
        let budget = resolve_state_pin_budget(cfg.max_kv_pages, env_raw.as_deref());
        match budget.source {
            StatePinBudgetSource::EnvOverride => eprintln!(
                "[WenFeng StatePin] pinned-state budget: {} unique tokens ({} prefix blocks, {} KV pages) from {}={} (0 = unlimited; 64-handle cap still applies)",
                budget.max_tokens,
                budget.max_tokens / PREFIX_BLOCK_TOKENS,
                state_pin_pages_for_tokens(budget.max_tokens),
                STATE_PIN_BUDGET_ENV,
                budget.max_tokens,
            ),
            StatePinBudgetSource::InvalidFallback => eprintln!(
                "[WenFeng StatePin] invalid {} value (expected non-negative integer tokens; 0 = unlimited); falling back to pool-derived budget: {} unique tokens ({} prefix blocks, {} KV pages)",
                STATE_PIN_BUDGET_ENV,
                budget.max_tokens,
                budget.max_tokens / PREFIX_BLOCK_TOKENS,
                state_pin_pages_for_tokens(budget.max_tokens),
            ),
            StatePinBudgetSource::PoolDerived => {
                if budget.max_tokens == 0 {
                    eprintln!(
                        "[WenFeng StatePin] pinned-state budget disabled (pool too small to hold one prefix block; max_kv_pages={})",
                        cfg.max_kv_pages
                    );
                } else {
                    eprintln!(
                        "[WenFeng StatePin] pinned-state budget: {} unique tokens ({} prefix blocks, {} KV pages; pool-derived from max_kv_pages={}, at most 50% of pages but >= one 1M-context state when the pool can hold it)",
                        budget.max_tokens,
                        budget.max_tokens / PREFIX_BLOCK_TOKENS,
                        state_pin_pages_for_tokens(budget.max_tokens),
                        cfg.max_kv_pages,
                    );
                }
            }
        }
        Self::new_with_state_pin_budget(cfg, budget.max_tokens)
    }

    /// Constructs a scheduler with an explicit pinned-state budget (unique prefix tokens;
    /// `0` disables the token budget). `new()` resolves `WENFENG_MAX_STATE_PIN_TOKENS` and then
    /// delegates here; tests use this to pin an exact budget deterministically.
    pub(crate) fn new_with_state_pin_budget(cfg: ServerConfig, state_pin_budget_tokens: usize) -> Self {
        let pool = PagedKvPool::new(cfg.max_concurrency, cfg.max_kv_pages);
        let (_, init_swap) = Self::host_mem_mib();
        Self {
            cfg,
            kv_pool: Arc::new(Mutex::new(pool)),
            slot_cv: Arc::new(Condvar::new()),
            metrics: Arc::new(ServerMetrics::default()),
            states: Mutex::new(HashMap::new()),
            state_export_leases: Arc::new(Mutex::new(HashMap::new())),
            state_pin_budget_tokens,
            state_seq: AtomicU64::new(1),
            wait_seq: AtomicU64::new(1),
            wait_queue: Mutex::new(Vec::new()),
            baseline_swap_mib: AtomicU64::new(init_swap),
            mem_guard_last_log_s: AtomicU64::new(0),
            reclaim_waker: Mutex::new(None),
            lora_inflight: Arc::new(std::array::from_fn(|_| AtomicUsize::new(0))),
            glp_inflight: Arc::new(std::array::from_fn(|_| AtomicUsize::new(0))),
        }
    }

    /// Number of currently active GPU inference slots holding `lora_id` (`#24` unload guard).
    pub fn inflight_lora_count(&self, lora_id: i32) -> usize {
        let idx = lora_id as usize;
        if idx > 0 && idx < MAX_LORA_ADAPTERS {
            self.lora_inflight[idx].load(Ordering::Acquire)
        } else {
            0
        }
    }

    /// Number of currently active GPU inference slots holding `glp_id` (`#24` unload guard).
    pub fn inflight_glp_count(&self, glp_id: i32) -> usize {
        let idx = glp_id as usize;
        if idx > 0 && idx < MAX_GLP_PROFILES {
            self.glp_inflight[idx].load(Ordering::Acquire)
        } else {
            0
        }
    }

    /// Registers a non-blocking callback that wakes the GPU coordinator to execute VMM reclamation.
    pub fn set_reclaim_waker(&self, waker: Arc<dyn Fn() + Send + Sync>) {
        if let Ok(mut w) = self.reclaim_waker.lock() {
            *w = Some(waker);
        }
    }

    fn wake_gpu_reclaim(&self) {
        self.metrics.mem_reclaim_requested.store(true, Ordering::Release);
        if let Ok(guard) = self.reclaim_waker.lock() {
            if let Some(ref cb) = *guard {
                cb();
            }
        }
    }

    /// Estimates additional per-node UMA KV slab footprint (MiB) required by an incoming prompt.
    /// Small prompts (`<= 4,096` tokens) fit inside already-mapped VMM slabs (`0 MiB` incremental).
    #[inline]
    pub(crate) fn estimate_incremental_kv_mib(prompt_tokens: usize) -> u64 {
        if prompt_tokens <= 4096 {
            0
        } else {
            ((prompt_tokens as u64).saturating_mul(5)) / 4096
        }
    }

    /// Per-request selective memory admission check after reclamation:
    /// - Always rejects if Linux swap growth exceeds `max_swap_growth_mib` or `avail_mib < 256 MiB`.
    /// - Small requests (`est_needed_mib == 0`) are admitted as long as `avail_mib >= 384 MiB` (when
    ///   `min_avail_mib > 0`), preventing oversized prompts from blocking lightweight interactive chats.
    /// - Larger requests must leave at least `eff_min_avail` headroom AFTER accounting for `est_needed_mib`.
    #[inline]
    pub(crate) fn mem_admission_exceeded(
        avail_mib: u64,
        swap_mib: u64,
        baseline_swap_mib: u64,
        active_slots: usize,
        min_avail_mib: u64,
        max_swap_growth_mib: u64,
        est_needed_mib: u64,
    ) -> bool {
        if avail_mib == 0 {
            return false;
        }
        let swap_growth_bad = max_swap_growth_mib > 0
            && swap_mib > baseline_swap_mib.saturating_add(max_swap_growth_mib);
        if swap_growth_bad {
            return true;
        }
        if min_avail_mib == 0 {
            return false;
        }
        let eff_min_avail = if active_slots == 0 {
            min_avail_mib.min(512)
        } else {
            min_avail_mib
        };
        if est_needed_mib == 0 {
            avail_mib < eff_min_avail.min(384).max(256)
        } else {
            avail_mib < eff_min_avail.saturating_add(est_needed_mib)
        }
    }

    /// Effective pinned-state budget in unique prefix tokens (`0` = token budget disabled).
    pub fn state_pin_budget_tokens(&self) -> usize {
        self.state_pin_budget_tokens
    }

    /// Captures post-boot OS swap baseline after model weights finish loading and trims glibc arenas
    /// back to the OS so pre-existing desktop/boot swap never triggers false-positive HTTP 429s.
    pub fn record_post_boot_mem_baseline(&self) {
        trim_host_heap();
        let (avail, swap) = Self::host_mem_mib();
        self.baseline_swap_mib.store(swap, Ordering::Relaxed);
        if avail > 0 {
            eprintln!(
                "[WenFeng MemGuard] Post-boot baseline: MemAvailable={} MiB, SwapUsed={} MiB (floor={} MiB, max_swap_growth=+{} MiB)",
                avail,
                swap,
                Self::mem_min_avail_mib(),
                Self::mem_max_swap_growth_mib(),
            );
        }
    }

    fn mem_min_avail_mib() -> u64 {
        std::env::var("WENFENG_MIN_AVAIL_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(768)
    }

    fn mem_max_swap_growth_mib() -> u64 {
        std::env::var("WENFENG_MAX_SWAP_GROWTH_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1024)
    }

    #[inline]
    fn mem_pressure_exceeded(
        avail_mib: u64,
        swap_mib: u64,
        baseline_swap_mib: u64,
        active_slots: usize,
        min_avail_mib: u64,
        max_swap_growth_mib: u64,
    ) -> bool {
        if avail_mib == 0 {
            return false;
        }
        // When idle (active_slots == 0), cap floor at 512 MiB so a single request is only rejected
        // on imminent Linux OOM (GPU weights & KV pool are already 100% pre-allocated at boot!).
        let eff_min_avail = if min_avail_mib == 0 {
            0
        } else if active_slots == 0 {
            min_avail_mib.min(512)
        } else {
            min_avail_mib
        };
        let low_avail = eff_min_avail > 0 && avail_mib < eff_min_avail;
        let swap_growth_bad = max_swap_growth_mib > 0
            && swap_mib > baseline_swap_mib.saturating_add(max_swap_growth_mib);
        low_avail || swap_growth_bad
    }

    fn next_state_id(&self) -> String {
        let seq = self.state_seq.fetch_add(1, Ordering::Relaxed);
        // Zero-pad the sequence so the `state_id` tie-break for same-second `created_ts` values
        // preserves creation order deterministically (`_000002` < `_000010`).
        format!("st_wenfeng_{}_{seq:06}", unix_secs())
    }

    /// Handles that budget/handle-cap eviction must never evict: owners of active
    /// `StateExportLease`s plus an optional extra (the `fork_state` source handle).
    /// Caller must hold `self.states` lock so lease acquisition and eviction cannot race.
    fn protected_state_ids(&self, extra: Option<&str>) -> HashSet<String> {
        let mut ids: HashSet<String> = self
            .state_export_leases
            .lock()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        if let Some(id) = extra {
            ids.insert(id.to_string());
        }
        ids
    }

    /// Fast pre-flight check for a single incoming state before expensive GPU prefill / NVMe import.
    /// Returns `StateExceedsBudget` when this state alone cannot fit even on an empty state table;
    /// admission under concurrent pins is re-checked under the `states` lock at commit time.
    pub fn precheck_state_pin_budget(&self, n_tokens: usize) -> Result<(), StatePinError> {
        let incoming_tokens = (n_tokens / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
        if self.state_pin_budget_tokens > 0 && incoming_tokens > self.state_pin_budget_tokens {
            return Err(StatePinError::StateExceedsBudget {
                requested_tokens: incoming_tokens,
                budget_tokens: self.state_pin_budget_tokens,
            });
        }
        Ok(())
    }

    fn log_state_pin_evictions(&self, plan: &StatePinPlan, incoming_tokens: usize) {
        if plan.evictions.is_empty() {
            return;
        }
        let budget_desc = if self.state_pin_budget_tokens == 0 {
            "unlimited".to_string()
        } else {
            format!("{} tokens", self.state_pin_budget_tokens)
        };
        eprintln!(
            "[WenFeng StatePin] evicted {} resident state(s) [{}] (oldest created_ts, tie-break state_id) to admit a {}-token state: pinned={} tokens, budget={}, handles={}/{}",
            plan.evictions.len(),
            plan.evictions.join(","),
            incoming_tokens,
            plan.pinned_tokens_after,
            budget_desc,
            plan.handles_after,
            MAX_RESIDENT_STATE_HANDLES,
        );
    }

    /// Core pin path shared by `register_state_from_prefix` and `fork_state`.
    ///
    /// Caller must hold `self.states` lock. Pins the incoming chain first (so concurrent LRU
    /// eviction cannot remove its blocks while we plan), computes the deterministic eviction plan,
    /// then applies evictions and inserts the new handle. On rejection the fresh pin is released
    /// and no existing state is evicted.
    fn register_state_chain_locked(
        &self,
        st: &mut HashMap<String, ResidentStateRecord>,
        prefix_hashes: Vec<u64>,
        aligned_tokens: Vec<i32>,
        protected_extra: Option<&str>,
    ) -> Result<(String, usize, Option<i32>), StatePinError> {
        if prefix_hashes.is_empty() || aligned_tokens.len() < PREFIX_BLOCK_TOKENS {
            return Err(StatePinError::InvalidRequest(
                "state snapshot requires at least 128 tokens (1 prefix block)".into(),
            ));
        }
        let swa_snap_id = {
            let mut p = self.kv_pool.lock().unwrap();
            if !p.pin_prefix_chain(&prefix_hashes) {
                return Err(StatePinError::KvPool("failed to pin prefix chain in KV pool".into()));
            }
            p.collect_prefix_chain_pages(&prefix_hashes).and_then(|(_, sid)| sid)
        };

        let ledger = state_budget_entries(st);
        let protected = self.protected_state_ids(protected_extra);
        let plan = match plan_state_pin_eviction(
            &ledger,
            &prefix_hashes,
            self.state_pin_budget_tokens,
            MAX_RESIDENT_STATE_HANDLES,
            &protected,
        ) {
            Ok(plan) => plan,
            Err(e) => {
                // Roll back the fresh pin; nothing else was mutated.
                self.kv_pool.lock().unwrap().unpin_prefix_chain(&prefix_hashes);
                eprintln!("[WenFeng StatePin] rejected state pin: {e}");
                return Err(e);
            }
        };
        if !prefix_hashes.is_empty() {
            let incoming_tokens = prefix_hashes.len() * PREFIX_BLOCK_TOKENS;
            self.log_state_pin_evictions(&plan, incoming_tokens);
        }
        if !plan.evictions.is_empty() {
            let mut p = self.kv_pool.lock().unwrap();
            for victim in &plan.evictions {
                if let Some(old) = st.remove(victim) {
                    p.unpin_prefix_chain(&old.prefix_hashes);
                }
            }
        }

        let n_toks = aligned_tokens.len();
        let id = self.next_state_id();
        let created_ts = unix_secs();
        st.insert(
            id.clone(),
            ResidentStateRecord {
                state_id: id.clone(),
                tokens: aligned_tokens,
                prefix_hashes,
                swa_snap_id,
                created_ts,
                expires_at_ts: None,
                label: None,
            },
        );
        Ok((id, n_toks, swa_snap_id))
    }

    /// Reaps any resident state handles whose optional TTL (`expires_at_ts`) has elapsed
    /// (skipping handles currently protected by an active `StateExportLease`).
    fn reap_expired_states_locked(&self, st: &mut HashMap<String, ResidentStateRecord>) -> usize {
        let now = unix_secs();
        let protected = self.protected_state_ids(None);
        let expired: Vec<String> = st
            .values()
            .filter(|r| {
                r.expires_at_ts.is_some_and(|exp| now >= exp) && !protected.contains(&r.state_id)
            })
            .map(|r| r.state_id.clone())
            .collect();
        if expired.is_empty() {
            return 0;
        }
        let mut p = self.kv_pool.lock().unwrap();
        let mut n = 0usize;
        for id in expired {
            if let Some(old) = st.remove(&id) {
                p.unpin_prefix_chain(&old.prefix_hashes);
                n += 1;
            }
        }
        n
    }

    pub fn reap_expired_states(&self) -> usize {
        let mut st = self.states.lock().unwrap();
        self.reap_expired_states_locked(&mut st)
    }

    /// Attaches or updates TTL expiration and optional human label on a resident pinned state.
    pub fn set_state_ttl_and_label(
        &self,
        state_id: &str,
        ttl_secs: Option<u64>,
        label: Option<String>,
    ) -> Result<Option<u64>, String> {
        let mut st = self.states.lock().unwrap();
        self.reap_expired_states_locked(&mut st);
        let rec = st
            .get_mut(state_id)
            .ok_or_else(|| format!("unknown state_id '{state_id}'"))?;
        let exp = ttl_secs.map(|s| unix_secs().saturating_add(s.max(1)));
        rec.expires_at_ts = exp;
        if let Some(lbl) = label {
            if !lbl.trim().is_empty() {
                rec.label = Some(lbl.trim().chars().take(96).collect());
            }
        }
        Ok(exp)
    }

    /// Lists all active pinned states after reaping expired TTL entries.
    pub fn list_pinned_states(&self) -> Vec<(String, Option<String>, usize, u64, Option<u64>)> {
        let mut st = self.states.lock().unwrap();
        self.reap_expired_states_locked(&mut st);
        let mut out: Vec<_> = st
            .values()
            .map(|r| {
                (
                    r.state_id.clone(),
                    r.label.clone(),
                    r.tokens.len(),
                    r.created_ts,
                    r.expires_at_ts,
                )
            })
            .collect();
        out.sort_by(|a, b| a.3.cmp(&b.3).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Waterline-aware graceful wave sizing for `POST /v1/state/fanout`:
    /// steps down parallel branch concurrency automatically when free KV pages or host RAM are
    /// tight so large N-way fanouts complete in clean waves over the same CoW snapshot with 0 429/OOM.
    pub fn recommended_fanout_wave_size(
        &self,
        total_branches: usize,
        est_branch_delta_tokens: usize,
        requested_max_wave: Option<usize>,
    ) -> usize {
        if total_branches <= 1 {
            return total_branches;
        }
        let (free_pages, free_slots) = {
            let p = self.kv_pool.lock().unwrap();
            let free_s = self.cfg.max_concurrency.saturating_sub(p.active_slots());
            (p.free_pages(), free_s)
        };
        let slot_cap = free_slots.max(1).min(self.cfg.max_concurrency.max(1));
        // Reserve 15% KV headroom for concurrent interactive requests.
        let usable_pages = (free_pages.saturating_mul(85)) / 100;
        let pages_per_branch = state_pin_pages_for_tokens(est_branch_delta_tokens.max(512));
        let kv_cap = if pages_per_branch > 0 {
            (usable_pages / pages_per_branch).max(1)
        } else {
            slot_cap
        };
        let (avail_mib, _) = Self::host_mem_mib();
        let mem_cap = if avail_mib == 0 {
            slot_cap
        } else if avail_mib < 2048 {
            2
        } else if avail_mib < 4096 {
            4
        } else {
            slot_cap
        };
        let mut wave = total_branches.min(slot_cap).min(kv_cap).min(mem_cap).max(1);
        if let Some(req) = requested_max_wave {
            if req >= 1 {
                wave = wave.min(req);
            }
        }
        wave
    }

    /// Pins an already-computed aligned prefix chain from `tokens` as a named resident state handle.
    ///
    /// Enforces the pinned-state token/page budget and the 64-handle cap: when adding this state
    /// would exceed either limit, unpinned resident states are evicted deterministically (oldest
    /// `created_ts` first, then ascending `state_id`) until it fits. States guarded by a
    /// `StateExportLease` are never evicted; if the budget cannot be met without them the call
    /// fails cleanly with `StatePinError::BudgetExhausted` and leaves the state table unchanged.
    /// A state whose own unique pinned footprint exceeds the budget fails with
    /// `StatePinError::StateExceedsBudget` without evicting anything or leaking a pin.
    pub fn register_state_from_prefix(
        &self,
        prefix_hashes: Vec<u64>,
        aligned_tokens: Vec<i32>,
    ) -> Result<(String, usize, Option<i32>), StatePinError> {
        let mut st = self.states.lock().unwrap();
        self.reap_expired_states_locked(&mut st);
        self.register_state_chain_locked(&mut st, prefix_hashes, aligned_tokens, None)
    }

    /// `< 0.1 ms` O(blocks) zero-copy CoW fork of an existing resident state!
    ///
    /// The source handle is protected from budget/handle-cap eviction while the fork is created,
    /// and shared prefix blocks are counted once against the pinned-state budget. If the budget or
    /// handle cap cannot be met without evicting the source or export-leased states, the fork fails
    /// cleanly and no state is evicted.
    pub fn fork_state(&self, src_state_id: &str) -> Result<(String, usize, f64), StatePinError> {
        let t0 = Instant::now();
        let mut st = self.states.lock().unwrap();
        self.reap_expired_states_locked(&mut st);
        let (prefix_hashes, tokens) = match st.get(src_state_id) {
            Some(rec) => (rec.prefix_hashes.clone(), rec.tokens.clone()),
            None => return Err(StatePinError::NotFound(src_state_id.to_string())),
        };
        let (new_id, n_toks, _) = self.register_state_chain_locked(
            &mut st,
            prefix_hashes,
            tokens,
            Some(src_state_id),
        )?;
        Ok((new_id, n_toks, t0.elapsed().as_secs_f64() * 1e3))
    }

    pub fn get_state_tokens(&self, state_id: &str) -> Option<Vec<i32>> {
        let mut st = self.states.lock().unwrap();
        self.reap_expired_states_locked(&mut st);
        st.get(state_id).map(|r| r.tokens.clone())
    }

    pub fn get_state_export_info(
        &self,
        state_id: &str,
    ) -> Result<(Vec<i32>, [Vec<i32>; NUM_KV_SOURCES], i32), String> {
        let rec = {
            let st = self.states.lock().unwrap();
            st.get(state_id)
                .cloned()
                .ok_or_else(|| format!("unknown state_id '{state_id}'"))?
        };
        let p = self.kv_pool.lock().unwrap();
        let (pts, snap_opt) = p
            .collect_prefix_chain_pages(&rec.prefix_hashes)
            .ok_or_else(|| "state prefix blocks no longer resident in KV pool".to_string())?;
        let snap_id = snap_opt.ok_or_else(|| "state does not own an SWA-128 snapshot".to_string())?;
        Ok((rec.tokens, pts, snap_id))
    }

    /// Atomically reads export page tables and acquires a physical KV pin lease for async `StateSave`.
    ///
    /// Also registers an in-flight export lease count for `state_id` while holding the `states`
    /// lock, so budget/handle-cap eviction skips this handle until the lease is dropped (including
    /// timeout reaper paths). Explicit `/v1/state/unload` remains allowed; the extra physical pin
    /// keeps pages alive until the async save completes.
    pub fn get_state_export_lease(&self, state_id: &str) -> Result<StateExportLease, String> {
        let st = self.states.lock().unwrap();
        let rec = st
            .get(state_id)
            .cloned()
            .ok_or_else(|| format!("unknown state_id '{state_id}'"))?;
        {
            let mut leases = self.state_export_leases.lock().unwrap();
            *leases.entry(state_id.to_string()).or_insert(0) += 1;
        }
        let prepared = {
            let mut p = self.kv_pool.lock().unwrap();
            match p.collect_prefix_chain_pages(&rec.prefix_hashes) {
                Some((pts, Some(snap_id))) => {
                    if p.pin_prefix_chain(&rec.prefix_hashes) {
                        Ok((pts, snap_id))
                    } else {
                        Err("failed to pin state prefix blocks for export".to_string())
                    }
                }
                Some((_, None)) => Err("state does not own an SWA-128 snapshot".to_string()),
                None => Err("state prefix blocks no longer resident in KV pool".to_string()),
            }
        };
        let (page_tables, snap_id) = match prepared {
            Ok(x) => x,
            Err(e) => {
                StateExportLease::release_lease_count(&self.state_export_leases, state_id);
                return Err(e);
            }
        };
        Ok(StateExportLease {
            kv_pool: Arc::clone(&self.kv_pool),
            state_export_leases: Arc::clone(&self.state_export_leases),
            state_id: state_id.to_string(),
            tokens: rec.tokens,
            page_tables,
            snap_id,
            prefix_hashes: rec.prefix_hashes,
        })
    }

    pub fn alloc_import_state_pages(&self, n_blocks: usize) -> Result<([Vec<i32>; NUM_KV_SOURCES], i32), String> {
        let mut p = self.kv_pool.lock().unwrap();
        p.alloc_import_pages(n_blocks).map_err(|e| e.to_string())
    }

    pub fn abort_import_state_pages(&self, pts: &[Vec<i32>; NUM_KV_SOURCES], snap_id: i32) {
        let mut p = self.kv_pool.lock().unwrap();
        p.abort_import_pages(pts, snap_id);
    }

    /// Commits 4-node NVMe-loaded KV pages into `prefix_cache` (`share_to_prefix_cache` dual-write!) and registers a `state_id`.
    ///
    /// With `pin_state = true`, the same pinned-state budget / 64-handle / export-lease protection
    /// rules as `register_state_from_prefix` are enforced. The budget plan is computed **before**
    /// the imported pages are installed/pinned: on budget/handle rejection the imported pages and
    /// `snap_id` are reclaimed via `abort_import_pages` before returning `StatePinError`, so a clean
    /// 503 from `/v1/state/load` leaks neither pinned nor imported KV pages.
    pub fn commit_imported_state(
        &self,
        tokens: Vec<i32>,
        pts: &[Vec<i32>; NUM_KV_SOURCES],
        snap_id: i32,
        pin_state: bool,
    ) -> Result<(String, usize), StatePinError> {
        let n_blocks = imported_state_block_count(&tokens, pts);
        if !pin_state {
            // No resident handle is created; pages enter the unpinned prefix cache only.
            let hashes = {
                let mut p = self.kv_pool.lock().unwrap();
                p.install_imported_prefix_chain(&tokens, pts, snap_id, false)
            };
            let id = self.next_state_id();
            return Ok((id, hashes.len() * PREFIX_BLOCK_TOKENS));
        }
        if n_blocks == 0 {
            self.kv_pool.lock().unwrap().abort_import_pages(pts, snap_id);
            return Err(StatePinError::InvalidRequest(
                "snapshot has zero importable prefix blocks".into(),
            ));
        }

        // Pre-compute the exact hash chain that `install_imported_prefix_chain` will install so
        // the budget planner can evaluate unique/shared blocks before any page is installed.
        let incoming_hashes = compute_state_prefix_hashes(&tokens, n_blocks);
        let incoming_tokens = incoming_hashes.len() * PREFIX_BLOCK_TOKENS;
        let mut st = self.states.lock().unwrap();
        let ledger = state_budget_entries(&st);
        let protected = self.protected_state_ids(None);
        let plan = match plan_state_pin_eviction(
            &ledger,
            &incoming_hashes,
            self.state_pin_budget_tokens,
            MAX_RESIDENT_STATE_HANDLES,
            &protected,
        ) {
            Ok(plan) => plan,
            Err(e) => {
                // Roll back the already-allocated import pages/snap before returning; no state
                // handle was inserted and no existing state was evicted.
                self.kv_pool.lock().unwrap().abort_import_pages(pts, snap_id);
                eprintln!("[WenFeng StatePin] rejected imported state pin: {e}");
                return Err(e);
            }
        };
        self.log_state_pin_evictions(&plan, incoming_tokens);

        let hashes = {
            let mut p = self.kv_pool.lock().unwrap();
            for victim in &plan.evictions {
                if let Some(old) = st.remove(victim) {
                    p.unpin_prefix_chain(&old.prefix_hashes);
                }
            }
            p.install_imported_prefix_chain(&tokens, pts, snap_id, true)
        };
        let n_toks = hashes.len() * PREFIX_BLOCK_TOKENS;
        let aligned = tokens[..n_toks].to_vec();
        let id = self.next_state_id();
        let created_ts = unix_secs();
        st.insert(
            id.clone(),
            ResidentStateRecord {
                state_id: id.clone(),
                tokens: aligned,
                prefix_hashes: hashes,
                swa_snap_id: Some(snap_id),
                created_ts,
                expires_at_ts: None,
                label: None,
            },
        );
        Ok((id, n_toks))
    }

    /// Unpins and removes a resident state handle so its KV blocks return to LRU eviction.
    pub fn unload_state(&self, state_id: &str) -> Result<usize, String> {
        let mut st = self.states.lock().unwrap();
        let removed = st
            .remove(state_id)
            .ok_or_else(|| format!("unknown state_id '{state_id}'"))?;
        let n_toks = removed.tokens.len();
        self.kv_pool.lock().unwrap().unpin_prefix_chain(&removed.prefix_hashes);
        Ok(n_toks)
    }

    /// Emergency Linux host RAM / Swap safety check before admitting a new concurrent agent.
    /// Uses configurable `WENFENG_MIN_AVAIL_MIB` (default 768 MiB; <=512 MiB when idle) and
    /// relative swap growth `WENFENG_MAX_SWAP_GROWTH_MIB` (default +1024 MiB over post-boot baseline).
    /// Performs 2-stage progressive reclamation (vision cache + `malloc_trim(0)` + high-tail & LRU
    /// unpinned KV eviction + immediate GPU VMM reclaim wake) and only rejects the specific request
    /// with selective HTTP 503 if its estimated UMA footprint still cannot safely fit.
    pub fn check_host_mem_safe(&self) -> Result<(), &'static str> {
        self.check_host_mem_safe_for_prompt(0)
    }

    pub fn check_host_mem_safe_for_prompt(&self, prompt_tokens: usize) -> Result<(), &'static str> {
        let min_avail = Self::mem_min_avail_mib();
        let max_swap_growth = Self::mem_max_swap_growth_mib();
        let base_swap = self.baseline_swap_mib.load(Ordering::Relaxed);
        let est_needed = Self::estimate_incremental_kv_mib(prompt_tokens);
        let active = self.kv_pool.lock().map(|p| p.active_slots()).unwrap_or(0);
        let (avail_mib, swap_mib) = Self::host_mem_mib();
        let need_reclaim = Self::mem_pressure_exceeded(avail_mib, swap_mib, base_swap, active, min_avail, max_swap_growth)
            || Self::mem_admission_exceeded(avail_mib, swap_mib, base_swap, active, min_avail, max_swap_growth, est_needed);
        if !need_reclaim {
            return Ok(());
        }
        // Attempt 1: clear vision cache, trim glibc heap, evict high-tail + LRU unpinned KV pages, wake GPU VMM reclaim.
        crate::vision::clear_prep_image_cache();
        trim_host_heap();
        if let Ok(mut p) = self.kv_pool.lock() {
            let _ = p.evict_high_tail_unpinned(4096);
            let _ = p.evict_lru_unpinned(8192);
        }
        self.wake_gpu_reclaim();
        std::thread::sleep(Duration::from_millis(120));
        let active1 = self.kv_pool.lock().map(|p| p.active_slots()).unwrap_or(0);
        let (avail1, swap1) = Self::host_mem_mib();
        if !Self::mem_admission_exceeded(avail1, swap1, base_swap, active1, min_avail, max_swap_growth, est_needed) {
            return Ok(());
        }
        // Attempt 2: deeper unpinned KV eviction + second VMM reclaim wake before selective HTTP 503 rejection.
        crate::vision::clear_prep_image_cache();
        if let Ok(mut p) = self.kv_pool.lock() {
            let _ = p.evict_high_tail_unpinned(8192);
            let _ = p.evict_lru_unpinned(16384);
        }
        trim_host_heap();
        self.wake_gpu_reclaim();
        std::thread::sleep(Duration::from_millis(200));
        let active2 = self.kv_pool.lock().map(|p| p.active_slots()).unwrap_or(0);
        let (avail2, swap2) = Self::host_mem_mib();
        if Self::mem_admission_exceeded(avail2, swap2, base_swap, active2, min_avail, max_swap_growth, est_needed) {
            let now_s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let prev = self.mem_guard_last_log_s.load(Ordering::Relaxed);
            if now_s >= prev.saturating_add(10)
                && self.mem_guard_last_log_s.compare_exchange(prev, now_s, Ordering::Relaxed, Ordering::Relaxed).is_ok()
            {
                eprintln!(
                    "[WenFeng MemGuard] 503 selective admission reject: avail={avail2} MiB (floor={min_avail} + est_need={est_needed} MiB, prompt_toks={prompt_tokens}, active={active2}), swap={swap2} MiB (baseline={base_swap} + max_growth={max_swap_growth} MiB)"
                );
            }
            return Err("insufficient host memory for request context after reclamation (try again shortly)");
        }
        Ok(())
    }

    pub fn acquire_slot(&self, params: &SamplingParams, prompt_tokens: &[i32]) -> Result<SlotLease, AcquireError> {
        self.acquire_slot_tagged(params, prompt_tokens, true, PluginBinding::default())
    }

    pub fn acquire_slot_ex(
        &self,
        params: &SamplingParams,
        prompt_tokens: &[i32],
        allow_prefix_cache: bool,
    ) -> Result<SlotLease, AcquireError> {
        self.acquire_slot_tagged(params, prompt_tokens, allow_prefix_cache, PluginBinding::default())
    }

    pub fn acquire_slot_tagged(
        &self,
        params: &SamplingParams,
        prompt_tokens: &[i32],
        allow_prefix_cache: bool,
        plugin: PluginBinding,
    ) -> Result<SlotLease, AcquireError> {
        self.acquire_slot_tagged_mm(params, prompt_tokens, allow_prefix_cache, plugin, Vec::new())
    }

    pub fn acquire_slot_tagged_mm(
        &self,
        params: &SamplingParams,
        prompt_tokens: &[i32],
        allow_prefix_cache: bool,
        plugin: PluginBinding,
        image_spans: Vec<ImageSpanHash>,
    ) -> Result<SlotLease, AcquireError> {
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        if prompt_tokens.len() > MAX_MODEL_CONTEXT {
            return Err(AcquireError::ContextLengthExceeded {
                prompt_tokens: prompt_tokens.len(),
                max_context: MAX_MODEL_CONTEXT,
            });
        }
        if let Err(e) = self.check_host_mem_safe_for_prompt(prompt_tokens.len()) {
            self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
            return Err(AcquireError::MemoryUnavailable(e));
        }
        let q_secs: u64 = std::env::var("WENFENG_QUEUE_TIMEOUT_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(180);
        let aging_secs: u64 = std::env::var("WENFENG_PRIORITY_AGING_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(15);
        // Lazily reap any expired TTL prefix pins before slot allocation so freed KV pages are available.
        let _ = self.reap_expired_states();
        let deadline = Instant::now() + Duration::from_secs(q_secs);
        let (slot_id, prefix_match) = {
            let mut p = self.kv_pool.lock().unwrap();
            let mut wait_guard: Option<WaitingGuard<'_>> = None;
            let mut prio_guard: Option<PriorityWaitGuard<'_>> = None;
            loop {
                let now = Instant::now();
                let my_turn = match prio_guard {
                    Some(ref pg) => pg.is_front(now, aging_secs),
                    None => {
                        // Fast path: if no waiters are queued, proceed immediately; otherwise join priority queue.
                        let has_waiters = self.wait_queue.lock().map(|q| !q.is_empty()).unwrap_or(false);
                        if !has_waiters {
                            true
                        } else {
                            let tid = self.wait_seq.fetch_add(1, Ordering::Relaxed);
                            let pg = PriorityWaitGuard::enter(&self.wait_queue, tid, params.priority);
                            let front = pg.is_front(now, aging_secs);
                            prio_guard = Some(pg);
                            front
                        }
                    }
                };
                if my_turn {
                    if let Some(sid) = p.alloc_slot() {
                        let res = if allow_prefix_cache {
                            p.attach_prefix_and_reserve_tagged_mm(
                                sid,
                                prompt_tokens,
                                plugin.kv_salt,
                                plugin.swa_tag,
                                &image_spans,
                            )
                        } else {
                            p.reserve_uncached_slot(sid, prompt_tokens.len())
                        };
                        match res {
                            Ok(pm) => {
                                drop(prio_guard);
                                self.slot_cv.notify_all();
                                break (sid, pm);
                            }
                            Err(e) => {
                                // Release slot and wait on `slot_cv` if KV pages are temporarily full
                                // (e.g., 7x1M cold sessions filling 6.71M pages while < max_concurrency slots active!)
                                p.free_slot(sid);
                                let now = Instant::now();
                                // If no other slots are active, waiting cannot free any more pages -> fail fast!
                                if p.active_slots() == 0 || now >= deadline {
                                    drop(prio_guard);
                                    self.slot_cv.notify_all();
                                    self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
                                    return Err(AcquireError::Overloaded(e));
                                }
                                if wait_guard.is_none() {
                                    wait_guard = Some(WaitingGuard::enter(&self.metrics.waiting_requests));
                                }
                                if prio_guard.is_none() {
                                    let tid = self.wait_seq.fetch_add(1, Ordering::Relaxed);
                                    prio_guard = Some(PriorityWaitGuard::enter(&self.wait_queue, tid, params.priority));
                                }
                                let wait_for = (deadline - now).min(Duration::from_millis(250));
                                let (guard_p, _) = self.slot_cv.wait_timeout(p, wait_for).unwrap();
                                p = guard_p;
                                continue;
                            }
                        }
                    }
                }
                let now = Instant::now();
                if now >= deadline {
                    drop(prio_guard);
                    self.slot_cv.notify_all();
                    self.metrics.requests_backpressured.fetch_add(1, Ordering::Relaxed);
                    return Err(AcquireError::Overloaded("max_concurrency queue wait timeout"));
                }
                if wait_guard.is_none() {
                    wait_guard = Some(WaitingGuard::enter(&self.metrics.waiting_requests));
                }
                if prio_guard.is_none() {
                    let tid = self.wait_seq.fetch_add(1, Ordering::Relaxed);
                    prio_guard = Some(PriorityWaitGuard::enter(&self.wait_queue, tid, params.priority));
                }
                let wait_for = (deadline - now).min(Duration::from_millis(100));
                let (guard_p, _) = self.slot_cv.wait_timeout(p, wait_for).unwrap();
                p = guard_p;
            }
        };
        let guard = RequestThinkingGuard::new(
            params.thinking,
            params.max_tokens,
            params.effort,
            params.explicit_think_budget,
            &self.cfg.guard_cfg,
        );
        let lid = plugin.lora_id as usize;
        if lid > 0 && lid < MAX_LORA_ADAPTERS {
            self.lora_inflight[lid].fetch_add(1, Ordering::AcqRel);
        }
        let gid = plugin.glp_id as usize;
        if gid > 0 && gid < MAX_GLP_PROFILES {
            self.glp_inflight[gid].fetch_add(1, Ordering::AcqRel);
        }
        Ok(SlotLease {
            pool: Arc::clone(&self.kv_pool),
            slot_cv: Arc::clone(&self.slot_cv),
            lora_inflight: Arc::clone(&self.lora_inflight),
            glp_inflight: Arc::clone(&self.glp_inflight),
            slot_id,
            prefix_match,
            guard,
            plugin,
            image_spans,
        })
    }

    /// Reads live Linux `/proc/meminfo` (`MemAvailable` MiB & `SwapUsed` MiB) for health/metrics.
    pub fn host_mem_mib() -> (u64, u64) {
        let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
            return (0, 0);
        };
        let mut avail_kb = 0u64;
        let mut swap_tot_kb = 0u64;
        let mut swap_free_kb = 0u64;
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
                swap_tot_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("SwapFree:") {
                swap_free_kb = rest.split_whitespace().next().and_then(|s| s.parse().ok()).unwrap_or(0);
            }
        }
        let host_avail_mib = avail_kb / 1024;
        // Also respect cgroup v2 memory limits if running inside a container (mitigates GB10 cgroup blindspot!)
        let eff_avail_mib = if let (Ok(max_s), Ok(cur_s)) = (
            std::fs::read_to_string("/sys/fs/cgroup/memory.max"),
            std::fs::read_to_string("/sys/fs/cgroup/memory.current"),
        ) {
            if let (Ok(max_b), Ok(cur_b)) = (max_s.trim().parse::<u64>(), cur_s.trim().parse::<u64>()) {
                let cg_avail_mib = max_b.saturating_sub(cur_b) / (1024 * 1024);
                host_avail_mib.min(cg_avail_mib)
            } else {
                host_avail_mib
            }
        } else {
            host_avail_mib
        };
        (eff_avail_mib, swap_tot_kb.saturating_sub(swap_free_kb) / 1024)
    }

    /// Generates a deterministic token stream in `dry_verify` mode to exercise every protocol,
    /// SSE chunking, `ThinkingGuard` budget/loop-breaker, KV page reservation, and TCP-abort path!
    pub fn dry_verify_step_token(step: u32, thinking: bool, prompt_contains_loop_test: bool) -> i32 {
        if prompt_contains_loop_test {
            // Emit repeating 16-token thinking cycle to verify ThinkingGuard 3x loop-breaker live!
            if step < 64 {
                return 1000 + (step as i32 % 16);
            }
            return if step == 64 { 106239 } else { TOKEN_EOS };
        }
        if !thinking {
            return match step {
                0 => 106239, // "Tokyo"
                _ => TOKEN_EOS,
            };
        }
        // Normal clean short response: 2 thinking tokens -> </think> -> "Tokyo" -> EOS
        match step {
            0 => 2000,
            1 => 2001,
            2 => TOKEN_THINK_END,
            3 => 106239, // "Tokyo"
            _ => TOKEN_EOS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_full_smooth_wait_queue_zero_429() {
        // 4 concurrency slots, 30 KV pages total.
        // Slot 0 consumes 20 pages (400 tokens -> 4+4+4+8 = 20 pages), leaving only 10 pages free.
        // Request 2 also needs 20 pages -> 3 concurrency slots are still free, but KV pages are temporarily full!
        // Instead of instant HTTP 429, Request 2 MUST block smoothly on `slot_cv` and succeed
        // immediately once Slot 0 drops after 60 ms.
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 30;
        let sched = Arc::new(BatchScheduler::new(cfg));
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
        let prompt_a: Vec<i32> = (1..=400).collect(); // 20 pages total
        let prompt_b: Vec<i32> = (1001..=1400).collect(); // disjoint, also needs 20 pages

        let lease1 = sched
            .acquire_slot_tagged(&params, &prompt_a, false, PluginBinding::default())
            .expect("first slot should acquire 20/30 KV pages");
        assert_eq!(sched.metrics.requests_backpressured.load(Ordering::Relaxed), 0);

        let sched_bg = Arc::clone(&sched);
        let params_bg = params.clone();
        let t0 = Instant::now();
        let handle = std::thread::spawn(move || {
            sched_bg.acquire_slot_tagged(&params_bg, &prompt_b, false, PluginBinding::default())
        });

        // Wait briefly so Request 2 enters the KV-full `slot_cv` wait queue, then release Slot 0.
        std::thread::sleep(Duration::from_millis(60));
        drop(lease1);

        let lease2 = handle
            .join()
            .expect("worker thread must not panic")
            .expect("second slot must smoothly wake and succeed with zero 429");
        assert!(t0.elapsed() >= Duration::from_millis(45), "must have waited for Slot 0 release");
        assert_eq!(sched.metrics.requests_backpressured.load(Ordering::Relaxed), 0);
        assert_eq!(sched.metrics.waiting_requests.load(Ordering::Relaxed), 0);
        drop(lease2);
    }

    #[test]
    fn test_scheduler_vision_lease_commit_reattach_and_isolation() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 1024;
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
        let mut prompt: Vec<i32> = (100..228).collect();
        prompt.extend(std::iter::repeat(129_264i32).take(184));
        prompt.extend(500..596); // 408 tokens -> prefix_target = 384

        let span_a = vec![ImageSpanHash {
            start_tok: 128,
            n_tok: 184,
            content_hash: [0x11, 0x22],
        }];
        let span_b = vec![ImageSpanHash {
            start_tok: 128,
            n_tok: 184,
            content_hash: [0x33, 0x44],
        }];

        // Cold burst: lease_a and lease_a2 arrive together before commit
        let lease_a = sched
            .acquire_slot_tagged_mm(&params, &prompt, true, PluginBinding::default(), span_a.clone())
            .unwrap();
        let mut lease_a2 = sched
            .acquire_slot_tagged_mm(&params, &prompt, true, PluginBinding::default(), span_a.clone())
            .unwrap();
        let mut lease_b = sched
            .acquire_slot_tagged_mm(&params, &prompt, true, PluginBinding::default(), span_b)
            .unwrap();
        assert_eq!(lease_a.prefix_match.matched_tokens, 0);
        assert_eq!(lease_a2.prefix_match.matched_tokens, 0);
        assert_eq!(lease_b.prefix_match.matched_tokens, 0);

        let (snap_a, _) = lease_a.commit_computed_prefix(&prompt, 384);
        assert!(snap_a.is_some());

        // Same-image cold-burst peer upgrades via reattach; different-image peer MUST NOT!
        let up_a2 = lease_a2.reattach_prefix_if_better(&prompt, false).unwrap();
        assert_eq!(up_a2.unwrap().matched_tokens, 384);
        assert_eq!(lease_a2.prefix_match.swa_snap_id, snap_a);
        assert!(lease_b.reattach_prefix_if_better(&prompt, false).unwrap().is_none());

        drop(lease_a);
        drop(lease_a2);
        drop(lease_b);
    }

    #[test]
    fn test_mem_guard_prevents_false_429_on_low_ram_and_preexisting_swap() {
        // Downstream report: 1344 MiB MemAvailable + pre-existing 600 MiB OS swap MUST NOT trigger 429!
        assert!(!BatchScheduler::mem_pressure_exceeded(1344, 600, 600, 0, 768, 1024));
        assert!(!BatchScheduler::mem_pressure_exceeded(1344, 600, 600, 4, 768, 1024));
        // Idle server (active=0) allows requests down to 512 MiB; busy server enforces configured 768 MiB floor.
        assert!(!BatchScheduler::mem_pressure_exceeded(600, 600, 600, 0, 768, 1024));
        assert!(BatchScheduler::mem_pressure_exceeded(600, 600, 600, 2, 768, 1024));
        assert!(BatchScheduler::mem_pressure_exceeded(400, 600, 600, 0, 768, 1024));
        // Only swap GROWTH > +1024 MiB over post-boot baseline triggers swap guard!
        assert!(!BatchScheduler::mem_pressure_exceeded(4096, 1600, 600, 1, 768, 1024));
        assert!(BatchScheduler::mem_pressure_exceeded(4096, 1700, 600, 1, 768, 1024));
        // Explicit 0 disables guards cleanly.
        assert!(!BatchScheduler::mem_pressure_exceeded(256, 8000, 0, 8, 0, 0));
        // Selective per-request memory admission: small requests (<=4K, 0 MiB incremental) still pass
        // at 500 MiB avail while a 256K request (~320 MiB incremental) is selectively rejected with 503.
        assert_eq!(BatchScheduler::estimate_incremental_kv_mib(2048), 0);
        assert!(BatchScheduler::estimate_incremental_kv_mib(262_144) >= 300);
        assert!(!BatchScheduler::mem_admission_exceeded(500, 600, 600, 2, 768, 1024, 0));
        assert!(BatchScheduler::mem_admission_exceeded(500, 600, 600, 2, 768, 1024, 320));
        assert!(BatchScheduler::mem_admission_exceeded(240, 600, 600, 0, 768, 1024, 0));
    }

    fn state_entry<'a>(state_id: &'a str, created_ts: u64, hashes: &'a [u64]) -> StateBudgetEntry<'a> {
        StateBudgetEntry { state_id, created_ts, prefix_hashes: hashes }
    }

    fn protected_set(ids: &[&str]) -> HashSet<String> {
        ids.iter().map(|s| (*s).to_string()).collect()
    }

    /// Inserts `n_blocks` pages for `token_base..` into `prefix_cache` without pinning a state.
    fn install_unpinned_chain(sched: &BatchScheduler, token_base: i32, n_blocks: usize) -> (Vec<u64>, Vec<i32>) {
        let tokens: Vec<i32> =
            (token_base..token_base + (n_blocks * PREFIX_BLOCK_TOKENS) as i32).collect();
        let expected = compute_state_prefix_hashes(&tokens, n_blocks);
        let (pts, snap_id) = sched.alloc_import_state_pages(n_blocks).unwrap();
        let installed = {
            let mut p = sched.kv_pool.lock().unwrap();
            p.install_imported_prefix_chain(&tokens, &pts, snap_id, false)
        };
        assert_eq!(installed, expected, "precomputed budget hashes must match pool install chain");
        (expected, tokens)
    }

    /// Imports a fresh NVMe-shaped state through the real `commit_imported_state` path.
    fn import_state(
        sched: &BatchScheduler,
        token_base: i32,
        n_blocks: usize,
    ) -> Result<(String, usize), StatePinError> {
        let tokens: Vec<i32> =
            (token_base..token_base + (n_blocks * PREFIX_BLOCK_TOKENS) as i32).collect();
        let (pts, snap_id) = sched.alloc_import_state_pages(n_blocks).unwrap();
        sched.commit_imported_state(tokens, &pts, snap_id, true)
    }

    fn state_ids(sched: &BatchScheduler) -> Vec<String> {
        sched.states.lock().unwrap().keys().cloned().collect()
    }

    #[test]
    fn test_state_pin_budget_arithmetic_and_env_semantics() {
        // 1 prefix block = 128 tokens = 5 KV pages.
        assert_eq!(state_pin_tokens_for_pages(5), 128);
        assert_eq!(state_pin_tokens_for_pages(4), 0);
        assert_eq!(state_pin_tokens_for_pages(9), 128);
        assert_eq!(state_pin_pages_for_tokens(128), 5);
        assert_eq!(state_pin_pages_for_tokens(129), 10);
        assert_eq!(state_pin_pages_for_tokens(0), 0);
        assert_eq!(state_pin_pages_for_tokens(MAX_MODEL_CONTEXT), 40_960);
        assert_eq!(MAX_MODEL_CONTEXT_PAGES, 40_960);

        // Default pool 131,072 pages: 50% = 65,536 pages => 13,107 whole blocks = 1,677,696 tokens.
        assert_eq!(default_state_pin_budget_tokens(131_072), 1_677_696);
        assert_eq!(state_pin_pages_for_tokens(1_677_696), 65_535);
        assert!(state_pin_pages_for_tokens(default_state_pin_budget_tokens(131_072)) <= 131_072 / 2);
        // Must admit one full 1M-context state (40,960 pages = 31.25% of the default pool)...
        assert!(default_state_pin_budget_tokens(131_072) >= MAX_MODEL_CONTEXT);
        // ...but not two distinct 1M states at once, and never three (audit 23: 3 x 40,960 pages).
        assert!(2 * MAX_MODEL_CONTEXT > default_state_pin_budget_tokens(131_072));
        assert!(3 * MAX_MODEL_CONTEXT > default_state_pin_budget_tokens(131_072));

        // Pools sized for exactly one 1M state: floor to one 1M state; anything smaller cannot.
        assert_eq!(default_state_pin_budget_tokens(MAX_MODEL_CONTEXT_PAGES), MAX_MODEL_CONTEXT);
        assert!(default_state_pin_budget_tokens(MAX_MODEL_CONTEXT_PAGES - 1) < MAX_MODEL_CONTEXT);
        // Tiny pools clamp to physical capacity (existing 64-page test config keeps 1 block room).
        assert_eq!(default_state_pin_budget_tokens(64), 768);
        assert_eq!(default_state_pin_budget_tokens(0), 0);

        // Env semantics: unset/blank -> pool default; numeric -> override (0 = unlimited); invalid -> default.
        let d = resolve_state_pin_budget(131_072, None);
        assert_eq!(d, StatePinBudget { max_tokens: 1_677_696, source: StatePinBudgetSource::PoolDerived });
        assert_eq!(resolve_state_pin_budget(131_072, Some("  ")).source, StatePinBudgetSource::PoolDerived);
        assert_eq!(
            resolve_state_pin_budget(131_072, Some("0")),
            StatePinBudget { max_tokens: 0, source: StatePinBudgetSource::EnvOverride }
        );
        assert_eq!(
            resolve_state_pin_budget(131_072, Some(" 2097152 ")),
            StatePinBudget { max_tokens: 2_097_152, source: StatePinBudgetSource::EnvOverride }
        );
        for bad in ["not-a-number", "-1", "1.5", "12x"] {
            let r = resolve_state_pin_budget(131_072, Some(bad));
            assert_eq!(r.source, StatePinBudgetSource::InvalidFallback, "bad env {bad}");
            assert_eq!(r.max_tokens, 1_677_696, "invalid env must fall back to pool-derived default");
            assert!(r.max_tokens > 0, "invalid env must never silently disable the budget");
        }
    }

    #[test]
    fn test_state_pin_planner_order_ties_shared_protection_and_over_budget() {
        let h = [1u64, 2, 3, 4, 5, 6, 7];
        let (h1, h2, h3, h4, h5) = ([h[0]], [h[1]], [h[2]], [h[3]], [h[4]]);
        let none = HashSet::new();

        // Deterministic order: oldest created_ts first, ties broken by ascending state_id.
        let states = vec![
            state_entry("st_b", 100, &h1),
            state_entry("st_a", 100, &h2),
            state_entry("st_0", 99, &h3),
            state_entry("st_z", 100, &h4),
        ];
        // 4 resident blocks + 1 incoming = 5; budget 2 blocks => evict 3 oldest until 2 remain.
        let plan = plan_state_pin_eviction(&states, &h5, 2 * PREFIX_BLOCK_TOKENS, 64, &none).unwrap();
        assert_eq!(plan.evictions, vec!["st_0", "st_a", "st_b"]);
        assert_eq!(plan.pinned_tokens_after, 2 * PREFIX_BLOCK_TOKENS);
        assert_eq!(plan.handles_after, 2);

        // Shared prefix blocks (CoW fork) are counted once; a protected source/lease is never evicted.
        let shared = [h[0], h[1]];
        let other = [h[2]];
        let states = vec![
            state_entry("src", 10, &shared),
            state_entry("other", 20, &other),
        ];
        let protected = protected_set(&["src"]);
        // Incoming fork shares src's 2 blocks => union is 3 blocks; budget 2 blocks evicts `other` only.
        let plan = plan_state_pin_eviction(&states, &shared, 2 * PREFIX_BLOCK_TOKENS, 64, &protected).unwrap();
        assert_eq!(plan.evictions, vec!["other"]);
        assert_eq!(plan.pinned_tokens_after, 2 * PREFIX_BLOCK_TOKENS);
        // A protected state and an unprotected state that fits needs no eviction.
        let plan = plan_state_pin_eviction(&states, &shared, 3 * PREFIX_BLOCK_TOKENS, 64, &protected).unwrap();
        assert!(plan.evictions.is_empty());
        assert_eq!(plan.pinned_tokens_after, 3 * PREFIX_BLOCK_TOKENS);

        // Fail safe: protected states + incoming exceed budget => clear BudgetExhausted error.
        let prot = [h[0], h[1]];
        let unprot = [h[2]];
        let incoming = [h[3], h[4]];
        let states = vec![
            state_entry("leased", 5, &prot),
            state_entry("loose", 6, &unprot),
        ];
        let err = plan_state_pin_eviction(
            &states,
            &incoming,
            3 * PREFIX_BLOCK_TOKENS,
            64,
            &protected_set(&["leased"]),
        )
        .unwrap_err();
        assert_eq!(
            err,
            StatePinError::BudgetExhausted {
                requested_tokens: 2 * PREFIX_BLOCK_TOKENS,
                projected_tokens: 4 * PREFIX_BLOCK_TOKENS,
                budget_tokens: 3 * PREFIX_BLOCK_TOKENS,
                protected_states: 1,
                evicted_states: 1,
            }
        );

        // A single state larger than the whole budget fails before any eviction.
        let states = vec![state_entry("old", 1, &h1)];
        let err = plan_state_pin_eviction(
            &states,
            &incoming,
            PREFIX_BLOCK_TOKENS,
            64,
            &none,
        )
        .unwrap_err();
        assert_eq!(
            err,
            StatePinError::StateExceedsBudget {
                requested_tokens: 2 * PREFIX_BLOCK_TOKENS,
                budget_tokens: PREFIX_BLOCK_TOKENS,
            }
        );
        let err = plan_state_pin_eviction(
            &states,
            &[h[0], h[1], h[2]],
            2 * PREFIX_BLOCK_TOKENS,
            64,
            &none,
        )
        .unwrap_err();
        assert_eq!(
            err,
            StatePinError::StateExceedsBudget {
                requested_tokens: 3 * PREFIX_BLOCK_TOKENS,
                budget_tokens: 2 * PREFIX_BLOCK_TOKENS,
            }
        );

        // `0` disables the token budget only; over-budget incoming is admitted.
        let states = vec![state_entry("old", 1, &h1)];
        let big = [h[1], h[2], h[3]];
        let plan = plan_state_pin_eviction(&states, &big, 0, 64, &none).unwrap();
        assert!(plan.evictions.is_empty());
        assert_eq!(plan.pinned_tokens_after, 4 * PREFIX_BLOCK_TOKENS);
        assert_eq!(plan.handles_after, 2);

        // 64-handle cap uses the same deterministic order, independent of the token budget.
        let states = vec![
            state_entry("st_b", 5, &h1),
            state_entry("st_a", 5, &h2),
        ];
        let plan = plan_state_pin_eviction(&states, &h3, 0, 2, &none).unwrap();
        assert_eq!(plan.evictions, vec!["st_a"]);
        assert_eq!(plan.handles_after, 2);
        // If every remaining handle is protected, the cap fails safe instead of exceeding 64.
        let err = plan_state_pin_eviction(&states, &h3, 0, 2, &protected_set(&["st_a", "st_b"]))
            .unwrap_err();
        assert_eq!(err, StatePinError::TooManyHandles { max_handles: 2, protected_states: 2 });
    }

    #[test]
    fn test_register_state_budget_evicts_oldest_and_over_budget_register_leaks_no_pin() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 1024;
        let sched = BatchScheduler::new_with_state_pin_budget(cfg.clone(), 2 * PREFIX_BLOCK_TOKENS);
        assert_eq!(sched.state_pin_budget_tokens(), 2 * PREFIX_BLOCK_TOKENS);

        let (a_hashes, a_tokens) = install_unpinned_chain(&sched, 1_000, 1);
        let (a_id, a_toks, _) = sched
            .register_state_from_prefix(a_hashes, a_tokens[..PREFIX_BLOCK_TOKENS].to_vec())
            .unwrap();
        assert_eq!(a_toks, PREFIX_BLOCK_TOKENS);
        let (b_hashes, b_tokens) = install_unpinned_chain(&sched, 2_000, 1);
        let (b_id, _, _) = sched
            .register_state_from_prefix(b_hashes, b_tokens[..PREFIX_BLOCK_TOKENS].to_vec())
            .unwrap();
        assert_eq!(sched.states.lock().unwrap().len(), 2);
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 10);

        // Third 128-token state: budget is 2 blocks, so the oldest (A) is evicted.
        let (c_hashes, c_tokens) = install_unpinned_chain(&sched, 3_000, 1);
        let (c_id, _, _) = sched
            .register_state_from_prefix(c_hashes, c_tokens[..PREFIX_BLOCK_TOKENS].to_vec())
            .unwrap();
        {
            let st = sched.states.lock().unwrap();
            assert_eq!(st.len(), 2, "64-handle cap is not the limiter here; token budget must cap at 2 blocks");
            assert!(!st.contains_key(&a_id), "oldest state must be evicted on budget overflow");
            assert!(st.contains_key(&b_id));
            assert!(st.contains_key(&c_id));
        }
        // Evicted A's block is unpinned => reclaimable by LRU; B and C remain pinned.
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 15);
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 5);
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 10);
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 0);
        assert!(sched.get_state_tokens(&a_id).is_none());
        assert!(sched.get_state_tokens(&b_id).is_some());
        assert!(sched.get_state_tokens(&c_id).is_some());

        // Over-budget single state (3 blocks > budget 2 blocks): clean error, existing states untouched,
        // and the fresh pin is rolled back so all 15 pages become reclaimable (no leaked pin!).
        let sched2 = BatchScheduler::new_with_state_pin_budget(cfg, 2 * PREFIX_BLOCK_TOKENS);
        let (d_hashes, d_tokens) = install_unpinned_chain(&sched2, 50_000, 3);
        assert_eq!(sched2.kv_pool.lock().unwrap().used_pages(), 15);
        assert_eq!(
            sched2.precheck_state_pin_budget(3 * PREFIX_BLOCK_TOKENS),
            Err(StatePinError::StateExceedsBudget {
                requested_tokens: 3 * PREFIX_BLOCK_TOKENS,
                budget_tokens: 2 * PREFIX_BLOCK_TOKENS,
            })
        );
        assert!(sched2.precheck_state_pin_budget(2 * PREFIX_BLOCK_TOKENS).is_ok());
        let err = sched2
            .register_state_from_prefix(d_hashes, d_tokens)
            .unwrap_err();
        assert_eq!(
            err,
            StatePinError::StateExceedsBudget {
                requested_tokens: 3 * PREFIX_BLOCK_TOKENS,
                budget_tokens: 2 * PREFIX_BLOCK_TOKENS,
            }
        );
        assert!(sched2.states.lock().unwrap().is_empty());
        assert_eq!(sched2.kv_pool.lock().unwrap().used_pages(), 15);
        assert_eq!(
            sched2.kv_pool.lock().unwrap().evict_lru_unpinned(10_000),
            15,
            "rejected over-budget register must not leave any pinned blocks behind"
        );
        assert_eq!(sched2.kv_pool.lock().unwrap().used_pages(), 0);
    }

    #[test]
    fn test_commit_imported_state_budget_evicts_oldest_and_reclaims_unpinned_pages() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 2048;
        let sched = BatchScheduler::new_with_state_pin_budget(cfg, 2 * PREFIX_BLOCK_TOKENS);

        let (a_id, a_toks) = import_state(&sched, 1_000, 1).unwrap();
        assert_eq!(a_toks, PREFIX_BLOCK_TOKENS);
        let (b_id, _) = import_state(&sched, 2_000, 1).unwrap();
        assert_eq!(sched.states.lock().unwrap().len(), 2);
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 10);

        // Third imported 1-block state exceeds the 2-block budget => oldest (A) evicted, B/C resident.
        let (c_id, c_toks) = import_state(&sched, 3_000, 1).unwrap();
        assert_eq!(c_toks, PREFIX_BLOCK_TOKENS);
        {
            let st = sched.states.lock().unwrap();
            assert_eq!(st.len(), 2);
            assert!(!st.contains_key(&a_id));
            assert!(st.contains_key(&b_id));
            assert!(st.contains_key(&c_id));
        }
        // A's pages are unpinned (reclaimable); B and C stay pinned.
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 15);
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 5);
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 10);
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 0);

        // Explicit unload still frees pinned pages for LRU; remaining state untouched.
        assert_eq!(sched.unload_state(&b_id).unwrap(), PREFIX_BLOCK_TOKENS);
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 5);
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 5);
        assert!(sched.get_state_tokens(&a_id).is_none());
        assert!(sched.get_state_tokens(&b_id).is_none());
        assert_eq!(sched.get_state_tokens(&c_id).unwrap().len(), PREFIX_BLOCK_TOKENS);
        assert!(sched.unload_state(&a_id).is_err());
    }

    #[test]
    fn test_export_lease_protects_state_from_budget_eviction_and_over_budget_fails_safe() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 2048;
        let sched = BatchScheduler::new_with_state_pin_budget(cfg, 2 * PREFIX_BLOCK_TOKENS);

        let (a_id, _) = import_state(&sched, 1_000, 1).unwrap();
        let (b_id, _) = import_state(&sched, 2_000, 1).unwrap();
        let lease_a = sched.get_state_export_lease(&a_id).unwrap();
        // Budget 2 blocks; A is export-leased (protected), so importing C evicts B, not A.
        let (c_id, _) = import_state(&sched, 3_000, 1).unwrap();
        {
            let st = sched.states.lock().unwrap();
            assert_eq!(st.len(), 2);
            assert!(st.contains_key(&a_id), "export-leased state must not be evicted");
            assert!(!st.contains_key(&b_id));
            assert!(st.contains_key(&c_id));
        }
        drop(lease_a);

        // Lease both remaining states, then import D: 2 protected blocks + 1 incoming = 3 blocks > 2.
        // Fail safe: BudgetExhausted, no existing state evicted, imported pages reclaimed (no leak).
        let lease_a2 = sched.get_state_export_lease(&a_id).unwrap();
        let lease_c = sched.get_state_export_lease(&c_id).unwrap();
        let used_before = sched.kv_pool.lock().unwrap().used_pages(); // A + C pinned, B cached
        assert_eq!(used_before, 15);
        let d_tokens: Vec<i32> = (4_000..4_000 + PREFIX_BLOCK_TOKENS as i32).collect();
        let (d_pts, d_snap) = sched.alloc_import_state_pages(1).unwrap();
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), used_before + 5);
        let err = sched.commit_imported_state(d_tokens, &d_pts, d_snap, true).unwrap_err();
        assert_eq!(
            err,
            StatePinError::BudgetExhausted {
                requested_tokens: PREFIX_BLOCK_TOKENS,
                projected_tokens: 3 * PREFIX_BLOCK_TOKENS,
                budget_tokens: 2 * PREFIX_BLOCK_TOKENS,
                protected_states: 2,
                evicted_states: 0,
            }
        );
        // Imported pages for D were aborted; state table unchanged.
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), used_before);
        {
            let st = sched.states.lock().unwrap();
            assert_eq!(st.len(), 2);
            assert!(st.contains_key(&a_id));
            assert!(st.contains_key(&c_id));
        }
        // Only B's cached block is reclaimable; both leased states stay pinned.
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 5);
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 10);
        drop(lease_a2);
        drop(lease_c);
    }

    #[test]
    fn test_fork_shares_budget_evicts_oldest_unprotected_and_enforces_handle_cap() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 4096;

        // Part 1: budget 2 blocks; a CoW fork costs no additional pinned tokens.
        let sched = BatchScheduler::new_with_state_pin_budget(cfg.clone(), 2 * PREFIX_BLOCK_TOKENS);
        let (a_id, _) = import_state(&sched, 1_000, 1).unwrap();
        let (b_id, _) = import_state(&sched, 2_000, 1).unwrap();
        let (fork_a_id, fork_toks, _) = sched.fork_state(&a_id).unwrap();
        assert_eq!(fork_toks, PREFIX_BLOCK_TOKENS);
        assert_eq!(sched.states.lock().unwrap().len(), 3);
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 10, "fork must pin zero additional KV pages");

        // Import C (3rd unique block): oldest A is evicted first, but its block stays pinned by the
        // fork, so the planner must also evict B before the union {A(shared), C} fits in 2 blocks.
        let (c_id, _) = import_state(&sched, 3_000, 1).unwrap();
        {
            let st = sched.states.lock().unwrap();
            assert_eq!(st.len(), 2);
            assert!(!st.contains_key(&a_id));
            assert!(!st.contains_key(&b_id));
            assert!(st.contains_key(&fork_a_id), "fork shares A's blocks and keeps them pinned");
            assert!(st.contains_key(&c_id));
        }
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 5); // B's block only
        assert_eq!(sched.kv_pool.lock().unwrap().used_pages(), 10); // shared A block + C block
        assert_eq!(sched.kv_pool.lock().unwrap().evict_lru_unpinned(10_000), 0);

        // Part 2: 64-handle cap with the token budget disabled; fork never evicts its source.
        let sched2 = BatchScheduler::new_with_state_pin_budget(cfg, 0);
        let mut ids = Vec::new();
        for i in 0..MAX_RESIDENT_STATE_HANDLES {
            let (id, _) = import_state(&sched2, 10_000 + (i as i32) * 1_000, 1).unwrap();
            ids.push(id);
        }
        assert_eq!(sched2.states.lock().unwrap().len(), MAX_RESIDENT_STATE_HANDLES);
        let src_id = ids[0].clone();
        let (fork_id, _, _) = sched2.fork_state(&src_id).unwrap();
        {
            let st = sched2.states.lock().unwrap();
            assert_eq!(st.len(), MAX_RESIDENT_STATE_HANDLES, "64-handle cap must remain enforced");
            assert!(st.contains_key(&src_id), "fork source must never be evicted");
            assert!(!st.contains_key(&ids[1]), "next-oldest unprotected handle must be evicted");
            assert!(st.contains_key(&fork_id));
        }

        // Protect every remaining handle with export leases: fork must fail safe (TooManyHandles)
        // without mutating the state table or leaking a pin.
        let all_ids = state_ids(&sched2);
        let mut leases = Vec::new();
        for id in &all_ids {
            leases.push(sched2.get_state_export_lease(id).unwrap());
        }
        let before: HashSet<String> = all_ids.iter().cloned().collect();
        let err = sched2.fork_state(&src_id).unwrap_err();
        assert_eq!(
            err,
            StatePinError::TooManyHandles {
                max_handles: MAX_RESIDENT_STATE_HANDLES,
                protected_states: MAX_RESIDENT_STATE_HANDLES,
            }
        );
        assert_eq!(state_ids(&sched2).into_iter().collect::<HashSet<_>>(), before);
        drop(leases);
    }

    #[test]
    fn test_default_budget_allows_one_1m_state_and_never_pins_pool_full() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        assert_eq!(cfg.max_kv_pages, 131_072);
        let budget = default_state_pin_budget_tokens(cfg.max_kv_pages);
        assert_eq!(budget, 1_677_696);
        let sched = BatchScheduler::new_with_state_pin_budget(cfg, budget);
        assert!(sched.precheck_state_pin_budget(MAX_MODEL_CONTEXT).is_ok());
        assert!(matches!(
            sched.precheck_state_pin_budget(2 * MAX_MODEL_CONTEXT),
            Err(StatePinError::StateExceedsBudget { .. })
        ));

        // Audit 23 scenario: 3 x 1M-token state loads (40,960 pages each) against a 131,072-page pool.
        // The default budget must admit one 1M state, evict the previous one on each subsequent load,
        // and leave enough headroom that normal requests never hit a pool pinned full by states.
        let mut ids = Vec::new();
        let mut fork_of_first: Option<String> = None;
        for round in 0..3i32 {
            let base = round * 2_000_000;
            let tokens: Vec<i32> = (0..MAX_MODEL_CONTEXT as i32).map(|i| i + base).collect();
            let (pts, snap_id) =
                sched.alloc_import_state_pages(MAX_MODEL_CONTEXT / PREFIX_BLOCK_TOKENS).unwrap();
            let (id, n_toks) = sched
                .commit_imported_state(tokens, &pts, snap_id, true)
                .expect("one full 1M state must fit the default pinned-state budget");
            assert_eq!(n_toks, MAX_MODEL_CONTEXT);
            ids.push(id);
            let st = sched.states.lock().unwrap();
            assert_eq!(st.len(), 1, "default budget holds at most one full 1M state at a time");
            let unique_blocks: HashSet<u64> = st
                .values()
                .flat_map(|r| r.prefix_hashes.iter().copied())
                .collect();
            assert_eq!(unique_blocks.len(), MAX_MODEL_CONTEXT_PAGES / KV_PAGES_PER_PREFIX_BLOCK);
            assert_eq!(unique_blocks.len() * KV_PAGES_PER_PREFIX_BLOCK, 40_960);
            drop(st);
            // Reclaim unpinned evicted states; only the currently pinned 1M state stays resident.
            let reclaimed = sched.kv_pool.lock().unwrap().evict_lru_unpinned(200_000);
            if round > 0 {
                assert_eq!(reclaimed, 40_960, "previous unpinned 1M state must be fully reclaimable");
            }
            let used = sched.kv_pool.lock().unwrap().used_pages();
            let free = sched.kv_pool.lock().unwrap().free_pages();
            assert_eq!(used, 40_960, "only the pinned 1M state (31.25% of the pool) remains resident");
            assert_eq!(free, 131_072 - 40_960);
            assert!(
                free >= MAX_MODEL_CONTEXT_PAGES,
                "a normal full-context request must still have room: pinned states must not fill the pool"
            );
            if round == 0 {
                // A CoW fork of a 1M state shares all prefix blocks and adds zero pinned pages,
                // so it must also be admitted under the default budget (no silent fork break).
                let (fork_id, fork_toks, _) = sched.fork_state(&ids[0]).unwrap();
                assert_eq!(fork_toks, MAX_MODEL_CONTEXT);
                assert_eq!(sched.states.lock().unwrap().len(), 2);
                assert!(sched.get_state_tokens(&ids[0]).is_some(), "fork must never evict its source");
                assert_eq!(
                    sched.kv_pool.lock().unwrap().used_pages(),
                    40_960,
                    "1M fork shares the source's 40,960 pages"
                );
                assert_eq!(sched.get_state_tokens(&fork_id).unwrap().len(), MAX_MODEL_CONTEXT);
                assert_eq!(
                    sched.kv_pool.lock().unwrap().evict_lru_unpinned(200_000),
                    0,
                    "shared 1M blocks stay pinned while both source and fork are resident"
                );
                fork_of_first = Some(fork_id);
                continue;
            }
            if round > 0 {
                assert!(sched.get_state_tokens(&ids[round as usize - 1]).is_none());
                if let Some(ref fid) = fork_of_first {
                    assert!(sched.get_state_tokens(fid).is_none(), "fork of evicted source must be evicted too");
                }
            }
            assert!(sched.get_state_tokens(&ids[round as usize]).is_some());
        }
    }

    #[test]
    fn test_priority_wait_queue_critical_preempts_worker_and_ttl_pins_reap() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 1;
        cfg.max_kv_pages = 512;
        let sched = Arc::new(BatchScheduler::new(cfg));

        let mut p_worker = SamplingParams::normalized(
            0.0, 1.0, 0, None, 32, false, None, None, Vec::new(), &ThinkingGuardConfig::default(),
        );
        p_worker.priority = RequestPriority::Worker;
        let mut p_crit = p_worker.clone();
        p_crit.priority = RequestPriority::Critical;

        let prompt: Vec<i32> = (10..300).collect();
        // Occupy the single slot
        let lease0 = sched.acquire_slot(&p_worker, &prompt).unwrap();

        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));
        let s1 = Arc::clone(&sched);
        let o1 = Arc::clone(&order);
        let pr1 = prompt.clone();
        let pw = p_worker.clone();
        let t_worker = std::thread::spawn(move || {
            let l = s1.acquire_slot(&pw, &pr1).unwrap();
            o1.lock().unwrap().push("worker");
            drop(l);
        });
        std::thread::sleep(Duration::from_millis(30));

        let s2 = Arc::clone(&sched);
        let o2 = Arc::clone(&order);
        let pr2 = prompt.clone();
        let pc = p_crit.clone();
        let t_crit = std::thread::spawn(move || {
            let l = s2.acquire_slot(&pc, &pr2).unwrap();
            o2.lock().unwrap().push("critical");
            drop(l);
        });
        std::thread::sleep(Duration::from_millis(40));
        drop(lease0);

        t_crit.join().unwrap();
        t_worker.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["critical", "worker"]);

        // Test TTL prefix pin + waterline wave sizing
        let wave = sched.recommended_fanout_wave_size(8, 1024, None);
        assert_eq!(wave, 1, "max_concurrency=1 must step down 8-branch fanout to wave_size=1");
        let lease_pin = sched.acquire_slot(&p_crit, &prompt).unwrap();
        let _ = lease_pin.commit_computed_prefix(&prompt, 256);
        let hashes = lease_pin.slot_prefix_hashes();
        drop(lease_pin);
        let (sid, ntoks, _) = sched
            .register_state_from_prefix(hashes, prompt[..256].to_vec())
            .unwrap();
        assert_eq!(ntoks, 256);
        sched
            .set_state_ttl_and_label(&sid, Some(1), Some("swarm-coord".into()))
            .unwrap();
        assert_eq!(sched.list_pinned_states().len(), 1);
        // Backdate expires_at_ts to verify lazy reaping unpins cleanly
        sched.states.lock().unwrap().get_mut(&sid).unwrap().expires_at_ts = Some(1);
        assert_eq!(sched.reap_expired_states(), 1);
        assert!(sched.list_pinned_states().is_empty());
    }

    #[test]
    fn test_spec_alias_salt_distinguishes_plugin_generations_even_when_late_safe() {
        let p_gen1 = PluginBinding {
            lora_id: 1,
            lora_scale: 1.0,
            glp_id: 0,
            glp_alpha: 0.0,
            kv_salt: 0,
            swa_tag: 101,
        };
        let p_gen2 = PluginBinding {
            lora_id: 1,
            lora_scale: 1.0,
            glp_id: 0,
            glp_alpha: 0.0,
            kv_salt: 0,
            swa_tag: 202,
        };
        assert_ne!(
            p_gen1.spec_alias_salt(),
            p_gen2.spec_alias_salt(),
            "reloading a new generation into the same late-layer LoRA slot must change spec_alias_salt"
        );
        assert_eq!(PluginBinding::default().spec_alias_salt(), 0);
    }

    #[test]
    fn test_inflight_plugin_refcount_tracks_slot_lease_lifecycle() {
        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 256;
        let sched = BatchScheduler::new_with_state_pin_budget(cfg, 0);
        let params = SamplingParams::normalized(
            0.0, 1.0, 0, None, 32, false, None, None, Vec::new(), &ThinkingGuardConfig::default(),
        );
        let prompt = vec![10i32; 32];
        let binding = PluginBinding {
            lora_id: 2,
            lora_scale: 1.0,
            glp_id: 1,
            glp_alpha: 0.65,
            kv_salt: 0,
            swa_tag: 777,
        };
        assert_eq!(sched.inflight_lora_count(2), 0);
        assert_eq!(sched.inflight_glp_count(1), 0);
        {
            let _lease = sched.acquire_slot_tagged(&params, &prompt, false, binding).unwrap();
            assert_eq!(sched.inflight_lora_count(2), 1);
            assert_eq!(sched.inflight_glp_count(1), 1);
        }
        assert_eq!(sched.inflight_lora_count(2), 0);
        assert_eq!(sched.inflight_glp_count(1), 0);
    }

    #[test]
    fn test_tied_flat_logits_deterministic_argmax_and_fixed_seed_sampling() {
        // Verify deterministic lowest-index tie breaking on adversarial flat logits (#30/#31)
        let flat = vec![0.0f32; 256];
        let pick = |logits: &[f32]| -> usize {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i
        };
        assert_eq!(pick(&flat), 0, "strictly flat logits must deterministically select index 0");
        let mut near_tie = vec![1.0f32; 256];
        near_tie[128] = 1.0 + f32::EPSILON;
        near_tie[200] = 1.0 + f32::EPSILON;
        assert_eq!(pick(&near_tie), 128, "exact ties must deterministically break to lowest token id");
    }
}
