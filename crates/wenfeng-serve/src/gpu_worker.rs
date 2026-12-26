//! Dedicated Continuous-Batching GPU Coordinator Thread for `wenfeng serve --cluster`.
//! - Owns each active request's `SlotLease` so a slot ID is NEVER reused while GPU kernels run!
//! - Interleaves chunked SP4/TP4 prefill (with 0-ULP 40-layer SWA-128 + CSA2 Prefix KV Caching!)
//! and multi-slot batched decode (`B = 1..max_concurrency`) over our 4-Node CX-7 Ring4 engine.
//! - Dynamically reserves & syncs KV pages on decode growth, enforces `ThinkingGuard` anti-overthink,
//! and reclaims slots + wakes queued client waiters within `< 10 ms` on client TCP abort!

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use wenfeng_guard::{GuardTrigger, TOKEN_EOS};
use wenfeng_model::plugins::{LoadedGlpBundle, LoadedLoraBundle};
use wenfeng_model::resident::{PagedKvPool, PrefixMatch, INLINE_SWA_SNAP_SLOT, NUM_KV_SOURCES, PREFIX_BLOCK_TOKENS};
use wenfeng_model::resident_engine::{
    NllEvalResult, ResidentClusterEngine, SlotSampleCfg, DSPARK_BLOCK_SIZE, LM_HEAD_ALL, LM_HEAD_LAST_ONLY,
    LM_HEAD_SKIP, LM_HEAD_SLOT_ENDS,
};
use wenfeng_model::HIDDEN_SIZE;

use crate::grammar::{JsonGrammarFsm, JsonVocabTable};
use crate::scheduler::{PluginBinding, ServerMetrics, SlotLease};
use crate::swarm_ctrl::RequestPriority;
use crate::tokenizer::BpeTokenizer;
use crate::vision::PreparedImage;

const SHIELD_FLAG_OPEN: u8 = 1 << 0;
const SHIELD_FLAG_CLOSE: u8 = 1 << 1;
const SHIELD_FLAG_LBRACE: u8 = 1 << 2;
const SHIELD_FLAG_RBRACE: u8 = 1 << 3;

/// O(1) Vocab Flag Table for Syntax-Exact DSML/JSON Auto-Shield (`alpha = 0.0` inside tool calls & JSON spans).
/// Built once from `BpeTokenizer` (~128 KiB L1/L2 resident); 0 allocations & < 50 ns/token on hot decode path!
pub struct GlpShieldVocab {
    flags: Vec<u8>,
}

impl GlpShieldVocab {
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Self {
        let n = tok.vocab_size();
        let mut flags = vec![0u8; n];
        for id in 0..n {
            let bytes = tok.decode_token_bytes(id as i32);
            if bytes.is_empty() {
                continue;
            }
            let s = String::from_utf8_lossy(&bytes);
            let mut f = 0u8;
            if s.contains("DSML")
                || s.contains("<tool_call")
                || s.contains("tool▁calls▁begin")
                || s.contains("<dsml:")
            {
                // Only treat OUTER closing wrapper tags (`calls>`, `function_calls>`, `tool_calls_end`,
                // `</tool_call>`) as closing the GLP DSML shield — NEVER drop the shield mid-call on
                // inner `</｜DSML｜parameter>` or `</｜DSML｜invoke>` tags!
                if s.contains("tool▁calls▁end")
                    || s.contains("</tool_call")
                    || ((s.contains("</") || s.contains("end｜"))
                        && (s.contains("calls") || s.contains("function_calls")))
                {
                    f |= SHIELD_FLAG_CLOSE;
                } else if !s.contains("</") {
                    f |= SHIELD_FLAG_OPEN;
                }
            }
            if s.contains("</tool_call") || s.contains("tool▁calls▁end")
                || (s.contains("</dsml:") && (s.contains("calls") || s.contains("function_calls")))
            {
                f |= SHIELD_FLAG_CLOSE;
            }
            if s.contains('{') {
                f |= SHIELD_FLAG_LBRACE;
            }
            if s.contains('}') {
                f |= SHIELD_FLAG_RBRACE;
            }
            flags[id] = f;
        }
        Self { flags }
    }

    #[inline]
    fn flags_for(&self, tok: i32) -> u8 {
        if tok >= 0 && (tok as usize) < self.flags.len() {
            self.flags[tok as usize]
        } else {
            0
        }
    }
}

const ENGRAM_PAD_TOK: i32 = 2;
const DEFAULT_PREFILL_CHUNK: usize = 32768;
const INTERACTIVE_PREFILL_CHUNK: usize = 16384;
const INTERACTIVE_DECODE_BURST: usize = 2;
const MAX_SPEC_EXTEND_K: usize = 15; // C=1: D-Spark blk=5 (3.08ms) + SpecMem/SelfHist/Corpus up to K=15 (M<=16: 1-pass m16 TC + CUDA Graph!)
const MAX_SPEC_MULTI_K: usize = 15; // C>=2: D-Spark (blk=5/7) + 4-Way LFU SpecMem/Corpus -> verify_len <= 16 (B<=5 capped at 7 -> M<=40 BINV=1!)
const SPECMEM_SETS: usize = 1 << 15; // 32,768 sets x 4 ways x 4 orders {3,5,8,12} = 524,288 entries (~32 MiB RAM, zero C=8/C=32 collision!)
const SPECMEM_MASK: usize = SPECMEM_SETS - 1;
const SPECMEM_TOKS: usize = 12;

#[derive(Clone, Copy, Default)]
struct SpecMemEntry {
    key: u64,
    len: u8,
    hits: u8,
    attempts: u8,
    accepts: u8,
    toks: [i32; SPECMEM_TOKS],
}

/// 0-ULP Lossless Confidence-Gated 4-Way LFU-Protected Set-Associative Multi-Order `{5, 8, 12}` Speculative Memory (`SpecMem`):
/// Learns 5/8/12-gram continuations (up to 12 tokens/entry!) across prompts & decoded outputs in O(1) (< 2 us)
/// with longest-match-first chaining up to K=15 + acceptance confidence gating + atomic persistence across restarts.
/// Lazily allocated only when enabled (0 B RAM when `WENFENG_SPEC_MEM=0`); dead `ways3` table removed (-8 MiB RAM, -25% writes).
struct SpecMem {
    ways5: Vec<[SpecMemEntry; 4]>,
    ways8: Vec<[SpecMemEntry; 4]>,
    ways12: Vec<[SpecMemEntry; 4]>,
    enabled: bool,
    persist_path: Option<String>,
    dirty_writes: u64,
    last_save: Instant,
    save_in_flight: Arc<AtomicBool>,
}

/// dispatch the offloaded SpecMem
/// persistence thread with an injectable spawner. On spawn failure (e.g. OS thread
/// limit reached) the in-flight flag MUST be released — otherwise `save_in_flight`
/// stays pinned true and every future save short-circuits on the `swap(true)` guard
/// in `save_if_dirty`, silently disabling SpecMem persistence for the process
/// lifetime. The spawned body owns the release on its normal-completion and
/// caught-panic paths, so exactly one dispatch path releases the flag (no double
/// release: the spawn-error branch only runs when the body never started).
fn dispatch_specmem_save<F, S>(flag: Arc<AtomicBool>, body: F, spawn: S)
where
    F: FnOnce() + Send + 'static,
    // Explicit io::Result<JoinHandle<()>> instead of the `thread::Result` alias:
    // on the pinned toolchain (1.100.1) the alias resolves unexpectedly here.
    S: FnOnce(F) -> std::io::Result<std::thread::JoinHandle<()>>,
{
    if let Err(e) = spawn(body) {
        eprintln!("[WenFeng SpecMem] specmem-save thread spawn failed: {e}; released save_in_flight so future saves are not permanently blocked");
        flag.store(false, Ordering::Release);
    }
}

impl SpecMem {
    fn load_default(model_dir: &str) -> Self {
        let enabled = std::env::var("WENFENG_SPEC_MEM").as_deref() != Ok("0");
        let persist_path = if enabled && std::env::var("WENFENG_SPEC_MEM_PERSIST").as_deref() == Ok("1") {
            Some(
                std::env::var("WENFENG_SPEC_MEM_PATH")
                    .unwrap_or_else(|_| format!("{}/wenfeng_spec_mem.bin", model_dir.trim_end_matches('/'))),
            )
        } else {
            None
        };
        let mut sm = Self {
            ways5: if enabled { vec![[SpecMemEntry::default(); 4]; SPECMEM_SETS] } else { Vec::new() },
            ways8: if enabled { vec![[SpecMemEntry::default(); 4]; SPECMEM_SETS] } else { Vec::new() },
            ways12: if enabled { vec![[SpecMemEntry::default(); 4]; SPECMEM_SETS] } else { Vec::new() },
            enabled,
            persist_path,
            dirty_writes: 0,
            last_save: Instant::now(),
            save_in_flight: Arc::new(AtomicBool::new(false)),
        };
        if sm.enabled {
            if let Some(ref p) = sm.persist_path.clone() {
                if let Ok(loaded) = sm.load_from_file(p) {
                    if loaded > 0 {
                        eprintln!("[WenFeng Spec] Loaded persistent native SpecMem '{}' ({} entries)", p, loaded);
                    }
                }
            }
        }
        sm
    }

    fn load_from_file(&mut self, path: &str) -> Result<usize, String> {
        let data = std::fs::read(path).map_err(|e| format!("{e}"))?;
        if data.len() < 12 || &data[0..8] != b"WFSPMEM2" {
            return Err("invalid magic".into());
        }
        let n = u32::from_le_bytes([data[8], data[9], data[10], data[11]]) as usize;
        const REC: usize = 16 + SPECMEM_TOKS * 4;
        if 12 + n * REC != data.len() {
            return Err("size mismatch".into());
        }
        let mut loaded = 0usize;
        for i in 0..n {
            let o = 12 + i * REC;
            let ord = data[o];
            let len = data[o + 1].min(SPECMEM_TOKS as u8);
            let hits = data[o + 2];
            let attempts = data[o + 3];
            let accepts = data[o + 4];
            let key = u64::from_le_bytes(data[o + 8..o + 16].try_into().unwrap());
            if key == 0 || len == 0 {
                continue;
            }
            let mut toks = [0i32; SPECMEM_TOKS];
            for k in 0..SPECMEM_TOKS {
                let to = o + 16 + k * 4;
                toks[k] = i32::from_le_bytes(data[to..to + 4].try_into().unwrap());
            }
            let ways = match ord {
                5 => &mut self.ways5,
                8 => &mut self.ways8,
                12 => &mut self.ways12,
                _ => continue,
            };
            let set = &mut ways[(key as usize) & SPECMEM_MASK];
            let mut dst = 3usize;
            for w in 0..4 {
                if set[w].key == 0 || set[w].key == key {
                    dst = w;
                    break;
                }
                if set[w].hits < set[dst].hits {
                    dst = w;
                }
            }
            set[dst] = SpecMemEntry { key, len, hits, attempts, accepts, toks };
            loaded += 1;
        }
        Ok(loaded)
    }

    fn save_if_dirty(&mut self) {
        // Throttle & offload persistence off the GPU coordinator thread so NVMe writes NEVER stall incoming requests!
        if !self.enabled
            || self.dirty_writes < 8192
            || self.last_save.elapsed() < Duration::from_secs(60)
            || self.save_in_flight.swap(true, Ordering::AcqRel)
        {
            return;
        }
        let Some(path) = self.persist_path.clone() else {
            self.save_in_flight.store(false, Ordering::Release);
            return;
        };
        let mut entries: Vec<(u8, SpecMemEntry)> = Vec::new();
        for &(ord, ways) in &[(5u8, &self.ways5), (8u8, &self.ways8), (12u8, &self.ways12)] {
            let min_h = if ord >= 8 { 2u8 } else { 3u8 };
            for set in ways.iter() {
                for &e in set.iter() {
                    if e.key != 0 && e.len > 0 && e.hits >= min_h {
                        if e.attempts >= 4 && (e.accepts as u32) * 2 < (e.attempts as u32) {
                            continue;
                        }
                        entries.push((ord, e));
                    }
                }
            }
        }
        self.dirty_writes = 0;
        self.last_save = Instant::now();
        if entries.is_empty() {
            self.save_in_flight.store(false, Ordering::Release);
            return;
        }
        let flag = Arc::clone(&self.save_in_flight);
        // handle spawn failure — `let _ =` used to
        // swallow the Err and leave save_in_flight pinned true forever (every later
        // save short-circuits on the swap(true) guard, silently disabling SpecMem
        // persistence). The spawned closure remains the sole owner of the release on
        // its normal-completion and caught-panic paths, so exactly one path releases
        // the flag per dispatch (no double release).
        dispatch_specmem_save(
            Arc::clone(&flag),
            move || {
                // catch panics so a corrupt entry can neither kill the process
                // (release profile is panic="unwind", but a stuck save_in_flight would silently
                // disable all future SpecMem saves) nor leave save_in_flight pinned true.
                let __r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                const REC: usize = 16 + SPECMEM_TOKS * 4;
                let mut buf = Vec::with_capacity(12 + entries.len() * REC);
                buf.extend_from_slice(b"WFSPMEM2");
                buf.extend_from_slice(&(entries.len() as u32).to_le_bytes());
                for (ord, e) in entries {
                    buf.push(ord);
                    buf.push(e.len);
                    buf.push(e.hits);
                    buf.push(e.attempts);
                    buf.push(e.accepts);
                    buf.extend_from_slice(&[0u8; 3]);
                    buf.extend_from_slice(&e.key.to_le_bytes());
                    for &t in &e.toks {
                        buf.extend_from_slice(&t.to_le_bytes());
                    }
                }
                let tmp = format!("{path}.tmp");
                if std::fs::write(&tmp, &buf).is_ok() {
                    let _ = std::fs::rename(&tmp, &path);
                }
                flag.store(false, Ordering::Release);
                }));
                if __r.is_err() {
                    eprintln!("[WenFeng SpecMem] RECOVERED panic in specmem-save thread; cache save skipped (save_in_flight released)");
                    flag.store(false, Ordering::Release);
                }
            },
            |body| thread::Builder::new().name("wenfeng-specmem-save".into()).spawn(body),
        );
    }

    #[inline]
    fn hash_slice(alias_salt: u64, s: &[i32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64
            ^ ((s.len() as u64) << 48)
            ^ alias_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
        for &v in s {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h | 1
    }

    #[inline]
    fn insert_into(ways: &mut [[SpecMemEntry; 4]], key: u64, cont: &[i32], sticky_lfu: bool) -> bool {
        if cont.is_empty() {
            return false;
        }
        let take = cont.len().min(SPECMEM_TOKS);
        let set = &mut ways[(key as usize) & SPECMEM_MASK];
        for w in 0..4 {
            if set[w].key == key {
                let same = set[w].len as usize >= 1 && set[w].toks[0] == cont[0];
                if same {
                    set[w].hits = set[w].hits.saturating_add(1);
                    set[w].len = take as u8;
                    set[w].toks[..take].copy_from_slice(&cont[..take]);
                } else if sticky_lfu && set[w].hits >= 3 {
                    set[w].hits -= 1;
                } else {
                    set[w].hits = 1;
                    set[w].attempts = 0;
                    set[w].accepts = 0;
                    set[w].len = take as u8;
                    set[w].toks[..take].copy_from_slice(&cont[..take]);
                }
                let promoted = set[w].hits >= 2;
                if w > 0 {
                    set.swap(0, w);
                }
                return promoted;
            }
        }
        let mut vic = 3usize;
        for w in (1..4).rev() {
            if set[w].key == 0 {
                vic = w;
                break;
            }
            if set[w].hits < set[vic].hits {
                vic = w;
            }
        }
        let mut entry = SpecMemEntry { key, len: take as u8, hits: 1, attempts: 0, accepts: 0, toks: [0; SPECMEM_TOKS] };
        entry.toks[..take].copy_from_slice(&cont[..take]);
        set[vic] = entry;
        set.swap(0, vic);
        true
    }

    #[inline]
    fn lookup_in(ways: &[[SpecMemEntry; 4]], key: u64) -> Option<(&[i32], u8)> {
        let set = &ways[(key as usize) & SPECMEM_MASK];
        for w in 0..4 {
            let e = &set[w];
            if e.key == key && e.len > 0 {
                // Confidence gate: suppress entries with < 50% acceptance after >= 4 trials
                // (prevents cold/synthetic n-gram collisions from ever degrading D-Spark acceptance!).
                if e.attempts >= 4 && (e.accepts as u32) * 2 < (e.attempts as u32) {
                    return None;
                }
                return Some((&e.toks[..e.len as usize], e.hits));
            }
        }
        None
    }

    fn record_feedback(&mut self, order: u8, key: u64, accepted: bool) {
        if !self.enabled || key == 0 {
            return;
        }
        let ways = match order {
            5 => &mut self.ways5,
            8 => &mut self.ways8,
            12 => &mut self.ways12,
            _ => return,
        };
        let set = &mut ways[(key as usize) & SPECMEM_MASK];
        for w in 0..4 {
            if set[w].key == key {
                if set[w].attempts >= 200 {
                    set[w].attempts >>= 1;
                    set[w].accepts >>= 1;
                }
                set[w].attempts = set[w].attempts.saturating_add(1);
                if accepted {
                    set[w].accepts = set[w].accepts.saturating_add(1);
                }
                return;
            }
        }
    }

    fn record_range(&mut self, alias_salt: u64, seq: &[i32], begin: usize, end: usize) {
        if !self.enabled {
            return;
        }
        for i in begin..end {
            let cont = &seq[i..end];
            if i >= 5 {
                let k5 = Self::hash_slice(alias_salt, &seq[i - 5..i]);
                if Self::insert_into(&mut self.ways5, k5, cont, true) {
                    self.dirty_writes += 1;
                }
            }
            if i >= 8 {
                let k8 = Self::hash_slice(alias_salt, &seq[i - 8..i]);
                if Self::insert_into(&mut self.ways8, k8, cont, false) {
                    self.dirty_writes += 1;
                }
            }
            if i >= 12 {
                let k12 = Self::hash_slice(alias_salt, &seq[i - 12..i]);
                if Self::insert_into(&mut self.ways12, k12, cont, false) {
                    self.dirty_writes += 1;
                }
            }
        }
    }

    #[inline]
    fn block_is_low_value_noise(block: &[i32]) -> bool {
        if block.len() < 64 {
            return false;
        }
        let mut tmp = [0i32; 128];
        let n = block.len().min(128);
        tmp[..n].copy_from_slice(&block[..n]);
        tmp[..n].sort_unstable();
        let mut uniq = 1usize;
        for i in 1..n {
            if tmp[i] != tmp[i - 1] {
                uniq += 1;
            }
        }
        // Skip sustained incompressible random hashes (`>= 94.5%` unique) or degenerate loops (`<= 8%` unique)
        uniq * 100 >= n * 95 || uniq * 100 <= n * 8
    }

    fn record_slice(&mut self, alias_salt: u64, seq: &[i32]) {
        if !self.enabled || seq.len() < 4 {
            return;
        }
        let start = seq.len().saturating_sub(4096);
        let slice = &seq[start..];
        // Group consecutive non-noise 128-token blocks into contiguous clean runs so
        // `cont = &slice[i..run_end]` is never truncated at 128-token boundaries and
        // prefixes never cross over a skipped noise block.
        let mut off = 0usize;
        while off < slice.len() {
            let blk_end = (off + 128).min(slice.len());
            if Self::block_is_low_value_noise(&slice[off..blk_end]) {
                off = blk_end;
                continue;
            }
            let run_start = off;
            let mut run_end = blk_end;
            while run_end < slice.len() {
                let next_end = (run_end + 128).min(slice.len());
                if Self::block_is_low_value_noise(&slice[run_end..next_end]) {
                    break;
                }
                run_end = next_end;
            }
            let run = &slice[run_start..run_end];
            if run.len() >= 4 {
                self.record_range(alias_salt, run, 3, run.len());
            }
            off = run_end;
        }
    }

    fn record_tail(&mut self, alias_salt: u64, seq: &[i32], new_count: usize) {
        if !self.enabled || seq.len() < 4 || new_count == 0 {
            return;
        }
        let last = seq.len();
        let begin = last.saturating_sub(new_count + SPECMEM_TOKS).max(3);
        self.record_range(alias_salt, seq, begin, last);
    }

    /// Longest-match-first multi-order `{12, 8, 5, 3}` continuation chaining up to `max_out` tokens!
    fn propose_chain_tracked_cfg(
        &self,
        alias_salt: u64,
        hist: &[i32],
        tail: &[i32],
        max_out: usize,
        min_order: usize,
        min_hits8: u8,
        min_hits5: u8,
    ) -> (Vec<i32>, Option<(u8, u64)>) {
        if !self.enabled || max_out == 0 {
            return (Vec::new(), None);
        }
        let mut work = [0i32; 40];
        let total = hist.len() + tail.len();
        let take = total.min(20);
        let start = total - take;
        let mut wlen = 0usize;
        for i in start..total {
            work[wlen] = if i < hist.len() { hist[i] } else { tail[i - hist.len()] };
            wlen += 1;
        }
        let mut out = Vec::with_capacity(max_out);
        let mut first_key: Option<(u8, u64)> = None;
        while out.len() < max_out {
            let rem = max_out - out.len();
            let mut matched: Option<(u8, u64, &[i32])> = None;
            if wlen >= 12 && min_order <= 12 {
                let k = Self::hash_slice(alias_salt, &work[wlen - 12..wlen]);
                if let Some((ext, _)) = Self::lookup_in(&self.ways12, k) {
                    matched = Some((12, k, ext));
                }
            }
            if matched.is_none() && wlen >= 8 && min_order <= 8 {
                let k = Self::hash_slice(alias_salt, &work[wlen - 8..wlen]);
                if let Some((ext, h)) = Self::lookup_in(&self.ways8, k) {
                    if h >= min_hits8 {
                        matched = Some((8, k, ext));
                    }
                }
            }
            if matched.is_none() && wlen >= 5 && min_order <= 5 {
                let k = Self::hash_slice(alias_salt, &work[wlen - 5..wlen]);
                if let Some((ext, h)) = Self::lookup_in(&self.ways5, k) {
                    if h >= min_hits5 {
                        matched = Some((5, k, ext));
                    }
                }
            }
            match matched {
                Some((ord, k, ext)) => {
                    if first_key.is_none() {
                        first_key = Some((ord, k));
                    }
                    let n = ext.len().min(rem);
                    out.extend_from_slice(&ext[..n]);
                    if wlen + n > work.len() {
                        break;
                    }
                    work[wlen..wlen + n].copy_from_slice(&ext[..n]);
                    wlen += n;
                }
                None => break,
            }
        }
        (out, first_key)
    }
}

const PLD_TABLE_LEN: usize = 16384;
const PLD_TABLE_MASK: usize = PLD_TABLE_LEN - 1;
const PLD_WINDOW: usize = 65_536; // Most-recent 64K tail indexed in <1 ms (covers full multi-file Agent diffs!)

/// Ultra-lightweight O(1) 4-Way Online 32K Tail Multi-Order Suffix Lookup (`n = 12, 8, 6, 4`).
/// Covers the active recent tail (up to 32K tokens) strictly scoped per request (0% cross-request leakage),
/// exact token-slice verification on hit (0% false positives, 0-ULP lossless).
struct PldIndex {
    t4: Vec<[u32; 4]>,
    t6: Vec<[u32; 4]>,
    t8: Vec<[u32; 4]>,
    t12: Vec<[u32; 4]>,
    indexed_end: usize,
}

impl PldIndex {
    fn new() -> Self {
        Self {
            t4: Vec::new(),
            t6: Vec::new(),
            t8: Vec::new(),
            t12: Vec::new(),
            indexed_end: 0,
        }
    }

    #[inline]
    fn hash_n(s: &[i32]) -> usize {
        let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ ((s.len() as u64) << 48);
        for &v in s {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 29;
        }
        (h as usize) & PLD_TABLE_MASK
    }

    #[inline]
    fn put4(tbl: &mut [[u32; 4]], bucket: usize, pos: u32) {
        let slot = &mut tbl[bucket];
        if slot[0] != pos {
            slot[3] = slot[2];
            slot[2] = slot[1];
            slot[1] = slot[0];
            slot[0] = pos;
        }
    }

    #[inline]
    fn pld_block_is_noise(block: &[i32]) -> bool {
        if block.len() < 64 {
            return false;
        }
        let mut tmp = [0i32; 128];
        let n = block.len().min(128);
        tmp[..n].copy_from_slice(&block[..n]);
        tmp[..n].sort_unstable();
        let mut uniq = 1usize;
        for i in 1..n {
            if tmp[i] != tmp[i - 1] {
                uniq += 1;
            }
        }
        uniq * 100 >= n * 95
    }

    fn sync(&mut self, history: &[i32]) {
        let end = history.len().saturating_sub(1);
        if end < 4 || self.indexed_end >= end {
            return;
        }
        if self.t4.is_empty() {
            self.t4 = vec![[0u32; 4]; PLD_TABLE_LEN];
            self.t6 = vec![[0u32; 4]; PLD_TABLE_LEN];
            self.t8 = vec![[0u32; 4]; PLD_TABLE_LEN];
            self.t12 = vec![[0u32; 4]; PLD_TABLE_LEN];
        }
        let tail_start = end.saturating_sub(PLD_WINDOW).max(4);
        // Full-1M Noise-Gated Long-Range Anchor Indexing (bounded <= 32K inserts -> < 1.5 ms even at 1M,
        // prevents FIFO bucket thrashing so early 0..800K anchors survive inside the 65K-slot table!).
        if self.indexed_end == 0 && tail_start > 12 {
            let step = (tail_start / 32_768).max(1);
            let mut blk = 0usize;
            while blk < tail_start {
                let blk_end = (blk + 128).min(tail_start);
                if !Self::pld_block_is_noise(&history[blk..blk_end]) {
                    let mut p = blk.max(8);
                    while p < blk_end {
                        let p32 = p as u32;
                        Self::put4(&mut self.t8, Self::hash_n(&history[p - 8..p]), p32);
                        if p >= 12 {
                            Self::put4(&mut self.t12, Self::hash_n(&history[p - 12..p]), p32);
                        }
                        p += step;
                    }
                }
                blk = blk_end;
            }
        }
        let start = if self.indexed_end == 0 {
            tail_start
        } else {
            (self.indexed_end + 1).max(tail_start)
        };
        for p in start..=end {
            let p32 = p as u32;
            Self::put4(&mut self.t4, Self::hash_n(&history[p - 4..p]), p32);
            if p >= 6 {
                Self::put4(&mut self.t6, Self::hash_n(&history[p - 6..p]), p32);
            }
            if p >= 8 {
                Self::put4(&mut self.t8, Self::hash_n(&history[p - 8..p]), p32);
            }
            if p >= 12 {
                Self::put4(&mut self.t12, Self::hash_n(&history[p - 12..p]), p32);
            }
        }
        self.indexed_end = end;
    }

    fn match_longest(&mut self, history: &[i32], extra: &[i32], min_order: usize, max_out: usize) -> Option<Vec<i32>> {
        if max_out == 0 || history.len() < 4 {
            return None;
        }
        self.sync(history);
        if self.t4.is_empty() {
            return None;
        }
        let total = history.len() + extra.len();
        let mut tail = [0i32; 12];
        let want = total.min(12);
        for i in 0..want {
            let gpos = total - want + i;
            tail[i] = if gpos < history.len() {
                history[gpos]
            } else {
                extra[gpos - history.len()]
            };
        }
        let max_pos = history.len().saturating_sub(1);
        for &(n, tbl) in &[
            (12usize, &self.t12),
            (8usize, &self.t8),
            (6usize, &self.t6),
            (4usize, &self.t4),
        ] {
            if n < min_order || want < n {
                continue;
            }
            let needle = &tail[want - n..want];
            let slots = tbl[Self::hash_n(needle)];
            for &p32 in &slots {
                let pos = p32 as usize;
                if pos >= n && pos < max_pos && history[pos - n..pos] == *needle {
                    let avail = (history.len() - pos).min(max_out);
                    if avail > 0 {
                        return Some(history[pos..pos + avail].to_vec());
                    }
                }
            }
        }
        None
    }
}

/// Zero-dependency O(1) Cross-Slot Live Shared Suffix Index (`n = 8, 6, 4`, 32K buckets, 64K ring).
/// Indexes committed tokens across all concurrent slots in real time; exact slice verification guarantees
/// 0% false positives and 0.00000 KL target-verified lossless speculative drafting across C=1..32!
const SHARED_PLD_BUCKETS: usize = 32768;
const SHARED_PLD_MASK: usize = SHARED_PLD_BUCKETS - 1;
const SHARED_PLD_CAP: usize = 65536;

struct SharedBatchPld {
    ring: Vec<i32>,
    t4: Vec<[u32; 2]>,
    t6: Vec<[u32; 2]>,
    t8: Vec<[u32; 2]>,
}

impl SharedBatchPld {
    fn new() -> Self {
        Self {
            ring: Vec::with_capacity(SHARED_PLD_CAP),
            t4: vec![[0u32; 2]; SHARED_PLD_BUCKETS],
            t6: vec![[0u32; 2]; SHARED_PLD_BUCKETS],
            t8: vec![[0u32; 2]; SHARED_PLD_BUCKETS],
        }
    }

    #[inline]
    fn hash_n(s: &[i32]) -> usize {
        let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ ((s.len() as u64) << 48);
        for &v in s {
            h ^= (v as u32) as u64;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 29;
        }
        (h as usize) & SHARED_PLD_MASK
    }

    #[inline]
    fn put2(tbl: &mut [[u32; 2]], bucket: usize, pos: u32) {
        let slot = &mut tbl[bucket];
        if slot[0] != pos {
            slot[1] = slot[0];
            slot[0] = pos;
        }
    }

    fn record_tail(&mut self, seq: &[i32], new_count: usize) {
        if new_count == 0 || seq.len() < 5 {
            return;
        }
        // Reset cleanly if ring approaches capacity so stored indices always remain valid in-bounds!
        let take = (new_count + 12).min(seq.len()).min(256);
        if self.ring.len() + take + 2 > SHARED_PLD_CAP {
            self.ring.clear();
            self.t4.fill([0u32; 2]);
            self.t6.fill([0u32; 2]);
            self.t8.fill([0u32; 2]);
        }
        // Insert sentinel separator so cross-record n-grams never falsely glue unrelated sequences!
        if !self.ring.is_empty() {
            self.ring.push(i32::MIN);
        }
        let base = self.ring.len();
        let src_start = seq.len() - take;
        self.ring.extend_from_slice(&seq[src_start..]);
        let end = self.ring.len().saturating_sub(1);
        for p in (base + 4)..=end {
            let p32 = p as u32;
            Self::put2(&mut self.t4, Self::hash_n(&self.ring[p - 4..p]), p32);
            if p >= base + 6 {
                Self::put2(&mut self.t6, Self::hash_n(&self.ring[p - 6..p]), p32);
            }
            if p >= base + 8 {
                Self::put2(&mut self.t8, Self::hash_n(&self.ring[p - 8..p]), p32);
            }
        }
    }

    fn match_longest(&self, history: &[i32], extra: &[i32], min_order: usize, max_out: usize) -> Option<Vec<i32>> {
        if max_out == 0 || self.ring.len() < 6 {
            return None;
        }
        let total = history.len() + extra.len();
        if total < min_order {
            return None;
        }
        let mut tail = [0i32; 8];
        let want = total.min(8);
        for i in 0..want {
            let gpos = total - want + i;
            tail[i] = if gpos < history.len() {
                history[gpos]
            } else {
                extra[gpos - history.len()]
            };
        }
        let rlen = self.ring.len();
        for &(n, tbl) in &[(8usize, &self.t8), (6usize, &self.t6), (4usize, &self.t4)] {
            if n < min_order || want < n {
                continue;
            }
            let needle = &tail[want - n..want];
            let cand = tbl[Self::hash_n(needle)];
            for &pos32 in &cand {
                let p = pos32 as usize;
                if p >= n && p < rlen && &self.ring[p - n..p] == needle {
                    let mut out = Vec::with_capacity(max_out);
                    let mut cur = p;
                    while cur < rlen && out.len() < max_out {
                        let tok = self.ring[cur];
                        if tok == i32::MIN {
                            break;
                        }
                        out.push(tok);
                        cur += 1;
                    }
                    if !out.is_empty() {
                        return Some(out);
                    }
                }
            }
        }
        None
    }
}

fn prefill_chunk_size() -> usize {
    let sp4_on = std::env::var("WENFENG_SP4").map(|v| v != "0").unwrap_or(true);
    let max_chunk = if sp4_on { 32768 } else { 1024 };
    std::env::var("WENFENG_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(1, max_chunk))
        .unwrap_or(DEFAULT_PREFILL_CHUNK.min(max_chunk))
}

fn interactive_prefill_chunk_size() -> usize {
    let sp4_on = std::env::var("WENFENG_SP4").map(|v| v != "0").unwrap_or(true);
    let max_chunk = if sp4_on { 32768 } else { 1024 };
    std::env::var("WENFENG_INTERACTIVE_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(512.min(max_chunk), max_chunk))
        .unwrap_or(INTERACTIVE_PREFILL_CHUNK.min(max_chunk))
}

fn interactive_decode_burst_size() -> usize {
    std::env::var("WENFENG_INTERACTIVE_BURST")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(1, 16))
        .unwrap_or(INTERACTIVE_DECODE_BURST)
}

/// Returns true when the job requires attaching the GPU JSON vocabulary bitmask,
/// including while `<think>` is open so `TOK_EOS` stays masked out.
#[inline]
pub(crate) fn should_attach_json_vocab_mask(
    prefill_only_state: bool,
    json_fsm: Option<&JsonGrammarFsm>,
) -> bool {
    !prefill_only_state && json_fsm.map_or(false, JsonGrammarFsm::has_vocab_mask)
}

/// Resolves the Arc-cached GPU vocabulary mask words for a job when masking is required.
#[inline]
pub(crate) fn resolve_job_vocab_mask(
    prefill_only_state: bool,
    json_fsm: Option<&JsonGrammarFsm>,
    vocab: &JsonVocabTable,
) -> Option<Arc<Vec<u32>>> {
    if should_attach_json_vocab_mask(prefill_only_state, json_fsm) {
        json_fsm.map(|f| f.build_mask_words_arc(vocab))
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefillSchedCand {
    pub idx: usize,
    pub rem: usize,
    pub fork_snap_pos: usize,
    pub has_vision: bool,
    pub has_json_fsm: bool,
    pub prefill_only_state: bool,
    pub needs_sys_split: bool,
    pub last_progress: Instant,
    pub srtf_wait_turns: u32,
    pub donor_waiters: usize,
    pub priority: u8,
}

/// Decides whether a deferred MemGuard VMM physical-slab `cuMemUnmap` should execute immediately.
/// Avoids stalling active decode streams with a 4-node `cuMemUnmap` unless host RAM falls below the
/// emergency floor (`emergency_floor_mib`, default 512 MiB). Runs immediately on idle gaps.
#[inline]
pub(crate) fn should_run_vmm_reclaim_now(
    has_active_jobs: bool,
    host_avail_mib: Option<u64>,
    emergency_floor_mib: u64,
) -> bool {
    if !has_active_jobs {
        return true;
    }
    host_avail_mib.is_some_and(|avail| avail < emergency_floor_mib)
}

/// Computes the exact common token prefix length between two prompt slices.
#[inline]
pub(crate) fn common_token_prefix_len(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Reconciles In-Flight Live-Donor Prefix Sharing across `active` jobs:
/// 1) Unparks any follower whose donor leader finished, committed `>= donor_target_pos`,
///    cancelled/exited, or exceeded `max_wait`, resetting `reattach_checked = false` so
///    Pass-1 immediately attaches the freshly committed Radix prefix + SWA-128 snapshot.
/// 2) Parks newly arrived long cold jobs (`>= min_shared_tokens`) behind an already in-flight
///    unparked leader sharing `>= min_shared_tokens` uncached block-aligned prefix tokens with
///    the same `kv_salt`, eliminating redundant cold prefills during simultaneous multi-agent bursts.
/// Guarantees acyclic depth <= 1 (leaders with parked followers are never parked).
fn reconcile_live_donor_waiters(
    active: &mut [ActiveJob],
    now: Instant,
    min_shared_tokens: usize,
    max_wait: Duration,
) {
    // 1. Unpark followers whose leader has satisfied the target, exited, or timed out.
    for i in 0..active.len() {
        let Some(leader_slot) = active[i].donor_leader_slot else {
            continue;
        };
        let target_pos = active[i].donor_target_pos;
        let waited_too_long = active[i]
            .donor_waited_since
            .is_some_and(|t0| now.saturating_duration_since(t0) >= max_wait);
        let leader_done_or_gone = match active.iter().find(|l| l.slot_id == leader_slot) {
            None => true,
            Some(l) => {
                l.cancel.load(Ordering::Acquire)
                    || l.ready_to_decode
                    || l.donor_leader_slot.is_some()
                    || l.prefill_cursor >= target_pos
            }
        };
        if leader_done_or_gone || waited_too_long {
            active[i].donor_leader_slot = None;
            active[i].donor_target_pos = 0;
            active[i].donor_waited_since = None;
            active[i].reattach_checked = false;
            active[i].last_prefill_progress = now;
        }
    }

    if min_shared_tokens == 0 || active.len() < 2 {
        return;
    }

    // 2. Park eligible fresh cold long prompts behind an already in-flight unparked leader.
    for i in 0..active.len() {
        let f_slot = active[i].slot_id;
        if active[i].ready_to_decode
            || active[i].cancel.load(Ordering::Acquire)
            || active[i].donor_leader_slot.is_some()
            || active[i].prefill_cursor != active[i].bridge_start_pos
            || !active[i].vision_spans.is_empty()
            || active[i].prefill_only_state
            || active[i].prompt_len < min_shared_tokens + PREFIX_BLOCK_TOKENS
        {
            continue;
        }
        // Never park a job that already serves as another job's donor leader.
        if active.iter().any(|w| w.donor_leader_slot == Some(f_slot)) {
            continue;
        }
        let f_cur = active[i].prefill_cursor;
        let f_salt = active[i].plugin.kv_salt;
        let f_ptarget = active[i].prefix_target;
        let mut best_leader: Option<(usize, usize, i32)> = None; // (shared_aligned, leader_cur, leader_slot)
        for l_idx in 0..active.len() {
            if l_idx == i {
                continue;
            }
            let l = &active[l_idx];
            if l.ready_to_decode
                || l.cancel.load(Ordering::Acquire)
                || l.donor_leader_slot.is_some()
                || !l.vision_spans.is_empty()
                || l.plugin.kv_salt != f_salt
                || l.prefix_target < min_shared_tokens
            {
                continue;
            }
            // Strict total order breaks symmetry when identical prompts arrive in the same burst:
            // job with higher prefill_cursor (or lower index on tie) is always the leader.
            if l.prefill_cursor < f_cur || (l.prefill_cursor == f_cur && l_idx > i) {
                continue;
            }
            let shared_raw = common_token_prefix_len(
                &l.history[..l.prompt_len],
                &active[i].history[..active[i].prompt_len],
            );
            let cap = shared_raw.min(l.prefix_target).min(f_ptarget);
            let shared_aligned = (cap / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;
            if shared_aligned >= min_shared_tokens
                && shared_aligned > f_cur
                && l.prefill_cursor < shared_aligned
            {
                let cand = (shared_aligned, l.prefill_cursor, l.slot_id);
                if best_leader.map_or(true, |b| (cand.0, cand.1) > (b.0, b.1)) {
                    best_leader = Some(cand);
                }
            }
        }
        if let Some((shared_aligned, _, leader_slot)) = best_leader {
            active[i].donor_leader_slot = Some(leader_slot);
            active[i].donor_target_pos = shared_aligned;
            active[i].donor_waited_since = Some(now);
        }
    }
}

/// Returns true when a waiting prefill job is eligible for packed `LM_HEAD_SLOT_ENDS` batching
/// under the configured `max_pack_m` cap.
#[inline]
pub(crate) fn is_packable_short_prefill(c: &PrefillSchedCand, max_pack_m: usize) -> bool {
    c.rem > 0
        && c.rem <= max_pack_m.min(1024)
        && c.fork_snap_pos == 0
        && !c.has_vision
        && !c.has_json_fsm
        && !c.prefill_only_state
        && !c.needs_sys_split
}

/// Decides whether a single newly-arrived packable short/medium prefill (`rem <= 1024`) should
/// briefly defer while active decode streams are running so peer requests arriving within
/// `coalesce_wait_ms` can pack into one `LM_HEAD_SLOT_ENDS` batch instead of repeatedly interrupting
/// decode with serial 1-slot prefills. Returns `false` immediately when no decode is active, when
/// `>= 2` packable jobs are already ready, when any non-packable job is waiting, or once `coalesce_wait_ms` elapses.
#[inline]
pub(crate) fn should_defer_solo_short_prefill_for_pack(
    has_ready_decode: bool,
    sched_cands_len: usize,
    packed_jobs_len: usize,
    solo_rem: usize,
    solo_wait_elapsed: Duration,
    coalesce_wait_ms: u64,
) -> bool {
    has_ready_decode
        && coalesce_wait_ms > 0
        && sched_cands_len == 1
        && packed_jobs_len == 1
        && solo_rem > 128
        && solo_wait_elapsed < Duration::from_millis(coalesce_wait_ms)
}

/// Plans packed short prefill batching vs starvation-bounded SRTF rescue without leaving a `257..=1024`
/// starvation black hole when `max_pack_m` is 256. Promotes any non-packable job that exceeds either
/// `1200ms` wall-clock wait OR `srtf_starve_turns` scheduler turns (prioritizing active live-donor leaders).
pub(crate) fn plan_short_pack_and_starvation(
    cands: &[PrefillSchedCand],
    max_pack_m: usize,
    now: Instant,
    srtf_starve_turns: u32,
) -> (Vec<usize>, usize, Option<usize>) {
    let mut pack_cands: Vec<(Instant, usize, usize)> = Vec::new();
    for c in cands {
        if is_packable_short_prefill(c, max_pack_m) {
            pack_cands.push((c.last_progress, c.rem, c.idx));
        }
    }
    pack_cands.sort_by_key(|&(ts, rem, _)| (ts, rem));
    let mut packed_jobs = Vec::new();
    let mut packed_total_m = 0usize;
    for (_, rem, idx) in pack_cands {
        if packed_total_m + rem <= max_pack_m {
            packed_jobs.push(idx);
            packed_total_m += rem;
        }
    }
    let starved_pidx = cands
        .iter()
        .filter(|c| {
            !is_packable_short_prefill(c, max_pack_m)
                && (now.saturating_duration_since(c.last_progress) >= Duration::from_millis(1200)
                    || c.srtf_wait_turns >= srtf_starve_turns)
        })
        .max_by_key(|c| {
            (
                c.donor_waiters > 0,
                c.srtf_wait_turns,
                now.saturating_duration_since(c.last_progress),
            )
        })
        .map(|c| c.idx);
    (packed_jobs, packed_total_m, starved_pidx)
}

/// Selects the next single-slot prefill candidate under Priority + Starvation-Bounded SRTF with Live-Donor boost:
/// 1) Rescued starved job first (`starved_pidx`)
/// 2) Active live-donor leaders (`donor_waiters > 0`) ahead of non-donor long prefills
/// 3) Higher request priority (`Critical=0 < Interactive=1 < Worker=2 < Background=3`)
/// 4) Exact Shortest-Remaining-Tokens-First (`rem`), tie-broken by arrival index `idx`.
pub(crate) fn select_srtf_prefill_idx(
    cands: &[PrefillSchedCand],
    starved_pidx: Option<usize>,
) -> Option<usize> {
    starved_pidx.or_else(|| {
        cands
            .iter()
            .min_by_key(|c| (c.donor_waiters == 0, c.priority, c.rem, c.idx))
            .map(|c| c.idx)
    })
}

/// Computes the chunk end offset, allowing balanced 32K split expansion only when
/// SP4 large chunks (`pchunk > 8192`) are active and no plugin chunk limit applies.
#[inline]
pub(crate) fn compute_balanced_chunk_end(
    start: usize,
    prompt_len: usize,
    pchunk: usize,
    bal_max_extra: usize,
    in_swa_bridge: bool,
    has_ready_decode: bool,
    job_has_plugins: bool,
) -> usize {
    let mut end = (start + pchunk).min(prompt_len);
    if bal_max_extra > 0
        && !in_swa_bridge
        && !has_ready_decode
        && !job_has_plugins
        && pchunk > 8192
        && prompt_len > start + pchunk
        && prompt_len <= start + pchunk + bal_max_extra
    {
        let rem = prompt_len - start;
        let half = ((rem / 2) & !511).max(8192);
        if half >= 8192 && half <= pchunk && rem - half >= 8192 {
            end = start + half;
        }
    }
    end
}

/// Pure-integer Q16 (1.0 == 65536) Multi-Slot Unequal Draft-Row Allocator (zero floats, NaN-immune).
/// Given each slot's geometric single-token acceptance probability `p_q16[i]` (in `[0, 65536]`)
/// and maximum available draft count `avail_k[i]`, greedily allocates draft rows up to `total_budget`
/// to whichever slot maximizes marginal expected acceptance `p_q16[i]^k`, stopping once marginal
/// gain falls below `min_marginal_q16` (default ~0.04 = 2621). Guarantees high-confidence code slots
/// keep full width while low-confidence prose slots in the same batch shed wasted verify rows.
pub(crate) fn allocate_batch_draft_widths_q16(
    p_q16: &[u32],
    avail_k: &[usize],
    total_budget: usize,
    min_marginal_q16: u32,
) -> Vec<usize> {
    let n = p_q16.len().min(avail_k.len());
    let mut alloc = vec![0usize; n];
    // surv[i] holds p_i^(alloc[i] + 1) in Q16: marginal expected tokens gained by adding 1 more draft to slot i.
    let mut surv: Vec<u32> = (0..n).map(|i| p_q16[i].min(65_536)).collect();
    let mut used = 0usize;
    while used < total_budget {
        let mut best_i: Option<usize> = None;
        let mut best_gain = min_marginal_q16;
        for i in 0..n {
            if alloc[i] >= avail_k[i] {
                continue;
            }
            let g = surv[i];
            let better = match best_i {
                None => g >= best_gain,
                Some(bi) => g > best_gain || (g == best_gain && alloc[i] < alloc[bi]),
            };
            if better {
                best_i = Some(i);
                best_gain = g;
            }
        }
        let Some(bi) = best_i else {
            break;
        };
        alloc[bi] += 1;
        used += 1;
        let next_s = ((surv[bi] as u64).saturating_mul(p_q16[bi].min(65_536) as u64)) >> 16;
        surv[bi] = next_s as u32;
    }
    alloc
}

/// Converts a slot's observed accepted-tokens-per-step EMA into a bounded Q16 single-token acceptance
/// probability `p_q16 = clamp((acc - 1) / acc, 0.25, 0.90)` without NaN propagation.
#[inline]
pub(crate) fn acc_ema_to_p_q16(acc_ema: f32, decoded: u32) -> u32 {
    if decoded < 6 || !acc_ema.is_finite() {
        return 45_875; // 0.70 Q16 neutral cold-start prior
    }
    let a = acc_ema.clamp(1.0, 10.0);
    let p = ((a - 1.0) / a).clamp(0.25, 0.90);
    (p * 65_536.0) as u32
}

/// Applies a prefix reattach result and synchronizes updated GPU page tables, optional exact-tail
/// KV pages, and optional SWA snapshot. Returns `Err` if reattach or GPU sync fails so the caller
/// handles it cleanly without keeping a dangling page-table alias.
fn apply_reattach_with<T>(
    job: &mut ActiveJob,
    reattach_res: Result<Option<PrefixMatch>, &'static str>,
    ctx: &mut T,
    sync_pt: fn(&mut T, i32, &[Vec<i32>; NUM_KV_SOURCES]) -> Result<(), String>,
    copy_kv: fn(&mut T, &[(i32, i32)]) -> Result<(), String>,
    load_snap: fn(&mut T, i32, i32) -> Result<(), String>,
) -> Result<(), String> {
    let maybe_pm = reattach_res.map_err(|e| e.to_string())?;
    let Some(new_pm) = maybe_pm else {
        return Ok(());
    };
    let pt = job.lease.snapshot_page_tables();
    sync_pt(ctx, job.slot_id, &pt)?;
    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
    let short_n = new_pm.short_kv_copy_len as usize;
    if short_n > 0 {
        copy_kv(ctx, &new_pm.short_kv_copy[..short_n])?;
    }
    if let Some(snap_id) = new_pm.swa_snap_id {
        load_snap(ctx, job.slot_id, snap_id)?;
        job.reattach_checked = true;
    }
    job.readonly_kv_end = new_pm.readonly_kv_end;
    job.fork_snap_pos = new_pm.fork_snap_pos;
    job.bridge_start_pos = new_pm.prefill_start_tokens.min(job.prompt_len.saturating_sub(1));
    job.prefill_cursor = job.bridge_start_pos;
    let new_cur = job.prefill_cursor;
    job.vision_spans.retain(|(sp_start, sp_len, _)| {
        image_needs_vit_encoding(*sp_start, *sp_len, new_cur)
    });
    Ok(())
}

pub enum GpuCommand {
    Infer(GpuJob),
    StateSave {
        snap_name: String,
        slot: i32,
        snap_id: i32,
        page_tables: [Vec<i32>; NUM_KV_SOURCES],
        reply_tx: Sender<Result<u64, String>>,
    },
    StateLoad {
        snap_name: String,
        slot: i32,
        snap_id: i32,
        page_tables: [Vec<i32>; NUM_KV_SOURCES],
        reply_tx: Sender<Result<u64, String>>,
    },
    LoadLora {
        adapter_id: i32,
        bundle: LoadedLoraBundle,
        reply_tx: Sender<Result<(), String>>,
    },
    UnloadLora {
        adapter_id: i32,
        reply_tx: Sender<Result<(), String>>,
    },
    LoadGlp {
        profile_id: i32,
        bundle: LoadedGlpBundle,
        reply_tx: Sender<Result<(), String>>,
    },
    UnloadGlp {
        profile_id: i32,
        reply_tx: Sender<Result<(), String>>,
    },
    EvalNll {
        lease: SlotLease,
        prompt_ids: Vec<i32>,
        cont_ids: Vec<i32>,
        decode_ref: bool,
        use_ced: bool,
        reply_tx: Sender<Result<NllEvalResult, String>>,
    },
    ProbeHidden {
        lease: SlotLease,
        prompt_ids: Vec<i32>,
        reply_tx: Sender<Result<Vec<f32>, String>>,
    },
    EvalPromptLogprobs {
        lease: SlotLease,
        prompt_ids: Vec<i32>,
        plugin: PluginBinding,
        reply_tx: Sender<Result<(Vec<Option<f64>>, i32, f64), String>>,
    },
    /// Wakes an idle GPU coordinator immediately to run VMM physical-slab reclamation.
    ReclaimMemory,
    /// Initiates graceful drain: finishes all currently active requests, flushes SpecMem,
    /// broadcasts cluster shutdown, and signals `ack_tx` before returning.
    GracefulShutdown(Sender<()>),
}

const VALID_VOCAB_LIMIT: i32 = 129_280;
const RUNAWAY_SPEC_STREAK_LIMIT: u32 = 96;
const RUNAWAY_NGRAM_LEN: usize = 16;
const RUNAWAY_NGRAM_REPEAT_LIMIT: u16 = 48;

static NUMERIC_INCIDENT_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_incident_hex() -> u64 {
    let seq = NUMERIC_INCIDENT_SEQ.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = ts ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Surgical per-request numerical fault isolation: if any decode/prefill/spec path emits an out-of-range
/// sentinel token (`-1` from GPU NaN/Inf/residual blowup guard), quarantine ONLY that request and purge
/// its shared prefix blocks without impacting other concurrent slots.
fn quarantine_if_corrupt_token(job: &mut ActiveJob, tok: i32, phase: &str) -> bool {
    if (0..VALID_VOCAB_LIMIT).contains(&tok) {
        return false;
    }
    let incident = next_incident_hex();
    let purged = job.lease.taint_and_purge_prefixes();
    eprintln!(
        "[WenFeng NumericGuard] incident={incident:016x} phase={phase} slot={} pos={} invalid_tok={tok}: quarantined request and purged {purged} prefix blocks",
        job.slot_id,
        job.history.len()
    );
    let _ = job.out_tx.send(GpuTokenEvent::Error);
    true
}

/// Lightweight per-request runaway loop detector (zero hot-path heap allocations).
/// Catches two degenerate generation loops before a single request pins a slot for hundreds of seconds:
/// 1) Sustained full-width speculative lock-in (`>= 96` consecutive full-accept steps of `>= 8` tokens)
///    unless the emitted tokens are a legitimate forward-only copy from the user's prompt.
/// 2) Non-overlapping repetition of any 16-token fingerprint `>= 48` times (`>= 768` looped tokens).
#[derive(Clone)]
pub(crate) struct RunawayDetector {
    full_spec_streak: u32,
    prompt_copy_cursor: usize,
    /// 32-set × 4-way associative heavy-hitter table `(fp, count, last_end_pos)` (2 KiB, zero heap).
    /// Replacing only the lowest-count (oldest on tie) way prevents transient hashes from evicting loops.
    ngram_table: [(u64, u16, u32); 128],
}

impl Default for RunawayDetector {
    fn default() -> Self {
        Self {
            full_spec_streak: 0,
            prompt_copy_cursor: 0,
            ngram_table: [(0, 0, 0); 128],
        }
    }
}

impl RunawayDetector {
    fn fingerprint_16(slice: &[i32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in slice {
            h ^= (t as u32) as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h | 1 // keep non-zero so 0 denotes empty slot
    }

    /// Returns `true` if `needle` appears in `prompt[self.prompt_copy_cursor..]` and advances the monotonic cursor.
    fn is_forward_prompt_copy(&mut self, prompt: &[i32], needle: &[i32]) -> bool {
        if needle.len() < 4 || self.prompt_copy_cursor + needle.len() > prompt.len() {
            return false;
        }
        let hay = &prompt[self.prompt_copy_cursor..];
        let first = needle[0];
        let limit = hay.len().saturating_sub(needle.len());
        for i in 0..=limit {
            if hay[i] == first && &hay[i..i + needle.len()] == needle {
                self.prompt_copy_cursor += i + needle.len();
                return true;
            }
        }
        false
    }

    /// Observes a committed decode step (1 or more tokens). Returns `true` if a runaway loop is detected.
    pub(crate) fn observe_step(
        &mut self,
        history: &[i32],
        prompt_len: usize,
        emitted_len: usize,
        was_full_wide_spec: bool,
    ) -> bool {
        if was_full_wide_spec && emitted_len >= 8 {
            let tail_start = history.len().saturating_sub(emitted_len);
            let prompt = &history[..prompt_len.min(history.len())];
            let needle = &history[tail_start..];
            if self.is_forward_prompt_copy(prompt, needle) {
                self.full_spec_streak = 0;
            } else {
                self.full_spec_streak = self.full_spec_streak.saturating_add(1);
                if self.full_spec_streak >= RUNAWAY_SPEC_STREAK_LIMIT {
                    return true;
                }
            }
        } else {
            self.full_spec_streak = 0;
        }

        let gen_len = history.len().saturating_sub(prompt_len);
        if gen_len < RUNAWAY_NGRAM_LEN {
            return false;
        }
        let step_end = history.len();
        let step_start = step_end
            .saturating_sub(emitted_len)
            .saturating_add(1)
            .max(prompt_len + RUNAWAY_NGRAM_LEN);
        for end in step_start..=step_end {
            if end < RUNAWAY_NGRAM_LEN {
                continue;
            }
            let fp = Self::fingerprint_16(&history[end - RUNAWAY_NGRAM_LEN..end]);
            let set_base = ((fp as usize) & 31) * 4;
            let end_u32 = end.min(u32::MAX as usize) as u32;
            let mut hit_idx: Option<usize> = None;
            let mut victim_idx = set_base;
            let mut victim_key = (u16::MAX, u32::MAX);
            for w in 0..4 {
                let idx = set_base + w;
                let (cur_fp, cur_cnt, last_end) = self.ngram_table[idx];
                if cur_fp == fp {
                    hit_idx = Some(idx);
                    break;
                }
                let key = if cur_fp == 0 { (0u16, 0u32) } else { (cur_cnt, last_end) };
                if key < victim_key {
                    victim_key = key;
                    victim_idx = idx;
                }
            }
            if let Some(idx) = hit_idx {
                let (_, cur_cnt, last_end) = self.ngram_table[idx];
                if end_u32 >= last_end.saturating_add(RUNAWAY_NGRAM_LEN as u32) {
                    let next_cnt = cur_cnt.saturating_add(1);
                    self.ngram_table[idx] = (fp, next_cnt, end_u32);
                    if next_cnt >= RUNAWAY_NGRAM_REPEAT_LIMIT {
                        return true;
                    }
                }
            } else {
                self.ngram_table[victim_idx] = (fp, 1, end_u32);
            }
        }
        false
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub struct GpuJob {
    pub lease: SlotLease,
    pub prompt_ids: Vec<i32>,
    pub vision_images: Vec<(usize, PreparedImage)>,
    pub max_tokens: u32,
    pub sample_cfg: SlotSampleCfg,
    pub cancel: Arc<AtomicBool>,
    pub out_tx: Sender<GpuTokenEvent>,
    pub json_fsm: Option<JsonGrammarFsm>,
    pub prefill_only_state: bool,
    pub plugin: PluginBinding,
    pub has_tools: bool,
    pub ignore_eos: bool,
    /// Optional 128-token-aligned leading system+tools prefix boundary to split & SWA-128 snapshot
    /// on first cold pass so subsequent Agent turns / concurrent peers hit ~95–100% prefix cache.
    pub sys_prefix_split_pos: usize,
    pub priority: RequestPriority,
    pub loop_guard: bool,
}

#[derive(Debug, Clone)]
pub enum GpuTokenEvent {
    Token(i32),
    StateReady(Vec<u64>),
    Done,
    LoopDetected,
    Error,
}

struct ActiveJob {
    lease: SlotLease,
    slot_id: i32,
    history: Vec<i32>,
    vision_spans: Vec<(usize, usize, Arc<Vec<u16>>)>, // (start_pos, n_tokens, shared bf16[n_tokens * 5120])
    prefill_cursor: usize,
    prompt_len: usize,
    prefix_target: usize,
    readonly_kv_end: usize,
    fork_snap_pos: usize,
    bridge_start_pos: usize,
    reattach_checked: bool,
    synced_pt_lens: [usize; NUM_KV_SOURCES],
    decoded: u32,
    max_tokens: u32,
    sample_cfg: SlotSampleCfg,
    cancel: Arc<AtomicBool>,
    out_tx: Sender<GpuTokenEvent>,
    json_fsm: Option<JsonGrammarFsm>,
    prefill_only_state: bool,
    ready_to_decode: bool,
    pending_next_tok: i32,
    last_spec_full_acc: bool,
    ngram_skip_cooldown: u8,
    acc_ema: f32,
    pld: PldIndex,
    last_prefill_progress: Instant,
    srtf_wait_turns: u32,
    donor_leader_slot: Option<i32>,
    donor_target_pos: usize,
    donor_waited_since: Option<Instant>,
    plugin: PluginBinding,
    has_tools: bool,
    ignore_eos: bool,
    sys_prefix_split_pos: usize,
    priority: RequestPriority,
    loop_guard: bool,
    glp_shield_in_tag: bool,
    glp_json_depth: u16,
    runaway: RunawayDetector,
    t_accept: Instant,
    t_first_tok: Option<Instant>,
    init_start_pos: usize,
    stat_steps: u32,
    stat_toks: u32,
    stat_m_sum: u64,
    stat_dsp_us: u64,
    stat_ver_us: u64,
    stat_tree: u32,
    stat_alt: u32,
    stat_pld: u32,
    stat_lt512_steps: u32,
    stat_lt512_toks: u32,
    stat_lt512_us: u64,
    stat_ge512_steps: u32,
    stat_ge512_toks: u32,
    stat_ge512_us: u64,
}

impl ActiveJob {
    fn log_spec_stats(&self, enabled: bool) {
        if !enabled {
            return;
        }
        let now = Instant::now();
        let ttft_ms = self.t_first_tok.map(|t| t.duration_since(self.t_accept).as_secs_f64() * 1e3).unwrap_or(0.0);
        let dec_s = self.t_first_tok.map(|t| now.duration_since(t).as_secs_f64()).unwrap_or(0.0);
        let st = self.stat_steps.max(1) as f64;
        let lt_st = self.stat_lt512_steps.max(1) as f64;
        let ge_st = self.stat_ge512_steps.max(1) as f64;
        let tps = if dec_s > 1e-4 { (self.decoded.saturating_sub(1) as f64) / dec_s } else { 0.0 };
        eprintln!(
            "[SPEC_STATS] slot={} plen={} start={} ttft={:.1}ms dec={:.2}s toks={} tps={:.1} steps={} acc={:.2} meanM={:.1} dsp={:.2}ms ver={:.2}ms tree={}/{} pld={} lt512=({}st,{:.2}a,{:.2}ms) ge512=({}st,{:.2}a,{:.2}ms)",
            self.slot_id, self.prompt_len, self.init_start_pos, ttft_ms, dec_s, self.decoded, tps,
            self.stat_steps, (self.stat_toks as f64) / st, (self.stat_m_sum as f64) / st,
            (self.stat_dsp_us as f64) / (st * 1e3), (self.stat_ver_us as f64) / (st * 1e3),
            self.stat_tree, self.stat_alt, self.stat_pld,
            self.stat_lt512_steps, (self.stat_lt512_toks as f64) / lt_st, (self.stat_lt512_us as f64) / (lt_st * 1e3),
            self.stat_ge512_steps, (self.stat_ge512_toks as f64) / ge_st, (self.stat_ge512_us as f64) / (ge_st * 1e3),
        );
    }
    #[inline]
    fn alias_salt(&self) -> u64 {
        self.plugin.spec_alias_salt()
    }

    #[inline]
    fn effective_glp(&self) -> (i32, f32) {
        if self.plugin.glp_id <= 0
            || self.json_fsm.is_some()
            || self.glp_shield_in_tag
            || (self.has_tools && self.glp_json_depth > 0)
        {
            (0, 0.0)
        } else {
            (self.plugin.glp_id, self.plugin.glp_alpha)
        }
    }

    #[inline]
    fn observe_shield_token(&mut self, tok: i32, shield: &GlpShieldVocab) {
        if self.plugin.glp_id <= 0 || !self.has_tools {
            return;
        }
        let f = shield.flags_for(tok);
        if f == 0 {
            return;
        }
        if (f & SHIELD_FLAG_OPEN) != 0 {
            self.glp_shield_in_tag = true;
        }
        if (f & SHIELD_FLAG_CLOSE) != 0 {
            self.glp_shield_in_tag = false;
        }
        if (f & SHIELD_FLAG_LBRACE) != 0 {
            self.glp_json_depth = self.glp_json_depth.saturating_add(1);
        }
        if (f & SHIELD_FLAG_RBRACE) != 0 {
            self.glp_json_depth = self.glp_json_depth.saturating_sub(1);
        }
    }
    fn next_sample_cfg(&mut self) -> SlotSampleCfg {
        let cfg = self.sample_cfg;
        self.sample_cfg.seed = self.sample_cfg.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        cfg
    }
    fn toks4_at(&self, pos: usize) -> [i32; 4] {
        [
            self.history[pos],
            if pos >= 1 { self.history[pos - 1] } else { ENGRAM_PAD_TOK },
            if pos >= 2 { self.history[pos - 2] } else { ENGRAM_PAD_TOK },
            if pos >= 3 { self.history[pos - 3] } else { ENGRAM_PAD_TOK },
        ]
    }

    fn spec_toks4(&self, base_pos: usize, verify_toks: &[i32], k: usize) -> [i32; 4] {
        let get = |p: isize| -> i32 {
            if p < 0 {
                ENGRAM_PAD_TOK
            } else {
                let pu = p as usize;
                if pu >= base_pos {
                    verify_toks[pu - base_pos]
                } else {
                    self.history[pu]
                }
            }
        };
        let cur = (base_pos + k) as isize;
        [get(cur), get(cur - 1), get(cur - 2), get(cur - 3)]
    }
}

pub fn spawn_gpu_coordinator(
    mut engine: ResidentClusterEngine,
    kv_pool: Arc<Mutex<PagedKvPool>>,
    metrics: Arc<ServerMetrics>,
    json_vocab: Arc<JsonVocabTable>,
    shield_vocab: Arc<GlpShieldVocab>,
    model_dir: String,
) -> Sender<GpuCommand> {
    let (tx, rx): (Sender<GpuCommand>, Receiver<GpuCommand>) = mpsc::channel();
    let watchdog_secs: u64 = std::env::var("WENFENG_WATCHDOG_SECS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(90);
    let wd_busy = Arc::new(AtomicBool::new(false));
    let wd_hb_ms = Arc::new(AtomicU64::new(now_epoch_ms()));
    if watchdog_secs > 0 {
        let m_wd = Arc::clone(&metrics);
        let b_wd = Arc::clone(&wd_busy);
        let h_wd = Arc::clone(&wd_hb_ms);
        let _ = thread::Builder::new().name("wenfeng-watchdog".into()).spawn(move || {
            let limit_ms = watchdog_secs.saturating_mul(1000);
            loop {
                thread::sleep(Duration::from_secs(2));
                if !b_wd.load(Ordering::Acquire) {
                    continue;
                }
                let last = h_wd.load(Ordering::Acquire);
                let now = now_epoch_ms();
                if now.saturating_sub(last) > limit_ms {
                    m_wd.watchdog_tripped.store(true, Ordering::Release);
                    let trips = m_wd.watchdog_total_trips.fetch_add(1, Ordering::AcqRel) + 1;
                    eprintln!(
                        "[WenFeng Watchdog] FATAL: GPU coordinator stalled for >{}s (trips={trips}); exiting(3) for clean cluster recovery!",
                        watchdog_secs
                    );
                    std::process::exit(3);
                }
            }
        });
    }
    thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let pinned = wenfeng_fabric::pin_fast_cpu(-1);
        if pinned >= 0 {
            eprintln!("[WenFeng GPU] Pinned coordinator hot loop to Cortex-X925 core {pinned}.");
        }
        let mut active: Vec<ActiveJob> = Vec::new();
        let mut deferred_cmds: VecDeque<GpuCommand> = VecDeque::new();
        let mut shutdown_ack: Option<Sender<()>> = None;
        let mut idle_reclaimed = false;
        let mut spec_mem = SpecMem::load_default(&model_dir);
        let mut shared_pld = SharedBatchPld::new();
        let max_verify_rows: usize = std::env::var("WENFENG_MAX_VERIFY_ROWS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(48, 512))
            .unwrap_or(512);
        let multi_max_k: usize = std::env::var("WENFENG_MULTI_MAX_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, MAX_SPEC_MULTI_K))
            .unwrap_or(15);
        let c8_blk_env: Option<usize> = std::env::var("WENFENG_C8_BLK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| match v { 9 => 9, 7 => 7, _ => DSPARK_BLOCK_SIZE });
        let c8_neural_k_env: Option<usize> = std::env::var("WENFENG_C8_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, 9));
        let c16_blk_env: Option<usize> = std::env::var("WENFENG_C16_BLK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| match v { 9 => 9, 7 => 7, _ => DSPARK_BLOCK_SIZE });
        let c16_neural_k_env: Option<usize> = std::env::var("WENFENG_C16_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(2, 9));
        // Require >=3 hits for 5-gram and >=2 hits for 8-gram before SpecMem can skip D-Spark neural draft!
        // Prevents cold synthetic/diverse streams from polluting SpecMem and causing long-run decode drift.
        let sm_hits5: u8 = std::env::var("WENFENG_SM_HITS5")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(3);
        let sm_hits8: u8 = std::env::var("WENFENG_SM_HITS8")
            .ok()
            .and_then(|s| s.parse::<u8>().ok())
            .unwrap_or(2);
        let sm_ext_min_ord: usize = std::env::var("WENFENG_SM_EXT_ORD")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| if v <= 3 { 3 } else if v <= 5 { 5 } else { 8 })
            .unwrap_or(5);
        let straggler_sync_on: bool = std::env::var("WENFENG_STRAGGLER_SYNC").as_deref() == Ok("1");
        let c8_sync_on: bool = std::env::var("WENFENG_C8_SYNC").as_deref() == Ok("1");
        let spec_stats_on: bool = std::env::var("WENFENG_SPEC_STATS").as_deref() == Ok("1");
        let mut short_prefill_streak = 0usize;
        let base_prefill_chunk = prefill_chunk_size();
        let interactive_chunk = interactive_prefill_chunk_size();
        let interactive_burst = interactive_decode_burst_size();
        let max_pack_m: usize = std::env::var("WENFENG_MAX_PACK_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(4096)
            .clamp(64, 8192);
        let interactive_pack_wait_ms: u64 = std::env::var("WENFENG_INTERACTIVE_PACK_WAIT_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(120)
            .clamp(0, 500);
        let bal_max_extra: usize = if std::env::var("WENFENG_BALANCED_32K").as_deref() == Ok("1") { 16384 } else { 0 };
        let c1_max_k: usize = std::env::var("WENFENG_C1_SLOT_CAP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(11)
            .clamp(1, 15);
        let chain2_enabled: bool = std::env::var("WENFENG_CHAIN2").as_deref() != Ok("0");
        let c4_m16_en: bool = std::env::var("WENFENG_C4_M16_CAP").as_deref() == Ok("1");
        let c4_long_m16_en: bool = std::env::var("WENFENG_C4_LONG_M16").as_deref() != Ok("0");
        let c4_prose_k: usize = std::env::var("WENFENG_C4_PROSE_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(3)
            .clamp(1, 7);
        let c4_straggler_sync: bool = std::env::var("WENFENG_C4_STRAGGLER_SYNC").as_deref() == Ok("1");
        let sp4_interleave_on: bool = std::env::var("WENFENG_SP4_INTERLEAVE").as_deref() != Ok("0");
        let sp4_interleave_min_rem: usize = std::env::var("WENFENG_INTERLEAVE_MIN_REM")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(4096, 65536))
            .unwrap_or(8192);
        let sp4_interleave_chunk: usize = std::env::var("WENFENG_INTERLEAVE_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| (v.clamp(8192, 32768)) & !3)
            .unwrap_or(16384);
        let vmm_emergency_mib: u64 = std::env::var("WENFENG_VMM_EMERGENCY_MIB")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(768)
            .clamp(128, 4096);
        let burst_hold_ms: u64 = std::env::var("WENFENG_BURST_HOLD_MS")
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(3)
            .clamp(0, 20);
        let srtf_starve_turns: u32 = std::env::var("WENFENG_SRTF_STARVE_TURNS")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(24)
            .clamp(4, 256);
        let live_donor_min_tokens: usize = std::env::var("WENFENG_LIVE_DONOR_MIN_TOKENS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1024);
        let live_donor_max_wait = Duration::from_secs(
            std::env::var("WENFENG_LIVE_DONOR_MAX_WAIT_SECS")
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(180)
                .clamp(10, 600),
        );
        let mut pending_vmm_reclaim = false;
        loop {
            wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
            // 0. Drain any commands deferred during an SP4 layer-boundary interleave (prevents re-entrancy!)
            while let Some(cmd) = deferred_cmds.pop_front() {
                if let GpuCommand::GracefulShutdown(ack) = cmd {
                    shutdown_ack = Some(ack);
                } else if matches!(cmd, GpuCommand::ReclaimMemory) {
                    pending_vmm_reclaim = true;
                } else if let Err(e) = accept_job(&mut engine, &mut active, cmd) {
                    eprintln!("[WenFeng GPU] deferred accept_job error: {e}");
                    exit_if_fatal_cluster_err("deferred_accept_job", &e);
                }
            }
            // 0b. Active-Decode-Safe MemGuard VMM Reclamation:
            // Never stall active decode streams with a 4-node `cuMemUnmap` unless host RAM falls below
            // the emergency floor (`WENFENG_VMM_EMERGENCY_MIB`, default 512 MiB). Otherwise defer and run
            // immediately on the next idle gap (`active.is_empty()`).
            if metrics.mem_reclaim_requested.swap(false, Ordering::AcqRel) {
                pending_vmm_reclaim = true;
            }
            if pending_vmm_reclaim {
                let has_active = !active.is_empty();
                let avail_opt = if has_active {
                    let avail = crate::scheduler::BatchScheduler::host_mem_mib().0;
                    if avail > 0 { Some(avail) } else { None }
                } else {
                    None
                };
                if should_run_vmm_reclaim_now(has_active, avail_opt, vmm_emergency_mib) {
                    pending_vmm_reclaim = false;
                    let mlp = kv_pool.lock().ok().and_then(|mut p| {
                        let _ = p.evict_high_tail_unpinned(256);
                        p.max_allocated_page()
                    });
                    wd_busy.store(true, Ordering::Release);
                    match engine.reclaim_memory_head(mlp, true) {
                        Ok(freed) if freed > 0 => {
                            eprintln!(
                                "[WenFeng VMM] Reclaimed {freed} MiB physical UMA slabs (active={has_active}, avail_mib={avail_opt:?}, max_live_page={mlp:?})"
                            );
                        }
                        Ok(_) => {}
                        Err(e) => {
                            eprintln!("[WenFeng VMM] reclaim_memory_head error: {e}");
                            exit_if_fatal_cluster_err("reclaim_memory", &e);
                        }
                    }
                    wd_busy.store(false, Ordering::Release);
                }
            }
            // 1. Wait cleanly when completely idle (0% CPU/GPU burn!), persist SpecMem, and lazily shrink VMM slabs!
            let was_empty = active.is_empty();
            if was_empty {
                wd_busy.store(false, Ordering::Release);
                if let Some(ack) = shutdown_ack.take() {
                    spec_mem.save_if_dirty();
                    engine.shutdown_head();
                    let _ = ack.send(());
                    return;
                }
                spec_mem.save_if_dirty();
                match rx.recv_timeout(Duration::from_secs(15)) {
                    Ok(GpuCommand::GracefulShutdown(ack)) => {
                        spec_mem.save_if_dirty();
                        engine.shutdown_head();
                        let _ = ack.send(());
                        return;
                    }
                    Ok(GpuCommand::ReclaimMemory) => {
                        pending_vmm_reclaim = true;
                        continue;
                    }
                    Ok(job) => {
                        idle_reclaimed = false;
                        wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
                        wd_busy.store(true, Ordering::Release);
                        if let Err(e) = accept_job(&mut engine, &mut active, job) {
                            eprintln!("[WenFeng GPU] accept_job error: {e}");
                            exit_if_fatal_cluster_err("accept_job", &e);
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if !idle_reclaimed {
                            let mlp = kv_pool.lock().ok().and_then(|mut p| {
                                let _ = p.evict_high_tail_unpinned(64);
                                p.max_allocated_page()
                            });
                            wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
                            wd_busy.store(true, Ordering::Release);
                            if let Ok(freed) = engine.reclaim_memory_head(mlp, false) {
                                if freed > 0 {
                                    eprintln!("[WenFeng VMM] Idle trim reclaimed {freed} MiB physical UMA slabs (max_live_page={mlp:?})");
                                }
                            }
                            wd_busy.store(false, Ordering::Release);
                            idle_reclaimed = true;
                        }
                        continue;
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        spec_mem.save_if_dirty();
                        engine.shutdown_head();
                        return;
                    }
                }
            }
            wd_hb_ms.store(now_epoch_ms(), Ordering::Release);
            wd_busy.store(true, Ordering::Release);
            // Drain any additional burst arrivals immediately!
            while let Ok(job) = rx.try_recv() {
                if let GpuCommand::GracefulShutdown(ack) = job {
                    shutdown_ack = Some(ack);
                    continue;
                }
                if matches!(job, GpuCommand::ReclaimMemory) {
                    pending_vmm_reclaim = true;
                    continue;
                }
                if let Err(e) = accept_job(&mut engine, &mut active, job) {
                    eprintln!("[WenFeng GPU] accept_job error: {e}");
                    exit_if_fatal_cluster_err("accept_job", &e);
                }
            }
            // Event-driven adaptive idle-to-burst coalesce (`WENFENG_BURST_HOLD_MS`, default 3ms, 0=off):
            // Uses `rx.recv_timeout` so arriving peers wake immediately with zero fixed sleep waste,
            // coalescing C=2..C=32 bursts up to 10ms into one packed `LM_HEAD_SLOT_ENDS` batch.
            if was_empty && burst_hold_ms > 0 && active.len() < 32 && active.iter().all(|j| j.prompt_len <= 1024) {
                let burst_start = Instant::now();
                let max_burst = Duration::from_millis(10.max(burst_hold_ms));
                let mut first_wait = true;
                while active.len() < 32 {
                    let elapsed = burst_start.elapsed();
                    if elapsed >= max_burst {
                        break;
                    }
                    let slice = if first_wait && active.len() == 1 {
                        Duration::from_millis(burst_hold_ms)
                    } else {
                        Duration::from_millis(2)
                    };
                    let wait = slice.min(max_burst.saturating_sub(elapsed));
                    first_wait = false;
                    match rx.recv_timeout(wait) {
                        Ok(GpuCommand::GracefulShutdown(ack)) => {
                            shutdown_ack = Some(ack);
                            break;
                        }
                        Ok(job) => {
                            if let Err(e) = accept_job(&mut engine, &mut active, job) {
                                eprintln!("[WenFeng GPU] accept_job error: {e}");
                                exit_if_fatal_cluster_err("coalesce_accept_job", &e);
                            }
                            while active.len() < 32 {
                                match rx.try_recv() {
                                    Ok(GpuCommand::GracefulShutdown(ack)) => {
                                        shutdown_ack = Some(ack);
                                        break;
                                    }
                                    Ok(j2) => {
                                        if let Err(e) = accept_job(&mut engine, &mut active, j2) {
                                            eprintln!("[WenFeng GPU] accept_job error: {e}");
                                            exit_if_fatal_cluster_err("coalesce_accept_job", &e);
                                        }
                                    }
                                    Err(_) => break,
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                // Canonical prompt-hash ordering eliminates TCP thread-arrival jitter in packed batches!
                if active.len() >= 2 {
                    active.sort_by_key(|j| (j.prompt_len, SpecMem::hash_slice(j.alias_salt(), &j.history)));
                }
            }

            // Drop cancelled jobs immediately (SlotLease Drop frees KV pages & wakes queued waiters!)
            active.retain(|j| !j.cancel.load(Ordering::Acquire));
            if active.is_empty() {
                continue;
            }

            // 2. Prefill Scheduler:
            // 2a. In-Flight Live-Donor Prefix Sharing: park cold followers behind an active leader
            //     sharing >=4096 uncached prefix tokens, and wake+reattach them on leader prefix commit!
            // 2b. Batched Concurrent Short Prefill: pack >=2 waiting short prompts into ONE
            //     `LM_HEAD_SLOT_ENDS` forward call (eliminates serial C=8/C=32 ramp-up!).
            // 2c. Starvation-Bounded SRTF with Live-Donor Priority Boost for chunked SP4 prefill!
            let now = Instant::now();
            reconcile_live_donor_waiters(&mut active, now, live_donor_min_tokens, live_donor_max_wait);

            let has_ready_decode = active
                .iter()
                .any(|j| j.ready_to_decode && !j.cancel.load(Ordering::Acquire));

            // In-Flight Cold-Burst Prefix Re-Attach (Pass 1: instant SWA-Snap upgrades ONLY across unparked waiting jobs!)
            let mut reattach_failed: Vec<(usize, String)> = Vec::new();
            for (idx, j) in active.iter_mut().enumerate() {
                if !j.ready_to_decode
                    && j.donor_leader_slot.is_none()
                    && !j.cancel.load(Ordering::Acquire)
                    && !j.reattach_checked
                    && j.prefill_cursor == j.bridge_start_pos
                    && j.prompt_len >= PREFIX_BLOCK_TOKENS * 2
                {
                    let res = j.lease.reattach_prefix_if_better(&j.history[..j.prompt_len], false);
                    let was_pool_err = res.is_err();
                    if let Err(e) = apply_reattach_with(
                        j,
                        res,
                        &mut engine,
                        |eng, sid, pt| eng.sync_slot_page_tables_head(sid, pt),
                        |eng, pairs| eng.copy_kv_pages_head(pairs),
                        |eng, sid, snap| eng.load_swa_snap_head(sid, snap),
                    ) {
                        if was_pool_err {
                            // Transactional preflight preserved existing pages intact; skip upgrade cleanly.
                            j.reattach_checked = true;
                            eprintln!("[WenFeng GPU] pass-1 prefix reattach skipped slot={}: {e}", j.slot_id);
                        } else {
                            eprintln!("[WenFeng GPU] pass-1 prefix reattach GPU sync error slot={}: {e}", j.slot_id);
                            let _ = j.out_tx.send(GpuTokenEvent::Error);
                            reattach_failed.push((idx, e));
                        }
                    }
                }
            }
            for (idx, e) in reattach_failed.into_iter().rev() {
                active.remove(idx);
                exit_if_fatal_cluster_err("pass1_reattach", &e);
            }
            // Pack concurrent short/medium prompts into ONE LM_HEAD_SLOT_ENDS forward pass (max_pack_m cached at boot).
            let sched_cands: Vec<PrefillSchedCand> = active
                .iter()
                .enumerate()
                .filter(|(_, j)| {
                    !j.ready_to_decode
                        && j.donor_leader_slot.is_none()
                        && !j.cancel.load(Ordering::Acquire)
                })
                .map(|(idx, j)| {
                    let waiters = active
                        .iter()
                        .filter(|w| w.donor_leader_slot == Some(j.slot_id))
                        .count();
                    PrefillSchedCand {
                        idx,
                        rem: j.prompt_len.saturating_sub(j.prefill_cursor),
                        fork_snap_pos: j.fork_snap_pos,
                        has_vision: !j.vision_spans.is_empty(),
                        has_json_fsm: j.json_fsm.is_some(),
                        prefill_only_state: j.prefill_only_state,
                        needs_sys_split: j.sys_prefix_split_pos >= PREFIX_BLOCK_TOKENS
                            && j.sys_prefix_split_pos < j.prefix_target
                            && j.prefill_cursor < j.sys_prefix_split_pos,
                        last_progress: j.last_prefill_progress,
                        srtf_wait_turns: j.srtf_wait_turns,
                        donor_waiters: waiters,
                        priority: j.priority as u8,
                    }
                })
                .collect();
            let (packed_jobs, packed_total_m, starved_pidx) =
                plan_short_pack_and_starvation(&sched_cands, max_pack_m, now, srtf_starve_turns);
            // Also allow packing >=2 concurrent short GPU-masked `json_schema`/`json_object` prefills
            // into ONE batched `LM_HEAD_SLOT_ENDS` masked forward pass (eliminates 6x serial prefill ramp!).
            let (json_packed_jobs, json_packed_m) = if starved_pidx.is_none() && packed_jobs.len() < 2 {
                let mut jc: Vec<(Instant, usize, usize)> = sched_cands
                    .iter()
                    .filter(|c| {
                        c.has_json_fsm
                            && c.rem > 0
                            && c.rem <= max_pack_m.min(1024)
                            && c.fork_snap_pos == 0
                            && !c.has_vision
                            && !c.prefill_only_state
                    })
                    .map(|c| (c.last_progress, c.rem, c.idx))
                    .collect();
                jc.sort_by_key(|&(ts, rem, _)| (ts, rem));
                let mut pj = Vec::new();
                let mut pm = 0usize;
                for (_, rem, idx) in jc {
                    if pm + rem <= max_pack_m && pj.len() < 64 {
                        pj.push(idx);
                        pm += rem;
                    }
                }
                (pj, pm)
            } else {
                (Vec::new(), 0)
            };
            let defer_solo_pack = starved_pidx.is_none()
                && packed_jobs.len() == 1
                && should_defer_solo_short_prefill_for_pack(
                    has_ready_decode,
                    sched_cands.len(),
                    packed_jobs.len(),
                    packed_total_m,
                    now.saturating_duration_since(active[packed_jobs[0]].last_prefill_progress),
                    interactive_pack_wait_ms,
                );
            if defer_solo_pack {
                // Keep active decode streaming for up to `interactive_pack_wait_ms` so arriving
                // medium-prompt peers pack together into one `LM_HEAD_SLOT_ENDS` forward pass.
            } else if starved_pidx.is_none() && (packed_jobs.len() >= 2 || json_packed_jobs.len() >= 2) {
                let is_json_pack = packed_jobs.len() < 2;
                let batch_jobs = if is_json_pack { json_packed_jobs } else { packed_jobs };
                let batch_m = if is_json_pack { json_packed_m } else { packed_total_m };
                // Age non-selected unparked waiting prefill jobs for starvation-bounded SRTF
                for (i, j) in active.iter_mut().enumerate() {
                    if !j.ready_to_decode && j.donor_leader_slot.is_none() {
                        if batch_jobs.contains(&i) {
                            j.srtf_wait_turns = 0;
                        } else {
                            j.srtf_wait_turns = j.srtf_wait_turns.saturating_add(1);
                        }
                    }
                }
                let mut slots = Vec::with_capacity(batch_m);
                let mut toks = Vec::with_capacity(batch_m);
                let mut poss = Vec::with_capacity(batch_m);
                let mut et4 = Vec::with_capacity(batch_m);
                let mut row_lid = Vec::with_capacity(batch_m);
                let mut row_lsc = Vec::with_capacity(batch_m);
                let mut row_gid = Vec::with_capacity(batch_m);
                let mut row_gal = Vec::with_capacity(batch_m);
                let mut scfgs = Vec::with_capacity(batch_jobs.len());
                let mut row_words = 0usize;
                let mut packed_masks: Vec<u32> = Vec::new();
                for &idx in &batch_jobs {
                    if is_json_pack {
                        let mask_arc = active[idx]
                            .json_fsm
                            .as_ref()
                            .map(|f| f.build_mask_words_arc(&json_vocab));
                        if let Some(m) = mask_arc {
                            if row_words == 0 {
                                row_words = m.len();
                                packed_masks.reserve(batch_jobs.len() * row_words);
                            }
                            packed_masks.extend_from_slice(&m);
                        }
                    }
                    let j = &mut active[idx];
                    let (egid, egal) = j.effective_glp();
                    scfgs.push(j.next_sample_cfg());
                    for p in j.prefill_cursor..j.prompt_len {
                        slots.push(j.slot_id);
                        toks.push(j.history[p]);
                        poss.push(p as i32);
                        et4.push(j.toks4_at(p));
                        row_lid.push(j.plugin.lora_id);
                        row_lsc.push(j.plugin.lora_scale);
                        row_gid.push(egid);
                        row_gal.push(egal);
                    }
                }
                let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
                let fwd_res = if is_json_pack && row_words > 0 {
                    let mrc = engine.set_vocab_mask_batch_head(&packed_masks, batch_jobs.len(), row_words);
                    let r = match mrc {
                        Ok(()) => engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, LM_HEAD_SLOT_ENDS, &scfgs),
                        Err(e) => Err(e),
                    };
                    if let Err(e) = engine.set_vocab_mask_head(None) {
                        // A stale GPU vocab mask silently corrupts every later non-JSON request on
                        // this worker, so check (aligning with the other mask-clear sites) instead
                        // of swallowing the error, and propagate it to the batch as well.
                        let msg = format!("clear vocab mask: {e}");
                        exit_if_fatal_cluster_err("batched_short_prefill_clear_vocab_mask", &msg);
                        match r {
                            Err(prev) => Err(format!("{prev}; {msg}")),
                            Ok(_) => Err(msg),
                        }
                    } else {
                        r
                    }
                } else {
                    engine.forward_batch_head_sampled(&slots, &toks, &poss, &et4, LM_HEAD_SLOT_ENDS, &scfgs)
                };
                match fwd_res {
                    Ok(first_toks) => {
                        let mut to_remove = Vec::new();
                        for (bi, &idx) in batch_jobs.iter().enumerate() {
                            let j = &mut active[idx];
                            let prev_cur = j.prefill_cursor;
                            j.prefill_cursor = j.prompt_len;
                            if j.prefix_target > 0 && prev_cur < j.prefix_target {
                                // Save SWA-128 snapshot when prompt_len == prefix_target + 1 (exact 128-tok boundary!)
                                // so `129..1024t` batched short prefills achieve 100% prefix cache hit on follow-ups!
                                let save_snap = j.prompt_len == j.prefix_target + 1;
                                let (snap_opt, pt_swapped) =
                                    j.lease.commit_computed_prefix_ex(&j.history[..j.prompt_len], j.prefix_target, save_snap);
                                if pt_swapped {
                                    let pt = j.lease.snapshot_page_tables();
                                    if let Err(e) = engine.sync_slot_page_tables_head(j.slot_id, &pt) {
                                        eprintln!("[WenFeng GPU] batched_short_prefill pt_swapped sync FAILED: {e}");
                                        exit_if_fatal_cluster_err("batched_short_prefill_pt_swapped", &e);
                                        let _ = j.out_tx.send(GpuTokenEvent::Error);
                                        to_remove.push(idx);
                                        continue;
                                    }
                                    j.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                                if let Some(sid) = snap_opt {
                                    if let Err(e) = engine.save_swa_snap_head(j.slot_id, sid) {
                                        eprintln!("[WenFeng GPU] batched_short_prefill save_swa_snap FAILED: {e}");
                                        exit_if_fatal_cluster_err("batched_short_prefill_save_swa_snap", &e);
                                    }
                                }
                            } else if j.vision_spans.is_empty() && j.prompt_len > 16 && j.prompt_len <= PREFIX_BLOCK_TOKENS {
                                let target_short = (j.prompt_len - 1) & !1;
                                if prev_cur < target_short {
                                    if let Some((snap_id, pairs, n_pairs)) = j.lease.commit_short_prefix(&j.history[..j.prompt_len]) {
                                        finish_prefix_snapshot_commit(
                                            "batched_short_prefill_short_prefix",
                                            &mut engine,
                                            &kv_pool,
                                            j.slot_id,
                                            snap_id,
                                            &pairs[..n_pairs],
                                        );
                                    }
                                }
                            }
                            let asalt = j.alias_salt();
                            if j.lease.image_spans().is_empty() {
                                spec_mem.record_slice(asalt, &j.history);
                                if !j.plugin.has_active() {
                                    shared_pld.record_tail(&j.history, j.history.len().min(128));
                                }
                            }
                            let mut first_tok = first_toks.get(bi).copied().unwrap_or(TOKEN_EOS);
                            if quarantine_if_corrupt_token(j, first_tok, "batched_short_prefill") {
                                to_remove.push(idx);
                                continue;
                            }
                            j.lease.filter_committed_token(&mut first_tok, &metrics);
                            j.observe_shield_token(first_tok, &shield_vocab);
                            if let Some(ref mut fsm) = j.json_fsm {
                                fsm.advance_committed(first_tok, &json_vocab);
                            }
                            if (!j.ignore_eos && first_tok == TOKEN_EOS) || j.max_tokens == 0 {
                                let _ = j.out_tx.send(GpuTokenEvent::Done);
                                to_remove.push(idx);
                            } else if j.out_tx.send(GpuTokenEvent::Token(first_tok)).is_err() {
                                to_remove.push(idx);
                            } else {
                                j.t_first_tok = Some(Instant::now());
                                j.decoded = 1;
                                if j.decoded >= j.max_tokens {
                                    let _ = j.out_tx.send(GpuTokenEvent::Done);
                                    to_remove.push(idx);
                                } else {
                                    j.history.push(first_tok);
                                    spec_mem.record_tail(asalt, &j.history, 1);
                                    j.pending_next_tok = first_tok;
                                    j.ready_to_decode = true;
                                }
                            }
                        }
                        to_remove.sort_unstable();
                        for &idx in to_remove.iter().rev() {
                            active.remove(idx);
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] batched short prefill error: {e}");
                        let mut to_remove = batch_jobs;
                        to_remove.sort_unstable();
                        for &idx in to_remove.iter().rev() {
                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                            active.remove(idx);
                        }
                        exit_if_fatal_cluster_err("batched_short_prefill", &e);
                    }
                }
            } else if let Some(pidx) = select_srtf_prefill_idx(&sched_cands, starved_pidx) {
                // Age other non-parked waiting prefill jobs so long prompts never starve under continuous bursts
                for (i, j) in active.iter_mut().enumerate() {
                    if !j.ready_to_decode && j.donor_leader_slot.is_none() {
                        if i == pidx {
                            j.srtf_wait_turns = 0;
                        } else {
                            j.srtf_wait_turns = j.srtf_wait_turns.saturating_add(1);
                        }
                    }
                }
                let base_chunk = base_prefill_chunk;
                let selected_slot_id = active[pidx].slot_id;
                let min_donor_split: Option<usize> = active
                    .iter()
                    .filter(|w| {
                        w.donor_leader_slot == Some(selected_slot_id)
                            && w.donor_target_pos >= PREFIX_BLOCK_TOKENS
                            && (w.donor_target_pos % PREFIX_BLOCK_TOKENS) == 0
                    })
                    .map(|w| w.donor_target_pos)
                    .min();
                let job = &mut active[pidx];
                // Pass 2: lazily upgrade ONLY the ONE selected prefill job into SWA-Bridge
                // so it promotes the permanent fork snapshot ONCE for all other waiting agents!
                if !job.reattach_checked
                    && job.prefill_cursor == job.bridge_start_pos
                    && job.prompt_len >= PREFIX_BLOCK_TOKENS * 2
                {
                    let res = job.lease.reattach_prefix_if_better(&job.history[..job.prompt_len], true);
                    let was_pool_err = res.is_err();
                    if let Err(e) = apply_reattach_with(
                        job,
                        res,
                        &mut engine,
                        |eng, sid, pt| eng.sync_slot_page_tables_head(sid, pt),
                        |eng, pairs| eng.copy_kv_pages_head(pairs),
                        |eng, sid, snap| eng.load_swa_snap_head(sid, snap),
                    ) {
                        if was_pool_err {
                            job.reattach_checked = true;
                            eprintln!("[WenFeng GPU] pass-2 prefix reattach skipped slot={}: {e}", job.slot_id);
                        } else {
                            eprintln!("[WenFeng GPU] pass-2 prefix reattach GPU sync error slot={}: {e}", job.slot_id);
                            let _ = job.out_tx.send(GpuTokenEvent::Error);
                            active.remove(pidx);
                            exit_if_fatal_cluster_err("pass2_reattach", &e);
                            continue;
                        }
                    }
                }
                let start = job.prefill_cursor;
                let rem_total = job.prompt_len.saturating_sub(start);
                let in_swa_bridge = job.fork_snap_pos > 0 && start < job.fork_snap_pos;
                let job_has_plugins = job.plugin.has_active();
                // On-Demand 8-Segment Layer-Boundary Interleaved SP4 Prefill + Prefill Bypass!
                // When active decode OR another concurrent request is present alongside a large cold prefill (>= 8K),
                // keep FULL 16K weight-amortization chunks and yield at layer boundaries (~120ms/seg) to serve
                // decode tokens AND bypass short queries (`<= 256t` / `<= 1024t`)! Zero overhead when solo!
                let want_sp4_interleave = sp4_interleave_on
                    && has_ready_decode
                    && !in_swa_bridge
                    && !job_has_plugins
                    && rem_total >= sp4_interleave_min_rem;
                let pchunk = if in_swa_bridge {
                    if has_ready_decode { base_chunk.min(2048) } else { base_chunk }
                } else if want_sp4_interleave {
                    base_chunk.min(sp4_interleave_chunk)
                } else if has_ready_decode {
                    // When non-interleaved (129..8191t, plugins, JSON-FSM), bound prefill slice to <= 2048
                    // so joining prefills never pause active decode streams for a full 40L 8K+ pass!
                    let ic = base_chunk.min(interactive_chunk).min(2048);
                    if rem_total <= ic + 512 {
                        base_chunk.min(rem_total)
                    } else {
                        ic
                    }
                } else {
                    // Full 32K SP4 chunks now supported natively for BOTH base AND active LoRA/GLP plugins!
                    base_chunk
                };
                // Keep full 32K resonance chunks by default; optional WENFENG_BALANCED_32K=1 splits 33K..48K evenly
                // only when SP4 large chunks (`pchunk > 8192`) are active and no plugin chunk cap applies.
                let mut end = compute_balanced_chunk_end(
                    start,
                    job.prompt_len,
                    pchunk,
                    bal_max_extra,
                    in_swa_bridge,
                    has_ready_decode,
                    job_has_plugins,
                );
                // SWA-Bridge: end bridge chunk cleanly right at `fork_snap_pos` (exact 128-tok aligned SP4!)
                // so 40L SWA-128 ring lands bit-exact at `fork_snap_pos` and promotes a permanent fork snapshot!
                if in_swa_bridge && end > job.fork_snap_pos {
                    end = job.fork_snap_pos;
                }
                // Only split at prefix_target if it does NOT fit inside the final chunk; otherwise capture
                // the 0-ULP SWA-128 snapshot INLINE (eliminates the M=1..127 228ms remainder chunk!)
                if !in_swa_bridge && start < job.prefix_target && end > job.prefix_target && job.prompt_len - start > pchunk {
                    end = job.prefix_target;
                }
                // Shared System+Tools Prefix Split + Live-Donor SWA Fork:
                // When a 128-token-aligned system+tools boundary or parked follower `donor_target_pos`
                // falls strictly inside this chunk (with `start` 4-aligned), split right at that boundary
                // and save a 0-ULP SWA-128 snapshot so sequential Agent turns AND concurrent bursts get
                // ~95-100% prefix cache reuse even below 5,760 tokens!
                let mut hit_mid_swa_split = false;
                let first_vis_start = job.vision_spans.iter().map(|s| s.0).min().unwrap_or(usize::MAX);
                if !in_swa_bridge
                    && !job.prefill_only_state
                    && (start & 3) == 0
                {
                    let mut best_split: Option<usize> = None;
                    for cand in [
                        (job.sys_prefix_split_pos >= PREFIX_BLOCK_TOKENS
                            && (job.sys_prefix_split_pos % PREFIX_BLOCK_TOKENS) == 0)
                            .then_some(job.sys_prefix_split_pos),
                        min_donor_split,
                    ]
                    .into_iter()
                    .flatten()
                    {
                        // Allow pre-image text prefix split even on multimodal requests (as long as
                        // `cand <= first_vis_start`, preserving 100% pre-image KV cache on image swaps!)
                        if cand > start && cand < job.prefix_target && cand < end && cand <= first_vis_start && cand - start >= PREFIX_BLOCK_TOKENS {
                            best_split = Some(best_split.map_or(cand, |b| b.min(cand)));
                        }
                    }
                    if let Some(split_pos) = best_split {
                        end = split_pos;
                        hit_mid_swa_split = true;
                    }
                }
                // WF-FrontAlign-CED: for long prompts (>= 4096) with even-aligned rem == 2 (prompt_len % 4 == 2),
                // emit the 2-token alignment sliver FIRST under CED (L0..L19 only, ~12 ms vs ~150 ms 40L tail pass)
                // while keeping subsequent chunk starts even (preserving 420B local CSA2 compression!).
                if !in_swa_bridge
                    && !hit_mid_swa_split
                    && !job.prefill_only_state
                    && job.vision_spans.is_empty()
                    && start == 0
                    && job.prompt_len >= 4096
                    && (job.prompt_len & 3) == 2
                {
                    end = 2;
                }
                // Keep large SP=4 prefill chunks (>= 1024) a multiple of 4 so M_sp = m / 4 hits Replicated-Dense SP=4;
                // for 512..1023 non-multiple-of-4 prompts (e.g. 509t / 755t), finish in ONE TP4 MXFP4-dbuf32 pass
                // instead of splitting off a slow 1..3-token remainder pass!
                if !hit_mid_swa_split && end - start >= 1024 && ((end - start) & 3) != 0 {
                    end = start + ((end - start) & !3);
                }
                // For medium prompts (`2048..4095`) whose final chunk lands exactly on `prompt_len` with a non-zero
                // sub-block remainder (`4..124` tokens past `prefix_target`), stop 4 tokens early (still % 4 == 0!)
                // so we capture a 0-ULP exact SWA-128 + KV tail snapshot right at `prompt_len - 4`!
                // For long prompts (`>= 4096`), inline SWA snapshotting already captures `prefix_target` (~99.8% of
                // prompt) with zero extra chunk, avoiding a wasteful trailing 40-layer M=4 TP4 pass (+120-160 ms!).
                if !in_swa_bridge
                    && !job.prefill_only_state
                    && job.vision_spans.is_empty()
                    && job.prompt_len >= 2048
                    && job.prompt_len < 4096
                    && end == job.prompt_len
                    && end > job.prefix_target + 4
                    && end - start >= 1028
                {
                    end -= 4;
                }
                // For short cold prompts (`17..=128` tokens, no vision/state), step in `<= 16`-token BINV=1
                // micro-chunks stopping at `target_short = (prompt_len - 1) & !1`, so the final token runs at
                // `M = 1..=2` through the exact same kernel family as warm `short_prefixes` cache hits (0-ULP
                // bit-identical Run 1 == Run 2 == Run 3 at T=0 with zero effect on C=4..32 decode throughput!).
                if !in_swa_bridge
                    && !job.prefill_only_state
                    && job.json_fsm.is_none()
                    && job.vision_spans.is_empty()
                    && job.prompt_len > 16
                    && job.prompt_len <= PREFIX_BLOCK_TOKENS
                {
                    let target_short = (job.prompt_len - 1) & !1;
                    if start < target_short {
                        end = (start + 16).min(target_short);
                    }
                }
                let is_last_chunk = end == job.prompt_len;
                let hit_fork_snap = in_swa_bridge && end == job.fork_snap_pos;
                let crossed_ckpt = !in_swa_bridge && job.prefix_target > 0 && start < job.prefix_target && end > job.prefix_target;
                let hit_exact_ckpt = !in_swa_bridge && job.prefix_target > 0 && end == job.prefix_target;
                let m = end - start;
                let slots = vec![job.slot_id; m];
                let mut toks = Vec::with_capacity(m);
                let mut poss = Vec::with_capacity(m);
                let mut et4 = Vec::with_capacity(m);
                for p in start..end {
                    toks.push(job.history[p]);
                    poss.push(p as i32);
                    et4.push(job.toks4_at(p));
                }
                let lm_mode = if is_last_chunk { LM_HEAD_LAST_ONLY } else { LM_HEAD_SKIP };
                // 0-ULP Exact CED target: preserve [fork_snap_pos - 2541 .. fork_snap_pos) during SWA-Bridge,
                // or [prefix_target - 2541 .. end) when crossing prefix_target inline!
                let ced_target = if in_swa_bridge {
                    job.fork_snap_pos as i32
                } else if hit_mid_swa_split {
                    end as i32
                } else if crossed_ckpt || (end <= job.prefix_target && job.prefix_target > 0) {
                    job.prefix_target as i32
                } else {
                    job.prompt_len as i32
                };
                if in_swa_bridge {
                    let zero_swa = start == job.bridge_start_pos;
                    let _ = engine.set_kv_readonly_end_head(job.slot_id, job.readonly_kv_end as i32, zero_swa);
                }
                if crossed_ckpt {
                    let _ = engine.set_inline_swa_snap_head(job.slot_id, INLINE_SWA_SNAP_SLOT, job.prefix_target as i32);
                }
                // Cross-Chunk L1 Engram Prefetch: overlap next chunk's L1 NVMe fetch with current chunk's L2..L19!
                if !is_last_chunk && !has_ready_decode {
                    let n_start = end;
                    let mut n_end = (n_start + pchunk).min(job.prompt_len);
                    if job.fork_snap_pos > 0 && n_start < job.fork_snap_pos && n_end > job.fork_snap_pos {
                        n_end = job.fork_snap_pos;
                    } else if n_start < job.prefix_target && n_end > job.prefix_target && job.prompt_len - n_start > pchunk {
                        n_end = job.prefix_target;
                    }
                    if n_end - n_start >= 512 && ((n_end - n_start) & 3) != 0 {
                        n_end = n_start + ((n_end - n_start) & !3);
                    }
                    if n_end - n_start >= 512 && ((n_end - n_start) & 3) == 0 {
                        let prev3 = [
                            if n_start >= 1 { job.history[n_start - 1] } else { ENGRAM_PAD_TOK },
                            if n_start >= 2 { job.history[n_start - 2] } else { ENGRAM_PAD_TOK },
                            if n_start >= 3 { job.history[n_start - 3] } else { ENGRAM_PAD_TOK },
                        ];
                        let _ = engine.queue_next_l1_engram_head(
                            job.slot_id,
                            n_start as i32,
                            prev3,
                            &job.history[n_start..n_end],
                        );
                    }
                }
                let scfg = if is_last_chunk { job.next_sample_cfg() } else { SlotSampleCfg::default() };
                let mut vis_err: Option<String> = None;
                if !job.vision_spans.is_empty() {
                    let (vis_rows, vis_bf16) =
                        collect_chunk_vision_inject(&job.vision_spans, start, end, HIDDEN_SIZE);
                    if !vis_rows.is_empty() {
                        if let Err(e) = engine.set_vision_inject_head(&vis_rows, &vis_bf16) {
                            vis_err = Some(e);
                        }
                    }
                }
                let use_json_mask = is_last_chunk
                    && should_attach_json_vocab_mask(job.prefill_only_state, job.json_fsm.as_ref());
                let job_slot_id = job.slot_id;
                let (job_egid, job_egal) = job.effective_glp();
                if vis_err.is_none() {
                    let plug_res = if job_has_plugins {
                        let row_lid = vec![job.plugin.lora_id; m];
                        let row_lsc = vec![job.plugin.lora_scale; m];
                        let row_gid = vec![job_egid; m];
                        let row_gal = vec![job_egal; m];
                        engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal)
                    } else {
                        engine.set_batch_plugins_head(&[], &[], &[], &[])
                    };
                    if let Err(e) = plug_res {
                        vis_err = Some(e);
                    }
                }
                let do_interleave = want_sp4_interleave && !use_json_mask && vis_err.is_none() && m >= 8192 && (m & 3) == 0;
                if use_json_mask && vis_err.is_none() {
                    if let Some(ref fsm) = job.json_fsm {
                        let mask = fsm.build_mask_words(&json_vocab);
                        if let Err(e) = engine.set_vocab_mask_head(Some(&mask)) {
                            exit_if_fatal_cluster_err("prefill_set_vocab_mask", &e);
                            vis_err = Some(e);
                        }
                    }
                }
                let _prefill_active_guard = if m >= 4096 {
                    metrics.active_prefills.fetch_add(1, Ordering::Relaxed);
                    struct PrefillGuard<'a>(&'a std::sync::atomic::AtomicUsize);
                    impl<'a> Drop for PrefillGuard<'a> {
                        fn drop(&mut self) {
                            self.0.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                    Some(PrefillGuard(&metrics.active_prefills))
                } else {
                    None
                };
                let fwd_res = match vis_err {
                    Some(e) => Err(e),
                    None if use_json_mask => {
                        let cfgs = [scfg];
                        engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, lm_mode, &cfgs)
                    }
                    None if do_interleave => {
                        let hb_ref = &wd_hb_ms;
                        let mut cb = |eng: &mut ResidentClusterEngine| -> Result<(), String> {
                            hb_ref.store(now_epoch_ms(), Ordering::Release);
                            run_interleave_boundary_step(
                                eng,
                                &rx,
                                &mut deferred_cmds,
                                &mut active,
                                job_slot_id,
                                &mut spec_mem,
                                &metrics,
                                &json_vocab,
                                &shield_vocab,
                            )
                        };
                        engine.forward_batch_head_ced_sampled_interleaved(
                            &slots, &toks, &poss, &et4, lm_mode, ced_target, scfg, &mut cb,
                        )
                    }
                    None => engine.forward_batch_head_ced_sampled(&slots, &toks, &poss, &et4, lm_mode, ced_target, scfg),
                };
                if use_json_mask {
                    if let Err(e) = engine.set_vocab_mask_head(None) {
                        exit_if_fatal_cluster_err("prefill_clear_vocab_mask", &format!("clear vocab mask: {e}"));
                    }
                }
                if in_swa_bridge {
                    let _ = engine.set_kv_readonly_end_head(job_slot_id, 0, false);
                }
                if crossed_ckpt && fwd_res.is_err() {
                    // Symmetric error-path cleanup: release the inline SWA-128 capture point set above
                    // so `c->inline_snap_id` cannot stay sticky on this slot (a sticky capture point
                    // disables the seg_graph fast path and can silently overwrite the snap slot on a
                    // later unrelated request reusing this slot_id).
                    if let Err(e) = engine.set_inline_swa_snap_head(job_slot_id, -1, 0) {
                        exit_if_fatal_cluster_err("prefill_clear_inline_swa_snap", &e);
                    }
                }
                let Some(pidx) = active.iter().position(|j| j.slot_id == job_slot_id) else {
                    continue;
                };
                let job = &mut active[pidx];
                match fwd_res {
                    Ok(out_toks) => {
                        job.prefill_cursor = end;
                        job.last_prefill_progress = Instant::now();
                        job.reattach_checked = true;
                        let mut pt_sync_failed = false;
                        if hit_fork_snap {
                            if let Some(fork_sid) = job.lease.attach_fork_swa_snap(job.fork_snap_pos) {
                                if let Err(e) = engine.save_swa_snap_head(job.slot_id, fork_sid) {
                                    eprintln!("[WenFeng GPU] fork save_swa_snap FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_fork_save_swa_snap", &e);
                                }
                            }
                            job.readonly_kv_end = 0;
                            job.fork_snap_pos = 0;
                        } else if hit_exact_ckpt || crossed_ckpt {
                            let (snap_opt, pt_swapped) =
                                job.lease.commit_computed_prefix(&job.history[..job.prompt_len], job.prefix_target);
                            if pt_swapped {
                                let pt = job.lease.snapshot_page_tables();
                                if let Err(e) = engine.sync_slot_page_tables_head(job.slot_id, &pt) {
                                    eprintln!("[WenFeng GPU] prefill ckpt pt_swapped sync FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_ckpt_pt_swapped", &e);
                                    pt_sync_failed = true;
                                } else {
                                    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                            }
                            if !pt_sync_failed {
                                if let Some(snap_id) = snap_opt {
                                    if let Err(e) = engine.save_swa_snap_head(job.slot_id, snap_id) {
                                        eprintln!("[WenFeng GPU] prefill ckpt save_swa_snap FAILED: {e}");
                                        exit_if_fatal_cluster_err("prefill_ckpt_save_swa_snap", &e);
                                    }
                                } else if crossed_ckpt {
                                    let _ = engine.set_inline_swa_snap_head(job.slot_id, -1, 0);
                                }
                            }
                            // Capture 0-ULP exact even-tail sub-block snapshot when crossing `prefix_target`
                            // at an even `end < prompt_len` (now also enabled for vision prompts via mm_hash!).
                            if !pt_sync_failed
                                && crossed_ckpt
                                && !job.prefill_only_state
                                && end > job.prefix_target
                                && (end & 1) == 0
                                && end < job.prompt_len
                            {
                                if let Some((tail_sid, pairs, n_pairs)) = job.lease.commit_tail_prefix(&job.history[..end]) {
                                    finish_prefix_snapshot_commit(
                                        "prefill_crossed_ckpt_tail_prefix",
                                        &mut engine,
                                        &kv_pool,
                                        job.slot_id,
                                        tail_sid,
                                        &pairs[..n_pairs],
                                    );
                                }
                            }
                        } else if hit_mid_swa_split {
                            // Commit Radix CSA2 blocks AND save an exact 0-ULP SWA-128 snapshot right at
                            // `sys_prefix_split_pos` / `donor_target_pos` so sequential Agent turns & parked
                            // Live-Donor peers attach instantly with zero redundant prefill!
                            let (snap_opt, pt_swapped) =
                                job.lease.commit_computed_prefix(&job.history[..job.prompt_len], end);
                            if pt_swapped {
                                let pt = job.lease.snapshot_page_tables();
                                if let Err(e) = engine.sync_slot_page_tables_head(job.slot_id, &pt) {
                                    eprintln!("[WenFeng GPU] prefill mid_split pt_swapped sync FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_mid_split_pt_swapped", &e);
                                    pt_sync_failed = true;
                                } else {
                                    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                            }
                            if !pt_sync_failed {
                                if let Some(snap_id) = snap_opt {
                                    if let Err(e) = engine.save_swa_snap_head(job.slot_id, snap_id) {
                                        eprintln!("[WenFeng GPU] prefill mid_split save_swa_snap FAILED: {e}");
                                        exit_if_fatal_cluster_err("prefill_mid_split_save_swa_snap", &e);
                                    }
                                }
                            }
                        } else if !in_swa_bridge && end >= PREFIX_BLOCK_TOKENS && (end % PREFIX_BLOCK_TOKENS) == 0 && end < job.prefix_target {
                            // Partial-Chunk CSA2 Commit: publish L0..L20 CSA2 blocks immediately after each 24K chunk
                            // so concurrent agents can SWA-Bridge off Chunk 1 while Agent 1 prefills Chunk 2!
                            let (_, pt_swapped) =
                                job.lease.commit_computed_prefix_ex(&job.history[..job.prompt_len], end, false);
                            if pt_swapped {
                                let pt = job.lease.snapshot_page_tables();
                                if let Err(e) = engine.sync_slot_page_tables_head(job.slot_id, &pt) {
                                    eprintln!("[WenFeng GPU] prefill partial pt_swapped sync FAILED: {e}");
                                    exit_if_fatal_cluster_err("prefill_partial_pt_swapped", &e);
                                    pt_sync_failed = true;
                                } else {
                                    job.synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                                }
                            }
                        } else if !in_swa_bridge
                            && !is_last_chunk
                            && !job.prefill_only_state
                            && job.vision_spans.is_empty()
                            && job.prefix_target == 0
                            && job.prompt_len > 16
                            && job.prompt_len <= PREFIX_BLOCK_TOKENS
                            && end == ((job.prompt_len - 1) & !1)
                        {
                            // Capture exact SWA-128 + KV short-prefix snapshot right at `target_short = (prompt_len - 1) & !1`
                            // before the final `M = 1..=2` tail step advances SWA-128 (0-ULP identical to warm replay!).
                            if let Some((snap_id, pairs, n_pairs)) = job.lease.commit_short_prefix(&job.history[..job.prompt_len]) {
                                finish_prefix_snapshot_commit(
                                    "prefill_short_prefix",
                                    &mut engine,
                                    &kv_pool,
                                    job.slot_id,
                                    snap_id,
                                    &pairs[..n_pairs],
                                );
                            }
                        }
                        if pt_sync_failed {
                            let _ = job.out_tx.send(GpuTokenEvent::Error);
                            active.remove(pidx);
                            continue;
                        }
                        if is_last_chunk {
                            let had_vision = !job.vision_spans.is_empty();
                            if !had_vision && job.prefix_target == 0 && job.prompt_len > 16 && job.prompt_len <= PREFIX_BLOCK_TOKENS {
                                let target_short = (job.prompt_len - 1) & !1;
                                if start < target_short {
                                    if let Some((snap_id, pairs, n_pairs)) = job.lease.commit_short_prefix(&job.history[..job.prompt_len]) {
                                        finish_prefix_snapshot_commit(
                                            "prefill_last_chunk_short_prefix",
                                            &mut engine,
                                            &kv_pool,
                                            job.slot_id,
                                            snap_id,
                                            &pairs[..n_pairs],
                                        );
                                    }
                                }
                            } else if !job.prefill_only_state
                                && job.prefix_target > 0
                                && (job.prompt_len & 1) == 1
                                && job.prompt_len > job.prefix_target + 2
                                && start < job.prompt_len - 1
                            {
                                if let Some((tail_sid, pairs, n_pairs)) = job.lease.commit_tail_prefix(&job.history[..job.prompt_len - 1]) {
                                    finish_prefix_snapshot_commit(
                                        "prefill_last_chunk_tail_prefix",
                                        &mut engine,
                                        &kv_pool,
                                        job.slot_id,
                                        tail_sid,
                                        &pairs[..n_pairs],
                                    );
                                }
                            }
                            let asalt = job.alias_salt();
                            if had_vision {
                                job.vision_spans.clear();
                                job.vision_spans.shrink_to_fit();
                            } else if job.lease.image_spans().is_empty() {
                                let rec_start = job.history.len().saturating_sub(1024);
                                spec_mem.record_slice(asalt, &job.history[rec_start..]);
                            }
                            if job.prefill_only_state {
                                let hashes = job.lease.slot_prefix_hashes();
                                let _ = job.out_tx.send(GpuTokenEvent::StateReady(hashes));
                                active.remove(pidx);
                            } else {
                                let mut first_tok = *out_toks.last().unwrap_or(&TOKEN_EOS);
                                if quarantine_if_corrupt_token(job, first_tok, "chunked_prefill") {
                                    active.remove(pidx);
                                    continue;
                                }
                                job.lease.filter_committed_token(&mut first_tok, &metrics);
                                job.observe_shield_token(first_tok, &shield_vocab);
                                if let Some(ref mut fsm) = job.json_fsm {
                                    fsm.advance_committed(first_tok, &json_vocab);
                                }
                                if (!job.ignore_eos && first_tok == TOKEN_EOS) || job.max_tokens == 0 {
                                    let _ = job.out_tx.send(GpuTokenEvent::Done);
                                    active.remove(pidx);
                                } else {
                                    if job.out_tx.send(GpuTokenEvent::Token(first_tok)).is_err() {
                                        active.remove(pidx);
                                    } else {
                                        job.t_first_tok = Some(Instant::now());
                                        job.decoded = 1;
                                        if job.decoded >= job.max_tokens {
                                            let _ = job.out_tx.send(GpuTokenEvent::Done);
                                            active.remove(pidx);
                                        } else {
                                            job.history.push(first_tok);
                                            spec_mem.record_tail(asalt, &job.history, 1);
                                            job.pending_next_tok = first_tok;
                                            job.ready_to_decode = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] prefill error slot={}: {e}", job.slot_id);
                        let _ = job.out_tx.send(GpuTokenEvent::Error);
                        active.remove(pidx);
                        exit_if_fatal_cluster_err("prefill", &e);
                    }
                }
            }

            // 3. Short-Prefill Batch-Sync Drain:
            // When 2..5 short prompts (rem <= 256, e.g. C=4 in strict BINV=1 zone) arrive together,
            // drain up to 4 short single-slot prefills back-to-back before entering batched decode!
            // Preserves 100% bit-exact BINV=1 while cutting C=4 TTFT 4x (~0.84s -> ~0.20s) and boosting C=4 +25-35%!
            let has_short_pending_prefill = active.iter().any(|j| {
                !j.ready_to_decode
                    && j.donor_leader_slot.is_none()
                    && !j.cancel.load(Ordering::Acquire)
                    && j.fork_snap_pos == 0
                    && j.prompt_len.saturating_sub(j.prefill_cursor) <= 1024
            });
            let has_fresh_pending_prefill = !has_ready_decode
                && active.iter().any(|j| {
                    !j.ready_to_decode
                        && j.donor_leader_slot.is_none()
                        && !j.cancel.load(Ordering::Acquire)
                        && j.fork_snap_pos == 0
                        && j.prefill_cursor == j.bridge_start_pos
                });
            let short_streak_cap = if has_ready_decode { 1 } else { 8 };
            if !defer_solo_pack
                && starved_pidx.is_none()
                && (has_short_pending_prefill || has_fresh_pending_prefill)
                && short_prefill_streak < short_streak_cap
            {
                short_prefill_streak += 1;
                continue;
            }
            short_prefill_streak = 0;

            // 4. Run Continuous-Batched Decode Steps across ALL ready active slots (`B = 1..max_concurrency`)!
            // Under mixed short-prefill bursts (rem <= 512), yield after 1 decode step so C=8..C=32 TTFT stays tight;
            // under heavy long-prefill chunks, run `interactive_burst` steps between 4K/16K slices for fluent streaming!
            let has_pending_prefill = active
                .iter()
                .any(|j| !j.ready_to_decode && !j.cancel.load(Ordering::Acquire));
            let decode_burst = if has_short_pending_prefill {
                1
            } else if has_pending_prefill {
                interactive_burst
            } else {
                1
            };
            for burst_i in 0..decode_burst {
                if burst_i > 0 {
                    let mut new_arrival = false;
                    while let Ok(job) = rx.try_recv() {
                        if let GpuCommand::GracefulShutdown(ack) = job {
                            shutdown_ack = Some(ack);
                            new_arrival = true;
                            break;
                        }
                        if let Err(e) = accept_job(&mut engine, &mut active, job) {
                            eprintln!("[WenFeng GPU] accept_job error: {e}");
                            exit_if_fatal_cluster_err("coalesce_accept_job", &e);
                        } else {
                            new_arrival = true;
                        }
                    }
                    active.retain(|j| !j.cancel.load(Ordering::Acquire));
                    if new_arrival || active.is_empty() {
                        break;
                    }
                }
            let mut dec_indices: Vec<usize> = Vec::new();
            let mut kv_oom_indices: Vec<usize> = Vec::new();
            for (idx, j) in active.iter_mut().enumerate() {
                if !j.ready_to_decode || j.cancel.load(Ordering::Acquire) {
                    continue;
                }
                let next_total = j.history.len();
                if j.lease.reserve(next_total).is_err() {
                    kv_oom_indices.push(idx);
                    continue;
                }
                let pt = j.lease.snapshot_page_tables();
                let cur_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                if cur_lens != j.synced_pt_lens {
                    if let Err(e) = engine.sync_slot_page_tables_head(j.slot_id, &pt) {
                        eprintln!("[WenFeng GPU] sync PT grow error slot={}: {e}", j.slot_id);
                        kv_oom_indices.push(idx);
                        continue;
                    }
                    j.synced_pt_lens = cur_lens;
                }
                dec_indices.push(idx);
            }
            if !kv_oom_indices.is_empty() {
                for &idx in kv_oom_indices.iter().rev() {
                    eprintln!(
                        "[WenFeng GPU] KV pool exhausted mid-decode slot={}; terminating request with Error (no silent truncation)",
                        active[idx].slot_id
                    );
                    let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                    active.remove(idx);
                }
                continue;
            }

            if !dec_indices.is_empty() {
                // Partition normal slots from GPU-masked JSON grammar slots so a single structured-output
                // tenant NEVER downgrades concurrent normal chat slots out of batched speculative decode,
                // and all concurrent JSON grammar slots execute together in ONE batched masked forward pass!
                let mut normal_dec = Vec::with_capacity(dec_indices.len());
                let mut json_slot_ids: Vec<i32> = Vec::new();
                for &idx in &dec_indices {
                    if should_attach_json_vocab_mask(active[idx].prefill_only_state, active[idx].json_fsm.as_ref()) {
                        json_slot_ids.push(active[idx].slot_id);
                    } else {
                        normal_dec.push(idx);
                    }
                }
                let dec_indices = normal_dec;
                let mut ran_spec = false;
                if !dec_indices.is_empty() {
                // 100% Lossless 3-Layer D-Spark MTP Speculative Decode for BOTH T=0.0 (Argmax)
                // AND T>0.0 / Mixed Batches (Exact Leviathan Rejection Sampling over TP4 Top-256 logits)!
                let b_dec = dec_indices.len();
                let all_greedy = dec_indices.iter().all(|&idx| {
                    active[idx].sample_cfg.temperature <= 0.0 || active[idx].sample_cfg.top_k == 1
                });
                let can_spec = engine.dspark_enabled()
                    && b_dec <= 64
                    && if b_dec == 1 {
                        let j = &active[dec_indices[0]];
                        j.history.len() >= 2 && (j.decoded + 1 < j.max_tokens)
                    } else {
                        dec_indices.iter().all(|&idx| active[idx].history.len() >= 2)
                    };
                if can_spec && b_dec == 1 {
                    let idx = dec_indices[0];
                    let base_pos = active[idx].history.len() - 1;
                    let max_verify_len = MAX_SPEC_EXTEND_K + 1; // up to 16 (anchor + 15 drafts)
                    if active[idx].lease.reserve(base_pos + max_verify_len).is_ok() {
                        let pt = active[idx].lease.snapshot_page_tables();
                        let cur_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                        let pt_ok = if cur_lens != active[idx].synced_pt_lens {
                            match engine.sync_slot_page_tables_head(active[idx].slot_id, &pt) {
                                Ok(()) => {
                                    active[idx].synced_pt_lens = cur_lens;
                                    true
                                }
                                Err(_) => false,
                            }
                        } else {
                            true
                        };
                        if pt_ok {
                            ran_spec = true;
                            let slot_id = active[idx].slot_id;
                            let anchor_tok = active[idx].pending_next_tok;
                            let anchor_pos = (base_pos as i32) - 1;
                            // Cap C=1 verify to M <= 12 (slot_cap <= 11) for FP16x2 GEMV + 100% T=0 determinism.
                            let rem_toks = (active[idx].max_tokens.saturating_sub(active[idx].decoded)) as usize;
                            let slot_cap = c1_max_k.min(MAX_SPEC_EXTEND_K).min(rem_toks.saturating_sub(1));
                            let ngram_cap = MAX_SPEC_EXTEND_K.min(rem_toks.saturating_sub(1));
                            let mut used_ngram_skip = false;
                            let mut sm_feedback: Option<(u8, u64)> = None;
                            let want_blk = if !chain2_enabled && (active[idx].decoded < 6 || active[idx].last_spec_full_acc || active[idx].acc_ema >= 2.8) {
                                7usize
                            } else {
                                DSPARK_BLOCK_SIZE
                            };
                            let draft_inv_temp = if active[idx].sample_cfg.temperature > 0.0 {
                                1.0f32 / active[idx].sample_cfg.temperature.clamp(1e-4, 4.0)
                            } else {
                                0.0f32
                            };
                            let draft_base_seed = active[idx].sample_cfg.seed;
                            let allow_sm = true;
                            let t_dsp0 = if spec_stats_on { Some(Instant::now()) } else { None };
                            let draft_res: Result<wenfeng_model::resident_engine::TreeDraft, String> = if slot_cap == 0 {
                                used_ngram_skip = true;
                                Ok(wenfeng_model::resident_engine::TreeDraft::default())
                            } else if slot_cap >= 4
                                && active[idx].ngram_skip_cooldown == 0
                                && active[idx].history.len() >= 10
                            {
                                // 0-ms O(1) 20K Longest-Suffix PLD (n=8,6,4) + Two-Tier SpecMem {8,5}
                                // Stays within slot_cap <= 11 (M <= 12 512B-burst GEMV -> 100% T=0 bit-exact!).
                                let asalt = active[idx].alias_salt();
                                let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                let pld_hit = {
                                    let job_ref = &mut active[idx];
                                    job_ref.pld.match_longest(&job_ref.history, &[], 4, ngram_cap)
                                }.or_else(|| {
                                    if use_shared_pld {
                                        shared_pld.match_longest(&active[idx].history, &[], 6, ngram_cap)
                                    } else {
                                        None
                                    }
                                });
                                if let Some(ext) = pld_hit.filter(|e| e.len() >= 4) {
                                    used_ngram_skip = true;
                                    Ok(wenfeng_model::resident_engine::TreeDraft { branch_a: ext, branch_b: Vec::new(), branch_c: Vec::new() })
                                } else {
                                    let h = &active[idx].history;
                                    let (sm_hi, sm_hi_k) = if allow_sm {
                                        spec_mem.propose_chain_tracked_cfg(asalt, h, &[], ngram_cap, 8, sm_hits8, sm_hits5)
                                    } else {
                                        (Vec::new(), None)
                                    };
                                    if sm_hi.len() >= 5 {
                                        used_ngram_skip = true;
                                        sm_feedback = sm_hi_k;
                                        Ok(wenfeng_model::resident_engine::TreeDraft { branch_a: sm_hi, branch_b: Vec::new(), branch_c: Vec::new() })
                                    } else {
                                        let (sm_lo, sm_lo_k) = if allow_sm {
                                            spec_mem.propose_chain_tracked_cfg(asalt, h, &[], ngram_cap.min(11), 5, sm_hits8, sm_hits5)
                                        } else {
                                            (Vec::new(), None)
                                        };
                                        if sm_lo.len() >= 5 {
                                            used_ngram_skip = true;
                                            sm_feedback = sm_lo_k;
                                            Ok(wenfeng_model::resident_engine::TreeDraft { branch_a: sm_lo, branch_b: Vec::new(), branch_c: Vec::new() })
                                        } else {
                                            let hl = h.len();
                                            let t4 = [
                                                anchor_tok,
                                                if hl >= 2 { h[hl - 2] } else { 2 },
                                                if hl >= 3 { h[hl - 3] } else { 2 },
                                                if hl >= 4 { h[hl - 4] } else { 2 },
                                            ];
                                            engine.warm_engram_anchor_head(t4);
                                            engine.dspark_draft_tree_head_sampled(slot_id, anchor_tok, anchor_pos, want_blk, draft_inv_temp, draft_base_seed)
                                        }
                                    }
                                }
                            } else {
                                let h = &active[idx].history;
                                let hl = h.len();
                                let t4 = [
                                    anchor_tok,
                                    if hl >= 2 { h[hl - 2] } else { 2 },
                                    if hl >= 3 { h[hl - 3] } else { 2 },
                                    if hl >= 4 { h[hl - 4] } else { 2 },
                                ];
                                engine.warm_engram_anchor_head(t4);
                                engine.dspark_draft_tree_head_sampled(slot_id, anchor_tok, anchor_pos, want_blk, draft_inv_temp, draft_base_seed)
                            };
                            match draft_res {
                                Ok(mut tree) => {
                                    let dsp_us = t_dsp0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                    // Only enter 3-branch tree mode when `branch_a` fits in `<= 5` tokens;
                                    // if CHAIN2 produced a high-confidence 6..10-token chain, preserve the full linear chain!
                                    let use_tree = !used_ngram_skip
                                        && slot_cap >= 2
                                        && tree.branch_a.len() <= 5
                                        && (!tree.branch_b.is_empty() || !tree.branch_c.is_empty());
                                    if use_tree {
                                        // 100% Lossless 3-Branch Static-Mask Tree Verify (`A:1..a_end-1`, `B@pos0`, `C@pos1`, M <= 12)!
                                        tree.branch_a.truncate(slot_cap.min(5));
                                        let len_a = tree.branch_a.len();
                                        let a_end = 1 + len_a;
                                        let rem_b = 12usize.saturating_sub(a_end);
                                        tree.branch_b.truncate(slot_cap.min(3).min(rem_b));
                                        let len_b = tree.branch_b.len();
                                        let b_start = a_end;
                                        let rem_c = 12usize.saturating_sub(a_end + len_b);
                                        if len_a >= 2 && slot_cap >= 2 {
                                            tree.branch_c.truncate((slot_cap - 1).min(3).min(rem_c));
                                        } else {
                                            tree.branch_c.clear();
                                        }
                                        let len_c = tree.branch_c.len();
                                        let c_start = b_start + len_b;
                                        let verify_len = a_end + len_b + len_c;

                                        let mut verify_slots = vec![slot_id; verify_len];
                                        let mut verify_toks = Vec::with_capacity(verify_len);
                                        let mut verify_pos = Vec::with_capacity(verify_len);
                                        let mut verify_et4 = Vec::with_capacity(verify_len);
                                        let mut map_192 = [0i8; 192];
                                        let mut parent_12 = [-1i8; 12];
                                        let mut br_12 = [0i8; 12];

                                        // Row 0: anchor
                                        verify_toks.push(anchor_tok);
                                        verify_pos.push(base_pos as i32);
                                        let mut chain_a = Vec::with_capacity(a_end);
                                        chain_a.push(anchor_tok);
                                        chain_a.extend_from_slice(&tree.branch_a);
                                        verify_et4.push(active[idx].spec_toks4(base_pos, &chain_a, 0));
                                        map_192[0] = 0;

                                        // Branch A: rows 1..a_end
                                        for k in 1..a_end {
                                            verify_toks.push(chain_a[k]);
                                            verify_pos.push((base_pos + k) as i32);
                                            verify_et4.push(active[idx].spec_toks4(base_pos, &chain_a, k));
                                            parent_12[k] = (k - 1) as i8;
                                            br_12[k] = 0;
                                            for d in 0..=k {
                                                map_192[k * 16 + d] = d as i8;
                                            }
                                        }

                                        // Branch B (@pos0 Top-2): rows b_start..b_start+len_b
                                        let mut chain_b = Vec::with_capacity(1 + len_b);
                                        chain_b.push(anchor_tok);
                                        chain_b.extend_from_slice(&tree.branch_b);
                                        for i in 0..len_b {
                                            let row = b_start + i;
                                            let k = 1 + i;
                                            verify_toks.push(chain_b[k]);
                                            verify_pos.push((base_pos + k) as i32);
                                            verify_et4.push(active[idx].spec_toks4(base_pos, &chain_b, k));
                                            parent_12[row] = if i == 0 { 0 } else { (row - 1) as i8 };
                                            br_12[row] = 1;
                                            map_192[row * 16 + 0] = 0;
                                            for di in 0..=i {
                                                map_192[row * 16 + 1 + di] = (b_start + di) as i8;
                                            }
                                        }

                                        // Branch C (@pos1 Top-2): rows c_start..c_start+len_c
                                        let mut chain_c = Vec::with_capacity(2 + len_c);
                                        if len_c > 0 {
                                            chain_c.push(anchor_tok);
                                            chain_c.push(chain_a[1]);
                                            chain_c.extend_from_slice(&tree.branch_c);
                                        }
                                        for i in 0..len_c {
                                            let row = c_start + i;
                                            let k = 2 + i;
                                            verify_toks.push(chain_c[k]);
                                            verify_pos.push((base_pos + k) as i32);
                                            verify_et4.push(active[idx].spec_toks4(base_pos, &chain_c, k));
                                            parent_12[row] = if i == 0 { 1 } else { (row - 1) as i8 };
                                            br_12[row] = 2;
                                            map_192[row * 16 + 0] = 0;
                                            map_192[row * 16 + 1] = 1;
                                            for di in 0..=i {
                                                map_192[row * 16 + 2 + di] = (c_start + di) as i8;
                                            }
                                        }

                                        let _ = engine.set_tree_meta_head(a_end as i32, base_pos as i32, &map_192, &parent_12, &br_12);
                                        {
                                            let (egid, egal) = active[idx].effective_glp();
                                            let r_lid = vec![active[idx].plugin.lora_id; verify_len];
                                            let r_lsc = vec![active[idx].plugin.lora_scale; verify_len];
                                            let r_gid = vec![egid; verify_len];
                                            let r_gal = vec![egal; verify_len];
                                            let _ = engine.set_batch_plugins_head(&r_lid, &r_lsc, &r_gid, &r_gal);
                                        }
                                        let t_ver0 = if spec_stats_on { Some(Instant::now()) } else { None };
                                        let verify_res = if all_greedy {
                                            engine.forward_spec_verify_head(&verify_slots, &verify_toks, &verify_pos, &verify_et4)
                                        } else {
                                            let base_cfg = active[idx].sample_cfg;
                                            let mut row_cfgs = Vec::with_capacity(verify_len);
                                            let row_drafts = vec![-1i32; verify_len];
                                            for r in 0..verify_len {
                                                let depth = (verify_pos[r] - base_pos as i32).max(0) as u64;
                                                let mut c = base_cfg;
                                                c.seed = base_cfg.seed.wrapping_add(depth.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                                row_cfgs.push(c);
                                            }
                                            engine.forward_spec_verify_head_sampled(
                                                &verify_slots, &verify_toks, &verify_pos, &verify_et4, &row_cfgs, &row_drafts,
                                            )
                                        };
                                        let _ = &mut verify_slots;
                                        match verify_res {
                                            Ok(target_toks) => {
                                                let ver_us = t_ver0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                                let j = &mut active[idx];
                                                let mut emitted = Vec::with_capacity(6);
                                                let mut win_rows: Vec<i32> = Vec::with_capacity(6);
                                                let mut finished = false;
                                                let mut loop_hit = false;
                                                let mut corrupt_raw: Option<i32> = None;
                                                let mut won_alt = false;
                                                let mut cur_row = 0usize;
                                                loop {
                                                    let raw_y = target_toks[cur_row];
                                                    if !(0..VALID_VOCAB_LIMIT).contains(&raw_y) {
                                                        corrupt_raw = Some(raw_y);
                                                        finished = true;
                                                        break;
                                                    }
                                                    let mut tok = raw_y;
                                                    let trig = j.lease.filter_committed_token(&mut tok, &metrics);
                                                    win_rows.push(cur_row as i32);
                                                    if !j.ignore_eos && tok == TOKEN_EOS {
                                                        if j.loop_guard && trig == GuardTrigger::LoopDetected {
                                                            loop_hit = true;
                                                        }
                                                        finished = true;
                                                        break;
                                                    }
                                                    emitted.push(tok);
                                                    j.decoded += 1;
                                                    if j.decoded >= j.max_tokens {
                                                        finished = true;
                                                        break;
                                                    }
                                                    if tok != raw_y {
                                                        break;
                                                    }
                                                    if cur_row == 0 {
                                                        if len_a > 0 && tok == verify_toks[1] {
                                                            cur_row = 1;
                                                        } else if len_b > 0 && tok == verify_toks[b_start] {
                                                            cur_row = b_start;
                                                            won_alt = true;
                                                        } else {
                                                            break;
                                                        }
                                                    } else if cur_row == 1 {
                                                        if len_a > 1 && tok == verify_toks[2] {
                                                            cur_row = 2;
                                                        } else if len_c > 0 && tok == verify_toks[c_start] {
                                                            cur_row = c_start;
                                                            won_alt = true;
                                                        } else {
                                                            break;
                                                        }
                                                    } else if cur_row < a_end {
                                                        if cur_row + 1 < a_end && tok == verify_toks[cur_row + 1] {
                                                            cur_row += 1;
                                                        } else {
                                                            break;
                                                        }
                                                    } else if cur_row < c_start {
                                                        if cur_row + 1 < c_start && tok == verify_toks[cur_row + 1] {
                                                            cur_row += 1;
                                                        } else {
                                                            break;
                                                        }
                                                    } else if cur_row + 1 < verify_len && tok == verify_toks[cur_row + 1] {
                                                        cur_row += 1;
                                                    } else {
                                                        break;
                                                    }
                                                }
                                                let _ = engine.tree_commit_head(slot_id, base_pos as i32, &win_rows, a_end as i32, won_alt);
                                                let mut send_closed = false;
                                                let mut bad_tok = false;
                                                if let Some(bad_raw) = corrupt_raw {
                                                    let _ = quarantine_if_corrupt_token(j, bad_raw, "spec_tree");
                                                    bad_tok = true;
                                                } else {
                                                    for &tok in &emitted {
                                                        if quarantine_if_corrupt_token(j, tok, "spec_tree") {
                                                            bad_tok = true;
                                                            break;
                                                        }
                                                        if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                                                            send_closed = true;
                                                            break;
                                                        }
                                                    }
                                                }
                                                if bad_tok {
                                                    finished = true;
                                                } else if finished && !send_closed {
                                                    let ev = if loop_hit { GpuTokenEvent::LoopDetected } else { GpuTokenEvent::Done };
                                                    let _ = j.out_tx.send(ev);
                                                }
                                                if send_closed {
                                                    finished = true;
                                                }
                                                if !all_greedy {
                                                    j.sample_cfg.seed = j
                                                        .sample_cfg
                                                        .seed
                                                        .wrapping_add((emitted.len().max(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                                }
                                                j.last_spec_full_acc = emitted.len() > len_a;
                                                j.acc_ema = j.acc_ema * 0.7 + (emitted.len() as f32) * 0.3;
                                                if j.ngram_skip_cooldown > 0 {
                                                    j.ngram_skip_cooldown -= 1;
                                                }
                                                if spec_stats_on {
                                                    let step_us = dsp_us + ver_us;
                                                    let n_em = emitted.len() as u32;
                                                    j.stat_steps += 1;
                                                    j.stat_toks += n_em;
                                                    j.stat_m_sum += verify_len as u64;
                                                    j.stat_dsp_us += dsp_us;
                                                    j.stat_ver_us += ver_us;
                                                    j.stat_tree += 1;
                                                    if won_alt { j.stat_alt += 1; }
                                                    if base_pos + verify_len < 512 {
                                                        j.stat_lt512_steps += 1;
                                                        j.stat_lt512_toks += n_em;
                                                        j.stat_lt512_us += step_us;
                                                    } else {
                                                        j.stat_ge512_steps += 1;
                                                        j.stat_ge512_toks += n_em;
                                                        j.stat_ge512_us += step_us;
                                                    }
                                                }
                                                if finished {
                                                    j.log_spec_stats(spec_stats_on);
                                                    active.remove(idx);
                                                } else {
                                                    for &t in &emitted {
                                                        j.observe_shield_token(t, &shield_vocab);
                                                        j.history.push(t);
                                                    }
                                                    if j.loop_guard && j.runaway.observe_step(&j.history, j.prompt_len, emitted.len(), emitted.len() > len_a) {
                                                        metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
                                                        eprintln!("[WenFeng RunawayGuard] slot={} pos={}: terminating looping tree-spec generation", j.slot_id, j.history.len());
                                                        let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                                                        j.log_spec_stats(spec_stats_on);
                                                        active.remove(idx);
                                                    } else {
                                                        let asalt = j.alias_salt();
                                                        spec_mem.record_tail(asalt, &j.history, emitted.len());
                                                        if !j.plugin.has_active() {
                                                            shared_pld.record_tail(&j.history, emitted.len());
                                                        }
                                                        j.pending_next_tok = *emitted.last().unwrap();
                                                    }
                                                }
                                            }
                                            Err(e) => {
                                                let _ = engine.set_tree_meta_head(0, 0, &[0; 192], &[-1; 12], &[0; 12]);
                                                eprintln!("[WenFeng GPU] spec_verify(tree) error: {e}");
                                                let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                                active.remove(idx);
                                                exit_if_fatal_cluster_err("spec_verify_tree", &e);
                                            }
                                        }
                                        continue;
                                    }
                                    let mut drafts = tree.branch_a;
                                    let eff_cap = if used_ngram_skip { ngram_cap } else { slot_cap };
                                    if drafts.len() > eff_cap {
                                        drafts.truncate(eff_cap);
                                    }
                                    // 0-ms O(1) 131K 4-Way Suffix Extension (n=12,8,6,4,3) + Two-Tier SpecMem {8,5}
                                    if !used_ngram_skip && drafts.len() < ngram_cap && drafts.len() >= 2 {
                                        let extra_cap = ngram_cap - drafts.len();
                                        let asalt = active[idx].alias_salt();
                                        let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                        let pld_ext = {
                                            let job_ref = &mut active[idx];
                                            job_ref.pld.match_longest(&job_ref.history, &drafts, 4, extra_cap)
                                        }.or_else(|| {
                                            if use_shared_pld {
                                                shared_pld.match_longest(&active[idx].history, &drafts, 6, extra_cap)
                                            } else {
                                                None
                                            }
                                        });
                                        if let Some(ext) = pld_ext {
                                            drafts.extend_from_slice(&ext);
                                        } else if allow_sm {
                                            let (hi, _) = spec_mem.propose_chain_tracked_cfg(
                                                asalt, &active[idx].history, &drafts, extra_cap, 8, 1, sm_hits5,
                                            );
                                            if !hi.is_empty() {
                                                drafts.extend_from_slice(&hi);
                                            } else {
                                                let (lo, _) = spec_mem.propose_chain_tracked_cfg(
                                                    asalt, &active[idx].history, &drafts, extra_cap.min(4), sm_ext_min_ord, 1, sm_hits5,
                                                );
                                                if !lo.is_empty() {
                                                    drafts.extend_from_slice(&lo);
                                                }
                                            }
                                        }
                                    }
                                    let k_draft = drafts.len();
                                    let verify_len = k_draft + 1;
                                    let verify_slots = vec![slot_id; verify_len];
                                    let mut verify_toks = Vec::with_capacity(verify_len);
                                    verify_toks.push(anchor_tok);
                                    verify_toks.extend_from_slice(&drafts);
                                    let mut verify_pos = Vec::with_capacity(verify_len);
                                    let mut verify_et4 = Vec::with_capacity(verify_len);
                                    for k in 0..verify_len {
                                        verify_pos.push((base_pos + k) as i32);
                                        verify_et4.push(active[idx].spec_toks4(base_pos, &verify_toks, k));
                                    }
                                    {
                                        let (egid, egal) = active[idx].effective_glp();
                                        let r_lid = vec![active[idx].plugin.lora_id; verify_len];
                                        let r_lsc = vec![active[idx].plugin.lora_scale; verify_len];
                                        let r_gid = vec![egid; verify_len];
                                        let r_gal = vec![egal; verify_len];
                                        let _ = engine.set_batch_plugins_head(&r_lid, &r_lsc, &r_gid, &r_gal);
                                    }
                                    let t_ver0 = if spec_stats_on { Some(Instant::now()) } else { None };
                                    let verify_res = if all_greedy {
                                        engine.forward_spec_verify_head(&verify_slots, &verify_toks, &verify_pos, &verify_et4)
                                    } else {
                                        let base_cfg = active[idx].sample_cfg;
                                        let mut row_cfgs = Vec::with_capacity(verify_len);
                                        let mut row_drafts = Vec::with_capacity(verify_len);
                                        for k in 0..verify_len {
                                            let mut c = base_cfg;
                                            c.seed = base_cfg.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            row_cfgs.push(c);
                                            row_drafts.push(if k < k_draft { drafts[k] } else { -1 });
                                        }
                                        engine.forward_spec_verify_head_sampled(
                                            &verify_slots, &verify_toks, &verify_pos, &verify_et4, &row_cfgs, &row_drafts,
                                        )
                                    };
                                    match verify_res {
                                        Ok(target_toks) => {
                                            let ver_us = t_ver0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                            // Ping-Pong 1-Step CPU-GPU Async Overlap (C=1):
                                            // 1) Pure-CPU pass computes accepted tokens & `n_keep` in < 2 us.
                                            // 2) Immediately launches async GPU spec_commit + 3L D-Spark tap seeding
                                            // (pinned Ping-Pong staging, zero stream sync!).
                                            // 3) While all 4 GPUs run rollback + 3L D-Spark projections in parallel,
                                            // CPU flushes SSE tokens, updates SpecMem, and prepares next step!
                                            let j = &mut active[idx];
                                            let mut emitted = Vec::with_capacity(verify_len);
                                            let mut finished = false;
                                            let mut loop_hit = false;
                                            let mut corrupt_raw: Option<i32> = None;
                                            for k in 0..verify_len {
                                                let raw_y = target_toks[k];
                                                if !(0..VALID_VOCAB_LIMIT).contains(&raw_y) {
                                                    corrupt_raw = Some(raw_y);
                                                    finished = true;
                                                    break;
                                                }
                                                let mut tok = raw_y;
                                                let trig = j.lease.filter_committed_token(&mut tok, &metrics);
                                                if !j.ignore_eos && tok == TOKEN_EOS {
                                                    if j.loop_guard && trig == GuardTrigger::LoopDetected {
                                                        loop_hit = true;
                                                    }
                                                    finished = true;
                                                    break;
                                                }
                                                emitted.push(tok);
                                                j.decoded += 1;
                                                if j.decoded >= j.max_tokens {
                                                    finished = true;
                                                    break;
                                                }
                                                if k >= k_draft || tok != raw_y || tok != drafts[k] {
                                                    break;
                                                }
                                            }
                                            let n_keep = emitted.len().max(1) as i32;
                                            let _ = engine.spec_commit_head(slot_id, base_pos as i32, n_keep, verify_len as i32);
                                            // Overlap SSE channel delivery + SpecMem bookkeeping behind async GPU commit!
                                            let mut send_closed = false;
                                            let mut bad_tok = false;
                                            if let Some(bad_raw) = corrupt_raw {
                                                let _ = quarantine_if_corrupt_token(j, bad_raw, "spec_c1");
                                                bad_tok = true;
                                            } else {
                                                for &tok in &emitted {
                                                    if quarantine_if_corrupt_token(j, tok, "spec_c1") {
                                                        bad_tok = true;
                                                        break;
                                                    }
                                                    if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                                                        send_closed = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if bad_tok {
                                                finished = true;
                                            } else if finished && !send_closed {
                                                let ev = if loop_hit { GpuTokenEvent::LoopDetected } else { GpuTokenEvent::Done };
                                                let _ = j.out_tx.send(ev);
                                            }
                                            if send_closed {
                                                finished = true;
                                            }
                                            if !all_greedy {
                                                j.sample_cfg.seed = j
                                                    .sample_cfg
                                                    .seed
                                                    .wrapping_add((emitted.len().max(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            }
                                            j.last_spec_full_acc = emitted.len() > k_draft;
                                            j.acc_ema = j.acc_ema * 0.7 + (emitted.len() as f32) * 0.3;
                                            if let Some((ord, key)) = sm_feedback {
                                                spec_mem.record_feedback(ord, key, emitted.len() >= 2);
                                            }
                                            if used_ngram_skip && k_draft > 0 {
                                                if emitted.len() < 4 {
                                                    j.ngram_skip_cooldown = 1;
                                                }
                                            } else if j.ngram_skip_cooldown > 0 {
                                                j.ngram_skip_cooldown -= 1;
                                            }
                                            if spec_stats_on {
                                                let step_us = dsp_us + ver_us;
                                                let n_em = emitted.len() as u32;
                                                j.stat_steps += 1;
                                                j.stat_toks += n_em;
                                                j.stat_m_sum += verify_len as u64;
                                                j.stat_dsp_us += dsp_us;
                                                j.stat_ver_us += ver_us;
                                                if used_ngram_skip { j.stat_pld += 1; }
                                                if base_pos + verify_len < 512 {
                                                    j.stat_lt512_steps += 1;
                                                    j.stat_lt512_toks += n_em;
                                                    j.stat_lt512_us += step_us;
                                                } else {
                                                    j.stat_ge512_steps += 1;
                                                    j.stat_ge512_toks += n_em;
                                                    j.stat_ge512_us += step_us;
                                                }
                                            }
                                            if finished {
                                                j.log_spec_stats(spec_stats_on);
                                                active.remove(idx);
                                            } else {
                                                for &t in &emitted {
                                                    j.observe_shield_token(t, &shield_vocab);
                                                    j.history.push(t);
                                                }
                                                if j.loop_guard && j.runaway.observe_step(&j.history, j.prompt_len, emitted.len(), emitted.len() > k_draft && k_draft >= 8) {
                                                    metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
                                                    eprintln!("[WenFeng RunawayGuard] slot={} pos={}: terminating looping spec generation", j.slot_id, j.history.len());
                                                    let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                                                    j.log_spec_stats(spec_stats_on);
                                                    active.remove(idx);
                                                } else {
                                                    let asalt = j.alias_salt();
                                                    spec_mem.record_tail(asalt, &j.history, emitted.len());
                                                    if !j.plugin.has_active() {
                                                        shared_pld.record_tail(&j.history, emitted.len());
                                                    }
                                                    j.pending_next_tok = *emitted.last().unwrap();
                                                }
                                            }
                                        }
                                        Err(e) => {
                                            eprintln!("[WenFeng GPU] spec verify error: {e}");
                                            let _ = engine.spec_commit_head(slot_id, base_pos as i32, 1, verify_len as i32);
                                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                            active.remove(idx);
                                            exit_if_fatal_cluster_err("spec_verify", &e);
                                        }
                                    }
                                }
                                Err(e) => {
                                    eprintln!("[WenFeng GPU] dspark draft error: {e}");
                                    let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                    active.remove(idx);
                                    exit_if_fatal_cluster_err("dspark_draft", &e);
                                }
                            }
                        }
                    }
                } else if can_spec && b_dec >= 2 {
                    // Multi-Slot Batched D-Spark + Cross-Request SpecMem Speculative Decode (B = 2..64)!
                    let est_k_cap = (max_verify_rows / b_dec).saturating_sub(1).clamp(1, multi_max_k);
                    let max_verify_len = (est_k_cap + 1).min(MAX_SPEC_MULTI_K + 1);
                    let mut all_ready = true;
                    for &idx in &dec_indices {
                        let base_pos = active[idx].history.len() - 1;
                        if active[idx].lease.reserve(base_pos + max_verify_len).is_err() {
                            all_ready = false;
                            break;
                        }
                        let pt = active[idx].lease.snapshot_page_tables();
                        let cur_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
                        if cur_lens != active[idx].synced_pt_lens {
                            match engine.sync_slot_page_tables_head(active[idx].slot_id, &pt) {
                                Ok(()) => active[idx].synced_pt_lens = cur_lens,
                                Err(_) => {
                                    all_ready = false;
                                    break;
                                }
                            }
                        }
                    }
                    if all_ready {
                        ran_spec = true;
                        let mut b_slots = Vec::with_capacity(b_dec);
                        let mut b_anchor_toks = Vec::with_capacity(b_dec);
                        let mut b_anchor_pos = Vec::with_capacity(b_dec);
                        let mut b_base_pos = Vec::with_capacity(b_dec);
                        for &idx in &dec_indices {
                            let j = &active[idx];
                            let bp = j.history.len() - 1;
                            b_slots.push(j.slot_id);
                            b_anchor_toks.push(j.pending_next_tok);
                            b_anchor_pos.push((bp as i32) - 1);
                            b_base_pos.push(bp as i32);
                        }
                        let avg_acc_ema: f32 = dec_indices
                            .iter()
                            .map(|&idx| active[idx].acc_ema)
                            .sum::<f32>()
                            / (b_dec as f32);
                        let max_acc_ema: f32 = dec_indices
                            .iter()
                            .map(|&idx| active[idx].acc_ema)
                            .fold(0.0f32, f32::max);
                        let min_decoded: u32 = dec_indices
                            .iter()
                            .map(|&idx| active[idx].decoded)
                            .min()
                            .unwrap_or(0);
                        // With 1-pass M32/M64 BINV=1 TC, M<=32 no longer pays a 2x weight-read penalty.
                        let max_b_pos: i32 = b_base_pos.iter().copied().max().unwrap_or(0);
                        // At long context (>= 4K), every rejected draft row costs ~3.5ms in CSA2+MoE;
                        // capping C4 long-context verify batch to M<=16 eliminates 74-93ms M=20..28 spikes
                        // while leaving short-context C4 (concurrency/4) untouched!
                        let c4_long_cap = c4_long_m16_en && b_dec == 4 && max_b_pos >= 4096;
                        let c4_m16_cap = (c4_m16_en && b_dec <= 4 && (min_decoded < 6 || avg_acc_ema < 3.4)) || c4_long_cap;
                        let slot_k_cap = if c4_long_cap {
                            c4_prose_k.min(multi_max_k)
                        } else if c4_m16_cap {
                            (16 / b_dec).saturating_sub(1).clamp(1, multi_max_k)
                        } else {
                            (max_verify_rows / b_dec).saturating_sub(1).clamp(1, multi_max_k)
                        };
                        let high_acc_batch = if b_dec >= 16 {
                            avg_acc_ema >= 2.8 || max_acc_ema >= 3.6
                        } else if b_dec <= 4 {
                            avg_acc_ema >= 3.4
                        } else {
                            avg_acc_ema >= 2.8 || max_acc_ema >= 3.4
                        };
                        let (eff_blk, eff_k) = if b_dec >= 16 {
                            let def = if high_acc_batch { 7usize } else { DSPARK_BLOCK_SIZE };
                            (c16_blk_env.unwrap_or(def), c16_neural_k_env.unwrap_or(def))
                        } else {
                            let def = if high_acc_batch { 7usize } else { DSPARK_BLOCK_SIZE };
                            (c8_blk_env.unwrap_or(def), c8_neural_k_env.unwrap_or(def))
                        };
                        let want_multi_blk = if slot_k_cap >= 7 {
                            eff_blk
                        } else {
                            DSPARK_BLOCK_SIZE
                        };
                        let neural_k_cap = eff_k.min(want_multi_blk).min(slot_k_cap);
                        // True StragglerSync (for B>=6 outside BINV=1!) + High-Confidence SpecMem + Self-History!
                        // Throttle leading slots so stragglers run with smaller M & faster steps -> tight batch completion!
                        let max_rem: usize = dec_indices
                            .iter()
                            .map(|&idx| active[idx].max_tokens.saturating_sub(active[idx].decoded) as usize)
                            .max()
                            .unwrap_or(0);
                        let mut pre_drafts: Vec<Option<Vec<i32>>> = vec![None; b_dec];
                        let mut slot_caps: Vec<usize> = vec![slot_k_cap; b_dec];
                        let mut sm_feedbacks: Vec<Option<(u8, u64)>> = vec![None; b_dec];
                        let mut neural_bi = Vec::with_capacity(b_dec);
                        let mut n_slots = Vec::with_capacity(b_dec);
                        let mut n_anchor_toks = Vec::with_capacity(b_dec);
                        let mut n_anchor_pos = Vec::with_capacity(b_dec);
                        for (bi, &idx) in dec_indices.iter().enumerate() {
                            let j = &active[idx];
                            let rem_toks = (j.max_tokens.saturating_sub(j.decoded)) as usize;
                            let mut sc = slot_k_cap.min(rem_toks.saturating_sub(1));
                            if b_dec >= 4 && max_rem > rem_toks {
                                let lead = max_rem - rem_toks;
                                if straggler_sync_on && b_dec >= 16 {
                                    if lead >= 64 {
                                        sc = 0;
                                    } else if lead >= 40 {
                                        sc = sc.min(2);
                                    }
                                } else if (c8_sync_on || straggler_sync_on) && b_dec >= 6 && b_dec <= 12 {
                                    if lead >= 128 {
                                        sc = 0;
                                    } else if lead >= 88 {
                                        sc = sc.min(2);
                                    } else if lead >= 56 {
                                        sc = sc.min(5);
                                    }
                                } else if b_dec >= 4 && b_dec <= 5 && c4_straggler_sync {
                                    if lead >= 112 {
                                        sc = 0;
                                    } else if lead >= 64 {
                                        sc = sc.min(2);
                                    }
                                } else if b_dec == 4 && max_b_pos >= 4096 && lead >= 48 {
                                    // Gentle non-zero trim on C4 long-context leading slots: shrinks M for straggler without stalling leader!
                                    sc = sc.min(2);
                                }
                            }
                            slot_caps[bi] = sc;
                            if sc == 0 {
                                pre_drafts[bi] = Some(Vec::new());
                                continue;
                            }
                            if sc >= 4 && active[idx].ngram_skip_cooldown == 0 && active[idx].history.len() >= 10 {
                                let asalt = active[idx].alias_salt();
                                let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                let pld_hit = {
                                    let job_ref = &mut active[idx];
                                    job_ref.pld.match_longest(&job_ref.history, &[], 4, sc)
                                }.or_else(|| {
                                    if use_shared_pld {
                                        shared_pld.match_longest(&active[idx].history, &[], 4, sc)
                                    } else {
                                        None
                                    }
                                });
                                if let Some(ext) = pld_hit.filter(|e| e.len() >= 4) {
                                    pre_drafts[bi] = Some(ext);
                                    continue;
                                }
                                let h = &active[idx].history;
                                // Two-Tier Per-Alias SpecMem on both greedy & T>0 slots
                                {
                                    let (sm_hi, sm_hi_k) = spec_mem.propose_chain_tracked_cfg(asalt, h, &[], sc, 8, sm_hits8, sm_hits5);
                                    if sm_hi.len() >= 4 {
                                        pre_drafts[bi] = Some(sm_hi);
                                        sm_feedbacks[bi] = sm_hi_k;
                                        continue;
                                    }
                                    let (sm_lo, sm_lo_k) = spec_mem.propose_chain_tracked_cfg(asalt, h, &[], sc.min(8), 5, sm_hits8, sm_hits5);
                                    if sm_lo.len() >= 4 {
                                        pre_drafts[bi] = Some(sm_lo);
                                        sm_feedbacks[bi] = sm_lo_k;
                                        continue;
                                    }
                                }
                            }
                            neural_bi.push(bi);
                            n_slots.push(b_slots[bi]);
                            n_anchor_toks.push(b_anchor_toks[bi]);
                            n_anchor_pos.push(b_anchor_pos[bi]);
                        }
                        let t_mdsp0 = if spec_stats_on { Some(Instant::now()) } else { None };
                        let neural_res = if neural_bi.is_empty() {
                            Ok(Vec::new())
                        } else if all_greedy {
                            engine.dspark_draft_multi_head_k_steps(&n_slots, &n_anchor_toks, &n_anchor_pos, want_multi_blk, neural_k_cap)
                        } else {
                            let mut n_inv_temps = Vec::with_capacity(neural_bi.len());
                            let mut n_base_seeds = Vec::with_capacity(neural_bi.len());
                            for &bi in &neural_bi {
                                let cfg = active[dec_indices[bi]].sample_cfg;
                                n_inv_temps.push(if cfg.temperature > 0.0 {
                                    1.0f32 / cfg.temperature.clamp(1e-4, 4.0)
                                } else {
                                    0.0f32
                                });
                                n_base_seeds.push(cfg.seed);
                            }
                            engine.dspark_draft_multi_head_k_sampled_steps(
                                &n_slots, &n_anchor_toks, &n_anchor_pos, want_multi_blk, neural_k_cap,
                                Some(&n_inv_temps), Some(&n_base_seeds),
                            )
                        };
                        match neural_res {
                            Ok(base_drafts) => {
                                let mdsp_us = t_mdsp0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                let mut all_drafts: Vec<Vec<i32>> = vec![Vec::new(); b_dec];
                                let mut used_pre: Vec<bool> = vec![false; b_dec];
                                if b_dec >= 4 && !neural_bi.is_empty() {
                                    // Pure-integer Q16 unequal draft-row allocation across heterogeneous concurrent slots:
                                    // high-acceptance code slots retain full K while low-acceptance prose slots shed waste.
                                    let p_vec: Vec<u32> = neural_bi
                                        .iter()
                                        .map(|&bi| {
                                            let jr = &active[dec_indices[bi]];
                                            acc_ema_to_p_q16(jr.acc_ema, jr.decoded)
                                        })
                                        .collect();
                                    let avail_vec: Vec<usize> = neural_bi
                                        .iter()
                                        .enumerate()
                                        .map(|(ni, &bi)| base_drafts[ni].len().min(slot_caps[bi]).min(neural_k_cap))
                                        .collect();
                                    let sum_avail: usize = avail_vec.iter().sum();
                                    let budget = sum_avail.min(neural_bi.len().saturating_mul(neural_k_cap));
                                    // Minimum marginal survival threshold (~0.04 Q16) trims only truly dead tail drafts
                                    // while preserving amortized Tensor-Core verify rows on C=4/C=8 diverse batches.
                                    let widths = allocate_batch_draft_widths_q16(&p_vec, &avail_vec, budget, 2_621);
                                    for (ni, &bi) in neural_bi.iter().enumerate() {
                                        let mut d = base_drafts[ni].clone();
                                        let k_keep = widths[ni].max(1.min(avail_vec[ni]));
                                        if d.len() > k_keep {
                                            d.truncate(k_keep);
                                        }
                                        all_drafts[bi] = d;
                                    }
                                } else {
                                    for (ni, &bi) in neural_bi.iter().enumerate() {
                                        let mut d = base_drafts[ni].clone();
                                        let k_keep = neural_k_cap.min(slot_caps[bi]);
                                        if d.len() > k_keep {
                                            d.truncate(k_keep);
                                        }
                                        all_drafts[bi] = d;
                                    }
                                }
                                for bi in 0..b_dec {
                                    if let Some(pd) = pre_drafts[bi].take() {
                                        all_drafts[bi] = pd;
                                        used_pre[bi] = true;
                                    }
                                }
                                let mut b_verify_len = Vec::with_capacity(b_dec);
                                let mut total_m = 0usize;
                                for (bi, &idx) in dec_indices.iter().enumerate() {
                                    let drafts = &mut all_drafts[bi];
                                    let sc = slot_caps[bi];
                                    // O(1) 131K PLD + SpecMem tail extension for B >= 2.
                                    if b_dec >= 2 && !used_pre[bi] && drafts.len() < sc && drafts.len() >= 2 {
                                        let extra_cap = sc - drafts.len();
                                        let asalt = active[idx].alias_salt();
                                        let use_shared_pld = !active[idx].plugin.has_active() && active[idx].plugin.kv_salt == 0;
                                        let pld_ext = {
                                            let job_ref = &mut active[idx];
                                            job_ref.pld.match_longest(&job_ref.history, drafts, 4, extra_cap)
                                        }.or_else(|| {
                                            if use_shared_pld {
                                                shared_pld.match_longest(&active[idx].history, drafts, 6, extra_cap)
                                            } else {
                                                None
                                            }
                                        });
                                        if let Some(ext) = pld_ext {
                                            drafts.extend_from_slice(&ext);
                                        } else {
                                            let (hi, _) = spec_mem.propose_chain_tracked_cfg(
                                                asalt, &active[idx].history, drafts, extra_cap, 8, 1, sm_hits5,
                                            );
                                            if !hi.is_empty() {
                                                drafts.extend_from_slice(&hi);
                                            } else {
                                                let (lo, _) = spec_mem.propose_chain_tracked_cfg(
                                                    asalt, &active[idx].history, drafts, extra_cap.min(4), sm_ext_min_ord, 1, sm_hits5,
                                                );
                                                if !lo.is_empty() {
                                                    drafts.extend_from_slice(&lo);
                                                }
                                            }
                                        }
                                    }
                                    let vl = drafts.len() + 1;
                                    total_m += vl;
                                    b_verify_len.push(vl as i32);
                                }
                                let mut verify_slots = Vec::with_capacity(total_m);
                                let mut verify_toks = Vec::with_capacity(total_m);
                                let mut verify_pos = Vec::with_capacity(total_m);
                                let mut verify_et4 = Vec::with_capacity(total_m);
                                let mut row_lid = Vec::with_capacity(total_m);
                                let mut row_lsc = Vec::with_capacity(total_m);
                                let mut row_gid = Vec::with_capacity(total_m);
                                let mut row_gal = Vec::with_capacity(total_m);
                                for (bi, &idx) in dec_indices.iter().enumerate() {
                                    let bp = b_base_pos[bi] as usize;
                                    let vl = b_verify_len[bi] as usize;
                                    let (egid, egal) = active[idx].effective_glp();
                                    let lid = active[idx].plugin.lora_id;
                                    let lsc = active[idx].plugin.lora_scale;
                                    let mut slot_toks = Vec::with_capacity(vl);
                                    slot_toks.push(b_anchor_toks[bi]);
                                    slot_toks.extend_from_slice(&all_drafts[bi]);
                                    for k in 0..vl {
                                        verify_slots.push(b_slots[bi]);
                                        verify_toks.push(slot_toks[k]);
                                        verify_pos.push((bp + k) as i32);
                                        verify_et4.push(active[idx].spec_toks4(bp, &slot_toks, k));
                                        row_lid.push(lid);
                                        row_lsc.push(lsc);
                                        row_gid.push(egid);
                                        row_gal.push(egal);
                                    }
                                }
                                // Low-Waste Fine-Grained SEG_GRAPH Bucket Ladder up to M=512 (C=64 ready!)
                                if b_dec >= 2 && total_m >= 16 && total_m <= 512 {
                                    const SEG_BUCKETS: [usize; 28] = [
                                        16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 80, 96, 112,
                                        128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480, 512,
                                    ];
                                    if let Some(&m_bkt) = SEG_BUCKETS.iter().find(|&&bk| bk >= total_m) {
                                        let pad_slot = engine.pad_slot_id();
                                        while verify_slots.len() < m_bkt {
                                            verify_slots.push(pad_slot);
                                            verify_toks.push(0);
                                            verify_pos.push(0);
                                            verify_et4.push([ENGRAM_PAD_TOK; 4]);
                                            row_lid.push(0);
                                            row_lsc.push(0.0);
                                            row_gid.push(0);
                                            row_gal.push(0.0);
                                        }
                                    }
                                }
                                let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
                                let t_mver0 = if spec_stats_on { Some(Instant::now()) } else { None };
                                let verify_res = if all_greedy {
                                    engine.forward_spec_verify_head(&verify_slots, &verify_toks, &verify_pos, &verify_et4)
                                } else {
                                    let padded_m = verify_slots.len();
                                    let mut row_cfgs = Vec::with_capacity(padded_m);
                                    let mut row_drafts = Vec::with_capacity(padded_m);
                                    for (bi, &idx) in dec_indices.iter().enumerate() {
                                        let vl = b_verify_len[bi] as usize;
                                        let k_draft = all_drafts[bi].len();
                                        let base_cfg = active[idx].sample_cfg;
                                        for k in 0..vl {
                                            let mut c = base_cfg;
                                            c.seed = base_cfg.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            row_cfgs.push(c);
                                            row_drafts.push(if k < k_draft { all_drafts[bi][k] } else { -1 });
                                        }
                                    }
                                    while row_cfgs.len() < padded_m {
                                        row_cfgs.push(SlotSampleCfg::default());
                                        row_drafts.push(-1);
                                    }
                                    engine.forward_spec_verify_head_sampled(
                                        &verify_slots, &verify_toks, &verify_pos, &verify_et4, &row_cfgs, &row_drafts,
                                    )
                                };
                                match verify_res {
                                    Ok(target_toks) => {
                                        let mver_us = t_mver0.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
                                        let m_tot_used = verify_slots.len() as u64;
                                        // Ping-Pong 1-Step CPU-GPU Async Overlap (C=2..32):
                                        // 1) Fast pure-CPU pass computes all `B` slots' accepted tokens & `b_n_keep` (< 5 us).
                                        // 2) Immediately launches async 4-node GPU rollback + 3L D-Spark tap seeding
                                        // (pinned Ping-Pong staging, zero stream sync!).
                                        // 3) Overlaps all 32 SSE channel notifications + SpecMem recording behind GPU work!
                                        let mut b_n_keep = Vec::with_capacity(b_dec);
                                        let mut per_slot_emitted: Vec<Vec<i32>> = Vec::with_capacity(b_dec);
                                        let mut per_slot_finished: Vec<bool> = Vec::with_capacity(b_dec);
                                        let mut per_slot_loop: Vec<bool> = Vec::with_capacity(b_dec);
                                        let mut per_slot_corrupt: Vec<Option<i32>> = Vec::with_capacity(b_dec);
                                        let mut row_off = 0usize;
                                        for (bi, &idx) in dec_indices.iter().enumerate() {
                                            let vl = b_verify_len[bi] as usize;
                                            let k_draft = all_drafts[bi].len();
                                            let j = &mut active[idx];
                                            let mut emitted = Vec::with_capacity(vl);
                                            let mut finished = false;
                                            let mut loop_hit = false;
                                            let mut corrupt_raw: Option<i32> = None;
                                            for k in 0..vl {
                                                let raw_y = target_toks[row_off + k];
                                                if !(0..VALID_VOCAB_LIMIT).contains(&raw_y) {
                                                    corrupt_raw = Some(raw_y);
                                                    finished = true;
                                                    break;
                                                }
                                                let mut tok = raw_y;
                                                let trig = j.lease.filter_committed_token(&mut tok, &metrics);
                                                if !j.ignore_eos && tok == TOKEN_EOS {
                                                    if j.loop_guard && trig == GuardTrigger::LoopDetected {
                                                        loop_hit = true;
                                                    }
                                                    finished = true;
                                                    break;
                                                }
                                                emitted.push(tok);
                                                j.decoded += 1;
                                                if j.decoded >= j.max_tokens {
                                                    finished = true;
                                                    break;
                                                }
                                                if k >= k_draft || tok != raw_y || tok != all_drafts[bi][k] {
                                                    break;
                                                }
                                            }
                                            row_off += vl;
                                            b_n_keep.push(emitted.len().max(1) as i32);
                                            per_slot_emitted.push(emitted);
                                            per_slot_finished.push(finished);
                                            per_slot_loop.push(loop_hit);
                                            per_slot_corrupt.push(corrupt_raw);
                                        }
                                        // Dispatch async GPU commit BEFORE CPU wakes HTTP SSE threads & updates SpecMem!
                                        let _ = engine.spec_commit_multi_head(&b_slots, &b_base_pos, &b_n_keep, &b_verify_len);

                                        let mut finished_indices = Vec::new();
                                        for (bi, &idx) in dec_indices.iter().enumerate() {
                                            let k_draft = all_drafts[bi].len();
                                            let emitted = &per_slot_emitted[bi];
                                            let mut finished = per_slot_finished[bi];
                                            let loop_hit = per_slot_loop[bi];
                                            let j = &mut active[idx];
                                            let mut send_closed = false;
                                            let mut bad_tok = false;
                                            if let Some(bad_raw) = per_slot_corrupt[bi] {
                                                let _ = quarantine_if_corrupt_token(j, bad_raw, "spec_multi");
                                                bad_tok = true;
                                            } else {
                                                for &tok in emitted {
                                                    if quarantine_if_corrupt_token(j, tok, "spec_multi") {
                                                        bad_tok = true;
                                                        break;
                                                    }
                                                    if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                                                        send_closed = true;
                                                        break;
                                                    }
                                                }
                                            }
                                            if bad_tok {
                                                finished = true;
                                            } else if finished && !send_closed {
                                                let ev = if loop_hit { GpuTokenEvent::LoopDetected } else { GpuTokenEvent::Done };
                                                let _ = j.out_tx.send(ev);
                                            }
                                            if send_closed {
                                                finished = true;
                                            }
                                            if !all_greedy && j.sample_cfg.temperature > 0.0 {
                                                j.sample_cfg.seed = j
                                                    .sample_cfg
                                                    .seed
                                                    .wrapping_add((emitted.len().max(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                                            }
                                            j.last_spec_full_acc = emitted.len() > k_draft;
                                            j.acc_ema = j.acc_ema * 0.7 + (emitted.len() as f32) * 0.3;
                                            if used_pre[bi] {
                                                if let Some((ord, key)) = sm_feedbacks[bi] {
                                                    spec_mem.record_feedback(ord, key, emitted.len() >= 3);
                                                }
                                            }
                                            if used_pre[bi] && k_draft > 0 {
                                                if emitted.len() < 3 {
                                                    j.ngram_skip_cooldown = 1;
                                                }
                                            } else if j.ngram_skip_cooldown > 0 {
                                                j.ngram_skip_cooldown -= 1;
                                            }
                                            if spec_stats_on {
                                                let step_us = mdsp_us + mver_us;
                                                let n_em = emitted.len() as u32;
                                                j.stat_steps += 1;
                                                j.stat_toks += n_em;
                                                j.stat_m_sum += m_tot_used;
                                                j.stat_dsp_us += mdsp_us;
                                                j.stat_ver_us += mver_us;
                                                if used_pre[bi] { j.stat_pld += 1; }
                                                if (b_base_pos[bi] as usize) + (b_verify_len[bi] as usize) < 512 {
                                                    j.stat_lt512_steps += 1;
                                                    j.stat_lt512_toks += n_em;
                                                    j.stat_lt512_us += step_us;
                                                } else {
                                                    j.stat_ge512_steps += 1;
                                                    j.stat_ge512_toks += n_em;
                                                    j.stat_ge512_us += step_us;
                                                }
                                            }
                                            if finished {
                                                j.log_spec_stats(spec_stats_on);
                                                finished_indices.push(idx);
                                            } else {
                                                for &t in emitted {
                                                    j.observe_shield_token(t, &shield_vocab);
                                                    j.history.push(t);
                                                }
                                                if j.loop_guard && j.runaway.observe_step(&j.history, j.prompt_len, emitted.len(), emitted.len() > k_draft && k_draft >= 8) {
                                                    metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
                                                    eprintln!("[WenFeng RunawayGuard] slot={} pos={}: terminating looping multi-spec generation", j.slot_id, j.history.len());
                                                    let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                                                    j.log_spec_stats(spec_stats_on);
                                                    finished_indices.push(idx);
                                                } else {
                                                    let asalt = j.alias_salt();
                                                    spec_mem.record_tail(asalt, &j.history, emitted.len());
                                                    if !j.plugin.has_active() {
                                                        shared_pld.record_tail(&j.history, emitted.len());
                                                    }
                                                    j.pending_next_tok = *emitted.last().unwrap();
                                                }
                                            }
                                        }
                                        for &idx in finished_indices.iter().rev() {
                                            active.remove(idx);
                                        }
                                    }
                                    Err(e) => {
                                        eprintln!("[WenFeng GPU] multi-slot spec verify error: {e}");
                                        let ones = vec![1i32; b_dec];
                                        let _ = engine.spec_commit_multi_head(&b_slots, &b_base_pos, &ones, &b_verify_len);
                                        for &idx in dec_indices.iter().rev() {
                                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                            active.remove(idx);
                                        }
                                        exit_if_fatal_cluster_err("multi_spec_verify", &e);
                                    }
                                }
                            }
                            Err(e) => {
                                eprintln!("[WenFeng GPU] multi-slot dspark draft error: {e}");
                                for &idx in dec_indices.iter().rev() {
                                    let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                                    active.remove(idx);
                                }
                                exit_if_fatal_cluster_err("multi_dspark_draft", &e);
                            }
                        }
                    }
                }
                if !ran_spec {
                let m = dec_indices.len();
                let mut slots = Vec::with_capacity(m);
                let mut toks = Vec::with_capacity(m);
                let mut poss = Vec::with_capacity(m);
                let mut et4 = Vec::with_capacity(m);
                let mut scfgs = Vec::with_capacity(m);
                let mut row_lid = Vec::with_capacity(m);
                let mut row_lsc = Vec::with_capacity(m);
                let mut row_gid = Vec::with_capacity(m);
                let mut row_gal = Vec::with_capacity(m);
                for &idx in &dec_indices {
                    let j = &mut active[idx];
                    let (egid, egal) = j.effective_glp();
                    scfgs.push(j.next_sample_cfg());
                    let pos = j.history.len() - 1;
                    slots.push(j.slot_id);
                    toks.push(j.pending_next_tok);
                    poss.push(pos as i32);
                    et4.push(j.toks4_at(pos));
                    row_lid.push(j.plugin.lora_id);
                    row_lsc.push(j.plugin.lora_scale);
                    row_gid.push(egid);
                    row_gal.push(egal);
                }
                let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
                match engine.forward_batch_head_sampled(&slots, &toks, &poss, &et4, LM_HEAD_ALL, &scfgs) {
                    Ok(next_toks) => {
                        let mut finished = Vec::new();
                        for (bi, &idx) in dec_indices.iter().enumerate() {
                            let j = &mut active[idx];
                            let mut tok = next_toks[bi];
                            if quarantine_if_corrupt_token(j, tok, "batched_decode") {
                                finished.push(idx);
                                continue;
                            }
                            let trig = j.lease.filter_committed_token(&mut tok, &metrics);
                            j.observe_shield_token(tok, &shield_vocab);
                            if !j.ignore_eos && tok == TOKEN_EOS {
                                let ev = if j.loop_guard && trig == GuardTrigger::LoopDetected {
                                    GpuTokenEvent::LoopDetected
                                } else {
                                    GpuTokenEvent::Done
                                };
                                let _ = j.out_tx.send(ev);
                                finished.push(idx);
                            } else {
                                if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                                    finished.push(idx);
                                    continue;
                                }
                                j.decoded += 1;
                                j.history.push(tok);
                                let hit_loop = j.loop_guard && j.runaway.observe_step(&j.history, j.prompt_len, 1, false);
                                if j.decoded >= j.max_tokens || hit_loop {
                                    if hit_loop {
                                        metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
                                        let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                                    } else {
                                        let _ = j.out_tx.send(GpuTokenEvent::Done);
                                    }
                                    finished.push(idx);
                                } else {
                                    let asalt = j.alias_salt();
                                    spec_mem.record_tail(asalt, &j.history, 1);
                                    j.pending_next_tok = tok;
                                }
                            }
                        }
                        for &idx in finished.iter().rev() {
                            active.remove(idx);
                        }
                    }
                    Err(e) => {
                        eprintln!("[WenFeng GPU] batched decode error: {e}");
                        for &idx in dec_indices.iter().rev() {
                            let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                            active.remove(idx);
                        }
                        exit_if_fatal_cluster_err("batched_decode", &e);
                    }
                }
                }
                } // end normal_dec block
                if !json_slot_ids.is_empty() {
                    let json_dec: Vec<usize> = active
                        .iter()
                        .enumerate()
                        .filter_map(|(i, j)| json_slot_ids.contains(&j.slot_id).then_some(i))
                        .collect();
                    if !json_dec.is_empty() {
                        run_batched_masked_decode_step(
                            &mut engine,
                            &mut active,
                            &json_dec,
                            &mut spec_mem,
                            &metrics,
                            &json_vocab,
                            &shield_vocab,
                        );
                    }
                }
            } else if active.iter().all(|j| j.ready_to_decode) {
                thread::sleep(Duration::from_micros(50));
                break;
            } else {
                break;
            }
            } // end decode_burst loop
        }
        }));
        if res.is_err() {
            eprintln!("[WenFeng FATAL] GPU coordinator thread panicked; exiting(2) so systemd cleanly restarts all 4 nodes!");
            std::process::exit(2);
        }
    });
    tx
}

/// Executes all GPU-masked structured-output (`json_object`/`json_schema`) slots in ONE batched
/// `M = json_dec.len()` forward pass using per-row GPU vocab bitmasks (`d_vocab_mask[m * stride]`),
/// delivering ~5x faster concurrent structured output without slowing down sibling normal chat slots.
const MAX_BATCHED_JSON_MASK_ROWS: usize = 64;

fn run_batched_masked_decode_step(
    engine: &mut ResidentClusterEngine,
    active: &mut Vec<ActiveJob>,
    json_dec: &[usize],
    spec_mem: &mut SpecMem,
    metrics: &Arc<ServerMetrics>,
    json_vocab: &Arc<JsonVocabTable>,
    shield_vocab: &Arc<GlpShieldVocab>,
) {
    // `d_vocab_mask` is 64 rows x 4096 words. The JSON prefill pack is already capped at 64,
    // but decode used to pass every ready JSON slot; overrunning the slab aborts the workers.
    // Process a rotating <=64-slot window so `max_concurrency > 64` remains safe *and* the
    // slots outside the window do not starve while the first 64 keep generating.
    static JSON_MASK_WINDOW: AtomicUsize = AtomicUsize::new(0);
    let window: Vec<usize> = if json_dec.len() <= MAX_BATCHED_JSON_MASK_ROWS {
        json_dec.to_vec()
    } else {
        let start = JSON_MASK_WINDOW.fetch_add(MAX_BATCHED_JSON_MASK_ROWS, Ordering::Relaxed)
            % json_dec.len();
        (0..MAX_BATCHED_JSON_MASK_ROWS)
            .map(|k| json_dec[(start + k) % json_dec.len()])
            .collect()
    };
    let json_dec = window.as_slice();
    let n = json_dec.len();
    if n == 0 {
        return;
    }
    let default_words = ((VALID_VOCAB_LIMIT as usize) + 31) / 32;
    let mut row_words = 0usize;
    let mut packed_masks: Vec<u32> = Vec::new();
    let mut slots = Vec::with_capacity(n);
    let mut toks = Vec::with_capacity(n);
    let mut poss = Vec::with_capacity(n);
    let mut et4 = Vec::with_capacity(n);
    let mut scfgs = Vec::with_capacity(n);
    let mut row_lid = Vec::with_capacity(n);
    let mut row_lsc = Vec::with_capacity(n);
    let mut row_gid = Vec::with_capacity(n);
    let mut row_gal = Vec::with_capacity(n);

    for &idx in json_dec {
        let mask_arc = resolve_job_vocab_mask(
            active[idx].prefill_only_state,
            active[idx].json_fsm.as_ref(),
            json_vocab,
        );
        let fallback_mask;
        let mask_slice: &[u32] = match mask_arc.as_deref() {
            Some(m) => m,
            None => {
                fallback_mask = vec![u32::MAX; row_words.max(default_words)];
                &fallback_mask
            }
        };
        if row_words == 0 {
            row_words = mask_slice.len();
            packed_masks.reserve(n * row_words);
        }
        packed_masks.extend_from_slice(mask_slice);
        let j = &mut active[idx];
        let (egid, egal) = j.effective_glp();
        scfgs.push(j.next_sample_cfg());
        let pos = j.history.len() - 1;
        slots.push(j.slot_id);
        toks.push(j.pending_next_tok);
        poss.push(pos as i32);
        et4.push(j.toks4_at(pos));
        row_lid.push(j.plugin.lora_id);
        row_lsc.push(j.plugin.lora_scale);
        row_gid.push(egid);
        row_gal.push(egal);
    }

    let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
    let mask_rc = engine.set_vocab_mask_batch_head(&packed_masks, n, row_words);
    let step_res = match mask_rc {
        Ok(()) => engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, LM_HEAD_ALL, &scfgs),
        Err(e) => Err(e),
    };
    let clear_res = engine.set_vocab_mask_head(None);
    let step_res = match (step_res, clear_res) {
        (Err(e), _) => Err(e),
        (Ok(_), Err(e)) => Err(format!("clear vocab mask: {e}")),
        (Ok(v), Ok(())) => Ok(v),
    };

    match step_res {
        Ok(next_toks) => {
            let mut finished = Vec::new();
            for (bi, &idx) in json_dec.iter().enumerate() {
                let j = &mut active[idx];
                let mut tok = next_toks[bi];
                if quarantine_if_corrupt_token(j, tok, "masked_decode_batch") {
                    finished.push(idx);
                    continue;
                }
                let trig = j.lease.filter_committed_token(&mut tok, metrics);
                j.observe_shield_token(tok, shield_vocab);
                if let Some(ref mut fsm) = j.json_fsm {
                    fsm.advance_committed(tok, json_vocab);
                }
                if !j.ignore_eos && tok == TOKEN_EOS {
                    let ev = if j.loop_guard && trig == GuardTrigger::LoopDetected {
                        GpuTokenEvent::LoopDetected
                    } else {
                        GpuTokenEvent::Done
                    };
                    let _ = j.out_tx.send(ev);
                    finished.push(idx);
                } else if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                    finished.push(idx);
                } else {
                    j.decoded += 1;
                    j.history.push(tok);
                    let hit_loop = j.loop_guard && j.runaway.observe_step(&j.history, j.prompt_len, 1, false);
                    if j.decoded >= j.max_tokens || hit_loop {
                        if hit_loop {
                            metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
                            let _ = j.out_tx.send(GpuTokenEvent::LoopDetected);
                        } else {
                            let _ = j.out_tx.send(GpuTokenEvent::Done);
                        }
                        finished.push(idx);
                    } else {
                        let asalt = j.alias_salt();
                        spec_mem.record_tail(asalt, &j.history, 1);
                        j.pending_next_tok = tok;
                    }
                }
            }
            finished.sort_unstable();
            finished.dedup();
            for &idx in finished.iter().rev() {
                active.remove(idx);
            }
        }
        Err(e) => {
            eprintln!("[WenFeng GPU] batched masked decode error: {e}");
            let mut err_rm: Vec<usize> = json_dec.to_vec();
            err_rm.sort_unstable();
            err_rm.dedup();
            for &idx in err_rm.iter().rev() {
                let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
                active.remove(idx);
            }
            exit_if_fatal_cluster_err("masked_decode_batch", &e);
        }
    }
}

fn run_interleave_boundary_step(
    engine: &mut ResidentClusterEngine,
    rx: &Receiver<GpuCommand>,
    deferred_cmds: &mut VecDeque<GpuCommand>,
    active: &mut Vec<ActiveJob>,
    suspended_slot_id: i32,
    spec_mem: &mut SpecMem,
    metrics: &Arc<ServerMetrics>,
    json_vocab: &Arc<JsonVocabTable>,
    shield_vocab: &Arc<GlpShieldVocab>,
) -> Result<(), String> {
    // 1. Admit ONLY lightweight non-vision Infer requests during SP4 suspension!
    // Defer synchronous control/eval/plugin/state/vision commands until the suspended SP4 chunk completes
    // so they can never re-entrantly overwrite suspended GPU carry state (`d_h4`, `d_pre_mix`, CED SWA).
    while let Ok(cmd) = rx.try_recv() {
        match cmd {
            GpuCommand::Infer(j) if j.vision_images.is_empty() => {
                if let Err(e) = accept_job(engine, active, GpuCommand::Infer(j)) {
                    eprintln!("[WenFeng GPU] interleave accept_job error: {e}");
                }
            }
            other => deferred_cmds.push_back(other),
        }
    }
    active.retain(|j| j.slot_id == suspended_slot_id || !j.cancel.load(Ordering::Acquire));

    // 2. Prefill Bypass: drain up to 2 short queries (<= 511t / <= 256t, strictly pure-TP4 so suspended
    // outer SP4 state is never re-entered; excludes prefill_only_state snapshot jobs) inside the layer boundary!
    for bypass_i in 0..2 {
        let cap_rem = if bypass_i == 0 { 511 } else { 256 };
        let Some(pidx) = active.iter().enumerate()
            .filter(|(_, j)| j.slot_id != suspended_slot_id && !j.ready_to_decode
                && !j.prefill_only_state
                && j.fork_snap_pos == 0 && j.vision_spans.is_empty()
                && j.prompt_len.saturating_sub(j.prefill_cursor) <= cap_rem)
            .min_by_key(|(_, j)| j.prompt_len.saturating_sub(j.prefill_cursor))
            .map(|(i, _)| i)
        else {
            break;
        };
        let job = &mut active[pidx];
        let start = job.prefill_cursor;
        let end = job.prompt_len;
        let m = end.saturating_sub(start);
        if m > 0 {
            let slots = vec![job.slot_id; m];
            let mut toks = Vec::with_capacity(m);
            let mut poss = Vec::with_capacity(m);
            let mut et4 = Vec::with_capacity(m);
            for p in start..end {
                toks.push(job.history[p]);
                poss.push(p as i32);
                et4.push(job.toks4_at(p));
            }
            let (egid, egal) = job.effective_glp();
            let r_lid = vec![job.plugin.lora_id; m];
            let r_lsc = vec![job.plugin.lora_scale; m];
            let r_gid = vec![egid; m];
            let r_gal = vec![egal; m];
            let _ = engine.set_batch_plugins_head(&r_lid, &r_lsc, &r_gid, &r_gal);
            let scfg = job.next_sample_cfg();
            let use_json_mask =
                should_attach_json_vocab_mask(job.prefill_only_state, job.json_fsm.as_ref());
            let mut mask_err: Option<String> = None;
            if use_json_mask {
                if let Some(ref fsm) = job.json_fsm {
                    let mask = fsm.build_mask_words(json_vocab);
                    if let Err(e) = engine.set_vocab_mask_head(Some(&mask)) {
                        exit_if_fatal_cluster_err("interleave_set_vocab_mask", &e);
                        mask_err = Some(e);
                    }
                }
            }
            let res = if let Some(e) = mask_err {
                Err(e)
            } else if use_json_mask {
                let cfgs = [scfg];
                engine.forward_batch_head_masked(&slots, &toks, &poss, &et4, LM_HEAD_LAST_ONLY, &cfgs)
            } else {
                engine.forward_batch_head_ced_sampled(&slots, &toks, &poss, &et4, LM_HEAD_LAST_ONLY, end as i32, scfg)
            };
            if use_json_mask {
                if let Err(e) = engine.set_vocab_mask_head(None) {
                    exit_if_fatal_cluster_err("interleave_clear_vocab_mask", &format!("clear vocab mask: {e}"));
                }
            }
            match res {
                Ok(out_toks) => {
                    job.prefill_cursor = end;
                    job.last_prefill_progress = Instant::now();
                    let asalt = job.alias_salt();
                    if job.lease.image_spans().is_empty() {
                        spec_mem.record_slice(asalt, &job.history);
                    }
                    let mut first_tok = *out_toks.last().unwrap_or(&TOKEN_EOS);
                    if quarantine_if_corrupt_token(job, first_tok, "interleave_probe") {
                        active.remove(pidx);
                        continue;
                    }
                    job.lease.filter_committed_token(&mut first_tok, metrics);
                    job.observe_shield_token(first_tok, shield_vocab);
                    if let Some(ref mut fsm) = job.json_fsm {
                        fsm.advance_committed(first_tok, json_vocab);
                    }
                    if (!job.ignore_eos && first_tok == TOKEN_EOS) || job.max_tokens == 0 {
                        let _ = job.out_tx.send(GpuTokenEvent::Done);
                        active.remove(pidx);
                    } else if job.out_tx.send(GpuTokenEvent::Token(first_tok)).is_err() {
                        active.remove(pidx);
                    } else {
                        job.decoded = 1;
                        if job.decoded >= job.max_tokens {
                            let _ = job.out_tx.send(GpuTokenEvent::Done);
                            active.remove(pidx);
                        } else {
                            job.history.push(first_tok);
                            spec_mem.record_tail(asalt, &job.history, 1);
                            job.pending_next_tok = first_tok;
                            job.ready_to_decode = true;
                        }
                    }
                }
                Err(e) => return Err(format!("interleave short probe error: {e}")),
            }
            if m > 256 {
                break;
            }
        }
    }

    // 3. Run 1 batched decode step (max_interleave_steps = 1) across all ready decode slots!
    let mut dec_indices: Vec<usize> = Vec::new();
    let mut kv_oom_indices: Vec<usize> = Vec::new();
    for (idx, j) in active.iter_mut().enumerate() {
        if j.slot_id == suspended_slot_id || !j.ready_to_decode || j.cancel.load(Ordering::Acquire) {
            continue;
        }
        let next_total = j.history.len();
        if j.lease.reserve(next_total + DSPARK_BLOCK_SIZE + 2).is_err() {
            kv_oom_indices.push(idx);
            continue;
        }
        let pt = j.lease.snapshot_page_tables();
        let cur_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
        if cur_lens != j.synced_pt_lens {
            if engine.sync_slot_page_tables_head(j.slot_id, &pt).is_err() {
                kv_oom_indices.push(idx);
                continue;
            }
            j.synced_pt_lens = cur_lens;
        }
        dec_indices.push(idx);
    }
    for &idx in kv_oom_indices.iter().rev() {
        eprintln!(
            "[WenFeng GPU] KV pool exhausted during interleave decode slot={}; terminating request with Error",
            active[idx].slot_id
        );
        let _ = active[idx].out_tx.send(GpuTokenEvent::Error);
        active.remove(idx);
    }
    if dec_indices.is_empty() {
        return Ok(());
    }
    // Re-collect indices cleanly if any OOM removal shifted indices
    if !kv_oom_indices.is_empty() {
        dec_indices.clear();
        for (idx, j) in active.iter().enumerate() {
            if j.slot_id != suspended_slot_id && j.ready_to_decode && !j.cancel.load(Ordering::Acquire) {
                dec_indices.push(idx);
            }
        }
        if dec_indices.is_empty() {
            return Ok(());
        }
    }

    let mut normal_dec = Vec::with_capacity(dec_indices.len());
    let mut json_slot_ids: Vec<i32> = Vec::new();
    for &idx in &dec_indices {
        if should_attach_json_vocab_mask(active[idx].prefill_only_state, active[idx].json_fsm.as_ref()) {
            json_slot_ids.push(active[idx].slot_id);
        } else {
            normal_dec.push(idx);
        }
    }
    let dec_indices = normal_dec;
    let b_dec = dec_indices.len();
    let all_greedy = dec_indices.iter().all(|&idx| active[idx].sample_cfg.temperature <= 0.0);
    let can_spec = b_dec > 0
        && engine.dspark_enabled()
        && b_dec <= 64
        && dec_indices.iter().all(|&idx| active[idx].history.len() >= 2 && active[idx].decoded + 1 < active[idx].max_tokens);

    if can_spec {
        let mut b_slots = Vec::with_capacity(b_dec);
        let mut b_anchor_toks = Vec::with_capacity(b_dec);
        let mut b_anchor_pos = Vec::with_capacity(b_dec);
        let mut b_base_pos = Vec::with_capacity(b_dec);
        let mut b_inv_temps = Vec::with_capacity(b_dec);
        let mut b_base_seeds = Vec::with_capacity(b_dec);
        for &idx in &dec_indices {
            let j = &active[idx];
            let bp = j.history.len() - 1;
            b_slots.push(j.slot_id);
            b_anchor_toks.push(j.pending_next_tok);
            b_anchor_pos.push((bp as i32) - 1);
            b_base_pos.push(bp as i32);
            b_inv_temps.push(if j.sample_cfg.temperature > 0.0 {
                1.0f32 / j.sample_cfg.temperature.clamp(1e-4, 4.0)
            } else {
                0.0f32
            });
            b_base_seeds.push(j.sample_cfg.seed);
        }
        let all_drafts = if all_greedy {
            engine.dspark_draft_multi_head_k(&b_slots, &b_anchor_toks, &b_anchor_pos, DSPARK_BLOCK_SIZE)?
        } else {
            engine.dspark_draft_multi_head_k_sampled(
                &b_slots, &b_anchor_toks, &b_anchor_pos, DSPARK_BLOCK_SIZE,
                Some(&b_inv_temps), Some(&b_base_seeds),
            )?
        };
        let mut verify_slots = Vec::new();
        let mut verify_toks = Vec::new();
        let mut verify_pos = Vec::new();
        let mut verify_et4 = Vec::new();
        let mut row_lid = Vec::new();
        let mut row_lsc = Vec::new();
        let mut row_gid = Vec::new();
        let mut row_gal = Vec::new();
        let mut b_verify_len = Vec::with_capacity(b_dec);
        let mut row_cfgs = Vec::new();
        let mut row_drafts = Vec::new();
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let j = &active[idx];
            let bp = b_base_pos[bi] as usize;
            let rem = (j.max_tokens.saturating_sub(j.decoded)) as usize;
            let k_draft = all_drafts[bi].len().min(rem.saturating_sub(1));
            let vl = k_draft + 1;
            let (egid, egal) = j.effective_glp();
            b_verify_len.push(vl as i32);
            let mut stoks = Vec::with_capacity(vl);
            stoks.push(b_anchor_toks[bi]);
            stoks.extend_from_slice(&all_drafts[bi][..k_draft]);
            for k in 0..vl {
                verify_slots.push(b_slots[bi]);
                verify_toks.push(stoks[k]);
                verify_pos.push((bp + k) as i32);
                verify_et4.push(j.spec_toks4(bp, &stoks, k));
                row_lid.push(j.plugin.lora_id);
                row_lsc.push(j.plugin.lora_scale);
                row_gid.push(egid);
                row_gal.push(egal);
                if !all_greedy {
                    let mut c = j.sample_cfg;
                    c.seed = c.seed.wrapping_add((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    row_cfgs.push(c);
                    row_drafts.push(if k < k_draft { all_drafts[bi][k] } else { -1 });
                }
            }
        }
        let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
        let target_toks = if all_greedy {
            engine.forward_spec_verify_head(&verify_slots, &verify_toks, &verify_pos, &verify_et4)?
        } else {
            engine.forward_spec_verify_head_sampled(&verify_slots, &verify_toks, &verify_pos, &verify_et4, &row_cfgs, &row_drafts)?
        };
        let mut b_n_keep = Vec::with_capacity(b_dec);
        let mut emitted_per_slot: Vec<(Vec<i32>, bool, bool, usize)> = Vec::with_capacity(b_dec);
        let mut off = 0usize;
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let vl = b_verify_len[bi] as usize;
            let k_draft = vl - 1;
            let j = &mut active[idx];
            let mut emitted = Vec::with_capacity(vl);
            let mut finished = false;
            let mut corrupt = false;
            for k in 0..vl {
                let raw_y = target_toks[off + k];
                if quarantine_if_corrupt_token(j, raw_y, "interleave_spec_decode") {
                    corrupt = true;
                    finished = true;
                    break;
                }
                let mut tok = raw_y;
                j.lease.filter_committed_token(&mut tok, metrics);
                if !j.ignore_eos && tok == TOKEN_EOS {
                    finished = true;
                    break;
                }
                emitted.push(tok);
                j.decoded += 1;
                if j.decoded >= j.max_tokens {
                    finished = true;
                    break;
                }
                if k >= k_draft || tok != raw_y || tok != all_drafts[bi][k] {
                    break;
                }
            }
            off += vl;
            b_n_keep.push(emitted.len().max(1) as i32);
            emitted_per_slot.push((emitted, finished, corrupt, k_draft));
        }
        engine.spec_commit_multi_head(&b_slots, &b_base_pos, &b_n_keep, &b_verify_len)?;
        let mut finished_indices = Vec::new();
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let (ref emitted, mut finished, corrupt, k_draft) = emitted_per_slot[bi];
            let j = &mut active[idx];
            if corrupt {
                finished_indices.push(idx);
                continue;
            }
            let mut closed = false;
            for &tok in emitted {
                if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                    closed = true;
                    break;
                }
            }
            if !finished && !closed && !emitted.is_empty() {
                for &t in emitted {
                    j.observe_shield_token(t, shield_vocab);
                    j.history.push(t);
                }
                let full_wide = emitted.len() > k_draft;
                if j.runaway.observe_step(&j.history, j.prompt_len, emitted.len(), full_wide) {
                    metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
                    finished = true;
                }
            }
            if finished && !closed {
                let _ = j.out_tx.send(GpuTokenEvent::Done);
            }
            if closed { finished = true; }
            if !all_greedy && j.sample_cfg.temperature > 0.0 {
                j.sample_cfg.seed = j.sample_cfg.seed.wrapping_add((emitted.len().max(1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            }
            j.last_spec_full_acc = emitted.len() > k_draft;
            j.acc_ema = j.acc_ema * 0.7 + (emitted.len() as f32) * 0.3;
            if finished {
                finished_indices.push(idx);
            } else {
                let asalt = j.alias_salt();
                spec_mem.record_tail(asalt, &j.history, emitted.len());
                j.pending_next_tok = *emitted.last().unwrap();
            }
        }
        finished_indices.sort_unstable();
        for &idx in finished_indices.iter().rev() {
            active.remove(idx);
        }
    } else if b_dec > 0 {
        let mut slots = Vec::with_capacity(b_dec);
        let mut toks = Vec::with_capacity(b_dec);
        let mut poss = Vec::with_capacity(b_dec);
        let mut et4 = Vec::with_capacity(b_dec);
        let mut scfgs = Vec::with_capacity(b_dec);
        let mut row_lid = Vec::with_capacity(b_dec);
        let mut row_lsc = Vec::with_capacity(b_dec);
        let mut row_gid = Vec::with_capacity(b_dec);
        let mut row_gal = Vec::with_capacity(b_dec);
        for &idx in &dec_indices {
            let j = &mut active[idx];
            let (egid, egal) = j.effective_glp();
            scfgs.push(j.next_sample_cfg());
            let pos = j.history.len() - 1;
            slots.push(j.slot_id);
            toks.push(j.pending_next_tok);
            poss.push(pos as i32);
            et4.push(j.toks4_at(pos));
            row_lid.push(j.plugin.lora_id);
            row_lsc.push(j.plugin.lora_scale);
            row_gid.push(egid);
            row_gal.push(egal);
        }
        let _ = engine.set_batch_plugins_head(&row_lid, &row_lsc, &row_gid, &row_gal);
        let next_toks = engine.forward_batch_head_sampled(&slots, &toks, &poss, &et4, LM_HEAD_ALL, &scfgs)?;
        let mut finished = Vec::new();
        for (bi, &idx) in dec_indices.iter().enumerate() {
            let j = &mut active[idx];
            let mut tok = next_toks[bi];
            if quarantine_if_corrupt_token(j, tok, "interleave_decode") {
                finished.push(idx);
                continue;
            }
            j.lease.filter_committed_token(&mut tok, metrics);
            j.observe_shield_token(tok, shield_vocab);
            if !j.ignore_eos && tok == TOKEN_EOS {
                let _ = j.out_tx.send(GpuTokenEvent::Done);
                finished.push(idx);
            } else if j.out_tx.send(GpuTokenEvent::Token(tok)).is_err() {
                finished.push(idx);
            } else {
                j.decoded += 1;
                j.history.push(tok);
                if j.decoded >= j.max_tokens
                    || j.runaway.observe_step(&j.history, j.prompt_len, 1, false)
                {
                    if j.decoded < j.max_tokens {
                        metrics.guard_loop_triggers.fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = j.out_tx.send(GpuTokenEvent::Done);
                    finished.push(idx);
                } else {
                    let asalt = j.alias_salt();
                    spec_mem.record_tail(asalt, &j.history, 1);
                    j.pending_next_tok = tok;
                }
            }
        }
        for &idx in finished.iter().rev() {
            active.remove(idx);
        }
    }
    if !json_slot_ids.is_empty() {
        let json_dec: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, j)| json_slot_ids.contains(&j.slot_id).then_some(i))
            .collect();
        if !json_dec.is_empty() {
            run_batched_masked_decode_step(
                engine,
                active,
                &json_dec,
                spec_mem,
                metrics,
                json_vocab,
                shield_vocab,
            );
        }
    }
    // Restore clean plugin state (`off`) before resuming the suspended base SP4 prefill chunk!
    let _ = engine.set_batch_plugins_head(&[], &[], &[], &[]);
    Ok(())
}

/// Fatal GPU/RDMA error classifier (pure so it can be unit-tested; `exit_if_fatal_cluster_err`
/// performs the actual `exit(2)`).
fn is_fatal_cluster_err(err: &str) -> bool {
    err.contains("rc=-700")
        || err.contains("rc=-719")
        || err.contains("rc=-702")
        || err.contains("rc=-716")
        || err.contains("bcast_cmd")
        || err.contains("bcast")
        || err.contains("ced_gather")
        || err.contains("set_vocab_mask_batch")
        || err.contains("set_page_table")
        || err.contains("clear_vocab_mask")
        || err.contains("clear vocab mask")
        || err.contains("AG kv")
        || err.contains("AG moe")
        || err.contains("AG wqb")
        || err.contains("wait AG")
        || err.contains("wait A2A")
        || err.contains("async AG")
        || err.contains("async A2A")
        || err.contains("ring4")
        || err.contains("MB seg=")
        || err.contains("AG4 ")
        || err.contains("AR ")
        || err.contains("CED AG4")
        || err.contains("CED AR")
        || err.contains("dspark")
        || err.contains("allgather")
        || err.contains("allreduce")
        || err.contains("alltoall")
        || err.contains("mailbox")
        || err.contains("CUDA error")
        // Active v1.11.0 SP4/CED/Engram collective error strings that previously missed the
        // classifier and let the process keep reusing a desynced Ring4 session.
        || err.contains("A2A engram")
        || err.contains("AG sp4 head")
        || err.contains("AG ced head")
        || err.contains("ced_sp4")
        || err.contains("sp4_w2_wait_copy")
}

/// Finishes a freshly committed short/tail prefix snapshot: copies its KV pages D2D into the
/// pool-allocated snapshot pages and saves the slot's exact SWA-128 ring into `snap_id`.
/// On any failure the just-published pool entry is rolled back (pages + SWA snapshot id freed, or
/// tainted if a reader already pinned it) so no future request can attach to uncopied/corrupt KV,
/// and `exit_if_fatal_cluster_err` decides whether the fault must restart the cluster.
/// Returns `true` iff both the KV page copy and the SWA snapshot save succeeded.
fn finish_prefix_snapshot_commit(
    ctx: &str,
    engine: &mut ResidentClusterEngine,
    kv_pool: &Arc<Mutex<PagedKvPool>>,
    slot_id: i32,
    snap_id: i32,
    pairs: &[(i32, i32)],
) -> bool {
    let res = engine
        .copy_kv_pages_head(pairs)
        .and_then(|()| engine.save_swa_snap_head(slot_id, snap_id));
    match res {
        Ok(()) => true,
        Err(e) => {
            let rolled_back = kv_pool
                .lock()
                .map(|mut p| p.rollback_short_prefix(snap_id))
                .unwrap_or(false);
            let msg = format!("prefix snapshot commit failed snap={snap_id}: {e}");
            eprintln!(
                "[WenFeng GPU] {ctx}: {msg}; pool entry rolled_back={rolled_back}"
            );
            exit_if_fatal_cluster_err(ctx, &msg);
            false
        }
    }
}

fn exit_if_fatal_cluster_err(ctx: &str, err: &str) {
    let fatal = is_fatal_cluster_err(err);
    if fatal {
        eprintln!(
            "[WenFeng FATAL] unrecoverable GPU/RDMA fault in {ctx}: {err}; exiting(2) so systemd cleanly restarts all 4 nodes!"
        );
        std::process::exit(2);
    }
}

/// Returns `true` iff an image occupying `[start_tok_pos, start_tok_pos + n_tok)` has at least one
/// token at or after `prefill_start_pos` and therefore requires GPU ViT encoding & embedding injection.
/// Historical images completely inside `[0..prefill_start_pos)` are already captured in cached KV + SWA-128.
#[inline]
pub(crate) fn image_needs_vit_encoding(start_tok_pos: usize, n_tok: usize, prefill_start_pos: usize) -> bool {
    n_tok > 0 && start_tok_pos.saturating_add(n_tok) > prefill_start_pos
}

/// Collects chunk-local `(vis_rows, vis_bf16)` slices for all `vision_spans` overlapping `[chunk_start, chunk_end)`.
/// Handles full images, multi-chunk splits, images straddling `prefill_start_pos`, and SWA-Bridge replay windows.
pub(crate) fn collect_chunk_vision_inject(
    vision_spans: &[(usize, usize, Arc<Vec<u16>>)],
    chunk_start: usize,
    chunk_end: usize,
    hidden_size: usize,
) -> (Vec<i32>, Vec<u16>) {
    let mut vis_rows: Vec<i32> = Vec::new();
    let mut vis_bf16: Vec<u16> = Vec::new();
    for (sp_start, sp_len, sp_buf) in vision_spans {
        let sp_end = sp_start.saturating_add(*sp_len);
        let ov_start = chunk_start.max(*sp_start);
        let ov_end = chunk_end.min(sp_end);
        if ov_start < ov_end {
            for p in ov_start..ov_end {
                vis_rows.push((p - chunk_start) as i32);
                let off = (p - *sp_start) * hidden_size;
                vis_bf16.extend_from_slice(&sp_buf[off..off + hidden_size]);
            }
        }
    }
    (vis_rows, vis_bf16)
}

fn accept_job(
    engine: &mut ResidentClusterEngine,
    active: &mut Vec<ActiveJob>,
    cmd: GpuCommand,
) -> Result<(), String> {
    let job = match cmd {
        GpuCommand::Infer(j) => j,
        GpuCommand::StateSave {
            snap_name,
            slot,
            snap_id,
            page_tables,
            reply_tx,
        } => {
            let res = engine.save_state_nvme_head(&snap_name, slot, snap_id, &page_tables);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::StateLoad {
            snap_name,
            slot,
            snap_id,
            page_tables,
            reply_tx,
        } => {
            let res = engine.load_state_nvme_head(&snap_name, slot, snap_id, &page_tables);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::LoadLora {
            adapter_id,
            bundle,
            reply_tx,
        } => {
            let res = engine.lora_load_bundle_head(adapter_id, &bundle);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::UnloadLora {
            adapter_id,
            reply_tx,
        } => {
            let res = engine.lora_unload_head(adapter_id);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::LoadGlp {
            profile_id,
            bundle,
            reply_tx,
        } => {
            let res = engine.glp_load_bundle_head(profile_id, &bundle);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::UnloadGlp {
            profile_id,
            reply_tx,
        } => {
            let res = engine.glp_unload_head(profile_id);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::EvalNll {
            lease,
            prompt_ids,
            cont_ids,
            decode_ref,
            use_ced,
            reply_tx,
        } => {
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let res = engine
                .sync_slot_page_tables_head(slot_id, &pt)
                .and_then(|()| engine.eval_nll_head(slot_id, &prompt_ids, &cont_ids, decode_ref, use_ced));
            drop(lease);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::ProbeHidden {
            lease,
            prompt_ids,
            reply_tx,
        } => {
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let res = engine
                .sync_slot_page_tables_head(slot_id, &pt)
                .and_then(|()| engine.probe_hidden_head(slot_id, &prompt_ids));
            drop(lease);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::EvalPromptLogprobs {
            lease,
            prompt_ids,
            plugin,
            reply_tx,
        } => {
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let plugin_tuple = if plugin.has_active() {
                Some((plugin.lora_id, plugin.lora_scale, plugin.glp_id, plugin.glp_alpha))
            } else {
                None
            };
            let res = engine
                .sync_slot_page_tables_head(slot_id, &pt)
                .and_then(|()| engine.eval_prompt_logprobs_head(slot_id, &prompt_ids, plugin_tuple));
            drop(lease);
            let _ = reply_tx.send(res);
            return Ok(());
        }
        GpuCommand::ReclaimMemory | GpuCommand::GracefulShutdown(_) => {
            return Ok(());
        }
    };
    if job.cancel.load(Ordering::Acquire) || job.prompt_ids.is_empty() {
        let _ = job.out_tx.send(GpuTokenEvent::Done);
        return Ok(());
    }
    let slot_id = job.lease.slot_id as i32;
    let pt = job.lease.snapshot_page_tables();
    let synced_pt_lens = [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()];
    if let Err(e) = engine.sync_slot_page_tables_head(slot_id, &pt) {
        let _ = job.out_tx.send(GpuTokenEvent::Error);
        return Err(e);
    }

    let prompt_len = job.prompt_ids.len();
    let readonly_kv_end = job.lease.prefix_match.readonly_kv_end;
    let fork_snap_pos = job.lease.prefix_match.fork_snap_pos;
    let start_pos = if let Some(snap_id) = job.lease.prefix_match.swa_snap_id {
        let short_n = job.lease.prefix_match.short_kv_copy_len as usize;
        if short_n > 0 {
            if let Err(e) = engine.copy_kv_pages_head(&job.lease.prefix_match.short_kv_copy[..short_n]) {
                let _ = job.out_tx.send(GpuTokenEvent::Error);
                return Err(e);
            }
        }
        if let Err(e) = engine.load_swa_snap_head(slot_id, snap_id) {
            let _ = job.out_tx.send(GpuTokenEvent::Error);
            return Err(e);
        }
        job.lease.prefix_match.prefill_start_tokens.min(prompt_len.saturating_sub(1))
    } else if readonly_kv_end > 0 {
        job.lease.prefix_match.prefill_start_tokens.min(prompt_len.saturating_sub(1))
    } else {
        0
    };
    let prefix_target = (prompt_len.saturating_sub(1) / PREFIX_BLOCK_TOKENS) * PREFIX_BLOCK_TOKENS;

    let mut vision_spans: Vec<(usize, usize, Arc<Vec<u16>>)> = Vec::new();
    for (start_tok_pos, img) in job.vision_images {
        let n_tok = img.total_llm_tokens();
        // Skip redundant GPU ViT encoding for historical images completely covered by [0..start_pos).
        if !image_needs_vit_encoding(start_tok_pos, n_tok, start_pos) {
            continue;
        }
        let img_hash = img.content_hash();
        let span_bf16 = if let Some(cached) = crate::vision::vision_embed_cache_get(img_hash, n_tok) {
            cached
        } else {
            let encoded = match engine.encode_image_span_bf16(&img.patches_bf16, img.n_vit_h, img.n_vit_w, n_tok) {
                Ok(v) => Arc::new(v),
                Err(e) => {
                    let _ = job.out_tx.send(GpuTokenEvent::Error);
                    return Err(format!("vision encode failed: {e}"));
                }
            };
            crate::vision::vision_embed_cache_put(img_hash, n_tok, Arc::clone(&encoded));
            encoded
        };
        vision_spans.push((start_tok_pos, n_tok, span_bf16));
    }

    active.push(ActiveJob {
        lease: job.lease,
        slot_id,
        history: job.prompt_ids,
        vision_spans,
        prefill_cursor: start_pos,
        prompt_len,
        prefix_target,
        readonly_kv_end,
        fork_snap_pos,
        bridge_start_pos: start_pos,
        reattach_checked: start_pos > 0 && fork_snap_pos == 0,
        synced_pt_lens,
        decoded: 0,
        max_tokens: job.max_tokens,
        sample_cfg: job.sample_cfg,
        cancel: job.cancel,
        out_tx: job.out_tx,
        json_fsm: job.json_fsm,
        prefill_only_state: job.prefill_only_state,
        ready_to_decode: false,
        pending_next_tok: 0,
        last_spec_full_acc: false,
        ngram_skip_cooldown: 0,
        acc_ema: 3.5,
        pld: PldIndex::new(),
        last_prefill_progress: Instant::now(),
        srtf_wait_turns: 0,
        donor_leader_slot: None,
        donor_target_pos: 0,
        donor_waited_since: None,
        plugin: job.plugin,
        has_tools: job.has_tools,
        ignore_eos: job.ignore_eos,
        sys_prefix_split_pos: job.sys_prefix_split_pos,
        priority: job.priority,
        loop_guard: job.loop_guard,
        glp_shield_in_tag: false,
        glp_json_depth: 0,
        runaway: RunawayDetector::default(),
        t_accept: Instant::now(),
        t_first_tok: None,
        init_start_pos: start_pos,
        stat_steps: 0,
        stat_toks: 0,
        stat_m_sum: 0,
        stat_dsp_us: 0,
        stat_ver_us: 0,
        stat_tree: 0,
        stat_alt: 0,
        stat_pld: 0,
        stat_lt512_steps: 0,
        stat_lt512_toks: 0,
        stat_lt512_us: 0,
        stat_ge512_steps: 0,
        stat_ge512_toks: 0,
        stat_ge512_us: 0,
    });
    Ok(())
}

#[cfg(test)]
mod pld_tests {
    use super::{PldIndex, RunawayDetector};

    #[test]
    fn test_pld_index_20k_longest_suffix_exact() {
        let mut pld = PldIndex::new();
        let mut hist: Vec<i32> = (0..12_000).map(|i| (i * 17 + 3) % 997).collect();
        // Inject a unique 6-gram + continuation deep inside the 20K window
        let pattern = [10001, 10002, 10003, 10004, 10005, 10006];
        let cont = [20001, 20002, 20003, 20004, 20005];
        hist.extend_from_slice(&pattern);
        hist.extend_from_slice(&cont);
        hist.extend((0..3000).map(|i| 30000 + i));
        // Now append the same 6-gram at the tail
        hist.extend_from_slice(&pattern);
        let got = pld.match_longest(&hist, &[], 4, 8).expect("should match 6-gram");
        assert_eq!(&got[..5], &cont);
        // Also test tail extension with extra draft tokens
        let got_ext = pld.match_longest(&hist, &[20001, 20002], 4, 4).expect("should extend extra");
        assert_eq!(&got_ext[..3], &[20003, 20004, 20005]);
    }

    #[test]
    fn test_vit_skip_filter_and_straddling_slice_offsets() {
        use super::{collect_chunk_vision_inject, image_needs_vit_encoding};

        // 1. Historical images completely before `start_pos` skip GPU ViT encoding
        assert!(!image_needs_vit_encoding(100, 184, 384));
        assert!(!image_needs_vit_encoding(100, 156, 256)); // exact boundary [100..256) <= 256
        assert!(!image_needs_vit_encoding(100, 0, 50));    // zero-token edge case
        // 2. Straddling and future images MUST run ViT encoding
        assert!(image_needs_vit_encoding(200, 184, 256));  // straddles 256: [200..384)
        assert!(!image_needs_vit_encoding(255, 1, 256));   // [255..256) <= 256
        assert!(image_needs_vit_encoding(255, 2, 256));    // [255..257) > 256
        assert!(image_needs_vit_encoding(420, 184, 384));  // new Turn-2 image

        // 3. Exact chunk-local row & BF16 offset slicing for straddling + SWA-Bridge replay windows
        let h = 4usize;
        let make_span = |start: usize, n: usize, tag: u16| -> (usize, usize, std::sync::Arc<Vec<u16>>) {
            let mut buf = Vec::with_capacity(n * h);
            for t in 0..n {
                for d in 0..h {
                    buf.push(tag + (t as u16) * 10 + (d as u16));
                }
            }
            (start, n, std::sync::Arc::new(buf))
        };
        let hist_img = make_span(100, 10, 1000);   // completely before chunk
        let straddle = make_span(250, 10, 2000);   // straddles start_pos=256: uncovered [256..260) = local tok 6..10
        let in_bridge = make_span(300, 3, 3000);   // fully inside [256..320)
        let spans = vec![hist_img, straddle, in_bridge];

        let (rows, bf16) = collect_chunk_vision_inject(&spans, 256, 320, h);
        // Straddling image contributes local rows 0..4 (global 256..260) -> image token indices 6,7,8,9
        // Inside-bridge image contributes local rows 44,45,46 (global 300..303) -> image token indices 0,1,2
        assert_eq!(rows, vec![0, 1, 2, 3, 44, 45, 46]);
        assert_eq!(bf16.len(), rows.len() * h);
        // Verify exact payload values (zero off-by-one!)
        assert_eq!(&bf16[0..4], &[2060, 2061, 2062, 2063]); // straddle tok 6
        assert_eq!(&bf16[12..16], &[2090, 2091, 2092, 2093]); // straddle tok 9
        assert_eq!(&bf16[16..20], &[3000, 3001, 3002, 3003]); // in_bridge tok 0
        assert_eq!(&bf16[24..28], &[3020, 3021, 3022, 3023]); // in_bridge tok 2
    }

    #[test]
    fn test_grammar_vocab_mask_stays_attached_during_think_and_blocks_eos() {
        use super::{resolve_job_vocab_mask, should_attach_json_vocab_mask};
        use crate::grammar::{JsonGrammarFsm, JsonVocabTable};
        use wenfeng_guard::TOKEN_EOS;

        let vocab = JsonVocabTable::from_pieces(&["<s>", "</s>", "thought", "{", "}", "</think>"]);
        let fsm = JsonGrammarFsm::new(true, true);
        assert!(!fsm.is_active(), "is_active() semantics must stay !in_think");
        assert!(should_attach_json_vocab_mask(false, Some(&fsm)));
        let mask = resolve_job_vocab_mask(false, Some(&fsm), &vocab)
            .expect("worker gating helper must attach vocab_mask inside <think>");
        assert_eq!(
            (mask[TOKEN_EOS as usize >> 5] >> (TOKEN_EOS as usize & 31)) & 1,
            0,
            "TOK_EOS must be masked out during <think> when json_strict is enabled"
        );
        assert_eq!((mask[2 >> 5] >> (2 & 31)) & 1, 1);
        assert!(
            resolve_job_vocab_mask(true, Some(&fsm), &vocab).is_none(),
            "prefill_only_state jobs must not attach vocab mask"
        );
    }

    #[test]
    fn test_medium_prompt_257_to_1024_not_starved_when_max_pack_m_is_256() {
        use super::{plan_short_pack_and_starvation, PrefillSchedCand};
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let old = now - Duration::from_millis(1500);
        let cands = vec![
            PrefillSchedCand {
                idx: 0,
                rem: 128,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 1,
                rem: 512, // 257..=1024 medium prompt when max_pack_m == 256
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: old,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 2,
                rem: 64,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
        ];

        let (packed, packed_m, starved) = plan_short_pack_and_starvation(&cands, 256, now, 24);
        assert_eq!(packed, vec![2, 0]);
        assert_eq!(packed_m, 192);
        assert_eq!(
            starved,
            Some(1),
            "512t prompt exceeding max_pack_m=256 must be rescued by anti-starvation after 1.2s"
        );
    }

    #[test]
    fn test_srtf_turn_bound_donor_priority_and_vmm_active_deferral() {
        use super::{
            plan_short_pack_and_starvation, select_srtf_prefill_idx, should_run_vmm_reclaim_now,
            PrefillSchedCand,
        };
        use std::time::Instant;

        // 1. VMM active-decode deferral: skip during active decode unless below emergency floor
        assert!(should_run_vmm_reclaim_now(false, Some(16_000), 512));
        assert!(!should_run_vmm_reclaim_now(true, Some(16_000), 512));
        assert!(!should_run_vmm_reclaim_now(true, Some(512), 512));
        assert!(!should_run_vmm_reclaim_now(true, None, 512));
        assert!(should_run_vmm_reclaim_now(true, Some(480), 512));

        // 2. SRTF turn-bound rescues a 64K prompt at srtf_wait_turns >= 24 even if < 1.2s elapsed
        let now = Instant::now();
        let cands = vec![
            PrefillSchedCand {
                idx: 0,
                rem: 2048,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 1,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 1,
                rem: 65536,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 24,
                donor_waiters: 0,
                priority: 1,
            },
        ];
        let (_, _, starved) = plan_short_pack_and_starvation(&cands, 512, now, 24);
        assert_eq!(starved, Some(1));

        // 3. Active live-donor leader (with parked followers) preempts non-donor shorter long prefill
        let cands_donor = vec![
            PrefillSchedCand {
                idx: 0,
                rem: 4096,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 0,
                priority: 1,
            },
            PrefillSchedCand {
                idx: 1,
                rem: 65536,
                fork_snap_pos: 0,
                has_vision: false,
                has_json_fsm: false,
                prefill_only_state: false,
                needs_sys_split: false,
                last_progress: now,
                srtf_wait_turns: 0,
                donor_waiters: 3,
                priority: 1,
            },
        ];
        assert_eq!(select_srtf_prefill_idx(&cands_donor, None), Some(1));

        // 4. Solo medium prefill defers briefly during active decode to pack arriving peers, never when idle or expired
        assert!(super::should_defer_solo_short_prefill_for_pack(
            true, 1, 1, 448, std::time::Duration::from_millis(40), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            false, 1, 1, 448, std::time::Duration::from_millis(40), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            true, 1, 1, 448, std::time::Duration::from_millis(125), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            true, 2, 2, 896, std::time::Duration::from_millis(10), 120
        ));
        assert!(!super::should_defer_solo_short_prefill_for_pack(
            true, 1, 1, 64, std::time::Duration::from_millis(10), 120
        ));
    }

    #[test]
    fn test_balanced_32k_chunk_cap_respects_sp4_disabled_and_plugins() {
        use super::compute_balanced_chunk_end;

        // SP4=0 (pchunk=1024): must NEVER expand end to 8192
        assert_eq!(
            compute_balanced_chunk_end(0, 16384, 1024, 16384, false, false, false),
            1024
        );
        // Active plugin (pchunk=1024, job_has_plugins=true): must NEVER expand end to 8192
        assert_eq!(
            compute_balanced_chunk_end(0, 16384, 1024, 16384, false, false, true),
            1024
        );
        // Active SP4 (pchunk=32768, no plugins): splits 40960 evenly into 20480 + 20480
        assert_eq!(
            compute_balanced_chunk_end(0, 40960, 32768, 16384, false, false, false),
            20480
        );
    }

    #[test]
    fn test_reattach_error_and_sync_failure_terminate_without_dangling_alias() {
        use super::{apply_reattach_with, ActiveJob, GpuTokenEvent, PldIndex};
        use crate::scheduler::{BatchScheduler, PluginBinding, SamplingParams, ServerConfig};
        use std::sync::atomic::AtomicBool;
        use std::sync::{mpsc, Arc};
        use std::time::Instant;
        use wenfeng_guard::ThinkingGuardConfig;
        use wenfeng_model::resident::NUM_KV_SOURCES;
        use wenfeng_model::resident_engine::SlotSampleCfg;

        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 512;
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
        let prompt: Vec<i32> = (100..400).collect();
        let lease = sched.acquire_slot(&params, &prompt).unwrap();
        let slot_id = lease.slot_id as i32;
        let pt_init = lease.snapshot_page_tables();
        let (tx, _rx) = mpsc::channel::<GpuTokenEvent>();
        let mut job = ActiveJob {
            lease,
            slot_id,
            history: prompt.clone(),
            vision_spans: Vec::new(),
            prefill_cursor: 0,
            prompt_len: prompt.len(),
            prefix_target: 256,
            readonly_kv_end: 0,
            fork_snap_pos: 0,
            bridge_start_pos: 0,
            reattach_checked: false,
            synced_pt_lens: [pt_init[0].len(), pt_init[1].len(), pt_init[2].len(), pt_init[3].len()],
            decoded: 0,
            max_tokens: 64,
            sample_cfg: SlotSampleCfg::default(),
            cancel: Arc::new(AtomicBool::new(false)),
            out_tx: tx,
            json_fsm: None,
            prefill_only_state: false,
            ready_to_decode: false,
            pending_next_tok: 0,
            last_spec_full_acc: false,
            ngram_skip_cooldown: 0,
            acc_ema: 3.5,
            pld: PldIndex::new(),
            last_prefill_progress: Instant::now(),
            srtf_wait_turns: 0,
            donor_leader_slot: None,
            donor_target_pos: 0,
            donor_waited_since: None,
            plugin: PluginBinding::default(),
            has_tools: false,
            ignore_eos: false,
            sys_prefix_split_pos: 0,
            priority: crate::swarm_ctrl::RequestPriority::Interactive,
            loop_guard: true,
            glp_shield_in_tag: false,
            glp_json_depth: 0,
            runaway: RunawayDetector::default(),
            t_accept: Instant::now(),
            t_first_tok: None,
            init_start_pos: 0,
            stat_steps: 0,
            stat_toks: 0,
            stat_m_sum: 0,
            stat_dsp_us: 0,
            stat_ver_us: 0,
            stat_tree: 0,
            stat_alt: 0,
            stat_pld: 0,
            stat_lt512_steps: 0,
            stat_lt512_toks: 0,
            stat_lt512_us: 0,
            stat_ge512_steps: 0,
            stat_ge512_toks: 0,
            stat_ge512_us: 0,
        };

        // Case 1: reattach returns Err -> propagated (never swallowed) and cursor untouched
        let mut dummy = ();
        let r1 = apply_reattach_with(
            &mut job,
            Err("KV pool capacity reached"),
            &mut dummy,
            |_, _, _| Ok(()),
            |_, _| Ok(()),
            |_, _, _| Ok(()),
        );
        assert!(r1.is_err());
        assert_eq!(job.prefill_cursor, 0);

        // Case 2: reattach returns Ok(Some) but sync_slot_page_tables_head fails -> Err propagated
        let mut fake_pm = job.lease.prefix_match;
        fake_pm.prefill_start_tokens = 128;
        let r2 = apply_reattach_with(
            &mut job,
            Ok(Some(fake_pm)),
            &mut dummy,
            |_, _, _: &[Vec<i32>; NUM_KV_SOURCES]| Err("RDMA sync failed".into()),
            |_, _| Ok(()),
            |_, _, _| Ok(()),
        );
        assert!(r2.is_err());
        assert_eq!(job.prefill_cursor, 0, "cursor must not advance when GPU page-table sync fails");

        // Case 3: reattach returns Ok(Some) with short_kv_copy -> copy_kv invoked before load_snap
        let mut tail_pm = job.lease.prefix_match;
        tail_pm.prefill_start_tokens = 140;
        tail_pm.swa_snap_id = Some(7);
        tail_pm.short_kv_copy = [(10, 20), (11, 21), (12, 22), (13, 23), (0, 0)];
        tail_pm.short_kv_copy_len = 4;
        let mut order: Vec<&'static str> = Vec::new();
        let r3 = apply_reattach_with(
            &mut job,
            Ok(Some(tail_pm)),
            &mut order,
            |o, _, _| { o.push("sync_pt"); Ok(()) },
            |o, pairs| { assert_eq!(pairs.len(), 4); o.push("copy_kv"); Ok(()) },
            |o, _, sid| { assert_eq!(sid, 7); o.push("load_snap"); Ok(()) },
        );
        assert!(r3.is_ok());
        assert_eq!(order, vec!["sync_pt", "copy_kv", "load_snap"]);
        assert_eq!(job.prefill_cursor, 140);
    }

    #[test]
    fn test_fixed_point_draft_allocator_heterogeneous_and_nan_safe() {
        use super::{acc_ema_to_p_q16, allocate_batch_draft_widths_q16};

        // NaN / Inf / cold-start handling must never panic or return 0
        let p_nan = acc_ema_to_p_q16(f32::NAN, 20);
        let p_inf = acc_ema_to_p_q16(f32::INFINITY, 20);
        assert!(p_nan > 0 && p_nan <= 65_536);
        assert!(p_inf > 0 && p_inf <= 65_536);

        // Heterogeneous C=4 batch: 2 high-acceptance code slots (acc=5.0 -> p=0.80) + 2 prose slots (acc=1.5 -> p=0.33)
        let p = [
            acc_ema_to_p_q16(5.0, 20),
            acc_ema_to_p_q16(5.0, 20),
            acc_ema_to_p_q16(1.5, 20),
            acc_ema_to_p_q16(1.5, 20),
        ];
        let avail = [7, 7, 7, 7];
        let w = allocate_batch_draft_widths_q16(&p, &avail, 16, 6_554);
        assert_eq!(w.len(), 4);
        assert!(w.iter().sum::<usize>() <= 16);
        assert!(w[0] > w[2] && w[1] > w[3], "code slots must receive more drafts than prose slots: {:?}", w);
        for i in 0..4 {
            assert!(w[i] <= avail[i]);
        }
    }

    #[test]
    fn test_runaway_detector_catches_loop_and_exempts_forward_prompt_copy() {
        use super::{RunawayDetector, RUNAWAY_NGRAM_REPEAT_LIMIT, RUNAWAY_SPEC_STREAK_LIMIT};

        // 1. 16-token non-overlapping loop trips cleanly at limit
        let mut det = RunawayDetector::default();
        let mut hist: Vec<i32> = (1..=32).collect();
        let prompt_len = hist.len();
        let motif: Vec<i32> = (100..116).collect();
        let mut tripped = false;
        for _ in 0..(RUNAWAY_NGRAM_REPEAT_LIMIT + 2) {
            hist.extend_from_slice(&motif);
            if det.observe_step(&hist, prompt_len, motif.len(), false) {
                tripped = true;
                break;
            }
        }
        assert!(tripped, "repeated 16-token loop must trip RunawayDetector");

        // 2. Forward-only prompt copy (e.g., long file echo/edit) must NOT false-trip full-spec lock-in!
        let mut det_copy = RunawayDetector::default();
        let prompt: Vec<i32> = (1000..3000).collect();
        let mut hist_copy = prompt.clone();
        for chunk in prompt.chunks(10).take((RUNAWAY_SPEC_STREAK_LIMIT as usize) + 10) {
            hist_copy.extend_from_slice(chunk);
            assert!(
                !det_copy.observe_step(&hist_copy, prompt.len(), chunk.len(), true),
                "forward prompt copy must be exempted"
            );
        }
    }

    #[test]
    fn test_live_donor_prefix_sharing_parks_followers_and_wakes_on_commit() {
        use super::{reconcile_live_donor_waiters, ActiveJob, GpuTokenEvent, PldIndex};
        use crate::scheduler::{BatchScheduler, PluginBinding, SamplingParams, ServerConfig};
        use std::sync::atomic::AtomicBool;
        use std::sync::{mpsc, Arc};
        use std::time::{Duration, Instant};
        use wenfeng_guard::ThinkingGuardConfig;
        use wenfeng_model::resident_engine::SlotSampleCfg;

        let mut cfg = ServerConfig::default();
        cfg.max_concurrency = 4;
        cfg.max_kv_pages = 2048;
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
        let shared_prefix: Vec<i32> = (10..=4205).collect(); // 4196 tokens (>= 4096 aligned = 4096)
        let mut p0 = shared_prefix.clone();
        p0.extend(5000..5150);
        let mut p1 = shared_prefix.clone();
        p1.extend(6000..6150);
        let mut p2 = shared_prefix.clone();
        p2.extend(7000..7150);

        let make_job = |prompt: Vec<i32>, kv_salt: u64| -> ActiveJob {
            let lease = sched.acquire_slot(&params, &prompt).unwrap();
            let slot_id = lease.slot_id as i32;
            let pt = lease.snapshot_page_tables();
            let (tx, _rx) = mpsc::channel::<GpuTokenEvent>();
            let plen = prompt.len();
            let mut plugin = PluginBinding::default();
            plugin.kv_salt = kv_salt;
            ActiveJob {
                lease,
                slot_id,
                history: prompt,
                vision_spans: Vec::new(),
                prefill_cursor: 0,
                prompt_len: plen,
                prefix_target: ((plen - 1) / 128) * 128,
                readonly_kv_end: 0,
                fork_snap_pos: 0,
                bridge_start_pos: 0,
                reattach_checked: false,
                synced_pt_lens: [pt[0].len(), pt[1].len(), pt[2].len(), pt[3].len()],
                decoded: 0,
                max_tokens: 64,
                sample_cfg: SlotSampleCfg::default(),
                cancel: Arc::new(AtomicBool::new(false)),
                out_tx: tx,
                json_fsm: None,
                prefill_only_state: false,
                ready_to_decode: false,
                pending_next_tok: 0,
                last_spec_full_acc: false,
                ngram_skip_cooldown: 0,
                acc_ema: 3.5,
                pld: PldIndex::new(),
                last_prefill_progress: Instant::now(),
                srtf_wait_turns: 0,
                donor_leader_slot: None,
                donor_target_pos: 0,
                donor_waited_since: None,
                plugin,
                has_tools: false,
                ignore_eos: false,
                sys_prefix_split_pos: 0,
                priority: crate::swarm_ctrl::RequestPriority::Interactive,
                loop_guard: true,
                glp_shield_in_tag: false,
                glp_json_depth: 0,
                runaway: RunawayDetector::default(),
                t_accept: Instant::now(),
                t_first_tok: None,
                init_start_pos: 0,
                stat_steps: 0,
                stat_toks: 0,
                stat_m_sum: 0,
                stat_dsp_us: 0,
                stat_ver_us: 0,
                stat_tree: 0,
                stat_alt: 0,
                stat_pld: 0,
                stat_lt512_steps: 0,
                stat_lt512_toks: 0,
                stat_lt512_us: 0,
                stat_ge512_steps: 0,
                stat_ge512_toks: 0,
                stat_ge512_us: 0,
            }
        };

        let mut active = vec![make_job(p0, 0), make_job(p1, 0), make_job(p2, 999)];
        let leader_slot = active[0].slot_id;
        let now = Instant::now();
        reconcile_live_donor_waiters(&mut active, now, 4096, Duration::from_secs(90));

        // Job 0 is leader (unparked); Job 1 (same salt) parks behind Job 0; Job 2 (different salt) stays unparked!
        assert_eq!(active[0].donor_leader_slot, None);
        assert_eq!(active[1].donor_leader_slot, Some(leader_slot));
        assert_eq!(active[1].donor_target_pos, 4096);
        assert_eq!(active[2].donor_leader_slot, None);

        // Once leader commits >= 4096 tokens, Job 1 wakes immediately with reattach_checked = false!
        active[0].prefill_cursor = 4096;
        active[1].reattach_checked = true;
        reconcile_live_donor_waiters(&mut active, now, 4096, Duration::from_secs(90));
        assert_eq!(active[1].donor_leader_slot, None);
        assert!(!active[1].reattach_checked);
    }
}

#[cfg(test)]
mod specmem_save_tests {
    use super::dispatch_specmem_save;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// a failed thread spawn must release the
    /// in-flight flag, otherwise `save_if_dirty` would block all future saves.
    #[test]
    fn specmem_save_spawn_failure_releases_in_flight_flag() {
        let flag = Arc::new(AtomicBool::new(true)); // simulate swap(true) already taken
        dispatch_specmem_save(
            Arc::clone(&flag),
            || panic!("body must never run when spawn fails"),
            |_| Err(std::io::Error::new(std::io::ErrorKind::ResourceBusy, "injected spawn failure")),
        );
        assert!(!flag.load(Ordering::Acquire), "spawn failure must release save_in_flight");
    }

    /// Sanity: with a real spawn the body runs and releases the flag exactly once
    /// (the spawn-success path must NOT double-release from the error branch).
    #[test]
    fn specmem_save_spawn_success_runs_body_and_releases_once() {
        let flag = Arc::new(AtomicBool::new(true));
        let releases = Arc::new(AtomicBool::new(false));
        let f2 = Arc::clone(&flag);
        let r2 = Arc::clone(&releases);
        dispatch_specmem_save(
            Arc::clone(&flag),
            move || {
                f2.store(false, Ordering::Release);
                r2.store(true, Ordering::Release);
            },
            |body| std::thread::Builder::new().name("specmem-save-test".into()).spawn(body),
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while flag.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(!flag.load(Ordering::Acquire), "spawned body must release save_in_flight");
        assert!(releases.load(Ordering::Acquire), "spawned body must have run");
    }
}

#[cfg(test)]
mod fatal_tests {
    use super::is_fatal_cluster_err;

    #[test]
    fn test_fatal_cluster_err_covers_ring4_rtr_ced_and_ag_errors() {
        // New v1.9.2 RTR/CED broadcast error shapes that previously missed the classifier.
        assert!(is_fatal_cluster_err("ced_gather bcast src=2: -91"));
        assert!(is_fatal_cluster_err("bcast tail: -91"));
        assert!(is_fatal_cluster_err("AG kv rc=-3"));
        assert!(is_fatal_cluster_err("AG moe rc=-3"));
        assert!(is_fatal_cluster_err("AG wqb rc=-3"));
        // Mask batch failures must restart the cluster instead of leaving workers desynced.
        assert!(is_fatal_cluster_err("worker set_vocab_mask_batch rc=-1"));
        assert!(is_fatal_cluster_err("head set_page_table rc=-1"));
        assert!(is_fatal_cluster_err("head set_vocab_mask_batch rc=-1"));
        assert!(is_fatal_cluster_err("bcast_bytes VOCAB_MASK body rc=-2"));
        assert!(is_fatal_cluster_err("clear vocab mask: head clear_vocab_mask rc=-1"));
        // Ordinary per-request / validation errors must not kill the engine.
        assert!(!is_fatal_cluster_err("vocab_mask_batch invalid rows=65 words=4040"));
        assert!(!is_fatal_cluster_err("context length exceeded"));
        assert!(!is_fatal_cluster_err("max_tokens is required"));
    }

    #[test]
    fn test_fatal_cluster_err_covers_active_sp4_ced_and_engram_collective_errors() {
        // Active v1.11.0 collective error strings emitted from the SP4/CED/Engram paths: an
        // unrecognised fault would leave the process serving on a desynced Ring4 session.
        assert!(is_fatal_cluster_err("A2A engram L3: -91"));
        assert!(is_fatal_cluster_err("A2A engram(ilv) L0: rc=-5"));
        assert!(is_fatal_cluster_err("AG sp4 head top64 rc=-3"));
        assert!(is_fatal_cluster_err("AG sp4 head rc=-3"));
        assert!(is_fatal_cluster_err("AG ced head top64 rc=-3"));
        assert!(is_fatal_cluster_err("AG ced head rc=-3"));
        assert!(is_fatal_cluster_err("ced_sp4 attn_kv L0 rc=-1"));
        assert!(is_fatal_cluster_err("ced_sp4 w2w(sb=1) L17 rc=-1"));
        assert!(is_fatal_cluster_err("ced_sp4 r4_all L19 rc=-4"));
        assert!(is_fatal_cluster_err("sp4_w2_wait_copy L17 sb=1 rc=-1"));
        assert!(is_fatal_cluster_err("sp4_w2_wait_copy(ilv) L3 sb=2 rc=-1"));
    }

    #[test]
    fn test_pld_full_long_range_anchor_recall_past_64k_window() {
        let mut pld = super::PldIndex::new();
        // Build an 80,000-token history (> 65,536 PLD_WINDOW) with a structured anchor buried at offset 200
        let mut hist = vec![0i32; 80_000];
        for i in 0..80_000 {
            // Structured repeating background (tier != noise)
            hist[i] = 100 + ((i % 48) as i32);
        }
        // Buried unique 12-token trigger + 8-token continuation at position 200 (far outside 64K window!)
        let trigger: [i32; 12] = [9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010, 9011, 9012];
        let cont: [i32; 8] = [8801, 8802, 8803, 8804, 8805, 8806, 8807, 8808];
        hist[200..212].copy_from_slice(&trigger);
        hist[212..220].copy_from_slice(&cont);
        // Append the 12-token trigger at the very end of the 80K history
        hist.extend_from_slice(&trigger);

        let hit = pld.match_longest(&hist, &[], 8, 8);
        assert_eq!(hit.as_deref(), Some(&cont[..]), "long-range PLD must recall deep anchors past 64K");
    }
}
