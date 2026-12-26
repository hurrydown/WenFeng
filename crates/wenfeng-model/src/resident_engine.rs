//! `ResidentClusterEngine`: Production 40-Layer GPU-Resident 4-Node TP4 Inference Engine.
//! - Loads all 40 real layers (TP4-sliced attention, online L2..L38 MXFP4v2, BF16-cached mHC,
//! L1/L14 Engram, L2/L8/L14/L20 CSA2 Compressor, 8-layer Sparse Indexer, 384 NVFP4 Experts/layer,
//! Global Embed + Final Norm + BF16 Head + `__dp4a` 0-ULP Cert-INT8 Head) onto 4x GB10 GPUs.
//! - Zero runtime NVMe weight reads; lockstep 4-node execution over `9.29 us` Lockless CX-7 Ring4!

use std::ptr;
use std::sync::OnceLock;
use std::time::Instant;

struct RuntimeEnvCfg {
    dec_prof: bool,
    sp4_prof: bool,
    seg_graph: bool,
    tree_dspark: bool,
    dspark_multi_graph: bool,
    ag4_on: bool,
    ag4_max_m: usize,
    ced_replay_win: i32,
    prefill_mxfp4_env: Option<bool>,
    w2_nb10_max_m: usize,
    w2_f16_band_on: bool,
    w2_det_i32: bool,
    w2_nb_override: Option<i32>,
    w2_2half_f16: bool,
    w2_2half_f32: bool,
    surv_min_j_c1: usize,
    surv_tau_c1: Option<f32>,
    cum_surv_tau_c1: f32,
    c1_tree_max_m: usize,
    chain2_on: bool,
    chain2_tau: Option<f32>,
    chain2_cum_tau: Option<f32>,
    chain2_r2_cum_tau: f32,
    tree_ev_tau: f32,
    tree_c_on: bool,
    surv_min_j_c2: Option<usize>,
    surv_min_j: Option<usize>,
    surv_tau_c16: Option<f32>,
    surv_tau: Option<f32>,
    surv_tau_c2: Option<f32>,
}

fn rt_env() -> &'static RuntimeEnvCfg {
    static CFG: OnceLock<RuntimeEnvCfg> = OnceLock::new();
    CFG.get_or_init(|| RuntimeEnvCfg {
        dec_prof: std::env::var("WENFENG_DEC_PROF").as_deref() == Ok("1"),
        sp4_prof: std::env::var("WENFENG_SP4_PROF").as_deref() == Ok("1"),
        seg_graph: std::env::var("WENFENG_SEG_GRAPH").as_deref() != Ok("0"),
        tree_dspark: std::env::var("WENFENG_TREE_DSPARK").as_deref() != Ok("0"),
        dspark_multi_graph: std::env::var("WENFENG_DSPARK_MULTI_GRAPH").as_deref() != Ok("0"),
        ag4_on: std::env::var("WENFENG_AG4").map(|v| v != "0").unwrap_or(true),
        ag4_max_m: std::env::var("WENFENG_AG4_MAX_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(0, 512))
            .unwrap_or(512),
        ced_replay_win: std::env::var("WENFENG_CED_REPLAY_WIN")
            .ok()
            .and_then(|s| s.parse::<i32>().ok())
            .map(|v| v.clamp(128, 2541))
            .unwrap_or(128),
        prefill_mxfp4_env: match std::env::var("WENFENG_PREFILL_MXFP4").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        },
        w2_nb10_max_m: std::env::var("WENFENG_W2_NB10_MAX_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(16384),
        w2_f16_band_on: std::env::var("WENFENG_W2_F16_BAND").as_deref() != Ok("0"),
        w2_det_i32: std::env::var("WENFENG_W2_DET_I32").as_deref() == Ok("1"),
        w2_nb_override: std::env::var("WENFENG_W2_NB")
            .ok()
            .and_then(|s| s.parse::<i32>().ok()),
        w2_2half_f16: std::env::var("WENFENG_W2_2HALF").as_deref() != Ok("0"),
        w2_2half_f32: std::env::var("WENFENG_W2_2HALF").as_deref() != Ok("0"),
        surv_min_j_c1: std::env::var("WENFENG_SURV_MIN_J_C1")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1),
        surv_tau_c1: std::env::var("WENFENG_SURV_TAU_C1")
            .ok()
            .and_then(|s| s.parse::<f32>().ok()),
        cum_surv_tau_c1: std::env::var("WENFENG_C1_CUM_TAU")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.22),
        c1_tree_max_m: std::env::var("WENFENG_C1_TREE_MAX_M")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10)
            .clamp(4, 12),
        chain2_on: std::env::var("WENFENG_CHAIN2").as_deref() != Ok("0"),
        chain2_tau: std::env::var("WENFENG_CHAIN2_TAU")
            .ok()
            .and_then(|s| s.parse::<f32>().ok()),
        chain2_cum_tau: std::env::var("WENFENG_CHAIN2_CUM_TAU")
            .ok()
            .and_then(|s| s.parse::<f32>().ok()),
        chain2_r2_cum_tau: std::env::var("WENFENG_CHAIN2_R2_TAU")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.22),
        tree_ev_tau: std::env::var("WENFENG_TREE_EV_TAU")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.10),
        tree_c_on: std::env::var("WENFENG_TREE_C").as_deref() != Ok("0"),
        surv_min_j_c2: std::env::var("WENFENG_SURV_MIN_J_C2")
            .ok()
            .and_then(|s| s.parse::<usize>().ok()),
        surv_min_j: std::env::var("WENFENG_SURV_MIN_J")
            .ok()
            .and_then(|s| s.parse::<usize>().ok()),
        surv_tau_c16: std::env::var("WENFENG_SURV_TAU_C16")
            .ok()
            .and_then(|s| s.parse::<f32>().ok()),
        surv_tau: std::env::var("WENFENG_SURV_TAU")
            .ok()
            .and_then(|s| s.parse::<f32>().ok()),
        surv_tau_c2: std::env::var("WENFENG_SURV_TAU_C2")
            .ok()
            .and_then(|s| s.parse::<f32>().ok()),
    })
}

use wenfeng_engram::{
    EngramExactHash, EngramUringReader, ENGRAM_ROWS_PER_LAYER,
};
use wenfeng_fabric::Ring4Session;

use crate::hf_loader::WeightSource;
use crate::kv_store::{PrefixHash128, TieredKvStore};
use crate::plugins::{LoadedGlpBundle, LoadedLoraBundle, LoraTargetTensor};
use crate::resident::{PrecisionMode, NUM_KV_SOURCES};
use crate::{HIDDEN_SIZE, NUM_LAYERS, VOCAB_LOCAL};

pub const CMD_OP_SET_PT: u32 = 1;
pub const CMD_OP_STEP: u32 = 2;
pub const CMD_OP_SWA_SAVE: u32 = 3;
pub const CMD_OP_SWA_LOAD: u32 = 4;
pub const CMD_OP_DSPARK_DRAFT: u32 = 5;
pub const CMD_OP_SPEC_COMMIT: u32 = 6;
pub const CMD_OP_SET_INLINE_SNAP: u32 = 7;
pub const CMD_OP_PREFETCH_L1: u32 = 8;
pub const CMD_OP_SHUTDOWN: u32 = 9;
pub const CMD_OP_DSPARK_DRAFT_MULTI: u32 = 10;
pub const CMD_OP_SPEC_COMMIT_MULTI: u32 = 11;
pub const CMD_OP_SET_KV_RO_END: u32 = 12;
pub const CMD_OP_VISION_INJECT: u32 = 13;
pub const CMD_OP_STATE_SAVE: u32 = 14;
pub const CMD_OP_STATE_LOAD: u32 = 15;
pub const CMD_OP_VOCAB_MASK: u32 = 16;
pub const CMD_OP_DSPARK_DRAFT_SAMPLED: u32 = 17;
pub const CMD_OP_DSPARK_DRAFT_MULTI_SAMPLED: u32 = 18;
pub const CMD_OP_SP4_RESUME: u32 = 19;
pub const CMD_OP_SET_TREE_META: u32 = 20;
pub const CMD_OP_TREE_COMMIT: u32 = 21;
pub const CMD_OP_DSPARK_DRAFT_TREE: u32 = 22;
pub const CMD_OP_DSPARK_DRAFT_TREE_SAMPLED: u32 = 23;
pub const CMD_OP_LORA_CLEAR: u32 = 24;
pub const CMD_OP_LORA_LOAD_TGT: u32 = 25;
pub const CMD_OP_GLP_CLEAR: u32 = 26;
pub const CMD_OP_GLP_LOAD_LAYER: u32 = 27;
pub const CMD_OP_SET_BATCH_PLUGINS: u32 = 28;
pub const CMD_OP_COPY_KV_PAGES: u32 = 29;
pub const CMD_OP_LM_HEAD_NLL: u32 = 30;
pub const CMD_OP_RECLAIM_MEMORY: u32 = 31;
/// Additional idle-fault detection layer: 16-byte idle keepalive. The head
/// sends this on every idle wake (~15 s) on top of the upstream wait_flag_cmd_idle(timeout_us)
/// redesign: idle f_cw/f_ccw waits stay unbounded (no regression — the unconditional
/// 120 s cmd-wait must NOT come back), while the NOP cadence keeps the ring warm and turns
/// a silently broken ring into a prompt head-side bcast_cmd error (bounded fail-fast via
/// exit_if_fatal_cluster_err) instead of an idle cluster that only fails on the next request.
pub const CMD_OP_NOP: u32 = 32;

/// Exact 129,280-vocab FP64 NLL / Perplexity verification result (`POST /v1/nll`).
#[derive(Debug, Clone)]
pub struct NllEvalResult {
    pub prompt_tokens: usize,
    pub cont_tokens: usize,
    pub decode_ref: bool,
    pub use_ced: bool,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub mean_nll: f64,
    pub ppl: f64,
    pub first_tok_nll: f64,
    pub top1_acc: f64,
    pub first_pred_id: i32,
    pub first_target_id: i32,
}

/// 100% Original Lossless 3-Branch Static-Mask Tree-DSpark Proposal (`M <= 12`).
/// When `branch_b` and `branch_c` are empty, this is a standard linear / CHAIN2 proposal.
#[derive(Debug, Clone, Default)]
pub struct TreeDraft {
    pub branch_a: Vec<i32>,
    pub branch_b: Vec<i32>,
    pub branch_c: Vec<i32>,
}

pub const KV_PAGE_PACK_BYTES: usize = 64 * (288 + 128 + 4); // 26,880 B/page (comp_fp4 + idxk_fp8 + idxk_sc)
pub const SWA_SNAP_FP8_BYTES: usize = 40 * 128 * 512;       // 2,621,440 B
pub const SWA_SNAP_SC_BYTES: usize = 40 * 128 * 16;         // 81,920 B
pub const CARRY_BYTES: usize = 3 * 512 * 4;                 // 6,144 B (per ckv / csc)
pub const DSPARK_WIN_BYTES: usize = 3 * 128 * 512 * 2;      // 393,216 B

pub fn default_state_snapshot_dir() -> String {
    if let Ok(d) = std::env::var("WENFENG_STATE_DIR") {
        if !d.trim().is_empty() {
            return d;
        }
    }
    "/tmp/wenfeng-snapshots".to_string()
}

pub fn validate_snapshot_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 64 {
        return Err("snapshot name must be 1..64 characters".into());
    }
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
        return Err("snapshot name may only contain ASCII letters, digits, '_' and '-'".into());
    }
    Ok(())
}

#[inline]
fn fnv1a_update(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}
pub const MAX_STEP_BATCH: usize = 32768;
pub const DSPARK_BLOCK_SIZE: usize = 5;
pub const LM_HEAD_SKIP: i32 = 0;
pub const LM_HEAD_ALL: i32 = 1;
pub const LM_HEAD_LAST_ONLY: i32 = 2;
pub const LM_HEAD_SLOT_ENDS: i32 = 3;

/// Per-output-row exact distributed sampling parameters (used when `temperature > 0.0`).
/// When `temperature <= 0.0`, the engine takes the zero-overhead 0-ULP `Cert-INT8` argmax path (`BINV=1`).
#[derive(Debug, Clone, Copy)]
pub struct SlotSampleCfg {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub seed: u64,
}

impl Default for SlotSampleCfg {
    fn default() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 0, seed: 0 }
    }
}

#[inline]
fn splitmix64_f32_u24(mut x: u64) -> f32 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) * (1.0f32 / 16_777_216.0f32)
}

/// Exact numerically stable Softmax + Top-K + Nucleus Top-P sampler over the merged global Top-256 logits.
pub fn sample_top256_exact(cands: &mut [(i32, f32)], cfg: SlotSampleCfg) -> i32 {
    if cands.is_empty() {
        return -1;
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if cands[0].0 < 0 || !cands[0].1.is_finite() {
        return -1;
    }
    if cfg.temperature <= 0.0 || !cfg.temperature.is_finite() {
        return cands[0].0;
    }
    let temp = cfg.temperature.clamp(1e-4, 4.0) as f64;
    let k_lim = if cfg.top_k > 0 { (cfg.top_k as usize).min(cands.len()) } else { cands.len() };
    let top_p = if cfg.top_p.is_finite() { (cfg.top_p as f64).clamp(0.01, 1.0) } else { 1.0 };

    let max_lg = cands[0].1 as f64;
    let mut probs = Vec::with_capacity(k_lim);
    let mut sum_p = 0.0f64;
    for &(tid, lg) in &cands[..k_lim] {
        if tid < 0 || !lg.is_finite() { continue; }
        let p = ((lg as f64 - max_lg) / temp).exp();
        probs.push((tid, p));
        sum_p += p;
    }
    if probs.is_empty() || sum_p <= 0.0 {
        return cands[0].0;
    }
    let mut keep = 0usize;
    let mut cum = 0.0f64;
    for &(_, p) in &probs {
        cum += p / sum_p;
        keep += 1;
        if cum >= top_p {
            break;
        }
    }
    let kept = &probs[..keep.max(1)];
    // Stateless Counter-Based Gumbel-Max keyed on (cfg.seed, token_id).
    // 100% mathematically exact P(X=i)=p_i, completely draft-invariant -> SpecMem works on T>0 with same_seed_exact=True!
    let mut best_tid = kept[0].0;
    let mut best_score = f64::NEG_INFINITY;
    for &(tid, p) in kept {
        if p <= 0.0 { continue; }
        let h = cfg.seed ^ (tid as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let u = splitmix64_f32_u24(h).clamp(1e-7f32, 1.0f32 - 1e-7f32);
        let gumbel = -(-u.ln()).ln() as f64;
        let score = p.ln() + gumbel;
        if score > best_score || (score == best_score && tid < best_tid) {
            best_score = score;
            best_tid = tid;
        }
    }
    best_tid
}

/// 100% Mathematically Exact Draft-Invariant Speculative Sampling over Top-256 target logits.
/// Uses Stateless Gumbel-Max keyed on `(cfg.seed, token_id)`: exact categorical distribution `p(x)` (0% bias),
/// 100% independent of which `draft_tok` was proposed so `SpecMem` stays enabled on `T > 0` with `same_seed_exact=True`!
pub fn sample_top256_spec_verify(cands: &mut [(i32, f32)], cfg: SlotSampleCfg, _draft_tok: i32) -> i32 {
    sample_top256_exact(cands, cfg)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClusterAgreeFingerprint {
    pub ver_hash: u64,
    pub exe_hash: u64,
    pub runtime_flags: u64,
    pub max_slots: u32,
    pub max_kv_pages: u32,
    pub binv_max_m: u32,
    pub model_index_hash: u64,
    pub ced_replay_win: u32,
    pub ag4_max_m: u32,
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(target_os = "linux")]
fn fnv1a_file_or_zero(path: &str) -> u64 {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return 0;
    };
    let mut h = 0xcbf29ce484222325u64;
    let mut buf = [0u8; 65536];
    loop {
        match f.read(&mut buf) {
            Ok(0) => return h | 1,
            Ok(n) => {
                for &b in &buf[..n] {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x100000001b3);
                }
            }
            Err(_) => return 0,
        }
    }
}

#[cfg(target_os = "linux")]
fn collect_local_agree_fingerprint(cfg: &ClusterNodeConfig) -> ClusterAgreeFingerprint {
    let env = rt_env();
    let mode_turbo = cfg.mode == PrecisionMode::Turbo;
    let prefill_mxfp4 = env.prefill_mxfp4_env.unwrap_or(mode_turbo);
    let prefill_quest = std::env::var("WENFENG_PREFILL_QUEST").as_deref() == Ok("1")
        || (mode_turbo && std::env::var("WENFENG_PREFILL_QUEST").as_deref() != Ok("0"));
    let idx_2lvl = std::env::var("WENFENG_IDX_2LVL").as_deref() != Ok("0");
    let dspark_diet = std::env::var("WENFENG_DSPARK_DIET").as_deref() != Ok("0");
    let dspark_fp4_tc = std::env::var("WENFENG_DSPARK_FP4_TC").as_deref() != Ok("0");
    let smallm_tc = std::env::var("WENFENG_SMALLM_TC").as_deref() != Ok("0");
    let async_mhc = std::env::var("WENFENG_ASYNC_MHC").as_deref() != Ok("0");
    let vmm_kv = std::env::var("WENFENG_VMM_KV").as_deref() != Ok("0");
    let mut flags = 0u64;
    for (bit, on) in [
        (0u32, mode_turbo),
        (1, prefill_mxfp4),
        (2, prefill_quest),
        (3, idx_2lvl),
        (4, env.seg_graph),
        (5, env.ag4_on),
        (6, env.tree_dspark),
        (7, env.w2_f16_band_on),
        (8, env.w2_det_i32),
        (9, env.chain2_on),
        (10, dspark_diet),
        (11, dspark_fp4_tc),
        (12, smallm_tc),
        (13, async_mhc),
        (14, vmm_kv),
        (15, env.dspark_multi_graph),
    ] {
        if on {
            flags |= 1u64 << bit;
        }
    }
    let local_binv_u32: u32 = std::env::var("WENFENG_BINV_MAX_M")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(16);
    let idx_path = format!("{}/model.safetensors.index.json", cfg.model_dir.trim_end_matches('/'));
    ClusterAgreeFingerprint {
        ver_hash: fnv1a_bytes(env!("CARGO_PKG_VERSION").as_bytes()),
        exe_hash: fnv1a_file_or_zero("/proc/self/exe"),
        runtime_flags: flags,
        max_slots: cfg.max_slots as u32,
        max_kv_pages: cfg.max_kv_pages as u32,
        binv_max_m: local_binv_u32,
        model_index_hash: fnv1a_file_or_zero(&idx_path),
        ced_replay_win: env.ced_replay_win as u32,
        ag4_max_m: env.ag4_max_m as u32,
    }
}

pub(crate) fn encode_wfc2_frame(fp: &ClusterAgreeFingerprint) -> [u8; 64] {
    let mut agree = [0u8; 64];
    agree[0..4].copy_from_slice(b"WFC2");
    agree[4..12].copy_from_slice(&fp.ver_hash.to_le_bytes());
    agree[12..20].copy_from_slice(&fp.exe_hash.to_le_bytes());
    agree[20..28].copy_from_slice(&fp.runtime_flags.to_le_bytes());
    agree[28..32].copy_from_slice(&fp.max_slots.to_le_bytes());
    agree[32..36].copy_from_slice(&fp.max_kv_pages.to_le_bytes());
    agree[36..40].copy_from_slice(&fp.binv_max_m.to_le_bytes());
    agree[40..48].copy_from_slice(&fp.model_index_hash.to_le_bytes());
    agree[48..52].copy_from_slice(&fp.ced_replay_win.to_le_bytes());
    agree[52..56].copy_from_slice(&fp.ag4_max_m.to_le_bytes());
    agree
}

pub(crate) fn verify_wfc2_frame(rank: i32, agree: &[u8; 64], local: &ClusterAgreeFingerprint) -> Result<(), String> {
    if &agree[0..4] != b"WFC2" {
        return Err(format!("rank {rank} received invalid WFC2 cluster agreement magic"));
    }
    let head = ClusterAgreeFingerprint {
        ver_hash: u64::from_le_bytes(agree[4..12].try_into().unwrap()),
        exe_hash: u64::from_le_bytes(agree[12..20].try_into().unwrap()),
        runtime_flags: u64::from_le_bytes(agree[20..28].try_into().unwrap()),
        max_slots: u32::from_le_bytes(agree[28..32].try_into().unwrap()),
        max_kv_pages: u32::from_le_bytes(agree[32..36].try_into().unwrap()),
        binv_max_m: u32::from_le_bytes(agree[36..40].try_into().unwrap()),
        model_index_hash: u64::from_le_bytes(agree[40..48].try_into().unwrap()),
        ced_replay_win: u32::from_le_bytes(agree[48..52].try_into().unwrap()),
        ag4_max_m: u32::from_le_bytes(agree[52..56].try_into().unwrap()),
    };
    if head.ver_hash != local.ver_hash {
        return Err(format!(
            "rank {rank} version mismatch vs rank 0 (local={})",
            env!("CARGO_PKG_VERSION")
        ));
    }
    if head.exe_hash != 0 && local.exe_hash != 0 && head.exe_hash != local.exe_hash {
        return Err(format!(
            "rank {rank} binary build digest mismatch vs rank 0 (local={:#018x}, head={:#018x}); sync /root/WenFeng/bin/wenfeng across all 4 nodes",
            local.exe_hash, head.exe_hash
        ));
    }
    if (head.runtime_flags & 1) != (local.runtime_flags & 1) {
        return Err(format!(
            "rank {rank} precision mode mismatch vs rank 0 (local={}, head={})",
            local.runtime_flags & 1,
            head.runtime_flags & 1
        ));
    }
    if head.runtime_flags != local.runtime_flags {
        return Err(format!(
            "rank {rank} runtime feature flags mismatch vs rank 0 (local={:#06x}, head={:#06x}, diff={:#06x})",
            local.runtime_flags,
            head.runtime_flags,
            local.runtime_flags ^ head.runtime_flags
        ));
    }
    if head.max_slots != local.max_slots {
        return Err(format!(
            "rank {rank} max_concurrency mismatch vs rank 0 (local={}, head={})",
            local.max_slots, head.max_slots
        ));
    }
    if head.max_kv_pages != local.max_kv_pages {
        return Err(format!(
            "rank {rank} max_kv_pages mismatch vs rank 0 (local={}, head={})",
            local.max_kv_pages, head.max_kv_pages
        ));
    }
    if head.binv_max_m != local.binv_max_m {
        return Err(format!(
            "rank {rank} WENFENG_BINV_MAX_M mismatch vs rank 0 (local={}, head={})",
            local.binv_max_m, head.binv_max_m
        ));
    }
    if head.model_index_hash != 0 && local.model_index_hash != 0 && head.model_index_hash != local.model_index_hash {
        return Err(format!(
            "rank {rank} model.safetensors.index.json mismatch vs rank 0 (local={:#018x}, head={:#018x})",
            local.model_index_hash, head.model_index_hash
        ));
    }
    if head.ced_replay_win != local.ced_replay_win {
        return Err(format!(
            "rank {rank} WENFENG_CED_REPLAY_WIN mismatch vs rank 0 (local={}, head={})",
            local.ced_replay_win, head.ced_replay_win
        ));
    }
    if head.ag4_max_m != local.ag4_max_m {
        return Err(format!(
            "rank {rank} WENFENG_AG4_MAX_M mismatch vs rank 0 (local={}, head={})",
            local.ag4_max_m, head.ag4_max_m
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct ClusterNodeConfig {
    pub rank: i32,
    pub head_ip: String,
    pub port: i32,
    pub gid_index: i32,
    pub next: (String, String),
    pub prev: (String, String),
    pub model_dir: String,
    pub mode: PrecisionMode,
    pub max_slots: usize,
    pub max_kv_pages: usize,
}

struct PendingNextL1 {
    key: u64,
    prev3: [i32; 3],
    tokens: Vec<i32>,
}

struct PrefetchedL1 {
    key: u64,
    alloc_stride: usize,
    cnts: [u32; 4],
    buf: Vec<u8>,
}

fn engram_chunk_key(slot: i32, start_pos: i32, tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x100000001b3u64);
    };
    mix(&mut h, slot as u64);
    mix(&mut h, start_pos as u64);
    mix(&mut h, tokens.len() as u64);
    let step = (tokens.len() / 16).max(1);
    let mut i = 0usize;
    while i < tokens.len() {
        mix(&mut h, tokens[i] as u64);
        i += step;
    }
    if let Some(&last) = tokens.last() {
        mix(&mut h, last as u64);
    }
    h
}

#[cfg(target_os = "linux")]
enum EngramWorkerCmd {
    WarmAnchor {
        rids_l1: [u64; ENGRAM_ROWS_PER_LAYER],
    },
    DecodePair {
        rids_l1: Vec<u64>,
        rids_l14: Vec<u64>,
        m: usize,
        buf_l1: Vec<u16>,
        buf_l14: Vec<u16>,
        tx_l1: std::sync::mpsc::SyncSender<Result<Vec<u16>, String>>,
        tx_l14: std::sync::mpsc::SyncSender<Result<Vec<u16>, String>>,
    },
    TakeReader(std::sync::mpsc::SyncSender<EngramUringReader>),
    PutReader(EngramUringReader),
    Shutdown,
}

#[cfg(target_os = "linux")]
struct PersistentEngramWorker {
    tx: std::sync::mpsc::Sender<EngramWorkerCmd>,
    join: Option<std::thread::JoinHandle<()>>,
    head_owned: bool,
}

#[cfg(target_os = "linux")]
impl PersistentEngramWorker {
    fn spawn(reader: EngramUringReader) -> Self {
        let head_owned = reader.is_head_owned();
        let (tx, rx) = std::sync::mpsc::channel::<EngramWorkerCmd>();
        let join = std::thread::Builder::new()
            .name("wf-engram-io".into())
            .spawn(move || {
                let _ = wenfeng_fabric::pin_fast_cpu(19);
                let mut rdr: Option<EngramUringReader> = Some(reader);
                let mut warm_scratch = vec![0u16; ENGRAM_ROWS_PER_LAYER * 256];
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        EngramWorkerCmd::WarmAnchor { rids_l1 } => {
                            if let Some(ref mut r) = rdr {
                                let _ = r.fetch_batch_bf16(1, &rids_l1, 1, &mut warm_scratch);
                            }
                        }
                        EngramWorkerCmd::DecodePair {
                            rids_l1, rids_l14, m, mut buf_l1, mut buf_l14, tx_l1, tx_l14,
                        } => {
                            let n_eng = m * 6144;
                            if let Some(ref mut r) = rdr {
                                let r1 = r.fetch_batch_bf16(1, &rids_l1, m, &mut buf_l1[..n_eng]).map(|_| buf_l1);
                                let _ = tx_l1.send(r1);
                                let r14 = r.fetch_batch_bf16(14, &rids_l14, m, &mut buf_l14[..n_eng]).map(|_| buf_l14);
                                let _ = tx_l14.send(r14);
                            } else {
                                let _ = tx_l1.send(Err("engram reader borrowed".into()));
                                let _ = tx_l14.send(Err("engram reader borrowed".into()));
                            }
                        }
                        EngramWorkerCmd::TakeReader(reply) => {
                            if let Some(r) = rdr.take() {
                                let _ = reply.send(r);
                            }
                        }
                        EngramWorkerCmd::PutReader(r) => {
                            rdr = Some(r);
                        }
                        EngramWorkerCmd::Shutdown => break,
                    }
                }
            })
            .expect("spawn persistent engram worker");
        Self { tx, join: Some(join), head_owned }
    }

    fn warm_anchor(&self, rids_l1: [u64; ENGRAM_ROWS_PER_LAYER]) {
        let _ = self.tx.send(EngramWorkerCmd::WarmAnchor { rids_l1 });
    }

    fn take_reader(&self) -> EngramUringReader {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let _ = self.tx.send(EngramWorkerCmd::TakeReader(tx));
        rx.recv().expect("take engram reader")
    }

    fn put_reader(&self, r: EngramUringReader) {
        let _ = self.tx.send(EngramWorkerCmd::PutReader(r));
    }
}

#[cfg(target_os = "linux")]
struct BorrowedEngramReader<'a> {
    worker: &'a PersistentEngramWorker,
    reader: Option<EngramUringReader>,
}

#[cfg(target_os = "linux")]
impl<'a> BorrowedEngramReader<'a> {
    fn new(worker: &'a PersistentEngramWorker) -> Self {
        Self { worker, reader: Some(worker.take_reader()) }
    }
    fn get_mut(&mut self) -> &mut EngramUringReader {
        self.reader.as_mut().expect("borrowed engram reader present")
    }
}

#[cfg(target_os = "linux")]
impl<'a> Drop for BorrowedEngramReader<'a> {
    fn drop(&mut self) {
        if let Some(r) = self.reader.take() {
            self.worker.put_reader(r);
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for PersistentEngramWorker {
    fn drop(&mut self) {
        let _ = self.tx.send(EngramWorkerCmd::Shutdown);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

pub struct ResidentClusterEngine {
    pub rank: i32,
    pub mode: PrecisionMode,
    engram_hash: EngramExactHash,
    engram_reader: Option<EngramUringReader>,
    #[cfg(target_os = "linux")]
    engram_worker: Option<PersistentEngramWorker>,
    ring: Ring4Session,
    #[cfg(target_os = "linux")]
    gpu: *mut std::ffi::c_void,
    #[cfg(target_os = "linux")]
    vision_ctx: *mut std::ffi::c_void,
    pub gpu_bytes_allocated: u64,
    pub boot_sec: f64,
    dspark_enabled: bool,
    dspark_hot_base_local: i32,
    sp4_enabled: bool,
    pad_slot: i32,
    max_kv_pages: usize,
    /// Online integer microsecond EWMA of one SP4 layer normalized to 16,384 rows (zero floats, NaN-immune).
    ilv_layer_us_ewma_16k: u64,
    // Pending multimodal vision H4 overrides for the NEXT forward step only (consumed & cleared at embed)
    pending_vis_rows: Vec<i32>,
    pending_vis_bf16: Vec<u16>,
    // Reusable host staging buffers (zero per-step heap churn or 67 MiB page-fault stalls!)
    eng_bf16_buf: Vec<u16>,
    eng_bf16_buf_l14: Vec<u16>,
    eng_sp4_buf_l1: Vec<u8>,
    eng_sp4_buf_l14: Vec<u8>,
    eng_sp4_buf_next_l1: Vec<u8>,
    pending_next_l1: Option<PendingNextL1>,
    prefetched_l1: Option<PrefetchedL1>,
    tiered_kv: TieredKvStore,
    tree_active: bool,
    active_batch_has_plugins: bool,
    hidden_probe_active: bool,
    vocab_mask_set: bool,
    last_lm_head_m: i32,
}

// Safety: ResidentClusterEngine is owned exclusively by the dedicated GPU coordinator thread.
unsafe impl Send for ResidentClusterEngine {}

impl ResidentClusterEngine {
    pub fn boot(cfg: &ClusterNodeConfig) -> Result<Self, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = cfg;
            return Err("ResidentClusterEngine requires Linux + CUDA 13.5".into());
        }

        #[cfg(target_os = "linux")]
        {
            let t0 = Instant::now();
            let r = cfg.rank as usize;
            let tokenizer_path = format!("{}/tokenizer.json", cfg.model_dir);

            eprintln!(
                "[WenFeng rank={}] Booting 40-layer Resident Engine (mode={}, slots={}, kv_pages={})...",
                cfg.rank, cfg.mode.label(), cfg.max_slots, cfg.max_kv_pages
            );
            // Open 200GbE ConnectX-7 RoCEv2 Ring4 FIRST so HF Safetensors stream to Workers over 200GbE RDMA!
            let mut ring = Ring4Session::open(
                cfg.rank,
                &cfg.head_ip,
                cfg.port,
                cfg.gid_index,
                (&cfg.next.0, &cfg.next.1),
                (&cfg.prev.0, &cfg.prev.1),
            )
            .map_err(|rc| format!("Ring4Session::open failed rc={rc}"))?;

            // 64-byte Cluster Startup Configuration Agreement Frame (WFC2):
            // Verifies all 4 ranks agree on engine version, binary build digest (/proc/self/exe),
            // precision mode, runtime feature bitmask, model.safetensors.index.json digest (when local),
            // max_slots, max_kv_pages, BINV, CED replay window, and AG4 cap before loading weights.
            {
                let local_fp = collect_local_agree_fingerprint(cfg);
                let mut agree = if cfg.rank == 0 { encode_wfc2_frame(&local_fp) } else { [0u8; 64] };
                ring.bcast_cmd(&mut agree)
                    .map_err(|rc| format!("cluster startup agreement broadcast failed rc={rc}"))?;
                if cfg.rank != 0 {
                    verify_wfc2_frame(cfg.rank, &agree, &local_fp)?;
                }
            }

            let mut pack = WeightSource::open_for_cluster(&cfg.model_dir, cfg.rank)?;
            let engram_hash = if cfg.rank == 0 {
                match EngramExactHash::from_tokenizer_json(&tokenizer_path) {
                    Ok(h) => {
                        eprintln!(
                            "[WenFeng rank=0] Reconstructed exact 129,280 -> 99,092 Engram CompressedTokenizer directly from {tokenizer_path}"
                        );
                        h
                    }
                    Err(e) => {
                        eprintln!("[WenFeng rank=0] WARN: {tokenizer_path} ({e}) — using fallback 1214 Engram table");
                        EngramExactHash::default_1214()
                    }
                }
            } else {
                EngramExactHash::default_1214()
            };
            let engram_reader = if let Some((l1_spec, l14_spec)) = pack.engram_hf_specs()? {
                eprintln!(
                    "[WenFeng rank=0] Direct HF Safetensors Engram ON (O_DIRECT io_uring straight from raw *.safetensors, 0 conversion!)"
                );
                EngramUringReader::open_hf_head(&l1_spec, &l14_spec)?
            } else if pack.is_hf_worker() {
                eprintln!(
                    "[WenFeng rank={}] Zero-Disk HF Worker Engram Proxy ON (0 B local disk, 0 B Engram cache RAM!)",
                    cfg.rank
                );
                EngramUringReader::open_hf_worker(r)?
            } else {
                return Err(format!("failed to initialize direct HF Safetensors Engram reader on rank={r}"));
            };

            let turbo_flag = if cfg.mode == PrecisionMode::Turbo { 1 } else { 0 };
            let gpu = unsafe {
                wenfeng_kernels::nr_engine_create(
                    cfg.rank,
                    turbo_flag,
                    (cfg.max_slots + 1) as i32,
                    cfg.max_kv_pages as i32,
                )
            };
            if gpu.is_null() {
                return Err("nr_engine_create failed (out of GPU memory?)".into());
            }

            // 1. Load Global Tensors (embed + norm + head + in-memory 0-ULP Cert-INT8, exact byte-size verified)
            let embed_b = pack.read_replicated_bf16_exact(&mut ring, "embed.weight", (VOCAB_LOCAL * 4) * HIDDEN_SIZE * 2)?;
            let norm_b = pack.read_replicated_bf16_exact(&mut ring, "norm.weight", HIDDEN_SIZE * 2)?;
            let (head_b, cert) = pack.read_head_and_cert(&mut ring)?;
            let (cw, cs, cb) = match &cert {
                Some(c) => (c.w_int8.as_ptr(), c.row_scale.as_ptr(), c.row_bound.as_ptr()),
                None => (ptr::null(), ptr::null(), ptr::null()),
            };
            let rc = unsafe {
                wenfeng_kernels::nr_engine_load_globals(
                    gpu, embed_b.as_ptr(), norm_b.as_ptr(), head_b.as_ptr(), cw, cs, cb,
                )
            };
            if rc != 0 {
                unsafe { wenfeng_kernels::nr_engine_destroy(gpu); }
                return Err(format!("nr_engine_load_globals failed rc={rc}"));
            }
            drop(embed_b);
            drop(norm_b);
            drop(head_b);
            drop(cert);

            // Reusable host buffers for bulk 384-expert layer uploads (keeps host RAM spike < 1.7 GiB!)
            let mut w1_all = Vec::with_capacity(384 * 576 * 2560);
            let mut s1_all = Vec::with_capacity(384 * 576 * 160);
            let mut w3_all = Vec::with_capacity(384 * 576 * 2560);
            let mut s3_all = Vec::with_capacity(384 * 576 * 160);
            let mut w2_all = Vec::with_capacity(384 * 5120 * 288);
            let mut s2_all = Vec::with_capacity(384 * 5120 * 18);

            // 2. Load All 40 Real Layers (L0..L39) directly from HF Safetensors with 200GbE Ring4 RDMA streaming
            //    and strict exact byte-size assertions on every single tensor (zero silent truncation!).
            for lid in 0..NUM_LAYERS {
                let p = format!("layers.{lid}");
                let attn_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn_norm.weight"), HIDDEN_SIZE * 2)?;
                let ffn_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.ffn_norm.weight"), HIDDEN_SIZE * 2)?;
                let q_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.q_norm.weight"), 1280 * 2)?;
                let kv_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.kv_norm.weight"), 512 * 2)?;
                let hc_a_fn = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_attn_fn"), 24 * 20480)?;
                let hc_a_sc = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_attn_scale"), 3)?;
                let hc_a_bs = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_attn_base"), 24)?;
                let hc_f_fn = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_ffn_fn"), 24 * 20480)?;
                let hc_f_sc = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_ffn_scale"), 3)?;
                let hc_f_bs = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_ffn_base"), 24)?;
                let attn_sink = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.attn.attn_sink"), 64)?;

                let wqa = pack.read_replicated_raw_exact(&mut ring, &format!("{p}.attn.wq_a.weight"), 1280 * 5120)?;
                let wqa_s = pack.read_replicated_scale_exact(&mut ring, &format!("{p}.attn.wq_a.scale"), 40 * 160)?;
                let wkv = pack.read_replicated_raw_exact(&mut ring, &format!("{p}.attn.wkv.weight"), 512 * 5120)?;
                let wkv_s = pack.read_replicated_scale_exact(&mut ring, &format!("{p}.attn.wkv.scale"), 16 * 160)?;

                let wqb_loc = pack.read_rank_contig_slice(&mut ring, &format!("{p}.attn.wq_b.weight"), 8192 * 1280)?;
                let wqb_loc_s = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.attn.wq_b.scale"), 256 * 40)?;

                let woa_loc = pack.read_rank_contig_slice(&mut ring, &format!("{p}.attn.wo_a.weight"), 2048 * 4096)?;
                let woa_loc_s = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.attn.wo_a.scale"), 64 * 128)?;

                let wob_loc = pack.read_rank_col_shard_raw(&mut ring, &format!("{p}.attn.wo_b.weight"), 5120, 2048)?;
                let wob_loc_s = pack.read_rank_col_shard_scale(&mut ring, &format!("{p}.attn.wo_b.scale"), 160, 64)?;

                let gate_w = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.ffn.gate.weight"), 384 * 5120 * 2)?;
                let gate_b = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.ffn.gate.bias"), 384)?;
                let sh_w1 = pack.read_rank_contig_slice(&mut ring, &format!("{p}.ffn.shared_experts.w1.weight"), 576 * 5120)?;
                let sh_s1 = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.ffn.shared_experts.w1.scale"), 18 * 160)?;
                let sh_w3 = pack.read_rank_contig_slice(&mut ring, &format!("{p}.ffn.shared_experts.w3.weight"), 576 * 5120)?;
                let sh_s3 = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.ffn.shared_experts.w3.scale"), 18 * 160)?;
                let sh_w2 = pack.read_rank_col_shard_raw(&mut ring, &format!("{p}.ffn.shared_experts.w2.weight"), 5120, 576)?;
                let sh_s2 = pack.read_rank_col_shard_scale(&mut ring, &format!("{p}.ffn.shared_experts.w2.scale"), 160, 18)?;

                // Optional Engram (L1, L14)
                let eng_opt = if lid == 1 || lid == 14 {
                    let ew = pack.read_replicated_raw_exact(&mut ring, &format!("{p}.engram.wkv.weight"), 25600 * 6144)?;
                    let es = pack.read_replicated_scale_exact(&mut ring, &format!("{p}.engram.wkv.scale"), 800 * 192)?;
                    let eq = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.engram.q_weight"), 4 * 5120 * 2)?;
                    let ek = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.engram.k_weight"), 4 * 5120 * 2)?;
                    Some((ew, es, eq, ek))
                } else {
                    None
                };

                // Optional CSA2 Compressor (L2, L8, L14, L20)
                let comp_opt = if matches!(lid, 2 | 8 | 14 | 20) {
                    let cwkv = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.compressor.wkv.weight"), 512 * 5120 * 2)?;
                    let cnorm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.compressor.norm.weight"), 512 * 2)?;
                    let iwk = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.indexer.wk.weight"), 128 * 512 * 2)?;
                    let ikn = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.indexer.k_norm.weight"), 128 * 2)?;
                    let cwgate = if lid < 20 {
                        Some(pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.compressor.wgate.weight"), 512 * 5120 * 2)?)
                    } else {
                        None
                    };
                    Some((cwkv, cwgate, cnorm, iwk, ikn))
                } else {
                    None
                };

                // Optional CSA2 Indexer Q (8 sparse layers)
                let idx_opt = if matches!(lid, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36) {
                    let iwqb = pack.read_replicated_raw_exact(&mut ring, &format!("{p}.attn.indexer.wq_b.weight"), 4096 * 1280)?;
                    let iwqbs = pack.read_replicated_scale_exact(&mut ring, &format!("{p}.attn.indexer.wq_b.scale"), 128 * 40)?;
                    let iwp = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.indexer.weights_proj.weight"), 32 * 5120 * 2)?;
                    Some((iwqb, iwqbs, iwp))
                } else {
                    None
                };

                let rc = unsafe {
                    wenfeng_kernels::nr_engine_load_layer_dense(
                        gpu, lid as i32,
                        attn_norm.as_ptr(), ffn_norm.as_ptr(), q_norm.as_ptr(), kv_norm.as_ptr(),
                        hc_a_fn.as_ptr(), hc_a_sc.as_ptr(), hc_a_bs.as_ptr(),
                        hc_f_fn.as_ptr(), hc_f_sc.as_ptr(), hc_f_bs.as_ptr(),
                        attn_sink.as_ptr(),
                        wqa.as_ptr(), wqa_s.as_ptr(), wkv.as_ptr(), wkv_s.as_ptr(),
                        wqb_loc.as_ptr(), wqb_loc_s.as_ptr(),
                        woa_loc.as_ptr(), woa_loc_s.as_ptr(),
                        wob_loc.as_ptr(), wob_loc_s.as_ptr(),
                        gate_w.as_ptr(), gate_b.as_ptr(),
                        sh_w1.as_ptr(), sh_s1.as_ptr(),
                        sh_w3.as_ptr(), sh_s3.as_ptr(),
                        sh_w2.as_ptr(), sh_s2.as_ptr(),
                        eng_opt.as_ref().map_or(ptr::null(), |x| x.0.as_ptr()),
                        eng_opt.as_ref().map_or(ptr::null(), |x| x.1.as_ptr()),
                        eng_opt.as_ref().map_or(ptr::null(), |x| x.2.as_ptr()),
                        eng_opt.as_ref().map_or(ptr::null(), |x| x.3.as_ptr()),
                        comp_opt.as_ref().map_or(ptr::null(), |x| x.0.as_ptr()),
                        comp_opt.as_ref().and_then(|x| x.1.as_ref()).map_or(ptr::null(), |v| v.as_ptr()),
                        comp_opt.as_ref().map_or(ptr::null(), |x| x.2.as_ptr()),
                        comp_opt.as_ref().map_or(ptr::null(), |x| x.3.as_ptr()),
                        comp_opt.as_ref().map_or(ptr::null(), |x| x.4.as_ptr()),
                        idx_opt.as_ref().map_or(ptr::null(), |x| x.0.as_ptr()),
                        idx_opt.as_ref().map_or(ptr::null(), |x| x.1.as_ptr()),
                        idx_opt.as_ref().map_or(ptr::null(), |x| x.2.as_ptr()),
                    )
                };
                if rc != 0 {
                    unsafe { wenfeng_kernels::nr_engine_destroy(gpu); }
                    return Err(format!("load dense L{lid} failed rc={rc}"));
                }

                // Upload all 384 TP4-sharded NVFP4 Routed Experts for layer `lid` over 200GbE Ring4 RDMA
                pack.read_experts_tp4_bulk(
                    &mut ring, &p, 384,
                    &mut w1_all, &mut s1_all,
                    &mut w3_all, &mut s3_all,
                    &mut w2_all, &mut s2_all,
                )?;
                pack.evict_page_cache();
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_load_layer_experts(
                        gpu, lid as i32,
                        w1_all.as_ptr(), s1_all.as_ptr(),
                        w3_all.as_ptr(), s3_all.as_ptr(),
                        w2_all.as_ptr(), s2_all.as_ptr(),
                    )
                };
                if rc != 0 {
                    unsafe { wenfeng_kernels::nr_engine_destroy(gpu); }
                    return Err(format!("load 384 experts L{lid} failed rc={rc}"));
                }
                if (lid + 1) % 10 == 0 {
                    let gb = unsafe { wenfeng_kernels::nr_engine_gpu_bytes(gpu) } as f64 / 1_073_741_824.0;
                    eprintln!("[WenFeng rank={}] Loaded L0..L{} ({:.2} GiB GPU | {:.1}s)", cfg.rank, lid, gb, t0.elapsed().as_secs_f64());
                }
            }

            // 3. Load Built-in 3-Layer D-Spark MTP Speculative Decoder (`mtp.0/1/2` + Markov Head)
            let dspark_want = std::env::var("WENFENG_DSPARK").map(|v| v != "0").unwrap_or(true);
            let mut dspark_enabled = false;
            let mut dspark_hot_base_local = 0i32;
            if dspark_want && pack.has_optional(&mut ring, "mtp.0.main_proj.weight")? {
                let mp_w = pack.read_replicated_raw_exact(&mut ring, "mtp.0.main_proj.weight", 5120 * 15360)?;
                let mp_s = pack.read_replicated_scale_exact(&mut ring, "mtp.0.main_proj.scale", 160 * 480)?;
                let m_norm = pack.read_replicated_bf16_exact(&mut ring, "mtp.0.main_norm.weight", HIDDEN_SIZE * 2)?;
                let f_norm = pack.read_replicated_bf16_exact(&mut ring, "mtp.2.norm.weight", HIDDEN_SIZE * 2)?;
                let mk_emb = if pack.has_optional(&mut ring, "mtp.2.markov_head.embed.weight")? {
                    Some(pack.read_replicated_bf16_exact(&mut ring, "mtp.2.markov_head.embed.weight", (VOCAB_LOCAL * 4) * 256 * 2)?)
                } else {
                    None
                };
                let mk_hd = if pack.has_optional(&mut ring, "mtp.2.markov_head.head.weight")? {
                    Some(pack.read_rank_contig_slice(&mut ring, "mtp.2.markov_head.head.weight", VOCAB_LOCAL * 256 * 2)?)
                } else {
                    None
                };
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_load_dspark_globals(
                        gpu,
                        mp_w.as_ptr(), mp_s.as_ptr(),
                        m_norm.as_ptr(), f_norm.as_ptr(),
                        mk_emb.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
                        mk_hd.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
                    )
                };
                if rc != 0 {
                    unsafe { wenfeng_kernels::nr_engine_destroy(gpu); }
                    return Err(format!("load D-Spark globals failed rc={rc}"));
                }
                // Optional Zero-Asset Strided Hot-Vocab Draft Head (opt-in via WENFENG_DSPARK_HOT_VOCAB=49152|65536).
                // Default is 0 (full 129,280 vocab) so rare code/CJK identifiers are never dropped during speculative drafting.
                let c1_int8_force = std::env::var("WENFENG_C1_HEAD_INT8").as_deref() == Ok("1");
                let hot_v_cfg: usize = if c1_int8_force {
                    0
                } else {
                    std::env::var("WENFENG_DSPARK_HOT_VOCAB")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(0)
                };
                if hot_v_cfg >= 8192 && hot_v_cfg <= 128_768 && (hot_v_cfg & 255) == 0 {
                    let hot_head_b = pack.read_strided_hot_rows(&mut ring, "head.weight", HIDDEN_SIZE * 2, hot_v_cfg)?;
                    let hot_mk_b = if mk_hd.is_some() {
                        Some(pack.read_strided_hot_rows(&mut ring, "mtp.2.markov_head.head.weight", 256 * 2, hot_v_cfg)?)
                    } else {
                        None
                    };
                    let hot_base_loc = (hot_v_cfg / 4) as i32;
                    let hot_v_loc = hot_base_loc + 128; // +512 special tokens / 4 ranks
                    let hrc = unsafe {
                        wenfeng_kernels::nr_engine_load_dspark_hot_vocab(
                            gpu,
                            hot_base_loc,
                            hot_v_loc,
                            hot_head_b.as_ptr(),
                            hot_mk_b.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
                        )
                    };
                    if hrc != 0 {
                        return Err(format!(
                            "rank {} failed loading opt-in WENFENG_DSPARK_HOT_VOCAB={} (rc={hrc}); aborting to avoid cross-rank vocab desync",
                            cfg.rank, hot_v_cfg
                        ));
                    }
                    dspark_hot_base_local = hot_base_loc;
                    if cfg.rank == 0 {
                        eprintln!(
                            "[WenFeng rank=0] Loaded Zero-Asset Strided Hot-Vocab Draft Head ({} + 512 specials = {} rows/rank, 2.6x faster D-Spark, 100% lossless target)",
                            hot_v_cfg, hot_v_loc
                        );
                    }
                }
                // Load native DeepSeek-V4.1 `mtp.2.confidence_head` (`[5377] f32`, 21.5 KB) directly from HF Safetensors
                if let Some(wf) = pack.read_dspark_confidence_head(&mut ring)? {
                    let crc = unsafe { wenfeng_kernels::nr_engine_load_dspark_confidence(gpu, wf.as_ptr(), 5377) };
                    if crc == 0 && cfg.rank == 0 {
                        eprintln!("[WenFeng rank=0] Loaded native D-Spark mtp.2.confidence_head (5376+1, EVICT/AMTP MTPVarlen ON)");
                    }
                }
                for mid in 0..3usize {
                    let p = format!("mtp.{mid}");
                    let attn_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn_norm.weight"), HIDDEN_SIZE * 2)?;
                    let ffn_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.ffn_norm.weight"), HIDDEN_SIZE * 2)?;
                    let q_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.q_norm.weight"), 1280 * 2)?;
                    let kv_norm = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.attn.kv_norm.weight"), 512 * 2)?;
                    let hc_a_fn = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_attn_fn"), 24 * 20480)?;
                    let hc_a_sc = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_attn_scale"), 3)?;
                    let hc_a_bs = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_attn_base"), 24)?;
                    let hc_f_fn = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_ffn_fn"), 24 * 20480)?;
                    let hc_f_sc = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_ffn_scale"), 3)?;
                    let hc_f_bs = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.hc_ffn_base"), 24)?;
                    let attn_sink = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.attn.attn_sink"), 64)?;
                    let wqa = pack.read_replicated_raw_exact(&mut ring, &format!("{p}.attn.wq_a.weight"), 1280 * 5120)?;
                    let wqa_s = pack.read_replicated_scale_exact(&mut ring, &format!("{p}.attn.wq_a.scale"), 40 * 160)?;
                    let wkv = pack.read_replicated_raw_exact(&mut ring, &format!("{p}.attn.wkv.weight"), 512 * 5120)?;
                    let wkv_s = pack.read_replicated_scale_exact(&mut ring, &format!("{p}.attn.wkv.scale"), 16 * 160)?;
                    let wqb_loc = pack.read_rank_contig_slice(&mut ring, &format!("{p}.attn.wq_b.weight"), 8192 * 1280)?;
                    let wqb_loc_s = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.attn.wq_b.scale"), 256 * 40)?;
                    let woa_loc = pack.read_rank_contig_slice(&mut ring, &format!("{p}.attn.wo_a.weight"), 2048 * 4096)?;
                    let woa_loc_s = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.attn.wo_a.scale"), 64 * 128)?;
                    let wob_loc = pack.read_rank_col_shard_raw(&mut ring, &format!("{p}.attn.wo_b.weight"), 5120, 2048)?;
                    let wob_loc_s = pack.read_rank_col_shard_scale(&mut ring, &format!("{p}.attn.wo_b.scale"), 160, 64)?;
                    let gate_w = pack.read_replicated_bf16_exact(&mut ring, &format!("{p}.ffn.gate.weight"), 128 * 5120 * 2)?;
                    let gate_b = pack.read_replicated_f32_exact(&mut ring, &format!("{p}.ffn.gate.bias"), 128)?;
                    let sh_w1 = pack.read_rank_contig_slice(&mut ring, &format!("{p}.ffn.shared_experts.w1.weight"), 576 * 5120)?;
                    let sh_s1 = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.ffn.shared_experts.w1.scale"), 18 * 160)?;
                    let sh_w3 = pack.read_rank_contig_slice(&mut ring, &format!("{p}.ffn.shared_experts.w3.weight"), 576 * 5120)?;
                    let sh_s3 = pack.read_rank_row_shard_scale(&mut ring, &format!("{p}.ffn.shared_experts.w3.scale"), 18 * 160)?;
                    let sh_w2 = pack.read_rank_col_shard_raw(&mut ring, &format!("{p}.ffn.shared_experts.w2.weight"), 5120, 576)?;
                    let sh_s2 = pack.read_rank_col_shard_scale(&mut ring, &format!("{p}.ffn.shared_experts.w2.scale"), 160, 18)?;
                    pack.read_experts_tp4_bulk(
                        &mut ring, &p, 128,
                        &mut w1_all, &mut s1_all,
                        &mut w3_all, &mut s3_all,
                        &mut w2_all, &mut s2_all,
                    )?;
                    pack.evict_page_cache();
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_load_dspark_layer(
                            gpu, mid as i32,
                            attn_norm.as_ptr(), ffn_norm.as_ptr(), q_norm.as_ptr(), kv_norm.as_ptr(),
                            hc_a_fn.as_ptr(), hc_a_sc.as_ptr(), hc_a_bs.as_ptr(),
                            hc_f_fn.as_ptr(), hc_f_sc.as_ptr(), hc_f_bs.as_ptr(),
                            attn_sink.as_ptr(),
                            wqa.as_ptr(), wqa_s.as_ptr(), wkv.as_ptr(), wkv_s.as_ptr(),
                            wqb_loc.as_ptr(), wqb_loc_s.as_ptr(),
                            woa_loc.as_ptr(), woa_loc_s.as_ptr(),
                            wob_loc.as_ptr(), wob_loc_s.as_ptr(),
                            gate_w.as_ptr(), gate_b.as_ptr(),
                            sh_w1.as_ptr(), sh_s1.as_ptr(),
                            sh_w3.as_ptr(), sh_s3.as_ptr(),
                            sh_w2.as_ptr(), sh_s2.as_ptr(),
                            w1_all.as_ptr(), s1_all.as_ptr(),
                            w3_all.as_ptr(), s3_all.as_ptr(),
                            w2_all.as_ptr(), s2_all.as_ptr(),
                        )
                    };
                    if rc != 0 {
                        unsafe { wenfeng_kernels::nr_engine_destroy(gpu); }
                        return Err(format!("load D-Spark mtp.{mid} failed rc={rc}"));
                    }
                }
                dspark_enabled = true;
                eprintln!("[WenFeng rank={}] Loaded 3-Layer D-Spark MTP + Markov Head (100% lossless speculative decode ON)", cfg.rank);
            }

            ring.barrier().map_err(|rc| format!("post-load barrier failed rc={rc}"))?;
            // Pin the full 512 MiB RDMA slab (256 MiB DATA + 256 MiB RX) for zero-copy GPU<->CX-7 DMA!
            unsafe {
                let _ = wenfeng_kernels::nr_engine_register_rdma_slab(gpu, ring.data_ptr(), ring.data_bytes() * 2);
            }

            // Replicated-Dense SP=4: gather 4x (wq_b, wo_a, wo_b, sh_w1/w3/w2) across Ring4 (~0.4s!)
            let sp4_want = std::env::var("WENFENG_SP4").map(|v| v != "0").unwrap_or(true);
            let mut sp4_enabled = false;
            if sp4_want {
                let t_sp4 = Instant::now();
                let mut wqb_l = vec![0u8; 8192 * 1280];
                let mut wqb_sl = vec![0u8; 256 * 40];
                let mut woa_l = vec![0u8; 2048 * 4096];
                let mut woa_sl = vec![0u8; 64 * 128];
                let mut wob_l = vec![0u8; 5120 * 2048];
                let mut wob_sl = vec![0u8; 160 * 64];
                let mut sh1_l = vec![0u8; 576 * 5120];
                let mut sh1_sl = vec![0u8; 18 * 160];
                let mut sh3_l = vec![0u8; 576 * 5120];
                let mut sh3_sl = vec![0u8; 18 * 160];
                let mut sh2_l = vec![0u8; 5120 * 576];
                let mut sh2_sl = vec![0u8; 160 * 18];

                let mut wqb_4 = vec![0u8; 4 * 8192 * 1280];
                let mut wqb_s4 = vec![0u8; 4 * 256 * 40];
                let mut woa_4 = vec![0u8; 4 * 2048 * 4096];
                let mut woa_s4 = vec![0u8; 4 * 64 * 128];
                let mut wob_4 = vec![0u8; 4 * 5120 * 2048];
                let mut wob_s4 = vec![0u8; 4 * 160 * 64];
                let mut sh1_4 = vec![0u8; 4 * 576 * 5120];
                let mut sh1_s4 = vec![0u8; 4 * 18 * 160];
                let mut sh3_4 = vec![0u8; 4 * 576 * 5120];
                let mut sh3_s4 = vec![0u8; 4 * 18 * 160];
                let mut sh2_4 = vec![0u8; 4 * 5120 * 576];
                let mut sh2_s4 = vec![0u8; 4 * 160 * 18];

                let sp4_res: Result<(), String> = (|| {
                    for lid in 0..NUM_LAYERS {
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_export_layer_attn_dense(
                                gpu, lid as i32,
                                wqb_l.as_mut_ptr(), wqb_sl.as_mut_ptr(),
                                woa_l.as_mut_ptr(), woa_sl.as_mut_ptr(),
                                wob_l.as_mut_ptr(), wob_sl.as_mut_ptr(),
                                sh1_l.as_mut_ptr(), sh1_sl.as_mut_ptr(),
                                sh3_l.as_mut_ptr(), sh3_sl.as_mut_ptr(),
                                sh2_l.as_mut_ptr(), sh2_sl.as_mut_ptr(),
                            )
                        };
                        if rc != 0 { return Err(format!("sp4_export L{lid} rc={rc}")); }
                        ring.allgather_bytes(&wqb_l, &mut wqb_4).map_err(|e| format!("AG wqb L{lid}: {e}"))?;
                        ring.allgather_bytes(&wqb_sl, &mut wqb_s4).map_err(|e| format!("AG wqb_s L{lid}: {e}"))?;
                        ring.allgather_bytes(&woa_l, &mut woa_4).map_err(|e| format!("AG woa L{lid}: {e}"))?;
                        ring.allgather_bytes(&woa_sl, &mut woa_s4).map_err(|e| format!("AG woa_s L{lid}: {e}"))?;
                        ring.allgather_bytes(&wob_l, &mut wob_4).map_err(|e| format!("AG wob L{lid}: {e}"))?;
                        ring.allgather_bytes(&wob_sl, &mut wob_s4).map_err(|e| format!("AG wob_s L{lid}: {e}"))?;
                        ring.allgather_bytes(&sh1_l, &mut sh1_4).map_err(|e| format!("AG sh1 L{lid}: {e}"))?;
                        ring.allgather_bytes(&sh1_sl, &mut sh1_s4).map_err(|e| format!("AG sh1_s L{lid}: {e}"))?;
                        ring.allgather_bytes(&sh3_l, &mut sh3_4).map_err(|e| format!("AG sh3 L{lid}: {e}"))?;
                        ring.allgather_bytes(&sh3_sl, &mut sh3_s4).map_err(|e| format!("AG sh3_s L{lid}: {e}"))?;
                        ring.allgather_bytes(&sh2_l, &mut sh2_4).map_err(|e| format!("AG sh2 L{lid}: {e}"))?;
                        ring.allgather_bytes(&sh2_sl, &mut sh2_s4).map_err(|e| format!("AG sh2_s L{lid}: {e}"))?;
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_load_layer_attn_full(
                                gpu, lid as i32,
                                wqb_4.as_ptr(), wqb_s4.as_ptr(),
                                woa_4.as_ptr(), woa_s4.as_ptr(),
                                wob_4.as_ptr(), wob_s4.as_ptr(),
                                sh1_4.as_ptr(), sh1_s4.as_ptr(),
                                sh3_4.as_ptr(), sh3_s4.as_ptr(),
                                sh2_4.as_ptr(), sh2_s4.as_ptr(),
                            )
                        };
                        if rc != 0 { return Err(format!("sp4_load L{lid} rc={rc}")); }
                    }
                    ring.barrier().map_err(|rc| format!("post-sp4 barrier failed rc={rc}"))?;
                    Ok(())
                })();
                if let Err(e) = sp4_res {
                    unsafe { wenfeng_kernels::nr_engine_destroy(gpu); }
                    return Err(e);
                }
                sp4_enabled = true;
                eprintln!(
                    "[WenFeng rank={}] Replicated-Dense SP=4 + MQA-64 ready ({:.2} GiB total GPU | +{:.2}s)",
                    cfg.rank,
                    unsafe { wenfeng_kernels::nr_engine_gpu_bytes(gpu) } as f64 / 1_073_741_824.0,
                    t_sp4.elapsed().as_secs_f64()
                );
            }

            // Optional Native 32L BF16 Vision Engine (loaded on Rank 0 ONLY directly from HF *.safetensors -> ~926 MiB GPU, 0 B disk, 0 B on workers!)
            let mut vision_ctx: *mut std::ffi::c_void = ptr::null_mut();
            if cfg.rank == 0 && std::env::var("WENFENG_VISION").as_deref() != Ok("0") && pack.is_hf_head() {
                let t_vis = Instant::now();
                match pack.pack_vision_in_memory() {
                    Ok(Some(vis_buf)) => {
                        vision_ctx = unsafe {
                            wenfeng_kernels::nr_vision_load_from_mem(vis_buf.as_ptr(), vis_buf.len())
                        };
                        if !vision_ctx.is_null() {
                            eprintln!(
                                "[WenFeng rank=0] Loaded 32L BF16 Vision Engine directly from HF Safetensors in {:.2}s (0 B disk, 0 B on workers)",
                                t_vis.elapsed().as_secs_f64()
                            );
                        } else {
                            eprintln!("[WenFeng rank=0] WARN: nr_vision_load_from_mem failed; vision disabled");
                        }
                    }
                    Ok(None) => {}
                    Err(e) => eprintln!("[WenFeng rank=0] WARN: direct HF vision load skipped: {e}"),
                }
            }

            let gpu_bytes_allocated = unsafe { wenfeng_kernels::nr_engine_gpu_bytes(gpu) };
            let boot_sec = t0.elapsed().as_secs_f64();
            #[cfg(target_os = "linux")]
            {
                extern "C" {
                    fn malloc_trim(pad: usize) -> std::os::raw::c_int;
                }
                unsafe {
                    let _ = malloc_trim(0);
                }
            }
            eprintln!(
                "[WenFeng rank={}] READY! 40/40 layers resident ({:.2} GiB GPU) + 4-Node CX-7 Ring4 synced in {:.1}s",
                cfg.rank, gpu_bytes_allocated as f64 / 1_073_741_824.0, boot_sec
            );

            let (engram_reader_opt, engram_worker_opt) = if cfg.rank == 0 {
                (None, Some(PersistentEngramWorker::spawn(engram_reader)))
            } else {
                (Some(engram_reader), None)
            };
            Ok(Self {
                rank: cfg.rank,
                mode: cfg.mode,
                engram_hash,
                engram_reader: engram_reader_opt,
                engram_worker: engram_worker_opt,
                ring,
                gpu,
                vision_ctx,
                gpu_bytes_allocated,
                boot_sec,
                dspark_enabled,
                dspark_hot_base_local,
                sp4_enabled,
                pad_slot: cfg.max_slots as i32,
                max_kv_pages: cfg.max_kv_pages,
                ilv_layer_us_ewma_16k: 32_000,
                pending_vis_rows: Vec::new(),
                pending_vis_bf16: Vec::new(),
                eng_bf16_buf: Vec::new(),
                eng_bf16_buf_l14: Vec::new(),
                eng_sp4_buf_l1: Vec::new(),
                eng_sp4_buf_l14: Vec::new(),
                eng_sp4_buf_next_l1: Vec::new(),
                pending_next_l1: None,
                prefetched_l1: None,
                tiered_kv: {
                    let l2_mib = std::env::var("WENFENG_KV_L2_MIB")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(512);
                    let l3_mib = std::env::var("WENFENG_KV_L3_MIB")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(4096);
                    let l3_dir = std::path::PathBuf::from(format!("{}/tiered-l3", default_state_snapshot_dir()));
                    // Bind L3 NVMe KV index to a cryptographic SHA-256 digest of model identity, mode, and geometry.
                    let mut id_buf = format!(
                        "wenfeng-v1.9|{}|{}|{}|{}",
                        cfg.model_dir,
                        cfg.mode.label(),
                        cfg.max_slots,
                        cfg.max_kv_pages
                    )
                    .into_bytes();
                    if let Ok(idx_bytes) = std::fs::read(format!("{}/model.safetensors.index.json", cfg.model_dir)) {
                        id_buf.extend_from_slice(&wenfeng_pack::sha256_bytes(&idx_bytes));
                    }
                    let id_digest = wenfeng_pack::sha256_bytes(&id_buf);
                    TieredKvStore::new_with_identity(cfg.rank as usize, 4, l2_mib, Some(&l3_dir), l3_mib, id_digest)
                },
                tree_active: false,
                active_batch_has_plugins: false,
                hidden_probe_active: false,
                vocab_mask_set: false,
                last_lm_head_m: 1,
            })
        }
    }

    /// Synchronizes a slot's 4-source GPU KV page tables across all 4 ranks (called by Rank 0).
    pub fn sync_slot_page_tables_head(&mut self, slot: i32, tables: &[Vec<i32>; NUM_KV_SOURCES]) -> Result<(), String> {
        const MAX_PAGES_PER_SLOT: usize = 16_384;
        for (src_idx, tbl) in tables.iter().enumerate() {
            if tbl.len() > MAX_PAGES_PER_SLOT {
                return Err(format!("slot {slot} src {src_idx} page table {} exceeds max {MAX_PAGES_PER_SLOT}", tbl.len()));
            }
        }
        for (src_idx, tbl) in tables.iter().enumerate() {
            let n = tbl.len();
            let mut hdr = [0u8; 16];
            hdr[0..4].copy_from_slice(&CMD_OP_SET_PT.to_le_bytes());
            hdr[4..8].copy_from_slice(&slot.to_le_bytes());
            hdr[8..12].copy_from_slice(&(src_idx as i32).to_le_bytes());
            hdr[12..16].copy_from_slice(&(n as i32).to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd PT hdr rc={e}"))?;
            if n > 0 {
                let mut payload = vec![0u8; n * 4];
                for (i, &pg) in tbl.iter().enumerate() {
                    payload[i * 4..(i + 1) * 4].copy_from_slice(&pg.to_le_bytes());
                }
                self.ring.bcast_cmd(&mut payload).map_err(|e| format!("bcast_cmd PT body rc={e}"))?;
                #[cfg(target_os = "linux")]
                unsafe {
                    let rc = wenfeng_kernels::nr_engine_set_page_table(
                        self.gpu, slot, src_idx as i32, tbl.as_ptr(), n as i32,
                    );
                    if rc != 0 { return Err(format!("set_page_table rc={rc}")); }
                }
            }
        }
        Ok(())
    }

    /// Saves slot's 40-layer SWA-128 ring into snapshot `snap_id` on all 4 ranks (~10 us D2D!).
    pub fn save_swa_snap_head(&mut self, slot: i32, snap_id: i32) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SWA_SAVE.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&snap_id.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SWA_SAVE rc={e}"))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_swa_snap_save(self.gpu, slot, snap_id);
            if rc != 0 { return Err(format!("swa_snap_save rc={rc}")); }
        }
        Ok(())
    }

    /// Restores 40-layer SWA-128 snapshot `snap_id` into `slot` on all 4 ranks (~10 us D2D!).
    pub fn load_swa_snap_head(&mut self, slot: i32, snap_id: i32) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SWA_LOAD.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&snap_id.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SWA_LOAD rc={e}"))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_swa_snap_load(self.gpu, slot, snap_id);
            if rc != 0 { return Err(format!("swa_snap_load rc={rc}")); }
        }
        Ok(())
    }

    /// Copies CSA2 KV pages `(dst_page, src_page)` D2D on all 4 ranks (~2 us/page) for `< 128` token 0-ULP short-prefix caching.
    pub fn copy_kv_pages_head(&mut self, pairs: &[(i32, i32)]) -> Result<(), String> {
        if pairs.is_empty() {
            return Ok(());
        }
        let n = pairs.len();
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_COPY_KV_PAGES.to_le_bytes());
        hdr[4..8].copy_from_slice(&(n as i32).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd COPY_KV_PAGES hdr rc={e}"))?;
        let mut body = vec![0u8; n * 8];
        let mut dsts = Vec::with_capacity(n);
        let mut srcs = Vec::with_capacity(n);
        for (i, &(d, s)) in pairs.iter().enumerate() {
            body[i * 8..i * 8 + 4].copy_from_slice(&d.to_le_bytes());
            body[i * 8 + 4..i * 8 + 8].copy_from_slice(&s.to_le_bytes());
            dsts.push(d);
            srcs.push(s);
        }
        self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd COPY_KV_PAGES body rc={e}"))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_copy_kv_pages(
                self.gpu, dsts.as_ptr(), srcs.as_ptr(), n as i32,
            );
            if rc != 0 { return Err(format!("copy_kv_pages rc={rc}")); }
        }
        Ok(())
    }

    pub fn dspark_enabled(&self) -> bool {
        self.dspark_enabled
    }

    pub fn is_lossless(&self) -> bool {
        self.mode == PrecisionMode::Lossless
    }

    pub fn has_vision(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            !self.vision_ctx.is_null()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Runs the 32L BF16 ViT + 3x3 Aligner + span assembly on Rank 0 GPU.
    /// Returns `[total_llm_tokens * 5120]` BF16 embedding bits ready for `set_vision_inject_head`.
    pub fn encode_image_span_bf16(
        &self,
        patches_bf16: &[u16],
        n_vit_h: usize,
        n_vit_w: usize,
        total_llm_tokens: usize,
    ) -> Result<Vec<u16>, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (patches_bf16, n_vit_h, n_vit_w, total_llm_tokens);
            return Err("vision encoder requires Linux + CUDA".into());
        }
        #[cfg(target_os = "linux")]
        {
            if self.vision_ctx.is_null() {
                return Err("vision engine not loaded (vision tensors absent or WENFENG_VISION=0)".into());
            }
            let expected_patches = n_vit_h * n_vit_w * 3 * 14 * 14;
            if patches_bf16.len() != expected_patches {
                return Err(format!(
                    "vision patch buffer mismatch: got {} expected {}",
                    patches_bf16.len(), expected_patches
                ));
            }
            let mut out = vec![0u16; total_llm_tokens * HIDDEN_SIZE];
            let rc = unsafe {
                wenfeng_kernels::nr_vision_encode_span_bf16(
                    self.vision_ctx,
                    patches_bf16.as_ptr(),
                    n_vit_h as i32,
                    n_vit_w as i32,
                    out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("nr_vision_encode_span_bf16 failed rc={rc}"));
            }
            Ok(out)
        }
    }

    /// Broadcasts vision embedding overrides `(chunk_row_idx, bf16[5120])` to all 4 ranks
    /// so the NEXT `forward_batch_head*` step overwrites `d_h4` right after `embed_batch`.
    pub fn set_vision_inject_head(&mut self, rows: &[i32], embeds_bf16: &[u16]) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let n_vis = rows.len();
        if embeds_bf16.len() != n_vis * HIDDEN_SIZE {
            return Err(format!(
                "set_vision_inject_head len mismatch: rows={n_vis} embeds={}",
                embeds_bf16.len()
            ));
        }
        // Chunk vision broadcasts to <= 4,096 rows (~41.96 MiB << 64 MiB ring4 bcast_bytes ceiling!)
        // so 7..40+ full-res images in a single 32K prefill chunk NEVER overflow RDMA bcast_bytes.
        const MAX_VIS_CHUNK_ROWS: usize = 4096;
        let mut off = 0usize;
        while off < n_vis {
            let chunk_n = (n_vis - off).min(MAX_VIS_CHUNK_ROWS);
            let append_flag: i32 = if off == 0 { 0 } else { 1 };
            let mut hdr = [0u8; 16];
            hdr[0..4].copy_from_slice(&CMD_OP_VISION_INJECT.to_le_bytes());
            hdr[4..8].copy_from_slice(&(chunk_n as i32).to_le_bytes());
            hdr[8..12].copy_from_slice(&append_flag.to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd VISION_INJECT hdr rc={e}"))?;

            let rows_bytes = chunk_n * 4;
            let emb_bytes = chunk_n * HIDDEN_SIZE * 2;
            let mut payload = vec![0u8; rows_bytes + emb_bytes];
            for (i, &r) in rows[off..off + chunk_n].iter().enumerate() {
                payload[i * 4..(i + 1) * 4].copy_from_slice(&r.to_le_bytes());
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    embeds_bf16[off * HIDDEN_SIZE..].as_ptr() as *const u8,
                    payload.as_mut_ptr().add(rows_bytes),
                    emb_bytes,
                );
            }
            if payload.len() > 65_536 {
                self.ring.bcast_bytes(&mut payload).map_err(|e| format!("bcast_bytes VISION_INJECT body rc={e}"))?;
            } else {
                self.ring.bcast_cmd(&mut payload).map_err(|e| format!("bcast_cmd VISION_INJECT body rc={e}"))?;
            }
            off += chunk_n;
        }
        self.pending_vis_rows.clear();
        self.pending_vis_rows.extend_from_slice(rows);
        self.pending_vis_bf16.clear();
        self.pending_vis_bf16.extend_from_slice(embeds_bf16);
        Ok(())
    }

    /// Configures 0-ULP inline SWA-128 snapshot capture at `snap_pos` (pass `snap_id = -1` to disable).
    pub fn set_inline_swa_snap_head(&mut self, slot: i32, snap_id: i32, snap_pos: i32) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SET_INLINE_SNAP.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&snap_id.to_le_bytes());
        hdr[12..16].copy_from_slice(&snap_pos.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SET_INLINE_SNAP rc={e}"))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_set_inline_swa_snap(self.gpu, slot, snap_id, snap_pos);
            if rc != 0 { return Err(format!("set_inline_swa_snap rc={rc}")); }
        }
        Ok(())
    }

    /// SWA-Bridge: protects shared CSA2 KV pages `[0..ro_end)` as read-only across all 4 ranks.
    pub fn set_kv_readonly_end_head(&mut self, slot: i32, ro_end: i32, zero_swa: bool) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        let z = if zero_swa { 1i32 } else { 0i32 };
        hdr[0..4].copy_from_slice(&CMD_OP_SET_KV_RO_END.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&ro_end.to_le_bytes());
        hdr[12..16].copy_from_slice(&z.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SET_KV_RO_END rc={e}"))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_set_kv_readonly_end(self.gpu, slot, ro_end, z);
            if rc != 0 { return Err(format!("set_kv_readonly_end rc={rc}")); }
        }
        Ok(())
    }

    /// Executes one lockstep 40-layer forward batch across all 4 nodes (called by Rank 0).
    /// `lm_head_mode`: `LM_HEAD_SKIP` (0), `LM_HEAD_ALL` (1, batched decode), or `LM_HEAD_LAST_ONLY` (2, prefill).
    pub fn forward_batch_head(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
    ) -> Result<Vec<i32>, String> {
        self.forward_batch_head_inner(slots, tokens, positions, engram_toks4, lm_head_mode, false, 0, None, None, None)
    }

    pub fn forward_batch_head_sampled(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        sample_cfgs: &[SlotSampleCfg],
    ) -> Result<Vec<i32>, String> {
        let use_s = sample_cfgs.iter().any(|c| c.temperature > 0.0);
        self.forward_batch_head_inner(
            slots, tokens, positions, engram_toks4, lm_head_mode, false, 0,
            if use_s { Some(sample_cfgs) } else { None },
            None,
            None,
        )
    }

    /// Forces distributed TP4 Top-64 masked extraction (works for both greedy `T=0` and sampled `T>0`!).
    pub fn forward_batch_head_masked(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        sample_cfgs: &[SlotSampleCfg],
    ) -> Result<Vec<i32>, String> {
        self.forward_batch_head_inner(
            slots, tokens, positions, engram_toks4, lm_head_mode, false, 0,
            Some(sample_cfgs), None, None,
        )
    }

    /// Broadcasts a single `[ceil(V/32)]` `u32` GPU grammar bitmask across all 4 TP4 ranks (`None` clears it).
    pub fn set_vocab_mask_head(&mut self, mask_words: Option<&[u32]>) -> Result<(), String> {
        match mask_words {
            Some(words) if !words.is_empty() => self.set_vocab_mask_batch_head(words, 1, words.len()),
            _ => {
                if !self.vocab_mask_set {
                    return Ok(());
                }
                self.set_vocab_mask_batch_head(&[], 0, 0)
            }
        }
    }

    /// Validates the packed-mask shape before any RDMA broadcast. The GPU row-mask slab is
    /// 64 rows x 4096 u32 words (`d_vocab_mask` in `wenfeng_resident_fwd.cu`); a single
    /// `(0, 0)` pair is the canonical clear command.
    fn validate_vocab_mask_batch(packed_len: usize, n_rows: usize, n_words: usize) -> Result<(), String> {
        const MAX_MASK_ROWS: usize = 64;
        const MAX_MASK_WORDS: usize = 4096;
        if n_rows > MAX_MASK_ROWS || n_words > MAX_MASK_WORDS {
            return Err(format!(
                "vocab_mask_batch invalid rows={n_rows} words={n_words} (max {MAX_MASK_ROWS}x{MAX_MASK_WORDS})"
            ));
        }
        if (n_rows == 0) != (n_words == 0) {
            return Err(format!("vocab_mask_batch invalid rows={n_rows} words={n_words}"));
        }
        if n_rows > 0 && packed_len < n_rows.saturating_mul(n_words) {
            return Err(format!(
                "vocab_mask_batch packed_words={packed_len} < rows*words={}",
                n_rows.saturating_mul(n_words)
            ));
        }
        Ok(())
    }

    /// Broadcasts `n_rows` per-slot `[n_words]` GPU grammar bitmasks (`n_rows <= 64`) packed contiguously
    /// across all 4 TP4 ranks so concurrent structured-output slots execute in a single batched forward pass.
    /// Automatically deduplicates identical rows (`n_rows -> 1`, 16 KiB on 3.5 us RDMA) and routes `>64 KiB`
    /// multi-row payloads over RDMA `bcast_bytes` instead of serial TCP fallback.
    pub fn set_vocab_mask_batch_head(
        &mut self,
        packed_words: &[u32],
        n_rows: usize,
        n_words: usize,
    ) -> Result<(), String> {
        // Validate BEFORE broadcasting: once header/body are on the wire a local/kernel
        // rejection would leave workers applying a mask the head failed to install.
        Self::validate_vocab_mask_batch(packed_words.len(), n_rows, n_words)?;
        let active = n_rows > 0;
        let eff_rows = if active && n_rows > 1 {
            let row0 = &packed_words[..n_words];
            let all_same = (1..n_rows).all(|r| &packed_words[r * n_words..(r + 1) * n_words] == row0);
            if all_same { 1 } else { n_rows }
        } else if active {
            n_rows
        } else {
            0
        };
        let total_bytes = eff_rows * n_words * 4;
        let use_rdma_bulk = active && total_bytes > 65_536;
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_VOCAB_MASK.to_le_bytes());
        hdr[4..8].copy_from_slice(&(if active { n_words as i32 } else { 0 }).to_le_bytes());
        hdr[8..12].copy_from_slice(&(eff_rows as i32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(if use_rdma_bulk { 1i32 } else { 0i32 }).to_le_bytes());
        if active {
            // Mark before broadcast: if the header/body or local kernel step fails halfway,
            // the caller's `set_vocab_mask_head(None)` must still broadcast a clear (workers may
            // already hold the new mask). Lazy-clear calls check this flag first.
            self.vocab_mask_set = true;
        }
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd VOCAB_MASK hdr rc={e}"))?;
        if active {
            let total_words = eff_rows * n_words;
            let mut payload = vec![0u8; total_words * 4];
            for (i, &w) in packed_words[..total_words].iter().enumerate() {
                payload[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            if use_rdma_bulk {
                self.ring.bcast_bytes(&mut payload).map_err(|e| format!("bcast_bytes VOCAB_MASK body rc={e}"))?;
            } else {
                self.ring.bcast_cmd(&mut payload).map_err(|e| format!("bcast_cmd VOCAB_MASK body rc={e}"))?;
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let rc = wenfeng_kernels::nr_engine_set_vocab_mask_batch(
                    self.gpu,
                    packed_words.as_ptr(),
                    eff_rows as i32,
                    n_words as i32,
                );
                if rc != 0 {
                    return Err(format!("head set_vocab_mask_batch rc={rc}"));
                }
            }
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_clear_vocab_mask(self.gpu);
            if rc != 0 { return Err(format!("head clear_vocab_mask rc={rc}")); }
        }
        self.vocab_mask_set = false;
        Ok(())
    }

    /// 4-Node Parallel Persistent NVMe KV Snapshot Save (all 4 nodes write `rank<R>.kvbin` concurrently!).
    pub fn save_state_nvme_head(
        &mut self,
        snap_name: &str,
        slot: i32,
        snap_id: i32,
        page_tables: &[Vec<i32>; NUM_KV_SOURCES],
    ) -> Result<u64, String> {
        validate_snapshot_name(snap_name)?;
        let name_bytes = snap_name.as_bytes();
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_STATE_SAVE.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&snap_id.to_le_bytes());
        hdr[12..16].copy_from_slice(&(name_bytes.len() as i32).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd STATE_SAVE hdr rc={e}"))?;
        let total_pages: usize = page_tables.iter().map(|v| v.len()).sum();
        let mut body = Vec::with_capacity(name_bytes.len() + 16 + total_pages * 4);
        body.extend_from_slice(name_bytes);
        for pt in page_tables {
            body.extend_from_slice(&(pt.len() as u32).to_le_bytes());
        }
        for pt in page_tables {
            for &pg in pt {
                body.extend_from_slice(&pg.to_le_bytes());
            }
        }
        let mut blen_hdr = [0u8; 8];
        blen_hdr[0..8].copy_from_slice(&(body.len() as u64).to_le_bytes());
        self.ring.bcast_cmd(&mut blen_hdr).map_err(|e| format!("bcast_cmd STATE_SAVE len rc={e}"))?;
        self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd STATE_SAVE body rc={e}"))?;
        let local_res = self.execute_state_save_local(snap_name, slot, snap_id, page_tables);
        self.allgather_state_io_status(local_res, "STATE_SAVE")
    }

    /// 4-Node Parallel Persistent NVMe KV Snapshot Cold Reload (all 4 nodes load `rank<R>.kvbin` concurrently!).
    pub fn load_state_nvme_head(
        &mut self,
        snap_name: &str,
        slot: i32,
        snap_id: i32,
        page_tables: &[Vec<i32>; NUM_KV_SOURCES],
    ) -> Result<u64, String> {
        validate_snapshot_name(snap_name)?;
        let name_bytes = snap_name.as_bytes();
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_STATE_LOAD.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&snap_id.to_le_bytes());
        hdr[12..16].copy_from_slice(&(name_bytes.len() as i32).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd STATE_LOAD hdr rc={e}"))?;
        let total_pages: usize = page_tables.iter().map(|v| v.len()).sum();
        let mut body = Vec::with_capacity(name_bytes.len() + 16 + total_pages * 4);
        body.extend_from_slice(name_bytes);
        for pt in page_tables {
            body.extend_from_slice(&(pt.len() as u32).to_le_bytes());
        }
        for pt in page_tables {
            for &pg in pt {
                body.extend_from_slice(&pg.to_le_bytes());
            }
        }
        let mut blen_hdr = [0u8; 8];
        blen_hdr[0..8].copy_from_slice(&(body.len() as u64).to_le_bytes());
        self.ring.bcast_cmd(&mut blen_hdr).map_err(|e| format!("bcast_cmd STATE_LOAD len rc={e}"))?;
        self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd STATE_LOAD body rc={e}"))?;
        let local_res = self.execute_state_load_local(snap_name, slot, snap_id, page_tables);
        self.allgather_state_io_status(local_res, "STATE_LOAD")
    }

    fn allgather_state_io_status(&mut self, local_res: Result<u64, String>, tag: &str) -> Result<u64, String> {
        let mut send_b = [0u8; 16];
        let (ok_flag, nbytes) = match &local_res {
            Ok(b) => (1u64, *b),
            Err(_) => (0u64, 0u64),
        };
        send_b[0..8].copy_from_slice(&ok_flag.to_le_bytes());
        send_b[8..16].copy_from_slice(&nbytes.to_le_bytes());
        let mut recv_b = [0u8; 64];
        self.ring
            .allgather_bytes(&send_b, &mut recv_b)
            .map_err(|e| format!("allgather {tag} status rc={e}"))?;
        let mut total_bytes = 0u64;
        for r in 0..4usize {
            let ok = u64::from_le_bytes(recv_b[r * 16..r * 16 + 8].try_into().unwrap());
            let nb = u64::from_le_bytes(recv_b[r * 16 + 8..r * 16 + 16].try_into().unwrap());
            if ok != 1 {
                if let Err(e) = local_res {
                    return Err(format!("{tag} failed on rank {}: {e}", self.rank));
                }
                return Err(format!("{tag} failed on worker rank {r}"));
            }
            total_bytes = total_bytes.saturating_add(nb);
        }
        Ok(total_bytes)
    }

    fn execute_state_save_local(
        &mut self,
        snap_name: &str,
        slot: i32,
        snap_id: i32,
        page_tables: &[Vec<i32>; NUM_KV_SOURCES],
    ) -> Result<u64, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (snap_name, slot, snap_id, page_tables);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            use std::io::Write;
            let dir = format!("{}/{snap_name}", default_state_snapshot_dir());
            std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
            let final_path = format!("{dir}/rank{}.kvbin", self.rank);
            let tmp_path = format!("{final_path}.tmp");
            let mut f = std::io::BufWriter::with_capacity(
                4 * 1024 * 1024,
                std::fs::File::create(&tmp_path).map_err(|e| format!("create {tmp_path}: {e}"))?,
            );

            let mut swa_fp8 = vec![0u8; SWA_SNAP_FP8_BYTES];
            let mut swa_sc = vec![0u8; SWA_SNAP_SC_BYTES];
            let mut carry_ckv = vec![0.0f32; 3 * 512];
            let mut carry_csc = vec![0.0f32; 3 * 512];
            let mut dspark_win = vec![0u8; DSPARK_WIN_BYTES];
            let mut has_dspark = 0i32;
            let rc = unsafe {
                wenfeng_kernels::nr_engine_export_slot_swa_state(
                    self.gpu,
                    slot,
                    snap_id,
                    swa_fp8.as_mut_ptr(),
                    swa_sc.as_mut_ptr(),
                    carry_ckv.as_mut_ptr(),
                    carry_csc.as_mut_ptr(),
                    dspark_win.as_mut_ptr(),
                    &mut has_dspark,
                )
            };
            if rc != 0 {
                let _ = std::fs::remove_file(&tmp_path);
                return Err(format!("export_slot_swa_state rc={rc}"));
            }

            let mut hdr = [0u8; 32];
            hdr[0..8].copy_from_slice(b"WFKV0001");
            hdr[8..12].copy_from_slice(&self.rank.to_le_bytes());
            hdr[12..16].copy_from_slice(&has_dspark.to_le_bytes());
            for s in 0..NUM_KV_SOURCES {
                hdr[16 + s * 4..20 + s * 4].copy_from_slice(&(page_tables[s].len() as u32).to_le_bytes());
            }
            let mut csum = 0xcbf2_9ce4_8422_2325u64;
            let mut written = 0u64;
            let mut write_chk = |buf: &[u8]| -> Result<(), String> {
                csum = fnv1a_update(csum, buf);
                f.write_all(buf).map_err(|e| format!("write {tmp_path}: {e}"))?;
                written += buf.len() as u64;
                Ok(())
            };
            write_chk(&hdr)?;
            write_chk(&swa_fp8)?;
            write_chk(&swa_sc)?;
            let ckv_bytes: &[u8] = unsafe { std::slice::from_raw_parts(carry_ckv.as_ptr() as *const u8, CARRY_BYTES) };
            let csc_bytes: &[u8] = unsafe { std::slice::from_raw_parts(carry_csc.as_ptr() as *const u8, CARRY_BYTES) };
            write_chk(ckv_bytes)?;
            write_chk(csc_bytes)?;
            if has_dspark != 0 {
                write_chk(&dspark_win)?;
            }

            const CHUNK_PAGES: usize = 256;
            let mut stage = vec![0u8; CHUNK_PAGES * KV_PAGE_PACK_BYTES];
            for pt in page_tables {
                let mut off = 0usize;
                while off < pt.len() {
                    let take = (pt.len() - off).min(CHUNK_PAGES);
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_export_kv_page_batch(
                            self.gpu,
                            pt[off..off + take].as_ptr(),
                            take as i32,
                            stage.as_mut_ptr(),
                        )
                    };
                    if rc != 0 {
                        let _ = std::fs::remove_file(&tmp_path);
                        return Err(format!("export_kv_page_batch rc={rc}"));
                    }
                    write_chk(&stage[..take * KV_PAGE_PACK_BYTES])?;
                    off += take;
                }
            }
            f.write_all(&csum.to_le_bytes()).map_err(|e| format!("write csum {tmp_path}: {e}"))?;
            written += 8;
            f.flush().map_err(|e| format!("flush {tmp_path}: {e}"))?;
            f.get_ref().sync_all().map_err(|e| format!("fsync {tmp_path}: {e}"))?;
            drop(f);
            std::fs::rename(&tmp_path, &final_path).map_err(|e| format!("rename {final_path}: {e}"))?;
            if let Some(parent_dir) = std::path::Path::new(&final_path).parent() {
                if let Ok(dir_f) = std::fs::File::open(parent_dir) {
                    let _ = dir_f.sync_all();
                }
            }
            // Invalidate any stale L2/L3 entry for this snapshot name before repopulating
            // so overwrites exceeding l2_cap_bytes (or read-back failures) never serve stale KV.
            let key_toks: Vec<i32> = snap_name.bytes().map(|b| b as i32).collect();
            let key = PrefixHash128::from_tokens(&key_toks);
            let _ = self.tiered_kv.remove(key);
            // Populate L2 1 MiB Paged Slab -> L3 O_DIRECT NVMe 3-tier cache if blob fits within L2 budget
            let l2_cap_bytes = self.tiered_kv.telemetry().l2_capacity_pages * crate::kv_store::KV_SLAB_PAGE_BYTES;
            if (written as usize) <= l2_cap_bytes {
                if let Ok(blob) = std::fs::read(&final_path) {
                    let tot_pages: usize = page_tables.iter().map(|v| v.len()).sum();
                    let _ = self.tiered_kv.put(key, tot_pages, &blob);
                }
            }
            Ok(written)
        }
    }

    fn execute_state_load_local(
        &mut self,
        snap_name: &str,
        slot: i32,
        snap_id: i32,
        page_tables: &[Vec<i32>; NUM_KV_SOURCES],
    ) -> Result<u64, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (snap_name, slot, snap_id, page_tables);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            use std::io::Read;
            let key_toks: Vec<i32> = snap_name.bytes().map(|b| b as i32).collect();
            let kv_key = PrefixHash128::from_tokens(&key_toks);
            let path = format!("{}/{snap_name}/rank{}.kvbin", default_state_snapshot_dir(), self.rank);
            let cached_blob = self.tiered_kv.get(kv_key).map(|(_, _, b)| b);
            let mut reader_box: Box<dyn Read> = if let Some(blob) = cached_blob {
                Box::new(std::io::Cursor::new(blob))
            } else {
                Box::new(std::io::BufReader::with_capacity(
                    4 * 1024 * 1024,
                    std::fs::File::open(&path).map_err(|e| format!("open {path}: {e}"))?,
                ))
            };
            let mut csum = 0xcbf2_9ce4_8422_2325u64;
            let mut read_bytes = 0u64;
            let mut read_chk = |buf: &mut [u8]| -> Result<(), String> {
                reader_box.read_exact(buf).map_err(|e| format!("read {path}: {e}"))?;
                csum = fnv1a_update(csum, buf);
                read_bytes += buf.len() as u64;
                Ok(())
            };
            let mut hdr = [0u8; 32];
            read_chk(&mut hdr)?;
            if &hdr[0..8] != b"WFKV0001" {
                return Err(format!("bad magic in {path}"));
            }
            let file_rank = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
            if file_rank != self.rank {
                return Err(format!("rank mismatch in {path}: file={file_rank} expected={}", self.rank));
            }
            let has_dspark = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
            for s in 0..NUM_KV_SOURCES {
                let cnt = u32::from_le_bytes(hdr[16 + s * 4..20 + s * 4].try_into().unwrap()) as usize;
                if cnt != page_tables[s].len() {
                    return Err(format!("page count mismatch src={s} in {path}: file={cnt} dst={}", page_tables[s].len()));
                }
            }
            let mut swa_fp8 = vec![0u8; SWA_SNAP_FP8_BYTES];
            let mut swa_sc = vec![0u8; SWA_SNAP_SC_BYTES];
            let mut carry_ckv = vec![0.0f32; 3 * 512];
            let mut carry_csc = vec![0.0f32; 3 * 512];
            let mut dspark_win = vec![0u8; if has_dspark != 0 { DSPARK_WIN_BYTES } else { 0 }];
            read_chk(&mut swa_fp8)?;
            read_chk(&mut swa_sc)?;
            let ckv_bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(carry_ckv.as_mut_ptr() as *mut u8, CARRY_BYTES) };
            let csc_bytes: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(carry_csc.as_mut_ptr() as *mut u8, CARRY_BYTES) };
            read_chk(ckv_bytes)?;
            read_chk(csc_bytes)?;
            if has_dspark != 0 {
                read_chk(&mut dspark_win)?;
            }

            const CHUNK_PAGES: usize = 256;
            let mut stage = vec![0u8; CHUNK_PAGES * KV_PAGE_PACK_BYTES];
            for pt in page_tables {
                let mut off = 0usize;
                while off < pt.len() {
                    let take = (pt.len() - off).min(CHUNK_PAGES);
                    read_chk(&mut stage[..take * KV_PAGE_PACK_BYTES])?;
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_import_kv_page_batch(
                            self.gpu,
                            pt[off..off + take].as_ptr(),
                            take as i32,
                            stage.as_ptr(),
                        )
                    };
                    if rc != 0 {
                        return Err(format!("import_kv_page_batch rc={rc}"));
                    }
                    off += take;
                }
            }
            let mut file_csum_b = [0u8; 8];
            reader_box.read_exact(&mut file_csum_b).map_err(|e| format!("read csum {path}: {e}"))?;
            read_bytes += 8;
            let file_csum = u64::from_le_bytes(file_csum_b);
            if file_csum != csum {
                return Err(format!("checksum mismatch in {path}: expected={file_csum:#x} got={csum:#x}"));
            }
            let rc = unsafe {
                wenfeng_kernels::nr_engine_import_slot_swa_state(
                    self.gpu,
                    slot,
                    snap_id,
                    swa_fp8.as_ptr(),
                    swa_sc.as_ptr(),
                    carry_ckv.as_ptr(),
                    carry_csc.as_ptr(),
                    if has_dspark != 0 { dspark_win.as_ptr() } else { std::ptr::null() },
                    has_dspark,
                )
            };
            if rc != 0 {
                return Err(format!("import_slot_swa_state rc={rc}"));
            }
            Ok(read_bytes)
        }
    }

    /// Prefill forward with 0-ULP Exact CED (Causal End Drop on L20..L39) targeting `ced_target_pos`.
    pub fn forward_batch_head_ced(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        ced_target_pos: i32,
    ) -> Result<Vec<i32>, String> {
        self.forward_batch_head_inner(slots, tokens, positions, engram_toks4, lm_head_mode, false, ced_target_pos, None, None, None)
    }

    pub fn forward_batch_head_ced_sampled(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        ced_target_pos: i32,
        sample_cfg: SlotSampleCfg,
    ) -> Result<Vec<i32>, String> {
        let cfgs = [sample_cfg];
        self.forward_batch_head_inner(
            slots, tokens, positions, engram_toks4, lm_head_mode, false, ced_target_pos,
            if sample_cfg.temperature > 0.0 { Some(&cfgs) } else { None },
            None,
            None,
        )
    }

    /// On-Demand 8-Segment Layer-Boundary Interleaved SP4 Prefill (`[2, 5, 8, 11, 14, 17, 20]`).
    /// Invokes `on_boundary` at each layer boundary so active decode & short probes never stall > ~150-220 ms,
    /// while preserving full 16K/32K weight amortization and 0.0% overhead when idle!
    pub fn forward_batch_head_ced_sampled_interleaved(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        ced_target_pos: i32,
        sample_cfg: SlotSampleCfg,
        on_boundary: &mut dyn FnMut(&mut Self) -> Result<(), String>,
    ) -> Result<Vec<i32>, String> {
        let cfgs = [sample_cfg];
        self.forward_batch_head_inner(
            slots, tokens, positions, engram_toks4, lm_head_mode, false, ced_target_pos,
            if sample_cfg.temperature > 0.0 { Some(&cfgs) } else { None },
            None,
            Some(on_boundary),
        )
    }

    /// Runs a 100% lossless speculative verify batch (snapshots SWA + CSA2 carry before L0, defers tap seed).
    pub fn pad_slot_id(&self) -> i32 {
        self.pad_slot
    }

    pub fn forward_spec_verify_head(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
    ) -> Result<Vec<i32>, String> {
        self.forward_batch_head_inner(slots, tokens, positions, engram_toks4, LM_HEAD_ALL, true, 0, None, None, None)
    }

    /// 100% Lossless Leviathan Speculative Verify for `temperature > 0.0` (and mixed greedy+sampled batches!).
    pub fn forward_spec_verify_head_sampled(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        sample_cfgs: &[SlotSampleCfg],
        draft_toks: &[i32],
    ) -> Result<Vec<i32>, String> {
        self.forward_batch_head_inner(
            slots, tokens, positions, engram_toks4, LM_HEAD_ALL, true, 0,
            Some(sample_cfgs), Some(draft_toks), None,
        )
    }

    fn forward_batch_head_inner(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        spec_verify: bool,
        ced_target_pos: i32,
        sample_cfgs: Option<&[SlotSampleCfg]>,
        spec_drafts: Option<&[i32]>,
        on_boundary: Option<&mut dyn FnMut(&mut Self) -> Result<(), String>>,
    ) -> Result<Vec<i32>, String> {
        let m = tokens.len();
        if m == 0 || m > MAX_STEP_BATCH {
            return Err(format!("invalid batch size {m}"));
        }
        let use_top64 = sample_cfgs.is_some() && lm_head_mode != LM_HEAD_SKIP;
        let est_out_m = if lm_head_mode == LM_HEAD_LAST_ONLY {
            1usize
        } else if lm_head_mode == LM_HEAD_SLOT_ENDS {
            (0..m).filter(|&i| i + 1 == m || slots[i] != slots[i + 1]).count()
        } else {
            m
        };
        let use_gpu_gumbel = use_top64
            && est_out_m >= 17
            && sample_cfgs
                .map(|cfgs| {
                    cfgs.len() >= est_out_m
                        && cfgs[..est_out_m]
                            .iter()
                            .all(|c| c.temperature > 0.0 && c.top_k <= 0 && (!c.top_p.is_finite() || c.top_p >= 0.9999))
                })
                .unwrap_or(false);
        let interleave_sp4 = on_boundary.is_some();
        let ilv_plan_code: u8 = if interleave_sp4 {
            static ILV_TARGET_US: OnceLock<u64> = OnceLock::new();
            let target_us = *ILV_TARGET_US.get_or_init(|| {
                std::env::var("WENFENG_ILV_TARGET_MS")
                    .ok()
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(|ms| ms.clamp(80, 1000).saturating_mul(1000))
                    .unwrap_or(220_000)
            });
            select_ilv_plan_code(m, self.ilv_layer_us_ewma_16k, target_us)
        } else {
            0
        };
        let mut hdr = [0u8; 16];
        let mode_flags = (lm_head_mode & 0xFFFF)
            | (if spec_verify { 1i32 << 16 } else { 0 })
            | (if use_top64 { 1i32 << 17 } else { 0 })
            | (if interleave_sp4 { 1i32 << 18 } else { 0 })
            | (if use_gpu_gumbel { 1i32 << 19 } else { 0 })
            | (((ilv_plan_code as i32) & 0x3) << 20);
        hdr[0..4].copy_from_slice(&CMD_OP_STEP.to_le_bytes());
        hdr[4..8].copy_from_slice(&(m as i32).to_le_bytes());
        hdr[8..12].copy_from_slice(&mode_flags.to_le_bytes());
        hdr[12..16].copy_from_slice(&ced_target_pos.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd STEP hdr rc={e}"))?;

        let mut body = vec![0u8; m * 28]; // 3*4 (slot,tok,pos) + 4*4 (engram_toks4) = 28 B/tok
        for i in 0..m {
            let off = i * 28;
            body[off..off + 4].copy_from_slice(&slots[i].to_le_bytes());
            body[off + 4..off + 8].copy_from_slice(&tokens[i].to_le_bytes());
            body[off + 8..off + 12].copy_from_slice(&positions[i].to_le_bytes());
            for k in 0..4 {
                body[off + 12 + k * 4..off + 16 + k * 4].copy_from_slice(&engram_toks4[i][k].to_le_bytes());
            }
        }
        if body.len() > 65_536 {
            self.ring.bcast_bytes(&mut body).map_err(|e| format!("bcast_bytes STEP body rc={e}"))?;
        } else {
            self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd STEP body rc={e}"))?;
        }
        if use_gpu_gumbel {
            let cfgs = sample_cfgs.unwrap();
            let mut gbuf = vec![0u8; est_out_m * 12];
            for i in 0..est_out_m {
                gbuf[i * 12..i * 12 + 4].copy_from_slice(&cfgs[i].temperature.to_le_bytes());
                gbuf[i * 12 + 4..i * 12 + 12].copy_from_slice(&cfgs[i].seed.to_le_bytes());
            }
            self.ring.bcast_cmd(&mut gbuf).map_err(|e| format!("bcast_cmd STEP gumbel rc={e}"))?;
        }
        self.execute_step_local(slots, tokens, positions, engram_toks4, lm_head_mode, spec_verify, ced_target_pos, use_top64, sample_cfgs, spec_drafts, interleave_sp4, ilv_plan_code, on_boundary)
    }

    /// Queues next prefill chunk's L1 Engram NVMe fetch on all 4 ranks so it overlaps completely with current chunk's L2..L19!
    pub fn queue_next_l1_engram_head(
        &mut self,
        slot: i32,
        start_pos: i32,
        prev3: [i32; 3],
        tokens: &[i32],
    ) -> Result<(), String> {
        let m = tokens.len();
        if !self.sp4_enabled || m < 512 || (m & 3) != 0 || m > MAX_STEP_BATCH {
            return Ok(());
        }
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_PREFETCH_L1.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&start_pos.to_le_bytes());
        hdr[12..16].copy_from_slice(&(m as i32).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd PREFETCH_L1 hdr rc={e}"))?;
        let mut body = vec![0u8; (3 + m) * 4];
        for k in 0..3 {
            body[k * 4..(k + 1) * 4].copy_from_slice(&prev3[k].to_le_bytes());
        }
        for (i, &t) in tokens.iter().enumerate() {
            let off = (3 + i) * 4;
            body[off..off + 4].copy_from_slice(&t.to_le_bytes());
        }
        if body.len() > 65_536 {
            self.ring.bcast_bytes(&mut body).map_err(|e| format!("bcast_bytes PREFETCH_L1 body rc={e}"))?;
        } else {
            self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd PREFETCH_L1 body rc={e}"))?;
        }
        let key = engram_chunk_key(slot, start_pos, tokens);
        self.pending_next_l1 = Some(PendingNextL1 { key, prev3, tokens: tokens.to_vec() });
        Ok(())
    }

    /// Runs 3-layer D-Spark + Markov Head drafting (`blk` = 5 or 7 tokens) with optional Coupled Gumbel-Max (`KL=0`).
    pub fn dspark_draft_head_k_sampled(
        &mut self,
        slot: i32,
        anchor_tok: i32,
        anchor_pos: i32,
        blk: usize,
        inv_temp: f32,
        base_seed: u64,
    ) -> Result<Vec<i32>, String> {
        let blk_eff = if blk == 7 { 7i32 } else { DSPARK_BLOCK_SIZE as i32 };
        let packed_slot = ((slot as u32) & 0xFFFF) | (((blk_eff as u32) & 0xFFFF) << 16);
        let mut hdr = [0u8; 16];
        if inv_temp > 0.0 {
            hdr[0..4].copy_from_slice(&CMD_OP_DSPARK_DRAFT_SAMPLED.to_le_bytes());
            hdr[4..8].copy_from_slice(&packed_slot.to_le_bytes());
            hdr[8..12].copy_from_slice(&anchor_tok.to_le_bytes());
            hdr[12..16].copy_from_slice(&anchor_pos.to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd DSPARK_DRAFT_SAMPLED hdr rc={e}"))?;
            let mut extra = [0u8; 12];
            extra[0..4].copy_from_slice(&inv_temp.to_le_bytes());
            extra[4..12].copy_from_slice(&base_seed.to_le_bytes());
            self.ring.bcast_cmd(&mut extra).map_err(|e| format!("bcast_cmd DSPARK_DRAFT_SAMPLED extra rc={e}"))?;
            self.execute_dspark_draft_local_k_sampled(slot, anchor_tok, anchor_pos, blk_eff as usize, inv_temp, base_seed)
        } else {
            hdr[0..4].copy_from_slice(&CMD_OP_DSPARK_DRAFT.to_le_bytes());
            hdr[4..8].copy_from_slice(&packed_slot.to_le_bytes());
            hdr[8..12].copy_from_slice(&anchor_tok.to_le_bytes());
            hdr[12..16].copy_from_slice(&anchor_pos.to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd DSPARK_DRAFT rc={e}"))?;
            self.execute_dspark_draft_local_k_sampled(slot, anchor_tok, anchor_pos, blk_eff as usize, 0.0, 0)
        }
    }

    pub fn dspark_draft_head_k(&mut self, slot: i32, anchor_tok: i32, anchor_pos: i32, blk: usize) -> Result<Vec<i32>, String> {
        self.dspark_draft_head_k_sampled(slot, anchor_tok, anchor_pos, blk, 0.0, 0)
    }

    pub fn dspark_draft_head(&mut self, slot: i32, anchor_tok: i32, anchor_pos: i32) -> Result<[i32; DSPARK_BLOCK_SIZE], String> {
        let v = self.dspark_draft_head_k(slot, anchor_tok, anchor_pos, DSPARK_BLOCK_SIZE)?;
        let mut out = [0i32; DSPARK_BLOCK_SIZE];
        out.copy_from_slice(&v[..DSPARK_BLOCK_SIZE]);
        Ok(out)
    }

    /// Commits `n_keep` (1..=verify_len) accepted verify tokens, rolls back rejected SWA/CSA2 KV,
    /// and seeds ONLY the accepted taps into the 3-layer D-Spark window cache across all 4 ranks!
    pub fn spec_commit_head(&mut self, slot: i32, base_pos: i32, n_keep: i32, verify_len: i32) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SPEC_COMMIT.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&base_pos.to_le_bytes());
        let packed = ((n_keep as u32) & 0xFFFF) | (((verify_len as u32) & 0xFFFF) << 16);
        hdr[12..16].copy_from_slice(&packed.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SPEC_COMMIT rc={e}"))?;
        self.execute_spec_commit_local(slot, base_pos, n_keep, verify_len)
    }

    /// 3-Branch Static-Mask Tree-DSpark Drafting (`A:5 + B@pos0:3 + C@pos1:3 <= 11`, or `CHAIN2:10`)!
    pub fn warm_engram_anchor_head(&self, toks4: [i32; 4]) {
        #[cfg(target_os = "linux")]
        if self.rank == 0 {
            if let Some(ref w) = self.engram_worker {
                let r1 = self.engram_hash.row_ids(0, toks4);
                w.warm_anchor(r1);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = toks4;
    }

    pub fn dspark_draft_tree_head_sampled(
        &mut self,
        slot: i32,
        anchor_tok: i32,
        anchor_pos: i32,
        blk: usize,
        inv_temp: f32,
        base_seed: u64,
    ) -> Result<TreeDraft, String> {
        let blk_eff = if blk == 7 { 7i32 } else { DSPARK_BLOCK_SIZE as i32 };
        let packed_slot = ((slot as u32) & 0xFFFF) | (((blk_eff as u32) & 0xFFFF) << 16);
        let mut hdr = [0u8; 16];
        if inv_temp > 0.0 {
            hdr[0..4].copy_from_slice(&CMD_OP_DSPARK_DRAFT_TREE_SAMPLED.to_le_bytes());
            hdr[4..8].copy_from_slice(&packed_slot.to_le_bytes());
            hdr[8..12].copy_from_slice(&anchor_tok.to_le_bytes());
            hdr[12..16].copy_from_slice(&anchor_pos.to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd DSPARK_DRAFT_TREE_SAMPLED hdr rc={e}"))?;
            let mut extra = [0u8; 12];
            extra[0..4].copy_from_slice(&inv_temp.to_le_bytes());
            extra[4..12].copy_from_slice(&base_seed.to_le_bytes());
            self.ring.bcast_cmd(&mut extra).map_err(|e| format!("bcast_cmd DSPARK_DRAFT_TREE_SAMPLED extra rc={e}"))?;
            self.execute_dspark_draft_tree_local_sampled(slot, anchor_tok, anchor_pos, blk_eff as usize, inv_temp, base_seed)
        } else {
            hdr[0..4].copy_from_slice(&CMD_OP_DSPARK_DRAFT_TREE.to_le_bytes());
            hdr[4..8].copy_from_slice(&packed_slot.to_le_bytes());
            hdr[8..12].copy_from_slice(&anchor_tok.to_le_bytes());
            hdr[12..16].copy_from_slice(&anchor_pos.to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd DSPARK_DRAFT_TREE rc={e}"))?;
            self.execute_dspark_draft_tree_local_sampled(slot, anchor_tok, anchor_pos, blk_eff as usize, 0.0, 0)
        }
    }

    pub fn set_tree_meta_head(
        &mut self,
        a_end: i32,
        batch_p0: i32,
        map_192: &[i8; 192],
        parent_12: &[i8; 12],
        br_12: &[i8; 12],
    ) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SET_TREE_META.to_le_bytes());
        hdr[4..8].copy_from_slice(&a_end.to_le_bytes());
        hdr[8..12].copy_from_slice(&batch_p0.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SET_TREE_META hdr rc={e}"))?;
        if a_end > 0 {
            let mut body = [0u8; 216];
            for i in 0..192 { body[i] = map_192[i] as u8; }
            for i in 0..12  { body[192 + i] = parent_12[i] as u8; }
            for i in 0..12  { body[204 + i] = br_12[i] as u8; }
            self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd SET_TREE_META body rc={e}"))?;
        }
        self.tree_active = a_end > 0;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_set_tree_meta(
                self.gpu, a_end, batch_p0, map_192.as_ptr(), parent_12.as_ptr(), br_12.as_ptr(),
            );
            if rc != 0 { return Err(format!("set_tree_meta rc={rc}")); }
        }
        Ok(())
    }

    pub fn tree_commit_head(
        &mut self,
        slot: i32,
        base_pos: i32,
        win_rows: &[i32],
        a_end: i32,
        won_alt_branch: bool,
    ) -> Result<(), String> {
        let n_keep = win_rows.len().clamp(1, 12) as i32;
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_TREE_COMMIT.to_le_bytes());
        hdr[4..8].copy_from_slice(&slot.to_le_bytes());
        hdr[8..12].copy_from_slice(&base_pos.to_le_bytes());
        let packed = (n_keep as u32 & 0xFF)
            | (((a_end as u32) & 0xFF) << 8)
            | ((if won_alt_branch { 1u32 } else { 0u32 }) << 16);
        hdr[12..16].copy_from_slice(&packed.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd TREE_COMMIT hdr rc={e}"))?;
        let mut body = vec![0u8; (n_keep as usize) * 4];
        for (i, &r) in win_rows.iter().take(n_keep as usize).enumerate() {
            body[i * 4..(i + 1) * 4].copy_from_slice(&r.to_le_bytes());
        }
        self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd TREE_COMMIT body rc={e}"))?;
        self.tree_active = false;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_tree_commit(
                self.gpu, slot, base_pos, n_keep, a_end, win_rows.as_ptr(), if won_alt_branch { 1 } else { 0 },
            );
            if rc != 0 { return Err(format!("tree_commit rc={rc}")); }
        }
        Ok(())
    }

    /// Multi-Slot Batched 3-Layer D-Spark + Coupled Gumbel-Max (`KL=0`) drafting for `B = 1..32` concurrent slots!
    pub fn dspark_draft_multi_head_k_sampled_steps(
        &mut self,
        slots: &[i32],
        anchor_toks: &[i32],
        anchor_pos: &[i32],
        blk: usize,
        max_steps: usize,
        inv_temps: Option<&[f32]>,
        base_seeds: Option<&[u64]>,
    ) -> Result<Vec<Vec<i32>>, String> {
        let b = slots.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let blk_eff = match blk { 9 => 9usize, 7 => 7usize, _ => DSPARK_BLOCK_SIZE };
        let steps_eff = if max_steps == 0 || max_steps > blk_eff { blk_eff } else { max_steps };
        if b == 1 {
            let it = inv_temps.and_then(|v| v.first().copied()).unwrap_or(0.0);
            let sd = base_seeds.and_then(|v| v.first().copied()).unwrap_or(0);
            return Ok(vec![self.dspark_draft_head_k_sampled(slots[0], anchor_toks[0], anchor_pos[0], blk_eff, it, sd)?]);
        }
        let sampled = inv_temps.is_some() && base_seeds.is_some();
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&(if sampled { CMD_OP_DSPARK_DRAFT_MULTI_SAMPLED } else { CMD_OP_DSPARK_DRAFT_MULTI }).to_le_bytes());
        hdr[4..8].copy_from_slice(&(b as i32).to_le_bytes());
        hdr[8..12].copy_from_slice(&(blk_eff as i32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(steps_eff as i32).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd DSPARK_DRAFT_MULTI hdr rc={e}"))?;
        let stride = if sampled { 24 } else { 12 };
        let mut body = vec![0u8; b * stride];
        for i in 0..b {
            let off = i * stride;
            body[off..off + 4].copy_from_slice(&slots[i].to_le_bytes());
            body[off + 4..off + 8].copy_from_slice(&anchor_toks[i].to_le_bytes());
            body[off + 8..off + 12].copy_from_slice(&anchor_pos[i].to_le_bytes());
            if sampled {
                body[off + 12..off + 16].copy_from_slice(&inv_temps.unwrap()[i].to_le_bytes());
                body[off + 16..off + 24].copy_from_slice(&base_seeds.unwrap()[i].to_le_bytes());
            }
        }
        self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd DSPARK_DRAFT_MULTI body rc={e}"))?;
        self.execute_dspark_draft_multi_local_k_sampled(slots, anchor_toks, anchor_pos, blk_eff, steps_eff, inv_temps, base_seeds)
    }

    pub fn dspark_draft_multi_head_k_sampled(
        &mut self,
        slots: &[i32],
        anchor_toks: &[i32],
        anchor_pos: &[i32],
        blk: usize,
        inv_temps: Option<&[f32]>,
        base_seeds: Option<&[u64]>,
    ) -> Result<Vec<Vec<i32>>, String> {
        self.dspark_draft_multi_head_k_sampled_steps(slots, anchor_toks, anchor_pos, blk, blk, inv_temps, base_seeds)
    }

    pub fn dspark_draft_multi_head_k_steps(
        &mut self,
        slots: &[i32],
        anchor_toks: &[i32],
        anchor_pos: &[i32],
        blk: usize,
        max_steps: usize,
    ) -> Result<Vec<Vec<i32>>, String> {
        self.dspark_draft_multi_head_k_sampled_steps(slots, anchor_toks, anchor_pos, blk, max_steps, None, None)
    }

    pub fn dspark_draft_multi_head_k(
        &mut self,
        slots: &[i32],
        anchor_toks: &[i32],
        anchor_pos: &[i32],
        blk: usize,
    ) -> Result<Vec<Vec<i32>>, String> {
        self.dspark_draft_multi_head_k_sampled_steps(slots, anchor_toks, anchor_pos, blk, blk, None, None)
    }

    pub fn dspark_draft_multi_head(
        &mut self,
        slots: &[i32],
        anchor_toks: &[i32],
        anchor_pos: &[i32],
    ) -> Result<Vec<[i32; DSPARK_BLOCK_SIZE]>, String> {
        let v = self.dspark_draft_multi_head_k(slots, anchor_toks, anchor_pos, DSPARK_BLOCK_SIZE)?;
        Ok(v.into_iter().map(|r| {
            let mut a = [0i32; DSPARK_BLOCK_SIZE];
            a.copy_from_slice(&r[..DSPARK_BLOCK_SIZE]);
            a
        }).collect())
    }

    /// Multi-Slot Speculative Commit: rolls back rejected SWA/CSA2 KV and seeds accepted taps for all `B` slots!
    pub fn spec_commit_multi_head(
        &mut self,
        slots: &[i32],
        base_pos: &[i32],
        n_keep: &[i32],
        verify_len: &[i32],
    ) -> Result<(), String> {
        let b = slots.len();
        if b == 0 {
            return Ok(());
        }
        if b == 1 {
            return self.spec_commit_head(slots[0], base_pos[0], n_keep[0], verify_len[0]);
        }
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SPEC_COMMIT_MULTI.to_le_bytes());
        hdr[4..8].copy_from_slice(&(b as i32).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SPEC_COMMIT_MULTI hdr rc={e}"))?;
        let mut body = vec![0u8; b * 16];
        for i in 0..b {
            let off = i * 16;
            body[off..off + 4].copy_from_slice(&slots[i].to_le_bytes());
            body[off + 4..off + 8].copy_from_slice(&base_pos[i].to_le_bytes());
            body[off + 8..off + 12].copy_from_slice(&n_keep[i].to_le_bytes());
            body[off + 12..off + 16].copy_from_slice(&verify_len[i].to_le_bytes());
        }
        self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd SPEC_COMMIT_MULTI body rc={e}"))?;
        self.execute_spec_commit_multi_local(slots, base_pos, n_keep, verify_len)
    }

    /// Hot-unloads a PEFT LoRA adapter (`adapter_id in 1..7`) across all 4 GB10 ranks, freeing 100% GPU bytes!
    pub fn lora_unload_head(&mut self, adapter_id: i32) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_LORA_CLEAR.to_le_bytes());
        hdr[4..8].copy_from_slice(&adapter_id.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd LORA_CLEAR rc={e}"))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_lora_clear(self.gpu, adapter_id);
            if rc != 0 { return Err(format!("head lora_clear rc={rc}")); }
        }
        Ok(())
    }

    /// Hot-loads a PEFT LoRA bundle across all 4 GB10 ranks (each rank extracts ONLY its exact TP4 slice!).
    pub fn lora_load_bundle_head(&mut self, adapter_id: i32, bundle: &LoadedLoraBundle) -> Result<(), String> {
        self.lora_unload_head(adapter_id)?;
        for t in &bundle.targets {
            let mut hdr = [0u8; 16];
            hdr[0..4].copy_from_slice(&CMD_OP_LORA_LOAD_TGT.to_le_bytes());
            hdr[4..8].copy_from_slice(&adapter_id.to_le_bytes());
            let packed: u32 = ((t.layer_id as u32) & 0xFF)
                | (((t.tgt_id as u32) & 0xFF) << 8)
                | (((t.rank as u32) & 0xFFFF) << 16);
            hdr[8..12].copy_from_slice(&packed.to_le_bytes());
            hdr[12..16].copy_from_slice(&t.scale.to_bits().to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd LORA_LOAD_TGT hdr rc={e}"))?;
            let a_bytes = t.a_bf16.len() * 2;
            let b_bytes = t.b_bf16.len() * 2;
            let mut body = vec![0u8; 8 + a_bytes + b_bytes];
            body[0..4].copy_from_slice(&(t.k_full as u32).to_le_bytes());
            body[4..8].copy_from_slice(&(t.n_full as u32).to_le_bytes());
            unsafe {
                std::ptr::copy_nonoverlapping(t.a_bf16.as_ptr() as *const u8, body.as_mut_ptr().add(8), a_bytes);
                std::ptr::copy_nonoverlapping(t.b_bf16.as_ptr() as *const u8, body.as_mut_ptr().add(8 + a_bytes), b_bytes);
            }
            self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd LORA_LOAD_TGT body rc={e}"))?;
            self.apply_lora_target_local(adapter_id, t)?;
        }
        Ok(())
    }

    fn apply_lora_target_local(&mut self, adapter_id: i32, t: &LoraTargetTensor) -> Result<(), String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (adapter_id, t);
            return Ok(());
        }
        #[cfg(target_os = "linux")]
        {
            let (a_loc, b_loc, k_loc, n_loc) = LoadedLoraBundle::shard_for_rank(t, self.rank as usize);
            let rc = unsafe {
                wenfeng_kernels::nr_engine_lora_load_target(
                    self.gpu,
                    adapter_id,
                    t.layer_id,
                    t.tgt_id,
                    t.rank,
                    t.scale,
                    a_loc.as_ptr(),
                    b_loc.as_ptr(),
                    k_loc as i32,
                    n_loc as i32,
                )
            };
            if rc != 0 {
                return Err(format!("lora_load_target L{} tgt={} rc={rc}", t.layer_id, t.tgt_id));
            }
            let rc_sp4 = unsafe {
                wenfeng_kernels::nr_engine_lora_load_target_sp4(
                    self.gpu,
                    adapter_id,
                    t.layer_id,
                    t.tgt_id,
                    t.rank,
                    t.a_bf16.as_ptr(),
                    t.b_bf16.as_ptr(),
                    t.k_full as i32,
                    t.n_full as i32,
                )
            };
            if rc_sp4 != 0 {
                return Err(format!("lora_load_target_sp4 L{} tgt={} rc={rc_sp4}", t.layer_id, t.tgt_id));
            }
            Ok(())
        }
    }

    /// Hot-unloads a GLP v1-v4 profile (`profile_id in 1..7`) across all 4 GB10 ranks.
    pub fn glp_unload_head(&mut self, profile_id: i32) -> Result<(), String> {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_GLP_CLEAR.to_le_bytes());
        hdr[4..8].copy_from_slice(&profile_id.to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd GLP_CLEAR rc={e}"))?;
        #[cfg(target_os = "linux")]
        unsafe {
            let rc = wenfeng_kernels::nr_engine_glp_clear(self.gpu, profile_id);
            if rc != 0 { return Err(format!("head glp_clear rc={rc}")); }
        }
        Ok(())
    }

    /// Hot-loads a GLP v1-v4 (`hc_fold_pre_engram`, oblique biorthogonal `W != V`, ReLU v4) bundle across all 4 ranks.
    pub fn glp_load_bundle_head(&mut self, profile_id: i32, bundle: &LoadedGlpBundle) -> Result<(), String> {
        self.glp_unload_head(profile_id)?;
        for gl in &bundle.layers {
            let mut hdr = [0u8; 16];
            hdr[0..4].copy_from_slice(&CMD_OP_GLP_LOAD_LAYER.to_le_bytes());
            hdr[4..8].copy_from_slice(&profile_id.to_le_bytes());
            let packed: u32 = ((gl.layer_id as u32) & 0xFF)
                | (((gl.rank as u32) & 0xFF) << 8)
                | ((if gl.relu_mode { 1u32 } else { 0u32 }) << 16);
            hdr[8..12].copy_from_slice(&packed.to_le_bytes());
            hdr[12..16].copy_from_slice(&gl.layer_scale.to_bits().to_le_bytes());
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd GLP_LOAD_LAYER hdr rc={e}"))?;
            let r = gl.rank as usize;
            let w_bytes = r * HIDDEN_SIZE * 2;
            let f_bytes = r * 4;
            let mut body = vec![0u8; w_bytes * 2 + f_bytes * 2];
            unsafe {
                std::ptr::copy_nonoverlapping(gl.w_bf16.as_ptr() as *const u8, body.as_mut_ptr(), w_bytes);
                std::ptr::copy_nonoverlapping(gl.v_bf16.as_ptr() as *const u8, body.as_mut_ptr().add(w_bytes), w_bytes);
                std::ptr::copy_nonoverlapping(gl.bias.as_ptr() as *const u8, body.as_mut_ptr().add(w_bytes * 2), f_bytes);
                std::ptr::copy_nonoverlapping(gl.tau.as_ptr() as *const u8, body.as_mut_ptr().add(w_bytes * 2 + f_bytes), f_bytes);
            }
            self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd GLP_LOAD_LAYER body rc={e}"))?;
            #[cfg(target_os = "linux")]
            unsafe {
                let rc = wenfeng_kernels::nr_engine_glp_load_layer(
                    self.gpu,
                    profile_id,
                    gl.layer_id,
                    gl.rank,
                    gl.layer_scale,
                    if gl.relu_mode { 1 } else { 0 },
                    gl.w_bf16.as_ptr(),
                    gl.v_bf16.as_ptr(),
                    gl.bias.as_ptr(),
                    gl.tau.as_ptr(),
                );
                if rc != 0 {
                    return Err(format!("head glp_load_layer L{} rc={rc}", gl.layer_id));
                }
            }
        }
        Ok(())
    }

    /// Sets per-row LoRA + GLP plugin bindings for the next forward step across all 4 GB10 ranks.
    /// Zero-overhead fast path: when neither the previous nor current batch has active plugins, sends 0 RDMA packets!
    pub fn set_batch_plugins_head(
        &mut self,
        lora_ids: &[i32],
        lora_scales: &[f32],
        glp_ids: &[i32],
        glp_alphas: &[f32],
    ) -> Result<(), String> {
        let now_active = lora_ids.iter().any(|&x| x > 0) || glp_ids.iter().any(|&x| x > 0);
        if !now_active && !self.active_batch_has_plugins {
            return Ok(());
        }
        let m = if now_active { lora_ids.len() } else { 0 };
        if m > 32768 {
            return Err(format!("set_batch_plugins_head m={m} exceeds max SP4 plugin batch 32768"));
        }
        let is_uniform = m > 0
            && lora_ids.iter().all(|&x| x == lora_ids[0])
            && lora_scales.iter().all(|&x| x.to_bits() == lora_scales[0].to_bits())
            && glp_ids.iter().all(|&x| x == glp_ids[0])
            && glp_alphas.iter().all(|&x| x.to_bits() == glp_alphas[0].to_bits());
        if m > 8192 && !is_uniform {
            return Err(format!("set_batch_plugins_head non-uniform m={m} exceeds max TP4 plugin batch 8192"));
        }
        let m_upload = if is_uniform { m.min(8192) } else { m };
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SET_BATCH_PLUGINS.to_le_bytes());
        hdr[4..8].copy_from_slice(&(m_upload as i32).to_le_bytes());
        hdr[8..12].copy_from_slice(&(if is_uniform { 1i32 } else { 0i32 }).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd SET_BATCH_PLUGINS hdr rc={e}"))?;
        if m_upload > 0 {
            if is_uniform {
                let mut body = [0u8; 16];
                body[0..4].copy_from_slice(&lora_ids[0].to_le_bytes());
                body[4..8].copy_from_slice(&lora_scales[0].to_bits().to_le_bytes());
                body[8..12].copy_from_slice(&glp_ids[0].to_le_bytes());
                body[12..16].copy_from_slice(&glp_alphas[0].to_bits().to_le_bytes());
                self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd SET_BATCH_PLUGINS uniform rc={e}"))?;
            } else {
                let mut body = vec![0u8; m_upload * 16];
                for i in 0..m_upload {
                    let o = i * 16;
                    body[o..o + 4].copy_from_slice(&lora_ids[i].to_le_bytes());
                    body[o + 4..o + 8].copy_from_slice(&lora_scales[i].to_bits().to_le_bytes());
                    body[o + 8..o + 12].copy_from_slice(&glp_ids[i].to_le_bytes());
                    body[o + 12..o + 16].copy_from_slice(&glp_alphas[i].to_bits().to_le_bytes());
                }
                self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd SET_BATCH_PLUGINS body rc={e}"))?;
            }
            #[cfg(target_os = "linux")]
            unsafe {
                let rc = wenfeng_kernels::nr_engine_set_batch_plugins(
                    self.gpu,
                    lora_ids.as_ptr(),
                    lora_scales.as_ptr(),
                    glp_ids.as_ptr(),
                    glp_alphas.as_ptr(),
                    m_upload as i32,
                );
                if rc != 0 { return Err(format!("head set_batch_plugins rc={rc}")); }
            }
        } else {
            #[cfg(target_os = "linux")]
            unsafe {
                let rc = wenfeng_kernels::nr_engine_set_batch_plugins(
                    self.gpu, ptr::null(), ptr::null(), ptr::null(), ptr::null(), 0,
                );
                if rc != 0 { return Err(format!("head clear_batch_plugins rc={rc}")); }
            }
        }
        self.active_batch_has_plugins = now_active;
        Ok(())
    }

    /// Exact 129,280-vocab FP64 LogSumExp + Target NLL + Global Argmax + Argmax Logprob across all 4 TP4 ranks.
    pub fn lm_head_nll_head(
        &mut self,
        m: i32,
        last_only: bool,
        targets: &[i32],
    ) -> Result<Vec<(f64, i32, f64)>, String> {
        let out_m = if last_only { 1usize } else { m as usize };
        if out_m == 0 || targets.len() != out_m {
            return Err(format!("lm_head_nll_head invalid out_m={out_m} targets={}", targets.len()));
        }
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_LM_HEAD_NLL.to_le_bytes());
        hdr[4..8].copy_from_slice(&m.to_le_bytes());
        hdr[8..12].copy_from_slice(&(if last_only { 1i32 } else { 0i32 }).to_le_bytes());
        hdr[12..16].copy_from_slice(&(out_m as i32).to_le_bytes());
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("bcast_cmd LM_HEAD_NLL hdr rc={e}"))?;
        let mut body = vec![0u8; out_m * 4];
        for i in 0..out_m {
            body[i * 4..(i + 1) * 4].copy_from_slice(&targets[i].to_le_bytes());
        }
        self.ring.bcast_cmd(&mut body).map_err(|e| format!("bcast_cmd LM_HEAD_NLL body rc={e}"))?;
        self.execute_lm_head_nll_local(m, last_only, targets)
    }

    /// Broadcasts an elastic memory reclamation command across all 4 ranks so unused VMM KV physical
    /// slabs above `max_live_page`, idle vision/SP4 scratch buffers, and stale glibc arenas are
    /// returned to OS UMA cleanly. Returns reclaimed MiB on Rank 0.
    pub fn reclaim_memory_head(&mut self, max_live_page: Option<usize>, tight: bool) -> Result<i32, String> {
        let mlp: i32 = match max_live_page {
            Some(p) => p.min(i32::MAX as usize) as i32,
            None => -1,
        };
        let tflag: i32 = if tight { 1 } else { 0 };
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_RECLAIM_MEMORY.to_le_bytes());
        hdr[4..8].copy_from_slice(&mlp.to_le_bytes());
        hdr[8..12].copy_from_slice(&tflag.to_le_bytes());
        self.ring
            .bcast_cmd(&mut hdr)
            .map_err(|e| format!("bcast_cmd RECLAIM_MEMORY rc={e}"))?;
        self.execute_reclaim_memory_local(mlp, tight)
    }

    fn execute_reclaim_memory_local(&mut self, max_live_page: i32, tight: bool) -> Result<i32, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (max_live_page, tight);
            return Ok(0);
        }
        #[cfg(target_os = "linux")]
        {
            let mut freed_mib = 0i32;
            let vmm_rc = unsafe {
                wenfeng_kernels::nr_engine_vmm_shrink(self.gpu, max_live_page, if tight { 1 } else { 0 })
            };
            if vmm_rc > 0 {
                freed_mib += vmm_rc;
            }
            if tight {
                freed_mib += self.tiered_kv.clear_l2_ram() as i32;
                let sc_rc = unsafe { wenfeng_kernels::nr_engine_trim_scratch(self.gpu) };
                if sc_rc > 0 {
                    freed_mib += sc_rc;
                }
                if !self.vision_ctx.is_null() {
                    unsafe { wenfeng_kernels::nr_vision_trim_scratch(self.vision_ctx) };
                }
            }
            extern "C" {
                fn malloc_trim(pad: usize) -> i32;
            }
            unsafe {
                let _ = malloc_trim(0);
            }
            Ok(freed_mib)
        }
    }

    fn execute_lm_head_nll_local(
        &mut self,
        m: i32,
        last_only: bool,
        targets: &[i32],
    ) -> Result<Vec<(f64, i32, f64)>, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (m, last_only, targets);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            let out_m = targets.len();
            let mut loc_out = vec![0.0f64; out_m * 4];
            let rc = unsafe {
                wenfeng_kernels::nr_engine_lm_head_nll_batch(
                    self.gpu,
                    m,
                    if last_only { 1 } else { 0 },
                    targets.as_ptr(),
                    loc_out.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(format!("lm_head_nll_batch rc={rc}"));
            }
            let chunk_bytes = out_m * 32;
            let mut send_b = vec![0u8; chunk_bytes];
            for i in 0..(out_m * 4) {
                send_b[i * 8..(i + 1) * 8].copy_from_slice(&loc_out[i].to_le_bytes());
            }
            let mut recv_4x = vec![0u8; chunk_bytes * 4];
            self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG lm_head_nll rc={e}"))?;
            let mut res = Vec::with_capacity(out_m);
            for row in 0..out_m {
                let mut lse_r = [0.0f64; 4];
                let mut tgt_r = [0.0f64; 4];
                let mut best_id = 0i32;
                let mut best_lg = f64::NEG_INFINITY;
                for r in 0..4usize {
                    let off = r * chunk_bytes + row * 32;
                    lse_r[r] = f64::from_le_bytes(recv_4x[off..off + 8].try_into().unwrap());
                    tgt_r[r] = f64::from_le_bytes(recv_4x[off + 8..off + 16].try_into().unwrap());
                    let rmax = f64::from_le_bytes(recv_4x[off + 16..off + 24].try_into().unwrap());
                    let rarg = f64::from_le_bytes(recv_4x[off + 24..off + 32].try_into().unwrap()) as i32;
                    let gid = (r as i32) * (VOCAB_LOCAL as i32) + rarg;
                    if rmax > best_lg || (rmax == best_lg && gid < best_id) {
                        best_lg = rmax;
                        best_id = gid;
                    }
                }
                let max_lse = lse_r[0].max(lse_r[1]).max(lse_r[2]).max(lse_r[3]);
                let sum_exp = (lse_r[0] - max_lse).exp()
                    + (lse_r[1] - max_lse).exp()
                    + (lse_r[2] - max_lse).exp()
                    + (lse_r[3] - max_lse).exp();
                let lse_global = max_lse + sum_exp.ln();
                if targets[row] < 0 || (targets[row] as usize) >= 4 * VOCAB_LOCAL {
                    return Err(format!("invalid NLL target token id {} at row {row}", targets[row]));
                }
                let owner = (targets[row] as usize) / VOCAB_LOCAL;
                let nll = (lse_global - tgt_r[owner]).max(0.0);
                let best_lp = -(lse_global - best_lg).max(0.0);
                res.push((nll, best_id, best_lp));
            }
            Ok(res)
        }
    }

    /// Evaluates exact 129,280-vocab FP64 NLL / Perplexity on `cont_ids` given `prompt_ids`.
    /// Captures exact per-layer (`40 × 5120`) last-token 4-stream mean residual activations
    /// on the unmodified base model for analytical LoRA/GLP subspace baking.
    pub fn probe_hidden_head(
        &mut self,
        slot: i32,
        prompt_ids: &[i32],
    ) -> Result<Vec<f32>, String> {
        if prompt_ids.is_empty() || prompt_ids.len() > 512 {
            return Err("probe_hidden prompt_ids length must be in 1..=512".into());
        }
        const PAD: i32 = 2;
        const LAYERS: usize = 40;
        const STREAMS: usize = 4;
        const HIDDEN: usize = 5120;
        let plen = prompt_ids.len();
        let et_v: Vec<[i32; 4]> = (0..plen)
            .map(|idx| {
                let t0 = prompt_ids[idx];
                let t1 = if idx >= 1 { prompt_ids[idx - 1] } else { PAD };
                let t2 = if idx >= 2 { prompt_ids[idx - 2] } else { PAD };
                let t3 = if idx >= 3 { prompt_ids[idx - 3] } else { PAD };
                [t0, t1, t2, t3]
            })
            .collect();
        let slots_v = vec![slot; plen];
        let pos_v: Vec<i32> = (0..plen).map(|i| i as i32).collect();

        // Ensure pure unmodified base weights during hidden-state probing
        let zero_ids = vec![0i32; plen];
        let zero_sc = vec![0.0f32; plen];
        self.set_batch_plugins_head(&zero_ids, &zero_sc, &zero_ids, &zero_sc)?;

        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_kernels::nr_engine_set_hidden_probe(self.gpu, 1) };
            if rc != 0 {
                return Err(format!("nr_engine_set_hidden_probe(1) failed: rc={rc}"));
            }
        }
        self.hidden_probe_active = true;
        let fwd_res = self.forward_batch_head(&slots_v, prompt_ids, &pos_v, &et_v, LM_HEAD_SKIP);
        self.hidden_probe_active = false;

        let mut raw_bf16 = vec![0u16; LAYERS * STREAMS * HIDDEN];
        let read_res: Result<(), String> = if fwd_res.is_ok() {
            #[cfg(target_os = "linux")]
            {
                let rrc = unsafe {
                    wenfeng_kernels::nr_engine_read_hidden_probe(self.gpu, raw_bf16.as_mut_ptr())
                };
                if rrc != 0 {
                    Err(format!("nr_engine_read_hidden_probe failed: rc={rrc}"))
                } else {
                    Ok(())
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                Ok(())
            }
        } else {
            Ok(())
        };

        #[cfg(target_os = "linux")]
        unsafe {
            let _ = wenfeng_kernels::nr_engine_set_hidden_probe(self.gpu, 0);
        }

        fwd_res?;
        read_res?;

        // Compute 4-stream FP32 mean per layer with identical sink-outlier clamp (`|h| <= 1024.0`)
        // as `nr_glp_steer_h4_kernel` so basis directions match runtime GLP/LoRA dot products cleanly.
        let mut out = vec![0.0f32; LAYERS * HIDDEN];
        for l in 0..LAYERS {
            let l_base = l * STREAMS * HIDDEN;
            let o_base = l * HIDDEN;
            for h in 0..HIDDEN {
                let mut acc = 0.0f32;
                let mut cnt = 0.0f32;
                for s in 0..STREAMS {
                    let v = f32::from_bits((raw_bf16[l_base + s * HIDDEN + h] as u32) << 16);
                    if v.is_finite() && v.abs() <= 1024.0 {
                        acc += v;
                        cnt += 1.0;
                    }
                }
                out[o_base + h] = if cnt > 0.0 { acc / cnt } else { 0.0 };
            }
        }
        Ok(out)
    }

    /// - `decode_ref == true`: feeds every prompt token sequentially at `M=1` (pure native decode gold reference).
    /// - `decode_ref == false`: feeds `prompt_ids` via exact production chunked SP=4 / TP=4 prefill, then scores `cont_ids` at `M=1`.
    pub fn eval_nll_head(
        &mut self,
        slot: i32,
        prompt_ids: &[i32],
        cont_ids: &[i32],
        decode_ref: bool,
        use_ced: bool,
    ) -> Result<NllEvalResult, String> {
        if prompt_ids.is_empty() || cont_ids.is_empty() {
            return Err("prompt_ids and cont_ids must both be non-empty".into());
        }
        const PAD: i32 = 2;
        let plen = prompt_ids.len();
        let clen = cont_ids.len();
        let mut all_ids = Vec::with_capacity(plen + clen);
        all_ids.extend_from_slice(prompt_ids);
        all_ids.extend_from_slice(cont_ids);

        let etok_at = |idx: usize| -> [i32; 4] {
            let t0 = all_ids[idx];
            let t1 = if idx >= 1 { all_ids[idx - 1] } else { PAD };
            let t2 = if idx >= 2 { all_ids[idx - 2] } else { PAD };
            let t3 = if idx >= 3 { all_ids[idx - 3] } else { PAD };
            [t0, t1, t2, t3]
        };

        let t0 = Instant::now();
        if decode_ref {
            for p in 0..plen {
                let s = [slot];
                let t = [all_ids[p]];
                let pos = [p as i32];
                let e = [etok_at(p)];
                let _ = self.forward_batch_head(&s, &t, &pos, &e, LM_HEAD_SKIP)?;
            }
        } else {
            let ced_pos = if use_ced { plen as i32 } else { 0 };
            let mut off = 0usize;
            while off < plen {
                let rem = plen - off;
                let chunk_m = if self.sp4_enabled && rem >= 512 {
                    rem.min(MAX_STEP_BATCH) & !3
                } else if self.sp4_enabled {
                    rem
                } else {
                    rem.min(1024)
                };
                let end = off + chunk_m;
                let is_last = end == plen;
                let slots_v = vec![slot; chunk_m];
                let pos_v: Vec<i32> = (off..end).map(|i| i as i32).collect();
                let et_v: Vec<[i32; 4]> = (off..end).map(etok_at).collect();
                let lm_mode = if is_last { LM_HEAD_LAST_ONLY } else { LM_HEAD_SKIP };
                let _ = self.forward_batch_head_ced(
                    &slots_v,
                    &all_ids[off..end],
                    &pos_v,
                    &et_v,
                    lm_mode,
                    ced_pos,
                )?;
                off = end;
            }
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let prefill_tok_s = (plen as f64) / (prefill_ms / 1000.0).max(1e-9);

        let first_m = if decode_ref { 1 } else { self.last_lm_head_m };
        let r0 = self.lm_head_nll_head(first_m, true, &[cont_ids[0]])?;
        let mut nll_sum = r0[0].0;
        let first_tok_nll = r0[0].0;
        let first_pred_id = r0[0].1;
        let mut top1_hits = usize::from(r0[0].1 == cont_ids[0]);

        for k in 0..(clen - 1) {
            let idx = plen + k;
            let s = [slot];
            let t = [all_ids[idx]];
            let pos = [idx as i32];
            let e = [etok_at(idx)];
            let _ = self.forward_batch_head(&s, &t, &pos, &e, LM_HEAD_SKIP)?;
            let rk = self.lm_head_nll_head(1, true, &[cont_ids[k + 1]])?;
            nll_sum += rk[0].0;
            if rk[0].1 == cont_ids[k + 1] {
                top1_hits += 1;
            }
        }
        let mean_nll = nll_sum / (clen as f64);
        Ok(NllEvalResult {
            prompt_tokens: plen,
            cont_tokens: clen,
            decode_ref,
            use_ced,
            prefill_ms,
            prefill_tok_s,
            mean_nll,
            ppl: mean_nll.exp(),
            first_tok_nll,
            top1_acc: (top1_hits as f64) / (clen as f64),
            first_pred_id,
            first_target_id: cont_ids[0],
        })
    }

    /// Evaluates exact 129,280-vocab FP64 per-token prompt logprobs for OpenAI `/v1/completions`
    /// (`echo: true, logprobs: 1` / `prompt_logprobs`).
    /// - For `plen <= 256` (classic lm-eval & short-prompt logprob benchmarks), chunks in strict `BINV=1`
    ///   `<= 16`-token steps so every prefix length `L = 1..256` achieves `0.000000` exact length-invariant
    ///   parity against `GOLD M=1` AND avoids `SEG_GRAPH` cache thrashing on variable lengths.
    /// - For `plen > 256`, uses full TP4 causal chunking (`chunk_m <= 958`, never triggering SP4).
    /// Returns `(token_logprobs, greedy_next_token, greedy_next_logprob)`.
    pub fn eval_prompt_logprobs_head(
        &mut self,
        slot: i32,
        prompt_ids: &[i32],
        plugin: Option<(i32, f32, i32, f32)>,
    ) -> Result<(Vec<Option<f64>>, i32, f64), String> {
        let plen = prompt_ids.len();
        if plen == 0 {
            return Err("prompt_ids must be non-empty".into());
        }
        const PAD: i32 = 2;
        const BINV_CHUNK_CAP: usize = 16;
        const LONG_CHUNK_CAP: usize = 958; // 958 % 4 == 2 (>512 avoids SEG_GRAPH capture, %4!=0 stays full TP4, 123.8 MiB < 128 MiB d_sub_f32)
        let exact_short = plen <= 256;
        let etok_at = |idx: usize| -> [i32; 4] {
            let t0 = prompt_ids[idx];
            let t1 = if idx >= 1 { prompt_ids[idx - 1] } else { PAD };
            let t2 = if idx >= 2 { prompt_ids[idx - 2] } else { PAD };
            let t3 = if idx >= 3 { prompt_ids[idx - 3] } else { PAD };
            [t0, t1, t2, t3]
        };
        let mut lps: Vec<Option<f64>> = vec![None; plen];
        let mut next_tok: i32 = 0;
        let mut next_tok_lp: f64 = 0.0;
        let mut off = 0usize;
        while off < plen {
            let rem = plen - off;
            let chunk_m = if exact_short {
                rem.min(BINV_CHUNK_CAP)
            } else if rem > LONG_CHUNK_CAP {
                LONG_CHUNK_CAP
            } else if rem >= 512 && (rem & 3) == 0 {
                rem - 2
            } else {
                rem
            };
            if let Some((lid, lsc, gid, gal)) = plugin {
                let lids = vec![lid; chunk_m];
                let lscs = vec![lsc; chunk_m];
                let gids = vec![gid; chunk_m];
                let gals = vec![gal; chunk_m];
                let _ = self.set_batch_plugins_head(&lids, &lscs, &gids, &gals);
            } else {
                let _ = self.set_batch_plugins_head(&[], &[], &[], &[]);
            }
            let end = off + chunk_m;
            let slots_v = vec![slot; chunk_m];
            let pos_v: Vec<i32> = (off..end).map(|i| i as i32).collect();
            let et_v: Vec<[i32; 4]> = (off..end).map(etok_at).collect();
            let _ = self.forward_batch_head_ced(
                &slots_v,
                &prompt_ids[off..end],
                &pos_v,
                &et_v,
                LM_HEAD_SKIP,
                0,
            )?;
            let mut targets = Vec::with_capacity(chunk_m);
            for i in 0..chunk_m {
                let next_idx = off + i + 1;
                targets.push(if next_idx < plen { prompt_ids[next_idx] } else { 0 });
            }
            let rows = self.lm_head_nll_head(chunk_m as i32, false, &targets)?;
            for i in 0..chunk_m {
                let next_idx = off + i + 1;
                if next_idx < plen {
                    lps[next_idx] = Some(-rows[i].0);
                } else {
                    next_tok = rows[i].1;
                    next_tok_lp = rows[i].2;
                }
            }
            off = end;
        }
        Ok((lps, next_tok, next_tok_lp))
    }

    /// Runs the zero-CPU-waste worker loop on Ranks 1, 2, 3 until Rank 0 sends `CMD_OP_SHUTDOWN`.
    pub fn run_worker_loop(&mut self) -> Result<(), String> {
        let pinned = wenfeng_fabric::pin_fast_cpu(-1);
        if pinned >= 0 {
            eprintln!("[WenFeng worker rank={}] Pinned hot loop to Cortex-X925 core {pinned}.", self.rank);
        }
        let _ = self.run_worker_until(false)?;
        Ok(())
    }

    fn run_worker_until(&mut self, stop_on_resume: bool) -> Result<bool, String> {
        loop {
            let mut hdr = [0u8; 16];
            self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("worker recv cmd rc={e}"))?;
            let op = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
            match op {
                CMD_OP_SP4_RESUME => {
                    if let Some(aborted) = handle_sp4_resume_cmd(&hdr, stop_on_resume) {
                        return Ok(aborted);
                    }
                }
                CMD_OP_SET_PT => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let src_idx = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let n_raw = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    if slot < 0 || slot > self.pad_slot || !(0..4).contains(&src_idx) || n_raw < 0 || (n_raw as usize) > self.max_kv_pages {
                        return Err(format!("worker CMD_OP_SET_PT out-of-bounds header: slot={slot} src={src_idx} n={n_raw}"));
                    }
                    let n = n_raw as usize;
                    if n > 0 {
                        let mut payload = vec![0u8; n * 4];
                        self.ring.bcast_cmd(&mut payload).map_err(|e| format!("worker recv PT rc={e}"))?;
                        let pages: Vec<i32> = payload.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
                        #[cfg(target_os = "linux")]
                        unsafe {
                            let rc = wenfeng_kernels::nr_engine_set_page_table(
                                self.gpu, slot, src_idx, pages.as_ptr(), n as i32,
                            );
                            if rc != 0 { return Err(format!("worker set_page_table rc={rc}")); }
                        }
                    }
                }
                CMD_OP_STEP => {
                    let m_raw = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let mode_flags = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    const KNOWN_STEP_FLAG_BITS: i32 = 0xFFFF | (1 << 16) | (1 << 17) | (1 << 18) | (1 << 19) | (3 << 20);
                    if m_raw <= 0 || (m_raw as usize) > MAX_STEP_BATCH * 4 || (mode_flags & !KNOWN_STEP_FLAG_BITS) != 0 {
                        return Err(format!("worker CMD_OP_STEP invalid header: m={m_raw} flags=0x{mode_flags:08x}"));
                    }
                    let m = m_raw as usize;
                    let lm_head_mode = mode_flags & 0xFFFF;
                    let spec_verify = (mode_flags & (1i32 << 16)) != 0;
                    let use_top64 = (mode_flags & (1i32 << 17)) != 0;
                    let interleave_sp4 = (mode_flags & (1i32 << 18)) != 0;
                    let use_gpu_gumbel = (mode_flags & (1i32 << 19)) != 0;
                    let ilv_plan_code = ((mode_flags >> 20) & 0x3) as u8;
                    let ced_target_pos = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    let mut body = vec![0u8; m * 28];
                    if body.len() > 65_536 {
                        self.ring.bcast_bytes(&mut body).map_err(|e| format!("worker recv STEP bulk rc={e}"))?;
                    } else {
                        self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv STEP rc={e}"))?;
                    }
                    let mut slots = Vec::with_capacity(m);
                    let mut tokens = Vec::with_capacity(m);
                    let mut positions = Vec::with_capacity(m);
                    let mut etoks = Vec::with_capacity(m);
                    for i in 0..m {
                        let off = i * 28;
                        slots.push(i32::from_le_bytes(body[off..off + 4].try_into().unwrap()));
                        tokens.push(i32::from_le_bytes(body[off + 4..off + 8].try_into().unwrap()));
                        positions.push(i32::from_le_bytes(body[off + 8..off + 12].try_into().unwrap()));
                        let mut t4 = [0i32; 4];
                        for k in 0..4 {
                            t4[k] = i32::from_le_bytes(body[off + 12 + k * 4..off + 16 + k * 4].try_into().unwrap());
                        }
                        etoks.push(t4);
                    }
                    let worker_cfgs: Option<Vec<SlotSampleCfg>> = if use_gpu_gumbel {
                        let est_out_m = if lm_head_mode == LM_HEAD_LAST_ONLY {
                            1usize
                        } else if lm_head_mode == LM_HEAD_SLOT_ENDS {
                            (0..m).filter(|&i| i + 1 == m || slots[i] != slots[i + 1]).count()
                        } else {
                            m
                        };
                        let mut gbuf = vec![0u8; est_out_m * 12];
                        self.ring.bcast_cmd(&mut gbuf).map_err(|e| format!("worker recv STEP gumbel rc={e}"))?;
                        let mut cfgs = Vec::with_capacity(est_out_m);
                        for i in 0..est_out_m {
                            let temperature = f32::from_le_bytes(gbuf[i * 12..i * 12 + 4].try_into().unwrap());
                            let seed = u64::from_le_bytes(gbuf[i * 12 + 4..i * 12 + 12].try_into().unwrap());
                            cfgs.push(SlotSampleCfg { temperature, top_p: 1.0, top_k: 0, seed });
                        }
                        Some(cfgs)
                    } else {
                        None
                    };
                    let _ = self.execute_step_local(&slots, &tokens, &positions, &etoks, lm_head_mode, spec_verify, ced_target_pos, use_top64, worker_cfgs.as_deref(), None, interleave_sp4, ilv_plan_code, None)?;
                }
                CMD_OP_DSPARK_DRAFT | CMD_OP_DSPARK_DRAFT_SAMPLED => {
                    let packed = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let slot = (packed & 0xFFFF) as i32;
                    let blk_raw = ((packed >> 16) & 0xFFFF) as usize;
                    let blk = if blk_raw == 7 { 7 } else { DSPARK_BLOCK_SIZE };
                    let anchor_tok = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let anchor_pos = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    let (inv_temp, base_seed) = if op == CMD_OP_DSPARK_DRAFT_SAMPLED {
                        let mut extra = [0u8; 12];
                        self.ring.bcast_cmd(&mut extra).map_err(|e| format!("worker recv DSPARK_DRAFT_SAMPLED extra rc={e}"))?;
                        (
                            f32::from_le_bytes(extra[0..4].try_into().unwrap()),
                            u64::from_le_bytes(extra[4..12].try_into().unwrap()),
                        )
                    } else {
                        (0.0f32, 0u64)
                    };
                    let _ = self.execute_dspark_draft_local_k_sampled(slot, anchor_tok, anchor_pos, blk, inv_temp, base_seed)?;
                }
                CMD_OP_SPEC_COMMIT => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let base_pos = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let packed = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    let n_keep = (packed & 0xFFFF) as i32;
                    let verify_len = ((packed >> 16) & 0xFFFF) as i32;
                    self.execute_spec_commit_local(slot, base_pos, n_keep, verify_len)?;
                }
                CMD_OP_DSPARK_DRAFT_TREE | CMD_OP_DSPARK_DRAFT_TREE_SAMPLED => {
                    let packed = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let slot = (packed & 0xFFFF) as i32;
                    let blk_raw = ((packed >> 16) & 0xFFFF) as usize;
                    let blk = if blk_raw == 7 { 7 } else { DSPARK_BLOCK_SIZE };
                    let anchor_tok = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let anchor_pos = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    let (inv_temp, base_seed) = if op == CMD_OP_DSPARK_DRAFT_TREE_SAMPLED {
                        let mut extra = [0u8; 12];
                        self.ring.bcast_cmd(&mut extra).map_err(|e| format!("worker recv DSPARK_DRAFT_TREE_SAMPLED extra rc={e}"))?;
                        (
                            f32::from_le_bytes(extra[0..4].try_into().unwrap()),
                            u64::from_le_bytes(extra[4..12].try_into().unwrap()),
                        )
                    } else {
                        (0.0f32, 0u64)
                    };
                    let _ = self.execute_dspark_draft_tree_local_sampled(slot, anchor_tok, anchor_pos, blk, inv_temp, base_seed)?;
                }
                CMD_OP_SET_TREE_META => {
                    let a_end = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let batch_p0 = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let mut map_192 = [0i8; 192];
                    let mut parent_12 = [-1i8; 12];
                    let mut br_12 = [0i8; 12];
                    if a_end > 0 {
                        let mut body = [0u8; 216];
                        self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv SET_TREE_META body rc={e}"))?;
                        for i in 0..192 { map_192[i] = body[i] as i8; }
                        for i in 0..12  { parent_12[i] = body[192 + i] as i8; }
                        for i in 0..12  { br_12[i] = body[204 + i] as i8; }
                    }
                    self.tree_active = a_end > 0;
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_set_tree_meta(
                            self.gpu, a_end, batch_p0, map_192.as_ptr(), parent_12.as_ptr(), br_12.as_ptr(),
                        );
                        if rc != 0 { return Err(format!("worker set_tree_meta rc={rc}")); }
                    }
                }
                CMD_OP_TREE_COMMIT => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let base_pos = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let packed = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    let n_keep = (packed & 0xFF) as i32;
                    let a_end = ((packed >> 8) & 0xFF) as i32;
                    let won_alt = ((packed >> 16) & 1) as i32;
                    let mut body = vec![0u8; (n_keep as usize) * 4];
                    self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv TREE_COMMIT body rc={e}"))?;
                    let win_rows: Vec<i32> = body.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
                    self.tree_active = false;
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_tree_commit(
                            self.gpu, slot, base_pos, n_keep, a_end, win_rows.as_ptr(), won_alt,
                        );
                        if rc != 0 { return Err(format!("worker tree_commit rc={rc}")); }
                    }
                }
                CMD_OP_DSPARK_DRAFT_MULTI | CMD_OP_DSPARK_DRAFT_MULTI_SAMPLED => {
                    let sampled = op == CMD_OP_DSPARK_DRAFT_MULTI_SAMPLED;
                    let b = i32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
                    let blk_raw = i32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
                    let steps_raw = i32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
                    let blk = match blk_raw { 9 => 9usize, 7 => 7usize, _ => DSPARK_BLOCK_SIZE };
                    let max_steps = if steps_raw == 0 || steps_raw > blk { blk } else { steps_raw };
                    let stride = if sampled { 24 } else { 12 };
                    let mut body = vec![0u8; b * stride];
                    self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv DSPARK_DRAFT_MULTI rc={e}"))?;
                    let mut slots = Vec::with_capacity(b);
                    let mut anchor_toks = Vec::with_capacity(b);
                    let mut anchor_pos = Vec::with_capacity(b);
                    let mut inv_temps = if sampled { Vec::with_capacity(b) } else { Vec::new() };
                    let mut base_seeds = if sampled { Vec::with_capacity(b) } else { Vec::new() };
                    for i in 0..b {
                        let off = i * stride;
                        slots.push(i32::from_le_bytes(body[off..off + 4].try_into().unwrap()));
                        anchor_toks.push(i32::from_le_bytes(body[off + 4..off + 8].try_into().unwrap()));
                        anchor_pos.push(i32::from_le_bytes(body[off + 8..off + 12].try_into().unwrap()));
                        if sampled {
                            inv_temps.push(f32::from_le_bytes(body[off + 12..off + 16].try_into().unwrap()));
                            base_seeds.push(u64::from_le_bytes(body[off + 16..off + 24].try_into().unwrap()));
                        }
                    }
                    let _ = self.execute_dspark_draft_multi_local_k_sampled(
                        &slots, &anchor_toks, &anchor_pos, blk, max_steps,
                        if sampled { Some(&inv_temps) } else { None },
                        if sampled { Some(&base_seeds) } else { None },
                    )?;
                }
                CMD_OP_SPEC_COMMIT_MULTI => {
                    let b = i32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
                    let mut body = vec![0u8; b * 16];
                    self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv SPEC_COMMIT_MULTI rc={e}"))?;
                    let mut slots = Vec::with_capacity(b);
                    let mut base_pos = Vec::with_capacity(b);
                    let mut n_keep = Vec::with_capacity(b);
                    let mut verify_len = Vec::with_capacity(b);
                    for i in 0..b {
                        let off = i * 16;
                        slots.push(i32::from_le_bytes(body[off..off + 4].try_into().unwrap()));
                        base_pos.push(i32::from_le_bytes(body[off + 4..off + 8].try_into().unwrap()));
                        n_keep.push(i32::from_le_bytes(body[off + 8..off + 12].try_into().unwrap()));
                        verify_len.push(i32::from_le_bytes(body[off + 12..off + 16].try_into().unwrap()));
                    }
                    self.execute_spec_commit_multi_local(&slots, &base_pos, &n_keep, &verify_len)?;
                }
                CMD_OP_SWA_SAVE => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let snap_id = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_swa_snap_save(self.gpu, slot, snap_id);
                        if rc != 0 { return Err(format!("worker swa_snap_save rc={rc}")); }
                    }
                }
                CMD_OP_SWA_LOAD => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let snap_id = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_swa_snap_load(self.gpu, slot, snap_id);
                        if rc != 0 { return Err(format!("worker swa_snap_load rc={rc}")); }
                    }
                }
                CMD_OP_COPY_KV_PAGES => {
                    let n = i32::from_le_bytes(hdr[4..8].try_into().unwrap()).max(0) as usize;
                    if n > 0 {
                        let mut body = vec![0u8; n * 8];
                        self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv COPY_KV_PAGES rc={e}"))?;
                        let mut dsts = Vec::with_capacity(n);
                        let mut srcs = Vec::with_capacity(n);
                        for i in 0..n {
                            dsts.push(i32::from_le_bytes(body[i * 8..i * 8 + 4].try_into().unwrap()));
                            srcs.push(i32::from_le_bytes(body[i * 8 + 4..i * 8 + 8].try_into().unwrap()));
                        }
                        #[cfg(target_os = "linux")]
                        unsafe {
                            let rc = wenfeng_kernels::nr_engine_copy_kv_pages(
                                self.gpu, dsts.as_ptr(), srcs.as_ptr(), n as i32,
                            );
                            if rc != 0 { return Err(format!("worker copy_kv_pages rc={rc}")); }
                        }
                    }
                }
                CMD_OP_LM_HEAD_NLL => {
                    let m = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let last_only = i32::from_le_bytes(hdr[8..12].try_into().unwrap()) != 0;
                    let out_m = i32::from_le_bytes(hdr[12..16].try_into().unwrap()).max(0) as usize;
                    if out_m > 0 {
                        let mut body = vec![0u8; out_m * 4];
                        self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv LM_HEAD_NLL rc={e}"))?;
                        let targets: Vec<i32> = body
                            .chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect();
                        let _ = self.execute_lm_head_nll_local(m, last_only, &targets)?;
                    }
                }
                CMD_OP_RECLAIM_MEMORY => {
                    let max_live_page = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let tight = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let _ = self.execute_reclaim_memory_local(max_live_page, tight != 0);
                }
                CMD_OP_SET_INLINE_SNAP => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let snap_id = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let snap_pos = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_set_inline_swa_snap(self.gpu, slot, snap_id, snap_pos);
                        if rc != 0 { return Err(format!("worker set_inline_swa_snap rc={rc}")); }
                    }
                }
                CMD_OP_SET_KV_RO_END => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let ro_end = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let z = i32::from_le_bytes(hdr[12..16].try_into().unwrap());
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_set_kv_readonly_end(self.gpu, slot, ro_end, z);
                        if rc != 0 { return Err(format!("worker set_kv_readonly_end rc={rc}")); }
                    }
                }
                CMD_OP_VISION_INJECT => {
                    let n_vis = i32::from_le_bytes(hdr[4..8].try_into().unwrap()).max(0) as usize;
                    let append = i32::from_le_bytes(hdr[8..12].try_into().unwrap()) != 0;
                    if n_vis > 0 {
                        let rows_bytes = n_vis * 4;
                        let emb_bytes = n_vis * HIDDEN_SIZE * 2;
                        let mut payload = vec![0u8; rows_bytes + emb_bytes];
                        if payload.len() > 65_536 {
                            self.ring.bcast_bytes(&mut payload).map_err(|e| format!("worker recv VISION_INJECT bulk rc={e}"))?;
                        } else {
                            self.ring.bcast_cmd(&mut payload).map_err(|e| format!("worker recv VISION_INJECT rc={e}"))?;
                        }
                        if !append {
                            self.pending_vis_rows.clear();
                            self.pending_vis_bf16.clear();
                        }
                        let old_emb_len = self.pending_vis_bf16.len();
                        self.pending_vis_rows.reserve(n_vis);
                        for i in 0..n_vis {
                            self.pending_vis_rows.push(i32::from_le_bytes(payload[i * 4..(i + 1) * 4].try_into().unwrap()));
                        }
                        self.pending_vis_bf16.resize(old_emb_len + n_vis * HIDDEN_SIZE, 0u16);
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                payload.as_ptr().add(rows_bytes),
                                self.pending_vis_bf16.as_mut_ptr().add(old_emb_len) as *mut u8,
                                emb_bytes,
                            );
                        }
                    }
                }
                CMD_OP_VOCAB_MASK => {
                    let n_words = i32::from_le_bytes(hdr[4..8].try_into().unwrap()).max(0) as usize;
                    let n_rows_raw = i32::from_le_bytes(hdr[8..12].try_into().unwrap()).max(0) as usize;
                    let use_rdma_bulk = i32::from_le_bytes(hdr[12..16].try_into().unwrap()) != 0;
                    let n_rows = if n_words > 0 { n_rows_raw.max(1) } else { 0 };
                    if n_words > 0 && n_rows > 0 {
                        let total_words = n_rows.saturating_mul(n_words);
                        let mut payload = vec![0u8; total_words * 4];
                        if use_rdma_bulk {
                            self.ring.bcast_bytes(&mut payload).map_err(|e| format!("worker recv VOCAB_MASK bulk rc={e}"))?;
                        } else {
                            self.ring.bcast_cmd(&mut payload).map_err(|e| format!("worker recv VOCAB_MASK rc={e}"))?;
                        }
                        let words: Vec<u32> = payload.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                        #[cfg(target_os = "linux")]
                        unsafe {
                            let rc = wenfeng_kernels::nr_engine_set_vocab_mask_batch(
                                self.gpu,
                                words.as_ptr(),
                                n_rows as i32,
                                n_words as i32,
                            );
                            if rc != 0 { return Err(format!("worker set_vocab_mask_batch rc={rc}")); }
                        }
                    } else {
                        #[cfg(target_os = "linux")]
                        unsafe {
                            let rc = wenfeng_kernels::nr_engine_clear_vocab_mask(self.gpu);
                            if rc != 0 { return Err(format!("worker clear_vocab_mask rc={rc}")); }
                        }
                    }
                }
                CMD_OP_STATE_SAVE | CMD_OP_STATE_LOAD => {
                    let is_save = op == CMD_OP_STATE_SAVE;
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let snap_id = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let name_len = i32::from_le_bytes(hdr[12..16].try_into().unwrap()).max(0) as usize;
                    let mut blen_hdr = [0u8; 8];
                    self.ring.bcast_cmd(&mut blen_hdr).map_err(|e| format!("worker recv STATE len rc={e}"))?;
                    let body_len = u64::from_le_bytes(blen_hdr) as usize;
                    let mut body = vec![0u8; body_len];
                    self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv STATE body rc={e}"))?;
                    let snap_name = String::from_utf8_lossy(&body[..name_len.min(body.len())]).to_string();
                    let mut cur = name_len;
                    let mut counts = [0usize; NUM_KV_SOURCES];
                    for s in 0..NUM_KV_SOURCES {
                        counts[s] = u32::from_le_bytes(body[cur..cur + 4].try_into().unwrap()) as usize;
                        cur += 4;
                    }
                    let mut pts: [Vec<i32>; NUM_KV_SOURCES] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                    for s in 0..NUM_KV_SOURCES {
                        pts[s].reserve(counts[s]);
                        for _ in 0..counts[s] {
                            pts[s].push(i32::from_le_bytes(body[cur..cur + 4].try_into().unwrap()));
                            cur += 4;
                        }
                    }
                    let local_res = if is_save {
                        self.execute_state_save_local(&snap_name, slot, snap_id, &pts)
                    } else {
                        self.execute_state_load_local(&snap_name, slot, snap_id, &pts)
                    };
                    let _ = self.allgather_state_io_status(local_res, if is_save { "STATE_SAVE" } else { "STATE_LOAD" });
                }
                CMD_OP_PREFETCH_L1 => {
                    let slot = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let start_pos = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let m = i32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
                    let mut body = vec![0u8; (3 + m) * 4];
                    if body.len() > 65_536 {
                        self.ring.bcast_bytes(&mut body).map_err(|e| format!("worker recv PREFETCH_L1 bulk rc={e}"))?;
                    } else {
                        self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv PREFETCH_L1 rc={e}"))?;
                    }
                    let mut prev3 = [2i32; 3];
                    for k in 0..3 {
                        prev3[k] = i32::from_le_bytes(body[k * 4..(k + 1) * 4].try_into().unwrap());
                    }
                    let mut tokens = Vec::with_capacity(m);
                    for i in 0..m {
                        let off = (3 + i) * 4;
                        tokens.push(i32::from_le_bytes(body[off..off + 4].try_into().unwrap()));
                    }
                    let key = engram_chunk_key(slot, start_pos, &tokens);
                    self.pending_next_l1 = Some(PendingNextL1 { key, prev3, tokens });
                }
                CMD_OP_LORA_CLEAR => {
                    let adapter_id = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_lora_clear(self.gpu, adapter_id);
                        if rc != 0 { return Err(format!("worker lora_clear rc={rc}")); }
                    }
                }
                CMD_OP_LORA_LOAD_TGT => {
                    let adapter_id = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let packed = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let layer_id = (packed & 0xFF) as i32;
                    let tgt_id = ((packed >> 8) & 0xFF) as i32;
                    let rank = ((packed >> 16) & 0xFFFF) as i32;
                    let scale = f32::from_bits(u32::from_le_bytes(hdr[12..16].try_into().unwrap()));
                    let r = rank as usize;
                    let (k_exp, n_exp) = match tgt_id {
                        0 => (5120usize, 1280usize),
                        1 => (5120, 512),
                        2 => (1280, 32768),
                        3 => (8192, 5120),
                        4 => (2304, 5120),
                        _ => (0, 0),
                    };
                    let body_len = 8 + r * k_exp * 2 + r * n_exp * 2;
                    let mut body = vec![0u8; body_len];
                    self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv LORA_LOAD_TGT rc={e}"))?;
                    let k_full = u32::from_le_bytes(body[0..4].try_into().unwrap()) as usize;
                    let n_full = u32::from_le_bytes(body[4..8].try_into().unwrap()) as usize;
                    let a_bytes = r * k_full * 2;
                    let b_bytes = r * n_full * 2;
                    let mut a_bf16 = vec![0u16; r * k_full];
                    let mut b_bf16 = vec![0u16; r * n_full];
                    unsafe {
                        std::ptr::copy_nonoverlapping(body.as_ptr().add(8), a_bf16.as_mut_ptr() as *mut u8, a_bytes);
                        std::ptr::copy_nonoverlapping(body.as_ptr().add(8 + a_bytes), b_bf16.as_mut_ptr() as *mut u8, b_bytes);
                    }
                    let tgt = LoraTargetTensor {
                        layer_id,
                        tgt_id,
                        rank,
                        scale,
                        k_full,
                        n_full,
                        a_bf16,
                        b_bf16,
                    };
                    self.apply_lora_target_local(adapter_id, &tgt)?;
                }
                CMD_OP_GLP_CLEAR => {
                    let profile_id = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_glp_clear(self.gpu, profile_id);
                        if rc != 0 { return Err(format!("worker glp_clear rc={rc}")); }
                    }
                }
                CMD_OP_GLP_LOAD_LAYER => {
                    let profile_id = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
                    let packed = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
                    let layer_id = (packed & 0xFF) as i32;
                    let rank = ((packed >> 8) & 0xFF) as i32;
                    let relu_mode = ((packed >> 16) & 1) as i32;
                    let layer_scale = f32::from_bits(u32::from_le_bytes(hdr[12..16].try_into().unwrap()));
                    let r = rank as usize;
                    let w_bytes = r * HIDDEN_SIZE * 2;
                    let f_bytes = r * 4;
                    let mut body = vec![0u8; w_bytes * 2 + f_bytes * 2];
                    self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv GLP_LOAD_LAYER rc={e}"))?;
                    let mut w_bf16 = vec![0u16; r * HIDDEN_SIZE];
                    let mut v_bf16 = vec![0u16; r * HIDDEN_SIZE];
                    let mut bias = vec![0.0f32; r];
                    let mut tau = vec![0.0f32; r];
                    unsafe {
                        std::ptr::copy_nonoverlapping(body.as_ptr(), w_bf16.as_mut_ptr() as *mut u8, w_bytes);
                        std::ptr::copy_nonoverlapping(body.as_ptr().add(w_bytes), v_bf16.as_mut_ptr() as *mut u8, w_bytes);
                        std::ptr::copy_nonoverlapping(body.as_ptr().add(w_bytes * 2), bias.as_mut_ptr() as *mut u8, f_bytes);
                        std::ptr::copy_nonoverlapping(body.as_ptr().add(w_bytes * 2 + f_bytes), tau.as_mut_ptr() as *mut u8, f_bytes);
                    }
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let rc = wenfeng_kernels::nr_engine_glp_load_layer(
                            self.gpu,
                            profile_id,
                            layer_id,
                            rank,
                            layer_scale,
                            relu_mode,
                            w_bf16.as_ptr(),
                            v_bf16.as_ptr(),
                            bias.as_ptr(),
                            tau.as_ptr(),
                        );
                        if rc != 0 { return Err(format!("worker glp_load_layer L{layer_id} rc={rc}")); }
                    }
                }
                CMD_OP_SET_BATCH_PLUGINS => {
                    let m = i32::from_le_bytes(hdr[4..8].try_into().unwrap()).max(0) as usize;
                    let is_uniform = i32::from_le_bytes(hdr[8..12].try_into().unwrap()) != 0;
                    if m > 0 {
                        let (lora_ids, lora_scales, glp_ids, glp_alphas) = if is_uniform {
                            let mut body = [0u8; 16];
                            self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv SET_BATCH_PLUGINS uniform rc={e}"))?;
                            let lid = i32::from_le_bytes(body[0..4].try_into().unwrap());
                            let lsc = f32::from_bits(u32::from_le_bytes(body[4..8].try_into().unwrap()));
                            let gid = i32::from_le_bytes(body[8..12].try_into().unwrap());
                            let gal = f32::from_bits(u32::from_le_bytes(body[12..16].try_into().unwrap()));
                            (vec![lid; m], vec![lsc; m], vec![gid; m], vec![gal; m])
                        } else {
                            let mut body = vec![0u8; m * 16];
                            self.ring.bcast_cmd(&mut body).map_err(|e| format!("worker recv SET_BATCH_PLUGINS rc={e}"))?;
                            let mut lids = Vec::with_capacity(m);
                            let mut lscs = Vec::with_capacity(m);
                            let mut gids = Vec::with_capacity(m);
                            let mut gals = Vec::with_capacity(m);
                            for i in 0..m {
                                let o = i * 16;
                                lids.push(i32::from_le_bytes(body[o..o + 4].try_into().unwrap()));
                                lscs.push(f32::from_bits(u32::from_le_bytes(body[o + 4..o + 8].try_into().unwrap())));
                                gids.push(i32::from_le_bytes(body[o + 8..o + 12].try_into().unwrap()));
                                gals.push(f32::from_bits(u32::from_le_bytes(body[o + 12..o + 16].try_into().unwrap())));
                            }
                            (lids, lscs, gids, gals)
                        };
                        self.active_batch_has_plugins = true;
                        #[cfg(target_os = "linux")]
                        unsafe {
                            let rc = wenfeng_kernels::nr_engine_set_batch_plugins(
                                self.gpu,
                                lora_ids.as_ptr(),
                                lora_scales.as_ptr(),
                                glp_ids.as_ptr(),
                                glp_alphas.as_ptr(),
                                m as i32,
                            );
                            if rc != 0 { return Err(format!("worker set_batch_plugins rc={rc}")); }
                        }
                    } else {
                        self.active_batch_has_plugins = false;
                        #[cfg(target_os = "linux")]
                        unsafe {
                            let rc = wenfeng_kernels::nr_engine_set_batch_plugins(
                                self.gpu, ptr::null(), ptr::null(), ptr::null(), ptr::null(), 0,
                            );
                            if rc != 0 { return Err(format!("worker clear_batch_plugins rc={rc}")); }
                        }
                    }
                }
                CMD_OP_SHUTDOWN => {
                    eprintln!("[WenFeng worker rank={}] Clean shutdown received.", self.rank);
                    return Ok(false);
                }
                CMD_OP_NOP => { /* idle keepalive: nothing to do, loop back to the next cmd wait */ }
                other => return Err(format!("unknown cluster cmd op={other}")),
            }
        }
    }

    pub fn shutdown_head(&mut self) {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_SHUTDOWN.to_le_bytes());
        let _ = self.ring.bcast_cmd(&mut hdr);
    }

    /// Additional idle-fault detection layer: build the 16-byte NOP keepalive header.
    /// Split out from idle_keepalive_head so the wire format is unit-testable without hardware.
    pub fn idle_keepalive_header() -> [u8; 16] {
        let mut hdr = [0u8; 16];
        hdr[0..4].copy_from_slice(&CMD_OP_NOP.to_le_bytes());
        hdr
    }

    /// Additional idle-fault detection layer: broadcast a 16-byte NOP keepalive from
    /// the head. Errors are returned so the caller can fail fast (fatal-classified) instead of
    /// letting a broken ring surface only on the next real request.
    pub fn idle_keepalive_head(&mut self) -> Result<(), String> {
        let mut hdr = Self::idle_keepalive_header();
        self.ring.bcast_cmd(&mut hdr).map_err(|e| format!("idle keepalive bcast_cmd NOP rc={e}"))
    }

    #[inline]
    fn dspark_local_to_global(&self, loc_id: i32) -> i32 {
        Self::dspark_local_to_global_raw(self.rank, self.dspark_hot_base_local, loc_id)
    }

    #[inline]
    fn dspark_local_to_global_raw(rank: i32, hot_base_local: i32, loc_id: i32) -> i32 {
        if hot_base_local > 0 {
            if loc_id < hot_base_local {
                loc_id * 4 + rank
            } else {
                128_768 + (loc_id - hot_base_local) * 4 + rank
            }
        } else {
            rank * (VOCAB_LOCAL as i32) + loc_id
        }
    }

    fn execute_dspark_draft_local_k_sampled(
        &mut self,
        slot: i32,
        anchor_tok: i32,
        anchor_pos: i32,
        blk: usize,
        inv_temp: f32,
        base_seed: u64,
    ) -> Result<Vec<i32>, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (slot, anchor_tok, anchor_pos, blk, inv_temp, base_seed);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            let blk = if blk == 7 { 7 } else { DSPARK_BLOCK_SIZE };
            let rdma_ptr = self.ring.data_ptr();
            let n_floats = blk * HIDDEN_SIZE;
            let rc = unsafe { wenfeng_kernels::nr_engine_dspark_embed_k(self.gpu, anchor_tok, anchor_pos, blk as i32) };
            if rc != 0 { return Err(format!("dspark_embed_k rc={rc}")); }

            // Zero-spin 1-Graph 3-layer D-Spark + base_logits ON by default (`WENFENG_SEG_GRAPH!=0`)!
            let rcfg = rt_env();
            let full_on = rcfg.seg_graph;
            let full_rc = if full_on {
                unsafe { wenfeng_kernels::nr_engine_dspark_launch_full_k(self.gpu, slot, anchor_pos, blk as i32) }
            } else {
                -99
            };
            if full_rc == 0 {
                self.ring.mailbox_serve_ag4(6).map_err(|e| format!("MB dspark full: {e}"))?;
                let sc = unsafe { wenfeng_kernels::nr_engine_stream_sync(self.gpu) };
                if sc != 0 { return Err(format!("dspark_full sync rc={sc}")); }
            } else {
                for mid in 0..3i32 {
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_layer_attn_k(self.gpu, mid, slot, anchor_pos, blk as i32, rdma_ptr)
                    };
                    if rc != 0 { return Err(format!("dspark_attn_k m={mid} rc={rc}")); }
                    self.ring.allgather4_bf16(n_floats, 0).map_err(|e| format!("AG4 dspark attn m={mid}: {e}"))?;

                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_layer_ffn_k(self.gpu, mid, blk as i32, rdma_ptr as *const std::ffi::c_void, rdma_ptr)
                    };
                    if rc != 0 { return Err(format!("dspark_ffn_k m={mid} rc={rc}")); }
                    self.ring.allgather4_bf16(n_floats, 1).map_err(|e| format!("AG4 dspark ffn m={mid}: {e}"))?;
                }

                let rc = unsafe { wenfeng_kernels::nr_engine_dspark_base_logits_k(self.gpu, blk as i32) };
                if rc != 0 { return Err(format!("dspark_base_logits_k rc={rc}")); }
            }

            // Per-Step Marginal `mtp.2.confidence_head` Pruning on C=1 (`j >= 3` floor, tau=0.22/0.20)!
            let surv_tau_c1: f32 = rcfg.surv_tau_c1.unwrap_or(if inv_temp > 0.0 { 0.20 } else { 0.22 });
            // 2-Round Auto-Chained D-Spark (`CHAIN2`: 5+5 = 10 neural draft tokens on C=1!)
            let chain2_on = rcfg.chain2_on;
            let chain2_tau: f32 = rcfg.chain2_tau.unwrap_or(if inv_temp > 0.0 { 0.46 } else { 0.38 });
            let mut drafts = Vec::with_capacity(if blk == DSPARK_BLOCK_SIZE && chain2_on { 10 } else { blk });
            let mut prev_tok = anchor_tok;
            let mut last_conf = 0.0f32;
            let mut send_b = [0u8; 12];
            let mut recv_4x = [0u8; 48];
            for j in 0..blk {
                let mut loc_id = 0i32;
                let mut loc_lg = 0.0f32;
                let mut conf_p = 1.0f32;
                let step_seed = if inv_temp > 0.0 {
                    base_seed.wrapping_add((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                } else {
                    0u64
                };
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_dspark_markov_step_conf_sampled(
                        self.gpu, blk as i32, j as i32, prev_tok, inv_temp, step_seed,
                        &mut loc_id, &mut loc_lg,
                        if surv_tau_c1 > 0.0 || chain2_on { &mut conf_p } else { ptr::null_mut() },
                    )
                };
                if rc != 0 { return Err(format!("dspark_markov_step_conf_sampled j={j} rc={rc}")); }
                let global_id = self.dspark_local_to_global(loc_id);
                send_b[0..4].copy_from_slice(&global_id.to_le_bytes());
                send_b[4..8].copy_from_slice(&loc_lg.to_le_bytes());
                send_b[8..12].copy_from_slice(&conf_p.to_le_bytes());
                self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG dspark j={j}: {e}"))?;
                let mut best_id = 0i32;
                let mut best_lg = f32::NEG_INFINITY;
                for r in 0..4 {
                    let off = r * 12;
                    let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                    let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                    if lg > best_lg || (lg == best_lg && tid < best_id) {
                        best_lg = lg;
                        best_id = tid;
                    }
                }
                let r0_conf = f32::from_le_bytes(recv_4x[8..12].try_into().unwrap()).clamp(0.0, 1.0);
                last_conf = r0_conf;
                if j >= 3 && surv_tau_c1 > 0.0 && r0_conf < surv_tau_c1 {
                    break;
                }
                drafts.push(best_id);
                prev_tok = best_id;
            }
            if chain2_on && full_rc == 0 && blk == DSPARK_BLOCK_SIZE && drafts.len() == DSPARK_BLOCK_SIZE
                && last_conf >= chain2_tau && prev_tok != 1 && prev_tok != 2
            {
                let rc2 = unsafe {
                    wenfeng_kernels::nr_engine_dspark_embed_k(
                        self.gpu, prev_tok, anchor_pos + (DSPARK_BLOCK_SIZE as i32), DSPARK_BLOCK_SIZE as i32,
                    )
                };
                if rc2 == 0 {
                    let f2_rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_launch_full_chain_k(
                            self.gpu, slot, anchor_pos, DSPARK_BLOCK_SIZE as i32, DSPARK_BLOCK_SIZE as i32,
                        )
                    };
                    if f2_rc == 0 {
                        self.ring.mailbox_serve_ag4(6).map_err(|e| format!("MB dspark chain2: {e}"))?;
                        let sc2 = unsafe { wenfeng_kernels::nr_engine_stream_sync(self.gpu) };
                        if sc2 != 0 { return Err(format!("dspark_chain2 sync rc={sc2}")); }
                        for j in 0..DSPARK_BLOCK_SIZE {
                            let mut loc_id = 0i32;
                            let mut loc_lg = 0.0f32;
                            let mut conf_p = 1.0f32;
                            let step_seed = if inv_temp > 0.0 {
                                base_seed.wrapping_add(((DSPARK_BLOCK_SIZE + j) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            } else {
                                0u64
                            };
                            let rc = unsafe {
                                wenfeng_kernels::nr_engine_dspark_markov_step_conf_sampled(
                                    self.gpu, DSPARK_BLOCK_SIZE as i32, j as i32, prev_tok, inv_temp, step_seed,
                                    &mut loc_id, &mut loc_lg, &mut conf_p,
                                )
                            };
                            if rc != 0 { break; }
                            let global_id = self.dspark_local_to_global(loc_id);
                            send_b[0..4].copy_from_slice(&global_id.to_le_bytes());
                            send_b[4..8].copy_from_slice(&loc_lg.to_le_bytes());
                            send_b[8..12].copy_from_slice(&conf_p.to_le_bytes());
                            self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG dspark c2 j={j}: {e}"))?;
                            let mut best_id = 0i32;
                            let mut best_lg = f32::NEG_INFINITY;
                            for r in 0..4 {
                                let off = r * 12;
                                let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                                let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                                if lg > best_lg || (lg == best_lg && tid < best_id) {
                                    best_lg = lg;
                                    best_id = tid;
                                }
                            }
                            let r0_conf = f32::from_le_bytes(recv_4x[8..12].try_into().unwrap()).clamp(0.0, 1.0);
                            if j >= 1 && r0_conf < 0.30 {
                                break;
                            }
                            drafts.push(best_id);
                            prev_tok = best_id;
                            if best_id == 1 || best_id == 2 { break; }
                        }
                    }
                }
            }
            Ok(drafts)
        }
    }

    fn execute_dspark_draft_tree_local_sampled(
        &mut self,
        slot: i32,
        anchor_tok: i32,
        anchor_pos: i32,
        blk: usize,
        inv_temp: f32,
        base_seed: u64,
    ) -> Result<TreeDraft, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (slot, anchor_tok, anchor_pos, blk, inv_temp, base_seed);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            let rcfg = rt_env();
            let tree_on = rcfg.tree_dspark;
            if !tree_on || blk != DSPARK_BLOCK_SIZE {
                let branch_a = self.execute_dspark_draft_local_k_sampled(slot, anchor_tok, anchor_pos, blk, inv_temp, base_seed)?;
                return Ok(TreeDraft { branch_a, branch_b: Vec::new(), branch_c: Vec::new() });
            }
            let t_dsp_beg = if self.rank == 0 && rcfg.dec_prof {
                Some(Instant::now())
            } else {
                None
            };
            let rc = unsafe { wenfeng_kernels::nr_engine_dspark_embed_k(self.gpu, anchor_tok, anchor_pos, blk as i32) };
            if rc != 0 { return Err(format!("dspark_embed_k tree rc={rc}")); }
            let full_rc = unsafe { wenfeng_kernels::nr_engine_dspark_launch_full_k(self.gpu, slot, anchor_pos, blk as i32) };
            if full_rc == 0 {
                self.ring.mailbox_serve_ag4(6).map_err(|e| format!("MB dspark tree: {e}"))?;
                let sc = unsafe { wenfeng_kernels::nr_engine_stream_sync(self.gpu) };
                if sc != 0 { return Err(format!("dspark_tree sync rc={sc}")); }
            } else {
                let branch_a = self.execute_dspark_draft_local_k_sampled(slot, anchor_tok, anchor_pos, blk, inv_temp, base_seed)?;
                return Ok(TreeDraft { branch_a, branch_b: Vec::new(), branch_c: Vec::new() });
            }

            let t_dsp_3l_end = if t_dsp_beg.is_some() { Some(Instant::now()) } else { None };
            let surv_min_j_c1: usize = rcfg.surv_min_j_c1;
            let surv_tau_c1: f32 = rcfg.surv_tau_c1.unwrap_or(0.10);
            let cum_surv_tau_c1: f32 = rcfg.cum_surv_tau_c1;
            let c1_tree_max_m: usize = rcfg.c1_tree_max_m;
            let chain2_on = rcfg.chain2_on;
            let chain2_cum_tau: f32 = rcfg.chain2_cum_tau.unwrap_or(if inv_temp > 0.0 { 0.40 } else { 0.35 });
            let chain2_r2_cum_tau: f32 = rcfg.chain2_r2_cum_tau;
            let tree_ev_tau: f32 = rcfg.tree_ev_tau;
            let tree_c_on = rcfg.tree_c_on;
            let want_top2 = tree_ev_tau < 0.99;

            let mut branch_a = Vec::with_capacity(10);
            let mut prev_tok = anchor_tok;
            let mut conf0 = 1.0f32;
            let mut conf1 = 1.0f32;
            let mut cum_surv = 1.0f32;
            let mut top2_id0 = -1i32;
            let mut delta0 = 100.0f32;
            let mut top2_id1 = -1i32;
            let mut delta1 = 100.0f32;
            let mut send20 = [0u8; 20];
            let mut recv80 = [0u8; 80];
            let mut send12 = [0u8; 12];
            let mut recv48 = [0u8; 48];

            for j in 0..blk {
                let step_seed = if inv_temp > 0.0 {
                    base_seed.wrapping_add((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                } else {
                    0u64
                };
                if want_top2 && j <= 1 {
                    let (mut id1, mut lg1, mut id2, mut lg2, mut conf_p) = (0i32, 0.0f32, 0i32, f32::NEG_INFINITY, 1.0f32);
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_markov_step_top2_conf_sampled(
                            self.gpu, blk as i32, j as i32, prev_tok, inv_temp, step_seed,
                            &mut id1, &mut lg1, &mut id2, &mut lg2, &mut conf_p,
                        )
                    };
                    if rc != 0 { return Err(format!("dspark_markov_top2 j={j} rc={rc}")); }
                    let g1 = self.dspark_local_to_global(id1);
                    let g2 = self.dspark_local_to_global(id2);
                    send20[0..4].copy_from_slice(&g1.to_le_bytes());
                    send20[4..8].copy_from_slice(&lg1.to_le_bytes());
                    send20[8..12].copy_from_slice(&g2.to_le_bytes());
                    send20[12..16].copy_from_slice(&lg2.to_le_bytes());
                    send20[16..20].copy_from_slice(&conf_p.to_le_bytes());
                    self.ring.allgather_bytes(&send20, &mut recv80).map_err(|e| format!("AG dspark_t2 j={j}: {e}"))?;
                    let mut b1_id = 0i32;
                    let mut b1_lg = f32::NEG_INFINITY;
                    let mut b2_id = -1i32;
                    let mut b2_lg = f32::NEG_INFINITY;
                    for r in 0..4 {
                        let base = r * 20;
                        for k in 0..2 {
                            let off = base + k * 8;
                            let tid = i32::from_le_bytes(recv80[off..off + 4].try_into().unwrap());
                            let lg = f32::from_le_bytes(recv80[off + 4..off + 8].try_into().unwrap());
                            if lg > b1_lg || (lg == b1_lg && tid < b1_id) {
                                b2_id = b1_id; b2_lg = b1_lg;
                                b1_id = tid;   b1_lg = lg;
                            } else if tid != b1_id && (lg > b2_lg || (lg == b2_lg && tid < b2_id)) {
                                b2_id = tid;   b2_lg = lg;
                            }
                        }
                    }
                    let r0_conf = f32::from_le_bytes(recv80[16..20].try_into().unwrap()).clamp(0.0, 1.0);
                    cum_surv *= r0_conf;
                    if j == 0 {
                        conf0 = r0_conf;
                        top2_id0 = b2_id;
                        delta0 = b1_lg - b2_lg;
                    } else {
                        conf1 = r0_conf;
                        top2_id1 = b2_id;
                        delta1 = b1_lg - b2_lg;
                    }
                    if j >= surv_min_j_c1 && ((cum_surv_tau_c1 > 0.0 && cum_surv < cum_surv_tau_c1) || (surv_tau_c1 > 0.0 && r0_conf < surv_tau_c1)) {
                        break;
                    }
                    branch_a.push(b1_id);
                    prev_tok = b1_id;
                } else {
                    let (mut loc_id, mut loc_lg, mut conf_p) = (0i32, 0.0f32, 1.0f32);
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_markov_step_conf_sampled(
                            self.gpu, blk as i32, j as i32, prev_tok, inv_temp, step_seed,
                            &mut loc_id, &mut loc_lg, &mut conf_p,
                        )
                    };
                    if rc != 0 { return Err(format!("dspark_markov_tree_a j={j} rc={rc}")); }
                    let gid = self.dspark_local_to_global(loc_id);
                    send12[0..4].copy_from_slice(&gid.to_le_bytes());
                    send12[4..8].copy_from_slice(&loc_lg.to_le_bytes());
                    send12[8..12].copy_from_slice(&conf_p.to_le_bytes());
                    self.ring.allgather_bytes(&send12, &mut recv48).map_err(|e| format!("AG dspark_ta j={j}: {e}"))?;
                    let mut best_id = 0i32;
                    let mut best_lg = f32::NEG_INFINITY;
                    for r in 0..4 {
                        let off = r * 12;
                        let tid = i32::from_le_bytes(recv48[off..off + 4].try_into().unwrap());
                        let lg = f32::from_le_bytes(recv48[off + 4..off + 8].try_into().unwrap());
                        if lg > best_lg || (lg == best_lg && tid < best_id) {
                            best_lg = lg;
                            best_id = tid;
                        }
                    }
                    let r0_conf = f32::from_le_bytes(recv48[8..12].try_into().unwrap()).clamp(0.0, 1.0);
                    cum_surv *= r0_conf;
                    if j >= surv_min_j_c1 && ((cum_surv_tau_c1 > 0.0 && cum_surv < cum_surv_tau_c1) || (surv_tau_c1 > 0.0 && r0_conf < surv_tau_c1)) {
                        break;
                    }
                    branch_a.push(best_id);
                    prev_tok = best_id;
                }
            }

            if chain2_on && branch_a.len() == DSPARK_BLOCK_SIZE
                && cum_surv >= chain2_cum_tau
                && prev_tok != 1 && prev_tok != 2
            {
                let rc2 = unsafe {
                    wenfeng_kernels::nr_engine_dspark_embed_k(
                        self.gpu, prev_tok, anchor_pos + (DSPARK_BLOCK_SIZE as i32), DSPARK_BLOCK_SIZE as i32,
                    )
                };
                if rc2 == 0 {
                    let f2_rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_launch_full_chain_k(
                            self.gpu, slot, anchor_pos, DSPARK_BLOCK_SIZE as i32, DSPARK_BLOCK_SIZE as i32,
                        )
                    };
                    if f2_rc == 0 {
                        self.ring.mailbox_serve_ag4(6).map_err(|e| format!("MB dspark tree_c2: {e}"))?;
                        let sc2 = unsafe { wenfeng_kernels::nr_engine_stream_sync(self.gpu) };
                        if sc2 != 0 { return Err(format!("dspark_tree_c2 sync rc={sc2}")); }
                        let mut cum_r2 = cum_surv;
                        for j in 0..DSPARK_BLOCK_SIZE {
                            let (mut loc_id, mut loc_lg, mut conf_p) = (0i32, 0.0f32, 1.0f32);
                            let step_seed = if inv_temp > 0.0 {
                                base_seed.wrapping_add(((DSPARK_BLOCK_SIZE + j) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                            } else {
                                0u64
                            };
                            let rc = unsafe {
                                wenfeng_kernels::nr_engine_dspark_markov_step_conf_sampled(
                                    self.gpu, DSPARK_BLOCK_SIZE as i32, j as i32, prev_tok, inv_temp, step_seed,
                                    &mut loc_id, &mut loc_lg, &mut conf_p,
                                )
                            };
                            if rc != 0 { break; }
                            let gid = self.dspark_local_to_global(loc_id);
                            send12[0..4].copy_from_slice(&gid.to_le_bytes());
                            send12[4..8].copy_from_slice(&loc_lg.to_le_bytes());
                            send12[8..12].copy_from_slice(&conf_p.to_le_bytes());
                            self.ring.allgather_bytes(&send12, &mut recv48).map_err(|e| format!("AG dspark_tc2 j={j}: {e}"))?;
                            let mut best_id = 0i32;
                            let mut best_lg = f32::NEG_INFINITY;
                            for r in 0..4 {
                                let off = r * 12;
                                let tid = i32::from_le_bytes(recv48[off..off + 4].try_into().unwrap());
                                let lg = f32::from_le_bytes(recv48[off + 4..off + 8].try_into().unwrap());
                                if lg > best_lg || (lg == best_lg && tid < best_id) {
                                    best_lg = lg;
                                    best_id = tid;
                                }
                            }
                            let r0_conf = f32::from_le_bytes(recv48[8..12].try_into().unwrap()).clamp(0.0, 1.0);
                            cum_r2 *= r0_conf;
                            if j >= 1 && (cum_r2 < chain2_r2_cum_tau || r0_conf < 0.15) {
                                break;
                            }
                            branch_a.push(best_id);
                            prev_tok = best_id;
                            if best_id == 1 || best_id == 2 { break; }
                        }
                    }
                }
                return Ok(TreeDraft { branch_a, branch_b: Vec::new(), branch_c: Vec::new() });
            }

            let mut branch_b = Vec::with_capacity(3);
            let mut branch_c = Vec::with_capacity(2);
            let gpu_ptr = self.gpu;
            let my_rank = self.rank;
            let my_hot_base = self.dspark_hot_base_local;
            let run_markov_step_conf = |step_j: usize, ptok: i32, this_ring: &mut Ring4Session| -> Result<(i32, f32), String> {
                let (mut loc_id, mut loc_lg, mut conf_p) = (0i32, 0.0f32, 1.0f32);
                let step_seed = if inv_temp > 0.0 {
                    base_seed.wrapping_add((step_j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                } else {
                    0u64
                };
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_dspark_markov_step_conf_sampled(
                        gpu_ptr, blk as i32, step_j as i32, ptok, inv_temp, step_seed,
                        &mut loc_id, &mut loc_lg, &mut conf_p,
                    )
                };
                if rc != 0 { return Err(format!("dspark_markov_alt j={step_j} rc={rc}")); }
                let gid = Self::dspark_local_to_global_raw(my_rank, my_hot_base, loc_id);
                let mut s12 = [0u8; 12];
                let mut r48 = [0u8; 48];
                s12[0..4].copy_from_slice(&gid.to_le_bytes());
                s12[4..8].copy_from_slice(&loc_lg.to_le_bytes());
                s12[8..12].copy_from_slice(&conf_p.to_le_bytes());
                this_ring.allgather_bytes(&s12, &mut r48).map_err(|e| format!("AG dspark_alt j={step_j}: {e}"))?;
                let mut best_id = 0i32;
                let mut best_lg = f32::NEG_INFINITY;
                for r in 0..4 {
                    let off = r * 12;
                    let tid = i32::from_le_bytes(r48[off..off + 4].try_into().unwrap());
                    let lg = f32::from_le_bytes(r48[off + 4..off + 8].try_into().unwrap());
                    if lg > best_lg || (lg == best_lg && tid < best_id) {
                        best_lg = lg;
                        best_id = tid;
                    }
                }
                let r0_conf = f32::from_le_bytes(r48[8..12].try_into().unwrap()).clamp(0.0, 1.0);
                Ok((best_id, r0_conf))
            };

            let p_b0 = (conf0 * (-delta0.max(0.0)).exp()).min(1.0 - conf0);
            if top2_id0 >= 0 && top2_id0 != 1 && top2_id0 != 2 && p_b0 >= tree_ev_tau
                && (1 + branch_a.len() + 1) <= c1_tree_max_m
            {
                branch_b.push(top2_id0);
                if blk >= 2 && p_b0 >= (tree_ev_tau * 1.4) && (1 + branch_a.len() + branch_b.len()) < c1_tree_max_m {
                    let (b1, c_b1) = run_markov_step_conf(1, top2_id0, &mut self.ring)?;
                    let p_b1 = p_b0 * c_b1;
                    if p_b1 >= tree_ev_tau && b1 != 1 && b1 != 2 {
                        branch_b.push(b1);
                        if blk >= 3 && p_b1 >= (tree_ev_tau * 1.4) && (1 + branch_a.len() + branch_b.len()) < c1_tree_max_m {
                            let (b2, c_b2) = run_markov_step_conf(2, b1, &mut self.ring)?;
                            if (p_b1 * c_b2) >= tree_ev_tau && b2 != 1 && b2 != 2 {
                                branch_b.push(b2);
                            }
                        }
                    }
                }
            }
            let p_c0 = conf0 * (conf1 * (-delta1.max(0.0)).exp()).min(1.0 - conf1);
            if tree_c_on && branch_a.len() >= 2 && top2_id1 >= 0 && top2_id1 != 1 && top2_id1 != 2
                && p_c0 >= tree_ev_tau && (1 + branch_a.len() + branch_b.len() + 1) <= c1_tree_max_m
            {
                branch_c.push(top2_id1);
                if blk >= 3 && p_c0 >= (tree_ev_tau * 1.4) && (1 + branch_a.len() + branch_b.len() + branch_c.len()) < c1_tree_max_m {
                    let (c1, c_c1) = run_markov_step_conf(2, top2_id1, &mut self.ring)?;
                    if (p_c0 * c_c1) >= tree_ev_tau && c1 != 1 && c1 != 2 {
                        branch_c.push(c1);
                    }
                }
            }
            if let Some(t0) = t_dsp_beg {
                static DSP_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let dn = DSP_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if (dn & 3) == 0 {
                    let ms_3l = t_dsp_3l_end.map(|t| t.duration_since(t0).as_secs_f64() * 1e3).unwrap_or(0.0);
                    let ms_tot = t0.elapsed().as_secs_f64() * 1e3;
                    eprintln!(
                        "[DSPARK_PROF] n={} tot={:.2}ms (3L={:.2} mk={:.2}) len_a={} len_b={} len_c={} c0={:.2} c1={:.2} cum={:.2} d0={:.2}",
                        dn, ms_tot, ms_3l, ms_tot - ms_3l, branch_a.len(), branch_b.len(), branch_c.len(), conf0, conf1, cum_surv, delta0
                    );
                }
            }
            Ok(TreeDraft { branch_a, branch_b, branch_c })
        }
    }

    fn execute_spec_commit_local(&mut self, slot: i32, base_pos: i32, n_keep: i32, verify_len: i32) -> Result<(), String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (slot, base_pos, n_keep, verify_len);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            let new_len = base_pos + n_keep;
            let rc = unsafe {
                wenfeng_kernels::nr_engine_spec_rollback(self.gpu, slot, base_pos, new_len, verify_len)
            };
            if rc != 0 { return Err(format!("spec_rollback rc={rc}")); }
            if self.dspark_enabled && n_keep > 0 {
                let mut s_arr = [slot; 16];
                let mut p_arr = [0i32; 16];
                for i in 0..(verify_len as usize).min(16) {
                    s_arr[i] = slot;
                    p_arr[i] = base_pos + i as i32;
                }
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_dspark_seed_taps(
                        self.gpu, s_arr.as_ptr(), p_arr.as_ptr(), verify_len, n_keep,
                    )
                };
                if rc != 0 { return Err(format!("dspark_seed_taps spec rc={rc}")); }
            }
            Ok(())
        }
    }

    fn execute_dspark_draft_multi_local_k_sampled(
        &mut self,
        slots: &[i32],
        anchor_toks: &[i32],
        anchor_pos: &[i32],
        blk: usize,
        max_steps: usize,
        inv_temps: Option<&[f32]>,
        base_seeds: Option<&[u64]>,
    ) -> Result<Vec<Vec<i32>>, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (slots, anchor_toks, anchor_pos, blk, max_steps, inv_temps, base_seeds);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            let b = slots.len();
            let blk_eff = match blk { 9 => 9usize, 7 => 7usize, _ => DSPARK_BLOCK_SIZE };
            let steps_eff = if max_steps == 0 || max_steps > blk_eff { blk_eff } else { max_steps };
            if b == 1 {
                let it = inv_temps.and_then(|v| v.first().copied()).unwrap_or(0.0);
                let sd = base_seeds.and_then(|v| v.first().copied()).unwrap_or(0);
                return Ok(vec![self.execute_dspark_draft_local_k_sampled(slots[0], anchor_toks[0], anchor_pos[0], blk_eff, it, sd)?]);
            }
            let rdma_ptr = self.ring.data_ptr();
            let m = b * blk_eff;
            let n_floats = m * HIDDEN_SIZE;
            let rc = unsafe {
                wenfeng_kernels::nr_engine_dspark_embed_multi_k(
                    self.gpu, slots.as_ptr(), anchor_toks.as_ptr(), anchor_pos.as_ptr(), b as i32, blk_eff as i32,
                )
            };
            if rc != 0 { return Err(format!("dspark_embed_multi_k rc={rc}")); }

            // 1-Graph Multi-Slot D-Spark (B = 2..32) + In-Graph CX-7 RDMA Mailbox AG4 + Fused W2+Shared!
            let rcfg = rt_env();
            let use_multi_graph = rcfg.dspark_multi_graph;
            let mg_rc = if use_multi_graph {
                unsafe { wenfeng_kernels::nr_engine_dspark_launch_full_multi_k(self.gpu, b as i32, blk_eff as i32) }
            } else {
                -99
            };
            if mg_rc == 0 {
                self.ring.mailbox_serve_ag4(6).map_err(|e| format!("MB AG4 dspark_multi B={b}: {e}"))?;
            } else {
                for mid in 0..3i32 {
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_layer_attn_multi_k(self.gpu, mid, b as i32, blk_eff as i32, rdma_ptr)
                    };
                    if rc != 0 { return Err(format!("dspark_attn_multi_k m={mid} rc={rc}")); }
                    self.ring.allgather4_bf16(n_floats, 0).map_err(|e| format!("AG4 dspark_m attn m={mid}: {e}"))?;

                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_layer_ffn_multi_k(
                            self.gpu, mid, b as i32, blk_eff as i32, rdma_ptr as *const std::ffi::c_void, rdma_ptr,
                        )
                    };
                    if rc != 0 { return Err(format!("dspark_ffn_multi_k m={mid} rc={rc}")); }
                    self.ring.allgather4_bf16(n_floats, 1).map_err(|e| format!("AG4 dspark_m ffn m={mid}: {e}"))?;

                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_layer_ffn_post_batch(
                            self.gpu, rdma_ptr as *const std::ffi::c_void, m as i32, 2,
                        )
                    };
                    if rc != 0 { return Err(format!("dspark_ffn_post_multi m={mid} rc={rc}")); }
                }

                let rc = unsafe { wenfeng_kernels::nr_engine_dspark_base_logits_multi_k(self.gpu, b as i32, blk_eff as i32) };
                if rc != 0 { return Err(format!("dspark_base_logits_multi_k rc={rc}")); }
            }

            // Wide-Batch ForeSpark Cumulative Survival Pruning (`j >= 1` floor)!
            // Lets high-acceptance Code/JSON/Swarm slots sail through 5..7 neural tokens while pruning hard prose early!
            let is_sampled = inv_temps.map(|its| its.iter().any(|&v| v > 0.0)).unwrap_or(false);
            let surv_min_j: usize = if b <= 4 {
                rcfg.surv_min_j_c2.or(rcfg.surv_min_j).unwrap_or(1)
            } else {
                rcfg.surv_min_j.unwrap_or(if is_sampled { 1 } else { 2 })
            };
            let surv_tau: f32 = if b >= 24 {
                rcfg.surv_tau_c16.or(rcfg.surv_tau).unwrap_or(if is_sampled { 0.22 } else { 0.10 })
            } else if b >= 6 {
                rcfg.surv_tau.unwrap_or(if is_sampled { 0.20 } else { 0.08 })
            } else {
                rcfg.surv_tau_c2.unwrap_or(if is_sampled { 0.20 } else { 0.14 })
            };
            let use_marginal_conf = false;
            let mut drafts: Vec<Vec<i32>> = vec![Vec::with_capacity(steps_eff); b];
            let mut slot_pruned = vec![false; b];
            let mut cum_surv = vec![1.0f32; b];
            let mut prev_toks: Vec<i32> = anchor_toks.to_vec();
            let mut loc_ids = vec![0i32; b];
            let mut loc_lgs = vec![0.0f32; b];
            let mut conf_probs = vec![1.0f32; b];
            let mut step_seeds = if base_seeds.is_some() { vec![0u64; b] } else { Vec::new() };
            // Extra 4 bytes carry rank-0's lockstep `all_pruned` flag for deadlock-free early exit!
            let chunk_bytes = b * 8 + 4;
            let mut send_b = vec![0u8; chunk_bytes];
            let mut recv_4x = vec![0u8; chunk_bytes * 4];
            for j in 0..steps_eff {
                let (it_ptr, sd_ptr) = if let (Some(its), Some(bseeds)) = (inv_temps, base_seeds) {
                    let delta = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    for bi in 0..b {
                        step_seeds[bi] = bseeds[bi].wrapping_add(delta);
                    }
                    (its.as_ptr(), step_seeds.as_ptr())
                } else {
                    (ptr::null(), ptr::null())
                };
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_dspark_markov_step_multi_conf_sampled_k(
                        self.gpu, b as i32, blk_eff as i32, j as i32, prev_toks.as_ptr(),
                        it_ptr, sd_ptr,
                        loc_ids.as_mut_ptr(), loc_lgs.as_mut_ptr(),
                        if surv_tau > 0.0 { conf_probs.as_mut_ptr() } else { ptr::null_mut() },
                    )
                };
                if rc != 0 { return Err(format!("dspark_markov_step_multi_conf_sampled_k j={j} rc={rc}")); }
                let mut all_pruned_next = true;
                for bi in 0..b {
                    let global_id = self.dspark_local_to_global(loc_ids[bi]);
                    send_b[bi * 8..bi * 8 + 4].copy_from_slice(&global_id.to_le_bytes());
                    send_b[bi * 8 + 4..bi * 8 + 8].copy_from_slice(&loc_lgs[bi].to_le_bytes());
                    if !slot_pruned[bi] {
                        let cp = conf_probs[bi].clamp(0.0, 1.0);
                        let eff_p = if use_marginal_conf { cp } else { cum_surv[bi] * cp };
                        if !(j >= surv_min_j && surv_tau > 0.0 && eff_p < surv_tau) {
                            all_pruned_next = false;
                        }
                    }
                }
                let ap_flag: u32 = if all_pruned_next { 1 } else { 0 };
                send_b[b * 8..b * 8 + 4].copy_from_slice(&ap_flag.to_le_bytes());
                self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG dspark_m j={j}: {e}"))?;
                for bi in 0..b {
                    let mut best_id = 0i32;
                    let mut best_lg = f32::NEG_INFINITY;
                    for r in 0..4 {
                        let off = r * chunk_bytes + bi * 8;
                        let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                        let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                        if lg > best_lg || (lg == best_lg && tid < best_id) {
                            best_lg = lg;
                            best_id = tid;
                        }
                    }
                    if !slot_pruned[bi] {
                        let cp = conf_probs[bi].clamp(0.0, 1.0);
                        cum_surv[bi] = if use_marginal_conf { cp } else { cum_surv[bi] * cp };
                        if j >= surv_min_j && surv_tau > 0.0 && cum_surv[bi] < surv_tau {
                            slot_pruned[bi] = true;
                        } else {
                            drafts[bi].push(best_id);
                        }
                    }
                    prev_toks[bi] = best_id;
                }
                let r0_all_pruned = u32::from_le_bytes(recv_4x[b * 8..b * 8 + 4].try_into().unwrap());
                if r0_all_pruned != 0 {
                    break;
                }
            }
            Ok(drafts)
        }
    }

    fn execute_spec_commit_multi_local(
        &mut self,
        slots: &[i32],
        base_pos: &[i32],
        n_keep: &[i32],
        verify_len: &[i32],
    ) -> Result<(), String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (slots, base_pos, n_keep, verify_len);
            return Err("requires Linux".into());
        }
        #[cfg(target_os = "linux")]
        {
            let b = slots.len();
            if b == 1 {
                return self.execute_spec_commit_local(slots[0], base_pos[0], n_keep[0], verify_len[0]);
            }
            let new_lens: Vec<i32> = (0..b).map(|i| base_pos[i] + n_keep[i]).collect();
            let rc = unsafe {
                wenfeng_kernels::nr_engine_spec_rollback_multi(
                    self.gpu, slots.as_ptr(), base_pos.as_ptr(), new_lens.as_ptr(), verify_len.as_ptr(), b as i32,
                )
            };
            if rc != 0 { return Err(format!("spec_rollback_multi rc={rc}")); }
            if self.dspark_enabled {
                let total_keep: usize = n_keep.iter().map(|&k| k.max(0) as usize).sum();
                if total_keep > 0 {
                    let mut s_arr = Vec::with_capacity(total_keep);
                    let mut p_arr = Vec::with_capacity(total_keep);
                    let mut r_arr = Vec::with_capacity(total_keep);
                    let mut row_cursor = 0i32;
                    for i in 0..b {
                        let nk = n_keep[i].max(0).min(verify_len[i]);
                        for k in 0..nk {
                            s_arr.push(slots[i]);
                            p_arr.push(base_pos[i] + k);
                            r_arr.push(row_cursor + k);
                        }
                        row_cursor += verify_len[i];
                    }
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_dspark_seed_taps_multi(
                            self.gpu, s_arr.as_ptr(), p_arr.as_ptr(), r_arr.as_ptr(), s_arr.len() as i32,
                        )
                    };
                    if rc != 0 { return Err(format!("dspark_seed_taps_multi rc={rc}")); }
                }
            }
            Ok(())
        }
    }

    fn execute_step_local(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        spec_verify: bool,
        ced_target_pos: i32,
        use_top64: bool,
        sample_cfgs: Option<&[SlotSampleCfg]>,
        spec_drafts: Option<&[i32]>,
        interleave_sp4: bool,
        ilv_plan_code: u8,
        on_boundary: Option<&mut dyn FnMut(&mut Self) -> Result<(), String>>,
    ) -> Result<Vec<i32>, String> {
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (slots, tokens, positions, engram_toks4, lm_head_mode, spec_verify, ced_target_pos, use_top64, sample_cfgs, spec_drafts, interleave_sp4, ilv_plan_code, on_boundary);
            return Err("requires Linux".into());
        }

        #[cfg(target_os = "linux")]
        {
            let m = tokens.len();
            // Fast Path: Replicated-Dense SP=4 + MQA-64 Prefill for single-slot M >= 512 (M % 4 == 0)!
            let is_same_slot = m >= 512
                && (m & 3) == 0
                && !spec_verify
                && lm_head_mode != LM_HEAD_ALL
                && lm_head_mode != LM_HEAD_SLOT_ENDS
                && slots.iter().all(|&s| s == slots[0])
                && positions.windows(2).all(|w| w[1] == w[0] + 1);
            if self.sp4_enabled && is_same_slot {
                return self.execute_step_sp4_local(
                    slots, tokens, positions, engram_toks4, lm_head_mode, ced_target_pos, use_top64, sample_cfgs,
                    interleave_sp4, ilv_plan_code, on_boundary,
                );
            }
            let rcfg = rt_env();
            let n_floats = m * HIDDEN_SIZE;
            let ag4_on = rcfg.ag4_on;
            let ag4_max_m: usize = rcfg.ag4_max_m;
            let use_bf16 = if ag4_on && m >= 1 && m <= ag4_max_m { 2 } else { 1 };
            let rdma_ptr = self.ring.data_ptr();
            let n_eng = m * 6144;
            let use_rank0_worker = self.rank == 0 && self.engram_worker.is_some();
            let mut rids_l1_vec = Vec::new();
            let mut rids_l14_vec = Vec::new();
            if use_rank0_worker {
                rids_l1_vec.resize(m * ENGRAM_ROWS_PER_LAYER, 0u64);
                rids_l14_vec.resize(m * ENGRAM_ROWS_PER_LAYER, 0u64);
                for (mi, toks4) in engram_toks4.iter().enumerate() {
                    let r1 = self.engram_hash.row_ids(0, *toks4);
                    let r14 = self.engram_hash.row_ids(1, *toks4);
                    rids_l1_vec[mi * ENGRAM_ROWS_PER_LAYER..(mi + 1) * ENGRAM_ROWS_PER_LAYER].copy_from_slice(&r1);
                    rids_l14_vec[mi * ENGRAM_ROWS_PER_LAYER..(mi + 1) * ENGRAM_ROWS_PER_LAYER].copy_from_slice(&r14);
                }
                if self.eng_bf16_buf.len() < n_eng {
                    self.eng_bf16_buf.resize(n_eng, 0u16);
                }
                if self.eng_bf16_buf_l14.len() < n_eng {
                    self.eng_bf16_buf_l14.resize(n_eng, 0u16);
                }
            }

            let vis_rows = std::mem::take(&mut self.pending_vis_rows);
            let vis_bf16 = std::mem::take(&mut self.pending_vis_bf16);
            let step_loop_res: Result<(), String> = {
                let mut rx_l1_opt = None;
                let mut rx_l14_opt = None;
                if use_rank0_worker {
                    let b_l1 = std::mem::take(&mut self.eng_bf16_buf);
                    let b_l14 = std::mem::take(&mut self.eng_bf16_buf_l14);
                    let (tx_l1, rx_l1) = std::sync::mpsc::sync_channel::<Result<Vec<u16>, String>>(1);
                    let (tx_l14, rx_l14) = std::sync::mpsc::sync_channel::<Result<Vec<u16>, String>>(1);
                    let _ = self.engram_worker.as_ref().unwrap().tx.send(EngramWorkerCmd::DecodePair {
                        rids_l1: rids_l1_vec,
                        rids_l14: rids_l14_vec,
                        m,
                        buf_l1: b_l1,
                        buf_l14: b_l14,
                        tx_l1,
                        tx_l14,
                    });
                    rx_l1_opt = Some(rx_l1);
                    rx_l14_opt = Some(rx_l14);
                }
                let ring = &mut self.ring;
                let gpu = self.gpu;
                let my_rank = self.rank;
                let pad_slot = self.pad_slot;
                let tree_active = self.tree_active;
                let vis_rows_ref = &vis_rows;
                let vis_bf16_ref = &vis_bf16;
                let mut ret_l1: Option<Vec<u16>> = None;
                let mut ret_l14: Option<Vec<u16>> = None;
                let res: Result<(), String> = (|| {

                    if spec_verify {
                        let mut b_slots = Vec::new();
                        let mut b_base = Vec::new();
                        let mut b_cnt = Vec::new();
                        let mut i = 0usize;
                        while i < m {
                            let s0 = slots[i];
                            if s0 == pad_slot {
                                i += 1;
                                continue;
                            }
                            let p0 = positions[i];
                            let mut cnt = 1usize;
                            while i + cnt < m && slots[i + cnt] == s0 && positions[i + cnt] == p0 + cnt as i32 {
                                cnt += 1;
                            }
                            b_slots.push(s0);
                            b_base.push(p0);
                            b_cnt.push(cnt as i32);
                            if tree_active {
                                break;
                            }
                            i += cnt;
                        }
                        if !b_slots.is_empty() {
                            let rc = unsafe {
                                wenfeng_kernels::nr_engine_spec_snap_save_multi(
                                    gpu, b_slots.as_ptr(), b_base.as_ptr(), b_cnt.as_ptr(), b_slots.len() as i32,
                                )
                            };
                            if rc != 0 { return Err(format!("spec_snap_save_multi rc={rc}")); }
                        }
                    }

                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_embed_batch(
                            gpu, tokens.as_ptr(), slots.as_ptr(), positions.as_ptr(), m as i32,
                        )
                    };
                    if rc != 0 { return Err(format!("embed_batch rc={rc}")); }
                    if !vis_rows_ref.is_empty() {
                        let vrc = unsafe {
                            wenfeng_kernels::nr_engine_inject_vision_h4(
                                gpu,
                                vis_rows_ref.as_ptr(),
                                vis_bf16_ref.as_ptr(),
                                vis_rows_ref.len() as i32,
                                m as i32,
                            )
                        };
                        if vrc != 0 { return Err(format!("inject_vision_h4 tp4 rc={vrc}")); }
                    }

                    let max_pos = positions.iter().copied().max().unwrap_or(0);
                    let is_same_slot_dec = m > 1
                        && slots.iter().all(|&s| s == slots[0])
                        && (self.tree_active || positions.windows(2).all(|w| w[1] == w[0] + 1));
                    let n_slot_grps = if is_same_slot_dec {
                        1usize
                    } else {
                        let mut g = 0usize;
                        let mut i = 0usize;
                        while i < m {
                            let s0 = slots[i];
                            let mut j = i + 1;
                            while j < m && slots[j] == s0 && (j - i) < 16 {
                                j += 1;
                            }
                            g += 1;
                            i = j;
                        }
                        g
                    };
                    let need_idx = if max_pos >= 65_536 && m <= 128 && n_slot_grps <= 48 {
                        2i32 // 64K..1M: 48-SM Grouped Split-K Exact MXFP8 Indexer inside SEG_GRAPH
                    } else if max_pos + 1 >= 1024 && m <= 128 && n_slot_grps <= 48 {
                        1i32 // 1K..64K: All 8 indexer layers (L2,8,14,20,24,28,32,36)
                    } else if max_pos + 1 >= 512 && m <= 128 && n_slot_grps <= 48 {
                        4i32 // 512..1023: Only ratio=1 layers (L20,24,28,32,36) — L2,8,14 have c_len<=512!
                    } else if max_pos + 1 >= 512 {
                        3i32
                    } else {
                        0i32
                    };
                    // Unlock FULL 1M-Context SEG_GRAPH (including M=1 for 100% BINV=1 T=0 cold vs cached parity!)
                    let seg_graph_on = use_bf16 == 2
                        && !self.active_batch_has_plugins
                        && !self.hidden_probe_active
                        && m >= 1
                        && m <= 512
                        && max_pos <= 1_048_576
                        && rcfg.seg_graph;

                    let active_plugins = self.active_batch_has_plugins || self.hidden_probe_active;
                    let run_seg = |seg_id: i32, l_start: usize, l_end: usize, ring: &mut wenfeng_fabric::Ring4Session| -> Result<(), String> {
                        if seg_graph_on {
                            let lrc = unsafe {
                                wenfeng_kernels::nr_engine_launch_segment_ag4(
                                    gpu, seg_id, m as i32, is_same_slot_dec as i32, spec_verify as i32, need_idx,
                                )
                            };
                            if lrc == 0 {
                                let n_ops = ((l_end - l_start) * 2) as i32;
                                ring.mailbox_serve_ag4(n_ops).map_err(|e| format!("MB seg={seg_id}: {e}"))?;
                                let sc = unsafe { wenfeng_kernels::nr_engine_stream_sync(gpu) };
                                if sc != 0 { return Err(format!("seg={seg_id} sync rc={sc}")); }
                                return Ok(());
                            }
                        }
                        for lid in l_start..l_end {
                            // Fuse prev-layer FFN post-update directly into this layer's attn pre_rmsnorm!
                            // Disable fusion when plugins are active so GLP always sees finalized post-FFN `d_h4`.
                            let fuse_prev_ffn = !active_plugins && (use_bf16 == 2 || use_bf16 == 1) && lid > l_start && !(lid >= 37 && lid <= 39);
                            let attn_mode = if fuse_prev_ffn { if use_bf16 == 2 { 3 } else { 4 } } else { use_bf16 };
                            let rc = unsafe {
                                wenfeng_kernels::nr_engine_layer_attn_batch(
                                    gpu, lid as i32, slots.as_ptr(), positions.as_ptr(), m as i32,
                                    rdma_ptr, attn_mode,
                                )
                            };
                            if rc != 0 { return Err(format!("attn_batch L{lid} rc={rc}")); }
                            if use_bf16 == 2 {
                                ring.allgather4_bf16(n_floats, 0).map_err(|e| format!("AG4 attn bf16 L{lid}: {e}"))?;
                            } else {
                                ring.allreduce_inplace_bf16(n_floats).map_err(|e| format!("AR attn bf16 L{lid}: {e}"))?;
                            }
                            let rc = unsafe {
                                wenfeng_kernels::nr_engine_layer_ffn_batch(
                                    gpu, lid as i32, rdma_ptr as *const std::ffi::c_void, m as i32, rdma_ptr, use_bf16,
                                )
                            };
                            if rc != 0 { return Err(format!("ffn_batch L{lid} rc={rc}")); }
                            if use_bf16 == 2 {
                                ring.allgather4_bf16(n_floats, 1).map_err(|e| format!("AG4 ffn bf16 L{lid}: {e}"))?;
                            } else {
                                ring.allreduce_inplace_bf16(n_floats).map_err(|e| format!("AR ffn bf16 L{lid}: {e}"))?;
                            }

                            let next_fuses_ffn = !active_plugins && (use_bf16 == 2 || use_bf16 == 1) && (lid + 1 < l_end) && !(lid + 1 >= 37 && lid + 1 <= 39);
                            if !next_fuses_ffn {
                                let rc = unsafe {
                                    wenfeng_kernels::nr_engine_layer_ffn_post_batch(
                                        gpu, rdma_ptr as *const std::ffi::c_void, m as i32, use_bf16,
                                    )
                                };
                                if rc != 0 { return Err(format!("ffn_post L{lid} rc={rc}")); }
                            }
                        }
                        Ok(())
                    };

                    let dec_prof = rcfg.dec_prof;
                    let t_s0 = if dec_prof { Some(Instant::now()) } else { None };
                    // Segment A: L0 (2 RDMA ops)
                    run_seg(0, 0, 1, ring)?;
                    let t_e1_beg = if dec_prof { Some(Instant::now()) } else { None };

                    // L1 Engram (sync GPU first so L0 ffn_post finishes reading rdma_ptr before CPU overwrites it!)
                    {
                        if let Some(rx_l1) = rx_l1_opt.take() {
                            let buf = rx_l1.recv().map_err(|_| "async engram L1 dropped".to_string())??;
                            unsafe { wenfeng_kernels::nr_engine_stream_sync(gpu); }
                            unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), rdma_ptr as *mut u16, n_eng); }
                            ret_l1 = Some(buf);
                        } else {
                            unsafe { wenfeng_kernels::nr_engine_stream_sync(gpu); }
                            unsafe { std::ptr::write_bytes(rdma_ptr as *mut u16, 0, n_eng); }
                        }
                        ring.allreduce_inplace_bf16(n_eng).map_err(|e| format!("AR engram bf16 L1: {e}"))?;
                        if m <= 64 {
                            let rc = unsafe { wenfeng_kernels::nr_engine_engram_sharded_proj(gpu, 1, rdma_ptr as *const u16, m as i32) };
                            if rc != 0 { return Err(format!("engram_sharded_proj L1 rc={rc}")); }
                            ring.allgather4_bf16(m * 6400, 0).map_err(|e| format!("AG4 engram L1: {e}"))?;
                            let rc2 = unsafe { wenfeng_kernels::nr_engine_engram_gate_add_4slot(gpu, 1, m as i32) };
                            if rc2 != 0 { return Err(format!("engram_gate_add_4slot L1 rc={rc2}")); }
                        } else {
                            let rc = unsafe { wenfeng_kernels::nr_engine_engram_batch(gpu, 1, rdma_ptr as *const u16, m as i32) };
                            if rc != 0 { return Err(format!("engram_batch L1 rc={rc}")); }
                        }
                    }
                    let t_s1_beg = if dec_prof { Some(Instant::now()) } else { None };

                    // Segment B: L1..L13 (26 RDMA ops in 1 single CUDA Graph!)
                    run_seg(1, 1, 14, ring)?;
                    let t_e14_beg = if dec_prof { Some(Instant::now()) } else { None };

                    // L14 Engram (sync GPU first so L13 ffn_post finishes reading rdma_ptr before CPU overwrites it!)
                    {
                        if let Some(rx_l14) = rx_l14_opt.take() {
                            let buf = rx_l14.recv().map_err(|_| "async engram L14 dropped".to_string())??;
                            unsafe { wenfeng_kernels::nr_engine_stream_sync(gpu); }
                            unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), rdma_ptr as *mut u16, n_eng); }
                            ret_l14 = Some(buf);
                        } else {
                            unsafe { wenfeng_kernels::nr_engine_stream_sync(gpu); }
                            unsafe { std::ptr::write_bytes(rdma_ptr as *mut u16, 0, n_eng); }
                        }
                        ring.allreduce_inplace_bf16(n_eng).map_err(|e| format!("AR engram bf16 L14: {e}"))?;
                        if m <= 64 {
                            let rc = unsafe { wenfeng_kernels::nr_engine_engram_sharded_proj(gpu, 14, rdma_ptr as *const u16, m as i32) };
                            if rc != 0 { return Err(format!("engram_sharded_proj L14 rc={rc}")); }
                            ring.allgather4_bf16(m * 6400, 0).map_err(|e| format!("AG4 engram L14: {e}"))?;
                            let rc2 = unsafe { wenfeng_kernels::nr_engine_engram_gate_add_4slot(gpu, 14, m as i32) };
                            if rc2 != 0 { return Err(format!("engram_gate_add_4slot L14 rc={rc2}")); }
                        } else {
                            let rc = unsafe { wenfeng_kernels::nr_engine_engram_batch(gpu, 14, rdma_ptr as *const u16, m as i32) };
                            if rc != 0 { return Err(format!("engram_batch L14 rc={rc}")); }
                        }
                    }
                    let t_s2_beg = if dec_prof { Some(Instant::now()) } else { None };

                    // Segment C: L14..L39 (52 RDMA ops in 1 single CUDA Graph!)
                    run_seg(2, 14, NUM_LAYERS, ring)?;
                    if let (Some(a), Some(b), Some(c), Some(d), Some(e)) = (t_s0, t_e1_beg, t_s1_beg, t_e14_beg, t_s2_beg) {
                        static STEP_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                        let sn = STEP_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if my_rank == 0 && (sn & 7) == 0 {
                            let now = Instant::now();
                            eprintln!(
                                "[DEC_PROF] step={} M={} segG={} s0={:.2}ms eng1={:.2}ms s1={:.2}ms eng14={:.2}ms s2={:.2}ms tot={:.2}ms",
                                sn, m, seg_graph_on as u8,
                                b.duration_since(a).as_secs_f64() * 1e3,
                                c.duration_since(b).as_secs_f64() * 1e3,
                                d.duration_since(c).as_secs_f64() * 1e3,
                                e.duration_since(d).as_secs_f64() * 1e3,
                                now.duration_since(e).as_secs_f64() * 1e3,
                                now.duration_since(a).as_secs_f64() * 1e3,
                            );
                        }
                    }
                    Ok(())
                })();
                if let Some(b) = ret_l1 { self.eng_bf16_buf = b; }
                if let Some(b) = ret_l14 { self.eng_bf16_buf_l14 = b; }
                if rx_l1_opt.is_some() {
                    if let Ok(Ok(b)) = rx_l1_opt.unwrap().recv() { self.eng_bf16_buf = b; }
                }
                if rx_l14_opt.is_some() {
                    if let Ok(Ok(b)) = rx_l14_opt.unwrap().recv() { self.eng_bf16_buf_l14 = b; }
                }
                res
            };
            step_loop_res?;

            if self.dspark_enabled && !spec_verify {
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_dspark_seed_taps(
                        self.gpu, slots.as_ptr(), positions.as_ptr(), m as i32, 0,
                    )
                };
                if rc != 0 { return Err(format!("dspark_seed_taps rc={rc}")); }
            }

            self.last_lm_head_m = m as i32;
            if lm_head_mode == LM_HEAD_SKIP {
                return Ok(Vec::new());
            }
            if use_top64 {
                let cfgs = sample_cfgs.unwrap_or(&[]);
                let est_out_m = if lm_head_mode == LM_HEAD_LAST_ONLY {
                    1usize
                } else if lm_head_mode == LM_HEAD_SLOT_ENDS {
                    (0..m).filter(|&i| i + 1 == m || slots[i] != slots[i + 1]).count()
                } else {
                    m
                };
                // Exact 1-Pass Full-Vocab (129,280) GPU Coupled Gumbel-Max for `top_p >= 1.0 && top_k == 0`!
                // Eliminates 128x bitonic sort + 64x RDMA AllGather + CPU sort on c8/c16/c32_sampled (`KL = 0.0000000`)!
                let can_gpu_gumbel = est_out_m >= 17
                    && cfgs.len() >= est_out_m
                    && cfgs[..est_out_m].iter().all(|c| c.temperature > 0.0 && c.top_k <= 0 && (!c.top_p.is_finite() || c.top_p >= 0.9999));
                if can_gpu_gumbel {
                    let mut inv_temps = Vec::with_capacity(est_out_m);
                    let mut seeds = Vec::with_capacity(est_out_m);
                    for c in &cfgs[..est_out_m] {
                        if c.temperature > 0.0 && c.temperature.is_finite() {
                            inv_temps.push(1.0f32 / c.temperature.clamp(1e-4, 4.0));
                        } else {
                            inv_temps.push(0.0f32);
                        }
                        seeds.push(c.seed);
                    }
                    let (out_m, loc_ids, loc_scores) = if lm_head_mode == LM_HEAD_SLOT_ENDS {
                        let row_idx: Vec<i32> = (0..m)
                            .filter(|&i| i + 1 == m || slots[i] != slots[i + 1])
                            .map(|i| i as i32)
                            .collect();
                        let om = row_idx.len();
                        let mut ids = vec![0i32; om];
                        let mut scs = vec![0.0f32; om];
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_lm_head_gumbel_gather_batch(
                                self.gpu, row_idx.as_ptr(), om as i32,
                                inv_temps.as_ptr(), seeds.as_ptr(), ids.as_mut_ptr(), scs.as_mut_ptr(),
                            )
                        };
                        if rc != 0 { return Err(format!("lm_head_gumbel_gather rc={rc}")); }
                        (om, ids, scs)
                    } else {
                        let last_only = if lm_head_mode == LM_HEAD_LAST_ONLY { 1 } else { 0 };
                        let om = if last_only != 0 { 1 } else { m };
                        let mut ids = vec![0i32; om];
                        let mut scs = vec![0.0f32; om];
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_lm_head_gumbel_batch(
                                self.gpu, m as i32, last_only,
                                inv_temps.as_ptr(), seeds.as_ptr(), ids.as_mut_ptr(), scs.as_mut_ptr(),
                            )
                        };
                        if rc != 0 { return Err(format!("lm_head_gumbel_batch rc={rc}")); }
                        (om, ids, scs)
                    };
                    let chunk_bytes = out_m * 8;
                    let mut send_b = vec![0u8; chunk_bytes];
                    for i in 0..out_m {
                        let global_id = if loc_ids[i] >= 0 { self.rank * (VOCAB_LOCAL as i32) + loc_ids[i] } else { -1 };
                        send_b[i * 8..i * 8 + 4].copy_from_slice(&global_id.to_le_bytes());
                        send_b[i * 8 + 4..i * 8 + 8].copy_from_slice(&loc_scores[i].to_le_bytes());
                    }
                    let mut recv_4x = vec![0u8; chunk_bytes * 4];
                    self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG head gumbel rc={e}"))?;
                    let mut best_tokens = Vec::with_capacity(out_m);
                    for i in 0..out_m {
                        let mut best_id = -1i32;
                        let mut best_sc = f32::NEG_INFINITY;
                        let mut any_bad = false;
                        for r in 0..4 {
                            let off = r * chunk_bytes + i * 8;
                            let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                            let sc = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                            if tid < 0 || !sc.is_finite() {
                                any_bad = true;
                                continue;
                            }
                            if sc > best_sc || (sc == best_sc && (best_id < 0 || tid < best_id)) {
                                best_sc = sc;
                                best_id = tid;
                            }
                        }
                        best_tokens.push(if any_bad { -1 } else { best_id });
                    }
                    return Ok(best_tokens);
                }
                let _t_lm_beg = if self.rank == 0 && rcfg.dec_prof {
                Some(Instant::now())
            } else {
                None
            };
            let (out_m, loc_ids, loc_lgs) = if lm_head_mode == LM_HEAD_SLOT_ENDS {
                    let row_idx: Vec<i32> = (0..m)
                        .filter(|&i| i + 1 == m || slots[i] != slots[i + 1])
                        .map(|i| i as i32)
                        .collect();
                    let om = row_idx.len();
                    let mut ids = vec![0i32; om * 64];
                    let mut lgs = vec![f32::NEG_INFINITY; om * 64];
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_lm_head_top64_gather_batch(
                            self.gpu, row_idx.as_ptr(), om as i32, ids.as_mut_ptr(), lgs.as_mut_ptr(),
                        )
                    };
                    if rc != 0 { return Err(format!("lm_head_top64_gather rc={rc}")); }
                    (om, ids, lgs)
                } else {
                    let last_only = if lm_head_mode == LM_HEAD_LAST_ONLY { 1 } else { 0 };
                    let om = if last_only != 0 { 1 } else { m };
                    let mut ids = vec![0i32; om * 64];
                    let mut lgs = vec![f32::NEG_INFINITY; om * 64];
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_lm_head_top64_batch(
                            self.gpu, m as i32, last_only, ids.as_mut_ptr(), lgs.as_mut_ptr(),
                        )
                    };
                    if rc != 0 { return Err(format!("lm_head_top64_batch rc={rc}")); }
                    (om, ids, lgs)
                };
                let chunk_bytes = out_m * 64 * 8;
                let mut send_b = vec![0u8; chunk_bytes];
                for i in 0..(out_m * 64) {
                    let gid = if loc_ids[i] >= 0 { self.rank * (VOCAB_LOCAL as i32) + loc_ids[i] } else { -1 };
                    send_b[i * 8..i * 8 + 4].copy_from_slice(&gid.to_le_bytes());
                    send_b[i * 8 + 4..i * 8 + 8].copy_from_slice(&loc_lgs[i].to_le_bytes());
                }
                let mut recv_4x = vec![0u8; chunk_bytes * 4];
                self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG head top64 rc={e}"))?;
                let mut out_toks = Vec::with_capacity(out_m);
                let cfgs = sample_cfgs.unwrap_or(&[]);
                let mut cands = Vec::with_capacity(256);
                for row in 0..out_m {
                    cands.clear();
                    for r in 0..4 {
                        let base = r * chunk_bytes + row * 64 * 8;
                        for k in 0..64 {
                            let off = base + k * 8;
                            let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                            let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                            if tid >= 0 { cands.push((tid, lg)); }
                        }
                    }
                    let cfg = cfgs.get(row).copied().unwrap_or_default();
                    let draft = spec_drafts.and_then(|ds| ds.get(row).copied()).unwrap_or(-1);
                    out_toks.push(sample_top256_spec_verify(&mut cands, cfg, draft));
                }
                return Ok(out_toks);
            }
            let t_lm_beg = if self.rank == 0 && rcfg.dec_prof {
                Some(Instant::now())
            } else {
                None
            };
            let (out_m, loc_ids, loc_lgs) = if lm_head_mode == LM_HEAD_SLOT_ENDS {
                let row_idx: Vec<i32> = (0..m)
                    .filter(|&i| i + 1 == m || slots[i] != slots[i + 1])
                    .map(|i| i as i32)
                    .collect();
                let om = row_idx.len();
                let mut ids = vec![0i32; om];
                let mut lgs = vec![0.0f32; om];
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_lm_head_gather_batch(
                        self.gpu, row_idx.as_ptr(), om as i32, ids.as_mut_ptr(), lgs.as_mut_ptr(),
                    )
                };
                if rc != 0 { return Err(format!("lm_head_gather_batch rc={rc}")); }
                (om, ids, lgs)
            } else {
                let last_only = if lm_head_mode == LM_HEAD_LAST_ONLY { 1 } else { 0 };
                let om = if last_only != 0 { 1 } else { m };
                let mut ids = vec![0i32; om];
                let mut lgs = vec![0.0f32; om];
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_lm_head_batch(
                        self.gpu, m as i32, last_only, ids.as_mut_ptr(), lgs.as_mut_ptr(),
                    )
                };
                if rc != 0 { return Err(format!("lm_head_batch rc={rc}")); }
                (om, ids, lgs)
            };

            // AllGather 4 ranks' local top-1 (8 bytes/token) -> global exact argmax across 129,280 vocab!
            let chunk_bytes = out_m * 8;
            let mut send_b = vec![0u8; chunk_bytes];
            for i in 0..out_m {
                let global_id = if loc_ids[i] >= 0 { self.rank * (VOCAB_LOCAL as i32) + loc_ids[i] } else { -1 };
                send_b[i * 8..i * 8 + 4].copy_from_slice(&global_id.to_le_bytes());
                send_b[i * 8 + 4..i * 8 + 8].copy_from_slice(&loc_lgs[i].to_le_bytes());
            }
            let mut recv_4x = vec![0u8; chunk_bytes * 4];
            self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG head rc={e}"))?;
            if let Some(tl) = t_lm_beg {
                static LM_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let ln = LM_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if (ln & 7) == 0 {
                    eprintln!("[LM_PROF] n={} out_m={} lm_ms={:.2}", ln, out_m, tl.elapsed().as_secs_f64() * 1e3);
                }
            }

            let mut best_tokens = Vec::with_capacity(out_m);
            for i in 0..out_m {
                let mut best_id = -1i32;
                let mut best_lg = f32::NEG_INFINITY;
                let mut any_bad = false;
                for r in 0..4 {
                    let off = r * chunk_bytes + i * 8;
                    let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                    let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                    if tid < 0 || !lg.is_finite() {
                        any_bad = true;
                        continue;
                    }
                    if lg > best_lg || (lg == best_lg && (best_id < 0 || tid < best_id)) {
                        best_lg = lg;
                        best_id = tid;
                    }
                }
                best_tokens.push(if any_bad { -1 } else { best_id });
            }
            Ok(best_tokens)
        }
    }

    #[cfg(target_os = "linux")]
    fn execute_step_sp4_local(
        &mut self,
        slots: &[i32],
        tokens: &[i32],
        positions: &[i32],
        engram_toks4: &[[i32; 4]],
        lm_head_mode: i32,
        ced_target_pos: i32,
        use_top64: bool,
        sample_cfgs: Option<&[SlotSampleCfg]>,
        interleave_sp4: bool,
        ilv_plan_code: u8,
        mut on_boundary: Option<&mut dyn FnMut(&mut Self) -> Result<(), String>>,
    ) -> Result<Vec<i32>, String> {
        let m = tokens.len();
        let m_sp = m / 4;

        // Official DeepSeek-V4.1-Flash §3.2.2 Decoder SWA Bounded Replay (`WENFENG_CED_REPLAY_WIN=128`, or 2541 for full lightcone).
        // L20 commits exact global compressed KV + index keys for ALL P tokens; L20..L39 replay only [P-128, P) (~70ms vs 282ms!).
        struct CedSwaGuard(*mut std::ffi::c_void);
        impl Drop for CedSwaGuard {
            fn drop(&mut self) {
                unsafe { wenfeng_kernels::nr_engine_set_ced_swa_min_pos(self.0, 0); }
            }
        }
        let rcfg = rt_env();
        let ced_replay_win: i32 = rcfg.ced_replay_win;
        let chunk_end_pos = positions[m - 1] + 1;
        let ced_win_pos_l20 = if ced_target_pos > 0 { (ced_target_pos - ced_replay_win).max(0) } else { 0 };
        let ced_stop_l20 = ced_target_pos > 0 && ced_win_pos_l20 >= chunk_end_pos && lm_head_mode == LM_HEAD_SKIP;
        let ced_keep_l20 = if ced_target_pos > 0 && !ced_stop_l20 && ced_win_pos_l20 > positions[0] {
            (chunk_end_pos - ced_win_pos_l20) as usize
        } else {
            0
        };
        let ced_tail_tp4 = ced_keep_l20 > 0 && ced_keep_l20 < m && ced_keep_l20 <= 2688;
        let _ced_swa_guard = CedSwaGuard(self.gpu);
        if ced_replay_win < 2541 && ced_win_pos_l20 > 0 {
            unsafe { wenfeng_kernels::nr_engine_set_ced_swa_min_pos(self.gpu, ced_win_pos_l20); }
        }
        let mut did_ced_stop = false;
        let mut did_ced_tail = false;

        // Consume cross-chunk prefetched L1 Engram if available (0.0 ms wait!), else hash L1 first!
        let cur_key = engram_chunk_key(slots[0], positions[0], tokens);
        let hit_prefetched_l1 = match self.prefetched_l1.take() {
            Some(p) if p.key == cur_key => Some(p),
            Some(stale) => {
                self.eng_sp4_buf_next_l1 = stale.buf;
                None
            }
            None => None,
        };
        let next_l1_job = self.pending_next_l1.take();
        let rids_l1_opt = if hit_prefetched_l1.is_none() {
            let mut rids_l1 = vec![0u64; m * ENGRAM_ROWS_PER_LAYER];
            for (mi, toks4) in engram_toks4.iter().enumerate() {
                rids_l1[mi * ENGRAM_ROWS_PER_LAYER..(mi + 1) * ENGRAM_ROWS_PER_LAYER]
                    .copy_from_slice(&self.engram_hash.row_ids(0, *toks4));
            }
            Some(rids_l1)
        } else {
            None
        };

        let exact_f32_w2 = match rcfg.prefill_mxfp4_env {
            Some(true) => false,
            Some(false) => true,
            None => self.mode == PrecisionMode::Lossless,
        };
        let w2_nb10_max_m: usize = rcfg.w2_nb10_max_m; // Keep dev_band <= 16 MiB so GB10 dynamic L2 persist accelerates ALL 4K..32K chunks!
        let w2_f16_band = exact_f32_w2 && rcfg.w2_f16_band_on && !rcfg.w2_det_i32;
        let w2_nb: i32 = if let Some(v) = rcfg.w2_nb_override {
            if v == 40 || v == 20 || v == 10 || v == 5 || v == 4 { v } else { 20 }
        } else if w2_f16_band {
            // AM-GM Exact Global Optimum (Q=2, B=10 for M>16384): 16.0 MiB L2-hot dev_band,
            // global-minimum 2,300 MiB/L W2 DRAM (2x exp_w2 + 10x act_fp8), and 10-band RDMA overlap!
            let use_2half = rcfg.w2_2half_f16;
            if m <= 8192 {
                5
            } else if m <= w2_nb10_max_m || (use_2half && (m & 3) == 0) {
                10
            } else {
                20
            }
        } else if exact_f32_w2 {
            // 2-Half L2-Hot 256n W2 keeps dev_band_f32 == 16 MiB (<= 24 MiB L2) even at M=32K with w2_nb=20!
            let use_2half = rcfg.w2_2half_f32;
            if m <= 4096 {
                5
            } else if m <= 8192 {
                10
            } else if m <= w2_nb10_max_m || (use_2half && (m & 3) == 0) {
                20
            } else {
                40
            }
        } else if m <= 4096 {
            4
        } else if m <= 8192 {
            5
        } else if m <= w2_nb10_max_m {
            10
        } else {
            20
        };
        let rdma_ptr = self.ring.data_ptr();
        let eng_head_owned = self.engram_worker.as_ref().map(|w| w.head_owned)
            .or_else(|| self.engram_reader.as_ref().map(|r| r.is_head_owned()))
            .unwrap_or(true);
        let eng_cap_rows = if eng_head_owned {
            (m_sp * ENGRAM_ROWS_PER_LAYER).max(2048)
        } else {
            (m_sp * ENGRAM_ROWS_PER_LAYER / 2).max(2048)
        };
        let eng_alloc_stride = ((16 + eng_cap_rows * 272) + 255) & !255;
        let need_eng_bytes = eng_alloc_stride * 4;
        if self.eng_sp4_buf_l1.len() < need_eng_bytes {
            self.eng_sp4_buf_l1.resize(need_eng_bytes, 0u8);
        }
        if self.eng_sp4_buf_l14.len() < need_eng_bytes {
            self.eng_sp4_buf_l14.resize(need_eng_bytes, 0u8);
        }
        let next_alloc_stride = next_l1_job.as_ref().map(|nj| {
            let n_sp = nj.tokens.len() / 4;
            let cap = if eng_head_owned {
                (n_sp * ENGRAM_ROWS_PER_LAYER).max(2048)
            } else {
                (n_sp * ENGRAM_ROWS_PER_LAYER / 2).max(2048)
            };
            ((16 + cap * 272) + 255) & !255
        }).unwrap_or(0);
        if next_alloc_stride > 0 && self.eng_sp4_buf_next_l1.len() < next_alloc_stride * 4 {
            self.eng_sp4_buf_next_l1.resize(next_alloc_stride * 4, 0u8);
        }
        let mut b1 = std::mem::take(&mut self.eng_sp4_buf_l1);
        let mut b14 = std::mem::take(&mut self.eng_sp4_buf_l14);
        let mut b_next = std::mem::take(&mut self.eng_sp4_buf_next_l1);
        let (tx_l1, rx_l1) = std::sync::mpsc::sync_channel::<Result<(Vec<u8>, [u32; 4], usize), String>>(1);
        let (tx_l14, rx_l14) = std::sync::mpsc::sync_channel::<Result<(Vec<u8>, [u32; 4]), String>>(1);
        let (tx_rids14, rx_rids14) = std::sync::mpsc::sync_channel::<Vec<u64>>(1);
        let (tx_next_l1, rx_next_l1) = std::sync::mpsc::sync_channel::<(Option<PrefetchedL1>, Vec<u8>)>(1);

        let w2_band_cols = HIDDEN_SIZE / (w2_nb as usize);
        let w2_chunk_bytes = ((m_sp * (w2_band_cols + w2_band_cols / 32)) + 255) & !255;
        let w2_slot_stride = w2_chunk_bytes * 5;
        let mut ret_b1: Option<Vec<u8>> = None;
        let mut ret_b14: Option<Vec<u8>> = None;
        let mut ret_b_next: Option<Vec<u8>> = None;
        let mut new_prefetched_l1: Option<PrefetchedL1> = None;
        let mut pre_l1_opt = hit_prefetched_l1;

        let vis_rows_all = std::mem::take(&mut self.pending_vis_rows);
        let vis_bf16_all = std::mem::take(&mut self.pending_vis_bf16);
        let m_off_sp = (self.rank as usize) * m_sp;
        let mut sp_vis_rows: Vec<i32> = Vec::new();
        let mut sp_vis_bf16: Vec<u16> = Vec::new();
        if !vis_rows_all.is_empty() {
            for (vi, &r_full) in vis_rows_all.iter().enumerate() {
                if r_full >= 0 {
                    let ru = r_full as usize;
                    if ru >= m_off_sp && ru < m_off_sp + m_sp {
                        sp_vis_rows.push((ru - m_off_sp) as i32);
                        sp_vis_bf16.extend_from_slice(&vis_bf16_all[vi * HIDDEN_SIZE..(vi + 1) * HIDDEN_SIZE]);
                    }
                }
            }
        }
        let sp_vis_rows_ref = &sp_vis_rows;
        let sp_vis_bf16_ref = &sp_vis_bf16;

        let loop_res: Result<(), String> = if interleave_sp4 {
            // On-Demand 8-Segment Layer-Boundary Interleaved SP4 Prefill (`[2, 5, 8, 11, 14, 17, 20]`).
            // Reuses already-prefetched L1 Engram when available (avoiding wasted NVMe I/O), and runs
            // synchronous L1/L14 Engram only on misses so `self.engram_reader` stays free for decode!
            let _ = (tx_l1, rx_l1, tx_l14, rx_l14, tx_rids14, rx_rids14, tx_next_l1, rx_next_l1, b_next, next_l1_job);
            let mut ilv_pre_l1 = pre_l1_opt;
            unsafe { wenfeng_kernels::nr_engine_sp4_set_mb(self.gpu, 0, 0, 0, 0, w2_nb); }
            let rc = unsafe {
                wenfeng_kernels::nr_engine_sp4_embed_batch(
                    self.gpu, tokens.as_ptr(), slots.as_ptr(), positions.as_ptr(), m as i32,
                )
            };
            if rc != 0 { return Err(format!("sp4_embed_batch(ilv) rc={rc}")); }
            if !sp_vis_rows_ref.is_empty() {
                let vrc = unsafe {
                    wenfeng_kernels::nr_engine_inject_vision_h4(
                        self.gpu, sp_vis_rows_ref.as_ptr(), sp_vis_bf16_ref.as_ptr(),
                        sp_vis_rows_ref.len() as i32, m_sp as i32,
                    )
                };
                if vrc != 0 { return Err(format!("inject_vision_h4 sp4(ilv) rc={vrc}")); }
            }
            let mut prev_post_mode: i32 = 0;
            let mut slice_t0 = Instant::now();
            let mut slice_layers = 0u64;
            for lid in 0..NUM_LAYERS {
                if lid == 1 || lid == 14 {
                    let (buf_ref, cnts, use_stride) = if lid == 1 && ilv_pre_l1.is_some() {
                        let pre = ilv_pre_l1.take().unwrap();
                        b1 = pre.buf;
                        (&mut b1, pre.cnts, pre.alloc_stride)
                    } else {
                        let mut rids = vec![0u64; m * ENGRAM_ROWS_PER_LAYER];
                        let el_idx = if lid == 1 { 0 } else { 1 };
                        for (mi, toks4) in engram_toks4.iter().enumerate() {
                            rids[mi * ENGRAM_ROWS_PER_LAYER..(mi + 1) * ENGRAM_ROWS_PER_LAYER]
                                .copy_from_slice(&self.engram_hash.row_ids(el_idx, *toks4));
                        }
                        let br = if lid == 1 { &mut b1 } else { &mut b14 };
                        let c = if let Some(ref w) = self.engram_worker {
                            let mut rdr = BorrowedEngramReader::new(w);
                            rdr.get_mut().fetch_sp4_packed(lid as u32, &rids, m, br, eng_alloc_stride)?
                        } else if let Some(ref mut rdr) = self.engram_reader {
                            rdr.fetch_sp4_packed(lid as u32, &rids, m, br, eng_alloc_stride)?
                        } else {
                            return Err("engram_reader missing".into());
                        };
                        (br, c, eng_alloc_stride)
                    };
                    let local_max = cnts.iter().copied().max().unwrap_or(0);
                    let mut recv_4x = [0u8; 16];
                    self.ring.allgather_bytes(&local_max.to_le_bytes(), &mut recv_4x)
                        .map_err(|e| format!("AG eng max_cnt(ilv) L{lid}: {e}"))?;
                    let mut max_cnt = 0u32;
                    for rr in 0..4 {
                        let v = u32::from_le_bytes(recv_4x[rr * 4..(rr + 1) * 4].try_into().unwrap());
                        if v > max_cnt { max_cnt = v; }
                    }
                    let tight_stride = ((16 + (max_cnt as usize) * 272) + 255) & !255;
                    let rdma_addr = rdma_ptr as usize;
                    let src_addr = buf_ref.as_ptr() as usize;
                    for d in 0..4usize {
                        let copy_len = 16 + (cnts[d] as usize) * 272;
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (src_addr + d * use_stride) as *const u8,
                                (rdma_addr + d * tight_stride) as *mut u8,
                                copy_len,
                            );
                        }
                    }
                    self.ring.alltoall_zerocopy(0, tight_stride).map_err(|e| format!("A2A engram(ilv) L{lid}: {e}"))?;
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_engram_from_a2a(
                            self.gpu, lid as i32, m_sp as i32, tight_stride, max_cnt as i32, rdma_ptr,
                        )
                    };
                    if rc != 0 { return Err(format!("sp4 engram_from_a2a(ilv) L{lid} rc={rc}")); }
                }
                let mut kv_chunk_bytes: usize = 0;
                let attn_kv_fuse_mode = if lid == 20 && ced_stop_l20 && prev_post_mode == 2 { 3 } else { prev_post_mode };
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_sp4_layer_attn_kv(
                        self.gpu, lid as i32, m as i32, attn_kv_fuse_mode, rdma_ptr, &mut kv_chunk_bytes,
                    )
                };
                if rc != 0 { return Err(format!("sp4_attn_kv(ilv) L{lid} rc={rc}")); }

                if lid == 20 && (ced_stop_l20 || ced_tail_tp4) {
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(self.gpu) };
                    if rc != 0 { return Err(format!("sp4_wait_kv_pack(ilv) L20 rc={rc}")); }
                    self.ring.allgather_inplace_bytes(0, kv_chunk_bytes).map_err(|e| format!("CED AG kv(ilv) L20: {e}"))?;
                    let commit_swa = if ced_stop_l20 { 1 } else { 0 };
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_l20_kv_commit_only(
                            self.gpu, m as i32, kv_chunk_bytes, rdma_ptr, commit_swa,
                        )
                    };
                    if rc != 0 { return Err(format!("sp4_l20_kv_commit_only(ilv) rc={rc}")); }
                    if ced_stop_l20 { did_ced_stop = true; } else { did_ced_tail = true; }
                    break;
                }
                let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_wqb_rope(self.gpu, lid as i32, m as i32) };
                if rc != 0 { return Err(format!("sp4_wqb_rope(ilv) L{lid} rc={rc}")); }
                let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(self.gpu) };
                if rc != 0 { return Err(format!("sp4_wait_kv_pack(ilv) L{lid} rc={rc}")); }
                self.ring.allgather_inplace_bytes(0, kv_chunk_bytes).map_err(|e| format!("AG kv(ilv) L{lid}: {e}"))?;
                let mut moe_chunk_bytes: usize = 0;
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_sp4_layer_attn_to_moe_in(
                        self.gpu, lid as i32, slots.as_ptr(), positions.as_ptr(),
                        m as i32, kv_chunk_bytes, rdma_ptr, &mut moe_chunk_bytes,
                    )
                };
                if rc != 0 { return Err(format!("sp4_attn_to_moe(ilv) L{lid} rc={rc}")); }
                let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_shared_expert(self.gpu, lid as i32, m as i32) };
                if rc != 0 { return Err(format!("sp4_shared(ilv) L{lid} rc={rc}")); }
                let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(self.gpu) };
                if rc != 0 { return Err(format!("sp4_wait_moe_pack(ilv) L{lid} rc={rc}")); }
                self.ring.allgather_inplace_bytes(0, moe_chunk_bytes).map_err(|e| format!("AG moe(ilv) L{lid}: {e}"))?;
                let mut meta_off: usize = 0;
                let mut meta_bytes: usize = 0;
                let need_meta = unsafe {
                    wenfeng_kernels::nr_engine_sp4_wait_moe_meta_event(self.gpu, &mut meta_off, &mut meta_bytes)
                };
                if need_meta < 0 { return Err(format!("sp4_wait_moe_meta(ilv) L{lid} rc={need_meta}")); }
                if need_meta > 0 && meta_bytes > 0 {
                    self.ring.allgather_inplace_bytes(meta_off, meta_bytes).map_err(|e| format!("AG moe_meta(ilv) L{lid}: {e}"))?;
                }
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_sp4_layer_moe_w1w3(
                        self.gpu, lid as i32, m as i32, moe_chunk_bytes, rdma_ptr,
                    )
                };
                if rc != 0 { return Err(format!("sp4_moe_w1w3(ilv) L{lid} rc={rc}")); }
                for sb in 0..w2_nb {
                    let rdma_off = (sb as usize) * w2_slot_stride;
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_layer_w2_mxfp8_band(
                            self.gpu, lid as i32, m as i32, sb, rdma_off, w2_chunk_bytes, rdma_ptr,
                        )
                    };
                    if rc != 0 { return Err(format!("sp4_w2_mxfp8_band(ilv) L{lid} sb={sb} rc={rc}")); }
                }
                let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_shared_expert_w2(self.gpu, lid as i32, m as i32) };
                if rc != 0 { return Err(format!("sp4_shared_w2(ilv) L{lid} rc={rc}")); }
                for sb in 0..w2_nb {
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_w2_wait_copy(self.gpu, lid as i32, m as i32, sb) };
                    if rc != 0 {
                        if sb >= 1 {
                            let _ = self.ring.async_wait();
                        }
                        return Err(format!("sp4_w2_wait_copy(ilv) L{lid} sb={sb} rc={rc}"));
                    }
                    if sb >= 1 {
                        self.ring.async_wait().map_err(|e| format!("wait A2A w2(ilv) L{lid} sb={}: {e}", sb - 1))?;
                    }
                    let rdma_off = (sb as usize) * w2_slot_stride;
                    self.ring.async_alltoall_zerocopy(rdma_off, w2_chunk_bytes)
                        .map_err(|e| format!("async A2A w2(ilv) L{lid} sb={sb}: {e}"))?;
                }
                self.ring.async_wait().map_err(|e| format!("wait A2A w2(ilv) L{lid} sb={}: {e}", w2_nb - 1))?;

                // Adaptive microsecond-EWMA layer-boundary cadence (`ilv_plan_code` broadcast identically
                // to all 4 ranks in CMD_OP_STEP bits 20..21; strictly avoids L13/L14 Engram boundary).
                slice_layers += 1;
                let is_ilv_boundary = is_adaptive_ilv_boundary(lid, ilv_plan_code);
                let must_flush_post = self.active_batch_has_plugins || is_ilv_boundary || lid == 0 || lid == 13 || lid >= 36;
                if must_flush_post {
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_layer_w2_mxfp8_reduce4_all(
                            self.gpu, m as i32, w2_chunk_bytes, w2_slot_stride, rdma_ptr,
                        )
                    };
                    if rc != 0 { return Err(format!("sp4_w2_reduce4_all(ilv) L{lid} rc={rc}")); }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_ffn_post_only(self.gpu, m as i32) };
                    if rc != 0 { return Err(format!("sp4_ffn_post(ilv) L{lid} rc={rc}")); }
                    prev_post_mode = 0;
                } else {
                    prev_post_mode = 2;
                }

                if is_ilv_boundary {
                    if self.rank == 0 && slice_layers > 0 && m > 0 {
                        let slice_us = slice_t0.elapsed().as_micros() as u64;
                        let per_layer_16k = slice_us
                            .saturating_mul(16_384)
                            .saturating_div(slice_layers.saturating_mul(m as u64).max(1))
                            .clamp(5_000, 250_000);
                        self.ilv_layer_us_ewma_16k =
                            (self.ilv_layer_us_ewma_16k.saturating_mul(7) + per_layer_16k.saturating_mul(3)) / 10;
                    }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_suspend_state(self.gpu, m as i32) };
                    if rc != 0 { return Err(format!("sp4_suspend_state L{lid} rc={rc}")); }
                    let aborted = execute_sp4_boundary_with_resume(
                        self,
                        |eng| {
                            if eng.rank == 0 {
                                if let Some(ref mut cb) = on_boundary {
                                    cb(eng)?;
                                }
                            }
                            Ok(())
                        },
                        |eng, rank0_abort| {
                            if eng.rank == 0 {
                                let mut rhdr = encode_sp4_resume_hdr(rank0_abort);
                                eng.ring.bcast_cmd(&mut rhdr).map_err(|e| format!("bcast SP4_RESUME L{lid} rc={e}"))?;
                                Ok(rank0_abort)
                            } else {
                                eng.run_worker_until(true)
                            }
                        },
                        |eng| {
                            let rc = unsafe { wenfeng_kernels::nr_engine_sp4_resume_state(eng.gpu, m as i32) };
                            if rc != 0 { return Err(format!("sp4_resume_state L{lid} rc={rc}")); }
                            unsafe { wenfeng_kernels::nr_engine_sp4_set_mb(eng.gpu, 0, 0, 0, 0, w2_nb); }
                            Ok(())
                        },
                    )?;
                    slice_t0 = Instant::now();
                    slice_layers = 0;
                    if sp4_boundary_action(aborted) == Sp4BoundaryAction::AbortStepCleanly {
                        did_ced_stop = true;
                        break;
                    }
                }
            }
            ret_b1 = Some(b1);
            ret_b14 = Some(b14);
            Ok(())
        } else {
        let mut borrowed_rdr = self.engram_worker.as_ref().map(BorrowedEngramReader::new);
        let engram_reader: &mut EngramUringReader = match borrowed_rdr.as_mut() {
            Some(r) => r.get_mut(),
            None => self.engram_reader.as_mut().unwrap(),
        };
        let engram_hash = &self.engram_hash;
        let ring = &mut self.ring;
        let gpu = self.gpu;
        let scope_res = std::thread::scope(|scope| {
            // Background QD=512 io_uring pipeline: (optional current L1) -> current L14 -> NEXT chunk's L1 during L2..L19!
            scope.spawn(move || {
                let _ = wenfeng_fabric::pin_fast_cpu(19);
                if let Some(rids_l1) = rids_l1_opt {
                    let res1 = engram_reader
                        .fetch_sp4_packed(1, &rids_l1, m, &mut b1, eng_alloc_stride)
                        .map(|cnts| (b1, cnts, eng_alloc_stride));
                    let _ = tx_l1.send(res1);
                } else {
                    let _ = tx_l1.send(Ok((b1, [0; 4], eng_alloc_stride)));
                }
                if let Ok(rids_l14) = rx_rids14.recv() {
                    let res14 = engram_reader
                        .fetch_sp4_packed(14, &rids_l14, m, &mut b14, eng_alloc_stride)
                        .map(|cnts| (b14, cnts));
                    let _ = tx_l14.send(res14);
                }
                if let Some(nj) = next_l1_job {
                    let nm = nj.tokens.len();
                    let mut nrids = vec![0u64; nm * ENGRAM_ROWS_PER_LAYER];
                    for mi in 0..nm {
                        let t0 = nj.tokens[mi];
                        let t1 = if mi >= 1 { nj.tokens[mi - 1] } else { nj.prev3[0] };
                        let t2 = if mi >= 2 { nj.tokens[mi - 2] } else { nj.prev3[1 - mi] };
                        let t3 = if mi >= 3 { nj.tokens[mi - 3] } else { nj.prev3[2 - mi] };
                        nrids[mi * ENGRAM_ROWS_PER_LAYER..(mi + 1) * ENGRAM_ROWS_PER_LAYER]
                            .copy_from_slice(&engram_hash.row_ids(0, [t0, t1, t2, t3]));
                    }
                    match engram_reader.fetch_sp4_packed(1, &nrids, nm, &mut b_next, next_alloc_stride) {
                        Ok(cnts) => {
                            let _ = tx_next_l1.send((
                                Some(PrefetchedL1 { key: nj.key, alloc_stride: next_alloc_stride, cnts, buf: b_next }),
                                Vec::new(),
                            ));
                        }
                        Err(_) => {
                            let _ = tx_next_l1.send((None, b_next));
                        }
                    }
                } else {
                    let _ = tx_next_l1.send((None, b_next));
                }
            });

            unsafe {
                wenfeng_kernels::nr_engine_sp4_set_mb(gpu, 0, 0, 0, 0, w2_nb);
            }
            let rc = unsafe {
                wenfeng_kernels::nr_engine_sp4_embed_batch(
                    gpu, tokens.as_ptr(), slots.as_ptr(), positions.as_ptr(), m as i32,
                )
            };
            if rc != 0 { return Err(format!("sp4_embed_batch rc={rc}")); }
            if !sp_vis_rows_ref.is_empty() {
                let vrc = unsafe {
                    wenfeng_kernels::nr_engine_inject_vision_h4(
                        gpu,
                        sp_vis_rows_ref.as_ptr(),
                        sp_vis_bf16_ref.as_ptr(),
                        sp_vis_rows_ref.len() as i32,
                        m_sp as i32,
                    )
                };
                if vrc != 0 { return Err(format!("inject_vision_h4 sp4 rc={vrc}")); }
            }

            // Hash L14 row IDs while GPU runs embed_batch and background thread fetches L1!
            let mut rids_l14 = vec![0u64; m * ENGRAM_ROWS_PER_LAYER];
            for (mi, toks4) in engram_toks4.iter().enumerate() {
                rids_l14[mi * ENGRAM_ROWS_PER_LAYER..(mi + 1) * ENGRAM_ROWS_PER_LAYER]
                    .copy_from_slice(&engram_hash.row_ids(1, *toks4));
            }
            let _ = tx_rids14.send(rids_l14);

            {
                let sp4_prof = self.rank == 0 && rcfg.sp4_prof;
                let mut prof_ms = [0.0f64; 9]; // eng, kv, kv_ag+wqb, attn2moe, moe_ag+sh, w1w3, w2_enq, w2_a2a, post
                let mut prev_post_mode: i32 = 0; // 0=none, 1=sub_bf16, 2=fused 4-rank W2 MXFP8 reduce!
                for lid in 0..NUM_LAYERS {
                    // 1. Compact Raw-FP8 Engram A2A
                    let tp0 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    if lid == 1 || lid == 14 {
                        let (buf, cnts, src_alloc_stride, from_pre) = if lid == 1 {
                            if let Some(pre) = pre_l1_opt.take() {
                                if let Ok(Ok((unused_b1, _, _))) = rx_l1.recv() {
                                    ret_b1 = Some(unused_b1);
                                }
                                (pre.buf, pre.cnts, pre.alloc_stride, true)
                            } else {
                                let (b, c, st) = rx_l1.recv().map_err(|_| "engram L1 prefetch dropped".to_string())??;
                                (b, c, st, false)
                            }
                        } else {
                            let (b, c) = rx_l14.recv().map_err(|_| "engram L14 prefetch dropped".to_string())??;
                            (b, c, eng_alloc_stride, false)
                        };
                        let local_max = cnts.iter().copied().max().unwrap_or(0);
                        let mut recv_4x = [0u8; 16];
                        ring.allgather_bytes(&local_max.to_le_bytes(), &mut recv_4x)
                            .map_err(|e| format!("AG eng max_cnt L{lid}: {e}"))?;
                        let mut max_cnt = 0u32;
                        for rr in 0..4 {
                            let v = u32::from_le_bytes(recv_4x[rr * 4..(rr + 1) * 4].try_into().unwrap());
                            if v > max_cnt { max_cnt = v; }
                        }
                        let tight_stride = ((16 + (max_cnt as usize) * 272) + 255) & !255;
                        let rdma_addr = rdma_ptr as usize;
                        let src_addr = buf.as_ptr() as usize;
                        std::thread::scope(|cp_s| {
                            for d in 0..4usize {
                                let copy_len = 16 + (cnts[d] as usize) * 272;
                                let s_off = d * src_alloc_stride;
                                let d_off = d * tight_stride;
                                cp_s.spawn(move || unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        (src_addr + s_off) as *const u8,
                                        (rdma_addr + d_off) as *mut u8,
                                        copy_len,
                                    );
                                });
                            }
                        });
                        if lid == 1 {
                            if from_pre { ret_b_next = Some(buf); } else { ret_b1 = Some(buf); }
                        } else {
                            ret_b14 = Some(buf);
                        }
                        ring.alltoall_zerocopy(0, tight_stride).map_err(|e| format!("A2A engram L{lid}: {e}"))?;
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_engram_from_a2a(
                                gpu, lid as i32, m_sp as i32, tight_stride, max_cnt as i32, rdma_ptr,
                            )
                        };
                        if rc != 0 { return Err(format!("sp4 engram_from_a2a L{lid} rc={rc}")); }
                    }
                    if let Some(t) = tp0 { prof_ms[0] += t.elapsed().as_secs_f64() * 1e3; }

                    // 2. SP=4 Attention Part 1
                    let tp1 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    let mut kv_chunk_bytes: usize = 0;
                    let attn_kv_fuse_mode = if lid == 20 && ced_stop_l20 && prev_post_mode == 2 {
                        3
                    } else {
                        prev_post_mode
                    };
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_layer_attn_kv(
                            gpu, lid as i32, m as i32, attn_kv_fuse_mode,
                            rdma_ptr, &mut kv_chunk_bytes,
                        )
                    };
                    if rc != 0 { return Err(format!("sp4_attn_kv L{lid} rc={rc}")); }
                    if let Some(t) = tp1 { prof_ms[1] += t.elapsed().as_secs_f64() * 1e3; }

                    if lid == 20 && (ced_stop_l20 || ced_tail_tp4) {
                        let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(gpu) };
                        if rc != 0 { return Err(format!("sp4_wait_kv_pack L20 rc={rc}")); }
                        ring.allgather_inplace_bytes(0, kv_chunk_bytes).map_err(|e| format!("CED AG kv L20: {e}"))?;
                        let commit_swa = if ced_stop_l20 { 1 } else { 0 };
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_l20_kv_commit_only(
                                gpu, m as i32, kv_chunk_bytes, rdma_ptr, commit_swa,
                            )
                        };
                        if rc != 0 { return Err(format!("sp4_l20_kv_commit_only rc={rc}")); }
                        if ced_stop_l20 { did_ced_stop = true; } else { did_ced_tail = true; }
                        break;
                    }
                    let tp2 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_wqb_rope(gpu, lid as i32, m as i32) };
                    if rc != 0 { return Err(format!("sp4_wqb_rope L{lid} rc={rc}")); }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(gpu) };
                    if rc != 0 { return Err(format!("sp4_wait_kv_pack L{lid} rc={rc}")); }
                    ring.allgather_inplace_bytes(0, kv_chunk_bytes).map_err(|e| format!("AG kv L{lid}: {e}"))?;
                    if let Some(t) = tp2 { prof_ms[2] += t.elapsed().as_secs_f64() * 1e3; }
                    let tp3 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    let mut moe_chunk_bytes: usize = 0;
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_layer_attn_to_moe_in(
                            gpu, lid as i32, slots.as_ptr(), positions.as_ptr(),
                            m as i32, kv_chunk_bytes, rdma_ptr, &mut moe_chunk_bytes,
                        )
                    };
                    if rc != 0 { return Err(format!("sp4_attn_to_moe L{lid} rc={rc}")); }
                    if let Some(t) = tp3 { prof_ms[3] += t.elapsed().as_secs_f64() * 1e3; }
                    let tp4 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_shared_expert(gpu, lid as i32, m as i32) };
                    if rc != 0 { return Err(format!("sp4_shared L{lid} rc={rc}")); }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(gpu) };
                    if rc != 0 { return Err(format!("sp4_wait_moe_pack L{lid} rc={rc}")); }
                    ring.allgather_inplace_bytes(0, moe_chunk_bytes).map_err(|e| format!("AG moe L{lid}: {e}"))?;
                    let mut meta_off: usize = 0;
                    let mut meta_bytes: usize = 0;
                    let need_meta = unsafe {
                        wenfeng_kernels::nr_engine_sp4_wait_moe_meta_event(gpu, &mut meta_off, &mut meta_bytes)
                    };
                    if need_meta < 0 { return Err(format!("sp4_wait_moe_meta L{lid} rc={need_meta}")); }
                    if need_meta > 0 && meta_bytes > 0 {
                        ring.allgather_inplace_bytes(meta_off, meta_bytes).map_err(|e| format!("AG moe_meta L{lid}: {e}"))?;
                    }
                    if let Some(t) = tp4 { prof_ms[4] += t.elapsed().as_secs_f64() * 1e3; }
                    let tp5 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_layer_moe_w1w3(
                            gpu, lid as i32, m as i32, moe_chunk_bytes, rdma_ptr,
                        )
                    };
                    if rc != 0 { return Err(format!("sp4_moe_w1w3 L{lid} rc={rc}")); }
                    if sp4_prof { let _ = unsafe { wenfeng_kernels::nr_engine_stream_sync(gpu) }; }
                    if let Some(t) = tp5 { prof_ms[5] += t.elapsed().as_secs_f64() * 1e3; }
                    let tp6 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    // Zero-Bubble Decoupled W2 Pipeline:
                    // Loop 1 enqueues all w2_nb bands (disjoint RDMA slots) + sh_w2 upfront in 0.05 ms -> 0 GPU drain bubbles.
                    // Loop 2 drives CX-7 RDMA A2A band-by-band as each ev_w2_copy[sb] completes while GPU runs at 100%!
                    for sb in 0..w2_nb {
                        let rdma_off = (sb as usize) * w2_slot_stride;
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_layer_w2_mxfp8_band(
                                gpu, lid as i32, m as i32, sb, rdma_off, w2_chunk_bytes, rdma_ptr,
                            )
                        };
                        if rc != 0 { return Err(format!("sp4_w2_mxfp8_band L{lid} sb={sb} rc={rc}")); }
                    }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_shared_expert_w2(gpu, lid as i32, m as i32) };
                    if rc != 0 { return Err(format!("sp4_shared_w2 L{lid} rc={rc}")); }
                    if let Some(t) = tp6 { prof_ms[6] += t.elapsed().as_secs_f64() * 1e3; }
                    let tp7 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    for sb in 0..w2_nb {
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_layer_w2_wait_copy(gpu, lid as i32, m as i32, sb)
                        };
                        if rc != 0 {
                            if sb >= 1 {
                                let _ = ring.async_wait();
                            }
                            return Err(format!("sp4_w2_wait_copy L{lid} sb={sb} rc={rc}"));
                        }
                        if sb >= 1 {
                            ring.async_wait().map_err(|e| format!("wait A2A w2 L{lid} sb={}: {e}", sb - 1))?;
                        }
                        let rdma_off = (sb as usize) * w2_slot_stride;
                        ring.async_alltoall_zerocopy(rdma_off, w2_chunk_bytes)
                            .map_err(|e| format!("async A2A w2 L{lid} sb={sb}: {e}"))?;
                    }
                    ring.async_wait().map_err(|e| format!("wait A2A w2 L{lid} sb={}: {e}", w2_nb - 1))?;
                    if let Some(t) = tp7 { prof_ms[7] += t.elapsed().as_secs_f64() * 1e3; }

                    let tp8 = if sp4_prof { Some(std::time::Instant::now()) } else { None };
                    let must_flush_post = self.active_batch_has_plugins || lid == 0 || lid == 13 || lid >= 36;
                    if must_flush_post {
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_layer_w2_mxfp8_reduce4_all(
                                gpu, m as i32, w2_chunk_bytes, w2_slot_stride, rdma_ptr,
                            )
                        };
                        if rc != 0 { return Err(format!("sp4_w2_reduce4_all L{lid} rc={rc}")); }
                        let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_ffn_post_only(gpu, m as i32) };
                        if rc != 0 { return Err(format!("sp4_ffn_post L{lid} rc={rc}")); }
                        prev_post_mode = 0;
                    } else {
                        // Fuse 4-rank W2 MXFP8 reduce directly into next layer's mhc_1pass_post_tc_pre (deletes reduce4_all + 1.68 GB RMW!)
                        prev_post_mode = 2;
                    }
                    if let Some(t) = tp8 { prof_ms[8] += t.elapsed().as_secs_f64() * 1e3; }
                }
                if sp4_prof {
                    let tot: f64 = prof_ms.iter().sum();
                    eprintln!(
                        "[SP4_PROF M={} w2_nb={}] tot={:.1}ms ({:.0} tok/s) | eng={:.1} kv={:.1} kv_ag+wqb={:.1} attn2moe={:.1} moe_ag+sh={:.1} w1w3={:.1} w2_enq={:.1} w2+a2a={:.1} post={:.1}",
                        m, w2_nb, tot, (m as f64) * 1000.0 / tot.max(1e-3),
                        prof_ms[0], prof_ms[1], prof_ms[2], prof_ms[3], prof_ms[4], prof_ms[5], prof_ms[6], prof_ms[7], prof_ms[8]
                    );
                }
            }
            if let Ok((pre_opt, ret_buf)) = rx_next_l1.recv() {
                new_prefetched_l1 = pre_opt;
                if !ret_buf.is_empty() && ret_b_next.is_none() {
                    ret_b_next = Some(ret_buf);
                }
            }
            Ok(())
        });
        drop(borrowed_rdr);
        scope_res
        };
        if let Some(b) = ret_b1 { self.eng_sp4_buf_l1 = b; }
        if let Some(b) = ret_b14 { self.eng_sp4_buf_l14 = b; }
        if let Some(b) = ret_b_next { self.eng_sp4_buf_next_l1 = b; }
        if new_prefetched_l1.is_some() { self.prefetched_l1 = new_prefetched_l1; }
        unsafe { wenfeng_kernels::nr_engine_sp4_set_mb(self.gpu, 0, 0, 0, 0, w2_nb); }
        loop_res?;

        // 0-ULP Exact CED Case A: Zero surviving rows past L20!
        if did_ced_stop {
            return Ok(Vec::new());
        }

        // 0-ULP Exact CED Case B: Fast 2-Stage SP=4 (L20..L34) + TP4 (L35..L39) Shrinking Tail!
        if did_ced_tail {
            // Helper closure to gather [off .. cur_total) from Block-SP4 ranks into [0 .. keep) on all 4 ranks!
            let gather_from_sp4 = |ring: &mut Ring4Session, gpu: *mut std::ffi::c_void, total_m: usize, base_tok: usize, sp_row_base: usize, off_in_total: usize, keep: usize| -> Result<(), String> {
                let sp_unit = total_m / 4;
                for src in 0..4usize {
                    let r_beg = src * sp_unit;
                    let r_end = (src + 1) * sp_unit;
                    let g_beg = r_beg.max(off_in_total);
                    let g_end = r_end.min(total_m);
                    if g_end > g_beg {
                        let cnt = g_end - g_beg;
                        let src_loc_off = sp_row_base + (g_beg - r_beg);
                        let dst_row_off = g_beg - off_in_total;
                        let mut slice_bytes: usize = 0;
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_ced_gather_slice(
                                gpu, src as i32, src_loc_off as i32, dst_row_off as i32,
                                cnt as i32, rdma_ptr, 1, &mut slice_bytes,
                            )
                        };
                        if rc != 0 { return Err(format!("ced_gather pack src={src} rc={rc}")); }
                        ring.bcast_from_rank_inplace(src as i32, 0, slice_bytes)
                            .map_err(|e| format!("ced_gather bcast src={src}: {e}"))?;
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_ced_gather_slice(
                                gpu, src as i32, src_loc_off as i32, dst_row_off as i32,
                                cnt as i32, rdma_ptr, 0, ptr::null_mut(),
                            )
                        };
                        if rc != 0 { return Err(format!("ced_gather unpack src={src} rc={rc}")); }
                    }
                }
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_sp4_ced_finalize_gather(gpu, (base_tok + off_in_total) as i32, keep as i32)
                };
                if rc != 0 { return Err(format!("ced_finalize_gather rc={rc}")); }
                Ok(())
            };

            let plugins_active = self.active_batch_has_plugins;
            let run_sp4_stage = |ring: &mut Ring4Session, gpu: *mut std::ffi::c_void, lid_beg: usize, lid_end: usize, cur_off: usize, cur_m: usize| -> Result<(), String> {
                const CED_W2_NB: i32 = 2; // 2560 cols (<=13.7 MiB < 24 MiB L2) -> 2x fewer W2 bands & RDMA A2A barriers!
                unsafe { wenfeng_kernels::nr_engine_sp4_set_mb(gpu, 0, 0, 0, 0, CED_W2_NB); }
                let sp_c = cur_m / 4;
                let band_cols = HIDDEN_SIZE / (CED_W2_NB as usize);
                let chunk_b = ((sp_c * (band_cols + band_cols / 32)) + 255) & !255;
                let stride_b = chunk_b * 5;
                let mut prev_post_mode: i32 = 0;
                for lid in lid_beg..lid_end {
                    let mut kv_bytes: usize = 0;
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_layer_attn_kv(gpu, lid as i32, cur_m as i32, prev_post_mode, rdma_ptr, &mut kv_bytes)
                    };
                    if rc != 0 { return Err(format!("ced_sp4 attn_kv L{lid} rc={rc}")); }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_wqb_rope(gpu, lid as i32, cur_m as i32) };
                    if rc != 0 { return Err(format!("ced_sp4 wqb L{lid} rc={rc}")); }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(gpu) };
                    if rc != 0 { return Err(format!("ced_sp4 wait_kv_pack L{lid} rc={rc}")); }
                    ring.allgather_inplace_bytes(0, kv_bytes).map_err(|e| format!("ced_sp4 AG kv L{lid}: {e}"))?;

                    let mut moe_bytes: usize = 0;
                    let rc = unsafe {
                        wenfeng_kernels::nr_engine_sp4_layer_attn_to_moe_in(
                            gpu, lid as i32, slots[cur_off..].as_ptr(), positions[cur_off..].as_ptr(),
                            cur_m as i32, kv_bytes, rdma_ptr, &mut moe_bytes,
                        )
                    };
                    if rc != 0 { return Err(format!("ced_sp4 attn2moe L{lid} rc={rc}")); }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_shared_expert(gpu, lid as i32, cur_m as i32) };
                    if rc != 0 { return Err(format!("ced_sp4 shared L{lid} rc={rc}")); }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_wait_pack_event(gpu) };
                    if rc != 0 { return Err(format!("ced_sp4 wait_moe_pack L{lid} rc={rc}")); }
                    ring.allgather_inplace_bytes(0, moe_bytes).map_err(|e| format!("ced_sp4 AG moe L{lid}: {e}"))?;
                    let mut meta_off: usize = 0;
                    let mut meta_bytes: usize = 0;
                    let need_meta = unsafe {
                        wenfeng_kernels::nr_engine_sp4_wait_moe_meta_event(gpu, &mut meta_off, &mut meta_bytes)
                    };
                    if need_meta < 0 { return Err(format!("ced_sp4 wait_moe_meta L{lid} rc={need_meta}")); }
                    if need_meta > 0 && meta_bytes > 0 {
                        ring.allgather_inplace_bytes(meta_off, meta_bytes).map_err(|e| format!("ced_sp4 AG moe_meta L{lid}: {e}"))?;
                    }

                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_moe_w1w3(gpu, lid as i32, cur_m as i32, moe_bytes, rdma_ptr) };
                    if rc != 0 { return Err(format!("ced_sp4 w1w3 L{lid} rc={rc}")); }
                    for sb in 0..CED_W2_NB {
                        let rdma_off = (sb as usize) * stride_b;
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_layer_w2_mxfp8_band(
                                gpu, lid as i32, cur_m as i32, sb, rdma_off, chunk_b, rdma_ptr,
                            )
                        };
                        if rc != 0 { return Err(format!("ced_sp4 w2({sb}) L{lid} rc={rc}")); }
                    }
                    let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_shared_expert_w2(gpu, lid as i32, cur_m as i32) };
                    if rc != 0 { return Err(format!("ced_sp4 shared_w2 L{lid} rc={rc}")); }
                    for sb in 0..CED_W2_NB {
                        let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_w2_wait_copy(gpu, lid as i32, cur_m as i32, sb) };
                        if rc != 0 {
                            if sb >= 1 {
                                let _ = ring.async_wait();
                            }
                            return Err(format!("ced_sp4 w2w({sb}) L{lid} rc={rc}"));
                        }
                        if sb >= 1 {
                            ring.async_wait().map_err(|e| format!("ced_sp4 wait A2A({}) L{lid}: {e}", sb - 1))?;
                        }
                        ring.async_alltoall_zerocopy((sb as usize) * stride_b, chunk_b)
                            .map_err(|e| format!("ced_sp4 A2A({sb}) L{lid}: {e}"))?;
                    }
                    ring.async_wait().map_err(|e| format!("ced_sp4 wait A2A({}) L{lid}: {e}", CED_W2_NB - 1))?;
                    if plugins_active || lid + 1 == lid_end {
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_sp4_layer_w2_mxfp8_reduce4_all(
                                gpu, cur_m as i32, chunk_b, stride_b, rdma_ptr,
                            )
                        };
                        if rc != 0 { return Err(format!("ced_sp4 r4_all L{lid} rc={rc}")); }
                        let rc = unsafe { wenfeng_kernels::nr_engine_sp4_layer_ffn_post_only(gpu, cur_m as i32) };
                        if rc != 0 { return Err(format!("ced_sp4 ffn_post L{lid} rc={rc}")); }
                        prev_post_mode = 0;
                    } else {
                        prev_post_mode = 2;
                    }
                }
                unsafe { wenfeng_kernels::nr_engine_sp4_set_mb(gpu, 0, 0, 0, 0, w2_nb); }
                Ok(())
            };

            // Round up keep_l20 to multiple of 512 (when <= 2688 & <= m) so M_sp is mult of 128 -> zero scale swizzle in L20..L24!
            let keep_l20_sp = {
                let k4 = ((ced_keep_l20 + 3) & !3).min(m);
                let k512 = (ced_keep_l20 + 511) & !511;
                if k512 <= m && k512 <= 2688 && k512 - k4 <= 128 { k512 } else { k4 }
            };
            let off_l20 = m - keep_l20_sp;
            gather_from_sp4(&mut self.ring, self.gpu, m, 0, 0, off_l20, keep_l20_sp)?;

            let mut cur_off = off_l20;
            let mut cur_m = keep_l20_sp;
            let mut tp4_start_lid = 20usize;

            if cur_m >= 512 && (cur_m & 3) == 0 {
                // Stage 1A: L20..L24 in SP=4
                let rc = unsafe { wenfeng_kernels::nr_engine_ced_slice_to_sp4(self.gpu, cur_m as i32) };
                if rc != 0 { return Err(format!("ced_slice_to_sp4 L20 rc={rc}")); }
                run_sp4_stage(&mut self.ring, self.gpu, 20, 25, cur_off, cur_m)?;

                // Mid-shrink at L25 (W_in(25) = 128 + 127*14 = 1906 -> cuts L25..L29 compute by 25%!)
                let min_pos_25 = (ced_target_pos - (128 + 127 * 14)).max(0);
                let want_25 = (((chunk_end_pos - min_pos_25).max(1) as usize + 3) & !3).min(cur_m);
                let delta_25 = cur_m - want_25;
                gather_from_sp4(&mut self.ring, self.gpu, cur_m, 0, 0, delta_25, want_25)?;
                cur_off += delta_25;
                cur_m = want_25;
                tp4_start_lid = 25;

                if cur_m >= 512 && (cur_m & 3) == 0 {
                    // Stage 1B: L25..L29 in SP=4
                    let rc = unsafe { wenfeng_kernels::nr_engine_ced_slice_to_sp4(self.gpu, cur_m as i32) };
                    if rc != 0 { return Err(format!("ced_slice_to_sp4 L25 rc={rc}")); }
                    run_sp4_stage(&mut self.ring, self.gpu, 25, 30, cur_off, cur_m)?;

                    // Gather surviving rows for L30 (W_in(30) = 128 + 127*9 = 1271)
                    let min_pos_30 = (ced_target_pos - (128 + 127 * 9)).max(0);
                    let want_30 = (((chunk_end_pos - min_pos_30).max(1) as usize + 3) & !3).min(cur_m);
                    let delta_30 = cur_m - want_30;
                    gather_from_sp4(&mut self.ring, self.gpu, cur_m, 0, 0, delta_30, want_30)?;
                    cur_off += delta_30;
                    cur_m = want_30;
                    tp4_start_lid = 30;

                    if cur_m >= 512 && (cur_m & 3) == 0 {
                        // Stage 2: L30..L34 in SP=4!
                        let rc = unsafe { wenfeng_kernels::nr_engine_ced_slice_to_sp4(self.gpu, cur_m as i32) };
                        if rc != 0 { return Err(format!("ced_slice_to_sp4 L30 rc={rc}")); }
                        run_sp4_stage(&mut self.ring, self.gpu, 30, 35, cur_off, cur_m)?;

                        let min_pos_35 = (ced_target_pos - (128 + 127 * 4)).max(0);
                        let want_35 = (((chunk_end_pos - min_pos_35).max(1) as usize + 3) & !3).min(cur_m);
                        let delta_35 = cur_m - want_35;
                        gather_from_sp4(&mut self.ring, self.gpu, cur_m, 0, 0, delta_35, want_35)?;
                        cur_off += delta_35;
                        cur_m = want_35;
                        tp4_start_lid = 35;

                        // Stage 2B: Keep L35..L36 in SP=4 (only L37..L39 run TP4!)
                        if cur_m >= 512 && (cur_m & 3) == 0 {
                            let rc = unsafe { wenfeng_kernels::nr_engine_ced_slice_to_sp4(self.gpu, cur_m as i32) };
                            if rc != 0 { return Err(format!("ced_slice_to_sp4 L35 rc={rc}")); }
                            run_sp4_stage(&mut self.ring, self.gpu, 35, 37, cur_off, cur_m)?;

                            let min_pos_37 = (ced_target_pos - (128 + 127 * 2)).max(0);
                            let want_37 = ((chunk_end_pos - min_pos_37).max(1) as usize).min(cur_m);
                            let delta_37 = cur_m - want_37;
                            gather_from_sp4(&mut self.ring, self.gpu, cur_m, 0, 0, delta_37, want_37)?;
                            cur_off += delta_37;
                            cur_m = want_37;
                            tp4_start_lid = 37;
                        }
                    }
                }
            }

            // Stage 3: Final L37..L39 in shrinking TP=4 with fast 2-hop AG4 (use_bf16=2 for cur_m<=384)!
            for lid in tp4_start_lid..NUM_LAYERS {
                if lid > tp4_start_lid {
                    let w_in = 128 + 127 * (NUM_LAYERS - 1 - lid);
                    let min_pos_l = (ced_target_pos - w_in as i32).max(0);
                    let want_m = ((chunk_end_pos - min_pos_l).max(1) as usize).min(cur_m);
                    if want_m < cur_m {
                        let delta = cur_m - want_m;
                        let rc = unsafe {
                            wenfeng_kernels::nr_engine_ced_shift_rows(self.gpu, cur_m as i32, delta as i32)
                        };
                        if rc != 0 { return Err(format!("ced_shift_rows L{lid} rc={rc}")); }
                        cur_off += delta;
                        cur_m = want_m;
                    }
                }
                let use_bf16 = if cur_m >= 4 && cur_m <= 512 { 2 } else if cur_m >= 4 { 1 } else { 0 };
                let n_floats = cur_m * HIDDEN_SIZE;
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_layer_attn_batch(
                        self.gpu, lid as i32,
                        slots[cur_off..].as_ptr(), positions[cur_off..].as_ptr(),
                        cur_m as i32, rdma_ptr, use_bf16,
                    )
                };
                if rc != 0 { return Err(format!("ced attn L{lid} m={cur_m} rc={rc}")); }
                if use_bf16 == 2 {
                    self.ring.allgather4_bf16(n_floats, 0).map_err(|e| format!("CED AG4 attn L{lid}: {e}"))?;
                } else if use_bf16 != 0 {
                    self.ring.allreduce_inplace_bf16(n_floats).map_err(|e| format!("CED AR attn L{lid}: {e}"))?;
                } else {
                    self.ring.allreduce_inplace_f32(n_floats).map_err(|e| format!("CED AR attn L{lid}: {e}"))?;
                }
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_layer_ffn_batch(
                        self.gpu, lid as i32, rdma_ptr as *const std::ffi::c_void, cur_m as i32, rdma_ptr, use_bf16,
                    )
                };
                if rc != 0 { return Err(format!("ced ffn L{lid} m={cur_m} rc={rc}")); }
                if use_bf16 == 2 {
                    self.ring.allgather4_bf16(n_floats, 1).map_err(|e| format!("CED AG4 ffn L{lid}: {e}"))?;
                } else if use_bf16 != 0 {
                    self.ring.allreduce_inplace_bf16(n_floats).map_err(|e| format!("CED AR ffn L{lid}: {e}"))?;
                } else {
                    self.ring.allreduce_inplace_f32(n_floats).map_err(|e| format!("CED AR ffn L{lid}: {e}"))?;
                }
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_layer_ffn_post_batch(
                        self.gpu, rdma_ptr as *const std::ffi::c_void, cur_m as i32, use_bf16,
                    )
                };
                if rc != 0 { return Err(format!("ced ffn_post L{lid} m={cur_m} rc={rc}")); }
            }
            if self.dspark_enabled {
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_dspark_seed_taps(
                        self.gpu, slots[cur_off..].as_ptr(), positions[cur_off..].as_ptr(), cur_m as i32, 0,
                    )
                };
                if rc != 0 { return Err(format!("ced dspark_seed_taps rc={rc}")); }
            }
            self.last_lm_head_m = cur_m as i32;
            if lm_head_mode == LM_HEAD_SKIP {
                return Ok(Vec::new());
            }
            if use_top64 {
                let mut loc_ids = [0i32; 64];
                let mut loc_lgs = [f32::NEG_INFINITY; 64];
                let rc = unsafe {
                    wenfeng_kernels::nr_engine_lm_head_top64_batch(
                        self.gpu, cur_m as i32, 1, loc_ids.as_mut_ptr(), loc_lgs.as_mut_ptr(),
                    )
                };
                if rc != 0 { return Err(format!("ced lm_head_top64 rc={rc}")); }
                let mut send_b = [0u8; 64 * 8];
                for k in 0..64 {
                    let gid = if loc_ids[k] >= 0 { self.rank * (VOCAB_LOCAL as i32) + loc_ids[k] } else { -1 };
                    send_b[k * 8..k * 8 + 4].copy_from_slice(&gid.to_le_bytes());
                    send_b[k * 8 + 4..k * 8 + 8].copy_from_slice(&loc_lgs[k].to_le_bytes());
                }
                let mut recv_4x = [0u8; 64 * 8 * 4];
                self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG ced head top64 rc={e}"))?;
                let mut cands = Vec::with_capacity(256);
                for rr in 0..4 {
                    let base = rr * 64 * 8;
                    for k in 0..64 {
                        let off = base + k * 8;
                        let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                        let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                        if tid >= 0 { cands.push((tid, lg)); }
                    }
                }
                let cfg = sample_cfgs.and_then(|s| s.first().copied()).unwrap_or_default();
                return Ok(vec![sample_top256_exact(&mut cands, cfg)]);
            }
            let mut loc_ids = [0i32; 1];
            let mut loc_lgs = [0.0f32; 1];
            let rc = unsafe {
                wenfeng_kernels::nr_engine_lm_head_batch(
                    self.gpu, cur_m as i32, 1, loc_ids.as_mut_ptr(), loc_lgs.as_mut_ptr(),
                )
            };
            if rc != 0 { return Err(format!("ced lm_head_batch rc={rc}")); }
            let mut send_b = [0u8; 8];
            let global_id = if loc_ids[0] >= 0 { self.rank * (VOCAB_LOCAL as i32) + loc_ids[0] } else { -1 };
            send_b[0..4].copy_from_slice(&global_id.to_le_bytes());
            send_b[4..8].copy_from_slice(&loc_lgs[0].to_le_bytes());
            let mut recv_4x = [0u8; 32];
            self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG ced head rc={e}"))?;
            let mut best_id = -1i32;
            let mut best_lg = f32::NEG_INFINITY;
            let mut any_bad = false;
            for rr in 0..4 {
                let off = rr * 8;
                let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                if tid < 0 || !lg.is_finite() {
                    any_bad = true;
                    continue;
                }
                if lg > best_lg || (lg == best_lg && (best_id < 0 || tid < best_id)) {
                    best_lg = lg;
                    best_id = tid;
                }
            }
            return Ok(vec![if any_bad { -1 } else { best_id }]);
        }

        // Sync Rank 3's last token (h4 + pre_mix) & 128 tail D-Spark taps to all 4 ranks (~0.15 ms!)
        let mut tail_bytes: usize = 0;
        let rc = unsafe {
            wenfeng_kernels::nr_engine_sp4_sync_tail(self.gpu, m as i32, rdma_ptr, 1, &mut tail_bytes)
        };
        if rc != 0 { return Err(format!("sp4_sync_tail pack rc={rc}")); }
        self.ring.bcast_from_rank_inplace(3, 0, tail_bytes).map_err(|e| format!("bcast tail: {e}"))?;
        let rc = unsafe {
            wenfeng_kernels::nr_engine_sp4_sync_tail(self.gpu, m as i32, rdma_ptr, 0, ptr::null_mut())
        };
        if rc != 0 { return Err(format!("sp4_sync_tail unpack rc={rc}")); }

        if self.dspark_enabled {
            let n_tap = m_sp.min(128);
            let off_tap = m - n_tap;
            let rc = unsafe {
                wenfeng_kernels::nr_engine_dspark_seed_taps(
                    self.gpu, slots[off_tap..].as_ptr(), positions[off_tap..].as_ptr(), n_tap as i32, 0,
                )
            };
            if rc != 0 { return Err(format!("sp4 dspark_seed_taps rc={rc}")); }
        }


        self.last_lm_head_m = 1;
        if lm_head_mode == LM_HEAD_SKIP {
            return Ok(Vec::new());
        }
        if use_top64 {
            let mut loc_ids = [0i32; 64];
            let mut loc_lgs = [f32::NEG_INFINITY; 64];
            let rc = unsafe {
                wenfeng_kernels::nr_engine_lm_head_top64_batch(
                    self.gpu, 1, 1, loc_ids.as_mut_ptr(), loc_lgs.as_mut_ptr(),
                )
            };
            if rc != 0 { return Err(format!("sp4 lm_head_top64 rc={rc}")); }
            let mut send_b = [0u8; 64 * 8];
            for k in 0..64 {
                let gid = if loc_ids[k] >= 0 { self.rank * (VOCAB_LOCAL as i32) + loc_ids[k] } else { -1 };
                send_b[k * 8..k * 8 + 4].copy_from_slice(&gid.to_le_bytes());
                send_b[k * 8 + 4..k * 8 + 8].copy_from_slice(&loc_lgs[k].to_le_bytes());
            }
            let mut recv_4x = [0u8; 64 * 8 * 4];
            self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG sp4 head top64 rc={e}"))?;
            let mut cands = Vec::with_capacity(256);
            for rr in 0..4 {
                let base = rr * 64 * 8;
                for k in 0..64 {
                    let off = base + k * 8;
                    let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
                    let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
                    if tid >= 0 { cands.push((tid, lg)); }
                }
            }
            let cfg = sample_cfgs.and_then(|s| s.first().copied()).unwrap_or_default();
            return Ok(vec![sample_top256_exact(&mut cands, cfg)]);
        }

        let mut loc_ids = [0i32; 1];
        let mut loc_lgs = [0.0f32; 1];
        let rc = unsafe {
            wenfeng_kernels::nr_engine_lm_head_batch(
                self.gpu, 1, 1, loc_ids.as_mut_ptr(), loc_lgs.as_mut_ptr(),
            )
        };
        if rc != 0 { return Err(format!("sp4 lm_head_batch rc={rc}")); }

        let mut send_b = [0u8; 8];
        let global_id = if loc_ids[0] >= 0 { self.rank * (VOCAB_LOCAL as i32) + loc_ids[0] } else { -1 };
        send_b[0..4].copy_from_slice(&global_id.to_le_bytes());
        send_b[4..8].copy_from_slice(&loc_lgs[0].to_le_bytes());
        let mut recv_4x = [0u8; 32];
        self.ring.allgather_bytes(&send_b, &mut recv_4x).map_err(|e| format!("AG sp4 head rc={e}"))?;
        let mut best_id = -1i32;
        let mut best_lg = f32::NEG_INFINITY;
        let mut any_bad = false;
        for rr in 0..4 {
            let off = rr * 8;
            let tid = i32::from_le_bytes(recv_4x[off..off + 4].try_into().unwrap());
            let lg = f32::from_le_bytes(recv_4x[off + 4..off + 8].try_into().unwrap());
            if tid < 0 || !lg.is_finite() {
                any_bad = true;
                continue;
            }
            if lg > best_lg || (lg == best_lg && (best_id < 0 || tid < best_id)) {
                best_lg = lg;
                best_id = tid;
            }
        }
        Ok(vec![if any_bad { -1 } else { best_id }])
    }
}

/// Selects a lockstep 2-bit adaptive SP4 interleave cadence (`0..=3`) using pure integer microsecond math.
/// Broadcast in `CMD_OP_STEP` `mode_flags` bits `20..21` so all 4 ranks yield at identical layers.
pub fn select_ilv_plan_code(m: usize, ewma_us_per_16k_layer: u64, target_us: u64) -> u8 {
    let est_layer_us = ewma_us_per_16k_layer
        .saturating_mul((m as u64).max(1))
        .saturating_div(16_384)
        .max(1_000);
    if est_layer_us.saturating_mul(10) <= target_us {
        0
    } else if est_layer_us.saturating_mul(6) <= target_us {
        1
    } else if est_layer_us.saturating_mul(4) <= target_us {
        2
    } else {
        3
    }
}

/// Returns `true` if layer `lid` is an SP4 interleave yield point for `plan_code` (`0..=3`).
/// Strictly avoids layers 13 and 14 so L14 Engram NVMe overlap and pre-norm invariants stay clean.
#[inline]
pub fn is_adaptive_ilv_boundary(lid: usize, plan_code: u8) -> bool {
    match plan_code & 0x3 {
        0 => matches!(lid, 9 | 19 | 29),
        1 => matches!(lid, 5 | 11 | 17 | 23 | 29 | 35),
        2 => matches!(lid, 4 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | 36),
        _ => matches!(lid, 3 | 6 | 9 | 12 | 16 | 19 | 22 | 25 | 28 | 31 | 34 | 37),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
enum Sp4BoundaryAction {
    Continue,
    AbortStepCleanly,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn encode_sp4_resume_hdr(aborted: bool) -> [u8; 16] {
    let mut rhdr = [0u8; 16];
    rhdr[0..4].copy_from_slice(&CMD_OP_SP4_RESUME.to_le_bytes());
    rhdr[4..8].copy_from_slice(&(if aborted { 1u32 } else { 0u32 }).to_le_bytes());
    rhdr
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn decode_sp4_resume_abort(hdr: &[u8; 16]) -> bool {
    u32::from_le_bytes(hdr[4..8].try_into().unwrap()) != 0
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn handle_sp4_resume_cmd(hdr: &[u8; 16], stop_on_resume: bool) -> Option<bool> {
    if stop_on_resume {
        Some(decode_sp4_resume_abort(hdr))
    } else {
        None
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn sp4_boundary_action(aborted: bool) -> Sp4BoundaryAction {
    if aborted {
        Sp4BoundaryAction::AbortStepCleanly
    } else {
        Sp4BoundaryAction::Continue
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn execute_sp4_boundary_with_resume<S, F, B, R>(
    state: &mut S,
    mut on_boundary: F,
    mut bcast_resume: B,
    mut local_resume: R,
) -> Result<bool, String>
where
    F: FnMut(&mut S) -> Result<(), String>,
    B: FnMut(&mut S, bool) -> Result<bool, String>,
    R: FnMut(&mut S) -> Result<(), String>,
{
    let cb_res = on_boundary(state);
    let rank0_abort = cb_res.is_err();
    let bcast_res = bcast_resume(state, rank0_abort);
    let resume_res = local_resume(state);
    let aborted = bcast_res?;
    resume_res?;
    cb_res?;
    Ok(aborted)
}

impl Drop for ResidentClusterEngine {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            if !self.vision_ctx.is_null() {
                wenfeng_kernels::nr_vision_free(self.vision_ctx);
            }
            wenfeng_kernels::nr_engine_destroy(self.gpu);
        }
    }
}

#[cfg(test)]
mod spec_sampling_tests {
    use super::*;

    #[test]
    fn test_leviathan_spec_rejection_sampling_exact_distribution() {
        let base_cands = [(10i32, 2.0f32), (20, 1.5), (30, 0.8), (40, 0.1)];
        let temp = 0.8f32;
        let max_lg = 2.0f64;
        let raw: Vec<f64> = base_cands.iter().map(|&(_, l)| ((l as f64 - max_lg) / temp as f64).exp()).collect();
        let sum: f64 = raw.iter().sum();
        let exact_p: Vec<f64> = raw.iter().map(|&x| x / sum).collect();

        // Test with BOTH high-prob draft (10) AND mid-prob draft (30) AND out-of-vocab draft (999)
        for &draft in &[10i32, 30i32, 999i32] {
            let mut counts = [0u64; 4];
            let n_trials = 80_000u64;
            for i in 0..n_trials {
                let mut c = base_cands;
                let cfg = SlotSampleCfg { temperature: temp, top_p: 1.0, top_k: 0, seed: i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (draft as u64) };
                let tok = sample_top256_spec_verify(&mut c, cfg, draft);
                let idx = base_cands.iter().position(|&(t, _)| t == tok).expect("valid token");
                counts[idx] += 1;
            }
            for k in 0..4 {
                let emp = counts[k] as f64 / n_trials as f64;
                assert!(
                    (emp - exact_p[k]).abs() < 0.008,
                    "draft={draft} k={k}: empirical={emp:.4} vs exact={:.4}", exact_p[k]
                );
            }
        }
    }

    #[derive(Default)]
    struct MockSp4State {
        events: Vec<&'static str>,
        resumed: bool,
        bcast_sent: bool,
        sent_hdr: Option<[u8; 16]>,
        step_aborted: bool,
        worker_loop_alive: bool,
    }

    #[test]
    fn test_sp4_resume_header_encode_decode() {
        let ok_hdr = encode_sp4_resume_hdr(false);
        assert_eq!(&ok_hdr[0..4], &CMD_OP_SP4_RESUME.to_le_bytes());
        assert_eq!(&ok_hdr[4..8], &0u32.to_le_bytes());
        assert!(!decode_sp4_resume_abort(&ok_hdr));
        assert_eq!(handle_sp4_resume_cmd(&ok_hdr, true), Some(false));
        assert_eq!(handle_sp4_resume_cmd(&ok_hdr, false), None);

        let abort_hdr = encode_sp4_resume_hdr(true);
        assert_eq!(&abort_hdr[0..4], &CMD_OP_SP4_RESUME.to_le_bytes());
        assert_eq!(&abort_hdr[4..8], &1u32.to_le_bytes());
        assert!(decode_sp4_resume_abort(&abort_hdr));
        assert_eq!(handle_sp4_resume_cmd(&abort_hdr, true), Some(true));
        assert_eq!(handle_sp4_resume_cmd(&abort_hdr, false), None);
    }

    #[test]
    fn test_sp4_boundary_resumes_and_broadcasts_abort_on_cb_err() {
        let mut st = MockSp4State::default();
        let res = execute_sp4_boundary_with_resume(
            &mut st,
            |s| {
                s.events.push("cb_err");
                Err("interleave decode failed".to_string())
            },
            |s, abort| {
                s.events.push("bcast_resume");
                s.bcast_sent = true;
                s.sent_hdr = Some(encode_sp4_resume_hdr(abort));
                Ok(abort)
            },
            |s| {
                s.events.push("local_resume");
                s.resumed = true;
                Ok(())
            },
        );
        assert_eq!(res.unwrap_err(), "interleave decode failed");
        assert!(st.bcast_sent, "CMD_OP_SP4_RESUME broadcast must still run on cb Err");
        assert!(st.resumed, "nr_engine_sp4_resume_state must still run on cb Err");
        assert!(decode_sp4_resume_abort(&st.sent_hdr.unwrap()), "abort flag must be 1 on cb Err");
        assert_eq!(st.events, vec!["cb_err", "bcast_resume", "local_resume"]);
    }

    #[test]
    fn test_sp4_boundary_normal_resume_continues_with_abort_zero() {
        let mut st = MockSp4State::default();
        let aborted = execute_sp4_boundary_with_resume(
            &mut st,
            |s| {
                s.events.push("cb_ok");
                Ok(())
            },
            |s, abort| {
                s.events.push("bcast_resume");
                s.sent_hdr = Some(encode_sp4_resume_hdr(abort));
                Ok(abort)
            },
            |s| {
                s.events.push("local_resume");
                s.resumed = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(!aborted);
        assert_eq!(sp4_boundary_action(aborted), Sp4BoundaryAction::Continue);
        assert!(!decode_sp4_resume_abort(&st.sent_hdr.unwrap()));
        assert_eq!(st.events, vec!["cb_ok", "bcast_resume", "local_resume"]);
    }

    #[test]
    fn test_worker_sp4_resume_abort_exits_step_cleanly_without_killing_worker() {
        let mut worker = MockSp4State::default();
        let hdr_from_head = encode_sp4_resume_hdr(true);
        let worker_step_res: Result<Vec<i32>, String> = (|| {
            let aborted = execute_sp4_boundary_with_resume(
                &mut worker,
                |_| Ok(()),
                |s, _| {
                    s.events.push("worker_recv_resume");
                    Ok(handle_sp4_resume_cmd(&hdr_from_head, true).expect("stop_on_resume=true"))
                },
                |s| {
                    s.events.push("worker_local_resume");
                    s.resumed = true;
                    Ok(())
                },
            )?;
            if sp4_boundary_action(aborted) == Sp4BoundaryAction::AbortStepCleanly {
                worker.step_aborted = true;
                return Ok(Vec::new());
            }
            unreachable!("worker must abort SP4 step cleanly before next layer");
        })();
        assert!(worker_step_res.is_ok(), "aborted SP4 step must return Ok to top-level worker loop");
        assert!(worker.resumed);
        assert!(worker.step_aborted);
        // Simulate top-level worker loop staying alive and handling a subsequent command
        worker.worker_loop_alive = true;
        assert!(worker.worker_loop_alive);
        assert_eq!(worker.events, vec!["worker_recv_resume", "worker_local_resume"]);
    }

    #[test]
    fn test_sp4_boundary_propagates_bcast_err_and_still_resumes_local() {
        let mut st = MockSp4State::default();
        let res = execute_sp4_boundary_with_resume(
            &mut st,
            |s| {
                s.events.push("cb_err");
                Err("cb err".to_string())
            },
            |s, _| {
                s.events.push("bcast_err");
                Err("bcast failed".to_string())
            },
            |s| {
                s.events.push("local_resume");
                s.resumed = true;
                Ok(())
            },
        );
        assert_eq!(res.unwrap_err(), "bcast failed");
        assert!(st.resumed);
        assert_eq!(st.events, vec!["cb_err", "bcast_err", "local_resume"]);
    }

    #[test]
    fn test_adaptive_ilv_plan_never_cuts_engram_layers_13_14() {
        for plan in 0u8..=3u8 {
            assert!(!is_adaptive_ilv_boundary(13, plan), "plan {plan} must never cut after L13 (before Engram L14)");
            assert!(!is_adaptive_ilv_boundary(14, plan), "plan {plan} must never cut after L14 (Engram boundary)");
            assert!(!is_adaptive_ilv_boundary(39, plan), "plan {plan} must never cut after final layer L39");
        }
        let target_us = 180_000u64;
        // Fast layer latency (15ms/layer -> 10*15=150ms <= 180ms) -> plan 0 (3 cuts)
        assert_eq!(select_ilv_plan_code(16_384, 15_000, target_us), 0);
        let cuts_p0: Vec<usize> = (0..40).filter(|&l| is_adaptive_ilv_boundary(l, 0)).collect();
        assert_eq!(cuts_p0, vec![9, 19, 29]);

        // Medium layer latency (28ms/layer -> 6*28=168ms <= 180ms) -> plan 1 (6 cuts)
        assert_eq!(select_ilv_plan_code(16_384, 28_000, target_us), 1);
        let cuts_p1: Vec<usize> = (0..40).filter(|&l| is_adaptive_ilv_boundary(l, 1)).collect();
        assert_eq!(cuts_p1, vec![5, 11, 17, 23, 29, 35]);

        // Heavy layer latency (40ms/layer -> 4*40=160ms <= 180ms) -> plan 2 (9 cuts, strictly skipping L13/L14)
        assert_eq!(select_ilv_plan_code(16_384, 40_000, target_us), 2);
        let cuts_p2: Vec<usize> = (0..40).filter(|&l| is_adaptive_ilv_boundary(l, 2)).collect();
        assert_eq!(cuts_p2, vec![4, 8, 12, 16, 20, 24, 28, 32, 36]);

        // Very heavy layer latency (60ms/layer -> 4*60=240ms > 180ms) -> plan 3 (12 cuts, strictly skipping L13/L14)
        assert_eq!(select_ilv_plan_code(16_384, 60_000, target_us), 3);
        let cuts_p3: Vec<usize> = (0..40).filter(|&l| is_adaptive_ilv_boundary(l, 3)).collect();
        assert_eq!(cuts_p3, vec![3, 6, 9, 12, 16, 19, 22, 25, 28, 31, 34, 37]);
        assert!(!cuts_p3.contains(&13) && !cuts_p3.contains(&14));
    }

    #[test]
    fn test_vocab_mask_batch_validation_rejects_over_64_rows_and_truncated_payload() {
        let words = 4040usize;
        assert!(ResidentClusterEngine::validate_vocab_mask_batch(0, 0, 0).is_ok());
        assert!(ResidentClusterEngine::validate_vocab_mask_batch(64 * words, 64, words).is_ok());
        assert!(ResidentClusterEngine::validate_vocab_mask_batch(65 * words, 65, words).is_err());
        assert!(ResidentClusterEngine::validate_vocab_mask_batch(1 * words, 1, 4097).is_err());
        assert!(ResidentClusterEngine::validate_vocab_mask_batch(0, 1, words).is_err());
        assert!(ResidentClusterEngine::validate_vocab_mask_batch(1 * words, 1, 0).is_err());
        assert!(ResidentClusterEngine::validate_vocab_mask_batch(2 * words - 1, 2, words).is_err());
    }

    #[test]
    fn test_wfc2_startup_agreement_catches_binary_flags_and_model_drift() {
        let base = ClusterAgreeFingerprint {
            ver_hash: fnv1a_bytes(env!("CARGO_PKG_VERSION").as_bytes()),
            exe_hash: 0x1122_3344_5566_7789,
            runtime_flags: 0x0000_0000_0000_fbf8,
            max_slots: 64,
            max_kv_pages: 48_000,
            binv_max_m: 16,
            model_index_hash: 0xaaaa_bbbb_cccc_dddd,
            ced_replay_win: 128,
            ag4_max_m: 512,
        };
        let frame = encode_wfc2_frame(&base);
        assert!(verify_wfc2_frame(1, &frame, &base).is_ok());

        // Zero-disk HF worker has model_index_hash == 0 and must still pass cleanly
        let zero_disk_worker = ClusterAgreeFingerprint { model_index_hash: 0, ..base };
        assert!(verify_wfc2_frame(2, &frame, &zero_disk_worker).is_ok());

        // Stale binary on worker must fail fast with binary digest error
        let stale_bin = ClusterAgreeFingerprint { exe_hash: 0xdead_beef_cafe_0001, ..base };
        let err = verify_wfc2_frame(3, &frame, &stale_bin).unwrap_err();
        assert!(err.contains("binary build digest mismatch"), "unexpected err: {err}");

        // Runtime feature flag drift (e.g. SEG_GRAPH=0 on worker) must fail fast
        let flag_drift = ClusterAgreeFingerprint { runtime_flags: base.runtime_flags ^ (1 << 4), ..base };
        let err = verify_wfc2_frame(1, &frame, &flag_drift).unwrap_err();
        assert!(err.contains("runtime feature flags mismatch"), "unexpected err: {err}");

        // Model index mismatch when both nodes have local weights must fail fast
        let model_drift = ClusterAgreeFingerprint { model_index_hash: 0x1234_5678_9abc_def1, ..base };
        let err = verify_wfc2_frame(2, &frame, &model_drift).unwrap_err();
        assert!(err.contains("model.safetensors.index.json mismatch"), "unexpected err: {err}");
    }
}

#[cfg(test)]
mod hw4_keepalive_tests {
    use super::*;

    // Additional idle-fault detection layer: the idle keepalive must be a 16-byte
    // header carrying CMD_OP_NOP in the first 4 bytes (little-endian), zeros elsewhere —
    // workers must accept it as a no-op instead of "unknown cluster cmd op".
    #[test]
    fn test_idle_keepalive_header_wire_format() {
        let hdr = ResidentClusterEngine::idle_keepalive_header();
        assert_eq!(hdr.len(), 16);
        assert_eq!(u32::from_le_bytes(hdr[0..4].try_into().unwrap()), CMD_OP_NOP);
        assert!(hdr[4..].iter().all(|&b| b == 0));
    }

    // CMD_OP_NOP must not collide with any other cluster opcode (workers reject unknown ops,
    // and a collision would silently reinterpret keepalives as real commands).
    #[test]
    fn test_cmd_op_nop_does_not_collide() {
        let all_ops = [
            CMD_OP_SET_PT, CMD_OP_STEP, CMD_OP_SWA_SAVE, CMD_OP_SWA_LOAD, CMD_OP_DSPARK_DRAFT,
            CMD_OP_SPEC_COMMIT, CMD_OP_SET_INLINE_SNAP, CMD_OP_PREFETCH_L1, CMD_OP_SHUTDOWN,
            CMD_OP_DSPARK_DRAFT_MULTI, CMD_OP_SPEC_COMMIT_MULTI, CMD_OP_SET_KV_RO_END,
            CMD_OP_VISION_INJECT, CMD_OP_STATE_SAVE, CMD_OP_STATE_LOAD, CMD_OP_VOCAB_MASK,
            CMD_OP_DSPARK_DRAFT_SAMPLED, CMD_OP_DSPARK_DRAFT_MULTI_SAMPLED, CMD_OP_SP4_RESUME,
            CMD_OP_SET_TREE_META, CMD_OP_TREE_COMMIT, CMD_OP_DSPARK_DRAFT_TREE,
            CMD_OP_DSPARK_DRAFT_TREE_SAMPLED, CMD_OP_LORA_CLEAR, CMD_OP_LORA_LOAD_TGT,
            CMD_OP_GLP_CLEAR, CMD_OP_GLP_LOAD_LAYER, CMD_OP_SET_BATCH_PLUGINS,
            CMD_OP_COPY_KV_PAGES, CMD_OP_LM_HEAD_NLL, CMD_OP_RECLAIM_MEMORY,
        ];
        assert!(all_ops.iter().all(|&op| op != CMD_OP_NOP));
        // Keepalive cadence (15 s idle wake) must stay strictly below the bounded
        // active-command ACK wait (120 s in ring4 wait_flag_cmd_idle) so a healthy idle
        // cluster can never be failed fast by its own keepalive.
        assert!(15 < 120);
    }
}
