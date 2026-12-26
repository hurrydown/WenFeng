//! `wenfeng-model::kv_store` — Zero-Dependency 3-Tier Cross-Node KV Pool (L0 GPU CoW -> L2 1 MiB Paged Slab -> L3 `O_DIRECT` NVMe).
//!
//! - **Rolling 128-bit Content-Addressed Prefix Hash (`PrefixHash128`)** with **16,384 hash-slot sharding** across TP4 ranks.
//! - **L2 Pinned/Hugepage Fixed 1 MiB Slab Pool**: 0% external fragmentation across mixed 2K/32K/256K evictions,
//! governed by a **24-bit Logarithmic LFU counter with 1-minute decay** and sampled victim eviction.
//! - **L3 `O_DIRECT` 4 KiB-Aligned NVMe Slab Store**: gracefully demotes cold L2 victims to NVMe with **0 B Linux page-cache bloat**
//! and restores them on prefix reuse.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const KV_SLAB_PAGE_BYTES: usize = 1024 * 1024; // 1 MiB fixed slab page (exact 4 KiB O_DIRECT & 64 B RDMA)
pub const KV_HASH_SLOTS: u16 = 16_384;
const LFU_INIT_VAL: u8 = 5;
const LFU_LOG_FACTOR: f64 = 10.0;

#[inline]
fn now_mins() -> u16 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    ((secs / 60) & 0xFFFF) as u16
}

/// Deterministic 128-bit rolling prefix hash (splitmix64 dual-lane avalanche).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PrefixHash128 {
    pub h1: u64,
    pub h2: u64,
}

impl Default for PrefixHash128 {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefixHash128 {
    #[inline]
    pub const fn new() -> Self {
        Self {
            h1: 0x9E37_79B9_7F4A_7C15,
            h2: 0xBF58_476D_1CE4_E5B9,
        }
    }

    #[inline]
    pub fn push(&mut self, tok: i32) {
        let x = (tok as u32 as u64).wrapping_add(0x517C_C1B7_2722_0A95);
        let mut a = (self.h1 ^ x).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        a ^= a >> 31;
        let mut b = (self.h2.rotate_left(17) ^ x.wrapping_mul(0x94D0_49BB_1331_11EB))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        b ^= b >> 29;
        self.h1 = a ^ b.rotate_left(13);
        self.h2 = b ^ a.rotate_right(19);
    }

    #[inline]
    pub fn from_tokens(tokens: &[i32]) -> Self {
        let mut h = Self::new();
        for &t in tokens {
            h.push(t);
        }
        h
    }

    #[inline]
    pub fn hash_slot(self) -> u16 {
        ((self.h1 ^ self.h2) as u16) & (KV_HASH_SLOTS - 1)
    }

    #[inline]
    pub fn owner_rank(self, world_size: usize) -> usize {
        (self.hash_slot() as usize) % world_size.max(1)
    }
}

/// 24-bit Redis-style Logarithmic LFU counter: 16-bit minute timestamp + 8-bit log frequency.
#[derive(Clone, Copy, Debug)]
struct LfuState {
    last_dec_min: u16,
    counter: u8,
    rng: u64,
}

impl LfuState {
    fn new(seed: u64) -> Self {
        Self {
            last_dec_min: now_mins(),
            counter: LFU_INIT_VAL,
            rng: seed ^ 0xA5A5_5A5A_1234_5678,
        }
    }

    fn decayed(&self, cur_min: u16) -> u8 {
        let elapsed = cur_min.wrapping_sub(self.last_dec_min).min(255) as u8;
        self.counter.saturating_sub(elapsed)
    }

    fn touch(&mut self, cur_min: u16) {
        let mut c = self.decayed(cur_min);
        self.last_dec_min = cur_min;
        if c < 255 {
            self.rng = self
                .rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = ((self.rng >> 11) as f64) / ((1u64 << 53) as f64);
            let base = c.saturating_sub(LFU_INIT_VAL) as f64;
            let p = 1.0 / (base * LFU_LOG_FACTOR + 1.0);
            if r < p {
                c = c.saturating_add(1);
            }
        }
        self.counter = c;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvTier {
    L2RamSlab,
    L3NvmeDirect,
}

#[derive(Clone, Debug, Default)]
pub struct KvStoreTelemetry {
    pub l2_capacity_pages: usize,
    pub l2_used_pages: usize,
    pub l2_entries: usize,
    pub l2_hits: u64,
    pub l3_capacity_pages: usize,
    pub l3_used_pages: usize,
    pub l3_entries: usize,
    pub l3_hits: u64,
    pub l2_to_l3_demotions: u64,
    pub l3_evictions: u64,
}

const KV_INDEX_MAGIC: &[u8; 8] = b"WFPX0001";

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

struct KvEntryMeta {
    tier: KvTier,
    seq_len: usize,
    byte_len: usize,
    payload_csum: u64,
    pages: Vec<usize>,
    lfu: LfuState,
}

/// 4 KiB-aligned page buffer for zero-copy `O_DIRECT` I/O (zero Linux 64KB page-cache pollution).
struct AlignedPageBuf {
    raw: Vec<u8>,
    off: usize,
}

impl AlignedPageBuf {
    fn new(size: usize) -> Self {
        let raw = vec![0u8; size + 4096];
        let addr = raw.as_ptr() as usize;
        let aligned = (addr + 4095) & !4095;
        let off = aligned - addr;
        Self { raw, off }
    }

    #[inline]
    fn as_slice(&self, len: usize) -> &[u8] {
        &self.raw[self.off..self.off + len]
    }

    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [u8] {
        &mut self.raw[self.off..self.off + len]
    }
}

struct NvmeL3Slab {
    path: PathBuf,
    index_path: PathBuf,
    file: File,
    capacity_pages: usize,
    free_pages: Vec<usize>,
    io_buf: AlignedPageBuf,
}

impl NvmeL3Slab {
    fn open(dir: &Path, rank: usize, capacity_pages: usize) -> Result<Self, String> {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir L3 {}: {e}", dir.display()))?;
        let path = dir.join(format!("wenfeng_kv_l3_rank{rank}.slab"));
        let index_path = dir.join(format!("wenfeng_kv_l3_rank{rank}.idx"));
        let file = open_direct_or_fallback(&path)?;
        let free_pages: Vec<usize> = (0..capacity_pages).rev().collect();
        Ok(Self {
            path,
            index_path,
            file,
            capacity_pages,
            free_pages,
            io_buf: AlignedPageBuf::new(KV_SLAB_PAGE_BYTES),
        })
    }

    fn alloc_pages(&mut self, n: usize) -> Option<Vec<usize>> {
        if self.free_pages.len() < n {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.free_pages.pop().unwrap());
        }
        Some(out)
    }

    fn free_pages_back(&mut self, pages: &[usize]) {
        for &p in pages {
            self.free_pages.push(p);
        }
    }

    fn write_pages(&mut self, pages: &[usize], payload: &[u8]) -> Result<(), String> {
        let mut rem = payload;
        for &pg in pages {
            let take = rem.len().min(KV_SLAB_PAGE_BYTES);
            let buf = self.io_buf.as_mut_slice(KV_SLAB_PAGE_BYTES);
            buf[..take].copy_from_slice(&rem[..take]);
            if take < KV_SLAB_PAGE_BYTES {
                buf[take..].fill(0);
            }
            let off = (pg as u64) * (KV_SLAB_PAGE_BYTES as u64);
            self.file
                .seek(SeekFrom::Start(off))
                .map_err(|e| format!("L3 seek {}: {e}", self.path.display()))?;
            self.file
                .write_all(self.io_buf.as_slice(KV_SLAB_PAGE_BYTES))
                .map_err(|e| format!("L3 write {}: {e}", self.path.display()))?;
            rem = &rem[take..];
        }
        Ok(())
    }

    fn read_pages(&mut self, pages: &[usize], byte_len: usize) -> Result<Vec<u8>, String> {
        let mut out = Vec::with_capacity(byte_len);
        for &pg in pages {
            let off = (pg as u64) * (KV_SLAB_PAGE_BYTES as u64);
            self.file
                .seek(SeekFrom::Start(off))
                .map_err(|e| format!("L3 seek read: {e}"))?;
            let buf = self.io_buf.as_mut_slice(KV_SLAB_PAGE_BYTES);
            self.file
                .read_exact(buf)
                .map_err(|e| format!("L3 read page {pg}: {e}"))?;
            let need = byte_len.saturating_sub(out.len()).min(KV_SLAB_PAGE_BYTES);
            out.extend_from_slice(&buf[..need]);
        }
        Ok(out)
    }
}

fn open_direct_or_fallback(path: &Path) -> Result<File, String> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Linux fcntl O_DIRECT differs by architecture: 0o200000 on aarch64/arm, 0o40000 on x86_64.
        #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
        const O_DIRECT: i32 = 0o200000;
        #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
        const O_DIRECT: i32 = 0o40000;
        if let Ok(f) = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .custom_flags(O_DIRECT)
            .open(path)
        {
            return Ok(f);
        }
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("open L3 slab {}: {e}", path.display()))
}

/// 3-Tier Paged KV Pool (L2 Fixed 1 MiB RAM Slab + L3 `O_DIRECT` NVMe Spill) with LFU Demotion
/// and crash-safe persistent L3 index recovery (`WFPX0001` hint file + 32B SHA-256 identity digest +
/// per-entry FNV-1a payload integrity verification).
pub struct TieredKvStore {
    rank: usize,
    world_size: usize,
    identity_digest: [u8; 32],
    l2_pages: Vec<Vec<u8>>, // allocated lazily up to `l2_capacity_pages` (each 1 MiB)
    l2_free: Vec<usize>,
    l2_capacity_pages: usize,
    l3: Option<NvmeL3Slab>,
    entries: HashMap<PrefixHash128, KvEntryMeta>,
    stats: KvStoreTelemetry,
}

impl TieredKvStore {
    pub fn new(
        rank: usize,
        world_size: usize,
        l2_capacity_pages: usize,
        l3_dir: Option<&Path>,
        l3_capacity_pages: usize,
    ) -> Self {
        Self::new_with_identity(rank, world_size, l2_capacity_pages, l3_dir, l3_capacity_pages, [0u8; 32])
    }

    /// Creates a `TieredKvStore` keyed by a 32-byte cryptographic model/config `identity_digest`.
    /// If a matching crash-safe L3 index (`WFPX0001`) exists on NVMe, valid L3 entries are restored
    /// immediately after clean restarts or `SIGKILL`; any mismatch or corruption starts cleanly empty.
    pub fn new_with_identity(
        rank: usize,
        world_size: usize,
        l2_capacity_pages: usize,
        l3_dir: Option<&Path>,
        l3_capacity_pages: usize,
        identity_digest: [u8; 32],
    ) -> Self {
        let l3 = l3_dir.and_then(|d| {
            if l3_capacity_pages > 0 {
                NvmeL3Slab::open(d, rank, l3_capacity_pages).ok()
            } else {
                None
            }
        });
        let l3_cap = l3.as_ref().map_or(0, |s| s.capacity_pages);
        let l2_free: Vec<usize> = (0..l2_capacity_pages).rev().collect();
        let l2_pages = (0..l2_capacity_pages).map(|_| Vec::new()).collect();
        let mut store = Self {
            rank,
            world_size: world_size.max(1),
            identity_digest,
            l2_pages,
            l2_free,
            l2_capacity_pages,
            l3,
            entries: HashMap::new(),
            stats: KvStoreTelemetry {
                l2_capacity_pages,
                l3_capacity_pages: l3_cap,
                ..Default::default()
            },
        };
        store.try_restore_l3_index();
        store
    }

    /// Persists all L3 NVMe entries atomically (`tmp -> sync_all -> rename`) as a crash-safe hint file.
    /// Any I/O error is non-fatal (the hint index is never authoritative over checksummed slab data).
    fn persist_l3_index(&self) {
        let Some(ref l3) = self.l3 else { return; };
        let mut buf = Vec::with_capacity(64 + self.stats.l3_entries * 64);
        buf.extend_from_slice(KV_INDEX_MAGIC);
        buf.extend_from_slice(&(self.rank as u32).to_le_bytes());
        buf.extend_from_slice(&(self.world_size as u32).to_le_bytes());
        buf.extend_from_slice(&(l3.capacity_pages as u64).to_le_bytes());
        buf.extend_from_slice(&self.identity_digest);
        let l3_count = self.entries.values().filter(|m| m.tier == KvTier::L3NvmeDirect).count() as u32;
        buf.extend_from_slice(&l3_count.to_le_bytes());
        for (&key, meta) in &self.entries {
            if meta.tier != KvTier::L3NvmeDirect {
                continue;
            }
            buf.extend_from_slice(&key.h1.to_le_bytes());
            buf.extend_from_slice(&key.h2.to_le_bytes());
            buf.extend_from_slice(&(meta.seq_len as u64).to_le_bytes());
            buf.extend_from_slice(&(meta.byte_len as u64).to_le_bytes());
            buf.extend_from_slice(&meta.payload_csum.to_le_bytes());
            buf.extend_from_slice(&(meta.pages.len() as u32).to_le_bytes());
            for &pg in &meta.pages {
                buf.extend_from_slice(&(pg as u32).to_le_bytes());
            }
        }
        let csum = fnv1a_64(&buf);
        buf.extend_from_slice(&csum.to_le_bytes());
        let tmp = l3.index_path.with_extension("idx.tmp");
        if let Ok(mut f) = File::create(&tmp) {
            if f.write_all(&buf).is_ok() && f.sync_all().is_ok() {
                let _ = fs::rename(&tmp, &l3.index_path);
            } else {
                let _ = fs::remove_file(&tmp);
            }
        }
    }

    fn try_restore_l3_index(&mut self) {
        let Some(ref mut l3) = self.l3 else { return; };
        let Ok(raw) = fs::read(&l3.index_path) else { return; };
        // Minimum header: 8 magic + 4 rank + 4 world + 8 cap + 32 digest + 4 count + 8 trailer = 68 bytes.
        if raw.len() < 68 || &raw[0..8] != KV_INDEX_MAGIC {
            return;
        }
        let body = &raw[..raw.len() - 8];
        let want_csum = u64::from_le_bytes(raw[raw.len() - 8..].try_into().unwrap());
        if fnv1a_64(body) != want_csum {
            return;
        }
        let f_rank = u32::from_le_bytes(body[8..12].try_into().unwrap()) as usize;
        let f_world = u32::from_le_bytes(body[12..16].try_into().unwrap()) as usize;
        let f_cap = u64::from_le_bytes(body[16..24].try_into().unwrap()) as usize;
        if f_rank != self.rank || f_world != self.world_size || f_cap != l3.capacity_pages {
            return;
        }
        if body[24..56] != self.identity_digest {
            return;
        }
        let count = u32::from_le_bytes(body[56..60].try_into().unwrap()) as usize;
        let mut off = 60usize;
        let mut used = vec![false; l3.capacity_pages];
        let mut restored: Vec<(PrefixHash128, KvEntryMeta)> = Vec::with_capacity(count.min(4096));
        for _ in 0..count {
            if off + 44 > body.len() {
                return;
            }
            let h1 = u64::from_le_bytes(body[off..off + 8].try_into().unwrap());
            let h2 = u64::from_le_bytes(body[off + 8..off + 16].try_into().unwrap());
            let seq_len = u64::from_le_bytes(body[off + 16..off + 24].try_into().unwrap()) as usize;
            let byte_len = u64::from_le_bytes(body[off + 24..off + 32].try_into().unwrap()) as usize;
            let payload_csum = u64::from_le_bytes(body[off + 32..off + 40].try_into().unwrap());
            let n_pages = u32::from_le_bytes(body[off + 40..off + 44].try_into().unwrap()) as usize;
            off += 44;
            if n_pages == 0
                || off + n_pages * 4 > body.len()
                || byte_len > n_pages.saturating_mul(KV_SLAB_PAGE_BYTES)
            {
                return;
            }
            let mut pages = Vec::with_capacity(n_pages);
            for _ in 0..n_pages {
                let pg = u32::from_le_bytes(body[off..off + 4].try_into().unwrap()) as usize;
                off += 4;
                if pg >= l3.capacity_pages || used[pg] {
                    return;
                }
                used[pg] = true;
                pages.push(pg);
            }
            let key = PrefixHash128 { h1, h2 };
            restored.push((
                key,
                KvEntryMeta {
                    tier: KvTier::L3NvmeDirect,
                    seq_len,
                    byte_len,
                    payload_csum,
                    pages,
                    lfu: LfuState::new(h1 ^ h2),
                },
            ));
        }
        if off != body.len() {
            return;
        }
        l3.free_pages.clear();
        for pg in (0..l3.capacity_pages).rev() {
            if !used[pg] {
                l3.free_pages.push(pg);
            }
        }
        for (k, m) in restored {
            self.entries.insert(k, m);
            self.stats.l3_entries += 1;
        }
    }

    pub fn telemetry(&self) -> KvStoreTelemetry {
        let mut t = self.stats.clone();
        t.l2_used_pages = self.l2_capacity_pages.saturating_sub(self.l2_free.len());
        t.l3_used_pages = self
            .l3
            .as_ref()
            .map_or(0, |s| s.capacity_pages.saturating_sub(s.free_pages.len()));
        t
    }

    pub fn owns_key(&self, key: PrefixHash128) -> bool {
        key.owner_rank(self.world_size) == self.rank
    }

    /// Releases all L2 RAM slab buffers under urgent MemGuard pressure (retaining L3 NVMe entries),
    /// returning the number of MiB reclaimed back to the OS allocator without shrinking the page table.
    pub fn clear_l2_ram(&mut self) -> usize {
        let mut freed_bytes = 0usize;
        self.entries.retain(|_, meta| meta.tier != KvTier::L2RamSlab);
        for page in &mut self.l2_pages {
            freed_bytes += page.capacity();
            *page = Vec::new();
        }
        self.l2_pages.resize_with(self.l2_capacity_pages, Vec::new);
        self.l2_free = (0..self.l2_capacity_pages).rev().collect();
        self.stats.l2_entries = 0;
        // round up instead of truncating so reclaimed bytes
        // below a whole MiB are not silently reported as 0 MiB.
        freed_bytes.div_ceil(1024 * 1024)
    }

    fn pick_victim(&self, tier: KvTier) -> Option<PrefixHash128> {
        let cur = now_mins();
        let mut best: Option<(u8, usize, PrefixHash128)> = None;
        for (&k, meta) in &self.entries {
            if meta.tier != tier {
                continue;
            }
            let score = meta.lfu.decayed(cur);
            if best
                .map(|(bs, bp, _)| score < bs || (score == bs && meta.pages.len() > bp))
                .unwrap_or(true)
            {
                best = Some((score, meta.pages.len(), k));
            }
        }
        best.map(|(_, _, k)| k)
    }

    fn evict_one_l3(&mut self) -> bool {
        let Some(vk) = self.pick_victim(KvTier::L3NvmeDirect) else {
            return false;
        };
        if let Some(meta) = self.entries.remove(&vk) {
            if let Some(l3) = self.l3.as_mut() {
                l3.free_pages_back(&meta.pages);
            }
            self.stats.l3_entries = self.stats.l3_entries.saturating_sub(1);
            self.stats.l3_evictions += 1;
            true
        } else {
            false
        }
    }

    fn demote_one_l2_to_l3(&mut self) -> bool {
        let Some(vk) = self.pick_victim(KvTier::L2RamSlab) else {
            return false;
        };
        let Some(meta) = self.entries.remove(&vk) else {
            return false;
        };
        self.stats.l2_entries = self.stats.l2_entries.saturating_sub(1);

        // Assemble payload before freeing L2 pages
        let mut payload = Vec::with_capacity(meta.byte_len);
        for &pg in &meta.pages {
            let need = meta.byte_len.saturating_sub(payload.len()).min(KV_SLAB_PAGE_BYTES);
            payload.extend_from_slice(&self.l2_pages[pg][..need]);
            self.l2_free.push(pg);
        }

        let need_pages = meta.pages.len();
        if self.l3.is_some() && need_pages <= self.stats.l3_capacity_pages {
            while self.l3.as_ref().unwrap().free_pages.len() < need_pages {
                if !self.evict_one_l3() {
                    break;
                }
            }
            if let Some(l3_pages) = self.l3.as_mut().unwrap().alloc_pages(need_pages) {
                if self.l3.as_mut().unwrap().write_pages(&l3_pages, &payload).is_ok() {
                    self.entries.insert(
                        vk,
                        KvEntryMeta {
                            tier: KvTier::L3NvmeDirect,
                            seq_len: meta.seq_len,
                            byte_len: meta.byte_len,
                            payload_csum: meta.payload_csum,
                            pages: l3_pages,
                            lfu: meta.lfu,
                        },
                    );
                    self.stats.l3_entries += 1;
                    self.stats.l2_to_l3_demotions += 1;
                    self.persist_l3_index();
                    return true;
                } else {
                    self.l3.as_mut().unwrap().free_pages_back(&l3_pages);
                }
            }
        }
        true
    }

    /// Synchronously invalidates and frees any L2 or L3 entry for `key`,
    /// persisting the L3 hint index when an L3 NVMe entry is removed.
    /// Returns `true` if an entry was present and removed.
    pub fn remove(&mut self, key: PrefixHash128) -> bool {
        let Some(old) = self.entries.remove(&key) else {
            return false;
        };
        match old.tier {
            KvTier::L2RamSlab => {
                for p in old.pages {
                    self.l2_free.push(p);
                }
                self.stats.l2_entries = self.stats.l2_entries.saturating_sub(1);
            }
            KvTier::L3NvmeDirect => {
                if let Some(l3) = self.l3.as_mut() {
                    l3.free_pages_back(&old.pages);
                }
                self.stats.l3_entries = self.stats.l3_entries.saturating_sub(1);
                self.persist_l3_index();
            }
        }
        true
    }

    /// Inserts a serialized KV snapshot into L2 (automatically demoting cold LFU victims to L3 `O_DIRECT` NVMe).
    pub fn put(&mut self, key: PrefixHash128, seq_len: usize, payload: &[u8]) -> Result<(), String> {
        if payload.is_empty() {
            return Ok(());
        }
        let need_pages = (payload.len() + KV_SLAB_PAGE_BYTES - 1) / KV_SLAB_PAGE_BYTES;
        if need_pages > self.l2_capacity_pages {
            return Err(format!(
                "KV snapshot ({need_pages} MiB) exceeds L2 capacity ({} MiB)",
                self.l2_capacity_pages
            ));
        }
        // Remove any prior entry for this key
        self.remove(key);
        while self.l2_free.len() < need_pages {
            if !self.demote_one_l2_to_l3() {
                return Err("unable to reclaim L2 pages".into());
            }
        }
        let mut alloc = Vec::with_capacity(need_pages);
        for _ in 0..need_pages {
            alloc.push(self.l2_free.pop().unwrap());
        }
        let mut rem = payload;
        for &pg in &alloc {
            let take = rem.len().min(KV_SLAB_PAGE_BYTES);
            if self.l2_pages[pg].len() != KV_SLAB_PAGE_BYTES {
                self.l2_pages[pg].resize(KV_SLAB_PAGE_BYTES, 0);
            }
            self.l2_pages[pg][..take].copy_from_slice(&rem[..take]);
            rem = &rem[take..];
        }
        let payload_csum = fnv1a_64(payload);
        self.entries.insert(
            key,
            KvEntryMeta {
                tier: KvTier::L2RamSlab,
                seq_len,
                byte_len: payload.len(),
                payload_csum,
                pages: alloc,
                lfu: LfuState::new(key.h1 ^ key.h2),
            },
        );
        self.stats.l2_entries += 1;
        Ok(())
    }

    /// Looks up a KV snapshot across L2 RAM Slab and L3 `O_DIRECT` NVMe (updating LFU counters).
    /// Verifies the stored FNV-1a payload checksum on L3 reads; any corrupt or torn slab fails closed
    /// (evicts the bad hint entry and returns `None` so callers cleanly recompute).
    pub fn get(&mut self, key: PrefixHash128) -> Option<(KvTier, usize, Vec<u8>)> {
        let cur = now_mins();
        let meta = self.entries.get_mut(&key)?;
        meta.lfu.touch(cur);
        let tier = meta.tier;
        let seq_len = meta.seq_len;
        let byte_len = meta.byte_len;
        let want_csum = meta.payload_csum;
        let pages = meta.pages.clone();
        match tier {
            KvTier::L2RamSlab => {
                let mut out = Vec::with_capacity(byte_len);
                for &pg in &pages {
                    let need = byte_len.saturating_sub(out.len()).min(KV_SLAB_PAGE_BYTES);
                    out.extend_from_slice(&self.l2_pages[pg][..need]);
                }
                self.stats.l2_hits += 1;
                Some((KvTier::L2RamSlab, seq_len, out))
            }
            KvTier::L3NvmeDirect => {
                let data = self.l3.as_mut()?.read_pages(&pages, byte_len).ok()?;
                if fnv1a_64(&data) != want_csum {
                    // Fail-closed on corrupt/torn L3 slab: drop entry and persist clean index.
                    if let Some(bad) = self.entries.remove(&key) {
                        if let Some(l3) = self.l3.as_mut() {
                            l3.free_pages_back(&bad.pages);
                        }
                        self.stats.l3_entries = self.stats.l3_entries.saturating_sub(1);
                        self.persist_l3_index();
                    }
                    return None;
                }
                self.stats.l3_hits += 1;
                Some((KvTier::L3NvmeDirect, seq_len, data))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tiered_kv_l2_and_l3_demotion_roundtrip() {
        let dir = std::env::temp_dir().join(format!("wenfeng_kv3_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // Tiny L2 (2 MiB = 2 pages) + L3 NVMe (4 MiB = 4 pages) to force deterministic L2->L3 demotion!
        let mut store = TieredKvStore::new(0, 4, 2, Some(&dir), 4);
        let k1 = PrefixHash128::from_tokens(&[1, 2, 3, 4]);
        let k2 = PrefixHash128::from_tokens(&[5, 6, 7, 8]);
        let k3 = PrefixHash128::from_tokens(&[9, 10, 11, 12]);
        let p1 = vec![0xA1u8; 600_000];
        let p2 = vec![0xB2u8; 700_000];
        let p3 = vec![0xC3u8; 800_000];

        store.put(k1, 1024, &p1).unwrap();
        store.put(k2, 2048, &p2).unwrap();
        // Touch k2 so it stays hotter than k1
        let (t2, s2, d2) = store.get(k2).unwrap();
        assert_eq!((t2, s2), (KvTier::L2RamSlab, 2048));
        assert_eq!(d2, p2);

        // Inserting k3 overflows L2 (2 pages) -> demotes cold k1 to L3 NVMe!
        store.put(k3, 4096, &p3).unwrap();
        let st = store.telemetry();
        assert_eq!(st.l2_entries, 2);
        assert_eq!(st.l3_entries, 1);
        assert_eq!(st.l2_to_l3_demotions, 1);

        // k1 must still hit cleanly from L3 with bit-exact payload!
        let (t1, s1, d1) = store.get(k1).unwrap();
        assert_eq!((t1, s1), (KvTier::L3NvmeDirect, 1024));
        assert_eq!(d1, p1);
        assert_eq!(store.telemetry().l3_hits, 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tiered_kv_l3_crash_recovery_identity_and_checksum_guard() {
        let dir = std::env::temp_dir().join(format!("wenfeng_kv3_persist_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let id_a = [0x42u8; 32];
        let id_b = [0x99u8; 32];
        let k1 = PrefixHash128::from_tokens(&[10, 20, 30, 40]);
        let k2 = PrefixHash128::from_tokens(&[50, 60, 70, 80]);
        let p1 = vec![0x5Au8; 650_000];
        let p2 = vec![0x6Bu8; 700_000];

        // Boot 1: fill L2 (1 page) and force k1 onto L3 NVMe; drop without graceful flush (simulates SIGKILL).
        {
            let mut s1 = TieredKvStore::new_with_identity(0, 4, 1, Some(&dir), 4, id_a);
            s1.put(k1, 2048, &p1).unwrap();
            s1.put(k2, 4096, &p2).unwrap();
            assert_eq!(s1.telemetry().l3_entries, 1);
        }

        // Boot 2 with DIFFERENT identity digest -> must reject stale index cleanly!
        {
            let mut s_diff = TieredKvStore::new_with_identity(0, 4, 1, Some(&dir), 4, id_b);
            assert_eq!(s_diff.telemetry().l3_entries, 0);
            assert!(s_diff.get(k1).is_none());
        }

        // Boot 3 with MATCHING identity digest -> restores k1 bit-identically from NVMe!
        {
            let mut s2 = TieredKvStore::new_with_identity(0, 4, 1, Some(&dir), 4, id_a);
            assert_eq!(s2.telemetry().l3_entries, 1);
            let (tier, seq, got) = s2.get(k1).expect("k1 must restore after restart");
            assert_eq!(tier, KvTier::L3NvmeDirect);
            assert_eq!(seq, 2048);
            assert_eq!(got, p1);
        }

        // Corrupt the L3 slab on disk -> fail-closed checksum guard must drop entry and return None!
        {
            let slab_path = dir.join("wenfeng_kv_l3_rank0.slab");
            let mut f = OpenOptions::new().read(true).write(true).open(&slab_path).unwrap();
            f.seek(SeekFrom::Start(128)).unwrap();
            f.write_all(&[0xFF, 0x00, 0xEE, 0x11]).unwrap();
            let mut s3 = TieredKvStore::new_with_identity(0, 4, 1, Some(&dir), 4, id_a);
            assert!(s3.get(k1).is_none(), "corrupted slab must fail closed");
            assert_eq!(s3.telemetry().l3_entries, 0);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tiered_kv_remove_l2_and_l3_on_overwrite() {
        let dir = std::env::temp_dir().join(format!("wenfeng_kv3_remove_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let id = [0x33u8; 32];
        let snap_key = PrefixHash128::from_tokens(
            &"ckpt-overwrite".bytes().map(|b| b as i32).collect::<Vec<_>>(),
        );
        let other_key = PrefixHash128::from_tokens(&[7, 8, 9, 10]);

        // 1. L2 entry removal (simulating 100K snapshot overwritten by 600K snapshot > L2 budget)
        let mut store = TieredKvStore::new_with_identity(0, 4, 1, Some(&dir), 4, id);
        let small_blob = vec![0x11u8; 100_000];
        store.put(snap_key, 100_000, &small_blob).unwrap();
        assert_eq!(store.telemetry().l2_entries, 1);
        assert_eq!(store.telemetry().l2_used_pages, 1);

        // Overwrite > L2 cap: caller removes old key instead of leaving stale 100K entry cached
        assert!(store.remove(snap_key));
        assert!(!store.remove(snap_key), "second remove must return false");
        assert!(store.get(snap_key).is_none());
        assert_eq!(store.telemetry().l2_entries, 0);
        assert_eq!(store.telemetry().l2_used_pages, 0);

        // Freed L2 page is immediately reusable
        store.put(other_key, 50_000, &vec![0x22u8; 50_000]).unwrap();
        assert_eq!(store.telemetry().l2_entries, 1);

        // 2. L3 NVMe entry removal + persisted WFPX0001 index invalidation across restart
        store.put(snap_key, 128_000, &small_blob).unwrap(); // demotes other_key to L3
        store.put(PrefixHash128::from_tokens(&[11, 12]), 10_000, &vec![0x44u8; 10_000]).unwrap();
        // Ensure snap_key was demoted to L3 (or demote via one more put if needed)
        if store.telemetry().l3_entries < 2 {
            store.put(PrefixHash128::from_tokens(&[13, 14]), 10_000, &vec![0x55u8; 10_000]).unwrap();
        }
        assert!(store.remove(snap_key));
        assert!(store.get(snap_key).is_none());
        drop(store);

        // Restart from disk: removed L3 entry must stay gone (not resurrected by WFPX0001 index!)
        let mut reopened = TieredKvStore::new_with_identity(0, 4, 1, Some(&dir), 4, id);
        assert!(reopened.get(snap_key).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_clear_l2_ram_preserves_table_len_and_allows_subsequent_put() {
        let mut store = TieredKvStore::new(0, 4, 2, None, 0);
        let k1 = PrefixHash128::from_tokens(&[1, 2, 3, 4]);
        let k2 = PrefixHash128::from_tokens(&[5, 6, 7, 8]);
        let payload = vec![0xABu8; 64_000];
        store.put(k1, 128, &payload).expect("initial put");
        assert_eq!(store.telemetry().l2_entries, 1);

        let _ = store.clear_l2_ram();
        assert_eq!(store.telemetry().l2_entries, 0);
        assert!(store.get(k1).is_none());

        // Subsequent put after clear_l2_ram must succeed cleanly (no index-out-of-bounds panic!)
        store.put(k2, 256, &payload).expect("put after clear_l2_ram");
        assert_eq!(store.telemetry().l2_entries, 1);
        let (_, seq, got) = store.get(k2).expect("get after clear_l2_ram");
        assert_eq!(seq, 256);
        assert_eq!(got, payload);
    }

    // clear_l2_ram must keep telemetry stats in sync and
    // not truncate the reclaimed-MiB report (div_ceil, not floor).
    #[test]
    fn test_clear_l2_ram_updates_stats_and_reports_mib() {
        let dir = std::env::temp_dir().join(format!("wenfeng_kv_clear_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        // L2 = 2 pages (2 MiB), L3 = 4 pages; two entries each take one L2 page.
        let mut store = TieredKvStore::new(0, 4, 2, Some(&dir), 4);
        let k1 = PrefixHash128::from_tokens(&[1, 2, 3, 4]);
        let k2 = PrefixHash128::from_tokens(&[5, 6, 7, 8]);
        let k3 = PrefixHash128::from_tokens(&[9, 10, 11, 12]);
        store.put(k1, 1024, &[0xA1u8; 600_000]).unwrap();
        store.put(k2, 2048, &[0xB2u8; 700_000]).unwrap();
        let st = store.telemetry();
        assert_eq!(st.l2_entries, 2);
        assert_eq!(st.l2_used_pages, 2);

        let freed_mib = store.clear_l2_ram();
        assert_eq!(freed_mib, 2, "two allocated 1 MiB slabs must report 2 MiB");
        let st = store.telemetry();
        assert_eq!(st.l2_entries, 0, "stats.l2_entries must not go stale after clear");
        assert_eq!(st.l2_used_pages, 0);

        // Store must remain fully usable after the reclaim (pages re-registered).
        store.put(k3, 4096, &[0xC3u8; 800_000]).unwrap();
        let st = store.telemetry();
        assert_eq!(st.l2_entries, 1);
        let (tier, _seq, got) = store.get(k3).expect("post-clear put must roundtrip");
        assert_eq!(tier, KvTier::L2RamSlab);
        assert_eq!(got.len(), 800_000);

        let _ = fs::remove_dir_all(&dir);
    }
}
