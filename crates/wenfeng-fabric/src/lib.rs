//! `wenfeng-fabric`: Lockless ConnectX-7 Thread Domain (`ibv_alloc_td` + `ibv_create_qp_ex`)
//! RoCEv2 Ring4 transport supporting both 4-HCA switchless Ring4 and 2-HCA/1-HCA switched dual-rail fabrics,
//! 4-node AllReduce/AllGather/2-hop Bcast & HCA probe.

use std::collections::HashSet;
use std::ffi::CString;

/// Detected logical-to-physical HCA topology for a 4-node Ring4 session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FabricTopology {
    /// Four distinct HCAs per node (switchless 4-HCA Ring4).
    Switchless4Hca,
    /// Two active HCAs reused across CW (`next`) and CCW (`prev`) over a RoCEv2 switch.
    SwitchedDualRail2Hca,
    /// Single active HCA shared across all 4 logical ring links over a RoCEv2 switch.
    SwitchedSingleHca,
    /// Custom partial HCA sharing (`unique_hcas` in 2..=3).
    CustomShared { unique_hcas: usize },
}

impl FabricTopology {
    pub fn label(self) -> &'static str {
        match self {
            Self::Switchless4Hca => "ring4-4hca-switchless",
            Self::SwitchedDualRail2Hca => "switched-dual-rail-2hca",
            Self::SwitchedSingleHca => "switched-single-hca",
            Self::CustomShared { .. } => "switched-shared-hca",
        }
    }

    pub fn unique_hcas(self) -> usize {
        match self {
            Self::Switchless4Hca => 4,
            Self::SwitchedDualRail2Hca => 2,
            Self::SwitchedSingleHca => 1,
            Self::CustomShared { unique_hcas } => unique_hcas,
        }
    }
}

/// Parses a strict comma-separated HCA pair (`hca0,hca1`).
pub fn parse_hca_pair(s: &str) -> Result<(String, String), String> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    if parts.len() != 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(format!("expected HCA pair 'hca0,hca1', got '{s}'"));
    }
    Ok((parts[0].to_string(), parts[1].to_string()))
}

/// Parses a switched-fabric `--rails` shorthand (`hca0,hca1` for dual-rail or `hca0` for single-rail),
/// returning identical `(next, prev)` pairs so CW and CCW share the same physical HCA(s).
pub fn parse_rails_spec(s: &str) -> Result<((String, String), (String, String)), String> {
    let parts: Vec<&str> = s.split(',').map(str::trim).collect();
    match parts.as_slice() {
        [a] if !a.is_empty() => {
            let pair = ((*a).to_string(), (*a).to_string());
            Ok((pair.clone(), pair))
        }
        [a, b] if !a.is_empty() && !b.is_empty() => {
            let pair = ((*a).to_string(), (*b).to_string());
            Ok((pair.clone(), pair))
        }
        _ => Err(format!(
            "expected '--rails hca0,hca1' (dual-rail) or '--rails hca0' (single-rail), got '{s}'"
        )),
    }
}

/// Classifies the physical HCA topology from `(next, prev)` device names.
pub fn detect_fabric_topology(next: (&str, &str), prev: (&str, &str)) -> FabricTopology {
    let mut uniq = HashSet::with_capacity(4);
    uniq.insert(next.0);
    uniq.insert(next.1);
    uniq.insert(prev.0);
    uniq.insert(prev.1);
    match uniq.len() {
        4 => FabricTopology::Switchless4Hca,
        1 => FabricTopology::SwitchedSingleHca,
        2 if next.0 != next.1 && prev.0 != prev.1 => FabricTopology::SwitchedDualRail2Hca,
        n => FabricTopology::CustomShared { unique_hcas: n },
    }
}

/// Builds a concise CLI topology hint from probed local HCAs (for `wenfeng probe`).
/// Prefers HCAs that completed RoCEv2 GID loopback (`loopback_post_us >= 0.0`) so dual-port
/// multi-PF ConnectX-7 cards (where unconfigured sibling PFs still report `active=1`) accurately
/// report 2-HCA switched dual-rail topologies.
pub fn suggest_cli_topology(reports: &[WenfengHcaReport]) -> Option<String> {
    let routable: Vec<String> = reports
        .iter()
        .filter(|r| r.active != 0 && r.loopback_post_us >= 0.0)
        .map(WenfengHcaReport::name)
        .filter(|n| !n.is_empty())
        .collect();
    let active: Vec<String> = if !routable.is_empty() {
        routable
    } else {
        reports
            .iter()
            .filter(|r| r.active != 0)
            .map(WenfengHcaReport::name)
            .filter(|n| !n.is_empty())
            .collect()
    };
    match active.as_slice() {
        [a] => Some(format!(
            "Detected 1 routable HCA (switched single-rail RoCEv2): --rails {a}"
        )),
        [a, b] => Some(format!(
            "Detected 2 routable HCAs (switched dual-rail RoCEv2): --rails {a},{b} (equivalent to --next {a},{b} --prev {a},{b})"
        )),
        [a, b, c, d] => Some(format!(
            "Detected 4 routable HCAs (switchless 4-HCA Ring4): --next {b},{d} --prev {a},{c} (adjust to match cabling)"
        )),
        _ => None,
    }
}

#[repr(C)]
#[derive(Debug, Clone)]
pub struct WenfengHcaReport {
    pub dev_name: [u8; 64],
    pub active: i32,
    pub mtu_bytes: i32,
    pub link_speed_gbps: i32,
    pub td_supported: i32,
    pub max_inline_data: i32,
    pub loopback_post_us: f64,
}

impl Default for WenfengHcaReport {
    fn default() -> Self {
        Self {
            dev_name: [0u8; 64],
            active: 0,
            mtu_bytes: 0,
            link_speed_gbps: 0,
            td_supported: 0,
            max_inline_data: 0,
            loopback_post_us: -1.0,
        }
    }
}

impl WenfengHcaReport {
    pub fn name(&self) -> String {
        let nul = self.dev_name.iter().position(|&b| b == 0).unwrap_or(64);
        String::from_utf8_lossy(&self.dev_name[..nul]).into_owned()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Default)]
pub struct WenfengRing4BenchResult {
    pub ok: i32,
    pub rank: i32,
    pub verified: i32,
    pub ar_10k_us: f64,
    pub ar_10k_bidir_us: f64,
    pub ar_10k_inline_us: f64,
    pub ar_80k_us: f64,
    pub ar_320k_us: f64,
    pub ag_16m_ms: f64,
    pub ag_16m_gbps: f64,
    pub ag_16m_bidir_ms: f64,
    pub ag_16m_bidir_gbps: f64,
    pub bcast_10k_us: f64,
}

#[cfg(target_os = "linux")]
extern "C" {
    fn wenfeng_cx7_probe_hcas(out: *mut WenfengHcaReport, max_out: i32, gid_index: i32) -> i32;
    fn wenfeng_run_ring4_bench(
        rank: i32,
        head_ip: *const std::os::raw::c_char,
        port: i32,
        gid_index: i32,
        next0: *const std::os::raw::c_char,
        next1: *const std::os::raw::c_char,
        prev0: *const std::os::raw::c_char,
        prev1: *const std::os::raw::c_char,
        out: *mut WenfengRing4BenchResult,
    ) -> i32;
    fn wenfeng_ring4_open(
        rank: i32,
        head_ip: *const std::os::raw::c_char,
        port: i32,
        gid_index: i32,
        next0: *const std::os::raw::c_char,
        next1: *const std::os::raw::c_char,
        prev0: *const std::os::raw::c_char,
        prev1: *const std::os::raw::c_char,
    ) -> *mut std::ffi::c_void;
    fn wenfeng_ring4_data_ptr(handle: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    fn wenfeng_ring4_data_bytes(handle: *mut std::ffi::c_void) -> usize;
    fn wenfeng_ring4_allreduce_inplace_f32(handle: *mut std::ffi::c_void, n_floats: usize) -> i32;
    fn wenfeng_ring4_allreduce_inplace_bf16(handle: *mut std::ffi::c_void, n_elems: usize) -> i32;
    fn wenfeng_ring4_allgather4_bf16(handle: *mut std::ffi::c_void, n_elems: usize, buf_idx: i32) -> i32;
    fn wenfeng_ring4_mailbox_serve_ag4(handle: *mut std::ffi::c_void, n_ops: i32) -> i32;
    fn wenfeng_pin_fast_cpu(core_id: i32) -> i32;
    fn wenfeng_ring4_allreduce_f32(handle: *mut std::ffi::c_void, buf: *mut f32, n_floats: usize) -> i32;
    fn wenfeng_ring4_bcast_cmd(handle: *mut std::ffi::c_void, buf: *mut u8, nbytes: usize) -> i32;
    fn wenfeng_ring4_peer_alive(handle: *mut std::ffi::c_void, rank: i32) -> i32;
    fn wenfeng_ring4_bcast_bytes(handle: *mut std::ffi::c_void, buf: *mut u8, nbytes: usize) -> i32;
    fn wenfeng_ring4_scatter_bytes(
        handle: *mut std::ffi::c_void,
        send_4x: *const u8,
        recv_buf: *mut u8,
        per_rank_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_allgather_bytes(
        handle: *mut std::ffi::c_void,
        send_ptr: *const u8,
        recv_4x_ptr: *mut u8,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_allgather_inplace_bytes(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_reducescatter_inplace_bf16(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        total_elems: usize,
    ) -> i32;
    fn wenfeng_ring4_alltoall_inplace(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_alltoall_zerocopy(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_bcast_from_rank_inplace(
        handle: *mut std::ffi::c_void,
        src_rank: i32,
        byte_off: usize,
        nbytes: usize,
    ) -> i32;
    fn wenfeng_ring4_async_allgather_inplace(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_async_reducescatter_inplace_bf16(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        total_elems: usize,
    ) -> i32;
    fn wenfeng_ring4_async_alltoall_zerocopy(
        handle: *mut std::ffi::c_void,
        byte_off: usize,
        chunk_bytes: usize,
    ) -> i32;
    fn wenfeng_ring4_async_wait(handle: *mut std::ffi::c_void) -> i32;
    fn wenfeng_ring4_barrier(handle: *mut std::ffi::c_void) -> i32;
    fn wenfeng_ring4_close(handle: *mut std::ffi::c_void);
}

pub fn pin_fast_cpu(core_id: i32) -> i32 {
    #[cfg(target_os = "linux")]
    unsafe { wenfeng_pin_fast_cpu(core_id) }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = core_id;
        0
    }
}

pub fn probe_local_hcas(gid_index: i32) -> Vec<WenfengHcaReport> {
    #[cfg(target_os = "linux")]
    {
        let mut buf = vec![WenfengHcaReport::default(); 16];
        let n = unsafe { wenfeng_cx7_probe_hcas(buf.as_mut_ptr(), 16, gid_index) };
        if n > 0 {
            buf.truncate(n as usize);
            buf
        } else {
            Vec::new()
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = gid_index;
        Vec::new()
    }
}

pub fn run_ring4_bench(
    rank: i32,
    head_ip: &str,
    port: i32,
    gid_index: i32,
    next: (&str, &str),
    prev: (&str, &str),
) -> Result<WenfengRing4BenchResult, i32> {
    #[cfg(target_os = "linux")]
    {
        let c_head = CString::new(head_ip).map_err(|_| -100)?;
        let c_n0 = CString::new(next.0).map_err(|_| -101)?;
        let c_n1 = CString::new(next.1).map_err(|_| -102)?;
        let c_p0 = CString::new(prev.0).map_err(|_| -103)?;
        let c_p1 = CString::new(prev.1).map_err(|_| -104)?;
        let mut res = WenfengRing4BenchResult::default();
        let rc = unsafe {
            wenfeng_run_ring4_bench(
                rank,
                c_head.as_ptr(),
                port,
                gid_index,
                c_n0.as_ptr(),
                c_n1.as_ptr(),
                c_p0.as_ptr(),
                c_p1.as_ptr(),
                &mut res,
            )
        };
        if rc == 0 && res.ok == 1 {
            Ok(res)
        } else {
            Err(rc)
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (rank, head_ip, port, gid_index, next, prev);
        Err(-99)
    }
}

pub struct Ring4Session {
    #[cfg(target_os = "linux")]
    handle: *mut std::ffi::c_void,
    pub rank: i32,
}

impl Ring4Session {
    pub fn open(
        rank: i32,
        head_ip: &str,
        port: i32,
        gid_index: i32,
        next: (&str, &str),
        prev: (&str, &str),
    ) -> Result<Self, i32> {
        #[cfg(target_os = "linux")]
        {
            let c_head = CString::new(head_ip).map_err(|_| -100)?;
            let c_n0 = CString::new(next.0).map_err(|_| -101)?;
            let c_n1 = CString::new(next.1).map_err(|_| -102)?;
            let c_p0 = CString::new(prev.0).map_err(|_| -103)?;
            let c_p1 = CString::new(prev.1).map_err(|_| -104)?;
            let h = unsafe {
                wenfeng_ring4_open(
                    rank, c_head.as_ptr(), port, gid_index,
                    c_n0.as_ptr(), c_n1.as_ptr(), c_p0.as_ptr(), c_p1.as_ptr(),
                )
            };
            if h.is_null() { Err(-1) } else { Ok(Self { handle: h, rank }) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (rank, head_ip, port, gid_index, next, prev);
            Err(-99)
        }
    }

    pub fn data_ptr(&self) -> *mut std::ffi::c_void {
        #[cfg(target_os = "linux")]
        unsafe { wenfeng_ring4_data_ptr(self.handle) }
        #[cfg(not(target_os = "linux"))]
        std::ptr::null_mut()
    }

    pub fn data_bytes(&self) -> usize {
        #[cfg(target_os = "linux")]
        unsafe { wenfeng_ring4_data_bytes(self.handle) }
        #[cfg(not(target_os = "linux"))]
        0
    }

    /// Non-blocking liveness of a peer rank's
    /// rendezvous TCP fd. 1 = alive, 0 = closed/errored, -1 = invalid rank/handle. Meaningful
    /// on the head (rank 0), which holds one fd per worker; other ranks hold only the head fd.
    pub fn peer_alive(&self, rank: i32) -> i32 {
        #[cfg(target_os = "linux")]
        {
            unsafe { wenfeng_ring4_peer_alive(self.handle, rank) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = rank;
            1
        }
    }

    pub fn allreduce_inplace_f32(&mut self, n_floats: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allreduce_inplace_f32(self.handle, n_floats) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = n_floats;
            Err(-99)
        }
    }

    pub fn allreduce_inplace_bf16(&mut self, n_elems: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allreduce_inplace_bf16(self.handle, n_elems) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = n_elems;
            Err(-99)
        }
    }

    pub fn allgather4_bf16(&mut self, n_elems: usize, buf_idx: i32) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allgather4_bf16(self.handle, n_elems, buf_idx) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (n_elems, buf_idx);
            Err(-99)
        }
    }

    pub fn mailbox_serve_ag4(&mut self, n_ops: i32) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_mailbox_serve_ag4(self.handle, n_ops) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = n_ops;
            Err(-99)
        }
    }

    pub fn allreduce_f32(&mut self, buf: &mut [f32]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allreduce_f32(self.handle, buf.as_mut_ptr(), buf.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buf;
            Err(-99)
        }
    }

    /// Zero-CPU blocking command broadcast over TCP_NODELAY control plane (never times out when idle!).
    pub fn bcast_cmd(&mut self, buf: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_bcast_cmd(self.handle, buf.as_mut_ptr(), buf.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buf;
            Err(-99)
        }
    }

    pub fn bcast_bytes(&mut self, buf: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_bcast_bytes(self.handle, buf.as_mut_ptr(), buf.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = buf;
            Err(-99)
        }
    }

    /// Native 200GbE 4-rail 2-hop RDMA scatter (Rank 0 sends only each worker's 1/4 shard, <= 64 MiB/rank).
    pub fn scatter_bytes(&mut self, send_4x: Option<&[u8]>, recv: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let sp = send_4x.map_or(std::ptr::null(), |s| s.as_ptr());
            if let Some(s) = send_4x {
                if s.len() < recv.len() * 4 {
                    return Err(-2);
                }
            }
            let rc = unsafe { wenfeng_ring4_scatter_bytes(self.handle, sp, recv.as_mut_ptr(), recv.len()) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (send_4x, recv);
            Err(-99)
        }
    }

    pub fn allgather_bytes(&mut self, send: &[u8], recv_4x: &mut [u8]) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            if recv_4x.len() < send.len() * 4 { return Err(-2); }
            let rc = unsafe {
                wenfeng_ring4_allgather_bytes(self.handle, send.as_ptr(), recv_4x.as_mut_ptr(), send.len())
            };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (send, recv_4x);
            Err(-99)
        }
    }

    pub fn allgather_inplace_bytes(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_allgather_inplace_bytes(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn reducescatter_inplace_bf16(&mut self, byte_off: usize, total_elems: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_reducescatter_inplace_bf16(self.handle, byte_off, total_elems) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, total_elems);
            Err(-99)
        }
    }

    pub fn alltoall_inplace(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_alltoall_inplace(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn alltoall_zerocopy(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_alltoall_zerocopy(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn bcast_from_rank_inplace(&mut self, src_rank: i32, byte_off: usize, nbytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_bcast_from_rank_inplace(self.handle, src_rank, byte_off, nbytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (src_rank, byte_off, nbytes);
            Err(-99)
        }
    }

    pub fn async_allgather_inplace(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_allgather_inplace(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn async_reducescatter_inplace_bf16(&mut self, byte_off: usize, total_elems: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_reducescatter_inplace_bf16(self.handle, byte_off, total_elems) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, total_elems);
            Err(-99)
        }
    }

    pub fn async_alltoall_zerocopy(&mut self, byte_off: usize, chunk_bytes: usize) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_alltoall_zerocopy(self.handle, byte_off, chunk_bytes) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (byte_off, chunk_bytes);
            Err(-99)
        }
    }

    pub fn async_wait(&mut self) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_async_wait(self.handle) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(-99)
        }
    }

    pub fn barrier(&mut self) -> Result<(), i32> {
        #[cfg(target_os = "linux")]
        {
            let rc = unsafe { wenfeng_ring4_barrier(self.handle) };
            if rc == 0 { Ok(()) } else { Err(rc) }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(-99)
        }
    }
}

impl Drop for Ring4Session {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe { wenfeng_ring4_close(self.handle); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_report(name: &str, active: i32, loopback_post_us: f64) -> WenfengHcaReport {
        let mut r = WenfengHcaReport {
            active,
            mtu_bytes: 4096,
            link_speed_gbps: 100,
            td_supported: 1,
            max_inline_data: 924,
            loopback_post_us,
            ..Default::default()
        };
        let nb = name.as_bytes();
        let n = nb.len().min(r.dev_name.len() - 1);
        r.dev_name[..n].copy_from_slice(&nb[..n]);
        r
    }

    #[test]
    fn test_parse_rails_spec_and_topology_detection() {
        let (next, prev) = parse_rails_spec("rocep1s0f0,roceP2p1s0f1").unwrap();
        assert_eq!(next, ("rocep1s0f0".to_string(), "roceP2p1s0f1".to_string()));
        assert_eq!(prev, next);
        assert_eq!(
            detect_fabric_topology((&next.0, &next.1), (&prev.0, &prev.1)),
            FabricTopology::SwitchedDualRail2Hca
        );
        assert_eq!(
            detect_fabric_topology((&next.0, &next.1), (&prev.0, &prev.1)).unique_hcas(),
            2
        );

        let (sn, sp) = parse_rails_spec("rocep1s0f0").unwrap();
        assert_eq!(sn, ("rocep1s0f0".to_string(), "rocep1s0f0".to_string()));
        assert_eq!(
            detect_fabric_topology((&sn.0, &sn.1), (&sp.0, &sp.1)),
            FabricTopology::SwitchedSingleHca
        );

        assert_eq!(
            detect_fabric_topology(
                ("rocep1s0f1", "roceP2p1s0f1"),
                ("rocep1s0f0", "roceP2p1s0f0")
            ),
            FabricTopology::Switchless4Hca
        );

        assert!(parse_rails_spec("").is_err());
        assert!(parse_rails_spec("a,b,c").is_err());
        assert!(parse_hca_pair("a").is_err());
    }

    #[test]
    fn test_probe_topology_hint_for_switched_dual_rail() {
        // Multi-PF dual-port CX-7: all 4 PFs report active=1, only 2 have RoCEv2 GID loopback
        let reps = vec![
            mk_report("rocep1s0f0", 1, 1.5),
            mk_report("rocep1s0f1", 1, -1.0),
            mk_report("roceP2p1s0f0", 1, -1.0),
            mk_report("roceP2p1s0f1", 1, 1.6),
        ];
        let hint = suggest_cli_topology(&reps).expect("2-HCA hint");
        assert!(hint.contains("switched dual-rail RoCEv2"));
        assert!(hint.contains("--rails rocep1s0f0,roceP2p1s0f1"));

        // Switchless 4-HCA Ring4: all 4 PFs active & routable
        let reps4 = vec![
            mk_report("rocep1s0f0", 1, 1.4),
            mk_report("rocep1s0f1", 1, 1.4),
            mk_report("roceP2p1s0f0", 1, 1.5),
            mk_report("roceP2p1s0f1", 1, 1.5),
        ];
        let hint4 = suggest_cli_topology(&reps4).expect("4-HCA hint");
        assert!(hint4.contains("switchless 4-HCA Ring4"));
    }
}
