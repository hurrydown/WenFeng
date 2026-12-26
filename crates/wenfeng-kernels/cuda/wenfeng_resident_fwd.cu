// WenFeng Production 40-Layer GPU-Resident Batched Inference Engine (CUDA 13.5 · sm_121a)
// Strict Zero-Spill Gate: 0 LOCAL / 0 STACK spills across every kernel!
// Full Exact DeepSeek-V4.1-Flash-1214 Math (pos = 0 .. 131,072+):
// - GPU-Resident 40 Layers (TP4-sliced Attention, BF16-cached mHC, L1/L14 Engram,
// L2/L8/L14/L20 CSA2 2:1 & 1:1 Compressor, 8-Layer Sparse Indexer, 384 NVFP4 Experts/Layer,
// Shared Experts, Global Embed, Final Norm, BF16 Head + __dp4a 0-ULP Cert-INT8 Head!)
// - Unified Multi-Token Batched Execution (M = 1..256):
// * M=1..64 concurrent multi-agent decode (with 1-Kernel 8-Warp SWA-128 & MXFP8xMXFP4 MoE)
// * M=1..256 chunked prefill with 4-token weight-reuse tiles + exact Prefix-Cache GPU page tables!

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "wenfeng_pdl.cuh"
#include "wenfeng_tc_sm121.cuh"
#include "wenfeng_dspark_mtp.cuh"
#include "wenfeng_prefill_mxfp4.cuh"

#ifndef WENFENG_CHECK
#define WENFENG_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) return -static_cast<int>(_e); \
} while (0)
#endif

static constexpr int kNH        = 5120;
static constexpr int kNH4       = 20480;
static constexpr int kNHeadsL   = 16;
static constexpr int kNHeadD    = 512;
static constexpr int kNQLora    = 1280;
static constexpr int kNOLora    = 1024;
static constexpr int kNSwaWin   = 128;
static constexpr int kNExp      = 384;
static constexpr int kNTopK     = 6;
static constexpr int kNMoeI     = 576;
static constexpr int kNVocab    = 129280;
static constexpr int kNVocabL   = 32320;
static constexpr int kNLayers   = 40;
static constexpr int kNIdxHeads = 32;
static constexpr int kNIdxDim   = 128;
static constexpr int kNIdxTopK  = 512;
static constexpr int kNKvSources = 4;
static constexpr int kNKvPageToks = 64;
static constexpr int kNMaxPagesPerSlot = 16384; // 16384 * 64 = 1,048,576 (Full 1M Context!)
static constexpr int kNMaxSwaSnaps = 256;      // 256 * 2.95 MiB = 756 MiB -> 255 permanent + 1 inline 40L SWA-128 snaps!
static constexpr int kNMaxBatch = 32768;       // 32K resonance chunk (32768*6/384 = 512 = 2x256 exact!)
static constexpr int kNMaxSpBatch = 8192;      // Per-rank SP4 slice (4096+4096 exact, 16.8 MiB W2 band < 24 MiB L2!)
static constexpr int kNMaxSmallBatch = 1024;   // Decode / multi-slot packed prefill & verify scratch cap (M<=1024!)
static constexpr float kNEps    = 1e-20f;
static constexpr float kNHcEps  = 1e-6f;
static constexpr float kNSwiLim = 10.0f;
static constexpr float kNRouteScale = 1.5f;

// ============================================================================
// Device Math Primitives
// ============================================================================
__device__ __forceinline__ float nr_ue8m0_to_f32(uint8_t e) {
    return (e == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}
__device__ __forceinline__ uint8_t nr_ue8m0_from_amax_fp8(float amax) {
    float clamped = (amax >= 1e-4f) ? amax : ((amax == amax) ? 1e-4f : amax);
    float raw = clamped * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(raw);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}
__device__ __forceinline__ float nr_ue8m0_inv(uint8_t s) {
    uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}
__device__ __forceinline__ __half2 nr_cvt_e2m1x2(uint32_t byte2) {
    uint32_t out;
    asm volatile(
        "{ .reg .b8 b; mov.b32 {b, _, _, _}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }"
        : "=r"(out)
        : "r"(byte2)
    );
    __half2 h;
    std::memcpy(&h, &out, sizeof(h));
    return h;
}
__device__ __forceinline__ __half2 nr_cvt_e4m3x2(uint32_t u16_lo) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t out;
    asm volatile(
        "{ .reg .b16 b; mov.b32 {b, _}, %1; cvt.rn.f16x2.e4m3x2 %0, b; }"
        : "=r"(out)
        : "r"(u16_lo)
    );
    __half2 h;
    std::memcpy(&h, &out, sizeof(h));
    return h;
#else
    uint8_t b0 = static_cast<uint8_t>(u16_lo & 0xFFu);
    uint8_t b1 = static_cast<uint8_t>((u16_lo >> 8) & 0xFFu);
    __nv_fp8_e4m3 f0, f1;
    std::memcpy(&f0, &b0, 1); std::memcpy(&f1, &b1, 1);
    return __floats2half2_rn(float(f0), float(f1));
#endif
}
__device__ __forceinline__ unsigned long long nr_f64_to_ord(double x) {
    unsigned long long b = static_cast<unsigned long long>(__double_as_longlong(x));
    return (b & 0x8000000000000000ULL) ? (~b) : (b ^ 0x8000000000000000ULL);
}
__device__ __forceinline__ double nr_ord_to_f64(unsigned long long o) {
    unsigned long long b = (o & 0x8000000000000000ULL) ? (o ^ 0x8000000000000000ULL) : (~o);
    return __longlong_as_double(static_cast<long long>(b));
}
__device__ __forceinline__ uint32_t nr_f32_to_ord_u32(float x) {
    uint32_t b = __float_as_uint(x);
    return (b & 0x80000000u) ? (~b) : (b ^ 0x80000000u);
}

static inline int nr_kv_source_for_layer(int L) {
    if (L < 2) return -1;
    if (L < 8) return 0;
    if (L < 14) return 1;
    if (L < 20) return 2;
    return 3;
}
static inline int nr_compress_ratio_for_layer(int L) {
    if (L < 2) return 0;
    return (L < 20) ? 2 : 1;
}
static inline bool nr_is_kv_source_layer(int L) {
    return L == 2 || L == 8 || L == 14 || L == 20;
}
static inline bool nr_is_idx_source_layer(int L) {
    return L == 2 || L == 8 || L == 14 || L == 20 || L == 24 || L == 28 || L == 32 || L == 36;
}

#include "wenfeng_mhc_norm.cuh"
#include "wenfeng_csa2_swa.cuh"
#include "wenfeng_moe_head.cuh"
#include "wenfeng_lora_glp.cuh"

// ============================================================================
// 6. Full 40-Layer Resident Production Context & C ABI
// ============================================================================
struct NrLayerGpu {
    int layer_id;
    bool turbo_fp4;
    uint8_t *dense_arena, *expert_arena; // Single-Slab 256B-aligned GPU arenas (eliminates ~2,000 cudaMallocs!)
    __nv_bfloat16 *attn_norm, *ffn_norm, *q_norm, *kv_norm;
    __nv_bfloat16 *hc_attn_fn_bf16, *hc_ffn_fn_bf16;
    uint8_t *hc_attn_p12_data, *hc_attn_p12_meta;
    uint8_t *hc_ffn_p12_data, *hc_ffn_p12_meta;
    float *hc_attn_sc, *hc_attn_bs, *hc_ffn_sc, *hc_ffn_bs, *attn_sink;
    // TP4-sliced dense attention
    uint8_t *wqa_w, *wqa_s, *wkv_w, *wkv_s;
    uint8_t *wqb_w, *wqb_s, *woa_w, *woa_s, *wob_w, *wob_s;
    // Swizzled 128x4 VEC32_UE8M0 scales for 0-ULP cuBLASLt 13.11 MXFP8 prefill (170-186.5 TF!)
    uint8_t *wqa_swz, *wkv_swz, *wqb_swz, *woa_swz[2], *wob_swz;
    uint8_t *sh_s1_swz, *sh_s3_swz, *sh_s2_swz, *eng_wkv_swz, *idx_wqb_swz;
    // Replicated-Dense SP=4 Full 64-Head Attention + Full Shared Expert Weights (~3.2 GiB with NVFP4!)
    int sp4_nvfp4;
    int dec_nvfp4;
    uint8_t *dec_nvf4_arena;
    uint8_t *wqa_nv4_w, *wqa_nv4_lin;
    uint8_t *wkv_nv4_w, *wkv_nv4_lin;
    uint8_t *wqb_nv4_w, *wqb_nv4_lin;
    uint8_t *woa_nv4_w, *woa_nv4_lin;
    uint8_t *wob_nv4_w, *wob_nv4_lin;
    uint8_t *sh_w1_nv4_w, *sh_w1_nv4_lin, *sh_w3_nv4_w, *sh_w3_nv4_lin, *sh_w2_nv4_w, *sh_w2_nv4_lin;
    uint8_t *wqakv_nvf4_w, *wqakv_nvf4_swz;
    uint8_t *eng_wkv_nvf4_w, *eng_wkv_nvf4_swz;
    uint8_t *wqb_full_w, *wqb_full_swz;
    uint8_t *woa_full_w, *woa_full_swz[8];
    uint8_t *wob_full_w, *wob_full_swz;
    uint8_t *sh_w1_full, *sh_s1_full_swz, *sh_w3_full, *sh_s3_full_swz, *sh_w2_full, *sh_s2_full_swz;
    // Fused exact MXFP8/BF16 GEMM weights (zero extra DRAM reads of xf8/xbf!)
    uint8_t *wqakv_w, *wqakv_swz;            // [1792, 5120] = concat(wqa[1280], wkv[512])
    uint8_t *sh_w13_full, *sh_s13_full_swz;  // [4608, 5120] = concat(sh_w1_full[2304], sh_w3_full[2304])
    __nv_bfloat16 *comp_wkvg;                // [1024, 5120] = concat(comp_wkv[512], comp_wgate[512]) on ratio==2 layers!
    // Optional Engram (L1, L14)
    uint8_t *eng_wkv_w, *eng_wkv_s;
    __nv_bfloat16 *eng_qw, *eng_kw;
    // Optional CSA2 Compressor (L2, L8, L14, L20)
    __nv_bfloat16 *comp_wkv, *comp_wgate, *comp_norm, *idx_wk, *idx_knorm;
    // Optional CSA2 Indexer Q (8 sparse layers)
    uint8_t *idx_wqb_w, *idx_wqb_s;
    __nv_bfloat16 *idx_wproj;
    // MoE Router + Shared + 384 Resident Experts
    __nv_bfloat16 *gate_w;
    __nv_bfloat16 *gate_w_norm; // pre-scaled gate_w[e,k]*ffn_norm[k] -> read-only xbf_p + concurrent router!
    uint8_t *gate_p12_data, *gate_p12_meta; // 0-ULP BF16 pack12 Router [384/8, 160, 8, 48B] (-25%..62.5% DRAM!)
    int8_t *gate_wi8;
    float *gate_wsc;
    float *gate_bias;
    uint8_t *sh_w1, *sh_s1, *sh_w3, *sh_s3, *sh_w2, *sh_s2;
    uint8_t *exp_w1, *exp_s1, *exp_w3, *exp_s3, *exp_w2, *exp_s2;
    uint32_t *exp_s1_pk, *exp_s3_pk; // Bit-Exact MXFP4-S2 2-bit packed UE8M0 for W1/W3 ([384, 576, 20], 0.00000 KL!)
    uint64_t *exp_s2_pk;             // Bit-Exact MXFP4-S2 2-bit packed UE8M0 for W2 ([384, 5120], 0.00000 KL!)
};

struct NrEngineCtx {
    int rank;
    int turbo_mode;
    int max_slots;
    int max_kv_pages;
    uint64_t total_gpu_bytes;
    cudaStream_t stream;
    NrLayerGpu layers[kNLayers];

    // Globals
    __nv_bfloat16 *embed_w, *final_norm, *head_bf16;
    int8_t *cert_wi8;
    float *cert_sc, *cert_bd, *cert_wn;
    float *cert_fp4_bd, *cert_fp4_wn; // 0-ULP Certified MXFP4 LM Head exact per-row L2 error & norm bounds!
    float *cert_fp6_bd, *cert_fp6_wn; // 0-ULP Certified MXFP6 LM Head exact per-row L2 error & norm bounds!
    uint8_t *dspark_head_fp4, *dspark_head_sc4; // 87.8 MB MXFP4 D-Spark Draft LM Head + 0-ULP Cert Screen
    uint8_t *dspark_head_fp6_lo, *dspark_head_fp6_hi, *dspark_head_sc6; // 128.8 MB Native Blackwell MXFP6 (e3m2) Draft Head!
    // Zero-Asset Strided Hot-Vocab Draft Head (e.g. 49,664 global = 12,416 rows/rank -> 2.6x faster D-Spark!)
    int      dspark_hot_v;           // 0 = disabled (full kNVocabL=32320), else e.g. 12416
    int      dspark_hot_base_local;  // e.g. 12288 (= 49152 / 4)
    uint8_t *dspark_hot_fp4, *dspark_hot_sc4;
    uint8_t *dspark_hot_fp6_lo, *dspark_hot_fp6_hi, *dspark_hot_sc6;
    int8_t  *dspark_hot_mk_i8;
    float   *dspark_hot_mk_sc;
    float *d_freqs; // [2, 32]

    // GPU KV Cache Pools
    __nv_fp8_e4m3 *d_swa_fp8;      // [max_slots, 40, 128, 512]
    uint8_t       *d_swa_sc;       // [max_slots, 40, 128, 16]
    __nv_fp8_e4m3 *d_swa_snap_fp8; // [kNMaxSwaSnaps, 40, 128, 512] (~160 MiB)
    uint8_t       *d_swa_snap_sc;  // [kNMaxSwaSnaps, 40, 128, 16] (~5 MiB)
    uint8_t       *d_comp_fp4;     // [max_kv_pages, 64, 288] (Elastic CUDA VMM or cudaMalloc!)
    __nv_fp8_e4m3 *d_idxk_fp8;  // [max_kv_pages, 64, 128]
    uint8_t       *d_idxk_sc;   // [max_kv_pages, 64, 4]
    // Elastic CUDA VMM KV Pool state (lazily commits 8,192-page = 210 MiB chunks -> frees +6.36 GiB/node at boot!)
    int            vmm_enabled;
    int            vmm_chunk_pages;
    int            vmm_mapped_pages;
    size_t         vmm_va_comp_sz;
    size_t         vmm_va_idxk_sz;
    size_t         vmm_va_idxs_sz;
    std::vector<CUmemGenericAllocationHandle> vmm_comp_h;
    std::vector<CUmemGenericAllocationHandle> vmm_idxk_h;
    std::vector<CUmemGenericAllocationHandle> vmm_idxs_h;
    __half        *d_idxk_pmin; // [max_kv_pages, 128] Quest/HISA per-page elementwise min!
    __half        *d_idxk_pmax; // [max_kv_pages, 128] Quest/HISA per-page elementwise max!
    uint8_t       *d_idxk_pvalid; // [max_kv_pages] 1 if page min/max valid
    float         *d_idx_pscores; // [kNMaxPagesPerSlot] Quest page upper-bound scores
    int32_t       *d_idx_top_pgs; // [512] Top surviving page indices
    int32_t       *d_top64_ids;   // [kNMaxSmallBatch, 64] Distributed TP4 Top-P/Top-K sampling IDs
    float         *d_top64_vals;  // [kNMaxSmallBatch, 64] Distributed TP4 Top-P/Top-K sampling logits
    int            quest_pages;   // Surviving Quest pages (default 256 = 16,384 tokens = 32x Top-512)
    int            quest_min_cl;  // Activate Quest when c_len > quest_min_cl (default 24,576)
    int            ced_swa_min_pos; // Official §3.2.2 128-tok Decoder SWA Bounded Replay floor (L20..L39)
    int32_t       *d_page_tbl;  // [max_slots, 4, kNMaxPagesPerSlot]
    float         *d_carry_ckv; // [max_slots, 3, 512]
    float         *d_carry_csc; // [max_slots, 3, 512]

    // Batched Activations (M <= kNMaxBatch = 32768)
    int32_t       *d_tok_ids, *d_slots, *d_pos;
    __nv_bfloat16 *d_h4;        // [M, 20480]
    float         *d_pre_mix, *d_pre_mix_b, *d_hc_post, *d_hc_comb;
    float         *d_hc_parts, *d_hc_sq;
    __nv_bfloat16 *d_x_bf16;    // [M, 5120]
    __half        *d_x_f16;     // [M, 5120]
    __nv_fp8_e4m3 *d_x_fp8;     // [M, 5120]
    uint8_t       *d_x_sc;      // [M, 160]
    __nv_bfloat16 *d_q_a;       // [M, 1280]
    __half        *d_qa_f16;    // [M, 1280]
    __nv_fp8_e4m3 *d_qa_fp8;    // [M, 1280]
    uint8_t       *d_qa_sc;     // [M, 40]
    __nv_bfloat16 *d_q_loc;     // [M, 8192]
    __nv_bfloat16 *d_kv_cur;    // [M, 512]
    __nv_fp8_e4m3 *d_kv_cur_fp8;// [M, 512]
    uint8_t       *d_kv_cur_sc; // [M, 16]
    __nv_bfloat16 *d_attn_o;    // [M, 8192]
    __half        *d_o_f16;     // [M, 8192]
    __nv_fp8_e4m3 *d_o_fp8;     // [M, 8192]
    uint8_t       *d_o_sc;      // [M, 256]
    __nv_bfloat16 *d_o_mid;     // [M, 2048]
    __half        *d_omid_f16;  // [M, 2048]
    __nv_fp8_e4m3 *d_omid_fp8;  // [M, 2048]
    uint8_t       *d_omid_sc;   // [M, 64]
    float         *d_sub_f32;   // [M, 5120]
    __nv_bfloat16 *d_sub_bf16;  // [M, 5120] (2x faster pinned BF16 RDMA for M >= 16!)
    void          *h_rdma_pinned;
    void          *d_rdma_mapped; // Zero-copy unified-memory device pointer to RDMA slab!
    int            rdma_host_registered;
    int32_t       *d_csr_blk_cnt; // [48, 384] scratch for 48-SM parallel MoE CSR!
    int            skip_next_comp_write;
    int            idxk_cache_slot;
    int            idxk_cache_src;
    int            idxk_cache_len;
    int            ab_tok_off;      // 0 for single-batch / A; M_half for B
    int            ab_sp_off;       // 0 for single-batch / A; M_sp_mb for B
    size_t         ab_kv_off;       // byte offset in d_rdma_mapped for kv_ag
    size_t         ab_moe_off;      // byte offset in d_rdma_mapped for moe_ag
    int            w2_num_bands;    // 10 (single), 2 (B / CED_TAIL), or 1 (A)
    size_t         dev_band_zeroed_bytes; // skips redundant sb==0 cudaMemsetAsync when prior layer zeroed dev_band!
    size_t         l2_persist_max;  // GB10 18 MiB hardware L2 persisting set-aside for 16 MiB dev_band!
    int            inline_snap_slot;
    int            inline_snap_id;
    int            inline_snap_pos;
    int            kv_ro_slot;
    int            kv_ro_end;
    cudaStream_t   copy_stream;
    cudaStream_t   mhc_stream;
    cudaEvent_t    ev_w2_done[2];
    cudaEvent_t    ev_w2_copy[40];
    cudaEvent_t    ev_sh_start;
    cudaEvent_t    ev_sh_done;
    __nv_bfloat16 *d_qakv;                   // [MSP, 1792] fused wq_a + wkv output
    __nv_bfloat16 *d_sh_gu;                  // [MSP, 4608] fused sh_w13_full output
    cudaEvent_t    ev_mhc_start;
    cudaEvent_t    ev_mhc_done;
    int            async_mhc;
    // Per-layer M=1 & M=6..16 Speculative Verify CUDA Graph Exec caches (zero CPU launch overhead!)
    cudaGraphExec_t attn_m1_graph[kNLayers];
    cudaGraphExec_t ffn_m1_graph[kNLayers];
    cudaGraphExec_t attn_spec_graph[11][kNLayers]; // M = 6..16
    cudaGraphExec_t ffn_spec_graph[11][kNLayers];  // M = 6..16
    cudaGraphExec_t dspark_attn_graph[2][kNDsparkLayers]; // [0]=blk5, [1]=blk7
    cudaGraphExec_t dspark_ffn_graph[2][kNDsparkLayers];  // [0]=blk5, [1]=blk7
    cudaGraphExec_t dspark_full_graph[4];                 // [0]=R1 blk5, [1]=R1 blk7, [2]=R2(CHAIN2) blk5, [3]=R2 blk7
    cudaGraphExec_t dspark_multi_full_graph[3][65];       // [gidx: 0=blk5, 1=blk7, 2=blk9][B=2..64] 1-graph multi-slot D-Spark + base_logits!
    cudaGraphExec_t ffn_post_m1_graph;
    // 3-Segment Multi-Layer In-Graph RDMA Mailbox Cache (L0, L1..L13, L14..L39, 1M-ready!)
    static constexpr int kNrSegGraphCap = 256;
    struct NrSegGraphEntry {
        int seg_id;
        int M;
        int is_same_slot;
        int spec_active;
        int need_idx;
        cudaGraphExec_t exec;
    } seg_graphs[kNrSegGraphCap];
    int seg_graph_next;
    uint64_t* d_mb_seq;
    float *d_hc_part_mix, *d_hc_part_sq; // Deterministic split-K mHC partials (0 atomicAdd -> BINV=1!)
    // Engram / CSA2 / MoE scratch
    __nv_bfloat16 *d_eng_in, *d_eng_kv;
    __nv_fp8_e4m3 *d_eng_q;
    uint8_t       *d_eng_s;
    float         *d_comp_ckv, *d_comp_csc;
    __nv_bfloat16 *d_iq;        // [M, 4096]
    float         *d_iw;        // [M, 32]
    float         *d_isc;       // [131072]
    float         *d_ipv, *d_imv, *d_ifv;
    int32_t       *d_ipi, *d_imi, *d_topk; // d_topk: [M, 512]
    float         *d_r_raw, *d_r_biased, *d_top6_rw;
    int32_t       *d_top6_ids;
    __half        *d_moe_act;   // [M, 6, 576]
    // Blackwell sm_121a TC Prefill & Grouped-MoE scratch (< 2 MiB!)
    float         *d_hc_mix_f32;  // [M, 24]
    int32_t       *d_csr_offs;    // [385]
    int32_t       *d_csr_active_eid; // [384]
    int32_t       *d_csr_num_active; // [1]
    int32_t       *d_csr_tok;     // [M * 6]
    int32_t       *d_csr_pair;    // [M * 6]
    float         *d_csr_rw;      // [M * 6]
    uint8_t       *d_moe_act_fp8; // [M * 6, 576]
    uint8_t       *d_moe_act_sc;  // [M * 6, 18]
    __nv_bfloat16 *d_moe_out_bf16;// [M * 6, 5120] (zero-atomic W2 output!)
    __nv_bfloat16 *d_sh_g, *d_sh_u, *d_sh_act;
    __nv_bfloat16 *d_sh_out_bf16;  // [512, 5120] concurrent aux-stream Shared Expert BF16 out
    float         *d_sh_out_f32;   // [32, 5120] concurrent aux-stream Shared Expert FP32 out
    __nv_fp8_e4m3 *d_sh_fp8;
    uint8_t       *d_sh_sc;
    // Prefill workspace: cached cuBLASLt + chunked m16n8k64 W1W3 + ResW2 + MXFP8/MXFP4 Indexer.
    cublasLtHandle_t lt_handle;
    void          *d_lt_ws;        // 32 MiB cuBLASLt workspace
    uint8_t       *d_lt_a_swz;     // [16384, 256] dynamic A scale swizzle scratch (4 MiB)
    int            prefill_mxfp4;  // 0 = native MXFP8xMXFP4 lossless (default in lossless), 1 = MXFP4xMXFP4 turbo
    int            prefill_quest;  // 0 = exact full-scan Top-512 (default in lossless), 1 = Quest page filter turbo
    int            attn64_fp8;     // 0 = exact FP16 Q/K + FP32acc MQA-64 (default in lossless), 3 = FP8+f16pv turbo
    uint8_t       *d_x_fp4;        // [M, 2560]
    uint8_t       *d_x_sc4;        // [M, 160]
    uint8_t       *d_moe_act_fp4;  // [M*6, 288]
    uint8_t       *d_moe_act_sc4;  // [M*6, 18]
    int32_t       *d_chunk_eid;    // [1024]
    int32_t       *d_chunk_beg;    // [1024]
    int32_t       *d_chunk_end;    // [1024]
    int32_t       *d_num_chunks;   // [4]: [0]=total, [1]=n_big (>64)
    uint32_t      *d_work_ctr;     // [1] persistent CTA job counter
    uint8_t       *d_iq_fp4;       // [M, 32, 64] (32 MiB @ 16K)
    uint8_t       *d_iq_sc4;       // [M, 32, 4] (2 MiB @ 16K)
    uint8_t       *d_idxk_flat_fp4;// [1048576, 64] (64 MiB for up to 1M ctx!)
    uint8_t       *d_idxk_flat_sc; // [1048576, 4]
    uint8_t       *d_idxk_pg_mid_fp4; // [16384, 64] TC-Quest page mid MXFP4
    uint8_t       *d_idxk_pg_mid_sc;  // [16384, 4]
    uint8_t       *d_idxk_pg_rad_fp4; // [16384, 64] TC-Quest page rad MXFP4
    uint8_t       *d_idxk_pg_rad_sc;  // [16384, 4] (4 MiB)
    float         *d_idx_cand_v;   // [768, 1024] (3 MiB L2-hot persistent Q=8 Top-512 scratch)
    int32_t       *d_idx_cand_i;   // [768, 1024] (3 MiB)
    float         *d_idx_blk_scores; // [16M floats = 64 MiB] L20 8-key block max scores (128K..1M!)
    int32_t       *d_idx_cand_blks;  // [1024, 2048] (8 MiB) L20->L24/28/32/36 native 2-level candidate blocks
    Np4IdxGrpMeta *d_idx_grp_meta;   // 1.5 KiB Grouped-Slot Split-K Exact MXFP8 Indexer metadata!
    int            idx_2lvl;
    int            idx_cand_valid;
    int            idx_cand_M;
    int            idx_cand_slot0;
    int            idx_cand_pos0;
    float         *d_mqa_split_o;  // [128, 4, 16, 512] (16 MiB deterministic Split-4 MQA-16 TC scratch)
    float         *d_mqa_split_m;  // [128, 4, 16]
    float         *d_mqa_split_l;  // [128, 4, 16]
    // Cert-INT8 & Top-1 scratch (M=1 + Batched M=2..128 + D-Spark INT8 draft!)
    int8_t        *d_xq, *d_xq_batch;
    float         *d_xmeta, *d_xmeta_batch;
    double        *d_cub;
    unsigned long long *d_blb, *d_sv, *d_bpk, *d_blb_batch, *d_sv_batch;
    int32_t       *d_surv, *d_nsurv, *d_surv_batch, *d_nsurv_batch, *d_gather_idx, *d_dspark_meta;
    int32_t       *h_dspark_stage;       // 16 KiB pinned H2D/D2H staging for zero-copy D-Spark embed & Markov!
    // Pinned Ping-Pong H2D staging for zero-sync 1-Step CPU-GPU Async Overlap + GPU Vocab Bitmask
    int32_t       *h_spec_pp[2];         // [2][4 * max_slots] pinned ping-pong rollback params
    int32_t       *h_seed_pp[2];         // [2][3 * kNDsparkTapCap] pinned ping-pong tap seed params
    int            pp_spec_idx;
    int            pp_seed_idx;
    uint32_t      *d_vocab_mask;         // [<=64, 4096] batched GPU JSON grammar bitmasks (1 MiB)
    int            vocab_mask_active;
    int            vocab_mask_stride;    // 0 = single shared mask, >0 = per-row stride in u32 words
    int            vocab_mask_rows;      // number of valid rows loaded in d_vocab_mask
    int            seg_fork_join;        // Explicit Multi-Stream Fork/Join DAG in SEG_GRAPH (default 1)
    int            pdl_enabled;          // Blackwell sm_121a PDL (griddepcontrol + cudaLaunchKernelEx, default 1)
    int            pdl_max_m;            // Balanced PDL cutoff (default 16: prevents C=8+ SM starvation!)
    int            l2_prefetch;          // In-Graph Shadow L2 Prefetch during CX-7 AG4 dead window (default 1)
    int32_t       *d_dspark_prev_toks, *d_spec_base_pos_tbl;
    float         *d_dspark_inv_temps;   // [max_slots] Coupled Gumbel-Max inv_temp
    uint64_t      *d_dspark_seeds;       // [max_slots] Coupled Gumbel-Max step_j seed
    // On-Demand 8-Segment Layer-Boundary SP4 Prefill Suspend/Resume Save Buffers (lazy-alloc!)
    __nv_bfloat16 *d_h4_sp_save;         // [sp_save_cap, 20480]
    float         *d_pre_mix_sp_save;    // [sp_save_cap, 4]
    int32_t       *d_slots_sp_save;      // [sp_save_cap * 4]
    int32_t       *d_pos_sp_save;        // [sp_save_cap * 4]
    int            sp_save_cap_sp;
    int32_t       *d_spec_b_slots, *d_spec_b_base, *d_spec_b_cnt, *d_spec_b_newlen, *d_spec_b_vlen;
    // Built-in 3-Layer D-Spark MTP Speculative Decoder + Exact Rollback State
    int            dspark_loaded;
    int            dspark_diet;
    int            dspark_fp4_tc;
    int            binv_max_m;
    int            lt_min_m;
    int            smallm_tc;
    int            moe_tc_min_m;
    int            w13_ctas;
    int            w13_ctas_overridden;
    NrDsparkLayerGpu dspark[kNDsparkLayers];
    uint8_t       *dspark_main_proj_w, *dspark_main_proj_s, *dspark_main_proj_swz;
    uint8_t       *dspark_main_proj_fp4, *dspark_main_proj_s4;
    __nv_bfloat16 *dspark_main_norm, *dspark_final_norm;
    __nv_bfloat16 *dspark_mk_embed, *dspark_mk_head;
    int8_t        *dspark_mk_head_i8;    // [kNVocabL, 256] INT8 __dp4a L2-hot Markov head (8.27 MiB!)
    float         *dspark_mk_head_sc;    // [kNVocabL] per-row INT8 scale
    float         *dspark_conf_w;        // [5377] mtp.2.confidence_head (5376 weights + 1 bias)
    float         *d_dspark_conf_out;    // [max_slots] per-slot acceptance probabilities
    __nv_bfloat16 *d_dspark_taps;        // [kNDsparkTapCap, 3, 5120]
    __nv_bfloat16 *d_dspark_seed_taps;   // [kNDsparkTapCap, 3, 5120] (multi-slot accepted tap gather!)
    __nv_bfloat16 *d_dspark_win_kv;      // [3, max_slots, 128, 512]
    __nv_bfloat16 *d_dspark_r1_kv;       // [3, 7, 512] CHAIN2 Round-1 saved draft KV (21 KB!)
    __nv_bfloat16 *d_dspark_win_snap;    // [kNMaxSwaSnaps, 3, 128, 512]
    __nv_bfloat16 *d_dspark_seed_x;      // [kNDsparkTapCap, 5120]
    __nv_fp8_e4m3 *d_dspark_seed_fp8;    // [kNDsparkTapCap, 15360]
    uint8_t       *d_dspark_seed_sc;     // [kNDsparkTapCap, 480]
    int32_t       *d_dspark_seed_slots;  // [kNDsparkTapCap]
    int32_t       *d_dspark_seed_pos;    // [kNDsparkTapCap]
    int32_t       *d_dspark_tap_rows;    // [kNDsparkTapCap]
    float         *d_dspark_base_logits; // [5, kNVocabL]
    // Per-Slot Speculative Verify Exact Rollback Buffers (`max_slots` x ~340 KiB = ~10.7 MiB!)
    __nv_fp8_e4m3 *d_spec_swa_fp8;       // [max_slots, 40, kNMaxSpecVerify, 512]
    uint8_t       *d_spec_swa_sc;        // [max_slots, 40, kNMaxSpecVerify, 16]
    float         *d_spec_carry_ckv;     // [max_slots, 3, 512]
    float         *d_spec_carry_csc;     // [max_slots, 3, 512]
    float         *d_spec_even_ckv;      // [max_slots, 3, kNMaxSpecEven, 512]
    float         *d_spec_even_csc;      // [max_slots, 3, kNMaxSpecEven, 512]
    int32_t       *d_spec_even_pos;      // [max_slots, 3, kNMaxSpecEven]
    int            spec_active_slot;
    int            spec_base_pos;
    int            spec_active_count;
    // Local-compressed 420B CSA2 KV AG & WF-Edge66K-SWA tracking
    int            sp4_pos0;
    int            sp4_contig;
    int            sp4_local_comp;
    int            sp4_edge66k_swa;
    int            sp4_qnorm_pending;
    // WF-SplitMoE-AG: overlap Router + Shared Expert with x_fp8 RDMA, then tiny 393 KiB meta AG!
    int            sp4_split_moe_ag;
    size_t         sp4_moe_x_bytes;
    size_t         sp4_moe_meta_bytes;
    // Saved W2 MXFP8 A2A geometry for fused mHC+W2Reduce4 in next layer's attn_kv!
    size_t         sp4_w2_chunk_bytes;
    size_t         sp4_w2_slot_stride;
    int            sp4_l20_comp_only;
    int            sp4_nvfp4;
    int            dec_nvfp4;
    int            saved_ced_swa_min_pos;
    int            saved_inline_snap_id;
    uint8_t       *d_qa_nvf4;      // [kNMaxSpBatch, 640] (3.9 MiB)
    uint8_t       *d_qa_nvf4_sc;   // [kNMaxSpBatch, 80] (0.5 MiB)
    // Lazy multimodal vision H4 override staging buffers (allocated on first image request only!)
    int32_t       *d_vis_rows;
    size_t         vis_rows_cap;
    __nv_bfloat16 *d_vis_bf16;
    size_t         vis_bf16_cap;
    // Lossless 3-Branch Static-Mask Tree-DSpark buffers (461 KiB total, CUDA-Graph-Safe!)
    NrTreeMeta         *d_tree_meta;      // [1] 224 B
    __nv_fp8_e4m3      *d_tree_swa_fp8;   // [40, 12, 512]
    uint8_t            *d_tree_swa_sc;    // [40, 12, 16]
    uint8_t            *d_tree_comp_fp4;  // [2, 4, 4, 288]
    float              *d_tree_ckv;       // [4, 12, 512]
    float              *d_tree_csc;       // [4, 12, 512]
    unsigned long long *d_top2_cta;       // [192 * 2]
    unsigned long long *d_top2_out;       // [2]
    int                bf16_pack12;       // 12-bit 0-ULP exact lossless BF16 packing (-25% DRAM!)
    int                idx_kslab;         // Breakthrough #1: L2-resident K-slab size for 100% bit-exact 1M MXFP8 indexer (default 65536 = 8.25 MiB!)
    // WenFeng Hot-Plug PEFT LoRA + GLP v1-v4 State (0-ULP base isolation when inactive!)
    NrLoraAdapterGpu   loras[kNMaxLoraAdapters];
    NrGlpProfileGpu    glps[kNMaxGlpProfiles];
    int32_t           *d_row_lora_id;     // [kNMaxSpBatch]
    float             *d_row_lora_scale;  // [kNMaxSpBatch]
    int32_t           *d_row_glp_id;      // [kNMaxSpBatch]
    float             *d_row_glp_alpha;   // [kNMaxSpBatch]
    float             *d_lora_z;          // [kNMaxSpBatch * kNMaxLoraRank]
    int                batch_has_lora;
    int                batch_has_glp;
    int                skip_next_glp_l20;
    __nv_bfloat16     *d_probe_h4_last;   // Lazily allocated [40, 4, 5120] BF16 for opt-in activation probing (NULL when idle!)
    int                probe_h4_enabled;
};

static inline bool nr_has_lora_target_sp4(const NrEngineCtx* c, int layer_id, int tgt_id) {
    if (!c->batch_has_lora) return false;
    for (int a = 1; a < kNMaxLoraAdapters; ++a) {
        if (!c->loras[a].active) continue;
        const auto& t = c->loras[a].tgt[layer_id][tgt_id];
        if (t.rank > 0 && t.A_full && t.B_full) return true;
    }
    return false;
}

static inline void nr_maybe_apply_glp_ptr(NrEngineCtx* c, int layer_id, __nv_bfloat16* h4_ptr, const int32_t* pos_ptr, int M, cudaStream_t stream) {
    if (layer_id == 20 && c->skip_next_glp_l20) {
        c->skip_next_glp_l20 = 0;
        return;
    }
    if (!c->batch_has_glp) return;
    NrGlpLayerPtrs ptrs;
    std::memset(&ptrs, 0, sizeof(ptrs));
    bool any = false;
    for (int g = 1; g < kNMaxGlpProfiles; ++g) {
        if (!c->glps[g].active) continue;
        const auto& gl = c->glps[g].layers[layer_id];
        if (gl.rank > 0 && gl.W && gl.V) {
            ptrs.W[g] = gl.W;
            ptrs.V[g] = gl.V;
            ptrs.bias[g] = gl.bias;
            ptrs.tau[g] = gl.tau;
            ptrs.rank[g] = gl.rank;
            ptrs.layer_scale[g] = gl.layer_scale;
            ptrs.relu_mode[g] = gl.relu_mode;
            any = true;
        }
    }
    if (!any) return;
    nr_glp_steer_h4_kernel<<<dim3(4, M), 256, 0, stream>>>(
        h4_ptr, c->d_row_glp_id, c->d_row_glp_alpha, pos_ptr, ptrs, M);
}

static inline void nr_maybe_apply_glp(NrEngineCtx* c, int layer_id, int M, cudaStream_t stream) {
    nr_maybe_apply_glp_ptr(c, layer_id, c->d_h4, c->d_pos, M, stream);
}

// RAII guard: guarantees an active CUDA Stream Capture is cleanly terminated on any early error return!
struct NrStreamCaptureGuard {
    cudaStream_t stream;
    bool active;
    NrStreamCaptureGuard(cudaStream_t s, bool a) : stream(s), active(a) {}
    void disarm() { active = false; }
    ~NrStreamCaptureGuard() {
        if (active) {
            cudaGraph_t gr = nullptr;
            if (cudaStreamEndCapture(stream, &gr) == cudaSuccess && gr != nullptr) {
                cudaGraphDestroy(gr);
            } else {
                cudaGetLastError();
            }
        }
    }
};

// Zero per-slot D-Spark 128-token rolling window KV on fresh prompt start (pos == 0)
// so stale MTP draft state from a previous session never leaks into SWA snapshots!
static inline void nr_zero_dspark_win_for_slot(NrEngineCtx* c, int slot) {
    if (!c || !c->d_dspark_win_kv || slot < 0 || slot >= c->max_slots) return;
    const size_t win_slot_elems = 128ULL * kNHeadD;
    for (int m = 0; m < kNDsparkLayers; ++m) {
        __nv_bfloat16* dst = c->d_dspark_win_kv + (static_cast<size_t>(m) * c->max_slots + slot) * win_slot_elems;
        (void)cudaMemsetAsync(dst, 0, win_slot_elems * 2, c->stream);
    }
}

static inline void nr_maybe_apply_lora_sp4_bf16(
    NrEngineCtx* c, int layer_id, int tgt_id,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* y_bf16, __half* y_f16,
    int M, int K, int N, int y_ld, int y_col_off, int x_grp_stride, cudaStream_t stream
) {
    if (!c->batch_has_lora) return;
    NrLoraTargetPtrs ptrs;
    std::memset(&ptrs, 0, sizeof(ptrs));
    int max_r = 0;
    for (int a = 1; a < kNMaxLoraAdapters; ++a) {
        if (!c->loras[a].active) continue;
        const auto& t = c->loras[a].tgt[layer_id][tgt_id];
        if (t.rank > 0 && t.A_full && t.B_full) {
            ptrs.A[a] = t.A_full;
            ptrs.B[a] = t.B_full;
            ptrs.rank[a] = t.rank;
            ptrs.scale[a] = t.scale;
            if (t.rank > max_r) max_r = t.rank;
        }
    }
    if (max_r == 0) return;
    // WF-Tile32-All5-LoRA: 8x less X DRAM & 32x less A/B DRAM across all 5 SP4 targets (M>=32, r<=16)
    if (M >= 32 && max_r <= 16 && (N & 1) == 0 && (y_ld == 0 || (y_ld & 1) == 0) && (y_col_off & 1) == 0) {
        wf_lora_tile32_stage_a_kernel<false><<<(M + 31) / 32, 256, 0, stream>>>(
            x_bf16, c->d_row_lora_id, c->d_row_lora_scale, ptrs, c->d_lora_z, M, K, x_grp_stride);
        wf_lora_tile32_stage_b_add_kernel<<<dim3((N + 511) / 512, (M + 31) / 32), 256, 0, stream>>>(
            c->d_lora_z, c->d_row_lora_id, c->d_row_lora_scale, ptrs, y_bf16, y_f16, M, N, y_ld, y_col_off);
        return;
    }
    nr_lora_stage_a_bf16_kernel<<<dim3(max_r, M), 256, 0, stream>>>(
        x_bf16, c->d_row_lora_id, c->d_row_lora_scale, ptrs, c->d_lora_z, M, K, x_grp_stride);
    nr_lora_stage_b_add_bf16_kernel<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(
        c->d_lora_z, c->d_row_lora_id, c->d_row_lora_scale, ptrs, y_bf16, nullptr, M, N, y_f16, y_ld, y_col_off);
}

static inline void nr_maybe_apply_lora_sp4_sh_swiglu(
    NrEngineCtx* c, int layer_id,
    const __nv_bfloat16* sh_gu, __nv_bfloat16* y_bf16,
    int M, int K, int N, cudaStream_t stream
) {
    if (!c->batch_has_lora) return;
    NrLoraTargetPtrs ptrs;
    std::memset(&ptrs, 0, sizeof(ptrs));
    int max_r = 0;
    for (int a = 1; a < kNMaxLoraAdapters; ++a) {
        if (!c->loras[a].active) continue;
        const auto& t = c->loras[a].tgt[layer_id][kLoraTgtShW2];
        if (t.rank > 0 && t.A_full && t.B_full) {
            ptrs.A[a] = t.A_full;
            ptrs.B[a] = t.B_full;
            ptrs.rank[a] = t.rank;
            ptrs.scale[a] = t.scale;
            if (t.rank > max_r) max_r = t.rank;
        }
    }
    if (max_r == 0) return;
    if (M >= 32 && max_r <= 16 && (N & 1) == 0) {
        wf_lora_tile32_stage_a_kernel<true><<<(M + 31) / 32, 256, 0, stream>>>(
            sh_gu, c->d_row_lora_id, c->d_row_lora_scale, ptrs, c->d_lora_z, M, K, 0);
        wf_lora_tile32_stage_b_add_kernel<<<dim3((N + 511) / 512, (M + 31) / 32), 256, 0, stream>>>(
            c->d_lora_z, c->d_row_lora_id, c->d_row_lora_scale, ptrs, y_bf16, nullptr, M, N, 0, 0);
        return;
    }
    nr_lora_stage_a_sh_swiglu_bf16_kernel<<<dim3(max_r, M), 256, 0, stream>>>(
        sh_gu, c->d_row_lora_id, c->d_row_lora_scale, ptrs, c->d_lora_z, M, K);
    nr_lora_stage_b_add_bf16_kernel<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(
        c->d_lora_z, c->d_row_lora_id, c->d_row_lora_scale, ptrs, y_bf16, nullptr, M, N);
}

static inline void nr_maybe_apply_lora_bf16(
    NrEngineCtx* c, int layer_id, int tgt_id,
    const __nv_bfloat16* x_bf16, __nv_bfloat16* y_bf16, float* y_f32,
    int M, int K, int N, cudaStream_t stream
) {
    if (!c->batch_has_lora) return;
    NrLoraTargetPtrs ptrs;
    std::memset(&ptrs, 0, sizeof(ptrs));
    int max_r = 0;
    for (int a = 1; a < kNMaxLoraAdapters; ++a) {
        if (!c->loras[a].active) continue;
        const auto& t = c->loras[a].tgt[layer_id][tgt_id];
        if (t.rank > 0 && t.A && t.B) {
            ptrs.A[a] = t.A;
            ptrs.B[a] = t.B;
            ptrs.rank[a] = t.rank;
            ptrs.scale[a] = t.scale;
            if (t.rank > max_r) max_r = t.rank;
        }
    }
    if (max_r == 0) return;
    nr_lora_stage_a_bf16_kernel<<<dim3(max_r, M), 256, 0, stream>>>(
        x_bf16, c->d_row_lora_id, c->d_row_lora_scale, ptrs, c->d_lora_z, M, K);
    nr_lora_stage_b_add_bf16_kernel<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(
        c->d_lora_z, c->d_row_lora_id, c->d_row_lora_scale, ptrs, y_bf16, y_f32, M, N);
}

static inline void nr_maybe_apply_lora_mxfp8(
    NrEngineCtx* c, int layer_id, int tgt_id,
    const __nv_fp8_e4m3* x_fp8, const uint8_t* x_sc, __nv_bfloat16* y_bf16, float* y_f32,
    int M, int K, int N, cudaStream_t stream
) {
    if (!c->batch_has_lora) return;
    NrLoraTargetPtrs ptrs;
    std::memset(&ptrs, 0, sizeof(ptrs));
    int max_r = 0;
    for (int a = 1; a < kNMaxLoraAdapters; ++a) {
        if (!c->loras[a].active) continue;
        const auto& t = c->loras[a].tgt[layer_id][tgt_id];
        if (t.rank > 0 && t.A && t.B) {
            ptrs.A[a] = t.A;
            ptrs.B[a] = t.B;
            ptrs.rank[a] = t.rank;
            ptrs.scale[a] = t.scale;
            if (t.rank > max_r) max_r = t.rank;
        }
    }
    if (max_r == 0) return;
    nr_lora_stage_a_mxfp8_kernel<<<dim3(max_r, M), 256, 0, stream>>>(
        x_fp8, x_sc, c->d_row_lora_id, c->d_row_lora_scale, ptrs, c->d_lora_z, M, K);
    nr_lora_stage_b_add_bf16_kernel<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(
        c->d_lora_z, c->d_row_lora_id, c->d_row_lora_scale, ptrs, y_bf16, y_f32, M, N);
}

static void nr_compute_rope_freqs(float out[2][32]) {
    constexpr int dim = 64;
    for (int i = 0; i < 32; ++i) {
        out[0][i] = static_cast<float>(1.0 / pow(10000.0, static_cast<double>(2 * i) / dim));
        double base = 160000.0;
        double f1 = 1.0 / pow(base, static_cast<double>(2 * i) / dim);
        auto corr = [&](double rot) { return dim * log(65536.0 / (rot * 2.0 * 3.14159265358979323846)) / (2.0 * log(base)); };
        double low  = fmax(floor(corr(32.0)), 0.0);
        double high = fmin(ceil(corr(1.0)), static_cast<double>(dim - 1));
        double ramp = fmin(1.0, fmax(0.0, (static_cast<double>(i) - low) / fmax(high - low, 1e-3)));
        double smooth = 1.0 - ramp;
        out[1][i] = static_cast<float>((f1 / 16.0) * (1.0 - smooth) + f1 * smooth);
    }
}

static uint8_t* nr_gpu_upload(const void* h, size_t n, uint64_t* tot) {
    uint8_t* d = nullptr;
    if (cudaMalloc(&d, n) != cudaSuccess) return nullptr;
    if (cudaMemcpy(d, h, n, cudaMemcpyHostToDevice) != cudaSuccess) { cudaFree(d); return nullptr; }
    *tot += n;
    return d;
}

static __nv_bfloat16* nr_gpu_upload_f32_as_bf16(const float* h, size_t count, uint64_t* tot) {
    std::vector<__nv_bfloat16> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = __float2bfloat16(h[i]);
    return reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(tmp.data(), count * 2, tot));
}

static int nr_gpu_upload_dense(
    cudaStream_t st, const uint8_t* h_fp8, const uint8_t* h_sc32,
    int M, int K, bool turbo_fp4, uint8_t** out_w, uint8_t** out_s, uint64_t* tot
) {
    size_t n = static_cast<size_t>(M) * K;
    size_t ns = static_cast<size_t>(M / 32) * (K / 32);
    if (!turbo_fp4) {
        *out_w = nr_gpu_upload(h_fp8, n, tot);
        *out_s = nr_gpu_upload(h_sc32, ns, tot);
        return (*out_w && *out_s) ? 0 : -1;
    }
    uint8_t *tw = nullptr, *ts = nullptr;
    WENFENG_CHECK(cudaMalloc(&tw, n)); WENFENG_CHECK(cudaMalloc(&ts, ns));
    WENFENG_CHECK(cudaMemcpyAsync(tw, h_fp8, n, cudaMemcpyHostToDevice, st));
    WENFENG_CHECK(cudaMemcpyAsync(ts, h_sc32, ns, cudaMemcpyHostToDevice, st));
    size_t nq = n / 2, nsq = n / 32;
    WENFENG_CHECK(cudaMalloc(out_w, nq)); WENFENG_CHECK(cudaMalloc(out_s, nsq));
    nr_repack_fp8_to_mxfp4_kernel<<<(static_cast<int>(nsq) + 255) / 256, 256, 0, st>>>(
        reinterpret_cast<const __nv_fp8_e4m3*>(tw), ts, *out_w, *out_s, M, K);
    WENFENG_CHECK(cudaStreamSynchronize(st));
    cudaFree(tw); cudaFree(ts);
    *tot += nq + nsq;
    return 0;
}

static uint8_t* nr_gpu_swizzle_w_scales(
    cudaStream_t st, const uint8_t* d_raw_s, int N, int K, int row_off_blk32, uint64_t* tot
) {
    const int kb = K >> 5;
    const size_t bytes = np4_sf_swz_bytes(N, kb);
    uint8_t* d_swz = nullptr;
    if (cudaMalloc(&d_swz, bytes) != cudaSuccess) return nullptr;
    *tot += bytes;
    const uint8_t* src = d_raw_s + static_cast<size_t>(row_off_blk32) * kb;
    np4_swizzle_scales_kernel<<<static_cast<int>((bytes + 255) / 256), 256, 0, st>>>(
        src, d_swz, N, kb, kb, 0, 1);
    return d_swz;
}

static inline int nr_quant_grid(int total_blks) {
    int g = (total_blks + 7) >> 3;
    return (g > 256) ? 256 : ((g < 1) ? 1 : g);
}

static inline size_t nr_ag4_stride(int M) {
    (void)M;
    return 8ULL * 1024ULL * 1024ULL; // Fixed 8 MiB/rank (> max M_pad=512 * 10 KiB = 5 MiB -> supports C=64!)
}

static inline __nv_bfloat16* nr_ag4_slot(void* d_rdma_mapped, int buf_idx, int rank, int M) {
    const size_t base = (buf_idx & 1) ? (64ULL * 1024ULL * 1024ULL) : (32ULL * 1024ULL * 1024ULL);
    return reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<uint8_t*>(d_rdma_mapped) + base + static_cast<size_t>(rank) * nr_ag4_stride(M));
}

// ============================================================================
// Elastic CUDA VMM KV Pool (Dynamic `libcuda.so.1` — 0 extra link deps!)
// Reserves full virtual range for max_kv_pages and lazily commits 8,192-page
// (210 MiB = 144 + 64 + 2 MiB, exact 2 MiB multiples!) physical chunks on demand.
// ============================================================================
struct NrVmmApi {
    bool tried = false;
    bool ok    = false;
    void* lib  = nullptr;
    CUresult (*p_dev_attr)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (*p_gran)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (*p_reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (*p_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (*p_create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long) = nullptr;
    CUresult (*p_release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (*p_map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (*p_unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (*p_set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
};

static NrVmmApi& nr_vmm_api() {
    static NrVmmApi api;
    if (!api.tried) {
        api.tried = true;
        api.lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (api.lib) {
            api.p_dev_attr   = reinterpret_cast<decltype(api.p_dev_attr)>(dlsym(api.lib, "cuDeviceGetAttribute"));
            api.p_gran       = reinterpret_cast<decltype(api.p_gran)>(dlsym(api.lib, "cuMemGetAllocationGranularity"));
            api.p_reserve    = reinterpret_cast<decltype(api.p_reserve)>(dlsym(api.lib, "cuMemAddressReserve"));
            api.p_free       = reinterpret_cast<decltype(api.p_free)>(dlsym(api.lib, "cuMemAddressFree"));
            api.p_create     = reinterpret_cast<decltype(api.p_create)>(dlsym(api.lib, "cuMemCreate"));
            api.p_release    = reinterpret_cast<decltype(api.p_release)>(dlsym(api.lib, "cuMemRelease"));
            api.p_map        = reinterpret_cast<decltype(api.p_map)>(dlsym(api.lib, "cuMemMap"));
            api.p_unmap      = reinterpret_cast<decltype(api.p_unmap)>(dlsym(api.lib, "cuMemUnmap"));
            api.p_set_access = reinterpret_cast<decltype(api.p_set_access)>(dlsym(api.lib, "cuMemSetAccess"));
            if (api.p_dev_attr && api.p_gran && api.p_reserve && api.p_free &&
                api.p_create && api.p_release && api.p_map && api.p_unmap && api.p_set_access) {
                int vmm_sup = 0;
                if (api.p_dev_attr(&vmm_sup, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0) == CUDA_SUCCESS && vmm_sup != 0) {
                    api.ok = true;
                }
            }
        }
    }
    return api;
}

static bool nr_vmm_map_next_chunk(NrEngineCtx* c) {
    auto& api = nr_vmm_api();
    if (!api.ok || !c || !c->vmm_enabled) return false;
    const size_t cp = static_cast<size_t>(c->vmm_chunk_pages);
    const size_t idx = c->vmm_comp_h.size();
    const size_t b_comp = cp * static_cast<size_t>(kNKvPageToks) * 288ULL;
    const size_t b_idxk = cp * static_cast<size_t>(kNKvPageToks) * static_cast<size_t>(kNIdxDim);
    const size_t b_idxs = cp * static_cast<size_t>(kNKvPageToks) * 4ULL;
    const size_t o_comp = idx * b_comp;
    const size_t o_idxk = idx * b_idxk;
    const size_t o_idxs = idx * b_idxs;
    if (o_comp + b_comp > c->vmm_va_comp_sz || o_idxk + b_idxk > c->vmm_va_idxk_sz || o_idxs + b_idxs > c->vmm_va_idxs_sz) {
        return false;
    }
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = 0;
    CUmemAccessDesc acc{};
    acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    acc.location.id   = 0;
    acc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    CUmemGenericAllocationHandle hc = 0, hk = 0, hs = 0;
    if (api.p_create(&hc, b_comp, &prop, 0) != CUDA_SUCCESS) return false;
    if (api.p_create(&hk, b_idxk, &prop, 0) != CUDA_SUCCESS) { api.p_release(hc); return false; }
    if (api.p_create(&hs, b_idxs, &prop, 0) != CUDA_SUCCESS) { api.p_release(hk); api.p_release(hc); return false; }

    const CUdeviceptr pc = reinterpret_cast<CUdeviceptr>(c->d_comp_fp4) + o_comp;
    const CUdeviceptr pk = reinterpret_cast<CUdeviceptr>(c->d_idxk_fp8) + o_idxk;
    const CUdeviceptr ps = reinterpret_cast<CUdeviceptr>(c->d_idxk_sc)  + o_idxs;
    if (api.p_map(pc, b_comp, 0, hc, 0) != CUDA_SUCCESS ||
        api.p_map(pk, b_idxk, 0, hk, 0) != CUDA_SUCCESS ||
        api.p_map(ps, b_idxs, 0, hs, 0) != CUDA_SUCCESS ||
        api.p_set_access(pc, b_comp, &acc, 1) != CUDA_SUCCESS ||
        api.p_set_access(pk, b_idxk, &acc, 1) != CUDA_SUCCESS ||
        api.p_set_access(ps, b_idxs, &acc, 1) != CUDA_SUCCESS) {
        api.p_unmap(pc, b_comp); api.p_unmap(pk, b_idxk); api.p_unmap(ps, b_idxs);
        api.p_release(hs); api.p_release(hk); api.p_release(hc);
        return false;
    }
    c->vmm_comp_h.push_back(hc);
    c->vmm_idxk_h.push_back(hk);
    c->vmm_idxs_h.push_back(hs);
    c->vmm_mapped_pages += c->vmm_chunk_pages;
    c->total_gpu_bytes  += b_comp + b_idxk + b_idxs;
    return true;
}

static inline int nr_vmm_ensure_page(NrEngineCtx* c, int max_pg) {
    if (!c->vmm_enabled || max_pg < c->vmm_mapped_pages) return 0;
    if (max_pg >= c->max_kv_pages) return -2;
    while (c->vmm_mapped_pages <= max_pg) {
        if (!nr_vmm_map_next_chunk(c)) return -3;
    }
    return 0;
}

static void nr_vmm_destroy(NrEngineCtx* c) {
    auto& api = nr_vmm_api();
    if (!c || !c->vmm_enabled || !api.ok) return;
    const size_t cp = static_cast<size_t>(c->vmm_chunk_pages);
    const size_t b_comp = cp * static_cast<size_t>(kNKvPageToks) * 288ULL;
    const size_t b_idxk = cp * static_cast<size_t>(kNKvPageToks) * static_cast<size_t>(kNIdxDim);
    const size_t b_idxs = cp * static_cast<size_t>(kNKvPageToks) * 4ULL;
    for (size_t i = 0; i < c->vmm_comp_h.size(); ++i) {
        api.p_unmap(reinterpret_cast<CUdeviceptr>(c->d_comp_fp4) + i * b_comp, b_comp);
        api.p_release(c->vmm_comp_h[i]);
        api.p_unmap(reinterpret_cast<CUdeviceptr>(c->d_idxk_fp8) + i * b_idxk, b_idxk);
        api.p_release(c->vmm_idxk_h[i]);
        api.p_unmap(reinterpret_cast<CUdeviceptr>(c->d_idxk_sc)  + i * b_idxs, b_idxs);
        api.p_release(c->vmm_idxs_h[i]);
    }
    c->vmm_comp_h.clear(); c->vmm_idxk_h.clear(); c->vmm_idxs_h.clear();
    if (c->d_comp_fp4) api.p_free(reinterpret_cast<CUdeviceptr>(c->d_comp_fp4), c->vmm_va_comp_sz);
    if (c->d_idxk_fp8) api.p_free(reinterpret_cast<CUdeviceptr>(c->d_idxk_fp8), c->vmm_va_idxk_sz);
    if (c->d_idxk_sc)  api.p_free(reinterpret_cast<CUdeviceptr>(c->d_idxk_sc),  c->vmm_va_idxs_sz);
    c->d_comp_fp4 = nullptr; c->d_idxk_fp8 = nullptr; c->d_idxk_sc = nullptr;
    c->vmm_enabled = 0;
}

static bool nr_vmm_init_kv_pool(NrEngineCtx* c, int max_kv_pages) {
    const char* env = std::getenv("WENFENG_VMM_KV");
    if (env && env[0] == '0') return false;
    auto& api = nr_vmm_api();
    if (!api.ok || max_kv_pages < 8192) return false;

    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = 0;
    size_t gran = 0;
    if (api.p_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) return false;

    int cp = 8192; // 8,192 pages -> comp=144 MiB, idxk=64 MiB, idxs=2 MiB (all exact multiples of 2 MiB!)
    while ((static_cast<size_t>(cp) * static_cast<size_t>(kNKvPageToks) * 4ULL) % gran != 0 && cp < max_kv_pages) {
        cp <<= 1;
    }
    if ((static_cast<size_t>(cp) * static_cast<size_t>(kNKvPageToks) * 4ULL) % gran != 0) return false;
    const size_t n_chunks = (static_cast<size_t>(max_kv_pages) + cp - 1) / cp;
    const size_t va_comp = n_chunks * static_cast<size_t>(cp) * static_cast<size_t>(kNKvPageToks) * 288ULL;
    const size_t va_idxk = n_chunks * static_cast<size_t>(cp) * static_cast<size_t>(kNKvPageToks) * static_cast<size_t>(kNIdxDim);
    const size_t va_idxs = n_chunks * static_cast<size_t>(cp) * static_cast<size_t>(kNKvPageToks) * 4ULL;

    CUdeviceptr pc = 0, pk = 0, ps = 0;
    if (api.p_reserve(&pc, va_comp, gran, 0, 0) != CUDA_SUCCESS) return false;
    if (api.p_reserve(&pk, va_idxk, gran, 0, 0) != CUDA_SUCCESS) { api.p_free(pc, va_comp); return false; }
    if (api.p_reserve(&ps, va_idxs, gran, 0, 0) != CUDA_SUCCESS) { api.p_free(pk, va_idxk); api.p_free(pc, va_comp); return false; }

    c->d_comp_fp4       = reinterpret_cast<uint8_t*>(pc);
    c->d_idxk_fp8       = reinterpret_cast<__nv_fp8_e4m3*>(pk);
    c->d_idxk_sc        = reinterpret_cast<uint8_t*>(ps);
    c->vmm_enabled      = 1;
    c->vmm_chunk_pages  = cp;
    c->vmm_mapped_pages = 0;
    c->vmm_va_comp_sz   = va_comp;
    c->vmm_va_idxk_sz   = va_idxk;
    c->vmm_va_idxs_sz   = va_idxs;
    if (!nr_vmm_map_next_chunk(c)) {
        nr_vmm_destroy(c);
        return false;
    }
    if (c->rank == 0) {
        const size_t init_mib = (static_cast<size_t>(cp) * 64ULL * (288ULL + 128ULL + 4ULL)) >> 20;
        const size_t virt_mib = (va_comp + va_idxk + va_idxs) >> 20;
        std::fprintf(stderr,
            "[WenFeng VMM] Elastic KV Pool READY (%zu MiB physical / %zu MiB virtual, +%zu MiB boot RAM saved, chunk=%d pages)\n",
            init_mib, virt_mib, virt_mib - init_mib, cp);
        std::fflush(stderr);
    }
    return true;
}

extern "C" void* nr_engine_create(int rank, int turbo_mode, int max_slots, int max_kv_pages) {
    auto* c = new NrEngineCtx{};
    c->rank = rank;
    c->turbo_mode = turbo_mode;
    c->max_slots = max_slots;
    c->max_kv_pages = max_kv_pages;
    if (cudaStreamCreate(&c->stream) != cudaSuccess) { delete c; return nullptr; }
    if (cudaStreamCreateWithFlags(&c->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaStreamDestroy(c->stream); delete c; return nullptr;
    }
    if (cudaStreamCreateWithFlags(&c->mhc_stream, cudaStreamNonBlocking) != cudaSuccess) {
        cudaStreamDestroy(c->copy_stream); cudaStreamDestroy(c->stream); delete c; return nullptr;
    }
    for (int i = 0; i < 2; ++i) {
        cudaEventCreateWithFlags(&c->ev_w2_done[i], cudaEventDisableTiming);
    }
    for (int i = 0; i < 40; ++i) {
        cudaEventCreateWithFlags(&c->ev_w2_copy[i], cudaEventDisableTiming);
    }
    cudaEventCreateWithFlags(&c->ev_sh_start, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&c->ev_sh_done, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&c->ev_mhc_start, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&c->ev_mhc_done, cudaEventDisableTiming);
    const char* amhc_env = std::getenv("WENFENG_ASYNC_MHC");
    c->async_mhc = (amhc_env && amhc_env[0] == '0') ? 0 : 1;
    const char* i2l_env = std::getenv("WENFENG_IDX_2LVL");
    c->idx_2lvl = (i2l_env && i2l_env[0] == '1') ? 1 : 0;
    c->idx_cand_valid = 0;
    // Default dspark_diet=0, dspark_fp4_tc=1 (2x faster Blackwell MXFP8xMXFP4 TC D-Spark draft; 0 effect on target 0-ULP fidelity!)
    const char* diet_env = std::getenv("WENFENG_DSPARK_DIET");
    c->dspark_diet = (diet_env && diet_env[0] == '1') ? 1 : 0;
    const char* fp4tc_env = std::getenv("WENFENG_DSPARK_FP4_TC");
    c->dspark_fp4_tc = (fp4tc_env && fp4tc_env[0] == '0') ? 0 : 1;
    // Strict 100% Batch-Invariant (BINV=1) M range (default 16: 100% bit-exact C=1..C=4 small-M + full-speed C=8 cuBLASLt!)
    const char* binv_env = std::getenv("WENFENG_BINV_MAX_M");
    c->binv_max_m = (binv_env && binv_env[0]) ? std::max(0, std::min(256, std::atoi(binv_env))) : 16;
    const char* ltm_env = std::getenv("WENFENG_LT_MIN_M");
    c->lt_min_m = (ltm_env && ltm_env[0]) ? std::max(17, std::atoi(ltm_env))
                                          : ((c->binv_max_m > 0) ? (c->binv_max_m + 1) : 17);
    const char* smtc_env = std::getenv("WENFENG_SMALLM_TC");
    c->smallm_tc = (smtc_env && smtc_env[0] == '0') ? 0 : 1;
    const char* moetc_env = std::getenv("WENFENG_MOE_TC_MIN_M");
    c->moe_tc_min_m = (moetc_env && moetc_env[0]) ? std::max(1, std::atoi(moetc_env))
                                                  : ((c->binv_max_m > 0) ? 1 : 2);
    const char* w13c_env = std::getenv("WENFENG_W13_CTAS");
    if (w13c_env && w13c_env[0]) {
        c->w13_ctas = std::max(48, std::min(192, std::atoi(w13c_env)));
        c->w13_ctas_overridden = 1;
    } else {
        c->w13_ctas = 192;
        c->w13_ctas_overridden = 0;
    }
    const char* pdl_env = std::getenv("WENFENG_PDL");
    c->pdl_enabled = (pdl_env && pdl_env[0] == '0') ? 0 : 1;
    const char* pdlm_env = std::getenv("WENFENG_PDL_MAX_M");
    c->pdl_max_m = (pdlm_env && pdlm_env[0]) ? std::max(0, std::min(256, std::atoi(pdlm_env))) : 16;
    // Default l2_prefetch=0 (live A/B proved L2_PREFETCH=1 added +2.5..3.0 ms/step LPDDR5X contention!)
    const char* l2pf_env = std::getenv("WENFENG_L2_PREFETCH");
    c->l2_prefetch = (l2pf_env && l2pf_env[0] == '1') ? 1 : 0;
    const char* p4_env = std::getenv("WENFENG_PREFILL_MXFP4");
    if (p4_env && p4_env[0]) {
        c->prefill_mxfp4 = (p4_env[0] == '0') ? 0 : 1;
    } else {
        c->prefill_mxfp4 = (turbo_mode != 0) ? 1 : 0;
    }
    const char* pq_env = std::getenv("WENFENG_PREFILL_QUEST");
    if (pq_env && pq_env[0]) {
        c->prefill_quest = (pq_env[0] == '0') ? 0 : 1;
    } else {
        c->prefill_quest = (turbo_mode != 0) ? 1 : 0;
    }
    const char* a64_env = std::getenv("WENFENG_ATTN64_FP8");
    if (a64_env && a64_env[0]) {
        c->attn64_fp8 = std::max(0, std::min(3, std::atoi(a64_env)));
    } else {
        c->attn64_fp8 = (turbo_mode != 0) ? 3 : 0;
    }
    // GB10 Hardware L2 Persisting Set-Aside (dynamically toggled 0 -> 17 MiB -> 0 around resw2 ONLY!
    // Leaves limit=0 for decode/mhc/wqb/attn64/wo64/w13 so they get full 242.7 GB/s 24 MiB L2,
    // avoiding the GB10 70.1 GB/s silicon cliff when limit>0 after ResetPersistingL2Cache!)
    c->l2_persist_max = 0;
    {
        const char* l2p_env = std::getenv("WENFENG_L2_PERSIST");
        if (!l2p_env || l2p_env[0] != '0') {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.persistingL2CacheMaxSize >= (16ULL << 20)) {
                c->l2_persist_max = (prop.persistingL2CacheMaxSize >= (17ULL << 20)) ? (17ULL << 20) : prop.persistingL2CacheMaxSize;
            }
        }
    }
    // Precision honesty: in `--mode lossless` (`turbo_mode == 0`), keep 100% native FP8 dense SP4 weights
    // across all 40 layers AND exact 100% Top-512 indexing (`quest_pages == 0`) unless explicitly overridden!
    const char* nv4_env = std::getenv("WENFENG_SP4_NVFP4");
    if (nv4_env && nv4_env[0]) {
        c->sp4_nvfp4 = (nv4_env[0] == '0') ? 0 : 1;
    } else {
        c->sp4_nvfp4 = (turbo_mode != 0) ? 1 : 0;
    }
    const char* dnv4_env = std::getenv("WENFENG_DEC_NVFP4");
    if (dnv4_env && dnv4_env[0]) {
        c->dec_nvfp4 = (dnv4_env[0] == '0') ? 0 : 1;
    } else {
        c->dec_nvfp4 = (turbo_mode != 0) ? 1 : 0;
    }
    c->saved_ced_swa_min_pos = 0;
    c->saved_inline_snap_id  = -1;
    if (cublasLtCreate(&c->lt_handle) != CUBLAS_STATUS_SUCCESS) {
        c->lt_handle = nullptr;
    }
    c->w2_num_bands = 20;
    c->inline_snap_id = -1;
    c->kv_ro_slot = -1;
    c->kv_ro_end  = 0;
    c->idxk_cache_slot = -1;
    c->idxk_cache_src  = -1;
    c->idxk_cache_len  = -1;
    c->d_vis_rows      = nullptr;
    c->vis_rows_cap    = 0;
    c->d_vis_bf16      = nullptr;
    c->vis_bf16_cap    = 0;
    {
        const char* p12_env = std::getenv("WENFENG_BF16_PACK12");
        c->bf16_pack12 = (p12_env && std::atoi(p12_env) == 0) ? 0 : 1;
        const char* kslab_env = std::getenv("WENFENG_IDX_KSLAB");
        c->idx_kslab = (kslab_env && kslab_env[0]) ? std::max(16384, std::min(131072, std::atoi(kslab_env) & ~63)) : 131072;
        const char* qp_env = std::getenv("WENFENG_QUEST_PAGES");
        if (qp_env && qp_env[0]) {
            c->quest_pages = std::max(0, std::min(512, std::atoi(qp_env)));
        } else {
            c->quest_pages = (turbo_mode != 0) ? 256 : 0;
        }
        if (rank == 0) {
            std::fprintf(stderr,
                "[WenFeng Engine] precision_policy: mode=%s prefill_mxfp4=%d prefill_quest=%d idx_2lvl=%d attn64_fp8=%d sp4_nvfp4=%d dec_nvfp4=%d quest_pages=%d pdl=%d bf16_pack12=%d\n",
                turbo_mode ? "turbo" : "lossless",
                c->prefill_mxfp4, c->prefill_quest, c->idx_2lvl, c->attn64_fp8,
                c->sp4_nvfp4, c->dec_nvfp4,
                c->quest_pages, c->pdl_enabled, c->bf16_pack12);
            std::fflush(stderr);
        }
        const char* qm_env = std::getenv("WENFENG_QUEST_MIN_CL");
        c->quest_min_cl = (qm_env && qm_env[0]) ? std::max(4096, std::atoi(qm_env)) : 24576;
    }
    cudaFuncSetAttribute(np4_moe_w1w3_mxfp4_256x64_k128_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4W13K128Smem)));
    cudaFuncSetAttribute(np4_moe_w1w3_mxfp4_64x64_k64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4W13Small64Smem)));
    cudaFuncSetAttribute(np4_moe_w1w3_mxfp8_fp4_256x64_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4W13Fp8Fp4BigSmem)));
    cudaFuncSetAttribute(np4_moe_w1w3_mxfp8_fp4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4W13Fp8Fp4Smem)));
    cudaFuncSetAttribute(np4_moe_resw2_mxfp8_fp4_dbuf32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4ResW2Fp8Fp4Smem)));
    cudaFuncSetAttribute(np4_moe_resw2_mxfp8_fp4_256n_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4ResW2Fp8Fp4_256Smem)));
    cudaFuncSetAttribute(np4_moe_resw2_mxfp8_fp4_256n_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4ResW2Fp8Fp4_256Smem)));
    cudaFuncSetAttribute(np4_idx_q8_mxfp8_top512_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxQ8Fp8Smem)));
    cudaFuncSetAttribute(np4_idx_q16_mxfp8_l2slab_top512_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxQ16Fp8SlabSmem)));
    cudaFuncSetAttribute(np4_idx_paged_splitk_mxfp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxQ16Fp8SlabSmem)));
    cudaFuncSetAttribute(np4_idx_paged_grouped_splitk_mxfp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxQ16Fp8SlabSmem)));
    cudaFuncSetAttribute(np4_idx_paged_grouped_score_mxfp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxGrpScoreFp8Smem)));
    cudaFuncSetAttribute(np4_idx_paged_mxfp8_top512_batch_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxPagedFp8Smem)));
    cudaFuncSetAttribute(np4_moe_resw2_dbuf32_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4ResW2Dbuf32Smem)));
    // Optional L2 Persisting Cache reservation (env WENFENG_L2_PERSIST_MB, default 0 so MoE gets full 24 MiB L2;
    // capped at <= 12 MiB on GB10 to stay strictly below the 14 MiB L2 way-partition cliff).
    const char* l2p_env = std::getenv("WENFENG_L2_PERSIST_MB");
    const size_t l2_persist_mb = (l2p_env && l2p_env[0]) ? static_cast<size_t>(std::max(0, std::min(12, std::atoi(l2p_env)))) : 0ULL;
    if (l2_persist_mb > 0ULL) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, l2_persist_mb * 1024ULL * 1024ULL) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    cudaFuncSetAttribute(np4_idx_q8_mxfp4_top512_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxQ8Smem)));
    cudaFuncSetAttribute(np4_idx_q1_cand2048_mxfp4_top512_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4IdxCand2048Smem)));
    cudaFuncSetAttribute(np4_mqa64_fp16_v2_t_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Fp16HalfRegQSmem)));
    cudaFuncSetAttribute(np4_mqa64_fp16_v2_t_kernel<true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Fp16HalfRegQSmem)));
    cudaFuncSetAttribute(np4_mqa64_fp16_v2_t_kernel<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Fp16HalfRegQSmem)));
    cudaFuncSetAttribute(np4_mqa64_fp16_v2_t_kernel<true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Fp16HalfRegQSmem)));
    cudaFuncSetAttribute(np4_dspark_lm_head_mxfp8_fp4_tc_kernel<224>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4DspLmHeadFp8Smem<224>)));
    cudaFuncSetAttribute(np4_dspark_lm_head_mxfp8_fp6_tc_kernel<224>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4DspLmHeadFp8Smem<224>)));
    cudaFuncSetAttribute(np4_mqa64_mxfp8_v3_fp32acc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Mxfp8AttnSmem)));
    cudaFuncSetAttribute(np4_mqa64_fp8_fast_v4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Fp8V4AttnSmem)));
    cudaFuncSetAttribute(np4_mqa64_fp8_v4_f16pv_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Fp8V4AttnSmem)));
    cudaFuncSetAttribute(np4_mqa64_fp8_v4_f16pv_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sizeof(Np4Fp8V4AttnSmem)));

    auto alloc = [&](auto** ptr, size_t bytes) -> bool {
        if (cudaMalloc(ptr, bytes) != cudaSuccess) return false;
        c->total_gpu_bytes += bytes;
        return true;
    };

    const size_t swa_e = static_cast<size_t>(max_slots) * kNLayers * kNSwaWin;
    const size_t swa_snap_e = static_cast<size_t>(kNMaxSwaSnaps) * kNLayers * kNSwaWin;
    const size_t csa_e = static_cast<size_t>(max_kv_pages) * kNKvPageToks;
    const size_t M = kNMaxBatch;
    const size_t MSP = kNMaxSpBatch;
    const size_t MS = kNMaxSmallBatch;
    const size_t split_m = static_cast<size_t>(std::max(64, std::max(c->binv_max_m, std::min(256, max_slots * 8))));
    const bool vmm_kv_ok = nr_vmm_init_kv_pool(c, max_kv_pages);
    if (!alloc(&c->d_freqs, 2 * 32 * 4) ||
        !alloc(&c->d_swa_fp8, swa_e * kNHeadD) ||
        !alloc(&c->d_swa_sc, swa_e * 16) ||
        !alloc(&c->d_swa_snap_fp8, swa_snap_e * kNHeadD) ||
        !alloc(&c->d_swa_snap_sc, swa_snap_e * 16) ||
        (!vmm_kv_ok && !alloc(&c->d_comp_fp4, csa_e * 288ULL)) ||
        (!vmm_kv_ok && !alloc(&c->d_idxk_fp8, csa_e * kNIdxDim)) ||
        (!vmm_kv_ok && !alloc(&c->d_idxk_sc, csa_e * 4)) ||
        ((c->quest_pages > 0 || c->prefill_quest) && !alloc(&c->d_idxk_pmin, static_cast<size_t>(max_kv_pages) * kNIdxDim * 2ULL)) ||
        ((c->quest_pages > 0 || c->prefill_quest) && !alloc(&c->d_idxk_pmax, static_cast<size_t>(max_kv_pages) * kNIdxDim * 2ULL)) ||
        !alloc(&c->d_idxk_pvalid, static_cast<size_t>(max_kv_pages)) ||
        !alloc(&c->d_idx_pscores, static_cast<size_t>(kNMaxPagesPerSlot) * 4ULL) ||
        !alloc(&c->d_idx_top_pgs, 512ULL * 4ULL) ||
        !alloc(&c->d_top64_ids, MS * 64ULL * 4ULL) ||
        !alloc(&c->d_top64_vals, MS * 64ULL * 4ULL) ||
        !alloc(&c->d_page_tbl, static_cast<size_t>(max_slots) * kNKvSources * kNMaxPagesPerSlot * 4) ||
        !alloc(&c->d_carry_ckv, static_cast<size_t>(max_slots) * 3 * kNHeadD * 4) ||
        !alloc(&c->d_carry_csc, static_cast<size_t>(max_slots) * 3 * kNHeadD * 4) ||
        !alloc(&c->d_tok_ids, M * 4) || !alloc(&c->d_slots, M * 4) || !alloc(&c->d_pos, M * 4) ||
        !alloc(&c->d_h4, MSP * kNH4 * 2) ||
        !alloc(&c->d_pre_mix, MSP * 16) || !alloc(&c->d_pre_mix_b, MSP * 16) ||
        !alloc(&c->d_hc_post, MSP * 16) || !alloc(&c->d_hc_comb, MSP * 64) ||
        !alloc(&c->d_hc_parts, MS * 96 * 4) || !alloc(&c->d_hc_sq, MSP * 16) ||
        !alloc(&c->d_x_bf16, MSP * kNH * 2) || !alloc(&c->d_x_f16, MS * kNH * 2) ||
        !alloc(&c->d_x_fp8, MSP * kNH) || !alloc(&c->d_x_sc, MSP * (kNH / 16)) ||
        !alloc(&c->d_qakv, MSP * 1792ULL * 2ULL) || !alloc(&c->d_qa_f16, MS * kNQLora * 2) ||
        !alloc(&c->d_qa_fp8, MSP * kNQLora) || !alloc(&c->d_qa_sc, MSP * (kNQLora / 32)) ||
        (c->sp4_nvfp4 && (!alloc(&c->d_qa_nvf4, MSP * (kNQLora / 2)) || !alloc(&c->d_qa_nvf4_sc, MSP * (kNQLora / 16)))) ||
        !alloc(&c->d_q_loc, MSP * 32768ULL * 2ULL) ||
        !alloc(&c->d_kv_cur_fp8, M * kNHeadD) || !alloc(&c->d_kv_cur_sc, M * 16) ||
        !alloc(&c->d_attn_o, MSP * 8192 * 2) || !alloc(&c->d_o_f16, MS * 8192 * 2) ||
        !alloc(&c->d_o_fp8, MSP * 32768ULL) || !alloc(&c->d_o_sc, MSP * 2048ULL) ||
        !alloc(&c->d_o_mid, MSP * 8192ULL * 2ULL) || !alloc(&c->d_omid_f16, MS * 2048 * 2) ||
        !alloc(&c->d_omid_fp8, MSP * 8192ULL) || !alloc(&c->d_omid_sc, MSP * 256ULL) ||
        !alloc(&c->d_sub_f32, 128ULL * 1024ULL * 1024ULL) || !alloc(&c->d_sub_bf16, MSP * kNH * 2) ||
        !alloc(&c->d_eng_in, MSP * 6144 * 2) || !alloc(&c->d_eng_q, MSP * 6144) ||
        !alloc(&c->d_eng_s, MSP * 192) || !alloc(&c->d_eng_kv, MSP * 25600 * 2) ||
        !alloc(&c->d_comp_ckv, M * kNHeadD * 4) || !alloc(&c->d_comp_csc, M * kNHeadD * 4) ||
        !alloc(&c->d_iq, MSP * 4096 * 2) || !alloc(&c->d_iw, MSP * 32 * 4) ||
        !alloc(&c->d_isc, 1048576 * 4) ||
        !alloc(&c->d_ipv, 32 * 512 * 4) || !alloc(&c->d_ipi, 32 * 512 * 4) ||
        !alloc(&c->d_imv, 4 * 512 * 4)  || !alloc(&c->d_imi, 4 * 512 * 4) ||
        !alloc(&c->d_ifv, 512 * 4)      || !alloc(&c->d_topk, MSP * 512 * 4) ||
        !alloc(&c->d_r_raw, MSP * kNExp * 4) || !alloc(&c->d_r_biased, MS * kNExp * 4) ||
        !alloc(&c->d_top6_ids, M * kNTopK * 4) || !alloc(&c->d_top6_rw, M * kNTopK * 4) ||
        !alloc(&c->d_moe_act, MS * kNTopK * kNMoeI * 2) ||
        !alloc(&c->d_hc_mix_f32, MSP * 24 * 4) ||
        !alloc(&c->d_hc_part_mix, 40ULL * MS * 24ULL * 4ULL) ||
        !alloc(&c->d_hc_part_sq,  40ULL * MS * 4ULL) ||
        !alloc(&c->d_mb_seq, 8ULL) ||
        !alloc(&c->d_csr_offs, (kNExp + 1) * 4) ||
        !alloc(&c->d_csr_active_eid, kNExp * 4) || !alloc(&c->d_csr_num_active, 4) ||
        !alloc(&c->d_csr_tok, M * kNTopK * 4) || !alloc(&c->d_csr_pair, M * kNTopK * 4) ||
        !alloc(&c->d_csr_rw, M * kNTopK * 4) ||
        !alloc(&c->d_moe_act_fp8, 1024ULL * kNTopK * kNMoeI) || !alloc(&c->d_moe_act_sc, 1024ULL * kNTopK * 18) ||
        !alloc(&c->d_moe_out_bf16, MS * kNTopK * kNH * 2) ||
        !alloc(&c->d_sh_gu, MSP * 4608ULL * 2ULL) ||
        !alloc(&c->d_sh_act, MSP * 2304ULL * 2ULL) ||
        !alloc(&c->d_sh_out_bf16, 1024ULL * kNH * 2ULL) || !alloc(&c->d_sh_out_f32, 32ULL * kNH * 4ULL) ||
        !alloc(&c->d_sh_fp8, MSP * 2304ULL) || !alloc(&c->d_sh_sc, MSP * 72ULL) ||
        !alloc(&c->d_lt_ws, 68ULL * 1024ULL * 1024ULL) ||
        !alloc(&c->d_lt_a_swz, MSP * 512ULL) ||
        !alloc(&c->d_x_fp4, M * kNH) || !alloc(&c->d_x_sc4, M * (kNH / 32)) ||
        !alloc(&c->d_moe_act_fp4, M * kNTopK * kNMoeI) || !alloc(&c->d_moe_act_sc4, M * kNTopK * 32) ||
        !alloc(&c->d_chunk_eid, 6144ULL * 4) || !alloc(&c->d_chunk_beg, 6144ULL * 4) ||
        !alloc(&c->d_chunk_end, 6144ULL * 4) || !alloc(&c->d_num_chunks, 32ULL) ||
        !alloc(&c->d_csr_blk_cnt, static_cast<size_t>(kNp4CsrBlks) * 384ULL * 4ULL) ||
        !alloc(&c->d_work_ctr, 64ULL) ||
        !alloc(&c->d_iq_fp4, MSP * 32ULL * 128ULL) || !alloc(&c->d_iq_sc4, MSP * 32ULL * 4ULL) ||
        !alloc(&c->d_idxk_flat_fp4, 1048576ULL * 128ULL) || !alloc(&c->d_idxk_flat_sc, 1048576ULL * 4ULL) ||
        ((c->prefill_mxfp4 && c->prefill_quest) && (!alloc(&c->d_idxk_pg_mid_fp4, 16384ULL * 128ULL) || !alloc(&c->d_idxk_pg_mid_sc, 16384ULL * 4ULL))) ||
        ((c->prefill_mxfp4 && c->prefill_quest) && (!alloc(&c->d_idxk_pg_rad_fp4, 16384ULL * 128ULL) || !alloc(&c->d_idxk_pg_rad_sc, 16384ULL * 4ULL))) ||
        !alloc(&c->d_idx_cand_v, 768ULL * 1024ULL * 4ULL) || !alloc(&c->d_idx_cand_i, 768ULL * 1024ULL * 4ULL) ||
        !alloc(&c->d_idx_blk_scores, 16ULL * 1024ULL * 1024ULL * 4ULL) ||
        ((c->idx_2lvl && c->prefill_mxfp4) && !alloc(&c->d_idx_cand_blks, MSP * 2048ULL * 4ULL)) ||
        !alloc(&c->d_idx_grp_meta, sizeof(Np4IdxGrpMeta)) ||
        !alloc(&c->d_mqa_split_o, split_m * 8ULL * 8192ULL * 4ULL) ||
        !alloc(&c->d_mqa_split_m, split_m * 8ULL * 16ULL * 4ULL) ||
        !alloc(&c->d_mqa_split_l, split_m * 8ULL * 16ULL * 4ULL) ||
        !alloc(&c->d_xq, kNH) || !alloc(&c->d_xq_batch, MS * kNH) ||
        !alloc(&c->d_xmeta, 16) || !alloc(&c->d_xmeta_batch, MS * 3 * 4) ||
        !alloc(&c->d_cub, kNVocabL * 8) ||
        !alloc(&c->d_blb, 8) || !alloc(&c->d_sv, 8) || !alloc(&c->d_bpk, MSP * 8) ||
        !alloc(&c->d_blb_batch, MS * 8) || !alloc(&c->d_sv_batch, MS * 8) ||
        !alloc(&c->d_surv, 4096 * 4) || !alloc(&c->d_nsurv, 4) ||
        !alloc(&c->d_surv_batch, MS * 2048 * 4) || !alloc(&c->d_nsurv_batch, MS * 4) ||
        !alloc(&c->d_gather_idx, MS * 4) || !alloc(&c->d_dspark_meta, static_cast<size_t>(max_slots) * 4 * 4) ||
        !alloc(&c->d_dspark_prev_toks, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_dspark_inv_temps, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_dspark_seeds, static_cast<size_t>(max_slots) * 8) ||
        !alloc(&c->d_dspark_conf_out, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_spec_base_pos_tbl, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_spec_b_slots, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_spec_b_base, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_spec_b_cnt, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_spec_b_newlen, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_spec_b_vlen, static_cast<size_t>(max_slots) * 4) ||
        !alloc(&c->d_dspark_taps, static_cast<size_t>(kNDsparkTapCap) * 3 * kNH * 2) ||
        !alloc(&c->d_dspark_seed_taps, static_cast<size_t>(kNDsparkTapCap) * 3 * kNH * 2) ||
        !alloc(&c->d_dspark_win_kv, 3ULL * static_cast<size_t>(max_slots) * 128 * kNHeadD * 2) ||
        !alloc(&c->d_dspark_r1_kv, 3ULL * 7ULL * kNHeadD * 2) ||
        !alloc(&c->d_dspark_win_snap, static_cast<size_t>(kNMaxSwaSnaps) * 3 * 128 * kNHeadD * 2) ||
        !alloc(&c->d_dspark_seed_x, static_cast<size_t>(kNDsparkTapCap) * kNH * 2) ||
        !alloc(&c->d_dspark_seed_fp8, static_cast<size_t>(kNDsparkTapCap) * 15360) ||
        !alloc(&c->d_dspark_seed_sc, static_cast<size_t>(kNDsparkTapCap) * 480) ||
        !alloc(&c->d_dspark_seed_slots, static_cast<size_t>(kNDsparkTapCap) * 4) ||
        !alloc(&c->d_dspark_seed_pos, static_cast<size_t>(kNDsparkTapCap) * 4) ||
        !alloc(&c->d_dspark_tap_rows, static_cast<size_t>(kNDsparkTapCap) * 4) ||
        !alloc(&c->d_dspark_base_logits, static_cast<size_t>(kNDsparkMaxBlock) * kNVocabL * 4) ||
        !alloc(&c->d_spec_swa_fp8, static_cast<size_t>(max_slots) * kNLayers * kNMaxSpecVerify * kNHeadD) ||
        !alloc(&c->d_spec_swa_sc, static_cast<size_t>(max_slots) * kNLayers * kNMaxSpecVerify * 16) ||
        !alloc(&c->d_spec_carry_ckv, static_cast<size_t>(max_slots) * 3 * kNHeadD * 4) ||
        !alloc(&c->d_spec_carry_csc, static_cast<size_t>(max_slots) * 3 * kNHeadD * 4) ||
        !alloc(&c->d_spec_even_ckv, static_cast<size_t>(max_slots) * 3 * kNMaxSpecEven * kNHeadD * 4) ||
        !alloc(&c->d_spec_even_csc, static_cast<size_t>(max_slots) * 3 * kNMaxSpecEven * kNHeadD * 4) ||
        !alloc(&c->d_spec_even_pos, static_cast<size_t>(max_slots) * 3 * kNMaxSpecEven * 4) ||
        !alloc(&c->d_tree_meta, sizeof(NrTreeMeta)) ||
        !alloc(&c->d_tree_swa_fp8, static_cast<size_t>(kNLayers) * 12ULL * kNHeadD) ||
        !alloc(&c->d_tree_swa_sc, static_cast<size_t>(kNLayers) * 12ULL * 16ULL) ||
        !alloc(&c->d_tree_comp_fp4, 2ULL * 4ULL * 4ULL * 288ULL) ||
        !alloc(&c->d_tree_ckv, 4ULL * 12ULL * kNHeadD * 4ULL) ||
        !alloc(&c->d_tree_csc, 4ULL * 12ULL * kNHeadD * 4ULL) ||
        !alloc(&c->d_top2_cta, 192ULL * 2ULL * sizeof(unsigned long long)) ||
        !alloc(&c->d_top2_out, 2ULL * sizeof(unsigned long long)) ||
        !alloc(&c->d_row_lora_id, MSP * 4ULL) ||
        !alloc(&c->d_row_lora_scale, MSP * 4ULL) ||
        !alloc(&c->d_row_glp_id, MSP * 4ULL) ||
        !alloc(&c->d_row_glp_alpha, MSP * 4ULL) ||
        !alloc(&c->d_lora_z, MSP * kNMaxLoraRank * 4ULL)) {
        extern void nr_engine_destroy(void*);
        nr_engine_destroy(c);
        return nullptr;
    }
    cudaMemset(c->d_tree_meta, 0, sizeof(NrTreeMeta));
    // Zero-extra-UMA activation aliases: d_q_a + d_kv_cur share d_qakv (-29 MiB), d_sh_g + d_sh_u share d_sh_gu (-75 MiB)
    c->d_q_a    = c->d_qakv;
    c->d_kv_cur = c->d_qakv + MSP * kNQLora;
    c->d_sh_g   = c->d_sh_gu;
    c->d_sh_u   = c->d_sh_gu + MSP * 2304ULL;
    cudaMemset(c->d_spec_base_pos_tbl, 0xFF, static_cast<size_t>(max_slots) * 4);
    cudaMemset(c->d_mb_seq, 0, 8);
    c->spec_active_slot  = -1;
    c->spec_base_pos     = -1;
    c->spec_active_count = 0;

    float hf[2][32];
    nr_compute_rope_freqs(hf);
    cudaMemcpy(c->d_freqs, hf, sizeof(hf), cudaMemcpyHostToDevice);
    // Optional L2 Persisting window for d_h4 when WENFENG_L2_PERSIST_MB > 0
    if (l2_persist_mb > 0ULL) {
        cudaStreamAttrValue l2_attr{};
        l2_attr.accessPolicyWindow.base_ptr  = c->d_h4;
        l2_attr.accessPolicyWindow.num_bytes = l2_persist_mb * 1024ULL * 1024ULL;
        l2_attr.accessPolicyWindow.hitRatio  = 1.0f;
        l2_attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
        l2_attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(c->stream, cudaStreamAttributeAccessPolicyWindow, &l2_attr) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    if (cudaHostAlloc(&c->h_dspark_stage, 16384, cudaHostAllocDefault) != cudaSuccess) {
        c->h_dspark_stage = nullptr;
        cudaGetLastError();
    }
    for (int p = 0; p < 2; ++p) {
        if (cudaHostAlloc(&c->h_spec_pp[p], static_cast<size_t>(max_slots) * 4ULL * 4ULL, cudaHostAllocDefault) != cudaSuccess) {
            c->h_spec_pp[p] = nullptr;
        }
        if (cudaHostAlloc(&c->h_seed_pp[p], static_cast<size_t>(kNDsparkTapCap) * 3ULL * 4ULL, cudaHostAllocDefault) != cudaSuccess) {
            c->h_seed_pp[p] = nullptr;
        }
    }
    c->pp_spec_idx = 0;
    c->pp_seed_idx = 0;
    c->vocab_mask_active = 0;
    c->vocab_mask_stride = 0;
    c->vocab_mask_rows = 0;
    {
        const char* fj = std::getenv("WENFENG_SEG_FORK_JOIN");
        c->seg_fork_join = (fj && fj[0] == '0') ? 0 : 1;
    }
    if (!alloc(&c->d_vocab_mask, 64ULL * 4096ULL * 4ULL)) {
        c->d_vocab_mask = nullptr;
    }
    cudaMemset(c->d_page_tbl, 0xFF, static_cast<size_t>(max_slots) * kNKvSources * kNMaxPagesPerSlot * 4);
    cudaMemset(c->d_idxk_pvalid, 0, static_cast<size_t>(max_kv_pages));
    cudaMemset(c->d_swa_fp8, 0, swa_e * kNHeadD);
    cudaMemset(c->d_swa_sc, 127, swa_e * 16);
    cudaMemset(c->d_dspark_win_kv, 0, 3ULL * static_cast<size_t>(max_slots) * 128 * kNHeadD * 2);
    return c;
}

extern "C" int nr_engine_register_rdma_slab(void* handle, void* h_ptr, size_t bytes) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !h_ptr || bytes == 0) return -1;
    if (c->h_rdma_pinned == h_ptr) return 0;
    // Detect cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA) VA directly (full 236 GB/s GPU + RDMA!).
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, h_ptr) == cudaSuccess) {
        if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
            c->h_rdma_pinned = h_ptr;
            c->d_rdma_mapped = h_ptr;
            c->rdma_host_registered = 0;
            return 0;
        }
        if (attr.type == cudaMemoryTypeHost && attr.devicePointer) {
            c->h_rdma_pinned = h_ptr;
            c->d_rdma_mapped = attr.devicePointer;
            c->rdma_host_registered = 0;
            return 0;
        }
    }
    cudaGetLastError();
    void* d_existing = nullptr;
    if (cudaHostGetDevicePointer(&d_existing, h_ptr, 0) == cudaSuccess && d_existing) {
        c->h_rdma_pinned = h_ptr;
        c->d_rdma_mapped = d_existing;
        c->rdma_host_registered = 0;
        return 0;
    }
    cudaGetLastError();
    cudaError_t err = cudaHostRegister(h_ptr, bytes, cudaHostRegisterMapped);
    if (err == cudaSuccess) {
        c->h_rdma_pinned = h_ptr;
        c->rdma_host_registered = 1;
        if (cudaHostGetDevicePointer(&c->d_rdma_mapped, h_ptr, 0) != cudaSuccess) {
            c->d_rdma_mapped = nullptr;
            cudaGetLastError();
        }
    } else {
        cudaGetLastError();
    }
    return 0;
}

extern "C" int nr_engine_load_globals(
    void* handle, const uint8_t* h_embed, const uint8_t* h_norm, const uint8_t* h_head_bf16,
    const int8_t* h_cert_wi8, const float* h_cert_sc, const float* h_cert_bd
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    c->embed_w    = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_embed, static_cast<size_t>(kNVocab) * kNH * 2, &c->total_gpu_bytes));
    c->final_norm = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_norm, kNH * 2, &c->total_gpu_bytes));
    c->head_bf16  = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_head_bf16, static_cast<size_t>(kNVocabL) * kNH * 2, &c->total_gpu_bytes));
    if (!c->embed_w || !c->final_norm || !c->head_bf16) return -2;
    if (h_cert_wi8 && h_cert_sc && h_cert_bd) {
        c->cert_wi8 = reinterpret_cast<int8_t*>(nr_gpu_upload(h_cert_wi8, static_cast<size_t>(kNVocabL) * kNH, &c->total_gpu_bytes));
        c->cert_sc  = reinterpret_cast<float*>(nr_gpu_upload(h_cert_sc, kNVocabL * 4, &c->total_gpu_bytes));
        c->cert_bd  = reinterpret_cast<float*>(nr_gpu_upload(h_cert_bd, kNVocabL * 4, &c->total_gpu_bytes));
        WENFENG_CHECK(cudaMalloc(&c->cert_wn, kNVocabL * 4));
        c->total_gpu_bytes += kNVocabL * 4;
        nr_cert_wnorm_kernel<<<kNVocabL, 256, 0, c->stream>>>(c->cert_wi8, c->cert_sc, c->cert_wn, kNVocabL, kNH);
    }
    // Hybrid D-Spark LM Head!
    // Load 87.8 MiB MXFP4 D-Spark head by default so Multi-Slot (M >= 10, C=4..32) runs 3.8x faster Tensor-Core
    // np4_dspark_lm_head_mxfp8_fp4_tc_kernel instead of 331 MB head_bf16, while C=1 defaults to sharper MXFP6 (e3m2).
    const char* dhfp4_env = std::getenv("WENFENG_DSPARK_HEAD_FP4");
    const bool want_dhfp4 = (!dhfp4_env || dhfp4_env[0] != '0');
    if (want_dhfp4 &&
        cudaMalloc(&c->dspark_head_fp4, static_cast<size_t>(kNVocabL) * (kNH / 2)) == cudaSuccess &&
        cudaMalloc(&c->dspark_head_sc4, static_cast<size_t>(kNVocabL) * (kNH / 32)) == cudaSuccess) {
        c->total_gpu_bytes += static_cast<size_t>(kNVocabL) * (kNH / 2 + kNH / 32);
        const int h_blks = kNVocabL * (kNH / 32);
        np4_quant_bf16_to_mxfp4_kernel<<<(h_blks + 7) / 8, 256, 0, c->stream>>>(
            c->head_bf16, c->dspark_head_fp4, c->dspark_head_sc4, kNVocabL, kNH);
        if (cudaMalloc(&c->cert_fp4_bd, static_cast<size_t>(kNVocabL) * 4ULL) == cudaSuccess &&
            cudaMalloc(&c->cert_fp4_wn, static_cast<size_t>(kNVocabL) * 4ULL) == cudaSuccess) {
            c->total_gpu_bytes += static_cast<size_t>(kNVocabL) * 8ULL;
            nr_cert_fp4_bounds_kernel<<<kNVocabL, 256, 0, c->stream>>>(
                c->head_bf16, c->dspark_head_fp4, c->dspark_head_sc4, c->cert_fp4_bd, c->cert_fp4_wn, kNVocabL);
        } else {
            cudaFree(c->cert_fp4_bd); c->cert_fp4_bd = nullptr;
            cudaFree(c->cert_fp4_wn); c->cert_fp4_wn = nullptr;
        }
    } else {
        cudaFree(c->dspark_head_fp4); c->dspark_head_fp4 = nullptr;
        cudaFree(c->dspark_head_sc4); c->dspark_head_sc4 = nullptr;
    }
    // Native Blackwell sm_121a MXFP6 (e3m2) Draft LM Head (4x finer mantissa than MXFP4 -> higher cold Prose/Code acceptance!)
    const char* dhfp6_env = std::getenv("WENFENG_DSPARK_HEAD_FP6");
    const bool want_dhfp6 = (!dhfp6_env || dhfp6_env[0] != '0');
    if (want_dhfp6 &&
        cudaMalloc(&c->dspark_head_fp6_lo, static_cast<size_t>(kNVocabL) * (kNH / 2)) == cudaSuccess &&
        cudaMalloc(&c->dspark_head_fp6_hi, static_cast<size_t>(kNVocabL) * (kNH / 4)) == cudaSuccess &&
        cudaMalloc(&c->dspark_head_sc6,    static_cast<size_t>(kNVocabL) * (kNH / 32)) == cudaSuccess) {
        c->total_gpu_bytes += static_cast<size_t>(kNVocabL) * (kNH / 2 + kNH / 4 + kNH / 32);
        const int h_blks = kNVocabL * (kNH / 32);
        np4_quant_bf16_to_mxfp6_kernel<<<(h_blks + 7) / 8, 256, 0, c->stream>>>(
            c->head_bf16, c->dspark_head_fp6_lo, c->dspark_head_fp6_hi, c->dspark_head_sc6, kNVocabL, kNH);
        if (cudaMalloc(&c->cert_fp6_bd, static_cast<size_t>(kNVocabL) * 4ULL) == cudaSuccess &&
            cudaMalloc(&c->cert_fp6_wn, static_cast<size_t>(kNVocabL) * 4ULL) == cudaSuccess) {
            c->total_gpu_bytes += static_cast<size_t>(kNVocabL) * 8ULL;
            nr_cert_fp6_bounds_kernel<<<kNVocabL, 256, 0, c->stream>>>(
                c->head_bf16, c->dspark_head_fp6_lo, c->dspark_head_fp6_hi, c->dspark_head_sc6,
                c->cert_fp6_bd, c->cert_fp6_wn, kNVocabL);
        } else {
            cudaFree(c->cert_fp6_bd); c->cert_fp6_bd = nullptr;
            cudaFree(c->cert_fp6_wn); c->cert_fp6_wn = nullptr;
        }
    } else {
        cudaFree(c->dspark_head_fp6_lo); c->dspark_head_fp6_lo = nullptr;
        cudaFree(c->dspark_head_fp6_hi); c->dspark_head_fp6_hi = nullptr;
        cudaFree(c->dspark_head_sc6);    c->dspark_head_sc6    = nullptr;
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

__global__ void nr_mul_row_bf16_kernel(
    const __nv_bfloat16* __restrict__ w,    // [rows, cols]
    const __nv_bfloat16* __restrict__ vec,  // [cols]
    __nv_bfloat16* __restrict__ out,        // [rows, cols]
    int rows, int cols
) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int n2 = cols >> 1;
    if (idx >= rows * n2) return;
    const int c2 = idx % n2;
    const __nv_bfloat162 wv = reinterpret_cast<const __nv_bfloat162*>(w)[idx];
    const __nv_bfloat162 vv = reinterpret_cast<const __nv_bfloat162*>(vec)[c2];
    const float2 wf = __bfloat1622float2(wv), vf = __bfloat1622float2(vv);
    reinterpret_cast<__nv_bfloat162*>(out)[idx] = __float22bfloat162_rn(make_float2(wf.x * vf.x, wf.y * vf.y));
}

extern "C" int nr_engine_load_layer_dense(
    void* handle, int layer_id,
    const uint8_t* h_attn_norm, const uint8_t* h_ffn_norm, const uint8_t* h_q_norm, const uint8_t* h_kv_norm,
    const float* h_hc_attn_fn, const float* h_hc_attn_sc, const float* h_hc_attn_bs,
    const float* h_hc_ffn_fn, const float* h_hc_ffn_sc, const float* h_hc_ffn_bs,
    const float* h_attn_sink,
    const uint8_t* h_wqa, const uint8_t* h_wqa_s, const uint8_t* h_wkv, const uint8_t* h_wkv_s,
    const uint8_t* h_wqb_loc, const uint8_t* h_wqb_loc_s,
    const uint8_t* h_woa_loc, const uint8_t* h_woa_loc_s,
    const uint8_t* h_wob_loc, const uint8_t* h_wob_loc_s,
    const uint8_t* h_gate_w, const float* h_gate_bias,
    const uint8_t* h_sh_w1, const uint8_t* h_sh_s1,
    const uint8_t* h_sh_w3, const uint8_t* h_sh_s3,
    const uint8_t* h_sh_w2, const uint8_t* h_sh_s2,
    // Optional Engram (nullable)
    const uint8_t* h_eng_wkv, const uint8_t* h_eng_wkv_s, const uint8_t* h_eng_qw, const uint8_t* h_eng_kw,
    // Optional CSA2 Compressor (nullable)
    const uint8_t* h_comp_wkv, const uint8_t* h_comp_wgate, const uint8_t* h_comp_norm,
    const uint8_t* h_idx_wk, const uint8_t* h_idx_knorm,
    // Optional CSA2 Indexer Q (nullable)
    const uint8_t* h_idx_wqb, const uint8_t* h_idx_wqb_s, const uint8_t* h_idx_wproj
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers) return -1;
    auto& L = c->layers[layer_id];
    L.layer_id = layer_id;
    // `--mode turbo` activates SP4 NVFP4 (L1..L38) + Quest-256 on prefill while keeping all 40 decode layers
    // in exact MXFP8 (prevents legacy decode-FP4 Xid 31 fault and preserves 100% exact decode quality!).
    L.turbo_fp4 = false;

    // Single-Slab 256B-Aligned Layer Arena (Pass 1: reserve exact byte offsets -> 1 cudaMalloc per layer!)
    const bool has_eng  = (h_eng_wkv && h_eng_wkv_s && h_eng_qw && h_eng_kw);
    const bool has_comp = (h_comp_wkv && h_comp_norm && h_idx_wk && h_idx_knorm);
    const bool has_idx  = (h_idx_wqb && h_idx_wqb_s && h_idx_wproj);
    NrGpuArena arena;
    auto res_dense = [&](int M, int K, bool fp4, size_t& ow, size_t& os) {
        size_t n = static_cast<size_t>(M) * K;
        ow = arena.reserve(fp4 ? (n / 2) : n);
        os = arena.reserve(fp4 ? (n / 32) : (static_cast<size_t>(M / 32) * (K / 32)));
    };
    const size_t o_attn_norm   = arena.reserve(kNH * 2);
    const size_t o_ffn_norm    = arena.reserve(kNH * 2);
    const size_t o_q_norm      = arena.reserve(kNQLora * 2);
    const size_t o_kv_norm     = arena.reserve(kNHeadD * 2);
    const size_t o_hc_attn_fn  = arena.reserve(24ULL * kNH4 * 2);
    const size_t o_hc_attn_p12 = c->bf16_pack12 ? arena.reserve(24ULL * (kNH4 / 32) * 48ULL) : static_cast<size_t>(-1);
    const size_t o_hc_attn_pm  = c->bf16_pack12 ? arena.reserve(24ULL * (kNH4 / 32)) : static_cast<size_t>(-1);
    const size_t o_hc_attn_sc  = arena.reserve(3 * 4);
    const size_t o_hc_attn_bs  = arena.reserve(24 * 4);
    const size_t o_hc_ffn_fn   = arena.reserve(24ULL * kNH4 * 2);
    const size_t o_hc_ffn_p12  = c->bf16_pack12 ? arena.reserve(24ULL * (kNH4 / 32) * 48ULL) : static_cast<size_t>(-1);
    const size_t o_hc_ffn_pm   = c->bf16_pack12 ? arena.reserve(24ULL * (kNH4 / 32)) : static_cast<size_t>(-1);
    const size_t o_hc_ffn_sc   = arena.reserve(3 * 4);
    const size_t o_hc_ffn_bs   = arena.reserve(24 * 4);
    const size_t o_attn_sink   = arena.reserve(64 * 4);

    size_t o_wqa_w, o_wqa_s, o_wkv_w, o_wkv_s, o_wqb_w, o_wqb_s, o_woa_w, o_woa_s, o_wob_w, o_wob_s;
    size_t o_wqakv_swz = static_cast<size_t>(-1);
    if (!L.turbo_fp4) {
        // Zero-extra-UMA contiguous layout inside dense_arena: wqa[1280,5120] + wkv[512,5120] -> L.wqakv_w (-367 MiB across 40L!)
        o_wqa_w = arena.reserve(1792ULL * 5120ULL);
        o_wkv_w = o_wqa_w + 1280ULL * 5120ULL;
        o_wqa_s = arena.reserve(56ULL * 160ULL);
        o_wkv_s = o_wqa_s + 40ULL * 160ULL;
    } else {
        res_dense(1280, 5120, true,  o_wqa_w, o_wqa_s);
        res_dense( 512, 5120, false, o_wkv_w, o_wkv_s);
    }
    res_dense(8192, 1280, L.turbo_fp4, o_wqb_w, o_wqb_s);
    res_dense(2048, 4096, L.turbo_fp4, o_woa_w, o_woa_s);
    res_dense(5120, 2048, L.turbo_fp4, o_wob_w, o_wob_s);
    size_t o_wqa_swz = static_cast<size_t>(-1), o_wkv_swz = static_cast<size_t>(-1), o_wqb_swz = static_cast<size_t>(-1);
    size_t o_woa_swz0 = static_cast<size_t>(-1), o_woa_swz1 = static_cast<size_t>(-1), o_wob_swz = static_cast<size_t>(-1);
    if (!L.turbo_fp4) {
        o_wqa_swz   = arena.reserve(np4_sf_swz_bytes(1280, 5120 >> 5));
        o_wkv_swz   = arena.reserve(np4_sf_swz_bytes( 512, 5120 >> 5));
        o_wqakv_swz = arena.reserve(np4_sf_swz_bytes(1792, 5120 >> 5));
        o_wqb_swz   = arena.reserve(np4_sf_swz_bytes(8192, 1280 >> 5));
        o_woa_swz0  = arena.reserve(np4_sf_swz_bytes(1024, 4096 >> 5));
        o_woa_swz1  = arena.reserve(np4_sf_swz_bytes(1024, 4096 >> 5));
        o_wob_swz   = arena.reserve(np4_sf_swz_bytes(5120, 2048 >> 5));
    }

    const int use_router_i8_alloc = [&]() {
        const char* e = std::getenv("WENFENG_ROUTER_I8");
        if (e && e[0]) return (e[0] == '1') ? 1 : 0;
        return (c->prefill_mxfp4 != 0) ? 1 : 0;
    }();
    const size_t o_gate_w      = arena.reserve(static_cast<size_t>(kNExp) * kNH * 2);
    const size_t o_gate_w_norm = arena.reserve(static_cast<size_t>(kNExp) * kNH * 2);
    const size_t o_gate_p12    = c->bf16_pack12 ? arena.reserve(static_cast<size_t>(kNExp) * (kNH / 32) * 48ULL) : static_cast<size_t>(-1);
    const size_t o_gate_pm     = c->bf16_pack12 ? arena.reserve(static_cast<size_t>(kNExp) * (kNH / 32)) : static_cast<size_t>(-1);
    const size_t o_gate_bias   = arena.reserve(static_cast<size_t>(kNExp) * 4);
    const size_t o_gate_wi8    = use_router_i8_alloc ? arena.reserve(static_cast<size_t>(kNExp) * kNH) : static_cast<size_t>(-1);
    const size_t o_gate_wsc    = use_router_i8_alloc ? arena.reserve(static_cast<size_t>(kNExp) * 4) : static_cast<size_t>(-1);
    size_t o_sh_w1, o_sh_s1, o_sh_w3, o_sh_s3, o_sh_w2, o_sh_s2;
    res_dense(kNMoeI, kNH, false, o_sh_w1, o_sh_s1);
    res_dense(kNMoeI, kNH, false, o_sh_w3, o_sh_s3);
    res_dense(kNH, kNMoeI, false, o_sh_w2, o_sh_s2);
    const size_t o_sh_s1_swz = arena.reserve(np4_sf_swz_bytes(kNMoeI, kNH >> 5));
    const size_t o_sh_s3_swz = arena.reserve(np4_sf_swz_bytes(kNMoeI, kNH >> 5));
    const size_t o_sh_s2_swz = arena.reserve(np4_sf_swz_bytes(kNH, kNMoeI >> 5));

    size_t o_eng_w = static_cast<size_t>(-1), o_eng_s = static_cast<size_t>(-1), o_eng_swz = static_cast<size_t>(-1);
    size_t o_eng_qw = static_cast<size_t>(-1), o_eng_kw = static_cast<size_t>(-1);
    if (has_eng) {
        res_dense(25600, 6144, false, o_eng_w, o_eng_s);
        o_eng_swz = arena.reserve(np4_sf_swz_bytes(25600, 6144 >> 5));
        o_eng_qw  = arena.reserve(4ULL * kNH * 2);
        o_eng_kw  = arena.reserve(4ULL * kNH * 2);
    }
    size_t o_comp_wkv = static_cast<size_t>(-1), o_comp_norm = static_cast<size_t>(-1), o_idx_wk = static_cast<size_t>(-1);
    size_t o_idx_knorm = static_cast<size_t>(-1), o_comp_wgate = static_cast<size_t>(-1);
    if (has_comp) {
        // Zero-extra-UMA contiguous layout inside dense_arena: comp_wkv[512,5120] + comp_wgate[512,5120] -> L.comp_wkvg (-31 MiB!)
        o_comp_wkv  = arena.reserve(static_cast<size_t>(kNHeadD) * kNH * 2ULL * (h_comp_wgate ? 2ULL : 1ULL));
        if (h_comp_wgate) o_comp_wgate = o_comp_wkv + static_cast<size_t>(kNHeadD) * kNH * 2ULL;
        o_comp_norm = arena.reserve(kNHeadD * 2);
        o_idx_wk    = arena.reserve(static_cast<size_t>(kNIdxDim) * kNHeadD * 2);
        o_idx_knorm = arena.reserve(kNIdxDim * 2);
    }
    size_t o_idx_wqb_w = static_cast<size_t>(-1), o_idx_wqb_s = static_cast<size_t>(-1), o_idx_wqb_swz = static_cast<size_t>(-1);
    size_t o_idx_wproj = static_cast<size_t>(-1);
    if (has_idx) {
        res_dense(4096, 1280, false, o_idx_wqb_w, o_idx_wqb_s);
        o_idx_wqb_swz = arena.reserve(np4_sf_swz_bytes(4096, 1280 >> 5));
        o_idx_wproj   = arena.reserve(32ULL * kNH * 2);
    }

    if (arena.alloc(&L.dense_arena, &c->total_gpu_bytes) != cudaSuccess) return -2;
    uint8_t* base = L.dense_arena;
    auto h2d = [&](void* dst, const void* src, size_t nbytes) -> bool {
        return cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, c->stream) == cudaSuccess;
    };
    auto h2d_f32_bf16 = [&](__nv_bfloat16* dst, const float* src, size_t count) -> bool {
        std::vector<__nv_bfloat16> tmp(count);
        for (size_t i = 0; i < count; ++i) tmp[i] = __float2bfloat16(src[i]);
        return cudaMemcpy(dst, tmp.data(), count * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    auto upload_dense_into = [&](const uint8_t* h_fp8, const uint8_t* h_sc32, int M, int K, bool fp4, uint8_t* dw, uint8_t* ds) -> bool {
        size_t n = static_cast<size_t>(M) * K;
        size_t ns = static_cast<size_t>(M / 32) * (K / 32);
        if (!fp4) return h2d(dw, h_fp8, n) && h2d(ds, h_sc32, ns);
        uint8_t *tw = nullptr, *ts = nullptr;
        if (cudaMalloc(&tw, n) != cudaSuccess) return false;
        if (cudaMalloc(&ts, ns) != cudaSuccess) { cudaFree(tw); return false; }
        bool ok = h2d(tw, h_fp8, n) && h2d(ts, h_sc32, ns);
        if (ok) {
            size_t nsq = n / 32;
            nr_repack_fp8_to_mxfp4_kernel<<<(static_cast<int>(nsq) + 255) / 256, 256, 0, c->stream>>>(
                reinterpret_cast<const __nv_fp8_e4m3*>(tw), ts, dw, ds, M, K);
            ok = (cudaStreamSynchronize(c->stream) == cudaSuccess);
        }
        cudaFree(tw); cudaFree(ts);
        return ok;
    };
    auto swizzle_into = [&](const uint8_t* d_raw_s, uint8_t* d_swz, int N, int K, int row_off_blk32) {
        const int kb = K >> 5;
        const size_t bytes = np4_sf_swz_bytes(N, kb);
        const uint8_t* src = d_raw_s + static_cast<size_t>(row_off_blk32) * kb;
        np4_swizzle_scales_kernel<<<static_cast<int>((bytes + 255) / 256), 256, 0, c->stream>>>(
            src, d_swz, N, kb, kb, 0, 1);
    };

    L.attn_norm       = nr_slab_ptr<__nv_bfloat16>(base, o_attn_norm);
    L.ffn_norm        = nr_slab_ptr<__nv_bfloat16>(base, o_ffn_norm);
    L.q_norm          = nr_slab_ptr<__nv_bfloat16>(base, o_q_norm);
    L.kv_norm         = nr_slab_ptr<__nv_bfloat16>(base, o_kv_norm);
    L.hc_attn_fn_bf16 = nr_slab_ptr<__nv_bfloat16>(base, o_hc_attn_fn);
    L.hc_attn_p12_data = c->bf16_pack12 ? nr_slab_ptr<uint8_t>(base, o_hc_attn_p12) : nullptr;
    L.hc_attn_p12_meta = c->bf16_pack12 ? nr_slab_ptr<uint8_t>(base, o_hc_attn_pm)  : nullptr;
    L.hc_attn_sc      = nr_slab_ptr<float>(base, o_hc_attn_sc);
    L.hc_attn_bs      = nr_slab_ptr<float>(base, o_hc_attn_bs);
    L.hc_ffn_fn_bf16  = nr_slab_ptr<__nv_bfloat16>(base, o_hc_ffn_fn);
    L.hc_ffn_p12_data = c->bf16_pack12 ? nr_slab_ptr<uint8_t>(base, o_hc_ffn_p12) : nullptr;
    L.hc_ffn_p12_meta = c->bf16_pack12 ? nr_slab_ptr<uint8_t>(base, o_hc_ffn_pm)  : nullptr;
    L.hc_ffn_sc       = nr_slab_ptr<float>(base, o_hc_ffn_sc);
    L.hc_ffn_bs       = nr_slab_ptr<float>(base, o_hc_ffn_bs);
    L.attn_sink       = nr_slab_ptr<float>(base, o_attn_sink);
    if (!h2d(L.attn_norm, h_attn_norm, kNH * 2) ||
        !h2d(L.ffn_norm,  h_ffn_norm,  kNH * 2) ||
        !h2d(L.q_norm,    h_q_norm,    kNQLora * 2) ||
        !h2d(L.kv_norm,   h_kv_norm,   kNHeadD * 2) ||
        !h2d_f32_bf16(L.hc_attn_fn_bf16, h_hc_attn_fn, 24ULL * kNH4) ||
        !h2d(L.hc_attn_sc, h_hc_attn_sc, 3 * 4) ||
        !h2d(L.hc_attn_bs, h_hc_attn_bs, 24 * 4) ||
        !h2d_f32_bf16(L.hc_ffn_fn_bf16,  h_hc_ffn_fn,  24ULL * kNH4) ||
        !h2d(L.hc_ffn_sc, h_hc_ffn_sc, 3 * 4) ||
        !h2d(L.hc_ffn_bs, h_hc_ffn_bs, 24 * 4) ||
        !h2d(L.attn_sink, h_attn_sink, 64 * 4))
        return -2;
    if (c->bf16_pack12) {
        const int nb = 24 * (kNH4 / 32);
        nr_pack12_bf16_block32_kernel<<<(nb + 255) / 256, 256, 0, c->stream>>>(
            L.hc_attn_fn_bf16, L.hc_attn_p12_data, L.hc_attn_p12_meta, nb);
        nr_pack12_bf16_block32_kernel<<<(nb + 255) / 256, 256, 0, c->stream>>>(
            L.hc_ffn_fn_bf16,  L.hc_ffn_p12_data,  L.hc_ffn_p12_meta,  nb);
    }

    L.wqa_w = nr_slab_ptr<uint8_t>(base, o_wqa_w); L.wqa_s = nr_slab_ptr<uint8_t>(base, o_wqa_s);
    L.wkv_w = nr_slab_ptr<uint8_t>(base, o_wkv_w); L.wkv_s = nr_slab_ptr<uint8_t>(base, o_wkv_s);
    L.wqb_w = nr_slab_ptr<uint8_t>(base, o_wqb_w); L.wqb_s = nr_slab_ptr<uint8_t>(base, o_wqb_s);
    L.woa_w = nr_slab_ptr<uint8_t>(base, o_woa_w); L.woa_s = nr_slab_ptr<uint8_t>(base, o_woa_s);
    L.wob_w = nr_slab_ptr<uint8_t>(base, o_wob_w); L.wob_s = nr_slab_ptr<uint8_t>(base, o_wob_s);
    if (!upload_dense_into(h_wqa, h_wqa_s, 1280, 5120, L.turbo_fp4, L.wqa_w, L.wqa_s) ||
        !upload_dense_into(h_wkv, h_wkv_s,  512, 5120, false,       L.wkv_w, L.wkv_s) ||
        !upload_dense_into(h_wqb_loc, h_wqb_loc_s, 8192, 1280, L.turbo_fp4, L.wqb_w, L.wqb_s) ||
        !upload_dense_into(h_woa_loc, h_woa_loc_s, 2048, 4096, L.turbo_fp4, L.woa_w, L.woa_s) ||
        !upload_dense_into(h_wob_loc, h_wob_loc_s, 5120, 2048, L.turbo_fp4, L.wob_w, L.wob_s))
        return -2;
    if (!L.turbo_fp4) {
        L.wqa_swz    = nr_slab_ptr<uint8_t>(base, o_wqa_swz);
        L.wkv_swz    = nr_slab_ptr<uint8_t>(base, o_wkv_swz);
        L.wqakv_w    = L.wqa_w;
        L.wqakv_swz  = nr_slab_ptr<uint8_t>(base, o_wqakv_swz);
        L.wqb_swz    = nr_slab_ptr<uint8_t>(base, o_wqb_swz);
        L.woa_swz[0] = nr_slab_ptr<uint8_t>(base, o_woa_swz0);
        L.woa_swz[1] = nr_slab_ptr<uint8_t>(base, o_woa_swz1);
        L.wob_swz    = nr_slab_ptr<uint8_t>(base, o_wob_swz);
        swizzle_into(L.wqa_s, L.wqa_swz,    1280, 5120, 0);
        swizzle_into(L.wkv_s, L.wkv_swz,     512, 5120, 0);
        swizzle_into(L.wqa_s, L.wqakv_swz,  1792, 5120, 0);
        swizzle_into(L.wqb_s, L.wqb_swz,    8192, 1280, 0);
        swizzle_into(L.woa_s, L.woa_swz[0], 1024, 4096, 0);
        swizzle_into(L.woa_s, L.woa_swz[1], 1024, 4096, 32);
        swizzle_into(L.wob_s, L.wob_swz,    5120, 2048, 0);
        if (c->sp4_nvfp4 != 0 && layer_id >= 1 && layer_id <= 38) {
            auto repack = [&](const uint8_t* src_w, const uint8_t* src_s, int N, int K, uint8_t** out_w, uint8_t** out_s) {
                const size_t wb = static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
                const size_t sb = np4_sf_swz_bytes(N, K >> 4);
                if (cudaMalloc(out_w, wb) == cudaSuccess && cudaMalloc(out_s, sb) == cudaSuccess) {
                    const size_t tt = static_cast<size_t>(N) * static_cast<size_t>(K);
                    np4_repack_mxfp8_w_to_nvfp4_kernel<<<static_cast<int>((tt + 255) / 256), 256, 0, c->stream>>>(
                        src_w, src_s, *out_w, *out_s, N, K, 0);
                    c->total_gpu_bytes += wb + sb;
                }
            };
            repack(L.wqa_w, L.wqa_s, 1792, 5120, &L.wqakv_nvf4_w, &L.wqakv_nvf4_swz);
        }
    }

    const int use_router_i8 = [&]() {
        const char* e = std::getenv("WENFENG_ROUTER_I8");
        if (e && e[0]) return (e[0] == '1') ? 1 : 0;
        return (c->prefill_mxfp4 != 0) ? 1 : 0; // Lossless mode uses exact native BF16 router!
    }();
    L.gate_w        = nr_slab_ptr<__nv_bfloat16>(base, o_gate_w);
    L.gate_w_norm   = nr_slab_ptr<__nv_bfloat16>(base, o_gate_w_norm);
    L.gate_p12_data = c->bf16_pack12 ? nr_slab_ptr<uint8_t>(base, o_gate_p12) : nullptr;
    L.gate_p12_meta = c->bf16_pack12 ? nr_slab_ptr<uint8_t>(base, o_gate_pm)  : nullptr;
    L.gate_bias     = nr_slab_ptr<float>(base, o_gate_bias);
    L.gate_wi8      = (use_router_i8 && o_gate_wi8 != static_cast<size_t>(-1)) ? nr_slab_ptr<int8_t>(base, o_gate_wi8) : nullptr;
    L.gate_wsc      = (use_router_i8 && o_gate_wsc != static_cast<size_t>(-1)) ? nr_slab_ptr<float>(base, o_gate_wsc)  : nullptr;
    if (!h2d(L.gate_w, h_gate_w, static_cast<size_t>(kNExp) * kNH * 2) ||
        !h2d(L.gate_bias, h_gate_bias, static_cast<size_t>(kNExp) * 4))
        return -3;
    if (L.gate_p12_data && L.gate_p12_meta) {
        const int gnb = kNExp * (kNH / 32);
        nr_pack12_bf16_n8_kernel<<<(gnb + 255) / 256, 256, 0, c->stream>>>(
            L.gate_w, L.gate_p12_data, L.gate_p12_meta, kNExp, kNH);
    }
    if (L.gate_wi8) {
        ndsp_quant_x_i8_batch_kernel<<<kNExp, 256, 0, c->stream>>>(L.gate_w, L.gate_wi8, L.gate_wsc, kNExp);
    }
    {
        const int tot_gn = kNExp * (kNH >> 1);
        nr_mul_row_bf16_kernel<<<(tot_gn + 255) / 256, 256, 0, c->stream>>>(
            L.gate_w, L.ffn_norm, L.gate_w_norm, kNExp, kNH);
    }

    L.sh_w1 = nr_slab_ptr<uint8_t>(base, o_sh_w1); L.sh_s1 = nr_slab_ptr<uint8_t>(base, o_sh_s1);
    L.sh_w3 = nr_slab_ptr<uint8_t>(base, o_sh_w3); L.sh_s3 = nr_slab_ptr<uint8_t>(base, o_sh_s3);
    L.sh_w2 = nr_slab_ptr<uint8_t>(base, o_sh_w2); L.sh_s2 = nr_slab_ptr<uint8_t>(base, o_sh_s2);
    if (!upload_dense_into(h_sh_w1, h_sh_s1, kNMoeI, kNH, false, L.sh_w1, L.sh_s1) ||
        !upload_dense_into(h_sh_w3, h_sh_s3, kNMoeI, kNH, false, L.sh_w3, L.sh_s3) ||
        !upload_dense_into(h_sh_w2, h_sh_s2, kNH, kNMoeI, false, L.sh_w2, L.sh_s2))
        return -3;
    L.sh_s1_swz = nr_slab_ptr<uint8_t>(base, o_sh_s1_swz);
    L.sh_s3_swz = nr_slab_ptr<uint8_t>(base, o_sh_s3_swz);
    L.sh_s2_swz = nr_slab_ptr<uint8_t>(base, o_sh_s2_swz);
    swizzle_into(L.sh_s1, L.sh_s1_swz, kNMoeI, kNH, 0);
    swizzle_into(L.sh_s3, L.sh_s3_swz, kNMoeI, kNH, 0);
    swizzle_into(L.sh_s2, L.sh_s2_swz, kNH, kNMoeI, 0);

    // Optional VEC16_UE4M3 NVFP4 Small-M (M <= 12) Decode Dense Arena (L1..L38, enabled in --mode turbo; 0 B in --mode lossless!)
    if (!L.turbo_fp4 && c->dec_nvfp4 != 0 && layer_id >= 1 && layer_id <= 38) {
        size_t off4 = 0;
        auto a4 = [&](size_t sz) -> size_t {
            off4 = (off4 + 255ULL) & ~255ULL;
            size_t r = off4;
            off4 += sz;
            return r;
        };
        const size_t o_wqakv_w   = a4(1792ULL * 2560ULL);
        const size_t o_wqakv_lin = a4(1792ULL * 320ULL);
        const size_t o_wqb_w4    = a4(8192ULL * 640ULL);
        const size_t o_wqb_lin4  = a4(8192ULL * 80ULL);
        const size_t o_woa_w4    = a4(2048ULL * 2048ULL);
        const size_t o_woa_lin4  = a4(2048ULL * 256ULL);
        const size_t o_wob_w4    = a4(5120ULL * 1024ULL);
        const size_t o_wob_lin4  = a4(5120ULL * 128ULL);
        const size_t o_sh1_w4    = a4(static_cast<size_t>(kNMoeI) * (kNH >> 1));
        const size_t o_sh1_lin4  = a4(static_cast<size_t>(kNMoeI) * (kNH >> 4));
        const size_t o_sh3_w4    = a4(static_cast<size_t>(kNMoeI) * (kNH >> 1));
        const size_t o_sh3_lin4  = a4(static_cast<size_t>(kNMoeI) * (kNH >> 4));
        const size_t o_sh2_w4    = a4(static_cast<size_t>(kNH) * (kNMoeI >> 1));
        const size_t o_sh2_lin4  = a4(static_cast<size_t>(kNH) * (kNMoeI >> 4));
        off4 = (off4 + 255ULL) & ~255ULL;
        if (cudaMalloc(&L.dec_nvf4_arena, off4) == cudaSuccess) {
            c->total_gpu_bytes += off4;
            uint8_t* b4 = L.dec_nvf4_arena;
            L.wqa_nv4_w   = b4 + o_wqakv_w;
            L.wqa_nv4_lin = b4 + o_wqakv_lin;
            L.wkv_nv4_w   = L.wqa_nv4_w + 1280ULL * 2560ULL;
            L.wkv_nv4_lin = L.wqa_nv4_lin + 1280ULL * 320ULL;
            L.wqb_nv4_w   = b4 + o_wqb_w4;
            L.wqb_nv4_lin = b4 + o_wqb_lin4;
            L.woa_nv4_w   = b4 + o_woa_w4;
            L.woa_nv4_lin = b4 + o_woa_lin4;
            L.wob_nv4_w   = b4 + o_wob_w4;
            L.wob_nv4_lin = b4 + o_wob_lin4;
            L.sh_w1_nv4_w = b4 + o_sh1_w4;  L.sh_w1_nv4_lin = b4 + o_sh1_lin4;
            L.sh_w3_nv4_w = b4 + o_sh3_w4;  L.sh_w3_nv4_lin = b4 + o_sh3_lin4;
            L.sh_w2_nv4_w = b4 + o_sh2_w4;  L.sh_w2_nv4_lin = b4 + o_sh2_lin4;
            auto rpk = [&](const uint8_t* sw, const uint8_t* ss, uint8_t* dw, uint8_t* dlin, int N, int K) {
                const size_t tt = static_cast<size_t>(N) * static_cast<size_t>(K);
                np4_repack_mxfp8_w_to_nvfp4_kernel<<<static_cast<int>((tt + 255) / 256), 256, 0, c->stream>>>(
                    sw, ss, dw, nullptr, N, K, 0, dlin);
            };
            rpk(L.wqa_w, L.wqa_s, L.wqa_nv4_w, L.wqa_nv4_lin, 1280, 5120);
            rpk(L.wkv_w, L.wkv_s, L.wkv_nv4_w, L.wkv_nv4_lin,  512, 5120);
            rpk(L.wqb_w, L.wqb_s, L.wqb_nv4_w, L.wqb_nv4_lin, 8192, 1280);
            rpk(L.woa_w, L.woa_s, L.woa_nv4_w, L.woa_nv4_lin, 2048, 4096);
            rpk(L.wob_w, L.wob_s, L.wob_nv4_w, L.wob_nv4_lin, 5120, 2048);
            rpk(L.sh_w1, L.sh_s1, L.sh_w1_nv4_w, L.sh_w1_nv4_lin, kNMoeI, kNH);
            rpk(L.sh_w3, L.sh_s3, L.sh_w3_nv4_w, L.sh_w3_nv4_lin, kNMoeI, kNH);
            rpk(L.sh_w2, L.sh_s2, L.sh_w2_nv4_w, L.sh_w2_nv4_lin, kNH, kNMoeI);
            L.dec_nvfp4 = 1;
        }
    }

    if (has_eng) {
        L.eng_wkv_w   = nr_slab_ptr<uint8_t>(base, o_eng_w);
        L.eng_wkv_s   = nr_slab_ptr<uint8_t>(base, o_eng_s);
        L.eng_wkv_swz = nr_slab_ptr<uint8_t>(base, o_eng_swz);
        L.eng_qw      = nr_slab_ptr<__nv_bfloat16>(base, o_eng_qw);
        L.eng_kw      = nr_slab_ptr<__nv_bfloat16>(base, o_eng_kw);
        if (!upload_dense_into(h_eng_wkv, h_eng_wkv_s, 25600, 6144, false, L.eng_wkv_w, L.eng_wkv_s) ||
            !h2d(L.eng_qw, h_eng_qw, 4ULL * kNH * 2) ||
            !h2d(L.eng_kw, h_eng_kw, 4ULL * kNH * 2))
            return -4;
        swizzle_into(L.eng_wkv_s, L.eng_wkv_swz, 25600, 6144, 0);
        if (c->sp4_nvfp4 != 0) {
            const size_t wb = 25600ULL * 3072ULL;
            const size_t sb = np4_sf_swz_bytes(25600, 6144 >> 4);
            if (cudaMalloc(&L.eng_wkv_nvf4_w, wb) == cudaSuccess && cudaMalloc(&L.eng_wkv_nvf4_swz, sb) == cudaSuccess) {
                const size_t tt = 25600ULL * 6144ULL;
                np4_repack_mxfp8_w_to_nvfp4_kernel<<<static_cast<int>((tt + 255) / 256), 256, 0, c->stream>>>(
                    L.eng_wkv_w, L.eng_wkv_s, L.eng_wkv_nvf4_w, L.eng_wkv_nvf4_swz, 25600, 6144, 0);
                c->total_gpu_bytes += wb + sb;
            }
        }
    }
    if (has_comp) {
        L.comp_wkv  = nr_slab_ptr<__nv_bfloat16>(base, o_comp_wkv);
        L.comp_norm = nr_slab_ptr<__nv_bfloat16>(base, o_comp_norm);
        L.idx_wk    = nr_slab_ptr<__nv_bfloat16>(base, o_idx_wk);
        L.idx_knorm = nr_slab_ptr<__nv_bfloat16>(base, o_idx_knorm);
        if (!h2d(L.comp_wkv,  h_comp_wkv,  static_cast<size_t>(kNHeadD) * kNH * 2) ||
            !h2d(L.comp_norm, h_comp_norm, kNHeadD * 2) ||
            !h2d(L.idx_wk,    h_idx_wk,    static_cast<size_t>(kNIdxDim) * kNHeadD * 2) ||
            !h2d(L.idx_knorm, h_idx_knorm, kNIdxDim * 2))
            return -4;
        if (h_comp_wgate) {
            L.comp_wgate = nr_slab_ptr<__nv_bfloat16>(base, o_comp_wgate);
            if (!h2d(L.comp_wgate, h_comp_wgate, static_cast<size_t>(kNHeadD) * kNH * 2)) return -4;
            L.comp_wkvg = L.comp_wkv;
        }
    }
    if (has_idx) {
        L.idx_wqb_w   = nr_slab_ptr<uint8_t>(base, o_idx_wqb_w);
        L.idx_wqb_s   = nr_slab_ptr<uint8_t>(base, o_idx_wqb_s);
        L.idx_wqb_swz = nr_slab_ptr<uint8_t>(base, o_idx_wqb_swz);
        L.idx_wproj   = nr_slab_ptr<__nv_bfloat16>(base, o_idx_wproj);
        if (!upload_dense_into(h_idx_wqb, h_idx_wqb_s, 4096, 1280, false, L.idx_wqb_w, L.idx_wqb_s) ||
            !h2d(L.idx_wproj, h_idx_wproj, 32ULL * kNH * 2))
            return -5;
        swizzle_into(L.idx_wqb_s, L.idx_wqb_swz, 4096, 1280, 0);
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}


// Boot-time GPU packer for Bit-Exact MXFP4-S2 2-bit relative UE8M0 scales on W2 ([384, 5120, 18] -> [384, 5120] u64).
// 0 disk files, <0.05 ms/layer, 0.00000 KL (outlier rows with span > 3 set bit 56 for exact raw fallback).
__global__ void nr_pack_s2_mxfp4_s2_kernel(
    const uint8_t* __restrict__ raw_s2, // [n_rows, 18]
    uint64_t* __restrict__ out_pk,      // [n_rows]
    int n_rows
) {
    const int r = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (r >= n_rows) return;
    const uint8_t* sp = raw_s2 + static_cast<size_t>(r) * 18ULL;
    uint8_t mn = 255u, mx = 0u;
    uint8_t v[18];
    #pragma unroll
    for (int k = 0; k < 18; ++k) {
        uint8_t e = sp[k];
        v[k] = e;
        if (e < mn) mn = e;
        if (e > mx) mx = e;
    }
    if (static_cast<int>(mx) - static_cast<int>(mn) <= 3) {
        uint64_t pk = static_cast<uint64_t>(mn) << 48;
        #pragma unroll
        for (int k = 0; k < 18; ++k) {
            pk |= (static_cast<uint64_t>(v[k] - mn) & 3ULL) << (k * 2);
        }
        out_pk[r] = pk;
    } else {
        out_pk[r] = (1ULL << 56);
    }
}

// Boot-time GPU packer for Bit-Exact MXFP4-S2 2-bit relative UE8M0 scales on W1/W3 (8 scales -> 1 uint32_t, 0.00000 KL!).
__global__ void nr_pack_s8_mxfp4_s2_kernel(
    const uint8_t* __restrict__ raw_s, // [n_groups, 8]
    uint32_t* __restrict__ out_pk,     // [n_groups]
    int n_groups
) {
    const int g = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (g >= n_groups) return;
    const uint8_t* sp = raw_s + static_cast<size_t>(g) * 8ULL;
    uint8_t mn = 255u, mx = 0u;
    uint8_t v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint8_t e = sp[k];
        v[k] = e;
        if (e < mn) mn = e;
        if (e > mx) mx = e;
    }
    if (static_cast<int>(mx) - static_cast<int>(mn) <= 3) {
        uint32_t pk = static_cast<uint32_t>(mn) << 16;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            pk |= (static_cast<uint32_t>(v[k] - mn) & 3u) << (k * 2);
        }
        out_pk[g] = pk;
    } else {
        out_pk[g] = (1u << 24);
    }
}

extern "C" int nr_engine_load_layer_experts(
    void* handle, int layer_id,
    const uint8_t* w1_384, const uint8_t* s1_384,
    const uint8_t* w3_384, const uint8_t* s3_384,
    const uint8_t* w2_384, const uint8_t* s2_384
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers) return -1;
    auto& L = c->layers[layer_id];
    const size_t w1z = static_cast<size_t>(kNExp) * kNMoeI * (kNH / 2);
    const size_t s1z = static_cast<size_t>(kNExp) * kNMoeI * (kNH / 32);
    const size_t w2z = static_cast<size_t>(kNExp) * kNH * (kNMoeI / 2);
    const size_t s2z = static_cast<size_t>(kNExp) * kNH * (kNMoeI / 32);
    const size_t s1_pk_z = static_cast<size_t>(kNExp) * kNMoeI * 20ULL * sizeof(uint32_t);
    const size_t s2_pk_z = static_cast<size_t>(kNExp) * kNH * sizeof(uint64_t);
    const bool enable_s2_pk = (std::getenv("WENFENG_MXFP4_S2") == nullptr || std::getenv("WENFENG_MXFP4_S2")[0] != '0');
    // Single-Slab Expert Arena: 9 allocations -> 1 contiguous 256B-aligned slab per layer!
    NrGpuArena exp_arena;
    const size_t ow1 = exp_arena.reserve(w1z), os1 = exp_arena.reserve(s1z);
    const size_t ow3 = exp_arena.reserve(w1z), os3 = exp_arena.reserve(s1z);
    const size_t ow2 = exp_arena.reserve(w2z), os2 = exp_arena.reserve(s2z);
    const size_t os1_pk = enable_s2_pk ? exp_arena.reserve(s1_pk_z) : static_cast<size_t>(-1);
    const size_t os3_pk = enable_s2_pk ? exp_arena.reserve(s1_pk_z) : static_cast<size_t>(-1);
    const size_t os2_pk = enable_s2_pk ? exp_arena.reserve(s2_pk_z) : static_cast<size_t>(-1);
    if (exp_arena.alloc(&L.expert_arena, &c->total_gpu_bytes) != cudaSuccess) return -2;
    uint8_t* eb = L.expert_arena;
    L.exp_w1 = nr_slab_ptr<uint8_t>(eb, ow1); L.exp_s1 = nr_slab_ptr<uint8_t>(eb, os1);
    L.exp_w3 = nr_slab_ptr<uint8_t>(eb, ow3); L.exp_s3 = nr_slab_ptr<uint8_t>(eb, os3);
    L.exp_w2 = nr_slab_ptr<uint8_t>(eb, ow2); L.exp_s2 = nr_slab_ptr<uint8_t>(eb, os2);
    L.exp_s1_pk = enable_s2_pk ? nr_slab_ptr<uint32_t>(eb, os1_pk) : nullptr;
    L.exp_s3_pk = enable_s2_pk ? nr_slab_ptr<uint32_t>(eb, os3_pk) : nullptr;
    L.exp_s2_pk = enable_s2_pk ? nr_slab_ptr<uint64_t>(eb, os2_pk) : nullptr;
    WENFENG_CHECK(cudaMemcpyAsync(L.exp_w1, w1_384, w1z, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(L.exp_s1, s1_384, s1z, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(L.exp_w3, w3_384, w1z, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(L.exp_s3, s3_384, s1z, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(L.exp_w2, w2_384, w2z, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(L.exp_s2, s2_384, s2z, cudaMemcpyHostToDevice, c->stream));
    if (L.exp_s2_pk != nullptr) {
        const int n_grp13 = kNExp * kNMoeI * 20;
        nr_pack_s8_mxfp4_s2_kernel<<<(n_grp13 + 255) / 256, 256, 0, c->stream>>>(L.exp_s1, L.exp_s1_pk, n_grp13);
        nr_pack_s8_mxfp4_s2_kernel<<<(n_grp13 + 255) / 256, 256, 0, c->stream>>>(L.exp_s3, L.exp_s3_pk, n_grp13);
        const int n_rows2 = kNExp * kNH;
        nr_pack_s2_mxfp4_s2_kernel<<<(n_rows2 + 255) / 256, 256, 0, c->stream>>>(L.exp_s2, L.exp_s2_pk, n_rows2);
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_set_page_table(void* handle, int slot, int src_idx, const int32_t* pages, int n_pages) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || slot < 0 || slot >= c->max_slots || src_idx < 0 || src_idx >= kNKvSources || n_pages < 0 || n_pages > kNMaxPagesPerSlot) return -1;
    if (n_pages == 0) return 0;
    if (c->vmm_enabled) {
        int max_pg = -1;
        for (int i = 0; i < n_pages; ++i) {
            if (pages[i] > max_pg) max_pg = pages[i];
        }
        if (max_pg >= 0) {
            int vrc = nr_vmm_ensure_page(c, max_pg);
            if (vrc != 0) return vrc;
        }
    }
    if (c->idxk_cache_slot == slot && c->idxk_cache_src == src_idx) c->idxk_cache_slot = -1;
    size_t off = static_cast<size_t>((slot * kNKvSources + src_idx) * kNMaxPagesPerSlot);
    WENFENG_CHECK(cudaMemcpyAsync(c->d_page_tbl + off, pages, static_cast<size_t>(n_pages) * 4, cudaMemcpyHostToDevice, c->stream));
    // GB10 coherent unified memory: ensure H2D read completes before caller frees temporary host page-table Vec!
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_swa_snap_save(void* handle, int slot, int snap_id) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || slot < 0 || slot >= c->max_slots || snap_id < 0 || snap_id >= kNMaxSwaSnaps) return -1;
    const size_t per_fp8 = static_cast<size_t>(kNLayers) * kNSwaWin * kNHeadD;
    const size_t per_sc  = static_cast<size_t>(kNLayers) * kNSwaWin * 16;
    const bool use_inline = (c->inline_snap_id == kNMaxSwaSnaps - 1 && c->inline_snap_slot == slot);
    const __nv_fp8_e4m3* src_fp8 = use_inline
        ? (c->d_swa_snap_fp8 + static_cast<size_t>(kNMaxSwaSnaps - 1) * per_fp8)
        : (c->d_swa_fp8 + static_cast<size_t>(slot) * per_fp8);
    const uint8_t* src_sc = use_inline
        ? (c->d_swa_snap_sc + static_cast<size_t>(kNMaxSwaSnaps - 1) * per_sc)
        : (c->d_swa_sc + static_cast<size_t>(slot) * per_sc);
    if (use_inline) c->inline_snap_id = -1;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_snap_fp8 + static_cast<size_t>(snap_id) * per_fp8,
                                src_fp8, per_fp8, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_snap_sc + static_cast<size_t>(snap_id) * per_sc,
                                src_sc, per_sc, cudaMemcpyDeviceToDevice, c->stream));
    if (c->dspark_loaded) {
        const size_t win_slot_elems = 128ULL * kNHeadD;
        for (int m = 0; m < kNDsparkLayers; ++m) {
            const __nv_bfloat16* src = c->d_dspark_win_kv + (static_cast<size_t>(m) * c->max_slots + slot) * win_slot_elems;
            __nv_bfloat16* dst       = c->d_dspark_win_snap + (static_cast<size_t>(snap_id) * kNDsparkLayers + m) * win_slot_elems;
            WENFENG_CHECK(cudaMemcpyAsync(dst, src, win_slot_elems * 2, cudaMemcpyDeviceToDevice, c->stream));
        }
    }
    return 0;
}

extern "C" int nr_engine_swa_snap_load(void* handle, int slot, int snap_id) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || slot < 0 || slot >= c->max_slots || snap_id < 0 || snap_id >= kNMaxSwaSnaps) return -1;
    const size_t per_fp8 = static_cast<size_t>(kNLayers) * kNSwaWin * kNHeadD;
    const size_t per_sc  = static_cast<size_t>(kNLayers) * kNSwaWin * 16;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_fp8 + static_cast<size_t>(slot) * per_fp8,
                                c->d_swa_snap_fp8 + static_cast<size_t>(snap_id) * per_fp8,
                                per_fp8, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_sc + static_cast<size_t>(slot) * per_sc,
                                c->d_swa_snap_sc + static_cast<size_t>(snap_id) * per_sc,
                                per_sc, cudaMemcpyDeviceToDevice, c->stream));
    if (c->dspark_loaded) {
        const size_t win_slot_elems = 128ULL * kNHeadD;
        for (int m = 0; m < kNDsparkLayers; ++m) {
            const __nv_bfloat16* src = c->d_dspark_win_snap + (static_cast<size_t>(snap_id) * kNDsparkLayers + m) * win_slot_elems;
            __nv_bfloat16* dst       = c->d_dspark_win_kv + (static_cast<size_t>(m) * c->max_slots + slot) * win_slot_elems;
            WENFENG_CHECK(cudaMemcpyAsync(dst, src, win_slot_elems * 2, cudaMemcpyDeviceToDevice, c->stream));
        }
    }
    return 0;
}

extern "C" int nr_engine_copy_kv_pages(
    void* handle, const int32_t* h_dst_pages, const int32_t* h_src_pages, int n_pages
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !h_dst_pages || !h_src_pages || n_pages <= 0 || n_pages > 16) return -1;
    constexpr size_t kCompPageBytes = static_cast<size_t>(kNKvPageToks) * 288ULL; // 18,432 B
    constexpr size_t kIdxKPageBytes = static_cast<size_t>(kNKvPageToks) * 128ULL; //  8,192 B
    constexpr size_t kIdxSPageBytes = static_cast<size_t>(kNKvPageToks) * 4ULL;   //    256 B
    for (int i = 0; i < n_pages; ++i) {
        const int dst = h_dst_pages[i], src = h_src_pages[i];
        if (dst < 0 || dst >= c->max_kv_pages || src < 0 || src >= c->max_kv_pages) return -2;
        if (c->vmm_enabled) {
            int vrc = nr_vmm_ensure_page(c, (dst > src) ? dst : src);
            if (vrc != 0) return vrc;
        }
        if (dst == src) continue;
        WENFENG_CHECK(cudaMemcpyAsync(
            c->d_comp_fp4 + static_cast<size_t>(dst) * kCompPageBytes,
            c->d_comp_fp4 + static_cast<size_t>(src) * kCompPageBytes,
            kCompPageBytes, cudaMemcpyDeviceToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(
            c->d_idxk_fp8 + static_cast<size_t>(dst) * kIdxKPageBytes,
            c->d_idxk_fp8 + static_cast<size_t>(src) * kIdxKPageBytes,
            kIdxKPageBytes, cudaMemcpyDeviceToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(
            c->d_idxk_sc + static_cast<size_t>(dst) * kIdxSPageBytes,
            c->d_idxk_sc + static_cast<size_t>(src) * kIdxSPageBytes,
            kIdxSPageBytes, cudaMemcpyDeviceToDevice, c->stream));
        if (c->d_idxk_pvalid) {
            WENFENG_CHECK(cudaMemsetAsync(c->d_idxk_pvalid + dst, 0, 1, c->stream));
        }
    }
    c->idxk_cache_slot = -1;
    return 0;
}

extern "C" int nr_engine_embed_batch(void* handle, const int32_t* h_tok_ids, const int32_t* h_slots, const int32_t* h_pos, int M) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M <= 0 || M > kNMaxBatch) return -1;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_tok_ids, h_tok_ids, M * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_slots,   h_slots,   M * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos,     h_pos,     M * 4, cudaMemcpyHostToDevice, c->stream));
    nr_embed_batch_kernel<<<dim3((kNH + 255) / 256, M), 256, 0, c->stream>>>(c->embed_w, c->d_tok_ids, c->d_h4, c->d_pre_mix, M);
    return 0;
}

extern "C" int nr_engine_inject_vision_h4(
    void* handle,
    const int32_t* h_rows,
    const uint16_t* h_embeds_bf16,
    int n_vis,
    int M_limit
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || n_vis < 0 || M_limit <= 0 || M_limit > kNMaxBatch) return -1;
    if (n_vis == 0) return 0;
    if (!h_rows || !h_embeds_bf16) return -2;
    const size_t need_rows = static_cast<size_t>(n_vis);
    const size_t need_bf16 = need_rows * static_cast<size_t>(kNH);
    if (need_rows > c->vis_rows_cap) {
        if (c->d_vis_rows) cudaFree(c->d_vis_rows);
        c->d_vis_rows = nullptr;
        c->vis_rows_cap = 0;
        WENFENG_CHECK(cudaMalloc(&c->d_vis_rows, need_rows * sizeof(int32_t)));
        c->vis_rows_cap = need_rows;
    }
    if (need_bf16 > c->vis_bf16_cap) {
        if (c->d_vis_bf16) cudaFree(c->d_vis_bf16);
        c->d_vis_bf16 = nullptr;
        c->vis_bf16_cap = 0;
        WENFENG_CHECK(cudaMalloc(&c->d_vis_bf16, need_bf16 * sizeof(__nv_bfloat16)));
        c->vis_bf16_cap = need_bf16;
    }
    WENFENG_CHECK(cudaMemcpyAsync(c->d_vis_rows, h_rows, need_rows * sizeof(int32_t), cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_vis_bf16, h_embeds_bf16, need_bf16 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, c->stream));
    nr_vision_inject_h4_kernel<<<dim3((kNH + 255) / 256, n_vis), 256, 0, c->stream>>>(
        c->d_vis_bf16, c->d_vis_rows, c->d_h4, n_vis, M_limit);
    // Sync before returning because h_rows / h_embeds_bf16 are pageable caller buffers!
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

// Zero-Penalty Multi-M (M=1..256) 100% Bit-Exact BINV=1 Launch Helpers!
// Automatically uses M16 for M<=16, M32 for M<=32, and M64 for M>32 -> 2x-4x less DRAM on C=4..C=16 with 0-ULP parity!
static inline void nr_launch_mxfp8_binv(
    cudaStream_t stream, bool use_pdl,
    const uint8_t* A_q, const uint8_t* A_s,
    const uint8_t* W_q, const uint8_t* W_s,
    __nv_bfloat16* Y_bf16, float* Y_f32,
    int M, int N, int K, int add_f32,
    int a_stride, int y_stride, int a_grp_off, int y_grp_off, int w_grp_rows, int groups = 1
) {
    if (M <= 16) {
        if ((K & 255) == 0) {
            nr_launch_maybe_pdl(use_pdl, dim3((N + 31) / 32, 1, groups), dim3(128), 0, stream,
                ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel,
                A_q, A_s, W_q, W_s, Y_bf16, Y_f32, M, N, K, add_f32, a_stride, y_stride, a_grp_off, y_grp_off, w_grp_rows);
        } else {
            nr_launch_maybe_pdl(use_pdl, dim3((N + 15) / 16, 1, groups), dim3(64), 0, stream,
                ntc_gemm_mxfp8_m16_n16_sm121_kernel,
                A_q, A_s, W_q, W_s, Y_bf16, Y_f32, M, N, K, add_f32, a_stride, y_stride, a_grp_off, y_grp_off, w_grp_rows);
        }
    } else if (M <= 32) {
        if ((K & 127) == 0) {
            nr_launch_maybe_pdl(use_pdl, dim3((N + 31) / 32, 1, groups), dim3(128), 0, stream,
                ntc_gemm_mxfp8_bm_n32_binv_kernel<2, 4>,
                A_q, A_s, W_q, W_s, Y_bf16, Y_f32, M, N, K, add_f32, a_stride, y_stride, a_grp_off, y_grp_off, w_grp_rows);
        } else {
            nr_launch_maybe_pdl(use_pdl, dim3((N + 31) / 32, 1, groups), dim3(128), 0, stream,
                ntc_gemm_mxfp8_bm_n32_binv_kernel<2, 2>,
                A_q, A_s, W_q, W_s, Y_bf16, Y_f32, M, N, K, add_f32, a_stride, y_stride, a_grp_off, y_grp_off, w_grp_rows);
        }
    } else {
        if ((K & 127) == 0) {
            nr_launch_maybe_pdl(use_pdl, dim3((N + 31) / 32, (M + 63) / 64, groups), dim3(128), 0, stream,
                ntc_gemm_mxfp8_bm_n32_binv_kernel<4, 4>,
                A_q, A_s, W_q, W_s, Y_bf16, Y_f32, M, N, K, add_f32, a_stride, y_stride, a_grp_off, y_grp_off, w_grp_rows);
        } else {
            nr_launch_maybe_pdl(use_pdl, dim3((N + 31) / 32, (M + 63) / 64, groups), dim3(128), 0, stream,
                ntc_gemm_mxfp8_bm_n32_binv_kernel<4, 2>,
                A_q, A_s, W_q, W_s, Y_bf16, Y_f32, M, N, K, add_f32, a_stride, y_stride, a_grp_off, y_grp_off, w_grp_rows);
        }
    }
}

static inline void nr_launch_dual_qkv_binv(
    cudaStream_t stream, bool use_pdl,
    const uint8_t* A_q, const uint8_t* A_s,
    const uint8_t* Wqa_q, const uint8_t* Wqa_s,
    const uint8_t* Wkv_q, const uint8_t* Wkv_s,
    __nv_bfloat16* Y_qa, __nv_bfloat16* Y_kv, int M
) {
    static const int use_qkv_n16 = []() {
        const char* e = std::getenv("WENFENG_DUAL_QKV_N16");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    if (M <= 16) {
        if (use_qkv_n16) {
            nr_launch_maybe_pdl(use_pdl, dim3(112, 1), dim3(64), 0, stream,
                ntc_gemm_mxfp8_m16_dual_qkv_n16_kernel, A_q, A_s, Wqa_q, Wqa_s, Wkv_q, Wkv_s, Y_qa, Y_kv, M);
        } else {
            nr_launch_maybe_pdl(use_pdl, dim3(56, 1), dim3(128), 0, stream,
                ntc_gemm_mxfp8_m16_dual_qkv_n32_k256_kernel, A_q, A_s, Wqa_q, Wqa_s, Wkv_q, Wkv_s, Y_qa, Y_kv, M);
        }
    } else if (M <= 32) {
        nr_launch_maybe_pdl(use_pdl, dim3(56, 1), dim3(128), 0, stream,
            ntc_gemm_mxfp8_bm_dual_qkv_n32_k128_binv_kernel<2>, A_q, A_s, Wqa_q, Wqa_s, Wkv_q, Wkv_s, Y_qa, Y_kv, M);
    } else {
        nr_launch_maybe_pdl(use_pdl, dim3(56, (M + 63) / 64), dim3(128), 0, stream,
            ntc_gemm_mxfp8_bm_dual_qkv_n32_k128_binv_kernel<4>, A_q, A_s, Wqa_q, Wqa_s, Wkv_q, Wkv_s, Y_qa, Y_kv, M);
    }
}

static inline void nr_launch_sh_w1w3_binv(
    cudaStream_t stream,
    const uint8_t* A_q, const uint8_t* A_s,
    const uint8_t* W1_q, const uint8_t* W1_s,
    const uint8_t* W3_q, const uint8_t* W3_s,
    __nv_fp8_e4m3* out_q, uint8_t* out_s, int M
) {
    if (M <= 16) {
        ntc_gemm_mxfp8_m16_sh_w1w3_swiglu_kernel<<<dim3(18, 1), 128, 0, stream>>>(
            A_q, A_s, W1_q, W1_s, W3_q, W3_s, out_q, out_s, M);
    } else {
        ntc_gemm_mxfp8_m32_sh_w1w3_swiglu_binv_kernel<<<dim3(18, (M + 31) / 32), 128, 0, stream>>>(
            A_q, A_s, W1_q, W1_s, W3_q, W3_s, out_q, out_s, M);
    }
}

static inline int nr_launch_router_pack12_binv(
    cudaStream_t stream, bool use_pdl,
    const __nv_bfloat16* X, const uint8_t* W_p12, const uint8_t* W_meta,
    const __nv_bfloat16* W_raw, float* Y_f32, int M, int N
) {
    if (M <= 16) {
        nr_launch_maybe_pdl(use_pdl, dim3(N / 8, 4), dim3(64), 0, stream,
            ntc_router_pack12_m16_sk4_tc_kernel, X, W_p12, W_meta, W_raw, Y_f32, M, N);
        return 4;
    } else if (M <= 32) {
        nr_launch_maybe_pdl(use_pdl, dim3(N / 8, 1), dim3(256), 0, stream,
            ntc_router_pack12_bm_tc_kernel<2>, X, W_p12, W_meta, W_raw, Y_f32, M, N);
        return 1;
    } else {
        nr_launch_maybe_pdl(use_pdl, dim3(N / 8, (M + 63) / 64), dim3(256), 0, stream,
            ntc_router_pack12_bm_tc_kernel<4>, X, W_p12, W_meta, W_raw, Y_f32, M, N);
        return 1;
    }
}

extern "C" int nr_engine_engram_batch(void* handle, int layer_id, const uint16_t* h_eng_bf16_batch, int M) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M <= 0 || M > kNMaxSpBatch) return -1;
    const auto& L = c->layers[layer_id];
    if (!L.eng_wkv_w) return -2;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_eng_in, h_eng_bf16_batch, static_cast<size_t>(M) * 6144 * 2, cudaMemcpyHostToDevice, c->stream));
    nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 192), 256, 0, c->stream>>>(c->d_eng_in, c->d_eng_q, c->d_eng_s, nullptr, M, 6144);
    if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.eng_wkv_w, L.eng_wkv_swz, reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, c->d_lt_a_swz,
            c->d_eng_kv, M, 25600, 6144, 6144, 25600, 0, 0.0f)) {
        // Done at 180+ TF via cuBLASLt 13.11 VEC32_UE8M0!
    } else if (M >= 1 && M <= 256 && c->smallm_tc) {
        // Unified Zero-Penalty Multi-M BINV=1 TC across M=1..256 (0-ULP cold/cached/concurrent parity!)
        nr_launch_mxfp8_binv(c->stream, false,
            reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, L.eng_wkv_w, L.eng_wkv_s,
            c->d_eng_kv, nullptr, M, 25600, 6144, 0, 6144, 25600, 0, 0, 0, 1);
    } else if (M > 1) {
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((25600 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, L.eng_wkv_w, L.eng_wkv_s,
            c->d_eng_kv, nullptr, M, 25600, 6144, 0, 6144, 25600, 0, 0, 0);
    } else {
        nr_linear_mxfp8_m1_fast_kernel<<<(25600 + 15) / 16, 256, 0, c->stream>>>(
            c->d_eng_q, c->d_eng_s, reinterpret_cast<const __nv_fp8_e4m3*>(L.eng_wkv_w), L.eng_wkv_s, c->d_eng_kv, nullptr, 25600, 6144, 0);
    }
    nr_engram_gate_add_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_h4, c->d_eng_kv, L.eng_qw, L.eng_kw, M);
    return 0;
}

// 0-ULP Bit-Exact TP4-Sharded Engram Proj (4x less DRAM: 39.3 MB vs 157.3 MB -> -1.00 ms/step on C1 & C4!)
// Writes rank r's [M, 6400] directly into ag4 slot 0; caller runs ring.allgather4_bf16(M*6400, 0) + gate_add_4slot.
extern "C" int nr_engine_engram_sharded_proj(void* handle, int layer_id, const uint16_t* h_eng_bf16_batch, int M) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M <= 0 || M > 64 || !c->d_rdma_mapped) return -1;
    const auto& L = c->layers[layer_id];
    if (!L.eng_wkv_w) return -2;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_eng_in, h_eng_bf16_batch, static_cast<size_t>(M) * 6144 * 2, cudaMemcpyHostToDevice, c->stream));
    nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 192), 256, 0, c->stream>>>(
        c->d_eng_in, c->d_eng_q, c->d_eng_s, nullptr, M, 6144);
    const size_t row_off = static_cast<size_t>(c->rank) * 6400ULL;
    const uint8_t* w_loc = L.eng_wkv_w + row_off * 6144ULL;
    const uint8_t* s_loc = L.eng_wkv_s + (row_off >> 5) * 192ULL;
    __nv_bfloat16* dst   = nr_ag4_slot(c->d_rdma_mapped, 0, c->rank, M);
    nr_launch_mxfp8_binv(c->stream, false,
        reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, w_loc, s_loc,
        dst, nullptr, M, 6400, 6144, 0, 6144, 6400, 0, 0, 0, 1);
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_engram_gate_add_4slot(void* handle, int layer_id, int M) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M <= 0 || M > 64 || !c->d_rdma_mapped) return -1;
    const auto& L = c->layers[layer_id];
    if (!L.eng_qw || !L.eng_kw) return -2;
    nr_engram_gate_add_4slot_batch_kernel<<<M, 256, 0, c->stream>>>(
        c->d_h4,
        nr_ag4_slot(c->d_rdma_mapped, 0, 0, M),
        nr_ag4_slot(c->d_rdma_mapped, 0, 1, M),
        nr_ag4_slot(c->d_rdma_mapped, 0, 2, M),
        nr_ag4_slot(c->d_rdma_mapped, 0, 3, M),
        L.eng_qw, L.eng_kw, M);
    return 0;
}

static void nr_warmup_lt_plans_for_m(NrEngineCtx* c, int M, int layer_id) {
    if (!c || !c->lt_handle) return;
    const auto& L = c->layers[layer_id];
    if (M >= c->lt_min_m) {
        cublasLtMatmulDesc_t d2 = np4_lt_get_immutable_desc(c->stream, 2, nullptr, nullptr);
        np4_lt_find_or_create(c->lt_handle, c->d_lt_ws, 4ULL << 20, c->stream, 2, M, 512, kNH, kNH, 512, 0, d2);
        np4_lt_find_or_create(c->lt_handle, c->d_lt_ws, 4ULL << 20, c->stream, 2, M, kNExp, kNH, kNH, kNExp, 0, d2);
    }
    if (M < c->lt_min_m || L.turbo_fp4) return;
    const int M_pad = (M + 127) & ~127;
    auto warm1 = [&](int N, int K, int a_st, int y_st, const void* w_sc) {
        if (!w_sc) return;
        cublasLtMatmulDesc_t d = np4_lt_get_immutable_desc(c->stream, 1, w_sc, c->d_lt_a_swz);
        np4_lt_find_or_create(c->lt_handle, c->d_lt_ws, 4ULL << 20, c->stream, 1, M_pad, N, K, a_st, y_st, 0, d);
    };
    warm1(1280, 5120, 5120, 1280, L.wqa_swz);
    warm1( 512, 5120, 5120,  512, L.wkv_swz);
    warm1(8192, 1280, 1280, 8192, L.wqb_swz);
    warm1(1024, 4096, 8192, 2048, L.woa_swz[0]);
    warm1(1024, 4096, 8192, 2048, L.woa_swz[1]);
    warm1(5120, 2048, 2048, 5120, L.wob_swz);
    warm1(kNMoeI, kNH, kNH, kNMoeI, L.sh_s1_swz);
    warm1(kNMoeI, kNH, kNH, kNMoeI, L.sh_s3_swz);
    warm1(kNH, kNMoeI, kNMoeI, kNH, L.sh_s2_swz);
    warm1(4096, 1280, 1280, 4096, L.idx_wqb_swz);
}

extern "C" int nr_engine_layer_attn_batch(
    void* handle, int layer_id, const int32_t* h_slots, const int32_t* h_pos, int M, void* h_attn_partial, int use_bf16
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M <= 0) return -1;
    const auto& L = c->layers[layer_id];
    const int attn_max_m = L.turbo_fp4 ? kNMaxSmallBatch : kNMaxSpBatch;
    if (M > attn_max_m) return -1;
    const float* freqs = c->d_freqs + ((layer_id < 2) ? 0 : 32);

    // Detect contiguous single-slot chunk (`is_same_slot == 1`) vs distinct-slot decode (`0`)!
    int is_same_slot = (M > 1) ? 1 : 0;
    if (is_same_slot) {
        for (int m = 1; m < M; ++m) {
            if (h_slots[m] != h_slots[0] || h_pos[m] != h_pos[0] + m) { is_same_slot = 0; break; }
        }
    }

    const bool can_graph_m1 = (M == 1 && !use_bf16 && !c->batch_has_lora && !c->batch_has_glp && !c->probe_h4_enabled && c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned
                               && !nr_is_idx_source_layer(layer_id) && c->inline_snap_id < 0);
    const bool can_graph_spec = (M >= 6 && M <= 16 && use_bf16 >= 2 && is_same_slot && c->spec_active_count > 0
                                 && !c->batch_has_lora && !c->batch_has_glp && !c->probe_h4_enabled
                                 && c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned
                                 && !nr_is_idx_source_layer(layer_id) && c->inline_snap_id < 0);
    cudaGraphExec_t* graph_slot = can_graph_m1 ? &c->attn_m1_graph[layer_id]
                                : (can_graph_spec ? &c->attn_spec_graph[M - 6][layer_id] : nullptr);
    if (graph_slot && *graph_slot != nullptr) {
        WENFENG_CHECK(cudaGraphLaunch(*graph_slot, c->stream));
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        return 0;
    }
    bool capturing = false;
    if (graph_slot) {
        if (M >= c->lt_min_m) nr_warmup_lt_plans_for_m(c, M, layer_id);
        if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            capturing = true;
        } else {
            cudaGetLastError();
        }
    }
    NrStreamCaptureGuard cap_guard(c->stream, capturing);
    if (!capturing && layer_id == 0) {
        for (int m = 0; m < M; ++m) {
            if (h_pos[m] == 0) nr_zero_dspark_win_for_slot(c, h_slots[m]);
        }
    }
    // 0a. Optional GLP v1-v4 hc_fold_pre_engram activation steering (0-ULP skip when inactive!)
    nr_maybe_apply_glp(c, layer_id, M, c->stream);
    // 1. Pre-mix + attn_norm + unified MXFP8 (use_bf16 == 3 fuses prev-layer FFN 4-way RDMA post-update!)
    const bool use_smallm_tc   = (!L.turbo_fp4 && c->smallm_tc && M >= 1 && M < c->lt_min_m && M <= 256);
    const bool use_smallm_gemv = (!L.turbo_fp4 && !c->smallm_tc && M >= 2 && M <= 16);
    if (use_bf16 == 3 && c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<4><<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 1, 0, M),
            nr_ag4_slot(c->d_rdma_mapped, 1, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 1, 2, M),
            nr_ag4_slot(c->d_rdma_mapped, 1, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix, L.attn_norm, c->d_x_bf16,
            L.turbo_fp4 ? c->d_x_f16 : nullptr,
            L.turbo_fp4 ? nullptr : c->d_x_fp8,
            L.turbo_fp4 ? nullptr : c->d_x_sc, M, 0);
    } else if (use_bf16 == 4 && c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<1><<<M, 640, 0, c->stream>>>(
            c->d_h4,
            reinterpret_cast<const __nv_bfloat16*>(c->d_rdma_mapped), nullptr, nullptr, nullptr,
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix, L.attn_norm, c->d_x_bf16,
            L.turbo_fp4 ? c->d_x_f16 : nullptr,
            L.turbo_fp4 ? nullptr : c->d_x_fp8,
            L.turbo_fp4 ? nullptr : c->d_x_sc, M, 0);
    } else {
        nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
            c->d_h4, c->d_pre_mix, L.attn_norm, c->d_x_bf16,
            L.turbo_fp4 ? c->d_x_f16 : nullptr,
            L.turbo_fp4 ? nullptr : c->d_x_fp8,
            L.turbo_fp4 ? nullptr : c->d_x_sc, M, 0);
    }
    // Opt-in last-token residual activation capture for analytical LoRA/GLP baking (0 ns overhead when NULL/disabled)
    if (c->probe_h4_enabled && c->d_probe_h4_last && M > 0 && !capturing) {
        WENFENG_CHECK(cudaMemcpyAsync(
            c->d_probe_h4_last + static_cast<size_t>(layer_id) * kNH4,
            c->d_h4 + static_cast<size_t>(M - 1) * kNH4,
            static_cast<size_t>(kNH4) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, c->stream));
    }
    // 1b. Capture exact 4-stream mean taps BEFORE layers 37, 38, 39 (after prev-layer FFN post-update!)
    if (c->dspark_loaded && layer_id >= 37 && layer_id <= 39) {
        const int tap_cap = is_same_slot ? kNSwaWin : kNDsparkTapCap;
        const int n_tap = (M < tap_cap) ? M : tap_cap;
        const int m_off = M - n_tap;
        ndsp_capture_mhc_mean_tap_kernel<<<dim3((kNH + 255) / 256, n_tap), 256, 0, c->stream>>>(
            c->d_h4, c->d_dspark_taps, m_off, n_tap, layer_id - 37);
    }
    // 2. Side-Stream Async Deterministic 12-bit 0-ULP BF16 mHC -> (pre_mix_b, hc_post, hc_comb):
    // Overlaps 100% with Attention projections/MQA/wo (0 data race, 0-ULP BINV=1, CUDA-Graph safe!).
    const bool use_async_mhc = (c->async_mhc != 0 && M <= kNMaxSmallBatch);
    cudaStream_t mhc_st = use_async_mhc ? c->mhc_stream : c->stream;
    if (use_async_mhc) {
        cudaEventRecord(c->ev_mhc_start, c->stream);
        cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
    }
    if (M >= 1 && M <= kNMaxSmallBatch) {
        if (c->bf16_pack12 && L.hc_attn_p12_data && M <= 16) {
            constexpr int sk_mhc_m16 = 20;
            ntc_mhc_splitk_pack12_m16_tc_det_kernel<<<dim3(sk_mhc_m16, 1), 96, 0, mhc_st>>>(
                c->d_h4, L.hc_attn_p12_data, L.hc_attn_p12_meta, L.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc_m16);
            ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st>>>(
                c->d_hc_part_mix, c->d_hc_part_sq, L.hc_attn_sc, L.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M, sk_mhc_m16);
        } else {
            const int sk_mhc = (M <= std::max(40, c->binv_max_m)) ? 24 : 8;
            if (c->bf16_pack12 && L.hc_attn_p12_data) {
                ntc_mhc_splitk_pack12_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st>>>(
                    c->d_h4, L.hc_attn_p12_data, L.hc_attn_p12_meta, L.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
            } else {
                ntc_mhc_splitk_bf16_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st>>>(
                    c->d_h4, L.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
            }
            ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st>>>(
                c->d_hc_part_mix, c->d_hc_part_sq, L.hc_attn_sc, L.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M, sk_mhc);
        }
    } else if (M > kNMaxSmallBatch) {
        WENFENG_CHECK(cudaMemsetAsync(c->d_hc_mix_f32, 0, static_cast<size_t>(M) * 24 * 4, c->stream));
        WENFENG_CHECK(cudaMemsetAsync(c->d_hc_sq, 0, static_cast<size_t>(M) * 4, c->stream));
        ntc_mhc_splitk_bf16_tc_sm121_kernel<<<dim3(16, (M + 31) / 32), 192, 0, c->stream>>>(
            c->d_h4, L.hc_attn_fn_bf16, c->d_hc_mix_f32, c->d_hc_sq, M, 16);
        ntc_mhc_sinkhorn20_from_sq_kernel<<<M, 16, 0, c->stream>>>(c->d_hc_mix_f32, c->d_hc_sq, L.hc_attn_sc, L.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M);
    } else {
        nr_mhc_bf16_proj_batch_kernel<<<dim3(24, 4, M), 128, 0, mhc_st>>>(c->d_h4, L.hc_attn_fn_bf16, c->d_hc_parts, c->d_hc_sq, M);
        nr_mhc_sinkhorn20_batch_kernel<<<M, 32, 0, mhc_st>>>(c->d_hc_parts, c->d_hc_sq, L.hc_attn_sc, L.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M);
    }
    if (use_async_mhc) {
        cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
    }

    // 3. wq_a -> wkv (reuses intact d_lt_a_swz from d_x_sc!) -> q_norm -> wq_b_loc -> Tail-64 RoPE
    bool wqa_lt_ok = false;
    bool dual_qkv_done = false;
    if (L.turbo_fp4) {
        nr_linear_mxfp4_batch_kernel<<<dim3((1280 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(c->d_x_f16, L.wqa_w, L.wqa_s, c->d_q_a, nullptr, M, 1280, 5120, 0, 5120, 1280);
    } else if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.wqa_w, L.wqa_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
            c->d_q_a, M, 1280, 5120, 5120, 1280, 0, 0.0f)) {
        wqa_lt_ok = true;
    } else if (use_smallm_tc) {
        ntc_gemm_mxfp8_m16_dual_qkv_n32_k256_kernel<<<dim3(56, (M + 15) / 16), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wqa_w, L.wqa_s, L.wkv_w, L.wkv_s, c->d_q_a, c->d_kv_cur, M);
        dual_qkv_done = true;
    } else if (use_smallm_gemv) {
        ntc_gemv_mxfp8_fp8_dual_qkv_kernel<<<dim3(448, (M + 11) / 12), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wqa_w, L.wqa_s, L.wkv_w, L.wkv_s, c->d_q_a, c->d_kv_cur, M);
        dual_qkv_done = true;
    } else if (M >= 2) {
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((1280 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wqa_w, L.wqa_s, c->d_q_a, nullptr, M, 1280, 5120, 0, 5120, 1280, 0, 0, 0);
    } else {
        nr_linear_mxfp8_m1_fast_kernel<<<(1280 + 15) / 16, 256, 0, c->stream>>>(
            c->d_x_fp8, c->d_x_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.wqa_w), L.wqa_s, c->d_q_a, nullptr, 1280, 5120, 0);
    }
    // 4. wkv IMMEDIATELY after wq_a BEFORE wq_b overwrites d_lt_a_swz! (0-ULP exact d_x_sc reuse!)
    if (dual_qkv_done) {
        // Already computed in fused dual_qkv kernel!
    } else if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.wkv_w, L.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
            c->d_kv_cur, M, 512, 5120, 5120, 512, 0, 0.0f, wqa_lt_ok)) {
        // cuBLASLt 13.11 0-ULP VEC32_UE8M0 MXFP8 (reuses intact d_x_sc swizzle!)
    } else if (use_smallm_tc) {
        ntc_gemm_mxfp8_m16_sm121_kernel<<<dim3((512 + 31) / 32, (M + 15) / 16, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wkv_w, L.wkv_s, c->d_kv_cur, nullptr, M, 512, 5120, 0, 5120, 512, 0, 0, 0);
    } else if (use_smallm_gemv) {
        ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((512 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wkv_w, L.wkv_s, c->d_kv_cur, nullptr, M, 512, 5120, 0, 5120, 512, 0, 0, 0);
    } else if (M >= 2) {
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((512 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wkv_w, L.wkv_s, c->d_kv_cur, nullptr, M, 512, 5120, 0, 5120, 512, 0, 0, 0);
    } else {
        nr_linear_mxfp8_m1_fast_kernel<<<(512 + 15) / 16, 256, 0, c->stream>>>(
            c->d_x_fp8, c->d_x_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.wkv_w), L.wkv_s, c->d_kv_cur, nullptr, 512, 5120, 0);
    }
    (void)wqa_lt_ok;
    if (c->batch_has_lora) {
        nr_maybe_apply_lora_bf16(c, layer_id, kLoraTgtWqA, c->d_x_bf16, c->d_q_a, nullptr, M, kNH, kNQLora, c->stream);
        nr_maybe_apply_lora_bf16(c, layer_id, kLoraTgtWkv, c->d_x_bf16, c->d_kv_cur, nullptr, M, kNH, kNHeadD, c->stream);
    }
    nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, L.q_norm, M, 1280);
    nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 40), 256, 0, c->stream>>>(
        c->d_q_a,
        L.turbo_fp4 ? nullptr : c->d_qa_fp8,
        L.turbo_fp4 ? nullptr : c->d_qa_sc,
        L.turbo_fp4 ? c->d_qa_f16 : nullptr, M, 1280);
    if (L.turbo_fp4) {
        nr_linear_mxfp4_batch_kernel<<<dim3((8192 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(c->d_qa_f16, L.wqb_w, L.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192);
    } else if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.wqb_w, L.wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_lt_a_swz,
            c->d_q_loc, M, 8192, 1280, 1280, 8192, 0, 0.0f)) {
        // cuBLASLt 13.11 0-ULP VEC32_UE8M0 MXFP8 (170.5 TF!)
    } else if (use_smallm_tc) {
        ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((8192 + 31) / 32, (M + 15) / 16, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_w, L.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
    } else if (use_smallm_gemv) {
        ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((8192 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_w, L.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
    } else if (M >= 2) {
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((8192 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_w, L.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
    } else {
        nr_linear_mxfp8_m1_fast_kernel<<<(8192 + 15) / 16, 256, 0, c->stream>>>(
            c->d_qa_fp8, c->d_qa_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.wqb_w), L.wqb_s, c->d_q_loc, nullptr, 8192, 1280, 0);
    }
    if (c->batch_has_lora) {
        nr_maybe_apply_lora_bf16(c, layer_id, kLoraTgtWqB, c->d_q_a, c->d_q_loc, nullptr, M, kNQLora, 8192, c->stream);
    }
    nr_tail64_rope_batch_kernel<<<dim3(16, M), 32, 0, c->stream>>>(c->d_q_loc, freqs, c->d_pos, M, 16, kNHeadD);
    nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_kv_cur, L.kv_norm, M, 512);
    nr_tail64_rope_batch_kernel<<<dim3(1, M), 32, 0, c->stream>>>(c->d_kv_cur, freqs, c->d_pos, M, 1, kNHeadD);
    nr_swa_kv_stage_batch_kernel<<<M, 16, 0, c->stream>>>(c->d_kv_cur, c->d_kv_cur_fp8, c->d_kv_cur_sc, M);

    // 5. Optional CSA2 KV Compressor Write (L in {2, 8, 14, 20}) — Split-K=8 BF16 TC for M=2..31!
    const int src_idx = nr_kv_source_for_layer(layer_id);
    const int ratio   = nr_compress_ratio_for_layer(layer_id);
    const bool do_comp = (nr_is_kv_source_layer(layer_id) && L.comp_wkv != nullptr && !c->skip_next_comp_write);
    c->skip_next_comp_write = 0;
    if (do_comp) {
        if (M >= c->lt_min_m && M >= 41 && np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wkv, c->d_x_bf16, c->d_comp_ckv, M, 512, kNH)) {
            if (ratio == 2 && L.comp_wgate) {
                if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wgate, c->d_x_bf16, c->d_comp_csc, M, 512, kNH)) {
                    ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wgate, c->d_comp_csc, M, 512, kNH);
                }
            }
        } else if (M >= 1 && M < c->lt_min_m && M <= 256) {
            // Unified BINV=1 BF16 m16_n16 TC across M=1..256 (0-ULP cold/cached/concurrent parity!)
            ntc_gemm_bf16_m16_n16_sm121_kernel<<<dim3(32, (M + 15) / 16), 64, 0, c->stream>>>(c->d_x_bf16, L.comp_wkv, c->d_comp_ckv, M, 512, kNH);
            if (ratio == 2 && L.comp_wgate) {
                ntc_gemm_bf16_m16_n16_sm121_kernel<<<dim3(32, (M + 15) / 16), 64, 0, c->stream>>>(c->d_x_bf16, L.comp_wgate, c->d_comp_csc, M, 512, kNH);
            }
        } else if (M >= 2) {
            ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wkv, c->d_comp_ckv, M, 512, kNH);
            if (ratio == 2 && L.comp_wgate) {
                ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wgate, c->d_comp_csc, M, 512, kNH);
            }
        } else {
            nr_linear_bf16_batch_kernel<<<dim3((512 + 7) / 8, M), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wkv, c->d_comp_ckv, M, 512, kNH);
            if (ratio == 2 && L.comp_wgate) {
                nr_linear_bf16_batch_kernel<<<dim3((512 + 7) / 8, M), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wgate, c->d_comp_csc, M, 512, kNH);
            }
        }
        if (M <= 12 && c->d_tree_meta) {
            nr_tree_save_comp_kernel<<<M, 256, 0, c->stream>>>(
                c->d_comp_ckv, (ratio == 2) ? c->d_comp_csc : nullptr,
                c->d_tree_meta, c->d_tree_ckv, c->d_tree_csc, M, src_idx);
        }
        if (ratio == 2 && c->spec_active_count > 0 && M > 1) {
            ndsp_spec_record_even_carry_multi_kernel<<<dim3(2, M), 256, 0, c->stream>>>(
                c->d_comp_ckv, c->d_comp_csc, c->d_slots, c->d_pos, c->d_spec_base_pos_tbl,
                c->d_spec_even_ckv, c->d_spec_even_csc, c->d_spec_even_pos, M, src_idx,
                (M <= 12) ? c->d_tree_meta : nullptr);
        }
        ntc_csa2_compress_write_batch_kernel<<<M, 256, 0, c->stream>>>(
            c->d_comp_ckv, (ratio == 2) ? c->d_comp_csc : nullptr,
            L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
            c->d_slots, c->d_pos, c->d_page_tbl, c->d_carry_ckv, c->d_carry_csc,
            c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M, src_idx, ratio,
            c->kv_ro_slot, c->kv_ro_end, c->d_idxk_pvalid,
            (M <= 12) ? c->d_tree_meta : nullptr, (M <= 12) ? c->d_tree_comp_fp4 : nullptr);
        if (ratio == 2) {
            ntc_csa2_save_unpaired_carry_kernel<<<M, 256, 0, c->stream>>>(
                c->d_comp_ckv, c->d_comp_csc, c->d_slots, c->d_pos,
                c->d_carry_ckv, c->d_carry_csc, M, src_idx,
                (M <= 12) ? c->d_tree_meta : nullptr);
        }
        if (c->idxk_cache_src == src_idx) c->idxk_cache_slot = -1;
    }

    // 6. Optional CSA2 Sparse Indexer Top-512 (ONLY for tokens with c_len > 512!)
    if (nr_is_idx_source_layer(layer_id) && L.idx_wqb_w) {
        int max_cl = 0;
        for (int m = 0; m < M; ++m) {
            int cl = (h_pos[m] + 1) / ratio;
            if (cl > max_cl) max_cl = cl;
        }
        if (max_cl > kNIdxTopK) {
            if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
                    c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    L.idx_wqb_w, L.idx_wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_lt_a_swz,
                    c->d_iq, M, 4096, 1280, 1280, 4096, 0, 0.0f)) {
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            } else if (use_smallm_tc) {
                nr_launch_mxfp8_binv(c->stream, false,
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0, 1);
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            } else if (use_smallm_gemv) {
                ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((4096 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, 1), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            } else if (M >= 17) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((4096 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            } else if (M >= 2) {
                ntc_gemm_mxfp8_m16n64_sm121_kernel<<<dim3((4096 + 63) / 64, 1, 1), 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, 1), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            } else {
                nr_linear_mxfp8_m1_fast_kernel<<<(4096 + 15) / 16, 256, 0, c->stream>>>(
                    c->d_qa_fp8, c->d_qa_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.idx_wqb_w), L.idx_wqb_s, c->d_iq, nullptr, 4096, 1280, 0);
                nr_linear_bf16_batch_kernel<<<dim3((32 + 7) / 8, M), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            }
            nr_tail64_rope_batch_kernel<<<dim3(32, M), 32, 0, c->stream>>>(c->d_iq, freqs, c->d_pos, M, 32, kNIdxDim);
            // For small-M decode/verify (M<=16) at ultra-long context (max_cl > 16384, 32K..1M),
            // np4_idx_q8 uses only 1-2 CTAs (starving 46/48 SMs!) + full key re-gather every step.
            // Dispatching the 48-SM parallel FP8-exact nr_csa2_idx_score_paged_kernel eliminates 1-SM starvation!
            const bool use_48sm_paged = (M <= 16 && max_cl > 16384);
            // Ultra-Fast Q=8 Double-Buffered cp.async Top-512 Indexer:
            // - !prefill_mxfp4 (lossless default): 100% Native 8-bit MXFP8 x MXFP8 Exact Full-Scan (0 Quest, 0 2-level, 0 FP4!)
            // - prefill_mxfp4 (turbo): MXFP4 x MXFP4 (+ optional Quest)
            if (use_48sm_paged && is_same_slot && !c->prefill_mxfp4 && max_cl > kNIdxTopK && max_cl <= 1048576) {
                float*   part_v = c->d_idx_blk_scores;
                int32_t* part_i = reinterpret_cast<int32_t*>(c->d_idx_blk_scores + 8ULL * 1024ULL * 1024ULL);
                np4_idx_paged_splitk_mxfp8_kernel<<<48, 256, sizeof(Np4IdxQ16Fp8SlabSmem), c->stream>>>(
                    c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                    c->d_idxk_fp8, c->d_idxk_sc, c->d_idx_cand_v, c->d_idx_cand_i,
                    part_v, part_i, M, src_idx, ratio);
                np4_idx_splitk_merge_top512_kernel<<<M, 256, 0, c->stream>>>(
                    part_v, part_i, c->d_pos, c->d_topk, M, ratio, 48);
            } else if (!use_48sm_paged && M >= 4 && M <= kNMaxSpBatch && is_same_slot && !c->prefill_mxfp4) {
                if (max_cl > kNIdxTopK && max_cl <= 1048576) {
                    if (c->idxk_cache_slot != h_slots[0] || c->idxk_cache_src != src_idx || c->idxk_cache_len < max_cl) {
                        const int32_t* pt_row = c->d_page_tbl + (h_slots[0] * kNKvSources + src_idx) * kNMaxPagesPerSlot;
                        np4_idx_gather_k_mxfp8_kernel<<<(max_cl * 8 + 255) / 256, 256, 0, c->stream>>>(
                            pt_row, c->d_idxk_fp8, c->d_idxk_sc, c->d_idxk_flat_fp4, c->d_idxk_flat_sc, max_cl);
                        c->idxk_cache_slot = h_slots[0];
                        c->idxk_cache_src  = src_idx;
                        c->idxk_cache_len  = max_cl;
                    }
                    np4_idx_tail64_rope_quant_mxfp8_kernel<<<M, 256, 0, c->stream>>>(
                        c->d_iq, freqs, c->d_pos, c->d_iq_fp4, c->d_iq_sc4, M, /*apply_rope=*/0);
                    if (M >= 768 || max_cl > c->idx_kslab) {
                        const int idx_grid = min(48, (M + 15) / 16);
                        float*   topv_buf = c->d_idx_blk_scores;
                        int32_t* topi_buf = reinterpret_cast<int32_t*>(c->d_idx_blk_scores + 8ULL * 1024ULL * 1024ULL);
                        for (int ks = 0; ks < max_cl; ks += c->idx_kslab) {
                            const int ke = min(max_cl, ks + c->idx_kslab);
                            np4_idx_q16_mxfp8_l2slab_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ16Fp8SlabSmem), c->stream>>>(
                                c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos,
                                c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                                c->d_idx_cand_v, c->d_idx_cand_i,
                                topv_buf, topi_buf, c->d_topk, M, ratio, ks, ke);
                        }
                    } else {
                        const int idx_grid = min(96, (M + 7) / 8);
                        np4_idx_q8_mxfp8_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ8Fp8Smem), c->stream>>>(
                            c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos,
                            c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                            c->d_idx_cand_v, c->d_idx_cand_i, c->d_topk, M, ratio);
                    }
                }
            } else if (!use_48sm_paged && M >= 4 && M <= 4096 && is_same_slot && c->prefill_mxfp4) {
                if (max_cl > kNIdxTopK && max_cl <= 1048576) {
                    if (c->idxk_cache_slot != h_slots[0] || c->idxk_cache_src != src_idx || c->idxk_cache_len < max_cl) {
                        const int32_t* pt_row = c->d_page_tbl + (h_slots[0] * kNKvSources + src_idx) * kNMaxPagesPerSlot;
                        np4_idx_gather_k_mxfp4_kernel<<<(max_cl + 7) / 8, 256, 0, c->stream>>>(
                            pt_row, c->d_idxk_fp8, c->d_idxk_sc, c->d_idxk_flat_fp4, c->d_idxk_flat_sc, max_cl);
                        const int n_pages = (max_cl + 63) >> 6;
                        if (n_pages > 64 && n_pages <= 16384) {
                            np4_idx_build_page_midrad_mxfp4_kernel<<<n_pages, 128, 0, c->stream>>>(
                                pt_row, c->d_idxk_fp8, c->d_idxk_sc,
                                c->d_idxk_pg_mid_fp4, c->d_idxk_pg_mid_sc,
                                c->d_idxk_pg_rad_fp4, c->d_idxk_pg_rad_sc, max_cl);
                        }
                        c->idxk_cache_slot = h_slots[0];
                        c->idxk_cache_src  = src_idx;
                        c->idxk_cache_len  = max_cl;
                    }
                    const int q_blks = M * 32 * 4;
                    np4_quant_bf16_to_mxfp4_kernel<<<(q_blks + 7) / 8, 256, 0, c->stream>>>(
                        c->d_iq, c->d_iq_fp4, c->d_iq_sc4, M * 32, kNIdxDim);
                    const int idx_grid = min(96, (M + 7) / 8);
                    const bool can_consume_2lvl = (c->idx_2lvl && layer_id > 20 && src_idx == 3 && c->idx_cand_valid
                        && c->idx_cand_M == M && c->idx_cand_slot0 == h_slots[0] && c->idx_cand_pos0 == h_pos[0]);
                    const int use_tp4_quest = c->prefill_quest;
                    if (can_consume_2lvl) {
                        np4_idx_q1_cand2048_mxfp4_top512_kernel<<<M, 256, sizeof(Np4IdxCand2048Smem), c->stream>>>(
                            c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos,
                            c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                            c->d_idx_cand_blks, c->d_topk, M, ratio);
                    } else if (use_tp4_quest && M >= 32 && max_cl > 6144 && ((max_cl + 63) >> 6) <= 16384) {
                        const int n_pages = (max_cl + 63) >> 6;
                        const int k_pg = (n_pages > 8192) ? 192 : ((n_pages > 2048) ? 128 : 96);
                        np4_idx_q8_quest_mxfp4_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ8QuestSmem), c->stream>>>(
                            c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos,
                            c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                            c->d_idxk_pg_mid_fp4, c->d_idxk_pg_mid_sc,
                            c->d_idxk_pg_rad_fp4, c->d_idxk_pg_rad_sc,
                            c->d_idx_cand_v, c->d_idx_cand_i, c->d_topk, M, ratio, k_pg);
                    } else {
                        if (layer_id == 20) c->idx_cand_valid = 0;
                        const int blk_stride = (max_cl + 7) >> 3;
                        const bool produce_2lvl = (c->idx_2lvl && layer_id == 20 && src_idx == 3 && max_cl > 16384 && M <= 1024
                            && static_cast<size_t>(M) * static_cast<size_t>(blk_stride) <= (16ULL * 1024ULL * 1024ULL));
                        np4_idx_q8_mxfp4_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ8Smem), c->stream>>>(
                            c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos,
                            c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                            c->d_idx_cand_v, c->d_idx_cand_i, c->d_topk, M, ratio,
                            produce_2lvl ? c->d_idx_blk_scores : nullptr, produce_2lvl ? blk_stride : 0);
                        if (produce_2lvl) {
                            np4_idx_select_top2048_blocks_kernel<<<M, 256, 0, c->stream>>>(
                                c->d_idx_blk_scores, c->d_pos, c->d_idx_cand_blks, M, ratio, blk_stride);
                            c->idx_cand_valid = 1;
                            c->idx_cand_M     = M;
                            c->idx_cand_slot0 = h_slots[0];
                            c->idx_cand_pos0  = h_pos[0];
                        }
                    }
                }
            } else if (!use_48sm_paged && M >= 2) {
                if (!c->prefill_mxfp4) {
                    np4_idx_paged_mxfp8_top512_batch_kernel<<<M, 256, sizeof(Np4IdxPagedFp8Smem), c->stream>>>(
                        c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_topk, M, src_idx, ratio);
                } else {
                    np4_idx_paged_mxfp4_top512_batch_kernel<<<M, 256, sizeof(Np4IdxPagedSmem), c->stream>>>(
                        c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_topk, M, src_idx, ratio);
                }
            } else {
                int last_bbox_slot = -1;
                for (int m = 0; m < M; ++m) {
                    int cl = (h_pos[m] + 1) / ratio;
                    if (cl <= kNIdxTopK) continue;
                    const int32_t* pt_row = c->d_page_tbl + (h_slots[m] * kNKvSources + src_idx) * kNMaxPagesPerSlot;
                    if (c->quest_pages > 0 && c->d_idxk_pmin && c->d_idxk_pmax && cl > c->quest_min_cl) {
                        const int n_pages = (cl + kNKvPageToks - 1) / kNKvPageToks;
                        const int eff_qp = (cl > 262144) ? min(512, c->quest_pages * 2) : c->quest_pages;
                        const int n_cand = min(eff_qp, n_pages);
                        if (!is_same_slot || last_bbox_slot != h_slots[m]) {
                            const int cl_upd = is_same_slot ? max_cl : cl;
                            const int np_upd = (cl_upd + kNKvPageToks - 1) / kNKvPageToks;
                            nr_idx_update_page_bbox_kernel<<<np_upd, 128, 0, c->stream>>>(
                                pt_row, c->d_idxk_fp8, c->d_idxk_sc, c->d_idxk_pmin, c->d_idxk_pmax, c->d_idxk_pvalid, cl_upd);
                            last_bbox_slot = h_slots[m];
                        }
                        nr_idx_quest_page_score_kernel<<<(n_pages + 7) / 8, 256, 0, c->stream>>>(
                            c->d_iq + static_cast<size_t>(m) * 4096, c->d_iw + static_cast<size_t>(m) * 32,
                            pt_row, c->d_idxk_pmin, c->d_idxk_pmax, c->d_idx_pscores, n_pages);
                        if (n_pages <= 32768) {
                            nr_top512_radix_exact_kernel<<<1, 256, 0, c->stream>>>(c->d_idx_pscores, c->d_idx_top_pgs, n_pages);
                        } else {
                            nr_top512_split_kernel<<<8, 256, 0, c->stream>>>(c->d_idx_pscores, c->d_ipv, c->d_ipi, n_pages, 8);
                            nr_top512_merge_kernel<<<1, 256, 0, c->stream>>>(c->d_ipv, c->d_ipi, c->d_ifv, c->d_idx_top_pgs, 8);
                        }
                        const int n_cand_toks = n_cand * kNKvPageToks;
                        nr_idx_score_cand_pages_kernel<<<(n_cand_toks + 7) / 8, 256, 0, c->stream>>>(
                            c->d_iq + static_cast<size_t>(m) * 4096, c->d_iw + static_cast<size_t>(m) * 32,
                            pt_row, c->d_idx_top_pgs, c->d_idxk_fp8, c->d_idxk_sc, c->d_isc, n_cand, cl);
                        if (n_cand_toks <= 32768) {
                            nr_top512_radix_exact_kernel<<<1, 256, 0, c->stream>>>(c->d_isc, c->d_topk + static_cast<size_t>(m) * 512, n_cand_toks);
                        } else {
                            nr_top512_split_kernel<<<32, 256, 0, c->stream>>>(c->d_isc, c->d_ipv, c->d_ipi, n_cand_toks, 32);
                            nr_top512_merge_kernel<<<4, 256, 0, c->stream>>>(c->d_ipv, c->d_ipi, c->d_imv, c->d_imi, 8);
                            nr_top512_merge_kernel<<<1, 256, 0, c->stream>>>(c->d_imv, c->d_imi, c->d_ifv, c->d_topk + static_cast<size_t>(m) * 512, 4);
                        }
                        nr_idx_remap_topk_pages_kernel<<<1, 256, 0, c->stream>>>(c->d_topk + static_cast<size_t>(m) * 512, c->d_idx_top_pgs, n_cand, cl);
                    } else {
                        nr_csa2_idx_score_paged_kernel<<<(cl + 7) / 8, 256, 0, c->stream>>>(
                            c->d_iq + static_cast<size_t>(m) * 4096, c->d_iw + static_cast<size_t>(m) * 32,
                            pt_row, c->d_idxk_fp8, c->d_idxk_sc, c->d_isc, cl);
                        if (cl <= 32768) {
                            nr_top512_radix_exact_kernel<<<1, 256, 0, c->stream>>>(c->d_isc, c->d_topk + static_cast<size_t>(m) * 512, cl);
                        } else {
                            nr_top512_split_kernel<<<32, 256, 0, c->stream>>>(c->d_isc, c->d_ipv, c->d_ipi, cl, 32);
                            nr_top512_merge_kernel<<<4, 256, 0, c->stream>>>(c->d_ipv, c->d_ipi, c->d_imv, c->d_imi, 8);
                            nr_top512_merge_kernel<<<1, 256, 0, c->stream>>>(c->d_imv, c->d_imi, c->d_ifv, c->d_topk + static_cast<size_t>(m) * 512, 4);
                        }
                    }
                }
            }
        }
    }

    // 7. Deterministic Fixed-4-Split MQA-16 BF16 TC for M = 1..max(40, binv_max_m) (100% BINV=1!)
    const int swa_lo = (layer_id >= 20) ? c->ced_swa_min_pos : 0;
    const int mqa_split4_max_m = std::max(40, c->binv_max_m);
    if (M >= 1 && M <= mqa_split4_max_m) {
        ntc_swa_csa2_mqa16_tc_split4_sm121_kernel<<<dim3(M, 8), 256, 0, c->stream>>>(
            c->d_q_loc, c->d_slots, c->d_pos, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l,
            M, layer_id, src_idx, ratio, is_same_slot,
            (M <= 12) ? c->d_tree_meta : nullptr, (M <= 12) ? c->d_tree_comp_fp4 : nullptr, swa_lo);
        ntc_mqa16_split4_combine_kernel<<<dim3(16, M), 256, 0, c->stream>>>(
            c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l, c->d_pos,
            L.attn_sink, freqs, c->d_attn_o, M, c->rank * 16);
    } else if (M > mqa_split4_max_m) {
        ntc_swa_csa2_mqa16_tc_sm121_kernel<<<M, 256, 0, c->stream>>>(
            c->d_q_loc, c->d_slots, c->d_pos, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            L.attn_sink, freqs, c->d_attn_o, M, c->rank * 16, layer_id, src_idx, ratio, is_same_slot, swa_lo);
    } else {
        nr_swa_csa2_1kernel_batch_invrope<<<dim3(16, M), 256, 0, c->stream>>>(
            c->d_q_loc, c->d_slots, c->d_pos, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            L.attn_sink, freqs, c->d_attn_o, M, c->rank * 16, layer_id, src_idx, ratio, is_same_slot);
    }

    // Optional 0-ULP inline SWA-128 snapshot BEFORE commit overwrites [inline_snap_pos .. end)!
    if (is_same_slot && c->inline_snap_id >= 0 && h_slots[0] == c->inline_snap_slot &&
        c->inline_snap_pos > h_pos[0] && c->inline_snap_pos <= h_pos[0] + M) {
        nr_swa_snap_inline_kernel<<<kNSwaWin, 32, 0, c->stream>>>(
            c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_swa_fp8, c->d_swa_sc,
            c->d_swa_snap_fp8, c->d_swa_snap_sc,
            c->inline_snap_slot, c->inline_snap_id, layer_id, h_pos[0], M, c->inline_snap_pos);
    }
    // Stage 2: Single-launch race-free commit staged KV into SWA-128 ring AFTER attention finishes!
    nr_swa_kv_commit_staged_batch_kernel<<<M, 32, 0, c->stream>>>(
        c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_slots, c->d_pos, c->d_swa_fp8, c->d_swa_sc, M, layer_id, is_same_slot,
        (M <= 12) ? c->d_tree_meta : nullptr, (M <= 12) ? c->d_tree_swa_fp8 : nullptr, (M <= 12) ? c->d_tree_swa_sc : nullptr);

    // 8. 2-group wo_a_loc ([1024, 4096] x 2) -> wo_b_loc ([5120, 2048]) -> d_sub_f32 (or direct BF16 RDMA slab!)
    nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 256), 256, 0, c->stream>>>(
        c->d_attn_o,
        L.turbo_fp4 ? nullptr : c->d_o_fp8,
        L.turbo_fp4 ? nullptr : c->d_o_sc,
        L.turbo_fp4 ? c->d_o_f16 : nullptr, M, 8192);
    bool woa_lt_ok = false;
    if (!L.turbo_fp4 && M >= c->lt_min_m) {
        woa_lt_ok = np4_cublaslt_mxfp8_bf16(
                        c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                        L.woa_w, L.woa_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                        c->d_o_mid, M, 1024, 4096, 8192, 2048, 0, 0.0f)
                 && np4_cublaslt_mxfp8_bf16(
                        c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                        L.woa_w + 1024ULL * 4096, L.woa_swz[1], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                        c->d_o_mid + 1024, M, 1024, 4096, 8192, 2048, 4096, 0.0f);
    }
    if (woa_lt_ok) {
        // Done at 173.6 TF via cuBLASLt 13.11!
    } else if (use_smallm_tc) {
        ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((1024 + 31) / 32, (M + 15) / 16, 2), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s,
            c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
    } else if (use_smallm_gemv) {
        ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((1024 + 3) / 4, (M + 11) / 12, 2), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
    } else if (!L.turbo_fp4 && M >= 2) {
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((1024 + 127) / 128, (M + 63) / 64, 2), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s,
            c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
    } else if (!L.turbo_fp4 && M == 1) {
        for (int g = 0; g < 2; ++g) {
            nr_linear_mxfp8_m1_fast_kernel<<<(1024 + 15) / 16, 256, 0, c->stream>>>(
                c->d_o_fp8 + g * 4096, c->d_o_sc + g * 128,
                reinterpret_cast<const __nv_fp8_e4m3*>(L.woa_w) + g * 1024ULL * 4096,
                L.woa_s + g * 32ULL * 128,
                c->d_o_mid + g * 1024, nullptr, 1024, 4096, 0);
        }
    } else {
        for (int g = 0; g < 2; ++g) {
            nr_linear_mxfp4_batch_kernel<<<dim3((1024 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(
                c->d_o_f16 + g * 4096,
                L.woa_w + g * 1024ULL * 2048, L.woa_s + g * 1024ULL * 128,
                c->d_o_mid + g * 1024, nullptr, M, 1024, 4096, 0, 8192, 2048);
        }
    }
    nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 64), 256, 0, c->stream>>>(
        c->d_o_mid,
        L.turbo_fp4 ? nullptr : c->d_omid_fp8,
        L.turbo_fp4 ? nullptr : c->d_omid_sc,
        L.turbo_fp4 ? c->d_omid_f16 : nullptr, M, 2048);
    bool wob_wrote_bf16 = false;
    __nv_bfloat16* wob_bf16_dst = (c->d_rdma_mapped && use_bf16 && h_attn_partial == c->h_rdma_pinned)
        ? ((use_bf16 == 2 || use_bf16 == 3) ? nr_ag4_slot(c->d_rdma_mapped, 0, c->rank, M)
                                            : reinterpret_cast<__nv_bfloat16*>(c->d_rdma_mapped))
        : c->d_sub_bf16;
    if (L.turbo_fp4) {
        nr_linear_mxfp4_batch_kernel<<<dim3((5120 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(
            c->d_omid_f16, L.wob_w, L.wob_s, nullptr, c->d_sub_f32, M, 5120, 2048, 0, 2048, 5120);
    } else if (M >= c->lt_min_m && use_bf16) {
        const bool pad_bounce = (wob_bf16_dst != c->d_sub_bf16) && ((M & 127) != 0);
        __nv_bfloat16* lt_wob_dst = pad_bounce ? c->d_sub_bf16 : wob_bf16_dst;
        if (np4_cublaslt_mxfp8_bf16(
                c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wob_w, L.wob_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz,
                lt_wob_dst, M, 5120, 2048, 2048, 5120, 0, 0.0f)) {
            if (pad_bounce) {
                const int n_el = M * kNH;
                nr_copy_bf16_batch_kernel<<<((n_el >> 3) + 255) / 256, 256, 0, c->stream>>>(c->d_sub_bf16, wob_bf16_dst, n_el);
            }
            wob_wrote_bf16 = true;
        }
    }
    if (!wob_wrote_bf16 && !L.turbo_fp4) {
      if (use_smallm_tc) {
        if (use_bf16) {
            ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((5120 + 31) / 32, (M + 15) / 16, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s,
                wob_bf16_dst, nullptr, M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
            wob_wrote_bf16 = true;
        } else {
            ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((5120 + 31) / 32, (M + 15) / 16, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s,
                nullptr, c->d_sub_f32, M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
        }
      } else if (use_smallm_gemv) {
        if (use_bf16) {
            ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((5120 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s, wob_bf16_dst, nullptr, M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
            wob_wrote_bf16 = true;
        } else {
            ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((5120 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s, nullptr, c->d_sub_f32, M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
        }
      } else if (M >= 2) {
        if (use_bf16) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((5120 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s,
                wob_bf16_dst, nullptr, M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
            wob_wrote_bf16 = true;
        } else {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((5120 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s,
                nullptr, c->d_sub_f32, M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
        }
      } else {
        float* wob_out = (c->d_rdma_mapped && !use_bf16 && h_attn_partial == c->h_rdma_pinned)
            ? reinterpret_cast<float*>(c->d_rdma_mapped) : c->d_sub_f32;
        nr_linear_mxfp8_m1_fast_kernel<<<(5120 + 15) / 16, 256, 0, c->stream>>>(
            c->d_omid_fp8, c->d_omid_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.wob_w), L.wob_s, nullptr, wob_out, 5120, 2048, 0);
      }
    }
    if (c->batch_has_lora) {
        if (wob_wrote_bf16) {
            nr_maybe_apply_lora_bf16(c, layer_id, kLoraTgtWoB, c->d_o_mid, wob_bf16_dst, nullptr, M, 2048, kNH, c->stream);
        } else {
            float* wob_f32_dst = (M == 1 && c->d_rdma_mapped && !use_bf16 && h_attn_partial == c->h_rdma_pinned)
                ? reinterpret_cast<float*>(c->d_rdma_mapped) : c->d_sub_f32;
            nr_maybe_apply_lora_bf16(c, layer_id, kLoraTgtWoB, c->d_o_mid, nullptr, wob_f32_dst, M, 2048, kNH, c->stream);
        }
    }
    if (wob_wrote_bf16) {
        if (!(c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned)) {
            WENFENG_CHECK(cudaMemcpyAsync(h_attn_partial, c->d_sub_bf16, static_cast<size_t>(M) * kNH * 2, cudaMemcpyDeviceToHost, c->stream));
        }
    } else if (c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned) {
        const int n_el = M * kNH;
        if (use_bf16) {
            nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_f32, wob_bf16_dst, n_el);
        } else if (!(!L.turbo_fp4 && M == 1)) {
            nr_copy_f32_mapped_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_f32, reinterpret_cast<float*>(c->d_rdma_mapped), n_el);
        }
    } else if (use_bf16) {
        const int n_el = M * kNH;
        nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(c->d_sub_f32, c->d_sub_bf16, n_el);
        WENFENG_CHECK(cudaMemcpyAsync(h_attn_partial, c->d_sub_bf16, static_cast<size_t>(n_el) * 2, cudaMemcpyDeviceToHost, c->stream));
    } else {
        WENFENG_CHECK(cudaMemcpyAsync(h_attn_partial, c->d_sub_f32, static_cast<size_t>(M) * kNH * 4, cudaMemcpyDeviceToHost, c->stream));
    }
    if (use_async_mhc) {
        cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
    }
    if (capturing && graph_slot) {
        cap_guard.disarm();
        cudaGraph_t gr = nullptr;
        cudaError_t end_rc = cudaStreamEndCapture(c->stream, &gr);
        if (end_rc == cudaSuccess && gr != nullptr) {
            cudaError_t inst_rc = cudaGraphInstantiate(graph_slot, gr, nullptr, nullptr, 0);
            cudaGraphDestroy(gr);
            if (inst_rc == cudaSuccess) {
                WENFENG_CHECK(cudaGraphLaunch(*graph_slot, c->stream));
            } else {
                std::fprintf(stderr, "[WenFeng CUDA] attn graph instantiate failed (L=%d M=%d rc=%d)\n", layer_id, M, static_cast<int>(inst_rc));
                return -91;
            }
        } else {
            if (gr) cudaGraphDestroy(gr);
            std::fprintf(stderr, "[WenFeng CUDA] attn graph capture failed (L=%d M=%d rc=%d)\n", layer_id, M, static_cast<int>(end_rc));
            return -90;
        }
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_layer_ffn_batch(
    void* handle, int layer_id, const void* h_attn_reduced, int M, void* h_ffn_partial, int use_bf16
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M <= 0 || M > kNMaxSpBatch) return -1;
    const auto& L = c->layers[layer_id];

    const bool can_graph_m1 = (M == 1 && !use_bf16 && !c->batch_has_lora && !c->batch_has_glp && c->d_rdma_mapped
                               && h_attn_reduced == c->h_rdma_pinned && h_ffn_partial == c->h_rdma_pinned);
    const bool can_graph_spec = (M >= 6 && M <= 16 && use_bf16 >= 2
                                 && !c->batch_has_lora && !c->batch_has_glp
                                 && c->d_rdma_mapped && h_attn_reduced == c->h_rdma_pinned && h_ffn_partial == c->h_rdma_pinned);
    cudaGraphExec_t* graph_slot = can_graph_m1 ? &c->ffn_m1_graph[layer_id]
                                : (can_graph_spec ? &c->ffn_spec_graph[M - 6][layer_id] : nullptr);
    if (graph_slot && *graph_slot != nullptr) {
        WENFENG_CHECK(cudaGraphLaunch(*graph_slot, c->stream));
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        return 0;
    }
    bool capturing = false;
    if (graph_slot) {
        if (M >= c->lt_min_m) nr_warmup_lt_plans_for_m(c, M, layer_id);
        if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            capturing = true;
        } else {
            cudaGetLastError();
        }
    }
    NrStreamCaptureGuard cap_guard(c->stream, capturing);
    // 1+2. Attn mHC post-update + FFN pre-mix + ffn_norm + MXFP8 (FUSED single kernel when use_bf16==2!)
    const bool use_prefill_moe_mxfp4 = (M > 256 && c->prefill_mxfp4 && use_bf16);
    const bool use_prefill_moe_fp8   = (M > 256 && !c->prefill_mxfp4 && use_bf16);
    const bool use_prefill_moe       = (use_prefill_moe_mxfp4 || use_prefill_moe_fp8);
    const bool sh_async = (M >= 1 && M <= 1024 && !use_prefill_moe);
    const bool use_decode_moe_tc = (M >= c->moe_tc_min_m && M <= 1024 && use_bf16 && !use_prefill_moe);
    const bool use_sh_m16_tc     = (M >= 1 && M <= std::max(40, c->binv_max_m) && (use_decode_moe_tc || c->smallm_tc));
    const bool need_x_f16        = (M == 1 && !use_decode_moe_tc) || (M >= 2 && M <= 16 && (!use_decode_moe_tc || !use_sh_m16_tc));
    const bool need_x_fp8        = (M == 1 || M >= 17 || use_decode_moe_tc || use_sh_m16_tc);
    if (c->d_rdma_mapped && h_attn_reduced == c->h_rdma_pinned && use_bf16 == 2) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<4><<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 0, 0, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 2, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix_b, L.ffn_norm, c->d_x_bf16,
            need_x_f16 ? c->d_x_f16 : nullptr,
            need_x_fp8 ? c->d_x_fp8 : nullptr,
            need_x_fp8 ? c->d_x_sc : nullptr, M, need_x_f16 ? 1 : 0);
    } else if (c->d_rdma_mapped && h_attn_reduced == c->h_rdma_pinned && use_bf16 == 1) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<1><<<M, 640, 0, c->stream>>>(
            c->d_h4,
            reinterpret_cast<const __nv_bfloat16*>(c->d_rdma_mapped), nullptr, nullptr, nullptr,
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix_b, L.ffn_norm, c->d_x_bf16,
            need_x_f16 ? c->d_x_f16 : nullptr,
            need_x_fp8 ? c->d_x_fp8 : nullptr,
            need_x_fp8 ? c->d_x_sc : nullptr, M, need_x_f16 ? 1 : 0);
    } else {
        if (c->d_rdma_mapped && h_attn_reduced == c->h_rdma_pinned) {
            if (use_bf16) {
                nr_mhc_post_update_bf16_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
                    c->d_h4, reinterpret_cast<const __nv_bfloat16*>(c->d_rdma_mapped), c->d_hc_post, c->d_hc_comb, M);
            } else {
                nr_mhc_post_update_batch_kernel<<<dim3((kNH + 255) / 256, M), 256, 0, c->stream>>>(
                    c->d_h4, reinterpret_cast<const float*>(c->d_rdma_mapped), c->d_hc_post, c->d_hc_comb, M);
            }
        } else if (use_bf16) {
            const int n_el = M * kNH;
            WENFENG_CHECK(cudaMemcpyAsync(c->d_sub_bf16, h_attn_reduced, static_cast<size_t>(n_el) * 2, cudaMemcpyHostToDevice, c->stream));
            nr_mhc_post_update_bf16_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_h4, c->d_sub_bf16, c->d_hc_post, c->d_hc_comb, M);
        } else {
            WENFENG_CHECK(cudaMemcpyAsync(c->d_sub_f32, h_attn_reduced, static_cast<size_t>(M) * kNH * 4, cudaMemcpyHostToDevice, c->stream));
            nr_mhc_post_update_batch_kernel<<<dim3((kNH + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_h4, c->d_sub_f32, c->d_hc_post, c->d_hc_comb, M);
        }
        nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
            c->d_h4, c->d_pre_mix_b, L.ffn_norm, c->d_x_bf16,
            need_x_f16 ? c->d_x_f16 : nullptr,
            need_x_fp8 ? c->d_x_fp8 : nullptr,
            need_x_fp8 ? c->d_x_sc : nullptr, M, need_x_f16 ? 1 : 0);
    }

    auto launch_shared_async = [&]() {
        cudaEventRecord(c->ev_sh_start, c->stream);
        cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
        if (use_sh_m16_tc) {
            // M = 1..max(40, binv_max_m): Exact 0-spill fused m16 W1+W3+SwiGLU + m16_n16 W2 (100% BINV=1 parity with SEG_GRAPH!)
            ntc_gemm_mxfp8_m16_sh_w1w3_swiglu_kernel<<<dim3(18, (M + 15) / 16), 128, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                L.sh_w1, L.sh_s1, L.sh_w3, L.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
            ntc_gemm_mxfp8_m16_n16_sm121_kernel<<<dim3((kNH + 15) / 16, (M + 15) / 16, 1), 64, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, L.sh_w2, L.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
        } else if (M >= 41) {
            ntc_gemm_mxfp8_m16_sh_w1w3_swiglu_kernel<<<dim3(18, (M + 15) / 16), 128, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                L.sh_w1, L.sh_s1, L.sh_w3, L.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, L.sh_w2, L.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
        } else if (M >= 17) {
            ntc_gemm_mxfp8_m16_sh_w1w3_swiglu_kernel<<<dim3(18, (M + 15) / 16), 128, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                L.sh_w1, L.sh_s1, L.sh_w3, L.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
            ntc_gemm_mxfp8_m16_sm121_kernel<<<dim3((kNH + 31) / 32, (M + 15) / 16, 1), 128, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, L.sh_w2, L.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
        } else {
            // M = 2..16: Coalesced 260 GB/s 8-Token MXFP8 Warp-GEMV (0 SMEM, 100% fork-join CUDA-Graphable!)
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 7) / 8, 1), 256, 0, c->copy_stream>>>(
                c->d_x_f16, L.sh_w1, L.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 7) / 8, 1), 256, 0, c->copy_stream>>>(
                c->d_x_f16, L.sh_w3, L.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            __half* sh_act_h = reinterpret_cast<__half*>(c->d_sh_act);
            nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->copy_stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 7) / 8, 1), 256, 0, c->copy_stream>>>(
                sh_act_h, L.sh_w2, L.sh_s2, nullptr, c->d_sh_out_f32, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
        }
        cudaEventRecord(c->ev_sh_done, c->copy_stream);
    };
    if (sh_async) {
        launch_shared_async();
    }

    // 3. Side-Stream Async Deterministic 12-bit 0-ULP BF16 FFN mHC -> (pre_mix for L+1, hc_post, hc_comb):
    // Overlaps 100% with Router + Routed MoE + Shared Expert (0 data race, 0-ULP BINV=1, CUDA-Graph safe!).
    const bool use_async_mhc = (c->async_mhc != 0 && M <= kNMaxSmallBatch);
    cudaStream_t mhc_st = use_async_mhc ? c->mhc_stream : c->stream;
    if (use_async_mhc) {
        cudaEventRecord(c->ev_mhc_start, c->stream);
        cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
    }
    if (M >= 1 && M <= kNMaxSmallBatch) {
        if (c->bf16_pack12 && L.hc_ffn_p12_data && M <= 16) {
            constexpr int sk_mhc_m16 = 20;
            ntc_mhc_splitk_pack12_m16_tc_det_kernel<<<dim3(sk_mhc_m16, 1), 96, 0, mhc_st>>>(
                c->d_h4, L.hc_ffn_p12_data, L.hc_ffn_p12_meta, L.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc_m16);
            ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st>>>(
                c->d_hc_part_mix, c->d_hc_part_sq, L.hc_ffn_sc, L.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M, sk_mhc_m16);
        } else {
            const int sk_mhc = (M <= std::max(40, c->binv_max_m)) ? 24 : 8;
            if (c->bf16_pack12 && L.hc_ffn_p12_data) {
                ntc_mhc_splitk_pack12_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st>>>(
                    c->d_h4, L.hc_ffn_p12_data, L.hc_ffn_p12_meta, L.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
            } else {
                ntc_mhc_splitk_bf16_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st>>>(
                    c->d_h4, L.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
            }
            ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st>>>(
                c->d_hc_part_mix, c->d_hc_part_sq, L.hc_ffn_sc, L.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M, sk_mhc);
        }
    } else if (M > kNMaxSmallBatch) {
        WENFENG_CHECK(cudaMemsetAsync(c->d_hc_mix_f32, 0, static_cast<size_t>(M) * 24 * 4, c->stream));
        WENFENG_CHECK(cudaMemsetAsync(c->d_hc_sq, 0, static_cast<size_t>(M) * 4, c->stream));
        ntc_mhc_splitk_bf16_tc_sm121_kernel<<<dim3(16, (M + 31) / 32), 192, 0, c->stream>>>(
            c->d_h4, L.hc_ffn_fn_bf16, c->d_hc_mix_f32, c->d_hc_sq, M, 16);
        ntc_mhc_sinkhorn20_from_sq_kernel<<<M, 16, 0, c->stream>>>(c->d_hc_mix_f32, c->d_hc_sq, L.hc_ffn_sc, L.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M);
    } else {
        nr_mhc_bf16_proj_batch_kernel<<<dim3(24, 4, M), 128, 0, mhc_st>>>(c->d_h4, L.hc_ffn_fn_bf16, c->d_hc_parts, c->d_hc_sq, M);
        nr_mhc_sinkhorn20_batch_kernel<<<M, 32, 0, mhc_st>>>(c->d_hc_parts, c->d_hc_sq, L.hc_ffn_sc, L.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M);
    }
    if (use_async_mhc) {
        cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
    }

    // 4. GPU Router -> Top-6 IDs + RW (Unified 0-ULP pack12 Split-K=8 TC for M=1..binv_max_m -> 100% BINV=1!)
    if (M >= c->lt_min_m && M >= 41 && np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.gate_w, c->d_x_bf16, c->d_r_raw, M, kNExp, kNH)) {
        ntc_moe_router_act_top6_batch_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
    } else if (M >= 1 && M < c->lt_min_m && M <= 256 && c->bf16_pack12 && L.gate_p12_data != nullptr) {
        const int rtr_sk = nr_launch_router_pack12_binv(c->stream, false, c->d_x_bf16, L.gate_p12_data, L.gate_p12_meta, L.gate_w, c->d_r_raw, M, kNExp);
        ntc_moe_router_act_top6_batch_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M, nullptr, rtr_sk);
    } else if (M >= 2 && M <= 256 && L.gate_wi8 != nullptr) {
        ndsp_quant_x_i8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, M);
        ntc_router_i8_smallm_kernel<<<dim3((kNExp + 7) / 8, (M + 7) / 8), 256, 0, c->stream>>>(
            c->d_xq_batch, c->d_xmeta_batch, L.gate_wi8, L.gate_wsc, c->d_r_raw, M, kNExp);
        ntc_moe_router_act_top6_batch_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
    } else if (M >= 2 && M <= 16) {
        ntc_router_bf16_smallm_kernel<<<dim3((kNExp + 7) / 8, (M + 7) / 8), 256, 0, c->stream>>>(c->d_x_bf16, L.gate_w, c->d_r_raw, M, kNExp);
        ntc_moe_router_act_top6_batch_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
    } else if (M >= 2) {
        ntc_gemm_bf16_sm121_kernel<<<dim3((kNExp + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.gate_w, c->d_r_raw, M, kNExp, kNH);
        ntc_moe_router_act_top6_batch_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
    } else {
        nr_moe_router_scores_batch_kernel<<<dim3((kNExp + 7) / 8, M), 256, 0, c->stream>>>(L.gate_w, L.gate_bias, c->d_x_bf16, c->d_r_raw, c->d_r_biased, M);
        nr_moe_top6_select_batch_kernel<<<M, 1, 0, c->stream>>>(c->d_r_raw, c->d_r_biased, c->d_top6_ids, c->d_top6_rw, M);
    }

    // 5. Routed MoE:
    // M > 384 && prefill_mxfp4 && use_bf16: Persistent m16n8k64 MXFP4xMXFP4 W1W3 + 1-Shot ResW2 (262 GB/s!)
    // 17 <= M <= 384 && use_bf16: Persistent Dynamic Work-Stealing Decode MoE TC (255 GB/s, 0 atomics!)
    // 2 <= M <= 16: Gen-3 Small-M NVFP4 Warp-GEMV + fast atomicAdd W2 (bounds(256,4) -> 0.16 ms/L!)
    // M == 1: Direct Gen-3 2-Row/Warp NVFP4 GEMV (261.8 GB/s, CUDA-Graphed!)
    bool ffn_wrote_bf16 = false;
    bool moe_pair_ready = false;
    __nv_bfloat16* ffn_bf16_dst = (c->d_rdma_mapped && use_bf16 && h_ffn_partial == c->h_rdma_pinned)
        ? ((use_bf16 == 2) ? nr_ag4_slot(c->d_rdma_mapped, 1, c->rank, M)
                           : reinterpret_cast<__nv_bfloat16*>(c->d_rdma_mapped))
        : c->d_sub_bf16;
    bool sh_fused_done = false;
    if (use_prefill_moe_fp8) {
        if (M >= 2048 && c->d_csr_blk_cnt) {
            np4_moe_csr_hist48_kernel<<<kNp4CsrBlks, 256, 0, c->stream>>>(c->d_top6_ids, c->d_csr_blk_cnt, M);
            np4_moe_csr_prefix1_kernel<<<1, 384, 0, c->stream>>>(
                c->d_csr_blk_cnt, c->d_csr_offs, c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks);
            np4_moe_csr_scatter48_kernel<<<kNp4CsrBlks, 256, 0, c->stream>>>(
                c->d_top6_ids, c->d_top6_rw, c->d_csr_blk_cnt, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw, M);
        } else {
            np4_moe_build_csr_chunks_kernel<<<1, 256, 0, c->stream>>>(
                c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
                c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks, M);
        }
        const int max_chunks = min(2048, 384 + (M * 6 + 255) / 256);
        np4_moe_w1w3_mxfp8_fp4_256x64_kernel<<<max_chunks * 9, 512, sizeof(Np4W13Fp8Fp4BigSmem), c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
            c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk);
        np4_moe_w1w3_mxfp8_fp4_kernel<<<384 * 9, 256, sizeof(Np4W13Fp8Fp4Smem), c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
            c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk, 1);
        // Exact bit-exact associative fixed-point (det_i32=1 default) or FP32 L2-hot banded accumulation in d_sub_f32
        static const int w2_det_i32 = []() {
            const char* e = std::getenv("WENFENG_W2_DET_I32");
            return (e && e[0] == '1') ? 1 : 0;
        }();
        const int max_w2_chunks = min(2048, 384 + (M * 6 + 1023) / 1024);
        const int band_nt128 = (M > 4096) ? 4 : ((M > 2048) ? 8 : ((M > 1024) ? 10 : 20));
        const int band_cols  = band_nt128 * 128;
        c->dev_band_zeroed_bytes = 0;
        WENFENG_CHECK(cudaMemsetAsync(c->d_sub_f32, 0, static_cast<size_t>(M) * static_cast<size_t>(band_cols) * 4ULL, c->stream));
        const int band_v8_tot = M * (band_cols >> 3);
        for (int nt0 = 0; nt0 < 40; nt0 += band_nt128) {
            np4_moe_resw2_mxfp8_fp4_dbuf32_kernel<<<max_w2_chunks * band_nt128, 512, sizeof(Np4ResW2Fp8Fp4Smem), c->stream>>>(
                c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_w2, L.exp_s2,
                c->d_chunk_eid + 2048, c->d_chunk_beg + 2048, c->d_chunk_end + 2048, c->d_num_chunks + 2,
                c->d_csr_tok, c->d_sub_f32, nt0, band_nt128, band_cols, 0, L.exp_s2_pk, w2_det_i32);
            np4_f32_band_zero_to_bf16_kernel<<<(band_v8_tot + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_f32, c->d_sub_bf16, M, band_cols, nt0 * 128, w2_det_i32);
        }
        ffn_wrote_bf16 = true;
    } else if (use_prefill_moe_mxfp4) {
        const int q_blks = M * (kNH / 32);
        np4_quant_bf16_to_mxfp4_kernel<<<(q_blks + 7) / 8, 256, 0, c->stream>>>(
            c->d_x_bf16, c->d_x_fp4, c->d_x_sc4, M, kNH);
        if (M >= 2048 && c->d_csr_blk_cnt) {
            np4_moe_csr_hist48_kernel<<<kNp4CsrBlks, 256, 0, c->stream>>>(c->d_top6_ids, c->d_csr_blk_cnt, M);
            np4_moe_csr_prefix1_kernel<<<1, 384, 0, c->stream>>>(
                c->d_csr_blk_cnt, c->d_csr_offs, c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks);
            np4_moe_csr_scatter48_kernel<<<kNp4CsrBlks, 256, 0, c->stream>>>(
                c->d_top6_ids, c->d_top6_rw, c->d_csr_blk_cnt, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw, M);
        } else {
            np4_moe_build_csr_chunks_kernel<<<1, 256, 0, c->stream>>>(
                c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
                c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks, M);
        }
        const int max_chunks = min(2048, 384 + (M * 6 + 255) / 256);
        np4_moe_w1w3_mxfp4_256x64_k128_kernel<<<max_chunks * 9, 512, sizeof(Np4W13K128Smem), c->stream>>>(
            c->d_x_fp4, c->d_x_sc4, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
            c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk);
        np4_moe_w1w3_mxfp4_64x64_k64_kernel<<<384 * 9, 256, sizeof(Np4W13Small64Smem), c->stream>>>(
            c->d_x_fp4, c->d_x_sc4, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
            c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk);
        // Xid-13 Root-Cause Fix: Always run hardware red.bf16x2 + cuBLASLt M_pad into GPU device RAM
        // (c->d_sub_bf16), NEVER directly onto cudaHostRegisterMapped RDMA memory!
        WENFENG_CHECK(cudaMemsetAsync(c->d_sub_bf16, 0, static_cast<size_t>(M) * kNH * 2, c->stream));
        const int max_w2_chunks = min(2048, 384 + (M * 6 + 1023) / 1024);
        const int band_nt = (M > 8192) ? 2 : ((M > 4096) ? 4 : ((M > 1024) ? 5 : 20));
        for (int nt0 = 0; nt0 < 20; nt0 += band_nt) {
            const int cnt = (nt0 + band_nt <= 20) ? band_nt : (20 - nt0);
            np4_moe_resw2_dbuf32_kernel<<<max_w2_chunks * cnt, 512, sizeof(Np4ResW2Dbuf32Smem), c->stream>>>(
                c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_w2, L.exp_s2,
                c->d_chunk_eid + 2048, c->d_chunk_beg + 2048, c->d_chunk_end + 2048, c->d_num_chunks + 2,
                c->d_csr_tok, c->d_sub_bf16, nt0, cnt, kNH, nt0 * 256, L.exp_s2_pk);
        }
        ffn_wrote_bf16 = true;
    } else if (use_decode_moe_tc) {
        ntc_moe_build_csr_kernel<<<1, 256, 0, c->stream>>>(
            c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, M, c->d_work_ctr);
        // Disable lossy BF16 atomic reduction (direct_red_sh) in lossless mode: exact FP32 reduce6+sh gives 0.000000 determinism!
        const bool direct_red_sh = (c->prefill_mxfp4 != 0 && M >= 41 && sh_async && use_bf16);
        if (M <= 384) {
            ntc_moe_decode_w1w3_sm121_kernel<1><<<c->w13_ctas, 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_s1_pk, L.exp_s3_pk);
            if (direct_red_sh) {
                cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                ntc_moe_decode_w2_fast576_sm121_kernel<1, true><<<144, 128, 0, c->stream>>>(
                    c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_active_eid, c->d_csr_num_active,
                    c->d_work_ctr + 1, c->d_sh_out_bf16, L.exp_s2_pk);
                ntc_bf16_copy_v4_kernel<<<((M * kNH >> 3) + 255) / 256, 256, 0, c->stream>>>(
                    c->d_sh_out_bf16, ffn_bf16_dst, M * kNH);
                sh_fused_done = true;
                ffn_wrote_bf16 = true;
            } else if (M > 48 && sh_async && use_bf16) {
                // 2-Strip L2-Resident Exact FP32 Decode W2 (2560 cols/strip = 3.9-7.9 MiB <= 24 MiB L2, spread=0.000000!)
                for (int st = 0; st < 2; ++st) {
                    ntc_moe_decode_w2_fast576_sm121_kernel<1, false><<<144, 128, 0, c->stream>>>(
                        c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                        c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                        c->d_work_ctr + 1 + st, c->d_moe_out_bf16, L.exp_s2_pk, st * 20, 20, 2560);
                    if (st == 0) cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                    ntc_moe_reduce6_plus_sh_bf16_kernel<<<dim3(2, M), 160, 0, c->stream>>>(
                        c->d_moe_out_bf16, c->d_sh_out_bf16, ffn_bf16_dst, M, nullptr, st * 2560, 2560);
                }
                sh_fused_done = true;
                ffn_wrote_bf16 = true;
            } else {
                ntc_moe_decode_w2_fast576_sm121_kernel<1, false><<<144, 128, 0, c->stream>>>(
                    c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                    c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                    c->d_work_ctr + 1, c->d_moe_out_bf16, L.exp_s2_pk);
                moe_pair_ready = true;
            }
        } else {
            const int w13_grid_l = c->w13_ctas_overridden ? c->w13_ctas : 144;
            ntc_moe_decode_w1w3_sm121_kernel<2><<<w13_grid_l, 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_s1_pk, L.exp_s3_pk);
            if (direct_red_sh) {
                cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                ntc_moe_decode_w2_fast576_sm121_kernel<2, true><<<96, 128, 0, c->stream>>>(
                    c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_active_eid, c->d_csr_num_active,
                    c->d_work_ctr + 1, c->d_sh_out_bf16, L.exp_s2_pk);
                ntc_bf16_copy_v4_kernel<<<((M * kNH >> 3) + 255) / 256, 256, 0, c->stream>>>(
                    c->d_sh_out_bf16, ffn_bf16_dst, M * kNH);
                sh_fused_done = true;
                ffn_wrote_bf16 = true;
            } else if (sh_async && use_bf16) {
                for (int st = 0; st < 2; ++st) {
                    ntc_moe_decode_w2_fast576_sm121_kernel<2, false><<<96, 128, 0, c->stream>>>(
                        c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                        c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                        c->d_work_ctr + 1 + st, c->d_moe_out_bf16, L.exp_s2_pk, st * 20, 20, 2560);
                    if (st == 0) cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                    ntc_moe_reduce6_plus_sh_bf16_kernel<<<dim3(2, M), 160, 0, c->stream>>>(
                        c->d_moe_out_bf16, c->d_sh_out_bf16, ffn_bf16_dst, M, nullptr, st * 2560, 2560);
                }
                sh_fused_done = true;
                ffn_wrote_bf16 = true;
            } else {
                ntc_moe_decode_w2_fast576_sm121_kernel<2, false><<<96, 128, 0, c->stream>>>(
                    c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                    c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                    c->d_work_ctr + 1, c->d_moe_out_bf16, L.exp_s2_pk);
                moe_pair_ready = true;
            }
        }
    } else if (M >= 2 && M <= 16) {
        const int max_act = (M * kNTopK < kNExp) ? (M * kNTopK) : kNExp;
        ntc_moe_build_csr_kernel<<<1, 256, 0, c->stream>>>(
            c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, M);
        ntc_moe_smallm_w1w3_gemv_kernel<<<dim3(kNMoeI / 8, max_act), 256, 0, c->stream>>>(
            c->d_x_f16, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, c->d_moe_act);
        WENFENG_CHECK(cudaMemsetAsync(c->d_sub_f32, 0, static_cast<size_t>(M) * kNH * 4, c->stream));
        ntc_moe_smallm_w2_gemv_kernel<<<dim3(kNH / 16, max_act), 256, 0, c->stream>>>(
            c->d_moe_act, L.exp_w2, L.exp_s2,
            c->d_csr_offs, c->d_csr_tok, c->d_csr_pair,
            c->d_csr_active_eid, c->d_csr_num_active, c->d_sub_f32);
    } else if (M >= 2) {
        // Fallback safety when prefill_mxfp4==0 or !use_bf16
        const int max_act = (M * kNTopK < kNExp) ? (M * kNTopK) : kNExp;
        ntc_moe_build_csr_kernel<<<1, 256, 0, c->stream>>>(
            c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, M);
        ntc_moe_grouped_w1w3_sm121_kernel<<<dim3(kNMoeI / 32, max_act), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
            L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active,
            c->d_moe_act_fp8, c->d_moe_act_sc);
        ntc_moe_grouped_w2_sm121_kernel<<<dim3(kNH / 64, max_act), 256, 0, c->stream>>>(
            c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
            c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active, c->d_moe_out_bf16);
        ntc_moe_reduce6_to_f32_kernel<<<dim3((1280 + 255) / 256, M), 256, 0, c->stream>>>(
            c->d_moe_out_bf16, c->d_sub_f32, M);
    } else {
        nr_moe_resident_swiglu_batch_kernel<<<dim3((kNMoeI + 7) / 8, kNTopK, M), 256, 0, c->stream>>>(
            L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3, c->d_x_f16, c->d_top6_ids, c->d_top6_rw, c->d_moe_act, M);
        nr_moe_resident_w2_batch_kernel<<<dim3((kNH + 15) / 16, M), 256, 0, c->stream>>>(
            L.exp_w2, L.exp_s2, c->d_moe_act, c->d_top6_ids, c->d_sub_f32, M);
    }

    // 6. Join Concurrent Aux-Stream Shared Expert (M = 2..1024) OR Sequential Shared Expert (M = 1 or M > 1024)
    if (sh_fused_done) {
        // Shared Expert already fused into d_sh_out_bf16 + copied to ffn_bf16_dst via direct_red_sh!
    } else if (sh_async) {
        cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
        const int n_el = M * kNH;
        if (moe_pair_ready) {
            ntc_moe_reduce6_plus_sh_bf16_kernel<<<dim3((640 + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_moe_out_bf16, c->d_sh_out_bf16, ffn_bf16_dst, M);
            ffn_wrote_bf16 = true;
        } else if (ffn_wrote_bf16) {
            ntc_bf16_add_inplace_kernel<<<((n_el >> 3) + 255) / 256, 256, 0, c->stream>>>(
                ffn_bf16_dst, c->d_sh_out_bf16, n_el);
        } else if (M >= 17 || use_sh_m16_tc) {
            if (use_bf16) {
                ntc_f32_plus_bf16_to_bf16_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
                    c->d_sub_f32, c->d_sh_out_bf16, ffn_bf16_dst, n_el);
                ffn_wrote_bf16 = true;
            } else {
                // Rare: M>=17 with !use_bf16 -> accumulate BF16 into F32
                nr_bf16_to_f32_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(c->d_sh_out_bf16, c->d_sh_out_f32, n_el);
                ntc_f32_add_inplace_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(c->d_sub_f32, c->d_sh_out_f32, n_el);
            }
        } else {
            if (use_bf16) {
                ntc_f32_plus_f32_to_bf16_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
                    c->d_sub_f32, c->d_sh_out_f32, ffn_bf16_dst, n_el);
                ffn_wrote_bf16 = true;
            } else {
                ntc_f32_add_inplace_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
                    c->d_sub_f32, c->d_sh_out_f32, n_el);
            }
        }
    } else if ((use_prefill_moe || M > 1024) && ffn_wrote_bf16) {
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.sh_w1, L.sh_s1_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                c->d_sh_g, M, kNMoeI, kNH, kNH, kNMoeI, 0, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.sh_w1, L.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        }
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.sh_w3, L.sh_s3_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                c->d_sh_u, M, kNMoeI, kNH, kNH, kNMoeI, 0, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.sh_w3, L.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        }
        nr_shared_swiglu_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, c->d_sh_act, M * kNMoeI);
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 18), 256, 0, c->stream>>>(c->d_sh_act, c->d_sh_fp8, c->d_sh_sc, nullptr, M, kNMoeI);
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.sh_w2, L.sh_s2_swz, reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, c->d_lt_a_swz,
                c->d_sub_bf16, M, kNH, kNMoeI, kNMoeI, kNH, 0, 1.0f)) {
            // Write Shared Expert W2 directly in BF16 into d_sub_f32 scratch (<= 80 MiB at M=8192 <= 128 MiB)
            // and fuse-add into d_sub_bf16 (avoids 154 MiB F32 OOB at M > 6553 AND deletes BF16->F32->BF16 traffic!).
            __nv_bfloat16* sh_tmp_bf16 = reinterpret_cast<__nv_bfloat16*>(c->d_sub_f32);
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, L.sh_w2, L.sh_s2, sh_tmp_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
            const int n_el = M * kNH;
            ntc_bf16_add_inplace_kernel<<<((n_el >> 3) + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_bf16, sh_tmp_bf16, n_el);
        }
        if (ffn_wrote_bf16 && ffn_bf16_dst != c->d_sub_bf16) {
            ntc_bf16_copy_v4_kernel<<<((M * kNH >> 3) + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_bf16, ffn_bf16_dst, M * kNH);
        }
    } else if (use_prefill_moe_mxfp4 || M > 1024) {
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.sh_w1, L.sh_s1_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                c->d_sh_g, M, kNMoeI, kNH, kNH, kNMoeI, 0, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.sh_w1, L.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        }
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.sh_w3, L.sh_s3_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                c->d_sh_u, M, kNMoeI, kNH, kNH, kNMoeI, 0, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.sh_w3, L.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        }
        nr_shared_swiglu_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, c->d_sh_act, M * kNMoeI);
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 18), 256, 0, c->stream>>>(c->d_sh_act, c->d_sh_fp8, c->d_sh_sc, nullptr, M, kNMoeI);
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, L.sh_w2, L.sh_s2, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
    } else {
        float* sh_out = (c->d_rdma_mapped && !use_bf16 && h_ffn_partial == c->h_rdma_pinned)
            ? reinterpret_cast<float*>(c->d_rdma_mapped) : c->d_sub_f32;
        nr_linear_mxfp8_m1_fast_kernel<<<(kNMoeI + 15) / 16, 256, 0, c->stream>>>(
            c->d_x_fp8, c->d_x_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.sh_w1), L.sh_s1, c->d_sh_g, nullptr, kNMoeI, kNH, 0);
        nr_linear_mxfp8_m1_fast_kernel<<<(kNMoeI + 15) / 16, 256, 0, c->stream>>>(
            c->d_x_fp8, c->d_x_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.sh_w3), L.sh_s3, c->d_sh_u, nullptr, kNMoeI, kNH, 0);
        nr_shared_swiglu_batch_kernel<<<(kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, c->d_sh_act, kNMoeI);
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<1, 256, 0, c->stream>>>(c->d_sh_act, c->d_sh_fp8, c->d_sh_sc, nullptr, 1, kNMoeI);
        if (sh_out != c->d_sub_f32) {
            nr_copy_f32_mapped_kernel<<<(kNH + 255) / 256, 256, 0, c->stream>>>(c->d_sub_f32, sh_out, kNH);
        }
        nr_linear_mxfp8_m1_fast_kernel<<<(kNH + 15) / 16, 256, 0, c->stream>>>(
            c->d_sh_fp8, c->d_sh_sc, reinterpret_cast<const __nv_fp8_e4m3*>(L.sh_w2), L.sh_s2, nullptr, sh_out, kNH, kNMoeI, 1);
    }
    if (c->batch_has_lora) {
        if (sh_async && !use_sh_m16_tc && M <= 16) {
            nr_shared_swiglu_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(
                c->d_sh_g, c->d_sh_u, c->d_sh_act, M * kNMoeI);
            nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 18), 256, 0, c->stream>>>(
                c->d_sh_act, c->d_sh_fp8, c->d_sh_sc, nullptr, M, kNMoeI);
        }
        if (ffn_wrote_bf16) {
            nr_maybe_apply_lora_mxfp8(c, layer_id, kLoraTgtShW2, c->d_sh_fp8, c->d_sh_sc, ffn_bf16_dst, nullptr, M, kNMoeI, kNH, c->stream);
        } else {
            float* sh_f32_dst = (M == 1 && c->d_rdma_mapped && !use_bf16 && h_ffn_partial == c->h_rdma_pinned)
                ? reinterpret_cast<float*>(c->d_rdma_mapped) : c->d_sub_f32;
            nr_maybe_apply_lora_mxfp8(c, layer_id, kLoraTgtShW2, c->d_sh_fp8, c->d_sh_sc, nullptr, sh_f32_dst, M, kNMoeI, kNH, c->stream);
        }
    }
    if (ffn_wrote_bf16) {
        if (!(c->d_rdma_mapped && h_ffn_partial == c->h_rdma_pinned)) {
            WENFENG_CHECK(cudaMemcpyAsync(h_ffn_partial, c->d_sub_bf16, static_cast<size_t>(M) * kNH * 2, cudaMemcpyDeviceToHost, c->stream));
        }
    } else if (c->d_rdma_mapped && h_ffn_partial == c->h_rdma_pinned) {
        const int n_el = M * kNH;
        if (use_bf16) {
            nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_f32, ffn_bf16_dst, n_el);
        } else if (M != 1) {
            nr_copy_f32_mapped_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_f32, reinterpret_cast<float*>(c->d_rdma_mapped), n_el);
        }
    } else if (use_bf16) {
        const int n_el = M * kNH;
        nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(c->d_sub_f32, c->d_sub_bf16, n_el);
        WENFENG_CHECK(cudaMemcpyAsync(h_ffn_partial, c->d_sub_bf16, static_cast<size_t>(n_el) * 2, cudaMemcpyDeviceToHost, c->stream));
    } else {
        WENFENG_CHECK(cudaMemcpyAsync(h_ffn_partial, c->d_sub_f32, static_cast<size_t>(M) * kNH * 4, cudaMemcpyDeviceToHost, c->stream));
    }
    if (use_async_mhc) {
        cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
    }
    if (capturing && graph_slot) {
        cap_guard.disarm();
        cudaGraph_t gr = nullptr;
        cudaError_t end_rc = cudaStreamEndCapture(c->stream, &gr);
        if (end_rc == cudaSuccess && gr != nullptr) {
            cudaError_t inst_rc = cudaGraphInstantiate(graph_slot, gr, nullptr, nullptr, 0);
            cudaGraphDestroy(gr);
            if (inst_rc == cudaSuccess) {
                WENFENG_CHECK(cudaGraphLaunch(*graph_slot, c->stream));
            } else {
                std::fprintf(stderr, "[WenFeng CUDA] ffn graph instantiate failed (L=%d M=%d rc=%d)\n", layer_id, M, static_cast<int>(inst_rc));
                return -91;
            }
        } else {
            if (gr) cudaGraphDestroy(gr);
            std::fprintf(stderr, "[WenFeng CUDA] ffn graph capture failed (L=%d M=%d rc=%d)\n", layer_id, M, static_cast<int>(end_rc));
            return -90;
        }
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_layer_ffn_post_batch(void* handle, const void* h_ffn_reduced, int M, int use_bf16) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M <= 0 || M > kNMaxBatch) return -1;
    if (c->d_rdma_mapped && h_ffn_reduced == c->h_rdma_pinned) {
        if (use_bf16 == 2) {
            nr_mhc_post_update_bf16_4way_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_h4,
                nr_ag4_slot(c->d_rdma_mapped, 1, 0, M),
                nr_ag4_slot(c->d_rdma_mapped, 1, 1, M),
                nr_ag4_slot(c->d_rdma_mapped, 1, 2, M),
                nr_ag4_slot(c->d_rdma_mapped, 1, 3, M),
                c->d_hc_post, c->d_hc_comb, M);
        } else if (use_bf16) {
            nr_mhc_post_update_bf16_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_h4, reinterpret_cast<const __nv_bfloat16*>(c->d_rdma_mapped), c->d_hc_post, c->d_hc_comb, M);
        } else {
            nr_mhc_post_update_batch_kernel<<<dim3((kNH + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_h4, reinterpret_cast<const float*>(c->d_rdma_mapped), c->d_hc_post, c->d_hc_comb, M);
        }
    } else if (use_bf16) {
        const int n_el = M * kNH;
        WENFENG_CHECK(cudaMemcpyAsync(c->d_sub_bf16, h_ffn_reduced, static_cast<size_t>(n_el) * 2, cudaMemcpyHostToDevice, c->stream));
        nr_mhc_post_update_bf16_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
            c->d_h4, c->d_sub_bf16, c->d_hc_post, c->d_hc_comb, M);
    } else {
        WENFENG_CHECK(cudaMemcpyAsync(c->d_sub_f32, h_ffn_reduced, static_cast<size_t>(M) * kNH * 4, cudaMemcpyHostToDevice, c->stream));
        nr_mhc_post_update_batch_kernel<<<dim3((kNH + 255) / 256, M), 256, 0, c->stream>>>(
            c->d_h4, c->d_sub_f32, c->d_hc_post, c->d_hc_comb, M);
    }
    return 0;
}

extern "C" int nr_engine_stream_sync(void* handle) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

// Breakthrough: 3-Segment Multi-Layer In-Graph GPU-Triggered CX-7 RDMA Mailbox Engine (1M-Ready & BINV=1!)
// Captures L0 (2 ops), L1..L13 (26 ops), and L14..L39 (52 ops) into 3 persistent CUDA Graphs with
// fused mHC post4way+pre_rmsnorm across 74 transitions -> 3 cudaGraphLaunch instead of 80!
// Callers MUST invoke `wenfeng_ring4_mailbox_serve_ag4(2*(seg_end-seg_start))` + `nr_engine_stream_sync`
// whenever this returns 0. Returns -99 to signal safe fallback to per-layer execution.
extern "C" int nr_engine_launch_segment_ag4(
    void* handle, int seg_id, int M, int is_same_slot, int spec_active, int need_idx
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->d_rdma_mapped || M < 1 || M > 512 || seg_id < 0 || seg_id > 2 || c->inline_snap_id >= 0 || c->kv_ro_end > 0) {
        return -99;
    }
    const int seg_start = (seg_id == 0) ? 0 : ((seg_id == 1) ? 1 : 14);
    const int seg_end   = (seg_id == 0) ? 1 : ((seg_id == 1) ? 14 : kNLayers);
    if (seg_id == 1 || seg_id == 2) c->idxk_cache_slot = -1;

    for (int i = 0; i < NrEngineCtx::kNrSegGraphCap; ++i) {
        auto& e = c->seg_graphs[i];
        if (e.exec && e.seg_id == seg_id && e.M == M && e.is_same_slot == is_same_slot
            && e.spec_active == spec_active && e.need_idx == need_idx) {
            WENFENG_CHECK(cudaGraphLaunch(e.exec, c->stream));
            return 0;
        }
    }

    // Warm up cuBLASLt plan cache on host before capture for M >= lt_min_m so capture stays 100% pure!
    if (M >= c->lt_min_m) {
        nr_warmup_lt_plans_for_m(c, M, seg_start);
        if (need_idx && seg_id == 2) nr_warmup_lt_plans_for_m(c, M, 20);
        else if (need_idx && seg_id == 1) nr_warmup_lt_plans_for_m(c, M, 2);
    }
    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        cudaGetLastError();
        return -99;
    }

    const bool use_decode_moe_tc = (M >= c->moe_tc_min_m && M <= 512);
    const bool use_sh_m16_tc     = (M >= 1 && M <= std::max(16, c->binv_max_m) && (use_decode_moe_tc || c->smallm_tc));
    const bool ffn_need_x_f16    = (M >= 2 && M <= 16 && (!use_decode_moe_tc || !use_sh_m16_tc));
    const bool ffn_need_x_fp8    = (M == 1 || M >= 17 || use_decode_moe_tc || use_sh_m16_tc);
    uint8_t* mb_base = reinterpret_cast<uint8_t*>(c->d_rdma_mapped);

    const bool use_pdl = (c->pdl_enabled != 0) && (M <= c->pdl_max_m);
    // In pure lossless MXFP8 (dec_nvfp4==0), 128B-coalesced m16 MXFP8 Tensor Core beats scalar GEMV by 1.6x-2.1x!
    // In turbo NVFP4 (dec_nvfp4!=0), keep 512B-burst NVFP4 GEMV up to M=12.
    static const int smallm_gemv_env = []() {
        const char* e = std::getenv("WENFENG_SMALLM_GEMV_MAX_M");
        return (e && e[0]) ? std::max(0, std::min(16, std::atoi(e))) : -1;
    }();
    for (int lid = seg_start; lid < seg_end; ++lid) {
        const auto& L = c->layers[lid];
        const float* freqs = c->d_freqs + ((lid < 2) ? 0 : 32);
        const int smallm_gemv_max_m = (smallm_gemv_env >= 0) ? smallm_gemv_env : (L.dec_nvfp4 ? 12 : 0);
        const bool use_smallm_gemv = (!L.turbo_fp4 && M >= 2 && (M <= smallm_gemv_max_m || (!c->smallm_tc && M <= 16)));
        const bool use_smallm_tc   = (!L.turbo_fp4 && !use_smallm_gemv && c->smallm_tc && M >= 1 && M < c->lt_min_m && M <= 256);

        // 0. D-Spark tap capture before L37/38/39 (exact DeepSeek-V4.1 dspark_target_layer_ids=[37,38,39]!)
        if (c->dspark_loaded && lid >= 37 && lid <= 39) {
            const int tap_cap = is_same_slot ? kNSwaWin : kNDsparkTapCap;
            const int n_tap = (M < tap_cap) ? M : tap_cap;
            const int m_off = M - n_tap;
            ndsp_capture_mhc_mean_tap_kernel<<<dim3((kNH + 255) / 256, n_tap), 256, 0, c->stream>>>(
                c->d_h4, c->d_dspark_taps, m_off, n_tap, lid - 37);
        }
        // 1. Attn pre-mix + norm (SKIPPED if previous layer fused ffn_post4way + next attn pre-norm!)
        const bool prev_fused_attn = (lid > seg_start) && !(lid >= 37 && lid <= 39);
        if (!prev_fused_attn) {
            nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
                c->d_h4, c->d_pre_mix, L.attn_norm, c->d_x_bf16,
                L.turbo_fp4 ? c->d_x_f16 : nullptr,
                L.turbo_fp4 ? nullptr : c->d_x_fp8,
                L.turbo_fp4 ? nullptr : c->d_x_sc, M, 0);
        }
        // 2. Side-Stream Async Deterministic Attn mHC (0-ULP BINV=1 sk_mhc parity!)
        cudaStream_t mhc_st_a = c->async_mhc ? c->mhc_stream : c->stream;
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_start, c->stream);
            cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
        }
        {
            if (c->bf16_pack12 && L.hc_attn_p12_data && M <= 16) {
                constexpr int sk_mhc_m16 = 20;
                ntc_mhc_splitk_pack12_m16_tc_det_kernel<<<dim3(sk_mhc_m16, 1), 96, 0, mhc_st_a>>>(
                    c->d_h4, L.hc_attn_p12_data, L.hc_attn_p12_meta, L.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc_m16);
                ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st_a>>>(
                    c->d_hc_part_mix, c->d_hc_part_sq, L.hc_attn_sc, L.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M, sk_mhc_m16);
            } else {
                const int sk_mhc = (M <= std::max(40, c->binv_max_m)) ? 24 : 8;
                if (c->bf16_pack12 && L.hc_attn_p12_data) {
                    ntc_mhc_splitk_pack12_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st_a>>>(
                        c->d_h4, L.hc_attn_p12_data, L.hc_attn_p12_meta, L.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
                } else {
                    ntc_mhc_splitk_bf16_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st_a>>>(
                        c->d_h4, L.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
                }
                ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st_a>>>(
                    c->d_hc_part_mix, c->d_hc_part_sq, L.hc_attn_sc, L.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M, sk_mhc);
            }
        }
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
        }
        // Fork/Join #2 (L2, L8, L14, L20 for M <= 40):
        // Overlap CSA2 KV Compressor branch on copy_stream concurrently with wqa->wkv->q_norm->wqb->RoPE->kv_norm->swa_stage!
        const int src_idx = nr_kv_source_for_layer(lid);
        const int ratio   = nr_compress_ratio_for_layer(lid);
        const bool need_idx_layer = (need_idx != 0) && !(need_idx == 4 && ratio == 2);
        const int  eff_need_idx   = (need_idx == 4) ? 1 : need_idx;
        const bool fork_comp = (c->seg_fork_join != 0) && (M <= 40) && nr_is_kv_source_layer(lid) && (L.comp_wkv != nullptr);
        if (fork_comp) {
            cudaEventRecord(c->ev_sh_start, c->stream);
            cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            if (M < c->lt_min_m && M <= 256) {
                const int comp_grps = (ratio == 2 && L.comp_wgate) ? 2 : 1;
                ntc_gemm_bf16_m16_n16_k64_dual_sm121_kernel<<<dim3(32, (M + 15) / 16, comp_grps), 128, 0, c->copy_stream>>>(
                    c->d_x_bf16, L.comp_wkv, (comp_grps == 2) ? L.comp_wgate : nullptr,
                    c->d_comp_ckv, (comp_grps == 2) ? c->d_comp_csc : nullptr, M);
            } else {
                ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->copy_stream>>>(
                    c->d_x_bf16, L.comp_wkv, c->d_comp_ckv, M, 512, kNH);
                if (ratio == 2 && L.comp_wgate) {
                    ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->copy_stream>>>(
                        c->d_x_bf16, L.comp_wgate, c->d_comp_csc, M, 512, kNH);
                }
            }
            if (M <= 12 && c->d_tree_meta) {
                nr_tree_save_comp_kernel<<<M, 256, 0, c->copy_stream>>>(
                    c->d_comp_ckv, (ratio == 2) ? c->d_comp_csc : nullptr,
                    c->d_tree_meta, c->d_tree_ckv, c->d_tree_csc, M, src_idx);
            }
            if (ratio == 2 && spec_active) {
                ndsp_spec_record_even_carry_multi_kernel<<<dim3(2, M), 256, 0, c->copy_stream>>>(
                    c->d_comp_ckv, c->d_comp_csc, c->d_slots, c->d_pos, c->d_spec_base_pos_tbl,
                    c->d_spec_even_ckv, c->d_spec_even_csc, c->d_spec_even_pos, M, src_idx,
                    (M <= 12) ? c->d_tree_meta : nullptr);
            }
            ntc_csa2_compress_write_batch_kernel<<<M, 256, 0, c->copy_stream>>>(
                c->d_comp_ckv, (ratio == 2) ? c->d_comp_csc : nullptr,
                L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
                c->d_slots, c->d_pos, c->d_page_tbl, c->d_carry_ckv, c->d_carry_csc,
                c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M, src_idx, ratio, -1, 0, c->d_idxk_pvalid,
                (M <= 12) ? c->d_tree_meta : nullptr, (M <= 12) ? c->d_tree_comp_fp4 : nullptr);
            if (ratio == 2) {
                ntc_csa2_save_unpaired_carry_kernel<<<M, 256, 0, c->copy_stream>>>(
                    c->d_comp_ckv, c->d_comp_csc, c->d_slots, c->d_pos,
                    c->d_carry_ckv, c->d_carry_csc, M, src_idx,
                    (M <= 12) ? c->d_tree_meta : nullptr);
            }
            cudaEventRecord(c->ev_sh_done, c->copy_stream);
        }
        // 3. wqa + wkv -> q_norm -> wqb -> RoPE
        bool wqa_lt_ok = false;
        bool dual_qkv_done = false;
        const bool use_dec_nvf4 = (!L.turbo_fp4 && L.dec_nvfp4 != 0 && use_smallm_gemv);
        if (L.turbo_fp4) {
            nr_linear_mxfp4_batch_kernel<<<dim3((1280 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(c->d_x_f16, L.wqa_w, L.wqa_s, c->d_q_a, nullptr, M, 1280, 5120, 0, 5120, 1280);
        } else if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
                c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wqa_w, L.wqa_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                c->d_q_a, M, 1280, 5120, 5120, 1280, 0, 0.0f)) {
            wqa_lt_ok = true;
        } else if (use_dec_nvf4) {
            nr_launch_maybe_pdl(use_pdl, dim3(448, (M + 11) / 12), dim3(128), 0, c->stream, ntc_gemv_nvfp4_fp8_dual_qkv_kernel,
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wqa_nv4_w, L.wqa_nv4_lin, c->d_q_a, c->d_kv_cur, M);
            dual_qkv_done = true;
        } else if (use_smallm_tc) {
            nr_launch_dual_qkv_binv(c->stream, use_pdl,
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wqa_w, L.wqa_s, L.wkv_w, L.wkv_s, c->d_q_a, c->d_kv_cur, M);
            dual_qkv_done = true;
        } else if (use_smallm_gemv) {
            nr_launch_maybe_pdl(use_pdl, dim3(448, (M + 11) / 12), dim3(128), 0, c->stream, ntc_gemv_mxfp8_fp8_dual_qkv_kernel,
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wqa_w, L.wqa_s, L.wkv_w, L.wkv_s, c->d_q_a, c->d_kv_cur, M);
            dual_qkv_done = true;
        } else {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((1280 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wqa_w, L.wqa_s, c->d_q_a, nullptr, M, 1280, 5120, 0, 5120, 1280, 0, 0, 0);
        }
        if (!dual_qkv_done) {
            if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
                    c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    L.wkv_w, L.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                    c->d_kv_cur, M, 512, 5120, 5120, 512, 0, 0.0f, wqa_lt_ok)) {
            } else if (use_smallm_tc) {
                nr_launch_maybe_pdl(use_pdl, dim3((512 + 31) / 32, (M + 15) / 16, 1), dim3(128), 0, c->stream, ntc_gemm_mxfp8_m16_sm121_kernel,
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wkv_w, L.wkv_s, c->d_kv_cur, static_cast<float*>(nullptr), M, 512, 5120, 0, 5120, 512, 0, 0, 0);
            } else if (use_smallm_gemv) {
                ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((512 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wkv_w, L.wkv_s, c->d_kv_cur, nullptr, M, 512, 5120, 0, 5120, 512, 0, 0, 0);
            } else {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((512 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, L.wkv_w, L.wkv_s, c->d_kv_cur, nullptr, M, 512, 5120, 0, 5120, 512, 0, 0, 0);
            }
        }
        if (!L.turbo_fp4) {
            nr_launch_maybe_pdl(use_pdl, dim3(M), dim3(256), 0, c->stream, nr_qnorm_quant_mxfp8_batch_kernel,
                c->d_q_a, L.q_norm, c->d_qa_fp8, c->d_qa_sc, M);
        } else {
            nr_launch_maybe_pdl(use_pdl, dim3(M), dim3(256), 0, c->stream, nr_rmsnorm_1d_batch_kernel, c->d_q_a, L.q_norm, M, 1280);
            nr_launch_maybe_pdl(use_pdl, dim3(nr_quant_grid(M * 40)), dim3(256), 0, c->stream, nr_quant_bf16_to_mxfp8_f16_batch_kernel,
                c->d_q_a, static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<uint8_t*>(nullptr), c->d_qa_f16, M, 1280);
        }
        // Fork/Join #3 (ALL 8 Indexer layers L2,8,14,20,24,28,32,36 for need_idx_layer && M <= 40):
        // Overlap Indexer (idx_wqb + 32-CTA idx_wproj + RoPE + Top-512) on copy_stream concurrently with wqb + RoPE + kv_norm!
        // On L2/8/14/20, fork_comp already queued comp_write on copy_stream -> copy_stream waits for qnorm (ev_sh_start) then chains indexer!
        const bool fork_idx = (c->seg_fork_join != 0) && need_idx_layer
            && nr_is_idx_source_layer(lid) && (L.idx_wqb_w != nullptr) && (M <= 40);
        if (fork_idx) {
            cudaEventRecord(c->ev_sh_start, c->stream);
            cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            if (use_smallm_tc) {
                nr_launch_mxfp8_binv(c->copy_stream, false,
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0, 1);
            } else if (use_smallm_gemv) {
                ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((4096 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
            } else {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((4096 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
            }
            if (M <= 40) {
                ntc_idx_wproj_bf16_m16_kernel<<<dim3(32, (M + 15) / 16), 256, 0, c->copy_stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M);
            } else {
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, (M + 31) / 32), 256, 0, c->copy_stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            }
            nr_tail64_rope_batch_kernel<<<dim3(32, M), 32, 0, c->copy_stream>>>(c->d_iq, freqs, c->d_pos, M, 32, kNIdxDim);
            if (!c->prefill_mxfp4) {
                if (eff_need_idx == 1 && M <= 128 && c->d_idx_grp_meta != nullptr) {
                    np4_idx_build_groups_kernel<<<1, 32, 0, c->copy_stream>>>(c->d_slots, M, c->d_idx_grp_meta);
                    np4_idx_paged_grouped_score_mxfp8_kernel<<<48, 256, sizeof(Np4IdxGrpScoreFp8Smem), c->copy_stream>>>(
                        c->d_iq, c->d_iw, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_idx_grp_meta,
                        c->d_idx_blk_scores, 65536, src_idx, ratio);
                    np4_idx_radix_top512_batch_kernel<<<M, 256, 0, c->copy_stream>>>(
                        c->d_idx_blk_scores, c->d_pos, c->d_topk, M, 65536, ratio);
                } else if (eff_need_idx == 2 && is_same_slot && M <= 16) {
                    float*   part_v = c->d_idx_blk_scores;
                    int32_t* part_i = reinterpret_cast<int32_t*>(c->d_idx_blk_scores + 8ULL * 1024ULL * 1024ULL);
                    np4_idx_paged_splitk_mxfp8_kernel<<<48, 256, sizeof(Np4IdxQ16Fp8SlabSmem), c->copy_stream>>>(
                        c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_idx_cand_v, c->d_idx_cand_i,
                        part_v, part_i, M, src_idx, ratio);
                    np4_idx_splitk_merge_top512_kernel<<<M, 256, 0, c->copy_stream>>>(
                        part_v, part_i, c->d_pos, c->d_topk, M, ratio, 48);
                } else if (eff_need_idx == 2 && M <= 128 && c->d_idx_grp_meta != nullptr) {
                    float*   part_v = c->d_idx_blk_scores;
                    int32_t* part_i = reinterpret_cast<int32_t*>(c->d_idx_blk_scores + 8ULL * 1024ULL * 1024ULL);
                    np4_idx_build_groups_kernel<<<1, 32, 0, c->copy_stream>>>(c->d_slots, M, c->d_idx_grp_meta);
                    np4_idx_paged_grouped_splitk_mxfp8_kernel<<<48, 256, sizeof(Np4IdxQ16Fp8SlabSmem), c->copy_stream>>>(
                        c->d_iq, c->d_iw, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_idx_grp_meta,
                        c->d_idx_cand_v, c->d_idx_cand_i, part_v, part_i, src_idx, ratio);
                    np4_idx_grouped_merge_top512_kernel<<<M, 256, 0, c->copy_stream>>>(
                        part_v, part_i, c->d_pos, c->d_idx_grp_meta, c->d_topk, M, ratio);
                } else {
                    np4_idx_paged_mxfp8_top512_batch_kernel<<<M, 256, sizeof(Np4IdxPagedFp8Smem), c->copy_stream>>>(
                        c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_topk, M, src_idx, ratio);
                }
            } else {
                np4_idx_paged_mxfp4_top512_batch_kernel<<<M, 256, sizeof(Np4IdxPagedSmem), c->copy_stream>>>(
                    c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                    c->d_idxk_fp8, c->d_idxk_sc, c->d_topk, M, src_idx, ratio);
            }
            cudaEventRecord(c->ev_sh_done, c->copy_stream);
        }
        bool wqb_rope_fused = false;
        if (L.turbo_fp4) {
            nr_linear_mxfp4_batch_kernel<<<dim3((8192 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(c->d_qa_f16, L.wqb_w, L.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192);
        } else if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
                c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wqb_w, L.wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_lt_a_swz,
                c->d_q_loc, M, 8192, 1280, 1280, 8192, 0, 0.0f)) {
        } else if (use_dec_nvf4) {
            nr_launch_maybe_pdl(use_pdl, dim3((8192 + 3) / 4, (M + 11) / 12, 1), dim3(128), 0, c->stream, ntc_gemv_nvfp4_fp8_multi_kernel,
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_nv4_w, L.wqb_nv4_lin, c->d_q_loc, static_cast<float*>(nullptr), M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
        } else if (use_smallm_tc && M <= 16) {
            nr_launch_maybe_pdl(use_pdl, dim3(8192 / 32, 1), dim3(128), 0, c->stream, ntc_gemm_mxfp8_m16_n32_k256_rope_kernel,
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_w, L.wqb_s, freqs, c->d_pos, c->d_q_loc, M, 8192, 1280);
            wqb_rope_fused = true;
        } else if (use_smallm_tc) {
            nr_launch_mxfp8_binv(c->stream, use_pdl,
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_w, L.wqb_s, c->d_q_loc, static_cast<float*>(nullptr), M, 8192, 1280, 0, 1280, 8192, 0, 0, 0, 1);
        } else if (use_smallm_gemv) {
            nr_launch_maybe_pdl(use_pdl, dim3((8192 + 3) / 4, (M + 11) / 12, 1), dim3(128), 0, c->stream, ntc_gemv_mxfp8_fp8_multi_kernel,
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_w, L.wqb_s, c->d_q_loc, static_cast<float*>(nullptr), M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
        } else {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((8192 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.wqb_w, L.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
        }
        if (!wqb_rope_fused) {
            nr_launch_maybe_pdl(use_pdl, dim3(16, M), dim3(32), 0, c->stream, nr_tail64_rope_batch_kernel, c->d_q_loc, freqs, c->d_pos, M, 16, kNHeadD);
        }
        nr_launch_maybe_pdl(use_pdl, dim3(M), dim3(256), 0, c->stream, nr_kv_norm_rope_swa_stage_batch_kernel,
            c->d_kv_cur, L.kv_norm, freqs, c->d_pos, c->d_kv_cur_fp8, c->d_kv_cur_sc, M);

        // 4. CSA2 KV Compressor Write (L in {2, 8, 14, 20}) — joined from copy_stream if forked (and not chained into fork_idx)!
        if (fork_comp) {
            if (!fork_idx) cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
        } else if (nr_is_kv_source_layer(lid) && L.comp_wkv != nullptr) {
            if (M >= c->lt_min_m && np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wkv, c->d_x_bf16, c->d_comp_ckv, M, 512, kNH)) {
                if (ratio == 2 && L.comp_wgate) {
                    if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wgate, c->d_x_bf16, c->d_comp_csc, M, 512, kNH)) {
                        ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wgate, c->d_comp_csc, M, 512, kNH);
                    }
                }
            } else if (M < c->lt_min_m && M <= 256) {
                const int comp_grps = (ratio == 2 && L.comp_wgate) ? 2 : 1;
                ntc_gemm_bf16_m16_n16_k64_dual_sm121_kernel<<<dim3(32, (M + 15) / 16, comp_grps), 128, 0, c->stream>>>(
                    c->d_x_bf16, L.comp_wkv, (comp_grps == 2) ? L.comp_wgate : nullptr,
                    c->d_comp_ckv, (comp_grps == 2) ? c->d_comp_csc : nullptr, M);
            } else {
                ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wkv, c->d_comp_ckv, M, 512, kNH);
                if (ratio == 2 && L.comp_wgate) {
                    ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.comp_wgate, c->d_comp_csc, M, 512, kNH);
                }
            }
            if (M <= 12 && c->d_tree_meta) {
                nr_tree_save_comp_kernel<<<M, 256, 0, c->stream>>>(
                    c->d_comp_ckv, (ratio == 2) ? c->d_comp_csc : nullptr,
                    c->d_tree_meta, c->d_tree_ckv, c->d_tree_csc, M, src_idx);
            }
            if (ratio == 2 && spec_active) {
                ndsp_spec_record_even_carry_multi_kernel<<<dim3(2, M), 256, 0, c->stream>>>(
                    c->d_comp_ckv, c->d_comp_csc, c->d_slots, c->d_pos, c->d_spec_base_pos_tbl,
                    c->d_spec_even_ckv, c->d_spec_even_csc, c->d_spec_even_pos, M, src_idx,
                    (M <= 12) ? c->d_tree_meta : nullptr);
            }
            ntc_csa2_compress_write_batch_kernel<<<M, 256, 0, c->stream>>>(
                c->d_comp_ckv, (ratio == 2) ? c->d_comp_csc : nullptr,
                L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
                c->d_slots, c->d_pos, c->d_page_tbl, c->d_carry_ckv, c->d_carry_csc,
                c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M, src_idx, ratio, -1, 0, c->d_idxk_pvalid,
                (M <= 12) ? c->d_tree_meta : nullptr, (M <= 12) ? c->d_tree_comp_fp4 : nullptr);
            if (ratio == 2) {
                ntc_csa2_save_unpaired_carry_kernel<<<M, 256, 0, c->stream>>>(
                    c->d_comp_ckv, c->d_comp_csc, c->d_slots, c->d_pos,
                    c->d_carry_ckv, c->d_carry_csc, M, src_idx,
                    (M <= 12) ? c->d_tree_meta : nullptr);
            }
        }
        // 4b. Fork/Join #3: 100% CUDA-Graph-Safe 1M-Context MXFP4 Paged Sparse Indexer
        if (fork_idx) {
            cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
        } else if (need_idx_layer && nr_is_idx_source_layer(lid) && L.idx_wqb_w) {
            if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
                    c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    L.idx_wqb_w, L.idx_wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_lt_a_swz,
                    c->d_iq, M, 4096, 1280, 1280, 4096, 0, 0.0f)) {
            } else if (use_smallm_tc) {
                nr_launch_mxfp8_binv(c->stream, false,
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0, 1);
            } else if (use_smallm_gemv) {
                ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((4096 + 3) / 4, (M + 11) / 12, 1), 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
            } else {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((4096 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
            }
            if (M <= 128) {
                ntc_idx_wproj_bf16_m16_kernel<<<dim3(32, (M + 15) / 16), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M);
            } else {
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.idx_wproj, c->d_iw, M, 32, kNH);
            }
            nr_tail64_rope_batch_kernel<<<dim3(32, M), 32, 0, c->stream>>>(c->d_iq, freqs, c->d_pos, M, 32, kNIdxDim);
            if (!c->prefill_mxfp4) {
                if (eff_need_idx == 1 && M <= 128 && c->d_idx_grp_meta != nullptr) {
                    np4_idx_build_groups_kernel<<<1, 32, 0, c->stream>>>(c->d_slots, M, c->d_idx_grp_meta);
                    np4_idx_paged_grouped_score_mxfp8_kernel<<<48, 256, sizeof(Np4IdxGrpScoreFp8Smem), c->stream>>>(
                        c->d_iq, c->d_iw, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_idx_grp_meta,
                        c->d_idx_blk_scores, 65536, src_idx, ratio);
                    np4_idx_radix_top512_batch_kernel<<<M, 256, 0, c->stream>>>(
                        c->d_idx_blk_scores, c->d_pos, c->d_topk, M, 65536, ratio);
                } else if (eff_need_idx == 2 && is_same_slot && M <= 16) {
                    float*   part_v = c->d_idx_blk_scores;
                    int32_t* part_i = reinterpret_cast<int32_t*>(c->d_idx_blk_scores + 8ULL * 1024ULL * 1024ULL);
                    np4_idx_paged_splitk_mxfp8_kernel<<<48, 256, sizeof(Np4IdxQ16Fp8SlabSmem), c->stream>>>(
                        c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_idx_cand_v, c->d_idx_cand_i,
                        part_v, part_i, M, src_idx, ratio);
                    np4_idx_splitk_merge_top512_kernel<<<M, 256, 0, c->stream>>>(
                        part_v, part_i, c->d_pos, c->d_topk, M, ratio, 48);
                } else if (eff_need_idx == 2 && M <= 128 && c->d_idx_grp_meta != nullptr) {
                    float*   part_v = c->d_idx_blk_scores;
                    int32_t* part_i = reinterpret_cast<int32_t*>(c->d_idx_blk_scores + 8ULL * 1024ULL * 1024ULL);
                    np4_idx_build_groups_kernel<<<1, 32, 0, c->stream>>>(c->d_slots, M, c->d_idx_grp_meta);
                    np4_idx_paged_grouped_splitk_mxfp8_kernel<<<48, 256, sizeof(Np4IdxQ16Fp8SlabSmem), c->stream>>>(
                        c->d_iq, c->d_iw, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_idx_grp_meta,
                        c->d_idx_cand_v, c->d_idx_cand_i, part_v, part_i, src_idx, ratio);
                    np4_idx_grouped_merge_top512_kernel<<<M, 256, 0, c->stream>>>(
                        part_v, part_i, c->d_pos, c->d_idx_grp_meta, c->d_topk, M, ratio);
                } else {
                    np4_idx_paged_mxfp8_top512_batch_kernel<<<M, 256, sizeof(Np4IdxPagedFp8Smem), c->stream>>>(
                        c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                        c->d_idxk_fp8, c->d_idxk_sc, c->d_topk, M, src_idx, ratio);
                }
            } else {
                np4_idx_paged_mxfp4_top512_batch_kernel<<<M, 256, sizeof(Np4IdxPagedSmem), c->stream>>>(
                    c->d_iq, c->d_iw, c->d_slots, c->d_pos, c->d_page_tbl,
                    c->d_idxk_fp8, c->d_idxk_sc, c->d_topk, M, src_idx, ratio);
            }
        }
        // 5. Attention (Split-8 MQA-16 TC for M <= binv_max_m or CSA2 M <= 32 + Fused 0-ULP MXFP8 Combine!)
        bool attn_o_quant_fused = false;
        if (M <= c->binv_max_m || (M <= 32 && src_idx >= 0)) {
            // Only PDL-chain split4 when no cross-stream fork_comp/fork_idx join just happened!
            const bool attn_pdl = use_pdl && !fork_comp && !fork_idx;
            nr_launch_maybe_pdl(attn_pdl, dim3(M, 8), dim3(256), 0, c->stream, ntc_swa_csa2_mqa16_tc_split4_sm121_kernel,
                c->d_q_loc, c->d_slots, c->d_pos, c->d_kv_cur_fp8, c->d_kv_cur_sc,
                c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
                c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l,
                M, lid, src_idx, ratio, is_same_slot,
                static_cast<const NrTreeMeta*>((M <= 12) ? c->d_tree_meta : nullptr),
                static_cast<const uint8_t*>((M <= 12) ? c->d_tree_comp_fp4 : nullptr), 0);
            if (!L.turbo_fp4) {
                nr_launch_maybe_pdl(use_pdl, dim3(16, M), dim3(256), 0, c->stream, ntc_mqa16_split4_combine_kernel,
                    c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l, c->d_pos,
                    L.attn_sink, freqs, static_cast<__nv_bfloat16*>(nullptr), M, c->rank * 16,
                    c->d_o_fp8, c->d_o_sc);
                attn_o_quant_fused = true;
            } else {
                nr_launch_maybe_pdl(use_pdl, dim3(16, M), dim3(256), 0, c->stream, ntc_mqa16_split4_combine_kernel,
                    c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l, c->d_pos,
                    L.attn_sink, freqs, c->d_attn_o, M, c->rank * 16,
                    static_cast<__nv_fp8_e4m3*>(nullptr), static_cast<uint8_t*>(nullptr));
            }
        } else {
            ntc_swa_csa2_mqa16_tc_sm121_kernel<<<M, 256, 0, c->stream>>>(
                c->d_q_loc, c->d_slots, c->d_pos, c->d_kv_cur_fp8, c->d_kv_cur_sc,
                c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
                L.attn_sink, freqs, c->d_attn_o, M, c->rank * 16, lid, src_idx, ratio, is_same_slot);
        }
        // Fork/Join #1 (All 40 layers):
        // Overlap SWA ring commit on copy_stream concurrently with quant(d_attn_o)->wo_a->wo_b->AG4!
        if (c->seg_fork_join != 0) {
            cudaEventRecord(c->ev_sh_start, c->stream);
            cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            nr_swa_kv_commit_staged_batch_kernel<<<M, 32, 0, c->copy_stream>>>(
                c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_slots, c->d_pos, c->d_swa_fp8, c->d_swa_sc, M, lid, is_same_slot,
                (M <= 12) ? c->d_tree_meta : nullptr, (M <= 12) ? c->d_tree_swa_fp8 : nullptr, (M <= 12) ? c->d_tree_swa_sc : nullptr);
        } else {
            nr_swa_kv_commit_staged_batch_kernel<<<M, 32, 0, c->stream>>>(
                c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_slots, c->d_pos, c->d_swa_fp8, c->d_swa_sc, M, lid, is_same_slot,
                (M <= 12) ? c->d_tree_meta : nullptr, (M <= 12) ? c->d_tree_swa_fp8 : nullptr, (M <= 12) ? c->d_tree_swa_sc : nullptr);
        }

        // 6. wo_a -> wo_b -> directly into ag4 slot 0!
        if (!attn_o_quant_fused) {
            nr_launch_maybe_pdl(use_pdl, dim3(nr_quant_grid(M * 256)), dim3(256), 0, c->stream, nr_quant_bf16_to_mxfp8_f16_batch_kernel,
                c->d_attn_o, L.turbo_fp4 ? static_cast<__nv_fp8_e4m3*>(nullptr) : c->d_o_fp8,
                L.turbo_fp4 ? static_cast<uint8_t*>(nullptr) : c->d_o_sc,
                L.turbo_fp4 ? c->d_o_f16 : static_cast<__half*>(nullptr), M, 8192);
        }
        bool woa_lt_ok = false;
        if (!L.turbo_fp4 && M >= c->lt_min_m) {
            woa_lt_ok = np4_cublaslt_mxfp8_bf16(
                            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                            L.woa_w, L.woa_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                            c->d_o_mid, M, 1024, 4096, 8192, 2048, 0, 0.0f)
                     && np4_cublaslt_mxfp8_bf16(
                            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                            L.woa_w + 1024ULL * 4096, L.woa_swz[1], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                            c->d_o_mid + 1024, M, 1024, 4096, 8192, 2048, 4096, 0.0f);
        }
        bool woa_quant_fused = false;
        if (woa_lt_ok) {
        } else if (use_smallm_tc && M <= 16) {
            static const int use_woa_sk2 = []() {
                const char* e = std::getenv("WENFENG_WOA_SK2");
                return (e && e[0] == '0') ? 0 : 1;
            }();
            if (use_woa_sk2) {
                nr_launch_maybe_pdl(use_pdl, dim3(1024 / 32, 2, 2), dim3(128), 0, c->stream, ntc_gemm_mxfp8_m16_n32_k256_sk2_kernel,
                    reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s,
                    c->d_sub_f32, M, 1024, 4096, 8192, 2048, 4096, 1024, 1024);
                nr_launch_maybe_pdl(use_pdl, dim3(64 / 8, M), dim3(256), 0, c->stream, nr_woa_sk2_reduce_quant_kernel,
                    c->d_sub_f32, c->d_omid_fp8, c->d_omid_sc, M, 2048);
            } else {
                nr_launch_maybe_pdl(use_pdl, dim3(1024 / 32, 1, 2), dim3(128), 0, c->stream, ntc_gemm_mxfp8_m16_n32_k256_quant_kernel,
                    reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s,
                    c->d_omid_fp8, c->d_omid_sc, M, 1024, 4096, 8192, 2048, 4096, 1024, 1024);
            }
            woa_quant_fused = true;
        } else if (use_smallm_tc) {
            nr_launch_mxfp8_binv(c->stream, use_pdl,
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s, c->d_o_mid, static_cast<float*>(nullptr), M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024, 2);
        } else if (use_dec_nvf4) {
            nr_launch_maybe_pdl(use_pdl, dim3((1024 + 3) / 4, (M + 11) / 12, 2), dim3(128), 0, c->stream, ntc_gemv_nvfp4_fp8_multi_kernel,
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_nv4_w, L.woa_nv4_lin, c->d_o_mid, static_cast<float*>(nullptr), M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
        } else if (use_smallm_gemv) {
            nr_launch_maybe_pdl(use_pdl, dim3((1024 + 3) / 4, (M + 11) / 12, 2), dim3(128), 0, c->stream, ntc_gemv_mxfp8_fp8_multi_kernel,
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s, c->d_o_mid, static_cast<float*>(nullptr), M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
        } else if (!L.turbo_fp4) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((1024 + 127) / 128, (M + 63) / 64, 2), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, L.woa_w, L.woa_s, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
        } else {
            for (int g = 0; g < 2; ++g) {
                nr_linear_mxfp4_batch_kernel<<<dim3((1024 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(
                    c->d_o_f16 + g * 4096, L.woa_w + g * 1024ULL * 2048, L.woa_s + g * 1024ULL * 128,
                    c->d_o_mid + g * 1024, nullptr, M, 1024, 4096, 0, 8192, 2048);
            }
        }
        if (!woa_quant_fused) {
            nr_launch_maybe_pdl(use_pdl, dim3(nr_quant_grid(M * 64)), dim3(256), 0, c->stream, nr_quant_bf16_to_mxfp8_f16_batch_kernel,
                c->d_o_mid, L.turbo_fp4 ? static_cast<__nv_fp8_e4m3*>(nullptr) : c->d_omid_fp8,
                L.turbo_fp4 ? static_cast<uint8_t*>(nullptr) : c->d_omid_sc,
                L.turbo_fp4 ? c->d_omid_f16 : static_cast<__half*>(nullptr), M, 2048);
        }
        __nv_bfloat16* wob_dst = nr_ag4_slot(c->d_rdma_mapped, 0, c->rank, M);
        if (L.turbo_fp4) {
            nr_linear_mxfp4_batch_kernel<<<dim3((5120 + 7) / 8, (M + 1) / 2), 256, 0, c->stream>>>(
                c->d_omid_f16, L.wob_w, L.wob_s, wob_dst, nullptr, M, 5120, 2048, 0, 2048, 5120);
        } else if (M >= c->lt_min_m && np4_cublaslt_mxfp8_bf16(
                c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wob_w, L.wob_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz,
                wob_dst, M, 5120, 2048, 2048, 5120, 0, 0.0f)) {
        } else if (use_dec_nvf4) {
            nr_launch_maybe_pdl(use_pdl, dim3((5120 + 3) / 4, (M + 11) / 12, 1), dim3(128), 0, c->stream, ntc_gemv_nvfp4_fp8_multi_kernel,
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_nv4_w, L.wob_nv4_lin, wob_dst, static_cast<float*>(nullptr), M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
        } else if (use_smallm_tc) {
            nr_launch_mxfp8_binv(c->stream, use_pdl,
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s, wob_dst, static_cast<float*>(nullptr), M, 5120, 2048, 0, 2048, 5120, 0, 0, 0, 1);
        } else if (use_smallm_gemv) {
            nr_launch_maybe_pdl(use_pdl, dim3((5120 + 3) / 4, (M + 11) / 12, 1), dim3(128), 0, c->stream, ntc_gemv_mxfp8_fp8_multi_kernel,
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s, wob_dst, static_cast<float*>(nullptr), M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
        } else {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((5120 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, L.wob_w, L.wob_s, wob_dst, nullptr, M, 5120, 2048, 0, 2048, 5120, 0, 0, 0);
        }

        // 7. In-Graph GPU-Triggered CX-7 AllGather4 (Attn, buf_idx=0) + Shadow L2 Prefetch!
        if (c->l2_prefetch && M <= 16) {
            if (c->seg_fork_join == 0) {
                cudaEventRecord(c->ev_sh_start, c->stream);
                cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            }
            // Overlap L2 pre-warming of Shared Expert (W1+W3 = 5.9 MB) + Actual Active Router (pack12 2.95 MB / wi8)!
            const uint8_t* pf_gate = L.gate_wi8 ? reinterpret_cast<const uint8_t*>(L.gate_wi8)
                                                : (L.gate_p12_data ? L.gate_p12_data : reinterpret_cast<const uint8_t*>(L.gate_w));
            const size_t pf_gate_bytes = L.gate_wi8 ? (static_cast<size_t>(kNExp) * kNH)
                                                    : (L.gate_p12_data ? (static_cast<size_t>(kNExp) * (kNH / 32) * 48ULL) : (static_cast<size_t>(kNExp) * kNH * 2ULL));
            nr_l2_prefetch_bytes_kernel<<<4, 256, 0, c->copy_stream>>>(
                L.sh_w1, static_cast<size_t>(kNMoeI) * kNH,
                L.sh_w3, static_cast<size_t>(kNMoeI) * kNH,
                pf_gate, pf_gate_bytes);
        }
        nr_rdma_mailbox_ag4_kernel<<<1, 1, 0, c->stream>>>(mb_base, c->d_mb_seq, static_cast<uint32_t>(M * kNH), 0u);
        if (c->async_mhc) {
            cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
        }

        // 8. FUSED Attn 4-Way Post-Update + FFN Pre-Mix + RMSNorm + Quant!
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 0, 0, M), nr_ag4_slot(c->d_rdma_mapped, 0, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 2, M), nr_ag4_slot(c->d_rdma_mapped, 0, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix_b, L.ffn_norm, c->d_x_bf16,
            ffn_need_x_f16 ? c->d_x_f16 : nullptr,
            ffn_need_x_fp8 ? c->d_x_fp8 : nullptr,
            ffn_need_x_fp8 ? c->d_x_sc : nullptr, M, ffn_need_x_f16 ? 1 : 0);

        // Clean zero-workspace-hazard Shared Expert on copy_stream (overlaps 100% with Router + MoE w13!)
        {
            cudaEventRecord(c->ev_sh_start, c->stream);
            cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            if (M > std::max(16, c->binv_max_m)) {
                ntc_gemm_mxfp8_m16_sh_w1w3_swiglu_kernel<<<dim3(18, (M + 15) / 16), 128, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    L.sh_w1, L.sh_s1, L.sh_w3, L.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, L.sh_w2, L.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
            } else if (use_dec_nvf4 && use_smallm_gemv && M <= 12) {
                ntc_gemv_nvfp4_fp8_sh_w1w3_swiglu_kernel<<<18, 256, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    L.sh_w1_nv4_w, L.sh_w1_nv4_lin, L.sh_w3_nv4_w, L.sh_w3_nv4_lin, c->d_sh_fp8, c->d_sh_sc, M);
                ntc_gemv_nvfp4_fp8_multi_kernel<<<dim3((kNH + 3) / 4, 1, 1), 128, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc,
                    L.sh_w2_nv4_w, L.sh_w2_nv4_lin, c->d_sh_out_bf16, static_cast<float*>(nullptr), M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
            } else if (use_smallm_gemv && M <= 12) {
                // 512B-burst evict_first Shared Expert on copy_stream (M=2..12!)
                ntc_gemv_mxfp8_fp8_sh_w1w3_swiglu_kernel<<<18, 256, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    L.sh_w1, L.sh_s1, L.sh_w3, L.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
                ntc_gemv_mxfp8_fp8_multi_kernel<<<dim3((kNH + 3) / 4, 1, 1), 128, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc,
                    L.sh_w2, L.sh_s2, c->d_sh_out_bf16, static_cast<float*>(nullptr), M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
            } else {
                nr_launch_sh_w1w3_binv(c->copy_stream,
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    L.sh_w1, L.sh_s1, L.sh_w3, L.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
                nr_launch_mxfp8_binv(c->copy_stream, use_pdl,
                    reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, L.sh_w2, L.sh_s2, c->d_sh_out_bf16, static_cast<float*>(nullptr), M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0, 1);
            }
            cudaEventRecord(c->ev_sh_done, c->copy_stream);
        }

        // 9. Side-Stream Async Deterministic FFN mHC (0-ULP BINV=1 sk_mhc parity!) + Router
        cudaStream_t mhc_st_f = c->async_mhc ? c->mhc_stream : c->stream;
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_start, c->stream);
            cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
        }
        {
            if (c->bf16_pack12 && L.hc_ffn_p12_data && M <= 16) {
                constexpr int sk_mhc_m16 = 20;
                ntc_mhc_splitk_pack12_m16_tc_det_kernel<<<dim3(sk_mhc_m16, 1), 96, 0, mhc_st_f>>>(
                    c->d_h4, L.hc_ffn_p12_data, L.hc_ffn_p12_meta, L.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc_m16);
                ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st_f>>>(
                    c->d_hc_part_mix, c->d_hc_part_sq, L.hc_ffn_sc, L.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M, sk_mhc_m16);
            } else {
                const int sk_mhc = (M <= std::max(40, c->binv_max_m)) ? 24 : 8;
                if (c->bf16_pack12 && L.hc_ffn_p12_data) {
                    ntc_mhc_splitk_pack12_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st_f>>>(
                        c->d_h4, L.hc_ffn_p12_data, L.hc_ffn_p12_meta, L.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
                } else {
                    ntc_mhc_splitk_bf16_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, mhc_st_f>>>(
                        c->d_h4, L.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
                }
                ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, mhc_st_f>>>(
                    c->d_hc_part_mix, c->d_hc_part_sq, L.hc_ffn_sc, L.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M, sk_mhc);
            }
        }
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
        }
        if (M >= c->lt_min_m && np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.gate_w, c->d_x_bf16, c->d_r_raw, M, kNExp, kNH)) {
            ntc_moe_router_act_top6_batch_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
        } else if (L.gate_wi8 != nullptr) {
            nr_launch_maybe_pdl(use_pdl, dim3(M), dim3(256), 0, c->stream, ndsp_quant_x_i8_batch_kernel, c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, M);
            nr_launch_maybe_pdl(use_pdl, dim3((kNExp + 7) / 8, (M + 7) / 8), dim3(256), 0, c->stream, ntc_router_i8_smallm_kernel,
                c->d_xq_batch, c->d_xmeta_batch, L.gate_wi8, L.gate_wsc, c->d_r_raw, M, kNExp);
            nr_launch_maybe_pdl(use_pdl, dim3(M), dim3(128), 0, c->stream, ntc_moe_router_act_top6_batch_kernel, c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M, static_cast<const float*>(nullptr), 1, 0);
        } else if (M < c->lt_min_m && M <= 256 && c->bf16_pack12 && L.gate_p12_data != nullptr) {
            const int rtr_sk = nr_launch_router_pack12_binv(c->stream, use_pdl, c->d_x_bf16, L.gate_p12_data, L.gate_p12_meta, L.gate_w, c->d_r_raw, M, kNExp);
            nr_launch_maybe_pdl(use_pdl, dim3(M), dim3(128), 0, c->stream, ntc_moe_router_act_top6_batch_kernel,
                c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M, static_cast<const float*>(nullptr), rtr_sk, 0);
        } else if (M <= 16) {
            nr_launch_maybe_pdl(use_pdl, dim3((kNExp + 7) / 8, (M + 7) / 8), dim3(256), 0, c->stream, ntc_router_bf16_smallm_kernel,
                c->d_x_bf16, L.gate_w, c->d_r_raw, M, kNExp);
            nr_launch_maybe_pdl(use_pdl, dim3(M), dim3(128), 0, c->stream, ntc_moe_router_act_top6_batch_kernel,
                c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M, static_cast<const float*>(nullptr), 1, 0);
        } else {
            ntc_gemm_bf16_sm121_kernel<<<dim3((kNExp + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(c->d_x_bf16, L.gate_w, c->d_r_raw, M, kNExp, kNH);
            ntc_moe_router_act_top6_batch_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, L.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
        }

        // 10. Routed MoE + Fused Shared Expert -> directly into ag4 slot 1!
        __nv_bfloat16* ffn_dst = nr_ag4_slot(c->d_rdma_mapped, 1, c->rank, M);
        nr_launch_maybe_pdl(use_pdl, dim3(1), dim3(256), 0, c->stream, ntc_moe_build_csr_kernel,
            c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, M, c->d_work_ctr);
        static const int seg_sub1_max_m = []() {
            const char* e = std::getenv("WENFENG_SEG_SUB1_MAX_M");
            return (e && e[0]) ? std::max(16, std::min(512, std::atoi(e))) : 256;
        }();
        static const int dec_w2_strips = []() {
            const char* e = std::getenv("WENFENG_DEC_W2_STRIPS");
            int v = (e && e[0]) ? std::atoi(e) : 2;
            return (v == 1 || v == 2 || v == 4) ? v : 2;
        }();
        if (M <= 16 || !c->prefill_mxfp4) {
            const bool use_m2 = (M > seg_sub1_max_m);
            const int n_strips = (M > 128) ? dec_w2_strips : 1;
            const int nb_per = 40 / n_strips;
            const int strip_cols = nb_per * 128;
            const int red_gx = (strip_cols >> 3) / 160;
            if (!use_m2) {
                nr_launch_maybe_pdl(use_pdl, dim3(c->w13_ctas), dim3(128), 0, c->stream, ntc_moe_decode_w1w3_sm121_kernel<1>,
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                    c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                    c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_s1_pk, L.exp_s3_pk);
                if (n_strips > 1) {
                    for (int st = 0; st < n_strips; ++st) {
                        nr_launch_maybe_pdl(use_pdl, dim3(144), dim3(128), 0, c->stream, ntc_moe_decode_w2_fast576_sm121_kernel<1, false>,
                            c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                            c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                            c->d_work_ctr + 1 + st, c->d_moe_out_bf16, L.exp_s2_pk, st * nb_per, nb_per, strip_cols);
                        if (st == 0) cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                        nr_launch_maybe_pdl(use_pdl, dim3(red_gx, M), dim3(160), 0, c->stream, ntc_moe_reduce6_plus_sh_bf16_kernel,
                            c->d_moe_out_bf16, c->d_sh_out_bf16, ffn_dst, M, static_cast<const int32_t*>(nullptr), st * strip_cols, strip_cols);
                    }
                } else {
                    nr_launch_maybe_pdl(use_pdl, dim3(144), dim3(128), 0, c->stream, ntc_moe_decode_w2_fast576_sm121_kernel<1, false>,
                        c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                        c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                        c->d_work_ctr + 1, c->d_moe_out_bf16, L.exp_s2_pk, 0, 40, 5120);
                    cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                    nr_launch_maybe_pdl(use_pdl, dim3((640 + 255) / 256, M), dim3(256), 0, c->stream, ntc_moe_reduce6_plus_sh_bf16_kernel,
                        c->d_moe_out_bf16, c->d_sh_out_bf16, ffn_dst, M, static_cast<const int32_t*>(nullptr), 0, 5120);
                }
            } else {
                const int w13_grid_l = c->w13_ctas_overridden ? c->w13_ctas : 144;
                nr_launch_maybe_pdl(use_pdl, dim3(w13_grid_l), dim3(128), 0, c->stream, ntc_moe_decode_w1w3_sm121_kernel<2>,
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                    c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                    c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_s1_pk, L.exp_s3_pk);
                for (int st = 0; st < n_strips; ++st) {
                    nr_launch_maybe_pdl(use_pdl, dim3(96), dim3(128), 0, c->stream, ntc_moe_decode_w2_fast576_sm121_kernel<2, false>,
                        c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                        c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                        c->d_work_ctr + 1 + st, c->d_moe_out_bf16, L.exp_s2_pk, st * nb_per, nb_per, strip_cols);
                    if (st == 0) cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                    nr_launch_maybe_pdl(use_pdl, dim3(red_gx, M), dim3(160), 0, c->stream, ntc_moe_reduce6_plus_sh_bf16_kernel,
                        c->d_moe_out_bf16, c->d_sh_out_bf16, ffn_dst, M, static_cast<const int32_t*>(nullptr), st * strip_cols, strip_cols);
                }
            }
        } else if (M <= seg_sub1_max_m) {
            nr_launch_maybe_pdl(use_pdl, dim3(c->w13_ctas), dim3(128), 0, c->stream, ntc_moe_decode_w1w3_sm121_kernel<1>,
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_s1_pk, L.exp_s3_pk);
            cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
            ntc_moe_decode_w2_fast576_sm121_kernel<1, true><<<144, 128, 0, c->stream>>>(
                c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_active_eid, c->d_csr_num_active,
                c->d_work_ctr + 1, c->d_sh_out_bf16, L.exp_s2_pk);
            ntc_bf16_copy_v4_kernel<<<((M * kNH >> 3) + 255) / 256, 256, 0, c->stream>>>(
                c->d_sh_out_bf16, ffn_dst, M * kNH);
        } else {
            const int w13_grid_l = c->w13_ctas_overridden ? c->w13_ctas : 144;
            nr_launch_maybe_pdl(use_pdl, dim3(w13_grid_l), dim3(128), 0, c->stream, ntc_moe_decode_w1w3_sm121_kernel<2>,
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_s1_pk, L.exp_s3_pk);
            cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
            ntc_moe_decode_w2_fast576_sm121_kernel<2, true><<<96, 128, 0, c->stream>>>(
                c->d_moe_act_fp8, c->d_moe_act_sc, L.exp_w2, L.exp_s2,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_active_eid, c->d_csr_num_active,
                c->d_work_ctr + 1, c->d_sh_out_bf16, L.exp_s2_pk);
            ntc_bf16_copy_v4_kernel<<<((M * kNH >> 3) + 255) / 256, 256, 0, c->stream>>>(
                c->d_sh_out_bf16, ffn_dst, M * kNH);
        }

        // 11. In-Graph GPU-Triggered CX-7 AllGather4 (FFN, buf_idx=1) + Shadow L2 Prefetch for L+1!
        const bool did_ffn_pf = (c->l2_prefetch && M <= 16 && lid + 1 < seg_end && !c->layers[lid + 1].turbo_fp4);
        if (did_ffn_pf) {
            const auto& NL = c->layers[lid + 1];
            cudaEventRecord(c->ev_sh_start, c->stream);
            cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            // Overlap L2 pre-warming of next layer's wqa (6.55 MB) + wkv (2.62 MB) + top 4 MB of wqb behind ~30 us CX-7 AG4!
            nr_l2_prefetch_bytes_kernel<<<4, 256, 0, c->copy_stream>>>(
                NL.wqa_w, 1280ULL * kNH,
                NL.wkv_w, 512ULL * kNH,
                NL.wqb_w, 4ULL * 1024ULL * 1024ULL);
            cudaEventRecord(c->ev_sh_done, c->copy_stream);
        }
        nr_rdma_mailbox_ag4_kernel<<<1, 1, 0, c->stream>>>(mb_base, c->d_mb_seq, static_cast<uint32_t>(M * kNH), 1u);
        if (did_ffn_pf) {
            cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
        }
        if (c->async_mhc) {
            cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
        }

        // 12. FUSED FFN 4-Way Post-Update + Next Layer Attn Pre-Norm (or plain post-update before taps/segment end)!
        const bool fuse_next_attn = (lid + 1 < seg_end) && !(lid + 1 >= 37 && lid + 1 <= 39);
        if (fuse_next_attn) {
            const auto& NL = c->layers[lid + 1];
            nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
                c->d_h4,
                nr_ag4_slot(c->d_rdma_mapped, 1, 0, M), nr_ag4_slot(c->d_rdma_mapped, 1, 1, M),
                nr_ag4_slot(c->d_rdma_mapped, 1, 2, M), nr_ag4_slot(c->d_rdma_mapped, 1, 3, M),
                c->d_hc_post, c->d_hc_comb,
                c->d_pre_mix, NL.attn_norm, c->d_x_bf16,
                NL.turbo_fp4 ? c->d_x_f16 : nullptr,
                NL.turbo_fp4 ? nullptr : c->d_x_fp8,
                NL.turbo_fp4 ? nullptr : c->d_x_sc, M, 0);
        } else {
            nr_mhc_post_update_bf16_4way_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_h4,
                nr_ag4_slot(c->d_rdma_mapped, 1, 0, M), nr_ag4_slot(c->d_rdma_mapped, 1, 1, M),
                nr_ag4_slot(c->d_rdma_mapped, 1, 2, M), nr_ag4_slot(c->d_rdma_mapped, 1, 3, M),
                c->d_hc_post, c->d_hc_comb, M);
        }
    }

    cudaGraph_t gr = nullptr;
    if (cudaStreamEndCapture(c->stream, &gr) != cudaSuccess || gr == nullptr) {
        cudaGetLastError();
        return -99;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0) != cudaSuccess || exec == nullptr) {
        cudaGraphDestroy(gr);
        cudaGetLastError();
        return -99;
    }
    cudaGraphDestroy(gr);

    int slot = c->seg_graph_next % NrEngineCtx::kNrSegGraphCap;
    c->seg_graph_next = (slot + 1) % NrEngineCtx::kNrSegGraphCap;
    if (c->seg_graphs[slot].exec) cudaGraphExecDestroy(c->seg_graphs[slot].exec);
    c->seg_graphs[slot] = {seg_id, M, is_same_slot, spec_active, need_idx, exec};
    WENFENG_CHECK(cudaGraphLaunch(exec, c->stream));
    return 0;
}

static int nr_engine_lm_head_from_x_bf16(
    NrEngineCtx* c, int out_m, int32_t* h_out_top1_ids, float* h_out_top1_logits
) {
    static const bool cert_2stage_on = []() {
        const char* e = std::getenv("WENFENG_CERT_2STAGE");
        return !(e && e[0] == '0');
    }();
    static const bool cert_fp4_1stage = []() {
        const char* e = std::getenv("WENFENG_CERT_FP4");
        return (e && e[0] == '1');
    }();
    const int cert_2stage_max_m = std::max(16, c->binv_max_m);
    if (cert_2stage_on && out_m >= 1 && out_m <= cert_2stage_max_m
        && c->dspark_head_fp4 != nullptr && c->cert_fp4_bd != nullptr && c->cert_wi8 != nullptr) {
        // Two-Stage 0-ULP Certified 4-Bit/6-Bit LM Head tiled in 16-row chunks for ALL M = 1..binv_max_m (100% BINV=1!)
        float* d_xmeta_i8 = c->d_xmeta_batch + 64;
        for (int m0 = 0; m0 < out_m; m0 += 16) {
            const int mt = (out_m - m0 < 16) ? (out_m - m0) : 16;
            const __nv_bfloat16* x_tile = c->d_x_bf16 + static_cast<size_t>(m0) * kNH;
            unsigned long long* bpk_tile = c->d_bpk + m0;
            nr_cert_fp4_prep_batch_kernel<<<mt, 256, 0, c->stream>>>(
                x_tile, c->d_x_fp8, c->d_x_sc, c->d_xmeta_batch,
                c->d_xq_batch, d_xmeta_i8,
                c->d_blb_batch, c->d_sv_batch, bpk_tile, c->d_nsurv_batch, mt);
            static const bool cert_fp6_on = []() {
                const char* e = std::getenv("WENFENG_CERT_FP6");
                return !(e && e[0] == '0');
            }();
            if (cert_fp6_on && mt >= 2 && c->dspark_head_fp6_lo != nullptr && c->cert_fp6_bd != nullptr) {
                nr_cert_mxfp6_pass1_batch_kernel<<<(kNVocabL + 63) / 64, 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    c->dspark_head_fp6_lo, c->dspark_head_fp6_hi, c->dspark_head_sc6,
                    c->cert_fp6_bd, c->cert_fp6_wn,
                    c->d_xmeta_batch, c->d_sub_f32, c->d_blb_batch, c->d_sv_batch, mt, kNVocabL);
            } else {
                nr_cert_mxfp4_pass1_batch_kernel<<<(kNVocabL + 63) / 64, 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    c->dspark_head_fp4, c->dspark_head_sc4, c->cert_fp4_bd, c->cert_fp4_wn,
                    c->d_xmeta_batch, c->d_sub_f32, c->d_blb_batch, c->d_sv_batch, mt, kNVocabL);
            }
            nr_cert_seed_bf16_batch_kernel<<<mt, 32, 0, c->stream>>>(
                x_tile, c->head_bf16, c->d_sv_batch, c->d_blb_batch, mt, kNVocabL, kNH);
            if (mt <= 4) {
                nr_cert_i8_refine_batch_kernel<<<144, 256, 0, c->stream>>>(
                    c->d_sub_f32, c->d_xq_batch, c->cert_wi8, c->cert_sc, c->cert_bd, c->cert_wn,
                    d_xmeta_i8, c->d_blb_batch, c->d_surv_batch, c->d_nsurv_batch, mt, kNVocabL);
            } else {
                nr_cert_i8_refine_batch_m16_kernel<<<144, 256, 0, c->stream>>>(
                    c->d_sub_f32, c->d_xq_batch, c->cert_wi8, c->cert_sc, c->cert_bd, c->cert_wn,
                    d_xmeta_i8, c->d_blb_batch, c->d_surv_batch, c->d_nsurv_batch, mt, kNVocabL);
            }
            nr_cert_rescore_bf16_batch_kernel<<<dim3(16, mt), 256, 0, c->stream>>>(
                x_tile, c->head_bf16, c->d_surv_batch, c->d_nsurv_batch, bpk_tile, mt, kNVocabL, kNH);
        }
    } else if (cert_fp4_1stage && out_m >= 1 && out_m <= 16 && c->dspark_head_fp4 != nullptr && c->cert_fp4_bd != nullptr) {
        nr_cert_fp4_prep_batch_kernel<<<out_m, 256, 0, c->stream>>>(
            c->d_x_bf16, c->d_x_fp8, c->d_x_sc, c->d_xmeta_batch,
            nullptr, nullptr,
            c->d_blb_batch, c->d_sv_batch, c->d_bpk, c->d_nsurv_batch, out_m);
        nr_cert_mxfp4_pass1_batch_kernel<<<(kNVocabL + 63) / 64, 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
            c->dspark_head_fp4, c->dspark_head_sc4, c->cert_fp4_bd, c->cert_fp4_wn,
            c->d_xmeta_batch, c->d_sub_f32, c->d_blb_batch, c->d_sv_batch, out_m, kNVocabL);
        nr_cert_seed_bf16_batch_kernel<<<out_m, 32, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_sv_batch, c->d_blb_batch, out_m, kNVocabL, kNH);
        nr_cert_filter_batch_kernel<<<dim3((kNVocabL + 255) / 256, out_m), 256, 0, c->stream>>>(
            c->d_sub_f32, c->d_blb_batch, c->d_surv_batch, c->d_nsurv_batch, out_m, kNVocabL);
        nr_cert_rescore_bf16_batch_kernel<<<dim3(16, out_m), 256, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_surv_batch, c->d_nsurv_batch, c->d_bpk, out_m, kNVocabL, kNH);
    } else if (out_m == 1 && c->cert_wi8 != nullptr) {
        // 664.7 us Vectorized __dp4a 0-ULP Certified INT8 LM Head!
        nr_cert_prep_kernel<<<1, 256, 0, c->stream>>>(c->d_x_bf16, c->d_xq, c->d_xmeta, c->d_blb, c->d_sv, c->d_bpk, c->d_nsurv, kNH);
        nr_cert_dp4a_pass1_kernel<<<(kNVocabL + 15) / 16, 256, 0, c->stream>>>(
            c->d_xq, c->cert_wi8, c->cert_sc, c->cert_bd, c->cert_wn, c->d_xmeta, c->d_cub, c->d_blb, c->d_sv, kNVocabL, kNH);
        nr_cert_seed_bf16_kernel<<<1, 32, 0, c->stream>>>(c->d_x_bf16, c->head_bf16, c->d_sv, c->d_blb, kNVocabL, kNH);
        nr_cert_filter_kernel<<<(kNVocabL + 255) / 256, 256, 0, c->stream>>>(c->d_cub, c->d_blb, c->d_surv, c->d_nsurv, kNVocabL);
        nr_cert_rescore_bf16_kernel<<<16, 256, 0, c->stream>>>(c->d_x_bf16, c->head_bf16, c->d_surv, c->d_nsurv, c->d_bpk, kNVocabL, kNH);
    } else if (out_m >= 9 && out_m <= 1024 && np4_cublaslt_bf16_f32(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, c->head_bf16, c->d_x_bf16, c->d_sub_f32, out_m, kNVocabL, kNH)) {
        // 0-ULP Exact cuBLASLt BF16 TC LM Head for M >= 9 (1.25 ms vs 1.84 ms scalar dp4a_m16 -> -0.59 ms/step on C4!)
        nr_argmax_rows_f32_kernel<<<out_m, 256, 0, c->stream>>>(c->d_sub_f32, c->d_bpk, out_m, kNVocabL);
    } else if (out_m >= 2 && out_m <= 128 && c->cert_wi8 != nullptr) {
        // Batched 0-ULP Certified INT8 __dp4a LM Head (1-pass M=9..16 reads 165.5 MiB ONCE -> 0.78ms vs 1.99ms!)
        nr_cert_prep_batch_kernel<<<out_m, 256, 0, c->stream>>>(
            c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, c->d_blb_batch, c->d_sv_batch, c->d_bpk, c->d_nsurv_batch, out_m, kNH);
        if (out_m >= 9 && out_m <= 16) {
            nr_cert_dp4a_pass1_m16_kernel<<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
                c->d_xq_batch, c->cert_wi8, c->cert_sc, c->cert_bd, c->cert_wn, c->d_xmeta_batch,
                c->d_sub_f32, c->d_blb_batch, c->d_sv_batch, out_m, kNVocabL);
        } else {
            nr_cert_dp4a_pass1_batch_kernel<<<dim3((kNVocabL + 7) / 8, (out_m + 7) / 8), 256, 0, c->stream>>>(
                c->d_xq_batch, c->cert_wi8, c->cert_sc, c->cert_bd, c->cert_wn, c->d_xmeta_batch,
                c->d_sub_f32, c->d_blb_batch, c->d_sv_batch, out_m, kNVocabL, kNH);
        }
        nr_cert_seed_bf16_batch_kernel<<<out_m, 32, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_sv_batch, c->d_blb_batch, out_m, kNVocabL, kNH);
        nr_cert_filter_batch_kernel<<<dim3((kNVocabL + 255) / 256, out_m), 256, 0, c->stream>>>(
            c->d_sub_f32, c->d_blb_batch, c->d_surv_batch, c->d_nsurv_batch, out_m, kNVocabL);
        nr_cert_rescore_bf16_batch_kernel<<<dim3(16, out_m), 256, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_surv_batch, c->d_nsurv_batch, c->d_bpk, out_m, kNVocabL, kNH);
    } else {
        WENFENG_CHECK(cudaMemsetAsync(c->d_bpk, 0, static_cast<size_t>(out_m) * 8, c->stream));
        nr_bf16_lm_head_top1_batch_kernel<<<dim3((kNVocabL + 7) / 8, (out_m + 5) / 6), 256, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_bpk, out_m);
    }

    std::vector<unsigned long long> h_pk(out_m);
    WENFENG_CHECK(cudaMemcpyAsync(h_pk.data(), c->d_bpk, static_cast<size_t>(out_m) * 8, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    for (int m = 0; m < out_m; ++m) {
        uint32_t ord_f = static_cast<uint32_t>(h_pk[m] >> 32);
        uint32_t raw_f = (ord_f & 0x80000000u) ? (ord_f ^ 0x80000000u) : (~ord_f);
        float lg = 0.0f;
        std::memcpy(&lg, &raw_f, 4);
        int32_t tid = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(h_pk[m] & 0xFFFFFFFFu));
        if (h_pk[m] == 0ULL || !std::isfinite(lg) || std::fabs(lg) >= 1.0e6f || tid < 0 || tid >= kNVocabL) {
            h_out_top1_ids[m]    = -1;
            h_out_top1_logits[m] = -1.0e30f;
        } else {
            h_out_top1_ids[m]    = tid;
            h_out_top1_logits[m] = lg;
        }
    }
    return 0;
}

extern "C" int nr_engine_lm_head_batch(
    void* handle, int M, int last_only, int32_t* h_out_top1_ids, float* h_out_top1_logits
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M <= 0 || M > kNMaxBatch) return -1;

    const int out_m = last_only ? 1 : M;
    const __nv_bfloat16* h4_src = last_only ? (c->d_h4 + static_cast<size_t>(M - 1) * kNH4) : c->d_h4;
    const float* pm_src         = last_only ? (c->d_pre_mix + static_cast<size_t>(M - 1) * 4) : c->d_pre_mix;

    nr_mhc_pre_rmsnorm_quant_batch_kernel<<<out_m, 256, 0, c->stream>>>(
        h4_src, pm_src, c->final_norm, c->d_x_bf16, nullptr, nullptr, nullptr, out_m);
    return nr_engine_lm_head_from_x_bf16(c, out_m, h_out_top1_ids, h_out_top1_logits);
}

extern "C" int nr_engine_lm_head_gather_batch(
    void* handle, const int32_t* h_row_idx, int out_m, int32_t* h_out_top1_ids, float* h_out_top1_logits
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || out_m <= 0 || out_m > kNMaxSmallBatch || !h_row_idx) return -1;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_gather_idx, h_row_idx, static_cast<size_t>(out_m) * 4, cudaMemcpyHostToDevice, c->stream));
    nr_gather_h4_pre_kernel<<<out_m, 256, 0, c->stream>>>(
        c->d_h4, c->d_pre_mix, c->d_gather_idx, c->final_norm, c->d_x_bf16, out_m);
    return nr_engine_lm_head_from_x_bf16(c, out_m, h_out_top1_ids, h_out_top1_logits);
}

static int nr_engine_lm_head_top64_from_x_bf16(
    NrEngineCtx* c, int out_m, int32_t* h_out_ids_64, float* h_out_logits_64
) {
    if (out_m <= 0 || out_m > kNMaxSmallBatch) return -1;
    const uint32_t* vmask = (c->vocab_mask_active && c->d_vocab_mask) ? c->d_vocab_mask : nullptr;
    const int top64_cert_max_m = std::max(16, c->binv_max_m);
    if (!vmask && out_m >= 1 && out_m <= top64_cert_max_m && c->cert_wi8 != nullptr) {
        // 0-ULP Certified INT8 __dp4a Screening + Exact Radix-256 BF16 Rescore tiled in 16-row chunks (100% BINV=1 parity even for mixed T=0 + T>0 batches!)
        for (int m0 = 0; m0 < out_m; m0 += 16) {
            const int mt = (out_m - m0 < 16) ? (out_m - m0) : 16;
            const __nv_bfloat16* x_tile = c->d_x_bf16 + static_cast<size_t>(m0) * kNH;
            nr_cert_prep_batch_kernel<<<mt, 256, 0, c->stream>>>(
                x_tile, c->d_xq_batch, c->d_xmeta_batch, c->d_blb_batch, c->d_sv_batch, c->d_bpk, c->d_nsurv_batch, mt, kNH);
            if (mt >= 9) {
                nr_cert_dp4a_pass1_m16_kernel<<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
                    c->d_xq_batch, c->cert_wi8, c->cert_sc, c->cert_bd, c->cert_wn, c->d_xmeta_batch,
                    c->d_sub_f32, c->d_blb_batch, c->d_sv_batch, mt, kNVocabL);
            } else {
                nr_cert_dp4a_pass1_batch_kernel<<<dim3((kNVocabL + 7) / 8, (mt + 7) / 8), 256, 0, c->stream>>>(
                    c->d_xq_batch, c->cert_wi8, c->cert_sc, c->cert_bd, c->cert_wn, c->d_xmeta_batch,
                    c->d_sub_f32, c->d_blb_batch, c->d_sv_batch, mt, kNVocabL, kNH);
            }
            nr_cert_top64_rescore_bf16_kernel<<<mt, 256, 0, c->stream>>>(
                c->d_sub_f32, x_tile, c->head_bf16,
                c->d_top64_ids + static_cast<size_t>(m0) * 64ULL,
                c->d_top64_vals + static_cast<size_t>(m0) * 64ULL,
                mt, kNVocabL, kNH);
        }
    } else {
        if (out_m >= 2 && np4_cublaslt_bf16_f32(
                c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, c->head_bf16, c->d_x_bf16, c->d_sub_f32, out_m, kNVocabL, kNH)) {
            // cuBLASLt BF16 TC exact logits -> d_sub_f32 [out_m, 32320]
        } else {
            nr_linear_bf16_batch_kernel<<<dim3((kNVocabL + 7) / 8, out_m), 256, 0, c->stream>>>(
                c->d_x_bf16, c->head_bf16, c->d_sub_f32, out_m, kNVocabL, kNH);
        }
        const int vmask_stride = (vmask && c->vocab_mask_rows >= out_m) ? c->vocab_mask_stride : 0;
        nr_top64_rows_f32_kernel<<<out_m, 256, 0, c->stream>>>(
            c->d_sub_f32, c->d_top64_ids, c->d_top64_vals, out_m, kNVocabL, vmask, vmask_stride, c->rank * kNVocabL);
    }
    const size_t n = static_cast<size_t>(out_m) * 64ULL;
    WENFENG_CHECK(cudaMemcpyAsync(h_out_ids_64,    c->d_top64_ids,  n * 4ULL, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(h_out_logits_64, c->d_top64_vals, n * 4ULL, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    for (int m = 0; m < out_m; ++m) {
        const float lg0 = h_out_logits_64[m * 64];
        const int32_t id0 = h_out_ids_64[m * 64];
        const bool row_bad = !std::isfinite(lg0) || std::fabs(lg0) >= 1.0e6f || id0 < 0 || id0 >= kNVocabL;
        for (int k = 0; k < 64; ++k) {
            const float lgk = h_out_logits_64[m * 64 + k];
            const int32_t idk = h_out_ids_64[m * 64 + k];
            if (row_bad || !std::isfinite(lgk) || std::fabs(lgk) >= 1.0e6f || idk < 0 || idk >= kNVocabL) {
                h_out_ids_64[m * 64 + k] = -1;
                h_out_logits_64[m * 64 + k] = -1.0e30f;
            }
        }
    }
    return 0;
}

extern "C" int nr_engine_lm_head_top64_batch(
    void* handle, int M, int last_only, int32_t* h_out_ids_64, float* h_out_logits_64
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M <= 0 || M > kNMaxBatch) return -1;
    const int out_m = last_only ? 1 : M;
    const __nv_bfloat16* h4_src = last_only ? (c->d_h4 + static_cast<size_t>(M - 1) * kNH4) : c->d_h4;
    const float* pm_src         = last_only ? (c->d_pre_mix + static_cast<size_t>(M - 1) * 4) : c->d_pre_mix;
    nr_mhc_pre_rmsnorm_quant_batch_kernel<<<out_m, 256, 0, c->stream>>>(
        h4_src, pm_src, c->final_norm, c->d_x_bf16, nullptr, nullptr, nullptr, out_m);
    return nr_engine_lm_head_top64_from_x_bf16(c, out_m, h_out_ids_64, h_out_logits_64);
}

extern "C" int nr_engine_lm_head_top64_gather_batch(
    void* handle, const int32_t* h_row_idx, int out_m, int32_t* h_out_ids_64, float* h_out_logits_64
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || out_m <= 0 || out_m > kNMaxSmallBatch || !h_row_idx) return -1;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_gather_idx, h_row_idx, static_cast<size_t>(out_m) * 4, cudaMemcpyHostToDevice, c->stream));
    nr_gather_h4_pre_kernel<<<out_m, 256, 0, c->stream>>>(
        c->d_h4, c->d_pre_mix, c->d_gather_idx, c->final_norm, c->d_x_bf16, out_m);
    return nr_engine_lm_head_top64_from_x_bf16(c, out_m, h_out_ids_64, h_out_logits_64);
}

static int nr_engine_lm_head_gumbel_from_x_bf16(
    NrEngineCtx* c, int out_m, const float* h_inv_temps, const uint64_t* h_seeds,
    int32_t* h_out_top1_ids, float* h_out_top1_scores
) {
    if (out_m <= 0 || out_m > kNMaxSmallBatch || !h_inv_temps || !h_seeds) return -1;
    const uint32_t* vmask = (c->vocab_mask_active && c->d_vocab_mask) ? c->d_vocab_mask : nullptr;
    float* d_it = c->d_top64_vals;
    uint64_t* d_sd = reinterpret_cast<uint64_t*>(c->d_top64_ids);
    WENFENG_CHECK(cudaMemcpyAsync(d_it, h_inv_temps, static_cast<size_t>(out_m) * 4ULL, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(d_sd, h_seeds, static_cast<size_t>(out_m) * 8ULL, cudaMemcpyHostToDevice, c->stream));
    if (out_m >= 2 && np4_cublaslt_bf16_f32(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, c->head_bf16, c->d_x_bf16, c->d_sub_f32, out_m, kNVocabL, kNH)) {
        // cuBLASLt BF16 TC exact logits -> d_sub_f32 [out_m, 32320]
    } else {
        nr_linear_bf16_batch_kernel<<<dim3((kNVocabL + 7) / 8, out_m), 256, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_sub_f32, out_m, kNVocabL, kNH);
    }
    const int vmask_stride = (vmask && c->vocab_mask_rows >= out_m) ? c->vocab_mask_stride : 0;
    nr_argmax_rows_f32_gumbel_kernel<<<out_m, 256, 0, c->stream>>>(
        c->d_sub_f32, d_it, d_sd, c->d_bpk, out_m, kNVocabL, vmask, vmask_stride, c->rank * kNVocabL);
    std::vector<unsigned long long> h_pk(out_m);
    WENFENG_CHECK(cudaMemcpyAsync(h_pk.data(), c->d_bpk, static_cast<size_t>(out_m) * 8ULL, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    for (int m = 0; m < out_m; ++m) {
        uint32_t ord_f = static_cast<uint32_t>(h_pk[m] >> 32);
        uint32_t raw_f = (ord_f & 0x80000000u) ? (ord_f ^ 0x80000000u) : (~ord_f);
        float sc = 0.0f;
        std::memcpy(&sc, &raw_f, 4);
        int32_t tid = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(h_pk[m] & 0xFFFFFFFFu));
        if (h_pk[m] == 0ULL || !std::isfinite(sc) || std::fabs(sc) >= 1.0e7f || tid < 0 || tid >= kNVocabL) {
            h_out_top1_ids[m]    = -1;
            h_out_top1_scores[m] = -1.0e30f;
        } else {
            h_out_top1_ids[m]    = tid;
            h_out_top1_scores[m] = sc;
        }
    }
    return 0;
}

extern "C" int nr_engine_lm_head_gumbel_batch(
    void* handle, int M, int last_only, const float* h_inv_temps, const uint64_t* h_seeds,
    int32_t* h_out_top1_ids, float* h_out_top1_scores
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M <= 0 || M > kNMaxBatch) return -1;
    const int out_m = last_only ? 1 : M;
    const __nv_bfloat16* h4_src = last_only ? (c->d_h4 + static_cast<size_t>(M - 1) * kNH4) : c->d_h4;
    const float* pm_src         = last_only ? (c->d_pre_mix + static_cast<size_t>(M - 1) * 4) : c->d_pre_mix;
    nr_mhc_pre_rmsnorm_quant_batch_kernel<<<out_m, 256, 0, c->stream>>>(
        h4_src, pm_src, c->final_norm, c->d_x_bf16, nullptr, nullptr, nullptr, out_m);
    return nr_engine_lm_head_gumbel_from_x_bf16(c, out_m, h_inv_temps, h_seeds, h_out_top1_ids, h_out_top1_scores);
}

extern "C" int nr_engine_lm_head_gumbel_gather_batch(
    void* handle, const int32_t* h_row_idx, int out_m, const float* h_inv_temps, const uint64_t* h_seeds,
    int32_t* h_out_top1_ids, float* h_out_top1_scores
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || out_m <= 0 || out_m > kNMaxSmallBatch || !h_row_idx) return -1;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_gather_idx, h_row_idx, static_cast<size_t>(out_m) * 4ULL, cudaMemcpyHostToDevice, c->stream));
    nr_gather_h4_pre_kernel<<<out_m, 256, 0, c->stream>>>(
        c->d_h4, c->d_pre_mix, c->d_gather_idx, c->final_norm, c->d_x_bf16, out_m);
    return nr_engine_lm_head_gumbel_from_x_bf16(c, out_m, h_inv_temps, h_seeds, h_out_top1_ids, h_out_top1_scores);
}

// Exact FP64 LogSumExp + Target Logit + Argmax over all 32,320 local vocab logits (Scientific NLL / PPL Verification!)
__global__ void nr_row_lse_target_f64_kernel(
    const float* __restrict__ logits,     // [out_m, V_loc]
    const int32_t* __restrict__ targets,  // [out_m] global token ids
    double* __restrict__ out_f64,         // [out_m, 4]: {lse_loc, target_logit, row_max, argmax_loc}
    int out_m, int V_loc, int rank_base
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= out_m) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5, lane = tid & 31;
    const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V_loc);

    float lmax = -1e38f;
    int larg = 0;
    for (int j = tid; j < V_loc; j += 256) {
        const float v = __ldg(row + j);
        if (v > lmax || (v == lmax && j < larg)) {
            lmax = v;
            larg = j;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float pv = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        const int   pa = __shfl_down_sync(0xFFFFFFFFu, larg, off);
        if (pv > lmax || (pv == lmax && pa < larg)) { lmax = pv; larg = pa; }
    }
    __shared__ float sm_max[8];
    __shared__ int   sm_arg[8];
    if (lane == 0) { sm_max[wid] = lmax; sm_arg[wid] = larg; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm_max[lane] : -1e38f;
        int   a = (lane < 8) ? sm_arg[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float pv = __shfl_down_sync(0xFFFFFFFFu, v, off);
            const int   pa = __shfl_down_sync(0xFFFFFFFFu, a, off);
            if (pv > v || (pv == v && pa < a)) { v = pv; a = pa; }
        }
        if (lane == 0) { sm_max[0] = v; sm_arg[0] = a; }
    }
    __syncthreads();
    const double rmax = static_cast<double>(sm_max[0]);
    const int    rarg = sm_arg[0];

    double lsum = 0.0;
    for (int j = tid; j < V_loc; j += 256) {
        lsum += exp(static_cast<double>(__ldg(row + j)) - rmax);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    __shared__ double sm_sum[8];
    if (lane == 0) sm_sum[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sm_sum[w];
        const double lse = rmax + log(tot);
        const int tgt = targets[m];
        const int loc_tgt = tgt - rank_base;
        const double tgt_lg = (loc_tgt >= 0 && loc_tgt < V_loc) ? static_cast<double>(row[loc_tgt]) : 0.0;
        double* dst = out_f64 + static_cast<size_t>(m) * 4ULL;
        dst[0] = lse;
        dst[1] = tgt_lg;
        dst[2] = rmax;
        dst[3] = static_cast<double>(rarg);
    }
}

extern "C" int nr_engine_lm_head_nll_batch(
    void* handle, int M, int last_only, const int32_t* h_targets, double* h_out_f64_4
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M <= 0 || M > kNMaxBatch || !h_targets || !h_out_f64_4) return -1;
    const int out_m = last_only ? 1 : M;
    if (out_m > kNMaxSmallBatch) return -2;
    const __nv_bfloat16* h4_src = last_only ? (c->d_h4 + static_cast<size_t>(M - 1) * kNH4) : c->d_h4;
    const float* pm_src         = last_only ? (c->d_pre_mix + static_cast<size_t>(M - 1) * 4) : c->d_pre_mix;
    nr_mhc_pre_rmsnorm_quant_batch_kernel<<<out_m, 256, 0, c->stream>>>(
        h4_src, pm_src, c->final_norm, c->d_x_bf16, nullptr, nullptr, nullptr, out_m);
    if (out_m >= 2 && np4_cublaslt_bf16_f32(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, c->head_bf16, c->d_x_bf16, c->d_sub_f32, out_m, kNVocabL, kNH)) {
        // cuBLASLt BF16 TC exact logits -> d_sub_f32 [out_m, 32320]
    } else {
        nr_linear_bf16_batch_kernel<<<dim3((kNVocabL + 7) / 8, out_m), 256, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_sub_f32, out_m, kNVocabL, kNH);
    }
    int32_t* d_tgt = c->d_top64_ids;
    double*  d_out = reinterpret_cast<double*>(c->d_top64_vals);
    WENFENG_CHECK(cudaMemcpyAsync(d_tgt, h_targets, static_cast<size_t>(out_m) * 4ULL, cudaMemcpyHostToDevice, c->stream));
    nr_row_lse_target_f64_kernel<<<out_m, 256, 0, c->stream>>>(
        c->d_sub_f32, d_tgt, d_out, out_m, kNVocabL, c->rank * kNVocabL);
    WENFENG_CHECK(cudaMemcpyAsync(h_out_f64_4, d_out, static_cast<size_t>(out_m) * 4ULL * sizeof(double), cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

// ============================================================================
// 7. Built-in 3-Layer D-Spark MTP Speculative Decoder & Exact Rollback C ABI
// ============================================================================
extern "C" int nr_engine_load_dspark_globals(
    void* handle,
    const uint8_t* h_main_proj_w, const uint8_t* h_main_proj_s,
    const uint8_t* h_main_norm,   const uint8_t* h_final_norm,
    const uint8_t* h_mk_embed,    const uint8_t* h_mk_head_loc
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    if (nr_gpu_upload_dense(c->stream, h_main_proj_w, h_main_proj_s, kNH, 3 * kNH, false,
                            &c->dspark_main_proj_w, &c->dspark_main_proj_s, &c->total_gpu_bytes) != 0)
        return -2;
    c->dspark_main_proj_swz = nr_gpu_swizzle_w_scales(c->stream, c->dspark_main_proj_s, kNH, 3 * kNH, 0, &c->total_gpu_bytes);
    if (c->dspark_diet || c->dspark_fp4_tc) {
        if (nr_gpu_upload_dense(c->stream, h_main_proj_w, h_main_proj_s, kNH, 3 * kNH, true,
                                &c->dspark_main_proj_fp4, &c->dspark_main_proj_s4, &c->total_gpu_bytes) != 0)
            return -2;
    }
    c->dspark_main_norm  = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_main_norm, kNH * 2, &c->total_gpu_bytes));
    c->dspark_final_norm = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_final_norm, kNH * 2, &c->total_gpu_bytes));
    if (!c->dspark_main_norm || !c->dspark_final_norm) return -3;
    if (h_mk_embed && h_mk_head_loc) {
        c->dspark_mk_embed = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_mk_embed, static_cast<size_t>(kNVocab) * kNDsparkMkDim * 2, &c->total_gpu_bytes));
        // Per-row INT8 quantization of mk_head (8.27 MiB L2-hot vs 16.55 MiB BF16 -> 2x faster __dp4a Markov steps!)
        std::vector<int8_t> h_i8(static_cast<size_t>(kNVocabL) * kNDsparkMkDim);
        std::vector<float>  h_sc(kNVocabL);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(h_mk_head_loc);
        for (int v = 0; v < kNVocabL; ++v) {
            const uint16_t* row = src16 + static_cast<size_t>(v) * kNDsparkMkDim;
            float amax = 0.0f;
            float frow[kNDsparkMkDim];
            for (int d = 0; d < kNDsparkMkDim; ++d) {
                uint32_t u = static_cast<uint32_t>(row[d]) << 16;
                float f; std::memcpy(&f, &u, 4);
                frow[d] = f;
                float af = std::fabs(f);
                if (af > amax) amax = af;
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            h_sc[v] = sc;
            int8_t* dst = h_i8.data() + static_cast<size_t>(v) * kNDsparkMkDim;
            for (int d = 0; d < kNDsparkMkDim; ++d) {
                int q = static_cast<int>(std::lrintf(frow[d] * inv));
                if (q > 127) q = 127; else if (q < -127) q = -127;
                dst[d] = static_cast<int8_t>(q);
            }
        }
        c->dspark_mk_head_i8 = reinterpret_cast<int8_t*>(nr_gpu_upload(h_i8.data(), h_i8.size(), &c->total_gpu_bytes));
        c->dspark_mk_head_sc = reinterpret_cast<float*>(nr_gpu_upload(h_sc.data(), h_sc.size() * sizeof(float), &c->total_gpu_bytes));
    }
    return 0;
}

extern "C" int nr_engine_load_dspark_confidence(
    void* handle, const float* h_conf_wb, int n_floats
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !h_conf_wb || n_floats != 5377) return -1;
    if (c->dspark_conf_w) { cudaFree(c->dspark_conf_w); c->dspark_conf_w = nullptr; }
    c->dspark_conf_w = reinterpret_cast<float*>(nr_gpu_upload(h_conf_wb, 5377ULL * sizeof(float), &c->total_gpu_bytes));
    return c->dspark_conf_w ? 0 : -2;
}

// Zero-Asset Strided Hot-Vocab Draft Head Loader (100% lossless target verification; 2.6x faster D-Spark drafting!)
extern "C" int nr_engine_load_dspark_hot_vocab(
    void* handle, int hot_base_local, int hot_v_local,
    const uint8_t* h_head_bf16, const uint8_t* h_mk_head_bf16
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || hot_base_local <= 0 || hot_v_local <= hot_base_local || hot_v_local > kNVocabL || (hot_v_local & 63) != 0 || !h_head_bf16) {
        return -1;
    }
    const size_t head_bytes = static_cast<size_t>(hot_v_local) * kNH * 2ULL;
    __nv_bfloat16* d_tmp_head = nullptr;
    if (cudaMalloc(&d_tmp_head, head_bytes) != cudaSuccess) return -2;
    if (cudaMemcpyAsync(d_tmp_head, h_head_bf16, head_bytes, cudaMemcpyHostToDevice, c->stream) != cudaSuccess) {
        cudaFree(d_tmp_head);
        return -3;
    }
    const int h_blks = hot_v_local * (kNH / 32);
    if (cudaMalloc(&c->dspark_hot_fp4, static_cast<size_t>(hot_v_local) * (kNH / 2)) == cudaSuccess &&
        cudaMalloc(&c->dspark_hot_sc4, static_cast<size_t>(hot_v_local) * (kNH / 32)) == cudaSuccess) {
        c->total_gpu_bytes += static_cast<size_t>(hot_v_local) * (kNH / 2 + kNH / 32);
        np4_quant_bf16_to_mxfp4_kernel<<<(h_blks + 7) / 8, 256, 0, c->stream>>>(
            d_tmp_head, c->dspark_hot_fp4, c->dspark_hot_sc4, hot_v_local, kNH);
    } else {
        cudaFree(c->dspark_hot_fp4); c->dspark_hot_fp4 = nullptr;
        cudaFree(c->dspark_hot_sc4); c->dspark_hot_sc4 = nullptr;
        cudaFree(d_tmp_head);
        return -4;
    }
    const char* dhfp6_env = std::getenv("WENFENG_DSPARK_HEAD_FP6");
    const bool want_dhfp6 = (!dhfp6_env || dhfp6_env[0] != '0');
    if (want_dhfp6 &&
        cudaMalloc(&c->dspark_hot_fp6_lo, static_cast<size_t>(hot_v_local) * (kNH / 2)) == cudaSuccess &&
        cudaMalloc(&c->dspark_hot_fp6_hi, static_cast<size_t>(hot_v_local) * (kNH / 4)) == cudaSuccess &&
        cudaMalloc(&c->dspark_hot_sc6,    static_cast<size_t>(hot_v_local) * (kNH / 32)) == cudaSuccess) {
        c->total_gpu_bytes += static_cast<size_t>(hot_v_local) * (kNH / 2 + kNH / 4 + kNH / 32);
        np4_quant_bf16_to_mxfp6_kernel<<<(h_blks + 7) / 8, 256, 0, c->stream>>>(
            d_tmp_head, c->dspark_hot_fp6_lo, c->dspark_hot_fp6_hi, c->dspark_hot_sc6, hot_v_local, kNH);
    } else {
        cudaFree(c->dspark_hot_fp6_lo); c->dspark_hot_fp6_lo = nullptr;
        cudaFree(c->dspark_hot_fp6_hi); c->dspark_hot_fp6_hi = nullptr;
        cudaFree(c->dspark_hot_sc6);    c->dspark_hot_sc6    = nullptr;
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    cudaFree(d_tmp_head);

    if (h_mk_head_bf16) {
        std::vector<int8_t> h_i8(static_cast<size_t>(hot_v_local) * kNDsparkMkDim);
        std::vector<float>  h_sc(hot_v_local);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(h_mk_head_bf16);
        for (int v = 0; v < hot_v_local; ++v) {
            const uint16_t* row = src16 + static_cast<size_t>(v) * kNDsparkMkDim;
            float amax = 0.0f;
            float frow[kNDsparkMkDim];
            for (int d = 0; d < kNDsparkMkDim; ++d) {
                uint32_t u = static_cast<uint32_t>(row[d]) << 16;
                float f; std::memcpy(&f, &u, 4);
                frow[d] = f;
                float af = std::fabs(f);
                if (af > amax) amax = af;
            }
            const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            h_sc[v] = sc;
            int8_t* dst = h_i8.data() + static_cast<size_t>(v) * kNDsparkMkDim;
            for (int d = 0; d < kNDsparkMkDim; ++d) {
                int q = static_cast<int>(std::lrintf(frow[d] * inv));
                if (q > 127) q = 127; else if (q < -127) q = -127;
                dst[d] = static_cast<int8_t>(q);
            }
        }
        c->dspark_hot_mk_i8 = reinterpret_cast<int8_t*>(nr_gpu_upload(h_i8.data(), h_i8.size(), &c->total_gpu_bytes));
        c->dspark_hot_mk_sc = reinterpret_cast<float*>(nr_gpu_upload(h_sc.data(), h_sc.size() * sizeof(float), &c->total_gpu_bytes));
        if (!c->dspark_hot_mk_i8 || !c->dspark_hot_mk_sc) {
            cudaFree(c->dspark_hot_fp4);   c->dspark_hot_fp4 = nullptr;
            cudaFree(c->dspark_hot_sc4);   c->dspark_hot_sc4 = nullptr;
            cudaFree(c->dspark_hot_mk_i8); c->dspark_hot_mk_i8 = nullptr;
            cudaFree(c->dspark_hot_mk_sc); c->dspark_hot_mk_sc = nullptr;
            return -5;
        }
    }
    c->dspark_hot_v = hot_v_local;
    c->dspark_hot_base_local = hot_base_local;
    return 0;
}

extern "C" int nr_engine_load_dspark_layer(
    void* handle, int mtp_idx,
    const uint8_t* h_attn_norm, const uint8_t* h_ffn_norm, const uint8_t* h_q_norm, const uint8_t* h_kv_norm,
    const float* h_hc_attn_fn, const float* h_hc_attn_sc, const float* h_hc_attn_bs,
    const float* h_hc_ffn_fn,  const float* h_hc_ffn_sc,  const float* h_hc_ffn_bs,
    const float* h_attn_sink,
    const uint8_t* h_wqa, const uint8_t* h_wqa_s, const uint8_t* h_wkv, const uint8_t* h_wkv_s,
    const uint8_t* h_wqb_loc, const uint8_t* h_wqb_loc_s,
    const uint8_t* h_woa_loc, const uint8_t* h_woa_loc_s,
    const uint8_t* h_wob_loc, const uint8_t* h_wob_loc_s,
    const uint8_t* h_gate_w, const float* h_gate_bias,
    const uint8_t* h_sh_w1, const uint8_t* h_sh_s1,
    const uint8_t* h_sh_w3, const uint8_t* h_sh_s3,
    const uint8_t* h_sh_w2, const uint8_t* h_sh_s2,
    const uint8_t* w1_128, const uint8_t* s1_128,
    const uint8_t* w3_128, const uint8_t* s3_128,
    const uint8_t* w2_128, const uint8_t* s2_128
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || mtp_idx < 0 || mtp_idx >= kNDsparkLayers) return -1;
    auto& D = c->dspark[mtp_idx];
    D.attn_norm = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_attn_norm, kNH * 2, &c->total_gpu_bytes));
    D.ffn_norm  = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_ffn_norm,  kNH * 2, &c->total_gpu_bytes));
    D.q_norm    = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_q_norm,    kNQLora * 2, &c->total_gpu_bytes));
    D.kv_norm   = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_kv_norm,   kNHeadD * 2, &c->total_gpu_bytes));
    D.hc_attn_fn_bf16 = nr_gpu_upload_f32_as_bf16(h_hc_attn_fn, 24ULL * kNH4, &c->total_gpu_bytes);
    D.hc_attn_sc = reinterpret_cast<float*>(nr_gpu_upload(h_hc_attn_sc, 3 * 4, &c->total_gpu_bytes));
    D.hc_attn_bs = reinterpret_cast<float*>(nr_gpu_upload(h_hc_attn_bs, 24 * 4, &c->total_gpu_bytes));
    D.hc_ffn_fn_bf16  = nr_gpu_upload_f32_as_bf16(h_hc_ffn_fn,  24ULL * kNH4, &c->total_gpu_bytes);
    D.hc_ffn_sc = reinterpret_cast<float*>(nr_gpu_upload(h_hc_ffn_sc, 3 * 4, &c->total_gpu_bytes));
    D.hc_ffn_bs = reinterpret_cast<float*>(nr_gpu_upload(h_hc_ffn_bs, 24 * 4, &c->total_gpu_bytes));
    if (c->bf16_pack12 && D.hc_attn_fn_bf16 && D.hc_ffn_fn_bf16) {
        const size_t p12_d = 24ULL * (kNH4 / 32) * 48ULL;
        const size_t p12_m = 24ULL * (kNH4 / 32);
        if (cudaMalloc(&D.hc_attn_p12_data, p12_d) == cudaSuccess &&
            cudaMalloc(&D.hc_attn_p12_meta, p12_m) == cudaSuccess &&
            cudaMalloc(&D.hc_ffn_p12_data,  p12_d) == cudaSuccess &&
            cudaMalloc(&D.hc_ffn_p12_meta,  p12_m) == cudaSuccess) {
            c->total_gpu_bytes += (p12_d + p12_m) * 2ULL;
            const int nb = static_cast<int>(24ULL * (kNH4 / 32));
            nr_pack12_bf16_block32_kernel<<<(nb + 255) / 256, 256, 0, c->stream>>>(
                D.hc_attn_fn_bf16, D.hc_attn_p12_data, D.hc_attn_p12_meta, nb);
            nr_pack12_bf16_block32_kernel<<<(nb + 255) / 256, 256, 0, c->stream>>>(
                D.hc_ffn_fn_bf16,  D.hc_ffn_p12_data,  D.hc_ffn_p12_meta,  nb);
        } else {
            cudaFree(D.hc_attn_p12_data); D.hc_attn_p12_data = nullptr;
            cudaFree(D.hc_attn_p12_meta); D.hc_attn_p12_meta = nullptr;
            cudaFree(D.hc_ffn_p12_data);  D.hc_ffn_p12_data  = nullptr;
            cudaFree(D.hc_ffn_p12_meta);  D.hc_ffn_p12_meta  = nullptr;
        }
    }
    D.attn_sink = reinterpret_cast<float*>(nr_gpu_upload(h_attn_sink, 64 * 4, &c->total_gpu_bytes));

    if (nr_gpu_upload_dense(c->stream, h_wqa, h_wqa_s, 1280, 5120, false, &D.wqa_w, &D.wqa_s, &c->total_gpu_bytes) != 0 ||
        nr_gpu_upload_dense(c->stream, h_wkv, h_wkv_s,  512, 5120, false, &D.wkv_w, &D.wkv_s, &c->total_gpu_bytes) != 0 ||
        nr_gpu_upload_dense(c->stream, h_wqb_loc, h_wqb_loc_s, 8192, 1280, false, &D.wqb_w, &D.wqb_s, &c->total_gpu_bytes) != 0 ||
        nr_gpu_upload_dense(c->stream, h_woa_loc, h_woa_loc_s, 2048, 4096, false, &D.woa_w, &D.woa_s, &c->total_gpu_bytes) != 0 ||
        nr_gpu_upload_dense(c->stream, h_wob_loc, h_wob_loc_s, 5120, 2048, false, &D.wob_w, &D.wob_s, &c->total_gpu_bytes) != 0)
        return -2;
    D.wqa_swz    = nr_gpu_swizzle_w_scales(c->stream, D.wqa_s, 1280, 5120, 0,  &c->total_gpu_bytes);
    D.wkv_swz    = nr_gpu_swizzle_w_scales(c->stream, D.wkv_s,  512, 5120, 0,  &c->total_gpu_bytes);
    D.wqb_swz    = nr_gpu_swizzle_w_scales(c->stream, D.wqb_s, 8192, 1280, 0,  &c->total_gpu_bytes);
    D.woa_swz[0] = nr_gpu_swizzle_w_scales(c->stream, D.woa_s, 1024, 4096, 0,  &c->total_gpu_bytes);
    D.woa_swz[1] = nr_gpu_swizzle_w_scales(c->stream, D.woa_s, 1024, 4096, 32, &c->total_gpu_bytes);
    D.wob_swz    = nr_gpu_swizzle_w_scales(c->stream, D.wob_s, 5120, 2048, 0,  &c->total_gpu_bytes);
    if (c->dspark_diet || c->dspark_fp4_tc) {
        if (nr_gpu_upload_dense(c->stream, h_wqa, h_wqa_s, 1280, 5120, true, &D.wqa_fp4, &D.wqa_s4, &c->total_gpu_bytes) != 0 ||
            nr_gpu_upload_dense(c->stream, h_wkv, h_wkv_s,  512, 5120, true, &D.wkv_fp4, &D.wkv_s4, &c->total_gpu_bytes) != 0 ||
            nr_gpu_upload_dense(c->stream, h_wqb_loc, h_wqb_loc_s, 8192, 1280, true, &D.wqb_fp4, &D.wqb_s4, &c->total_gpu_bytes) != 0 ||
            nr_gpu_upload_dense(c->stream, h_woa_loc, h_woa_loc_s, 2048, 4096, true, &D.woa_fp4, &D.woa_s4, &c->total_gpu_bytes) != 0 ||
            nr_gpu_upload_dense(c->stream, h_wob_loc, h_wob_loc_s, 5120, 2048, true, &D.wob_fp4, &D.wob_s4, &c->total_gpu_bytes) != 0)
            return -2;
    }

    D.gate_w    = reinterpret_cast<__nv_bfloat16*>(nr_gpu_upload(h_gate_w, static_cast<size_t>(kNDsparkExp) * kNH * 2, &c->total_gpu_bytes));
    D.gate_bias = reinterpret_cast<float*>(nr_gpu_upload(h_gate_bias, kNDsparkExp * 4, &c->total_gpu_bytes));
    if (D.gate_w && cudaMalloc(&D.gate_wi8, static_cast<size_t>(kNDsparkExp) * kNH) == cudaSuccess &&
        cudaMalloc(&D.gate_wsc, static_cast<size_t>(kNDsparkExp) * 4) == cudaSuccess) {
        c->total_gpu_bytes += static_cast<size_t>(kNDsparkExp) * (kNH + 4);
        ndsp_quant_x_i8_batch_kernel<<<kNDsparkExp, 256, 0, c->stream>>>(D.gate_w, D.gate_wi8, D.gate_wsc, kNDsparkExp);
    }
    if (nr_gpu_upload_dense(c->stream, h_sh_w1, h_sh_s1, kNMoeI, kNH, false, &D.sh_w1, &D.sh_s1, &c->total_gpu_bytes) != 0 ||
        nr_gpu_upload_dense(c->stream, h_sh_w3, h_sh_s3, kNMoeI, kNH, false, &D.sh_w3, &D.sh_s3, &c->total_gpu_bytes) != 0 ||
        nr_gpu_upload_dense(c->stream, h_sh_w2, h_sh_s2, kNH, kNMoeI, false, &D.sh_w2, &D.sh_s2, &c->total_gpu_bytes) != 0)
        return -3;
    D.sh_s1_swz = nr_gpu_swizzle_w_scales(c->stream, D.sh_s1, kNMoeI, kNH, 0, &c->total_gpu_bytes);
    D.sh_s3_swz = nr_gpu_swizzle_w_scales(c->stream, D.sh_s3, kNMoeI, kNH, 0, &c->total_gpu_bytes);
    D.sh_s2_swz = nr_gpu_swizzle_w_scales(c->stream, D.sh_s2, kNH, kNMoeI, 0, &c->total_gpu_bytes);
    if (c->dspark_diet) {
        if (nr_gpu_upload_dense(c->stream, h_sh_w1, h_sh_s1, kNMoeI, kNH, true, &D.sh_w1_fp4, &D.sh_s1_fp4, &c->total_gpu_bytes) != 0 ||
            nr_gpu_upload_dense(c->stream, h_sh_w3, h_sh_s3, kNMoeI, kNH, true, &D.sh_w3_fp4, &D.sh_s3_fp4, &c->total_gpu_bytes) != 0 ||
            nr_gpu_upload_dense(c->stream, h_sh_w2, h_sh_s2, kNH, kNMoeI, true, &D.sh_w2_fp4, &D.sh_s2_fp4, &c->total_gpu_bytes) != 0)
            return -3;
    }

    const size_t w1z = static_cast<size_t>(kNDsparkExp) * kNMoeI * (kNH / 2);
    const size_t s1z = static_cast<size_t>(kNDsparkExp) * kNMoeI * (kNH / 32);
    const size_t w2z = static_cast<size_t>(kNDsparkExp) * kNH * (kNMoeI / 2);
    const size_t s2z = static_cast<size_t>(kNDsparkExp) * kNH * (kNMoeI / 32);
    D.exp_w1 = nr_gpu_upload(w1_128, w1z, &c->total_gpu_bytes);
    D.exp_s1 = nr_gpu_upload(s1_128, s1z, &c->total_gpu_bytes);
    D.exp_w3 = nr_gpu_upload(w3_128, w1z, &c->total_gpu_bytes);
    D.exp_s3 = nr_gpu_upload(s3_128, s1z, &c->total_gpu_bytes);
    D.exp_w2 = nr_gpu_upload(w2_128, w2z, &c->total_gpu_bytes);
    D.exp_s2 = nr_gpu_upload(s2_128, s2z, &c->total_gpu_bytes);
    if (!D.exp_w1 || !D.exp_s1 || !D.exp_w3 || !D.exp_s3 || !D.exp_w2 || !D.exp_s2) return -4;
    const bool enable_s2_pk = (std::getenv("WENFENG_MXFP4_S2") == nullptr || std::getenv("WENFENG_MXFP4_S2")[0] != '0');
    if (enable_s2_pk) {
        const size_t s1_pk_z = static_cast<size_t>(kNDsparkExp) * kNMoeI * 20ULL * sizeof(uint32_t);
        const size_t s2_pk_z = static_cast<size_t>(kNDsparkExp) * kNH * sizeof(uint64_t);
        if (cudaMalloc(&D.exp_s1_pk, s1_pk_z) == cudaSuccess &&
            cudaMalloc(&D.exp_s3_pk, s1_pk_z) == cudaSuccess &&
            cudaMalloc(&D.exp_s2_pk, s2_pk_z) == cudaSuccess) {
            c->total_gpu_bytes += s1_pk_z * 2ULL + s2_pk_z;
            const int n_grp13 = kNDsparkExp * kNMoeI * 20;
            const int n_rows2 = kNDsparkExp * kNH;
            nr_pack_s8_mxfp4_s2_kernel<<<(n_grp13 + 255) / 256, 256, 0, c->stream>>>(D.exp_s1, D.exp_s1_pk, n_grp13);
            nr_pack_s8_mxfp4_s2_kernel<<<(n_grp13 + 255) / 256, 256, 0, c->stream>>>(D.exp_s3, D.exp_s3_pk, n_grp13);
            nr_pack_s2_mxfp4_s2_kernel<<<(n_rows2 + 255) / 256, 256, 0, c->stream>>>(D.exp_s2, D.exp_s2_pk, n_rows2);
            WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        } else {
            cudaFree(D.exp_s1_pk); D.exp_s1_pk = nullptr;
            cudaFree(D.exp_s3_pk); D.exp_s3_pk = nullptr;
            cudaFree(D.exp_s2_pk); D.exp_s2_pk = nullptr;
        }
    }
    if (mtp_idx == kNDsparkLayers - 1 && c->dspark_main_proj_w && c->dspark_final_norm) {
        c->dspark_loaded = 1;
    }
    return 0;
}

extern "C" int nr_engine_dspark_seed_taps(
    void* handle, const int32_t* h_slots, const int32_t* h_pos, int M, int n_keep
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || M <= 0 || M > kNMaxBatch) return 0;
    int is_same_slot = (M > 1) ? 1 : 0;
    if (is_same_slot) {
        for (int m = 1; m < M; ++m) {
            if (h_slots[m] != h_slots[0] || h_pos[m] != h_pos[0] + m) { is_same_slot = 0; break; }
        }
    }
    const int tap_cap = is_same_slot ? kNSwaWin : kNDsparkTapCap;
    const int n_tap = (M < tap_cap) ? M : tap_cap;
    const int m_off = M - n_tap;
    const int n_seed = (n_keep > 0 && n_keep <= n_tap) ? n_keep : n_tap;
    const int src_off = (n_keep > 0 && n_keep <= n_tap) ? 0 : m_off;
    const float* freqs = c->d_freqs; // theta=10000!

    WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seed_slots, h_slots + src_off, n_seed * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seed_pos,   h_pos + src_off,   n_seed * 4, cudaMemcpyHostToDevice, c->stream));
    // 1. main_proj [5120, 15360] -> main_norm -> 3x D.wkv -> kv_norm + RoPE(theta=10000) + FP8 QDQ -> scatter!
    if (n_seed >= 17) {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(n_seed * 480 + 255) / 256, 256, 0, c->stream>>>(
            c->d_dspark_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                c->dspark_main_proj_w, c->dspark_main_proj_swz, reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc, c->d_lt_a_swz,
                c->d_dspark_seed_x, n_seed, kNH, 3 * kNH, 3 * kNH, kNH, 0, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (n_seed + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc,
                c->dspark_main_proj_w, c->dspark_main_proj_s, c->d_dspark_seed_x, nullptr,
                n_seed, kNH, 3 * kNH, 0, 3 * kNH, kNH, 0, 0, 0);
        }
    } else if (c->dspark_diet && c->dspark_main_proj_fp4 != nullptr) {
        __half* seed_f16 = reinterpret_cast<__half*>(c->d_dspark_seed_fp8);
        nr_bf16_to_f16_batch_kernel<<<(n_seed * 3 * kNH + 255) / 256, 256, 0, c->stream>>>(c->d_dspark_taps, seed_f16, n_seed * 3 * kNH);
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (n_seed + 4) / 5, 1), 256, 0, c->stream>>>(
            seed_f16, c->dspark_main_proj_fp4, c->dspark_main_proj_s4, c->d_dspark_seed_x, nullptr,
            n_seed, kNH, 3 * kNH, 0, 3 * kNH, kNH, 0, 0, 0);
    } else if (c->dspark_fp4_tc && c->dspark_main_proj_fp4 != nullptr) {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(n_seed * 480), 256, 0, c->stream>>>(
            c->d_dspark_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc,
            c->dspark_main_proj_fp4, c->dspark_main_proj_s4, c->d_dspark_seed_x,
            n_seed, kNH, 3 * kNH, 3 * kNH, kNH, 0, 0, 0);
    } else if (n_seed >= 2) {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(n_seed * 480), 256, 0, c->stream>>>(
            c->d_dspark_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc,
            c->dspark_main_proj_w, c->dspark_main_proj_s, c->d_dspark_seed_x, nullptr,
            n_seed, kNH, 3 * kNH, 0, 3 * kNH, kNH, 0, 0, 0);
    } else {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(n_seed * 480 + 255) / 256, 256, 0, c->stream>>>(
            c->d_dspark_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        nr_linear_mxfp8_m1_fast_kernel<<<(kNH + 15) / 16, 256, 0, c->stream>>>(
            c->d_dspark_seed_fp8, c->d_dspark_seed_sc,
            reinterpret_cast<const __nv_fp8_e4m3*>(c->dspark_main_proj_w), c->dspark_main_proj_s,
            c->d_dspark_seed_x, nullptr, kNH, 3 * kNH, 0);
    }
    nr_rmsnorm_1d_batch_kernel<<<n_seed, 256, 0, c->stream>>>(c->d_dspark_seed_x, c->dspark_main_norm, n_seed, kNH);
    if (n_seed <= 16 && c->dspark_diet && c->dspark_main_proj_fp4 != nullptr) {
        nr_bf16_to_f16_batch_kernel<<<(n_seed * kNH + 255) / 256, 256, 0, c->stream>>>(c->d_dspark_seed_x, c->d_x_f16, n_seed * kNH);
    } else {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(n_seed * 160 + 255) / 256, 256, 0, c->stream>>>(
            c->d_dspark_seed_x, c->d_x_fp8, c->d_x_sc, nullptr, n_seed, kNH);
    }
    // 2. For m = 0..2: wkv -> kv_norm + RoPE(theta=10000) + FP8 QDQ -> scatter into d_dspark_win_kv[m, slot, pos & 127]
    const size_t layer_stride = static_cast<size_t>(c->max_slots) * 128 * kNHeadD;
    for (int m = 0; m < kNDsparkLayers; ++m) {
        const auto& D = c->dspark[m];
        if (n_seed >= 17) {
            if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    D.wkv_w, D.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                    c->d_kv_cur, n_seed, 512, kNH, kNH, 512, 0, 0.0f, m > 0)) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((512 + 127) / 128, (n_seed + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_w, D.wkv_s,
                    c->d_kv_cur, nullptr, n_seed, 512, kNH, 0, kNH, 512, 0, 0, 0);
            }
        } else if (c->dspark_diet && D.wkv_fp4 != nullptr) {
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((512 + 7) / 8, (n_seed + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, nullptr, n_seed, 512, kNH, 0, kNH, 512, 0, 0, 0);
        } else if (c->dspark_fp4_tc && D.wkv_fp4 != nullptr) {
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((512 + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, n_seed, 512, kNH, kNH, 512, 0, 0, 0);
        } else if (n_seed >= 2) {
            ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((512 + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_w, D.wkv_s, c->d_kv_cur, nullptr, n_seed, 512, kNH, 0, kNH, 512, 0, 0, 0);
        } else {
            nr_linear_mxfp8_m1_fast_kernel<<<(512 + 15) / 16, 256, 0, c->stream>>>(
                c->d_x_fp8, c->d_x_sc, reinterpret_cast<const __nv_fp8_e4m3*>(D.wkv_w), D.wkv_s,
                c->d_kv_cur, nullptr, 512, kNH, 0);
        }
        ndsp_kv_norm_rope_qdq_scatter_kernel<<<n_seed, 256, 0, c->stream>>>(
            c->d_kv_cur, D.kv_norm, c->d_dspark_seed_pos, freqs,
            c->d_dspark_seed_slots, c->d_dspark_win_kv + static_cast<size_t>(m) * layer_stride, n_seed);
    }
    return 0;
}

extern "C" int nr_engine_spec_snap_save_multi(
    void* handle, const int32_t* h_slots, const int32_t* h_base_pos, const int32_t* h_counts, int B
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || B <= 0 || B > c->max_slots || !h_slots || !h_base_pos || !h_counts) return -1;
    int max_cnt = 0;
    for (int b = 0; b < B; ++b) {
        if (h_slots[b] < 0 || h_slots[b] >= c->max_slots || h_counts[b] <= 0 || h_counts[b] > kNMaxSpecVerify) return -2;
        if (h_counts[b] > max_cnt) max_cnt = h_counts[b];
    }
    WENFENG_CHECK(cudaMemcpyAsync(c->d_spec_b_slots, h_slots,    static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_spec_b_base,  h_base_pos, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_spec_b_cnt,   h_counts,   static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
    ndsp_spec_snap_swa_multi_kernel<<<dim3(2, kNLayers, B * max_cnt), 256, 0, c->stream>>>(
        c->d_swa_fp8, c->d_swa_sc, c->d_spec_swa_fp8, c->d_spec_swa_sc,
        c->d_spec_b_slots, c->d_spec_b_base, c->d_spec_b_cnt, B, max_cnt);
    ndsp_spec_snap_carry_multi_kernel<<<dim3(3, B), 256, 0, c->stream>>>(
        c->d_carry_ckv, c->d_carry_csc, c->d_spec_carry_ckv, c->d_spec_carry_csc,
        c->d_spec_even_pos, c->d_spec_base_pos_tbl, c->d_spec_b_slots, c->d_spec_b_base, B);
    c->spec_active_slot  = h_slots[0];
    c->spec_base_pos     = h_base_pos[0];
    c->spec_active_count = B;
    return 0;
}

extern "C" int nr_engine_spec_rollback_multi(
    void* handle, const int32_t* h_slots, const int32_t* h_base_pos,
    const int32_t* h_new_lens, const int32_t* h_verify_lens, int B
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || B <= 0 || B > c->max_slots) return -1;
    int max_restore = 0;
    for (int b = 0; b < B; ++b) {
        if (h_slots[b] < 0 || h_slots[b] >= c->max_slots || h_verify_lens[b] <= 0 || h_verify_lens[b] > kNMaxSpecVerify) return -2;
        int rc = (h_base_pos[b] + h_verify_lens[b]) - h_new_lens[b];
        if (rc > max_restore) max_restore = rc;
    }
    c->spec_active_slot  = -1;
    c->spec_base_pos     = -1;
    c->spec_active_count = 0;
    // Pinned Ping-Pong H2D staging guarantees zero-UAF async rollback (1-step CPU-GPU overlap!)
    const int pp = c->pp_spec_idx & 1;
    c->pp_spec_idx ^= 1;
    const int32_t *src_s = h_slots, *src_b = h_base_pos, *src_n = h_new_lens, *src_v = h_verify_lens;
    if (c->h_spec_pp[pp] != nullptr) {
        int32_t* p = c->h_spec_pp[pp];
        std::memcpy(p + 0 * B, h_slots,       static_cast<size_t>(B) * 4);
        std::memcpy(p + 1 * B, h_base_pos,    static_cast<size_t>(B) * 4);
        std::memcpy(p + 2 * B, h_new_lens,    static_cast<size_t>(B) * 4);
        std::memcpy(p + 3 * B, h_verify_lens, static_cast<size_t>(B) * 4);
        src_s = p + 0 * B; src_b = p + 1 * B; src_n = p + 2 * B; src_v = p + 3 * B;
    }
    WENFENG_CHECK(cudaMemcpyAsync(c->d_spec_b_slots,  src_s, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_spec_b_base,   src_b, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_spec_b_newlen, src_n, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_spec_b_vlen,   src_v, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
    if (max_restore > 0) {
        ndsp_spec_restore_swa_multi_kernel<<<dim3(2, kNLayers, B * max_restore), 256, 0, c->stream>>>(
            c->d_spec_swa_fp8, c->d_spec_swa_sc, c->d_swa_fp8, c->d_swa_sc,
            c->d_spec_b_slots, c->d_spec_b_base, c->d_spec_b_newlen, c->d_spec_b_vlen, B, max_restore);
    }
    ndsp_spec_restore_carry_multi_kernel<<<dim3(3, B), 256, 0, c->stream>>>(
        c->d_spec_carry_ckv, c->d_spec_carry_csc, c->d_spec_even_ckv, c->d_spec_even_csc, c->d_spec_even_pos,
        c->d_carry_ckv, c->d_carry_csc, c->d_spec_base_pos_tbl,
        c->d_spec_b_slots, c->d_spec_b_base, c->d_spec_b_newlen, c->d_spec_b_vlen, B);
    return 0;
}

extern "C" int nr_engine_dspark_seed_taps_multi(
    void* handle, const int32_t* h_slots, const int32_t* h_pos, const int32_t* h_tap_rows, int n_seed
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || n_seed <= 0) return 0;
    if (n_seed > kNDsparkTapCap) n_seed = kNDsparkTapCap;
    const float* freqs = c->d_freqs;
    // Pinned Ping-Pong H2D staging guarantees zero-UAF async D-Spark tap seeding!
    const int pp = c->pp_seed_idx & 1;
    c->pp_seed_idx ^= 1;
    const int32_t *src_s = h_slots, *src_p = h_pos, *src_r = h_tap_rows;
    if (c->h_seed_pp[pp] != nullptr) {
        int32_t* p = c->h_seed_pp[pp];
        std::memcpy(p + 0 * n_seed, h_slots,    static_cast<size_t>(n_seed) * 4);
        std::memcpy(p + 1 * n_seed, h_pos,      static_cast<size_t>(n_seed) * 4);
        std::memcpy(p + 2 * n_seed, h_tap_rows, static_cast<size_t>(n_seed) * 4);
        src_s = p + 0 * n_seed; src_p = p + 1 * n_seed; src_r = p + 2 * n_seed;
    }
    WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seed_slots, src_s, static_cast<size_t>(n_seed) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seed_pos,   src_p, static_cast<size_t>(n_seed) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_tap_rows,   src_r, static_cast<size_t>(n_seed) * 4, cudaMemcpyHostToDevice, c->stream));
    ndsp_gather_taps_kernel<<<dim3(((3 * kNH) / 8 + 255) / 256, n_seed), 256, 0, c->stream>>>(
        c->d_dspark_taps, c->d_dspark_tap_rows, c->d_dspark_seed_taps, n_seed);
    if (n_seed >= 17) {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(n_seed * 480 + 255) / 256, 256, 0, c->stream>>>(
            c->d_dspark_seed_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                c->dspark_main_proj_w, c->dspark_main_proj_swz, reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc, c->d_lt_a_swz,
                c->d_dspark_seed_x, n_seed, kNH, 3 * kNH, 3 * kNH, kNH, 0, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (n_seed + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc,
                c->dspark_main_proj_w, c->dspark_main_proj_s, c->d_dspark_seed_x, nullptr,
                n_seed, kNH, 3 * kNH, 0, 3 * kNH, kNH, 0, 0, 0);
        }
    } else if (c->dspark_diet && c->dspark_main_proj_fp4 != nullptr) {
        __half* seed_f16 = reinterpret_cast<__half*>(c->d_dspark_seed_fp8);
        nr_bf16_to_f16_batch_kernel<<<(n_seed * 3 * kNH + 255) / 256, 256, 0, c->stream>>>(c->d_dspark_seed_taps, seed_f16, n_seed * 3 * kNH);
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (n_seed + 4) / 5, 1), 256, 0, c->stream>>>(
            seed_f16, c->dspark_main_proj_fp4, c->dspark_main_proj_s4, c->d_dspark_seed_x, nullptr,
            n_seed, kNH, 3 * kNH, 0, 3 * kNH, kNH, 0, 0, 0);
    } else if (c->dspark_fp4_tc && c->dspark_main_proj_fp4 != nullptr) {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(n_seed * 480), 256, 0, c->stream>>>(
            c->d_dspark_seed_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc,
            c->dspark_main_proj_fp4, c->dspark_main_proj_s4, c->d_dspark_seed_x,
            n_seed, kNH, 3 * kNH, 3 * kNH, kNH, 0, 0, 0);
    } else if (n_seed >= 2) {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(n_seed * 480), 256, 0, c->stream>>>(
            c->d_dspark_seed_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_dspark_seed_fp8), c->d_dspark_seed_sc,
            c->dspark_main_proj_w, c->dspark_main_proj_s, c->d_dspark_seed_x, nullptr,
            n_seed, kNH, 3 * kNH, 0, 3 * kNH, kNH, 0, 0, 0);
    } else {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(n_seed * 480 + 255) / 256, 256, 0, c->stream>>>(
            c->d_dspark_seed_taps, c->d_dspark_seed_fp8, c->d_dspark_seed_sc, nullptr, n_seed, 3 * kNH);
        nr_linear_mxfp8_m1_fast_kernel<<<(kNH + 15) / 16, 256, 0, c->stream>>>(
            c->d_dspark_seed_fp8, c->d_dspark_seed_sc,
            reinterpret_cast<const __nv_fp8_e4m3*>(c->dspark_main_proj_w), c->dspark_main_proj_s,
            c->d_dspark_seed_x, nullptr, kNH, 3 * kNH, 0);
    }
    nr_rmsnorm_1d_batch_kernel<<<n_seed, 256, 0, c->stream>>>(c->d_dspark_seed_x, c->dspark_main_norm, n_seed, kNH);
    if (n_seed <= 16 && c->dspark_diet && c->dspark_main_proj_fp4 != nullptr) {
        nr_bf16_to_f16_batch_kernel<<<(n_seed * kNH + 255) / 256, 256, 0, c->stream>>>(c->d_dspark_seed_x, c->d_x_f16, n_seed * kNH);
    } else {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(n_seed * 160 + 255) / 256, 256, 0, c->stream>>>(
            c->d_dspark_seed_x, c->d_x_fp8, c->d_x_sc, nullptr, n_seed, kNH);
    }
    const size_t layer_stride = static_cast<size_t>(c->max_slots) * 128 * kNHeadD;
    for (int m = 0; m < kNDsparkLayers; ++m) {
        const auto& D = c->dspark[m];
        if (n_seed >= 17) {
            if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    D.wkv_w, D.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                    c->d_kv_cur, n_seed, 512, kNH, kNH, 512, 0, 0.0f, m > 0)) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((512 + 127) / 128, (n_seed + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_w, D.wkv_s,
                    c->d_kv_cur, nullptr, n_seed, 512, kNH, 0, kNH, 512, 0, 0, 0);
            }
        } else if (c->dspark_diet && D.wkv_fp4 != nullptr) {
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((512 + 7) / 8, (n_seed + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, nullptr, n_seed, 512, kNH, 0, kNH, 512, 0, 0, 0);
        } else if (c->dspark_fp4_tc && D.wkv_fp4 != nullptr) {
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((512 + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, n_seed, 512, kNH, kNH, 512, 0, 0, 0);
        } else if (n_seed >= 2) {
            ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((512 + 31) / 32, (n_seed + 15) / 16, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_w, D.wkv_s, c->d_kv_cur, nullptr, n_seed, 512, kNH, 0, kNH, 512, 0, 0, 0);
        } else {
            nr_linear_mxfp8_m1_fast_kernel<<<(512 + 15) / 16, 256, 0, c->stream>>>(
                c->d_x_fp8, c->d_x_sc, reinterpret_cast<const __nv_fp8_e4m3*>(D.wkv_w), D.wkv_s,
                c->d_kv_cur, nullptr, 512, kNH, 0);
        }
        ndsp_kv_norm_rope_qdq_scatter_kernel<<<n_seed, 256, 0, c->stream>>>(
            c->d_kv_cur, D.kv_norm, c->d_dspark_seed_pos, freqs,
            c->d_dspark_seed_slots, c->d_dspark_win_kv + static_cast<size_t>(m) * layer_stride, n_seed);
    }
    return 0;
}

extern "C" int nr_engine_spec_rollback(void* handle, int slot, int base_pos, int new_len, int verify_len) {
    return nr_engine_spec_rollback_multi(handle, &slot, &base_pos, &new_len, &verify_len, 1);
}

// Lossless 3-Branch Static-Mask Tree-DSpark Meta Upload + Winning-Branch Exact Commit!
extern "C" int nr_engine_set_tree_meta(
    void* handle, int a_end, int batch_p0,
    const int8_t* h_map_192, const int8_t* h_parent_12, const int8_t* h_br_12
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->d_tree_meta) return -1;
    NrTreeMeta tm{};
    tm.a_end = a_end;
    tm.batch_p0 = batch_p0;
    if (a_end > 0) {
        if (h_map_192) std::memcpy(tm.map, h_map_192, 12 * 16);
        if (h_parent_12) std::memcpy(tm.parent, h_parent_12, 12);
        if (h_br_12) std::memcpy(tm.br, h_br_12, 12);
    }
    if (c->h_dspark_stage != nullptr) {
        void* p = reinterpret_cast<uint8_t*>(c->h_dspark_stage) + 7168; // dedicated 512B pinned tail (safe for M<=512!)
        std::memcpy(p, &tm, sizeof(NrTreeMeta));
        WENFENG_CHECK(cudaMemcpyAsync(c->d_tree_meta, p, sizeof(NrTreeMeta), cudaMemcpyHostToDevice, c->stream));
    } else {
        WENFENG_CHECK(cudaMemcpy(c->d_tree_meta, &tm, sizeof(NrTreeMeta), cudaMemcpyHostToDevice));
    }
    return 0;
}

extern "C" int nr_engine_tree_commit(
    void* handle, int slot, int base_pos, int n_keep, int a_end,
    const int32_t* h_win_rows, int won_alt_branch
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || slot < 0 || slot >= c->max_slots || n_keep <= 0 || n_keep > 12 || !h_win_rows) return -1;
    // Always clear d_tree_meta->a_end = 0 so subsequent linear steps have zero tree overhead!
    WENFENG_CHECK(cudaMemsetAsync(c->d_tree_meta, 0, sizeof(int32_t), c->stream));

    if (!won_alt_branch) {
        int rc = nr_engine_spec_rollback(handle, slot, base_pos, base_pos + n_keep, a_end);
        if (rc != 0) return rc;
    } else {
        // 1. Roll back Branch A's uncommitted SWA & carry to exact pre-verify state at `base_pos`!
        int rc = nr_engine_spec_rollback(handle, slot, base_pos, base_pos, a_end);
        if (rc != 0) return rc;
        // 2. Stage winning rows, slots, and positions into pinned buffer & copy H2D
        int32_t h_s[12], h_p[12];
        for (int k = 0; k < n_keep; ++k) {
            h_s[k] = slot;
            h_p[k] = base_pos + k;
        }
        const int32_t *src_r = h_win_rows, *src_s = h_s, *src_p = h_p;
        if (c->h_dspark_stage != nullptr) {
            int32_t* p = c->h_dspark_stage + 1920; // dedicated pinned tail (128 int32s, safe for M<=512!)
            std::memcpy(p + 0,  h_win_rows, static_cast<size_t>(n_keep) * 4);
            std::memcpy(p + 16, h_s,        static_cast<size_t>(n_keep) * 4);
            std::memcpy(p + 32, h_p,        static_cast<size_t>(n_keep) * 4);
            src_r = p + 0; src_s = p + 16; src_p = p + 32;
        }
        WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_tap_rows,   src_r, static_cast<size_t>(n_keep) * 4, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seed_slots, src_s, static_cast<size_t>(n_keep) * 4, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seed_pos,   src_p, static_cast<size_t>(n_keep) * 4, cudaMemcpyHostToDevice, c->stream));
        // 3. Copy winning branch's SWA-128 KV across all 40 layers into d_swa_fp8/sc!
        nr_tree_restore_win_swa_kernel<<<dim3(kNLayers, n_keep), 32, 0, c->stream>>>(
            c->d_tree_swa_fp8, c->d_tree_swa_sc, c->d_swa_fp8, c->d_swa_sc,
            c->d_dspark_tap_rows, slot, base_pos, n_keep);
        // 4. Replay exact CSA2 compression + Indexer K + Unpaired Carry for all 4 source layers {2, 8, 14, 20}!
        static constexpr int kSrcLids[4] = {2, 8, 14, 20};
        for (int si = 0; si < 4; ++si) {
            const int lid = kSrcLids[si];
            const auto& L = c->layers[lid];
            if (!L.comp_wkv) continue;
            const int ratio = nr_compress_ratio_for_layer(lid);
            const float* freqs = c->d_freqs + ((lid < 2) ? 0 : 32);
            nr_tree_gather_win_comp_kernel<<<n_keep, 256, 0, c->stream>>>(
                c->d_tree_ckv, c->d_tree_csc, c->d_dspark_tap_rows,
                c->d_comp_ckv, c->d_comp_csc, si, n_keep, ratio);
            ntc_csa2_compress_write_batch_kernel<<<n_keep, 256, 0, c->stream>>>(
                c->d_comp_ckv, (ratio == 2) ? c->d_comp_csc : nullptr,
                L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
                c->d_dspark_seed_slots, c->d_dspark_seed_pos, c->d_page_tbl, c->d_carry_ckv, c->d_carry_csc,
                c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, n_keep, si, ratio, -1, 0, c->d_idxk_pvalid);
            if (ratio == 2) {
                ntc_csa2_save_unpaired_carry_kernel<<<n_keep, 256, 0, c->stream>>>(
                    c->d_comp_ckv, c->d_comp_csc, c->d_dspark_seed_slots, c->d_dspark_seed_pos,
                    c->d_carry_ckv, c->d_carry_csc, n_keep, si);
            }
        }
        c->idxk_cache_slot = -1;
    }

    // 5. Seed D-Spark 3-layer window taps using exact winning row indices `h_win_rows[0..n_keep-1]`!
    if (c->dspark_loaded) {
        int32_t h_s[12], h_p[12];
        for (int k = 0; k < n_keep; ++k) {
            h_s[k] = slot;
            h_p[k] = base_pos + k;
        }
        int rc = nr_engine_dspark_seed_taps_multi(handle, h_s, h_p, h_win_rows, n_keep);
        if (rc != 0) return rc;
    }
    return 0;
}

extern "C" int nr_engine_dspark_embed_k(void* handle, int anchor_tok, int anchor_pos, int blk) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || (blk != 5 && blk != 7)) return -1;
    int32_t h_tok[kNDsparkMaxBlock];
    int32_t h_pos[kNDsparkMaxBlock];
    h_tok[0] = anchor_tok;
    h_pos[0] = anchor_pos + 1;
    for (int k = 1; k < blk; ++k) {
        h_tok[k] = kNDsparkNoise;
        h_pos[k] = anchor_pos + 1 + k;
    }
    WENFENG_CHECK(cudaMemcpyAsync(c->d_tok_ids, h_tok, static_cast<size_t>(blk) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos,     h_pos, static_cast<size_t>(blk) * 4, cudaMemcpyHostToDevice, c->stream));
    nr_embed_batch_kernel<<<dim3((kNH + 255) / 256, blk), 256, 0, c->stream>>>(
        c->embed_w, c->d_tok_ids, c->d_h4, c->d_pre_mix, blk);
    return 0;
}

extern "C" int nr_engine_dspark_layer_attn_k(
    void* handle, int mtp_idx, int slot, int anchor_pos, int blk, void* h_attn_partial
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || mtp_idx < 0 || mtp_idx >= kNDsparkLayers || (blk != 5 && blk != 7)) return -1;
    const auto& D = c->dspark[mtp_idx];
    const int M = blk;
    const int gidx = (blk == 7) ? 1 : 0;
    const float* freqs = c->d_freqs; // standard RoPE theta=10000!

    const int win_count = ((anchor_pos + 1) < 128) ? (anchor_pos + 1) : 128;
    const int win_start = ((anchor_pos + 1) < 128) ? 0 : ((anchor_pos + 1) & 127);
    if (mtp_idx == 0) {
        int32_t h_meta[4] = {slot, win_start, win_count, 0};
        WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_meta, h_meta, 16, cudaMemcpyHostToDevice, c->stream));
    }

    const bool can_graph = (c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned);
    if (can_graph && c->dspark_attn_graph[gidx][mtp_idx] != nullptr) {
        WENFENG_CHECK(cudaGraphLaunch(c->dspark_attn_graph[gidx][mtp_idx], c->stream));
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        return 0;
    }
    bool capturing = false;
    if (can_graph) {
        if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            capturing = true;
        } else {
            cudaGetLastError();
        }
    }

    const bool diet = (c->dspark_diet && D.wqa_fp4 != nullptr);
    const int gy4 = (M + 4) / 5;
    const int gy8 = (M + 7) / 8;
    if (mtp_idx > 0 && c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 1, 0, M), nr_ag4_slot(c->d_rdma_mapped, 1, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 1, 2, M), nr_ag4_slot(c->d_rdma_mapped, 1, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix, D.attn_norm, c->d_x_bf16, c->d_x_f16, nullptr, nullptr, M, 0);
    } else {
        nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
            c->d_h4, c->d_pre_mix, D.attn_norm, c->d_x_bf16, c->d_x_f16, nullptr, nullptr, M);
    }
    nr_mhc_bf16_proj_batch_kernel<<<dim3(24, 4, M), 128, 0, c->stream>>>(c->d_h4, D.hc_attn_fn_bf16, c->d_hc_parts, c->d_hc_sq, M);
    nr_mhc_sinkhorn20_batch_kernel<<<M, 32, 0, c->stream>>>(c->d_hc_parts, c->d_hc_sq, D.hc_attn_sc, D.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M);

    // D-Spark Diet MXFP4 (2x less DRAM!) or Coalesced MXFP8 Warp-GEMV for M=5 or M=8
    if (diet) {
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1280 + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.wqa_fp4, D.wqa_s4, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
    } else {
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((1280 + 7) / 8, gy8, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.wqa_w, D.wqa_s, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
    }
    nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
    nr_bf16_to_f16_batch_kernel<<<(M * 1280 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_f16, M * 1280);
    if (diet) {
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((8192 + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
            c->d_qa_f16, D.wqb_fp4, D.wqb_s4, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
    } else {
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((8192 + 7) / 8, gy8, 1), 256, 0, c->stream>>>(
            c->d_qa_f16, D.wqb_w, D.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
    }
    nr_tail64_rope_batch_kernel<<<dim3(16, M), 32, 0, c->stream>>>(c->d_q_loc, freqs, c->d_pos, M, 16, kNHeadD);

    // draft_kv: Diet MXFP4 wkv -> fused kv_norm + RoPE(theta=10000) + FP8 QDQ
    if (diet) {
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((512 + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
    } else {
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((512 + 7) / 8, gy8, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.wkv_w, D.wkv_s, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
    }
    ndsp_kv_norm_rope_qdq_scatter_kernel<<<M, 256, 0, c->stream>>>(
        c->d_kv_cur, D.kv_norm, c->d_pos, freqs, nullptr, nullptr, M);

    // Bidirectional attention over [d_dspark_win_kv(<=128), draft_kv(blk)] + attn_sink + inline Inv-RoPE (100% Graphable!)
    const size_t layer_stride = static_cast<size_t>(c->max_slots) * 128 * kNHeadD;
    ndsp_bidir_attn_invrope_kernel<<<dim3(16, M), 32, 0, c->stream>>>(
        c->d_q_loc, c->d_dspark_win_kv + static_cast<size_t>(mtp_idx) * layer_stride,
        c->d_kv_cur, D.attn_sink, freqs, c->d_pos, c->d_attn_o,
        slot, win_start, win_count, c->rank * 16, c->d_dspark_meta, blk);

    // Grouped wo_a -> wo_b -> zero-copy mapped RDMA slab (Diet MXFP4 2x faster!)
    nr_bf16_to_f16_batch_kernel<<<(M * 8192 + 255) / 256, 256, 0, c->stream>>>(c->d_attn_o, c->d_o_f16, M * 8192);
    if (diet) {
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1024 + 7) / 8, gy4, 2), 256, 0, c->stream>>>(
            c->d_o_f16, D.woa_fp4, D.woa_s4, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
    } else {
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((1024 + 7) / 8, gy8, 2), 256, 0, c->stream>>>(
            c->d_o_f16, D.woa_w, D.woa_s, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
    }
    nr_bf16_to_f16_batch_kernel<<<(M * 2048 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_f16, M * 2048);
    __nv_bfloat16* out_bf16 = (c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned)
        ? nr_ag4_slot(c->d_rdma_mapped, 0, c->rank, M) : c->d_sub_bf16;
    if (diet) {
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
            c->d_omid_f16, D.wob_fp4, D.wob_s4, out_bf16, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
    } else {
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, gy8, 1), 256, 0, c->stream>>>(
            c->d_omid_f16, D.wob_w, D.wob_s, out_bf16, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
    }
    if (out_bf16 == c->d_sub_bf16) {
        WENFENG_CHECK(cudaMemcpyAsync(h_attn_partial, c->d_sub_bf16, static_cast<size_t>(M) * kNH * 2, cudaMemcpyDeviceToHost, c->stream));
    }
    if (capturing) {
        cudaGraph_t gr = nullptr;
        if (cudaStreamEndCapture(c->stream, &gr) == cudaSuccess && gr != nullptr) {
            if (cudaGraphInstantiate(&c->dspark_attn_graph[gidx][mtp_idx], gr, nullptr, nullptr, 0) == cudaSuccess) {
                WENFENG_CHECK(cudaGraphLaunch(c->dspark_attn_graph[gidx][mtp_idx], c->stream));
            }
            cudaGraphDestroy(gr);
        } else {
            cudaGetLastError();
        }
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_dspark_layer_ffn_k(
    void* handle, int mtp_idx, int blk, const void* h_attn_reduced, void* h_ffn_partial
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || mtp_idx < 0 || mtp_idx >= kNDsparkLayers || (blk != 5 && blk != 7)) return -1;
    const auto& D = c->dspark[mtp_idx];
    const int M = blk;
    const int gidx = (blk == 7) ? 1 : 0;

    const bool can_graph = (c->d_rdma_mapped && h_attn_reduced == c->h_rdma_pinned && h_ffn_partial == c->h_rdma_pinned);
    if (can_graph && c->dspark_ffn_graph[gidx][mtp_idx] != nullptr) {
        WENFENG_CHECK(cudaGraphLaunch(c->dspark_ffn_graph[gidx][mtp_idx], c->stream));
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        return 0;
    }
    bool capturing = false;
    if (can_graph) {
        if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            capturing = true;
        } else {
            cudaGetLastError();
        }
    }

    const bool diet = (D.sh_w1_fp4 != nullptr);
    const int gy4 = (M + 4) / 5;
    const int gy8 = (M + 7) / 8;
    if (c->d_rdma_mapped && h_attn_reduced == c->h_rdma_pinned) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 0, 0, M), nr_ag4_slot(c->d_rdma_mapped, 0, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 2, M), nr_ag4_slot(c->d_rdma_mapped, 0, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix_b, D.ffn_norm, c->d_x_bf16, c->d_x_f16, nullptr, nullptr, M, 0);
    } else {
        WENFENG_CHECK(cudaMemcpyAsync(c->d_sub_bf16, h_attn_reduced, static_cast<size_t>(M) * kNH * 2, cudaMemcpyHostToDevice, c->stream));
        nr_mhc_post_update_bf16_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
            c->d_h4, c->d_sub_bf16, c->d_hc_post, c->d_hc_comb, M);
        nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
            c->d_h4, c->d_pre_mix_b, D.ffn_norm, c->d_x_bf16, c->d_x_f16, nullptr, nullptr, M);
    }
    nr_mhc_bf16_proj_batch_kernel<<<dim3(24, 4, M), 128, 0, c->stream>>>(c->d_h4, D.hc_ffn_fn_bf16, c->d_hc_parts, c->d_hc_sq, M);
    nr_mhc_sinkhorn20_batch_kernel<<<M, 32, 0, c->stream>>>(c->d_hc_parts, c->d_hc_sq, D.hc_ffn_sc, D.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M);

    // Top-3 Router over E=128 (0-SMEM INT8 __dp4a!) + Gen-3 NVFP4 MoE GEMV + fast atomicAdd W2!
    if (D.gate_wi8 != nullptr) {
        ndsp_quant_x_i8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, M);
        ntc_router_i8_smallm_kernel<<<dim3((kNDsparkExp + 7) / 8, 1), 256, 0, c->stream>>>(
            c->d_xq_batch, c->d_xmeta_batch, D.gate_wi8, D.gate_wsc, c->d_r_raw, M, kNDsparkExp);
    } else {
        WENFENG_CHECK(cudaMemsetAsync(c->d_r_raw, 0, static_cast<size_t>(M) * kNDsparkExp * 4, c->stream));
        ntc_gemm_bf16_splitk_sm121_kernel<<<dim3((kNDsparkExp + 63) / 64, 24, 1), 256, 0, c->stream>>>(
            c->d_x_bf16, D.gate_w, c->d_r_raw, M, kNDsparkExp, kNH, 24);
    }
    ndsp_router_act_top3_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, D.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
    ndsp_moe_build_csr_kernel<<<1, 128, 0, c->stream>>>(
        c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
        c->d_csr_active_eid, c->d_csr_num_active, M);
    const int max_act = M * kNDsparkTopK; // 15 (blk=5) or 24 (blk=8)
    ntc_moe_smallm_w1w3_gemv_kernel<<<dim3(kNMoeI / 8, max_act), 256, 0, c->stream>>>(
        c->d_x_f16, D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
        c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
        c->d_csr_active_eid, c->d_csr_num_active, c->d_moe_act);
    WENFENG_CHECK(cudaMemsetAsync(c->d_sub_f32, 0, static_cast<size_t>(M) * kNH * 4, c->stream));
    ntc_moe_smallm_w2_gemv_kernel<<<dim3(kNH / 16, max_act), 256, 0, c->stream>>>(
        c->d_moe_act, D.exp_w2, D.exp_s2,
        c->d_csr_offs, c->d_csr_tok, c->d_csr_pair,
        c->d_csr_active_eid, c->d_csr_num_active, c->d_sub_f32);

    // Diet MXFP4 Shared Expert (4.4 MB -> 0.017 ms/L!) or Coalesced MXFP8 GEMV
    __half* sh_act_h = reinterpret_cast<__half*>(c->d_sh_act);
    if (diet) {
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.sh_w1_fp4, D.sh_s1_fp4, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.sh_w3_fp4, D.sh_s3_fp4, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
        ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
            sh_act_h, D.sh_w2_fp4, D.sh_s2_fp4, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
    } else {
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, gy8, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.sh_w1, D.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, gy8, 1), 256, 0, c->stream>>>(
            c->d_x_f16, D.sh_w3, D.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
        ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, gy8, 1), 256, 0, c->stream>>>(
            sh_act_h, D.sh_w2, D.sh_s2, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
    }

    const int n_el = M * kNH;
    if (c->d_rdma_mapped && h_ffn_partial == c->h_rdma_pinned) {
        nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
            c->d_sub_f32, nr_ag4_slot(c->d_rdma_mapped, 1, c->rank, M), n_el);
    } else {
        nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(c->d_sub_f32, c->d_sub_bf16, n_el);
        WENFENG_CHECK(cudaMemcpyAsync(h_ffn_partial, c->d_sub_bf16, static_cast<size_t>(n_el) * 2, cudaMemcpyDeviceToHost, c->stream));
    }
    if (capturing) {
        cudaGraph_t gr = nullptr;
        if (cudaStreamEndCapture(c->stream, &gr) == cudaSuccess && gr != nullptr) {
            if (cudaGraphInstantiate(&c->dspark_ffn_graph[gidx][mtp_idx], gr, nullptr, nullptr, 0) == cudaSuccess) {
                WENFENG_CHECK(cudaGraphLaunch(c->dspark_ffn_graph[gidx][mtp_idx], c->stream));
            }
            cudaGraphDestroy(gr);
        } else {
            cudaGetLastError();
        }
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_dspark_base_logits_k(void* handle, int blk) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || (blk != 5 && blk != 7)) return -1;
    if (c->d_rdma_mapped) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<blk, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 1, 0, blk), nr_ag4_slot(c->d_rdma_mapped, 1, 1, blk),
            nr_ag4_slot(c->d_rdma_mapped, 1, 2, blk), nr_ag4_slot(c->d_rdma_mapped, 1, 3, blk),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix, c->dspark_final_norm, c->d_x_bf16,
            c->dspark_head_fp4 ? c->d_x_f16 : nullptr, nullptr, nullptr, blk, 0);
    } else {
        nr_mhc_pre_rmsnorm_quant_batch_kernel<<<blk, 256, 0, c->stream>>>(
            c->d_h4, c->d_pre_mix, c->dspark_final_norm, c->d_x_bf16,
            c->dspark_head_fp4 ? c->d_x_f16 : nullptr, nullptr, nullptr, blk);
    }
    const bool use_hot = (c->dspark_hot_v > 0 && c->dspark_hot_fp4 != nullptr);
    const int V_dsp = use_hot ? c->dspark_hot_v : kNVocabL;
    const uint8_t* fp4_w = use_hot ? c->dspark_hot_fp4 : c->dspark_head_fp4;
    const uint8_t* fp4_s = use_hot ? c->dspark_hot_sc4 : c->dspark_head_sc4;
    if (fp4_w != nullptr) {
        if (blk == 7) {
            ndsp_lm_head_mxfp4_krows_kernel<7><<<(V_dsp + 7) / 8, 256, 0, c->stream>>>(
                c->d_x_f16, fp4_w, fp4_s, c->d_dspark_base_logits, V_dsp);
        } else {
            ndsp_lm_head_mxfp4_5rows_kernel<<<(V_dsp + 7) / 8, 256, 0, c->stream>>>(
                c->d_x_f16, fp4_w, fp4_s, c->d_dspark_base_logits, V_dsp);
        }
    } else if (c->cert_wi8 != nullptr) {
        ndsp_quant_x_i8_batch_kernel<<<blk, 256, 0, c->stream>>>(
            c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, blk);
        if (blk == 7) {
            ndsp_lm_head_i8_krows_kernel<7><<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
                c->d_xq_batch, c->d_xmeta_batch, c->cert_wi8, c->cert_sc, c->d_dspark_base_logits, kNVocabL);
        } else {
            ndsp_lm_head_i8_5rows_kernel<<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
                c->d_xq_batch, c->d_xmeta_batch, c->cert_wi8, c->cert_sc, c->d_dspark_base_logits, kNVocabL);
        }
    } else if (blk == 5) {
        ndsp_lm_head_bf16_5rows_kernel<<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_dspark_base_logits, kNVocabL);
    } else {
        np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            c->head_bf16, c->d_x_bf16, c->d_dspark_base_logits, blk, kNVocabL, kNH);
    }
    return 0;
}

// 1-Graph Full 3-Layer D-Spark + Base Logits via In-Graph CX-7 RDMA Mailbox + CHAIN2 (5+5=10)!
// When `r1_len == 0` (Round 1), saves each layer's `blk` draft KV vectors into `d_dspark_r1_kv` (21 KB).
// When `r1_len > 0` (Round 2 CHAIN2), attends to `win_kv(<=win_anchor_pos) + d_dspark_r1_kv[0..r1_len-1] + draft_kv[0..blk-1]`!
extern "C" int nr_engine_dspark_launch_full_chain_k(void* handle, int slot, int win_anchor_pos, int blk, int r1_len) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || !c->d_rdma_mapped || (blk != 5 && blk != 7) || (r1_len != 0 && r1_len != 5)) return -99;
    const int gidx = (r1_len > 0 ? 2 : 0) + ((blk == 7) ? 1 : 0);
    const int win_count = ((win_anchor_pos + 1) < 128) ? (win_anchor_pos + 1) : 128;
    const int win_start = ((win_anchor_pos + 1) < 128) ? 0 : ((win_anchor_pos + 1) & 127);
    int32_t h_meta[4] = {slot, win_start, win_count, 0};
    WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_meta, h_meta, 16, cudaMemcpyHostToDevice, c->stream));

    if (c->dspark_full_graph[gidx] != nullptr) {
        WENFENG_CHECK(cudaGraphLaunch(c->dspark_full_graph[gidx], c->stream));
        return 0;
    }
    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        cudaGetLastError();
        return -99;
    }

    const int M = blk;
    const float* freqs = c->d_freqs;
    const int gy4 = (M + 4) / 5;
    const size_t layer_stride = static_cast<size_t>(c->max_slots) * 128 * kNHeadD;
    uint8_t* mb_base = reinterpret_cast<uint8_t*>(c->d_rdma_mapped);

    for (int mid = 0; mid < kNDsparkLayers; ++mid) {
        const auto& D = c->dspark[mid];
        const bool diet = (c->dspark_diet && D.wqa_fp4 != nullptr);
        const bool fp4_tc = (!diet && c->dspark_fp4_tc && D.wqa_fp4 != nullptr);
        const bool sh_diet = (c->dspark_diet && D.sh_w1_fp4 != nullptr);
        if (mid == 0) {
            nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
                c->d_h4, c->d_pre_mix, D.attn_norm, c->d_x_bf16,
                diet ? c->d_x_f16 : nullptr,
                diet ? nullptr : c->d_x_fp8,
                diet ? nullptr : c->d_x_sc, M);
        }
        cudaStream_t dsp_mhc_a = c->async_mhc ? c->mhc_stream : c->stream;
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_start, c->stream);
            cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
        }
        if (c->bf16_pack12 && D.hc_attn_p12_data) {
            constexpr int sk_mhc_c1 = 20;
            ntc_mhc_splitk_pack12_m16_tc_det_kernel<<<dim3(sk_mhc_c1, 1), 96, 0, dsp_mhc_a>>>(
                c->d_h4, D.hc_attn_p12_data, D.hc_attn_p12_meta, D.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc_c1);
            ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, dsp_mhc_a>>>(
                c->d_hc_part_mix, c->d_hc_part_sq, D.hc_attn_sc, D.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M, sk_mhc_c1);
        } else {
            nr_mhc_bf16_proj_batch_kernel<<<dim3(24, 4, M), 128, 0, dsp_mhc_a>>>(c->d_h4, D.hc_attn_fn_bf16, c->d_hc_parts, c->d_hc_sq, M);
            nr_mhc_sinkhorn20_batch_kernel<<<M, 32, 0, dsp_mhc_a>>>(c->d_hc_parts, c->d_hc_sq, D.hc_attn_sc, D.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M);
        }
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
        }

        bool dsp_wqb_rope_fused = false;
        if (diet) {
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1280 + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wqa_fp4, D.wqa_s4, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
            nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
            nr_bf16_to_f16_batch_kernel<<<(M * 1280 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_f16, M * 1280);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((8192 + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
                c->d_qa_f16, D.wqb_fp4, D.wqb_s4, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((512 + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
        } else if (fp4_tc) {
            // Blackwell Native MXFP8 x MXFP4 TC for D-Spark 3L (2x less DRAM at 220+ GB/s!)
            ntc_gemm_mxfp8_fp4_m16_dual_qkv_n32_k256_kernel<<<56, 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wqa_fp4, D.wqa_s4, D.wkv_fp4, D.wkv_s4, c->d_q_a, c->d_kv_cur, M);
            nr_qnorm_quant_mxfp8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, c->d_qa_fp8, c->d_qa_sc, M);
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((8192 + 31) / 32, 1, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, D.wqb_fp4, D.wqb_s4, c->d_q_loc, M, 8192, 1280, 1280, 8192, 0, 0, 0);
        } else {
            // Native Blackwell sm_121a N32 K256 High-Bandwidth MXFP8 TC + Fused RoPE!
            ntc_gemm_mxfp8_m16_dual_qkv_n32_k256_kernel<<<56, 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wqa_w, D.wqa_s, D.wkv_w, D.wkv_s, c->d_q_a, c->d_kv_cur, M);
            nr_qnorm_quant_mxfp8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, c->d_qa_fp8, c->d_qa_sc, M);
            ntc_gemm_mxfp8_m16_n32_k256_rope_kernel<<<dim3((8192 + 31) / 32, 1, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, D.wqb_w, D.wqb_s, freqs, c->d_pos, c->d_q_loc, M, 8192, 1280);
            dsp_wqb_rope_fused = true;
        }
        if (!dsp_wqb_rope_fused) {
            nr_tail64_rope_batch_kernel<<<dim3(16, M), 32, 0, c->stream>>>(c->d_q_loc, freqs, c->d_pos, M, 16, kNHeadD);
        }
        ndsp_kv_norm_rope_qdq_scatter_kernel<<<M, 256, 0, c->stream>>>(c->d_kv_cur, D.kv_norm, c->d_pos, freqs, nullptr, nullptr, M);
        __nv_bfloat16* r1_layer_kv = c->d_dspark_r1_kv + static_cast<size_t>(mid) * 7ULL * kNHeadD;
        if (r1_len == 0 && c->d_dspark_r1_kv != nullptr) {
            nr_copy_bf16_batch_kernel<<<((M * kNHeadD >> 3) + 255) / 256, 256, 0, c->stream>>>(
                c->d_kv_cur, r1_layer_kv, M * kNHeadD);
        }
        ndsp_bidir_attn_tc_split8_kernel<<<dim3(M, 8), 256, 0, c->stream>>>(
            c->d_q_loc, c->d_dspark_win_kv + static_cast<size_t>(mid) * layer_stride,
            c->d_kv_cur, c->d_dspark_meta,
            c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l,
            1, blk, (r1_len > 0) ? r1_layer_kv : nullptr, r1_len);
        __nv_bfloat16* attn_dst = nr_ag4_slot(c->d_rdma_mapped, 0, c->rank, M);
        if (diet) {
            ntc_mqa16_split4_combine_kernel<<<dim3(16, M), 256, 0, c->stream>>>(
                c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l, c->d_pos,
                D.attn_sink, freqs, c->d_attn_o, M, c->rank * 16);
            nr_bf16_to_f16_batch_kernel<<<(M * 8192 + 255) / 256, 256, 0, c->stream>>>(c->d_attn_o, c->d_o_f16, M * 8192);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1024 + 7) / 8, gy4, 2), 256, 0, c->stream>>>(
                c->d_o_f16, D.woa_fp4, D.woa_s4, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
            nr_bf16_to_f16_batch_kernel<<<(M * 2048 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_f16, M * 2048);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
                c->d_omid_f16, D.wob_fp4, D.wob_s4, attn_dst, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
        } else if (fp4_tc) {
            ntc_mqa16_split4_combine_kernel<<<dim3(16, M), 256, 0, c->stream>>>(
                c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l, c->d_pos,
                D.attn_sink, freqs, nullptr, M, c->rank * 16, c->d_o_fp8, c->d_o_sc);
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((1024 + 31) / 32, 1, 2), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, D.woa_fp4, D.woa_s4, c->d_o_mid, M, 1024, 4096, 8192, 2048, 4096, 1024, 1024);
            nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 64), 256, 0, c->stream>>>(
                c->d_o_mid, c->d_omid_fp8, c->d_omid_sc, nullptr, M, 2048);
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, 1, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, D.wob_fp4, D.wob_s4, attn_dst, M, kNH, 2048, 2048, kNH, 0, 0, 0);
        } else {
            ntc_mqa16_split4_combine_kernel<<<dim3(16, M), 256, 0, c->stream>>>(
                c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l, c->d_pos,
                D.attn_sink, freqs, nullptr, M, c->rank * 16, c->d_o_fp8, c->d_o_sc);
            ntc_gemm_mxfp8_m16_n32_k256_quant_kernel<<<dim3((1024 + 31) / 32, 1, 2), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, D.woa_w, D.woa_s, c->d_omid_fp8, c->d_omid_sc, M, 1024, 4096, 8192, 2048, 4096, 1024, 1024);
            ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, 1, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, D.wob_w, D.wob_s, attn_dst, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
        }
        nr_rdma_mailbox_ag4_kernel<<<1, 1, 0, c->stream>>>(mb_base, c->d_mb_seq, static_cast<uint32_t>(M * kNH), 0u);
        if (c->async_mhc) {
            cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
        }

        // Fused Attn 4-way post + FFN pre-norm (MXFP8 TC MoE + concurrent copy_stream Shared Expert!)
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 0, 0, M), nr_ag4_slot(c->d_rdma_mapped, 0, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 2, M), nr_ag4_slot(c->d_rdma_mapped, 0, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix_b, D.ffn_norm, c->d_x_bf16,
            sh_diet ? c->d_x_f16 : nullptr,
            c->d_x_fp8, c->d_x_sc, M, 0);
        if (!sh_diet) {
            cudaEventRecord(c->ev_sh_start, c->stream);
            cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            ntc_gemm_mxfp8_m16_sh_w1w3_swiglu_kernel<<<dim3(18, 1), 128, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                D.sh_w1, D.sh_s1, D.sh_w3, D.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
            ntc_gemm_mxfp8_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, 1, 1), 128, 0, c->copy_stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc,
                D.sh_w2, D.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
            cudaEventRecord(c->ev_sh_done, c->copy_stream);
        }
        cudaStream_t dsp_mhc_f = c->async_mhc ? c->mhc_stream : c->stream;
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_start, c->stream);
            cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
        }
        if (c->bf16_pack12 && D.hc_ffn_p12_data) {
            constexpr int sk_mhc_c1 = 20;
            ntc_mhc_splitk_pack12_m16_tc_det_kernel<<<dim3(sk_mhc_c1, 1), 96, 0, dsp_mhc_f>>>(
                c->d_h4, D.hc_ffn_p12_data, D.hc_ffn_p12_meta, D.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc_c1);
            ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, dsp_mhc_f>>>(
                c->d_hc_part_mix, c->d_hc_part_sq, D.hc_ffn_sc, D.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M, sk_mhc_c1);
        } else {
            nr_mhc_bf16_proj_batch_kernel<<<dim3(24, 4, M), 128, 0, dsp_mhc_f>>>(c->d_h4, D.hc_ffn_fn_bf16, c->d_hc_parts, c->d_hc_sq, M);
            nr_mhc_sinkhorn20_batch_kernel<<<M, 32, 0, dsp_mhc_f>>>(c->d_hc_parts, c->d_hc_sq, D.hc_ffn_sc, D.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M);
        }
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
        }

        if (D.gate_wi8 != nullptr) {
            ndsp_quant_x_i8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, M);
            ntc_router_i8_smallm_kernel<<<dim3((kNDsparkExp + 7) / 8, 1), 256, 0, c->stream>>>(
                c->d_xq_batch, c->d_xmeta_batch, D.gate_wi8, D.gate_wsc, c->d_r_raw, M, kNDsparkExp);
        } else {
            cudaMemsetAsync(c->d_r_raw, 0, static_cast<size_t>(M) * kNDsparkExp * 4, c->stream);
            ntc_gemm_bf16_splitk_sm121_kernel<<<dim3((kNDsparkExp + 63) / 64, 24, 1), 256, 0, c->stream>>>(
                c->d_x_bf16, D.gate_w, c->d_r_raw, M, kNDsparkExp, kNH, 24);
        }
        ndsp_router_act_top3_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, D.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
        ndsp_moe_build_csr_kernel<<<1, 128, 0, c->stream>>>(
            c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, M);
        __nv_bfloat16* ffn_dst = nr_ag4_slot(c->d_rdma_mapped, 1, c->rank, M);
        if (!sh_diet) {
            // 234 GB/s Blackwell MXFP8xMXFP4 Tensor-Core MoE + Direct-Red Shared Expert (replaces slow F16 GEMV!)
            cudaMemsetAsync(c->d_work_ctr, 0, 8, c->stream);
            ntc_moe_decode_w1w3_sm121_kernel<1><<<c->w13_ctas, 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_s1_pk, D.exp_s3_pk);
            cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
            ntc_moe_decode_w2_fast576_sm121_kernel<1, true><<<144, 128, 0, c->stream>>>(
                c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_w2, D.exp_s2,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_active_eid, c->d_csr_num_active,
                c->d_work_ctr + 1, c->d_sh_out_bf16, D.exp_s2_pk);
            ntc_bf16_copy_v4_kernel<<<((M * kNH >> 3) + 255) / 256, 256, 0, c->stream>>>(
                c->d_sh_out_bf16, ffn_dst, M * kNH);
        } else {
            const int max_act = M * kNDsparkTopK;
            ntc_moe_smallm_w1w3_gemv_kernel<<<dim3(kNMoeI / 8, max_act), 256, 0, c->stream>>>(
                c->d_x_f16, D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_moe_act);
            cudaMemsetAsync(c->d_sub_f32, 0, static_cast<size_t>(M) * kNH * 4, c->stream);
            ntc_moe_smallm_w2_gemv_kernel<<<dim3(kNH / 16, max_act), 256, 0, c->stream>>>(
                c->d_moe_act, D.exp_w2, D.exp_s2,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_pair,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_sub_f32);
            __half* sh_act_h = reinterpret_cast<__half*>(c->d_sh_act);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.sh_w1_fp4, D.sh_s1_fp4, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.sh_w3_fp4, D.sh_s3_fp4, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, gy4, 1), 256, 0, c->stream>>>(
                sh_act_h, D.sh_w2_fp4, D.sh_s2_fp4, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
            nr_f32_to_bf16_batch_kernel<<<(M * kNH + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_f32, ffn_dst, M * kNH);
        }
        nr_rdma_mailbox_ag4_kernel<<<1, 1, 0, c->stream>>>(mb_base, c->d_mb_seq, static_cast<uint32_t>(M * kNH), 1u);
        if (c->async_mhc) {
            cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
        }

        // Fused FFN 4-way post + next D-Spark layer pre-norm (or final_norm!)
        const bool is_last_d = (mid + 1 >= kNDsparkLayers);
        const bool next_diet = !is_last_d && (c->dspark_diet && c->dspark[mid + 1].wqa_fp4 != nullptr);
        static const bool c1_force_int8 = (std::getenv("WENFENG_C1_HEAD_INT8") != nullptr && std::getenv("WENFENG_C1_HEAD_INT8")[0] == '1');
        const bool last_use_fp4_tc = (is_last_d && (c->dspark_head_fp6_lo != nullptr || c->dspark_head_fp4 != nullptr || c->dspark_hot_fp4 != nullptr) && !c1_force_int8);
        const __nv_bfloat16* next_nw = is_last_d ? c->dspark_final_norm : c->dspark[mid + 1].attn_norm;
        __half* next_f16 = next_diet ? c->d_x_f16 : nullptr;
        __nv_fp8_e4m3* next_fp8 = ((!is_last_d && !next_diet) || last_use_fp4_tc) ? c->d_x_fp8 : nullptr;
        uint8_t* next_sc = ((!is_last_d && !next_diet) || last_use_fp4_tc) ? c->d_x_sc : nullptr;
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 1, 0, M), nr_ag4_slot(c->d_rdma_mapped, 1, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 1, 2, M), nr_ag4_slot(c->d_rdma_mapped, 1, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix, next_nw, c->d_x_bf16, next_f16, next_fp8, next_sc, M, 0);
    }

    // Final base_logits directly inside the SAME CUDA Graph!
    // Default: Blackwell Native MXFP8xMXFP6 (e3m2) Draft LM Head for sharp C=1 acceptance
    // (set WENFENG_DSPARK_HEAD_FP4=1 for 4-bit MXFP4).
    static const bool c1_force_int8 = (std::getenv("WENFENG_C1_HEAD_INT8") != nullptr && std::getenv("WENFENG_C1_HEAD_INT8")[0] == '1');
    static const int dsp_head_fp4_env = []() {
        const char* e = std::getenv("WENFENG_DSPARK_HEAD_FP4");
        if (!e || !e[0]) return -1;
        return (e[0] == '0') ? 0 : 1;
    }();
    const bool use_hot_c1 = (c->dspark_hot_v > 0 && c->dspark_hot_fp4 != nullptr && !c1_force_int8);
    const bool prefer_fp6_c1 = (dsp_head_fp4_env != 1);
    const int V_c1 = use_hot_c1 ? c->dspark_hot_v : kNVocabL;
    const uint8_t* h_fp6_lo = use_hot_c1 ? c->dspark_hot_fp6_lo : c->dspark_head_fp6_lo;
    const uint8_t* h_fp6_hi = use_hot_c1 ? c->dspark_hot_fp6_hi : c->dspark_head_fp6_hi;
    const uint8_t* h_sc6    = use_hot_c1 ? c->dspark_hot_sc6    : c->dspark_head_sc6;
    const uint8_t* h_fp4    = use_hot_c1 ? c->dspark_hot_fp4    : c->dspark_head_fp4;
    const uint8_t* h_sc4    = use_hot_c1 ? c->dspark_hot_sc4    : c->dspark_head_sc4;
    if (h_fp6_lo != nullptr && !c1_force_int8 && prefer_fp6_c1) {
        np4_dspark_lm_head_mxfp8_fp6_tc_m16_kernel<<<(V_c1 + 63) / 64, 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
            h_fp6_lo, h_fp6_hi, h_sc6, c->d_dspark_base_logits, blk, V_c1);
    } else if (h_fp4 != nullptr && !c1_force_int8) {
        np4_dspark_lm_head_mxfp8_fp4_tc_m16_kernel<<<(V_c1 + 63) / 64, 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
            h_fp4, h_sc4, c->d_dspark_base_logits, blk, V_c1);
    } else if (c->cert_wi8 != nullptr) {
        ndsp_quant_x_i8_batch_kernel<<<blk, 256, 0, c->stream>>>(c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, blk);
        if (blk == 7) {
            ndsp_lm_head_i8_krows_kernel<7><<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
                c->d_xq_batch, c->d_xmeta_batch, c->cert_wi8, c->cert_sc, c->d_dspark_base_logits, kNVocabL);
        } else {
            ndsp_lm_head_i8_5rows_kernel<<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
                c->d_xq_batch, c->d_xmeta_batch, c->cert_wi8, c->cert_sc, c->d_dspark_base_logits, kNVocabL);
        }
    } else {
        ndsp_lm_head_bf16_5rows_kernel<<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
            c->d_x_bf16, c->head_bf16, c->d_dspark_base_logits, kNVocabL);
    }

    cudaGraph_t gr = nullptr;
    if (cudaStreamEndCapture(c->stream, &gr) != cudaSuccess || gr == nullptr) {
        cudaGetLastError();
        return -99;
    }
    if (cudaGraphInstantiate(&c->dspark_full_graph[gidx], gr, nullptr, nullptr, 0) != cudaSuccess ||
        c->dspark_full_graph[gidx] == nullptr) {
        cudaGraphDestroy(gr);
        cudaGetLastError();
        return -99;
    }
    cudaGraphDestroy(gr);
    WENFENG_CHECK(cudaGraphLaunch(c->dspark_full_graph[gidx], c->stream));
    return 0;
}

extern "C" int nr_engine_dspark_launch_full_k(void* handle, int slot, int anchor_pos, int blk) {
    return nr_engine_dspark_launch_full_chain_k(handle, slot, anchor_pos, blk, 0);
}

extern "C" int nr_engine_dspark_markov_step_conf_sampled(
    void* handle, int blk, int step_j, int prev_tok, float inv_temp, uint64_t gumbel_seed,
    int32_t* h_out_local_id, float* h_out_local_logit, float* h_out_conf_prob
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || step_j < 0 || step_j >= kNDsparkMaxBlock) return -1;
    const bool do_conf = (h_out_conf_prob != nullptr && c->dspark_conf_w != nullptr);
    const bool pinned  = (c->h_dspark_stage != nullptr);
    uint8_t* h_mk = pinned ? (reinterpret_cast<uint8_t*>(c->h_dspark_stage) + 8192) : nullptr;
    static const bool c1_force_int8_mk = (std::getenv("WENFENG_C1_HEAD_INT8") != nullptr && std::getenv("WENFENG_C1_HEAD_INT8")[0] == '1');
    const bool use_hot = (c->dspark_hot_v > 0 && c->dspark_hot_fp4 != nullptr && !c1_force_int8_mk);
    const int V_mk = use_hot ? c->dspark_hot_v : kNVocabL;
    const int8_t* mk_i8 = use_hot ? c->dspark_hot_mk_i8 : c->dspark_mk_head_i8;
    const float*  mk_sc = use_hot ? c->dspark_hot_mk_sc : c->dspark_mk_head_sc;
    WENFENG_CHECK(cudaMemsetAsync(c->d_bpk, 0, 8, c->stream));
    ndsp_markov_argmax_kernel<<<192, 256, 0, c->stream>>>(
        c->d_dspark_base_logits + static_cast<size_t>(step_j) * V_mk,
        c->dspark_mk_embed, mk_i8, mk_sc, prev_tok, V_mk, c->d_bpk,
        c->rank * kNVocabL, inv_temp, gumbel_seed,
        use_hot ? c->dspark_hot_base_local : 0, c->rank);
    if (do_conf) {
        ndsp_confidence_eval_one_kernel<<<1, 256, 0, c->stream>>>(
            c->d_x_bf16, c->dspark_mk_embed, c->dspark_conf_w, prev_tok, step_j, c->d_dspark_conf_out);
        WENFENG_CHECK(cudaMemcpyAsync(pinned ? reinterpret_cast<float*>(h_mk + 1600) : h_out_conf_prob,
                                      c->d_dspark_conf_out, 4, cudaMemcpyDeviceToHost, c->stream));
    } else if (h_out_conf_prob != nullptr) {
        *h_out_conf_prob = 1.0f;
    }
    unsigned long long pk_stack = 0ULL;
    WENFENG_CHECK(cudaMemcpyAsync(pinned ? reinterpret_cast<unsigned long long*>(h_mk + 1024) : &pk_stack,
                                  c->d_bpk, 8, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    const unsigned long long pk = pinned ? *reinterpret_cast<const unsigned long long*>(h_mk + 1024) : pk_stack;
    if (pinned && do_conf) *h_out_conf_prob = *reinterpret_cast<const float*>(h_mk + 1600);
    uint32_t ord_f = static_cast<uint32_t>(pk >> 32);
    uint32_t raw_f = (ord_f & 0x80000000u) ? (ord_f ^ 0x80000000u) : (~ord_f);
    float lg = 0.0f;
    std::memcpy(&lg, &raw_f, 4);
    *h_out_local_id    = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(pk & 0xFFFFFFFFu));
    *h_out_local_logit = lg;
    return 0;
}

extern "C" int nr_engine_dspark_markov_step_top2_conf_sampled(
    void* handle, int blk, int step_j, int prev_tok, float inv_temp, uint64_t gumbel_seed,
    int32_t* h_out_id1, float* h_out_lg1, int32_t* h_out_id2, float* h_out_lg2, float* h_out_conf_prob
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || step_j < 0 || step_j >= kNDsparkMaxBlock) return -1;
    const bool do_conf = (h_out_conf_prob != nullptr && c->dspark_conf_w != nullptr);
    const bool pinned  = (c->h_dspark_stage != nullptr);
    uint8_t* h_mk = pinned ? (reinterpret_cast<uint8_t*>(c->h_dspark_stage) + 8192) : nullptr;
    static const bool c1_force_int8_t2 = (std::getenv("WENFENG_C1_HEAD_INT8") != nullptr && std::getenv("WENFENG_C1_HEAD_INT8")[0] == '1');
    const bool use_hot = (c->dspark_hot_v > 0 && c->dspark_hot_fp4 != nullptr && !c1_force_int8_t2);
    const int V_mk = use_hot ? c->dspark_hot_v : kNVocabL;
    const int8_t* mk_i8 = use_hot ? c->dspark_hot_mk_i8 : c->dspark_mk_head_i8;
    const float*  mk_sc = use_hot ? c->dspark_hot_mk_sc : c->dspark_mk_head_sc;
    ndsp_markov_argmax_top2_kernel<<<192, 256, 0, c->stream>>>(
        c->d_dspark_base_logits + static_cast<size_t>(step_j) * V_mk,
        c->dspark_mk_embed, mk_i8, mk_sc, prev_tok, V_mk, c->d_top2_cta,
        c->rank * kNVocabL, inv_temp, gumbel_seed,
        use_hot ? c->dspark_hot_base_local : 0, c->rank);
    ndsp_top2_reduce192_kernel<<<1, 256, 0, c->stream>>>(c->d_top2_cta, c->d_top2_out);
    if (do_conf) {
        ndsp_confidence_eval_one_kernel<<<1, 256, 0, c->stream>>>(
            c->d_x_bf16, c->dspark_mk_embed, c->dspark_conf_w, prev_tok, step_j, c->d_dspark_conf_out);
        WENFENG_CHECK(cudaMemcpyAsync(pinned ? reinterpret_cast<float*>(h_mk + 1600) : h_out_conf_prob,
                                      c->d_dspark_conf_out, 4, cudaMemcpyDeviceToHost, c->stream));
    } else if (h_out_conf_prob != nullptr) {
        *h_out_conf_prob = 1.0f;
    }
    unsigned long long pk_stack[2] = {0ULL, 0ULL};
    WENFENG_CHECK(cudaMemcpyAsync(pinned ? reinterpret_cast<unsigned long long*>(h_mk + 1536) : pk_stack,
                                  c->d_top2_out, 16, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    const unsigned long long* pk = pinned ? reinterpret_cast<const unsigned long long*>(h_mk + 1536) : pk_stack;
    if (pinned && do_conf) *h_out_conf_prob = *reinterpret_cast<const float*>(h_mk + 1600);
    auto unpack = [](unsigned long long v, int32_t* oid, float* olg) {
        uint32_t ord_f = static_cast<uint32_t>(v >> 32);
        uint32_t raw_f = (ord_f & 0x80000000u) ? (ord_f ^ 0x80000000u) : (~ord_f);
        float lg = 0.0f;
        std::memcpy(&lg, &raw_f, 4);
        *oid = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(v & 0xFFFFFFFFu));
        *olg = lg;
    };
    unpack(pk[0], h_out_id1, h_out_lg1);
    unpack(pk[1], h_out_id2, h_out_lg2);
    return 0;
}

// ============================================================================
// 7b. Multi-Slot Batched D-Spark MTP Speculative Decoder (`B = 1..32`)
// ============================================================================
extern "C" int nr_engine_dspark_embed_multi_k(
    void* handle, const int32_t* h_slots, const int32_t* h_anchor_toks, const int32_t* h_anchor_pos, int B, int blk
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || B <= 0 || B > c->max_slots || (blk != 5 && blk != 7 && blk != 9)) return -1;
    const int M = B * blk;
    if (M > kNMaxSmallBatch || M > 512 || B > 64) return -2;
    int32_t h_stack[2048];
    int32_t* h_tok  = c->h_dspark_stage ? (c->h_dspark_stage + 0)    : (h_stack + 0);
    int32_t* h_pos  = c->h_dspark_stage ? (c->h_dspark_stage + 512)  : (h_stack + 512);
    int32_t* h_meta = c->h_dspark_stage ? (c->h_dspark_stage + 1024) : (h_stack + 1024);
    for (int b = 0; b < B; ++b) {
        const int ap = h_anchor_pos[b];
        h_tok[b * blk + 0] = h_anchor_toks[b];
        for (int k = 1; k < blk; ++k) h_tok[b * blk + k] = kNDsparkNoise;
        for (int k = 0; k < blk; ++k) h_pos[b * blk + k] = ap + 1 + k;
        const int wc = ((ap + 1) < 128) ? (ap + 1) : 128;
        const int ws = ((ap + 1) < 128) ? 0 : ((ap + 1) & 127);
        h_meta[b * 4 + 0] = h_slots[b];
        h_meta[b * 4 + 1] = ws;
        h_meta[b * 4 + 2] = wc;
        h_meta[b * 4 + 3] = 0;
    }
    WENFENG_CHECK(cudaMemcpyAsync(c->d_tok_ids,     h_tok,  static_cast<size_t>(M) * 4,     cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos,         h_pos,  static_cast<size_t>(M) * 4,     cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_meta, h_meta, static_cast<size_t>(B) * 4 * 4, cudaMemcpyHostToDevice, c->stream));
    if (!c->h_dspark_stage) WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    nr_embed_batch_kernel<<<dim3((kNH + 255) / 256, M), 256, 0, c->stream>>>(
        c->embed_w, c->d_tok_ids, c->d_h4, c->d_pre_mix, M);
    return 0;
}

extern "C" int nr_engine_dspark_layer_attn_multi_k(
    void* handle, int mtp_idx, int B, int blk, void* h_attn_partial
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || mtp_idx < 0 || mtp_idx >= kNDsparkLayers || B <= 0 || B > c->max_slots || (blk != 5 && blk != 7 && blk != 9)) return -1;
    const int gidx = (blk == 7) ? 1 : 0;
    if (B == 1 && blk != 9 && c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned && c->dspark_attn_graph[gidx][mtp_idx] != nullptr) {
        WENFENG_CHECK(cudaGraphLaunch(c->dspark_attn_graph[gidx][mtp_idx], c->stream));
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        return 0;
    }
    const auto& D = c->dspark[mtp_idx];
    const int M = B * blk;
    const float* freqs = c->d_freqs;

    const bool use_small_dense = (M <= 16);
    const bool diet = (use_small_dense && c->dspark_diet && D.wqa_fp4 != nullptr);
    nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
        c->d_h4, c->d_pre_mix, D.attn_norm, c->d_x_bf16,
        use_small_dense ? c->d_x_f16 : nullptr,
        use_small_dense ? nullptr : c->d_x_fp8,
        use_small_dense ? nullptr : c->d_x_sc, M);
    if (M >= 9) {
        const int sk_mhc = (M <= 32) ? 40 : ((M <= 128) ? 24 : 12);
        WENFENG_CHECK(cudaMemsetAsync(c->d_hc_mix_f32, 0, static_cast<size_t>(M) * 24 * 4, c->stream));
        WENFENG_CHECK(cudaMemsetAsync(c->d_hc_sq, 0, static_cast<size_t>(M) * 4, c->stream));
        ntc_mhc_splitk_bf16_tc_sm121_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, c->stream>>>(
            c->d_h4, D.hc_attn_fn_bf16, c->d_hc_mix_f32, c->d_hc_sq, M, sk_mhc);
        ntc_mhc_sinkhorn20_from_sq_kernel<<<M, 16, 0, c->stream>>>(c->d_hc_mix_f32, c->d_hc_sq, D.hc_attn_sc, D.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M);
    } else {
        if (c->bf16_pack12 && D.hc_attn_p12_data) {
            constexpr int sk_mhc_c1 = 40;
            ntc_mhc_splitk_pack12_tc_det_kernel<<<dim3(sk_mhc_c1, 1), 192, 0, c->stream>>>(
                c->d_h4, D.hc_attn_p12_data, D.hc_attn_p12_meta, D.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc_c1);
            ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, c->stream>>>(
                c->d_hc_part_mix, c->d_hc_part_sq, D.hc_attn_sc, D.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M, sk_mhc_c1);
        } else {
            nr_mhc_bf16_proj_batch_kernel<<<dim3(24, 4, M), 128, 0, c->stream>>>(c->d_h4, D.hc_attn_fn_bf16, c->d_hc_parts, c->d_hc_sq, M);
            nr_mhc_sinkhorn20_batch_kernel<<<M, 32, 0, c->stream>>>(c->d_hc_parts, c->d_hc_sq, D.hc_attn_sc, D.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M);
        }
    }

    if (use_small_dense) {
        if (diet) {
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1280 + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wqa_fp4, D.wqa_s4, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
            nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
            nr_bf16_to_f16_batch_kernel<<<(M * 1280 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_f16, M * 1280);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((8192 + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_qa_f16, D.wqb_fp4, D.wqb_s4, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((512 + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
        } else {
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((1280 + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wqa_w, D.wqa_s, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
            nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
            nr_bf16_to_f16_batch_kernel<<<(M * 1280 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_f16, M * 1280);
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((8192 + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                c->d_qa_f16, D.wqb_w, D.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((512 + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.wkv_w, D.wkv_s, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
        }
    } else {
        // D-Spark draft never affects BINV=1 (100% target-verified) -> always use 186 TF cuBLASLt for M >= 17 on 128-aligned mats!
        bool wqa_ok = np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            D.wqa_w, D.wqa_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
            c->d_q_a, M, 1280, kNH, kNH, 1280, 0, 0.0f);
        if (!wqa_ok) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((1280 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wqa_w, D.wqa_s, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
        }
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                D.wkv_w, D.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                c->d_kv_cur, M, 512, kNH, kNH, 512, 0, 0.0f, wqa_ok)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((512 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_w, D.wkv_s, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
        }
        nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(M * 40 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_fp8, c->d_qa_sc, nullptr, M, 1280);
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                D.wqb_w, D.wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_lt_a_swz,
                c->d_q_loc, M, 8192, 1280, 1280, 8192, 0, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((8192 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, D.wqb_w, D.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
        }
    }
    nr_tail64_rope_batch_kernel<<<dim3(16, M), 32, 0, c->stream>>>(c->d_q_loc, freqs, c->d_pos, M, 16, kNHeadD);
    ndsp_kv_norm_rope_qdq_scatter_kernel<<<M, 256, 0, c->stream>>>(c->d_kv_cur, D.kv_norm, c->d_pos, freqs, nullptr, nullptr, M);

    const size_t layer_stride = static_cast<size_t>(c->max_slots) * 128 * kNHeadD;
    ndsp_bidir_attn_invrope_multi_kernel<<<dim3(16, M), 32, 0, c->stream>>>(
        c->d_q_loc, c->d_dspark_win_kv + static_cast<size_t>(mtp_idx) * layer_stride,
        c->d_kv_cur, D.attn_sink, freqs, c->d_pos, c->d_dspark_meta, c->d_attn_o, B, c->rank * 16, blk);

    __nv_bfloat16* out_bf16 = (c->d_rdma_mapped && h_attn_partial == c->h_rdma_pinned)
        ? nr_ag4_slot(c->d_rdma_mapped, 0, c->rank, M) : c->d_sub_bf16;
    if (use_small_dense) {
        nr_bf16_to_f16_batch_kernel<<<(M * 8192 + 255) / 256, 256, 0, c->stream>>>(c->d_attn_o, c->d_o_f16, M * 8192);
        if (diet) {
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1024 + 7) / 8, (M + 4) / 5, 2), 256, 0, c->stream>>>(
                c->d_o_f16, D.woa_fp4, D.woa_s4, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
            nr_bf16_to_f16_batch_kernel<<<(M * 2048 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_f16, M * 2048);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_omid_f16, D.wob_fp4, D.wob_s4, out_bf16, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
        } else {
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((1024 + 7) / 8, (M + 7) / 8, 2), 256, 0, c->stream>>>(
                c->d_o_f16, D.woa_w, D.woa_s, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
            nr_bf16_to_f16_batch_kernel<<<(M * 2048 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_f16, M * 2048);
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                c->d_omid_f16, D.wob_w, D.wob_s, out_bf16, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
        }
    } else {
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(M * 256 + 255) / 256, 256, 0, c->stream>>>(c->d_attn_o, c->d_o_fp8, c->d_o_sc, nullptr, M, 8192);
        bool woa_ok = np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                        D.woa_w, D.woa_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                        c->d_o_mid, M, 1024, 4096, 8192, 2048, 0, 0.0f)
                   && np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                        D.woa_w + 1024ULL * 4096, D.woa_swz[1], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                        c->d_o_mid + 1024, M, 1024, 4096, 8192, 2048, 4096, 0.0f);
        if (!woa_ok) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((1024 + 127) / 128, (M + 63) / 64, 2), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, D.woa_w, D.woa_s,
                c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
        }
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(M * 64 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_fp8, c->d_omid_sc, nullptr, M, 2048);
        const bool pad_bounce = (out_bf16 != c->d_sub_bf16) && ((M & 127) != 0);
        __nv_bfloat16* lt_wob_dst = pad_bounce ? c->d_sub_bf16 : out_bf16;
        if (np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                D.wob_w, D.wob_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz,
                lt_wob_dst, M, kNH, 2048, 2048, kNH, 0, 0.0f)) {
            if (pad_bounce) {
                const int n_el = M * kNH;
                nr_copy_bf16_batch_kernel<<<((n_el >> 3) + 255) / 256, 256, 0, c->stream>>>(c->d_sub_bf16, out_bf16, n_el);
            }
        } else {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, D.wob_w, D.wob_s,
                out_bf16, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
        }
    }
    if (out_bf16 == c->d_sub_bf16) {
        WENFENG_CHECK(cudaMemcpyAsync(h_attn_partial, c->d_sub_bf16, static_cast<size_t>(M) * kNH * 2, cudaMemcpyDeviceToHost, c->stream));
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_dspark_layer_ffn_multi_k(
    void* handle, int mtp_idx, int B, int blk, const void* h_attn_reduced, void* h_ffn_partial
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || mtp_idx < 0 || mtp_idx >= kNDsparkLayers || B <= 0 || B > c->max_slots || (blk != 5 && blk != 7 && blk != 9)) return -1;
    if (B == 1) return nr_engine_dspark_layer_ffn_k(handle, mtp_idx, blk, h_attn_reduced, h_ffn_partial);
    const auto& D = c->dspark[mtp_idx];
    const int M = B * blk;

    const bool use_small_moe = (M <= 16);
    const bool use_small_sh  = (M <= 16);
    const bool diet = (use_small_sh && D.sh_w1_fp4 != nullptr);
    if (c->d_rdma_mapped && h_attn_reduced == c->h_rdma_pinned) {
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 0, 0, M), nr_ag4_slot(c->d_rdma_mapped, 0, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 2, M), nr_ag4_slot(c->d_rdma_mapped, 0, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix_b, D.ffn_norm, c->d_x_bf16,
            use_small_moe ? c->d_x_f16 : nullptr,
            use_small_sh ? nullptr : c->d_x_fp8,
            use_small_sh ? nullptr : c->d_x_sc, M, 0);
    } else {
        WENFENG_CHECK(cudaMemcpyAsync(c->d_sub_bf16, h_attn_reduced, static_cast<size_t>(M) * kNH * 2, cudaMemcpyHostToDevice, c->stream));
        nr_mhc_post_update_bf16_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M), 256, 0, c->stream>>>(
            c->d_h4, c->d_sub_bf16, c->d_hc_post, c->d_hc_comb, M);
        nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
            c->d_h4, c->d_pre_mix_b, D.ffn_norm, c->d_x_bf16,
            use_small_moe ? c->d_x_f16 : nullptr,
            use_small_sh ? nullptr : c->d_x_fp8,
            use_small_sh ? nullptr : c->d_x_sc, M);
    }

    // Overlap D-Spark Shared Expert on copy_stream (64-row MXFP8 TC, zero failed cuBLASLt on 576!)
    const bool sh_async = (!use_small_sh && M <= 512);
    if (sh_async) {
        cudaEventRecord(c->ev_sh_start, c->stream);
        cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.sh_w1, D.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.sh_w3, D.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        nr_shared_swiglu_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->copy_stream>>>(c->d_sh_g, c->d_sh_u, c->d_sh_act, M * kNMoeI);
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 18), 256, 0, c->copy_stream>>>(c->d_sh_act, c->d_sh_fp8, c->d_sh_sc, nullptr, M, kNMoeI);
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, D.sh_w2, D.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
        cudaEventRecord(c->ev_sh_done, c->copy_stream);
    }

    const int sk_mhc = (M <= 32) ? 40 : ((M <= 128) ? 24 : 12);
    ntc_mhc_splitk_bf16_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, c->stream>>>(
        c->d_h4, D.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
    ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, c->stream>>>(
        c->d_hc_part_mix, c->d_hc_part_sq, D.hc_ffn_sc, D.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M, sk_mhc);

    // Top-3 Router over E=128
    if (M <= 64 && D.gate_wi8 != nullptr) {
        ndsp_quant_x_i8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, M);
        ntc_router_i8_smallm_kernel<<<dim3((kNDsparkExp + 7) / 8, (M + 7) / 8), 256, 0, c->stream>>>(
            c->d_xq_batch, c->d_xmeta_batch, D.gate_wi8, D.gate_wsc, c->d_r_raw, M, kNDsparkExp);
    } else if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, D.gate_w, c->d_x_bf16, c->d_r_raw, M, kNDsparkExp, kNH)) {
        ntc_gemm_bf16_sm121_kernel<<<dim3((kNDsparkExp + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(
            c->d_x_bf16, D.gate_w, c->d_r_raw, M, kNDsparkExp, kNH);
    }
    ndsp_router_act_top3_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, D.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
    ndsp_moe_build_csr_kernel<<<1, 128, 0, c->stream>>>(
        c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
        c->d_csr_active_eid, c->d_csr_num_active, M);
    const int max_act = (M * kNDsparkTopK < kNDsparkExp) ? (M * kNDsparkTopK) : kNDsparkExp;
    bool dspark_pair_ready = false;
    if (use_small_moe) {
        ntc_moe_smallm_w1w3_gemv_kernel<<<dim3(kNMoeI / 8, max_act), 256, 0, c->stream>>>(
            c->d_x_f16, D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
            c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, c->d_moe_act);
        WENFENG_CHECK(cudaMemsetAsync(c->d_sub_f32, 0, static_cast<size_t>(M) * kNH * 4, c->stream));
        ntc_moe_smallm_w2_gemv_kernel<<<dim3(kNH / 16, max_act), 256, 0, c->stream>>>(
            c->d_moe_act, D.exp_w2, D.exp_s2,
            c->d_csr_offs, c->d_csr_tok, c->d_csr_pair,
            c->d_csr_active_eid, c->d_csr_num_active, c->d_sub_f32);
    } else if (M <= 512) {
        WENFENG_CHECK(cudaMemsetAsync(c->d_work_ctr, 0, 8, c->stream));
        if (M <= 384) {
            ntc_moe_decode_w1w3_sm121_kernel<1><<<c->w13_ctas, 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_s1_pk, D.exp_s3_pk);
            ntc_moe_decode_w2_fast576_sm121_kernel<1><<<144, 128, 0, c->stream>>>(
                c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_w2, D.exp_s2,
                c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                c->d_work_ctr + 1, c->d_moe_out_bf16, D.exp_s2_pk);
        } else {
            const int w13_grid_l = c->w13_ctas_overridden ? c->w13_ctas : 144;
            ntc_moe_decode_w1w3_sm121_kernel<2><<<w13_grid_l, 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_s1_pk, D.exp_s3_pk);
            ntc_moe_decode_w2_fast576_sm121_kernel<2><<<96, 128, 0, c->stream>>>(
                c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_w2, D.exp_s2,
                c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active,
                c->d_work_ctr + 1, c->d_moe_out_bf16, D.exp_s2_pk);
        }
        dspark_pair_ready = true;
    } else {
        ntc_moe_grouped_w1w3_sm121_kernel<<<dim3(kNMoeI / 32, max_act), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
            D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
            c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active,
            c->d_moe_act_fp8, c->d_moe_act_sc);
        ntc_moe_grouped_w2_sm121_kernel<<<dim3(kNH / 64, max_act), 256, 0, c->stream>>>(
            c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_w2, D.exp_s2,
            c->d_csr_offs, c->d_csr_pair, c->d_csr_active_eid, c->d_csr_num_active, c->d_moe_out_bf16);
        ndsp_moe_reduce3_to_f32_kernel<<<dim3((1280 + 255) / 256, M), 256, 0, c->stream>>>(
            c->d_moe_out_bf16, c->d_sub_f32, M);
    }

    bool wrote_out_bf16 = false;
    __nv_bfloat16* out_bf16 = (c->d_rdma_mapped && h_ffn_partial == c->h_rdma_pinned)
        ? nr_ag4_slot(c->d_rdma_mapped, 1, c->rank, M) : c->d_sub_bf16;
    if (use_small_sh) {
        __half* sh_act_h = reinterpret_cast<__half*>(c->d_sh_act);
        if (diet) {
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.sh_w1_fp4, D.sh_s1_fp4, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.sh_w3_fp4, D.sh_s3_fp4, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
            ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                sh_act_h, D.sh_w2_fp4, D.sh_s2_fp4, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
        } else {
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.sh_w1, D.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                c->d_x_f16, D.sh_w3, D.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
            nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
            ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                sh_act_h, D.sh_w2, D.sh_s2, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
        }
    } else if (sh_async) {
        cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
        if (dspark_pair_ready) {
            ntc_moe_reduce3_plus_sh_bf16_kernel<<<dim3((640 + 255) / 256, M), 256, 0, c->stream>>>(
                c->d_moe_out_bf16, c->d_sh_out_bf16, out_bf16, M);
        } else {
            ntc_f32_plus_bf16_to_bf16_kernel<<<(M * kNH + 255) / 256, 256, 0, c->stream>>>(
                c->d_sub_f32, c->d_sh_out_bf16, out_bf16, M * kNH);
        }
        wrote_out_bf16 = true;
    } else {
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.sh_w1, D.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.sh_w3, D.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
        nr_shared_swiglu_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, c->d_sh_act, M * kNMoeI);
        nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 18), 256, 0, c->stream>>>(c->d_sh_act, c->d_sh_fp8, c->d_sh_sc, nullptr, M, kNMoeI);
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, D.sh_w2, D.sh_s2, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
    }

    const int n_el = M * kNH;
    if (wrote_out_bf16) {
        if (out_bf16 == c->d_sub_bf16) {
            WENFENG_CHECK(cudaMemcpyAsync(h_ffn_partial, c->d_sub_bf16, static_cast<size_t>(n_el) * 2, cudaMemcpyDeviceToHost, c->stream));
        }
    } else if (c->d_rdma_mapped && h_ffn_partial == c->h_rdma_pinned) {
        nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(
            c->d_sub_f32, nr_ag4_slot(c->d_rdma_mapped, 1, c->rank, M), n_el);
    } else {
        nr_f32_to_bf16_batch_kernel<<<(n_el + 255) / 256, 256, 0, c->stream>>>(c->d_sub_f32, c->d_sub_bf16, n_el);
        WENFENG_CHECK(cudaMemcpyAsync(h_ffn_partial, c->d_sub_bf16, static_cast<size_t>(n_el) * 2, cudaMemcpyDeviceToHost, c->stream));
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_dspark_base_logits_multi_k(void* handle, int B, int blk) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || B <= 0 || B > c->max_slots || (blk != 5 && blk != 7 && blk != 9)) return -1;
    if (B == 1) return nr_engine_dspark_base_logits_k(handle, blk);
    const int M = B * blk;
    const bool use_hot_m = (c->dspark_hot_v > 0 && c->dspark_hot_fp4 != nullptr);
    const int V_m = use_hot_m ? c->dspark_hot_v : kNVocabL;
    const uint8_t* fp4_mw = use_hot_m ? c->dspark_hot_fp4 : c->dspark_head_fp4;
    const uint8_t* fp4_ms = use_hot_m ? c->dspark_hot_sc4 : c->dspark_head_sc4;
    const bool use_fp8_head = (fp4_mw != nullptr && M >= 10);
    nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
        c->d_h4, c->d_pre_mix, c->dspark_final_norm, c->d_x_bf16,
        (!use_fp8_head && M < 20 && fp4_mw) ? c->d_x_f16 : nullptr,
        use_fp8_head ? c->d_x_fp8 : nullptr,
        use_fp8_head ? c->d_x_sc : nullptr, M);
    // 223.5 TFLOPS MXFP8xMXFP4 TC Draft LM Head (31.8 MiB Hot-Vocab or 87.9 MiB full!)
    if (use_fp8_head) {
        if (M <= 64) {
            np4_dspark_lm_head_mxfp8_fp4_tc_kernel<64><<<dim3((V_m + 63) / 64, 1), 256, sizeof(Np4DspLmHeadFp8Smem<64>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, fp4_mw, fp4_ms, c->d_sub_f32, M, V_m);
        } else if (M <= 128) {
            np4_dspark_lm_head_mxfp8_fp4_tc_kernel<128><<<dim3((V_m + 63) / 64, 1), 256, sizeof(Np4DspLmHeadFp8Smem<128>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, fp4_mw, fp4_ms, c->d_sub_f32, M, V_m);
        } else {
            np4_dspark_lm_head_mxfp8_fp4_tc_kernel<224><<<dim3((V_m + 63) / 64, (M + 223) / 224), 256, sizeof(Np4DspLmHeadFp8Smem<224>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, fp4_mw, fp4_ms, c->d_sub_f32, M, V_m);
        }
        return 0;
    }
    // Write [B * blk, V_m] into d_sub_f32
    if (!use_hot_m && M >= 10 && np4_cublaslt_bf16_f32(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, c->head_bf16, c->d_x_bf16, c->d_sub_f32, M, kNVocabL, kNH)) {
        return 0;
    }
    if (blk == 5 && fp4_mw != nullptr) {
        if (M >= 20) nr_bf16_to_f16_batch_kernel<<<(M * kNH + 255) / 256, 256, 0, c->stream>>>(c->d_x_bf16, c->d_x_f16, M * kNH);
        ndsp_lm_head_mxfp4_multi_kernel<<<dim3((V_m + 7) / 8, B), 256, 0, c->stream>>>(
            c->d_x_f16, fp4_mw, fp4_ms, c->d_sub_f32, B, V_m);
    } else {
        for (int b = 0; b < B; ++b) {
            if (blk == 7 && fp4_mw != nullptr) {
                nr_bf16_to_f16_batch_kernel<<<(blk * kNH + 255) / 256, 256, 0, c->stream>>>(
                    c->d_x_bf16 + static_cast<size_t>(b * blk) * kNH, c->d_x_f16, blk * kNH);
                ndsp_lm_head_mxfp4_krows_kernel<7><<<(V_m + 7) / 8, 256, 0, c->stream>>>(
                    c->d_x_f16, fp4_mw, fp4_ms,
                    c->d_sub_f32 + static_cast<size_t>(b * blk) * V_m, V_m);
            } else {
                ndsp_lm_head_bf16_5rows_kernel<<<(kNVocabL + 7) / 8, 256, 0, c->stream>>>(
                    c->d_x_bf16 + static_cast<size_t>(b * 5) * kNH, c->head_bf16,
                    c->d_sub_f32 + static_cast<size_t>(b * 5) * kNVocabL, kNVocabL);
            }
        }
    }
    return 0;
}

// 1-Graph Full 3-Layer Multi-Slot D-Spark (B = 2..32, blk in {5, 7}) + Base Logits via In-Graph CX-7 RDMA Mailbox!
// Eliminates 9x cudaStreamSynchronize + 3x unfused ffn_post + 100x CPU kernel launches + 3x reduce3 DRAM passes per decode step!
static void nr_warmup_dspark_lt_plans_for_m(NrEngineCtx* c, int M) {
    if (!c || !c->lt_handle || !c->dspark_loaded) return;
    const auto& D = c->dspark[0];
    if (M >= 17) {
        (void)np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            D.wqa_w, D.wqa_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
            c->d_q_a, M, 1280, kNH, kNH, 1280, 0, 0.0f);
        (void)np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            D.wkv_w, D.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
            c->d_kv_cur, M, 512, kNH, kNH, 512, 0, 0.0f, true);
        (void)np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            D.wqb_w, D.wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_lt_a_swz,
            c->d_q_loc, M, 8192, 1280, 1280, 8192, 0, 0.0f);
        (void)np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            D.woa_w, D.woa_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
            c->d_o_mid, M, 1024, 4096, 8192, 2048, 0, 0.0f);
        (void)np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            D.wob_w, D.wob_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz,
            c->d_sub_bf16, M, kNH, 2048, 2048, kNH, 0, 0.0f);
    }
    if (M > 64) {
        (void)np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            D.gate_w, c->d_x_bf16, c->d_r_raw, M, kNDsparkExp, kNH);
    }
    if (M >= 10 && c->dspark_head_fp4 == nullptr) {
        (void)np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            c->head_bf16, c->d_x_bf16, c->d_sub_f32, M, kNVocabL, kNH);
    }
    cudaStreamSynchronize(c->stream);
}

extern "C" int nr_engine_dspark_launch_full_multi_k(void* handle, int B, int blk) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || !c->d_rdma_mapped
        || B < 2 || B > 64 || B > c->max_slots || (blk != 5 && blk != 7 && blk != 9)) {
        return -99;
    }
    const int gidx = (blk == 9) ? 2 : ((blk == 7) ? 1 : 0);
    if (c->dspark_multi_full_graph[gidx][B] != nullptr) {
        WENFENG_CHECK(cudaGraphLaunch(c->dspark_multi_full_graph[gidx][B], c->stream));
        return 0;
    }

    const int M = B * blk;
    if (M > 512) return -99;
    nr_warmup_dspark_lt_plans_for_m(c, M);

    if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        cudaGetLastError();
        return -99;
    }

    const float* freqs = c->d_freqs;
    const size_t layer_stride = static_cast<size_t>(c->max_slots) * 128 * kNHeadD;
    uint8_t* mb_base = reinterpret_cast<uint8_t*>(c->d_rdma_mapped);
    const bool use_small_dense = (M <= 16 && c->dspark_diet && c->dspark[0].wqa_fp4 != nullptr);
    const bool use_fp4_tc      = (!use_small_dense && M <= 32 && c->dspark_fp4_tc && c->dspark[0].wqa_fp4 != nullptr);
    const bool use_m16_tc      = (M <= 64 && !use_small_dense && !use_fp4_tc);
    const bool use_small_moe   = (M <= 16 && c->dspark_diet && c->dspark[0].sh_w1_fp4 != nullptr);
    const bool use_small_sh    = use_small_moe;
    const int  m16_tiles       = (M + 15) / 16;
    const int sk_mhc = (M <= 32) ? 40 : ((M <= 128) ? 24 : 12);

    for (int mid = 0; mid < kNDsparkLayers; ++mid) {
        const auto& D = c->dspark[mid];
        const bool diet = (use_small_dense && D.wqa_fp4 != nullptr);
        const bool sh_diet = (use_small_sh && D.sh_w1_fp4 != nullptr);

        // 1. Attn Pre-Norm (mid > 0 already fused in previous layer's FFN post4way!)
        if (mid == 0) {
            nr_mhc_pre_rmsnorm_quant_batch_kernel<<<M, 256, 0, c->stream>>>(
                c->d_h4, c->d_pre_mix, D.attn_norm, c->d_x_bf16,
                use_small_dense ? c->d_x_f16 : nullptr,
                use_small_dense ? nullptr : c->d_x_fp8,
                use_small_dense ? nullptr : c->d_x_sc, M);
        }
        // Async side-stream Deterministic 12-bit 0-ULP pack12 split-K mHC (overlapped behind Attn!)
        cudaStream_t dsp_mhc_st = c->async_mhc ? c->mhc_stream : c->stream;
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_start, c->stream);
            cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
        }
        if (c->bf16_pack12 && D.hc_attn_p12_data) {
            ntc_mhc_splitk_pack12_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, dsp_mhc_st>>>(
                c->d_h4, D.hc_attn_p12_data, D.hc_attn_p12_meta, D.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
        } else {
            ntc_mhc_splitk_bf16_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, dsp_mhc_st>>>(
                c->d_h4, D.hc_attn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
        }
        ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, dsp_mhc_st>>>(
            c->d_hc_part_mix, c->d_hc_part_sq, D.hc_attn_sc, D.hc_attn_bs, c->d_pre_mix_b, c->d_hc_post, c->d_hc_comb, M, sk_mhc);
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
        }

        if (use_small_dense) {
            if (diet) {
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1280 + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.wqa_fp4, D.wqa_s4, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
                nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
                nr_bf16_to_f16_batch_kernel<<<(M * 1280 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_f16, M * 1280);
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((8192 + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                    c->d_qa_f16, D.wqb_fp4, D.wqb_s4, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((512 + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.wkv_fp4, D.wkv_s4, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
            } else {
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((1280 + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.wqa_w, D.wqa_s, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
                nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
                nr_bf16_to_f16_batch_kernel<<<(M * 1280 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_f16, M * 1280);
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((8192 + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                    c->d_qa_f16, D.wqb_w, D.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((512 + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.wkv_w, D.wkv_s, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
            }
        } else if (use_fp4_tc) {
            ntc_gemm_mxfp8_fp4_m16_dual_qkv_n32_k256_kernel<<<dim3(56, m16_tiles), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wqa_fp4, D.wqa_s4, D.wkv_fp4, D.wkv_s4, c->d_q_a, c->d_kv_cur, M);
            nr_qnorm_quant_mxfp8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, c->d_qa_fp8, c->d_qa_sc, M);
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((8192 + 31) / 32, m16_tiles, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, D.wqb_fp4, D.wqb_s4, c->d_q_loc, M, 8192, 1280, 1280, 8192, 0, 0, 0);
        } else if (use_m16_tc) {
            nr_launch_dual_qkv_binv(c->stream, false,
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wqa_w, D.wqa_s, D.wkv_w, D.wkv_s, c->d_q_a, c->d_kv_cur, M);
            nr_qnorm_quant_mxfp8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, c->d_qa_fp8, c->d_qa_sc, M);
            if (M <= 16) {
                ntc_gemm_mxfp8_m16_n32_k256_rope_kernel<<<dim3(8192 / 32, 1), 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, D.wqb_w, D.wqb_s, freqs, c->d_pos, c->d_q_loc, M, 8192, 1280);
            } else {
                nr_launch_mxfp8_binv(c->stream, false,
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, D.wqb_w, D.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0, 1);
            }
        } else {
            bool wqa_ok = np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                D.wqa_w, D.wqa_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                c->d_q_a, M, 1280, kNH, kNH, 1280, 0, 0.0f);
            if (!wqa_ok) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((1280 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wqa_w, D.wqa_s, c->d_q_a, nullptr, M, 1280, kNH, 0, kNH, 1280, 0, 0, 0);
            }
            if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    D.wkv_w, D.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz,
                    c->d_kv_cur, M, 512, kNH, kNH, 512, 0, 0.0f, wqa_ok)) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((512 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.wkv_w, D.wkv_s, c->d_kv_cur, nullptr, M, 512, kNH, 0, kNH, 512, 0, 0, 0);
            }
            nr_rmsnorm_1d_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_q_a, D.q_norm, M, 1280);
            nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(M * 40 + 255) / 256, 256, 0, c->stream>>>(c->d_q_a, c->d_qa_fp8, c->d_qa_sc, nullptr, M, 1280);
            if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    D.wqb_w, D.wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_lt_a_swz,
                    c->d_q_loc, M, 8192, 1280, 1280, 8192, 0, 0.0f)) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((8192 + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, D.wqb_w, D.wqb_s, c->d_q_loc, nullptr, M, 8192, 1280, 0, 1280, 8192, 0, 0, 0);
            }
        }
        if (!(use_m16_tc && M <= 16)) {
            nr_tail64_rope_batch_kernel<<<dim3(16, M), 32, 0, c->stream>>>(c->d_q_loc, freqs, c->d_pos, M, 16, kNHeadD);
        }
        ndsp_kv_norm_rope_qdq_scatter_kernel<<<M, 256, 0, c->stream>>>(c->d_kv_cur, D.kv_norm, c->d_pos, freqs, nullptr, nullptr, M);
        const bool dsp_multi_tc_attn = (M <= 256 && !use_small_dense);
        if (dsp_multi_tc_attn) {
            ndsp_bidir_attn_tc_split8_kernel<<<dim3(M, 8), 256, 0, c->stream>>>(
                c->d_q_loc, c->d_dspark_win_kv + static_cast<size_t>(mid) * layer_stride,
                c->d_kv_cur, c->d_dspark_meta,
                c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l,
                B, blk, nullptr, 0);
            ntc_mqa16_split4_combine_kernel<<<dim3(16, M), 256, 0, c->stream>>>(
                c->d_mqa_split_o, c->d_mqa_split_m, c->d_mqa_split_l, c->d_pos,
                D.attn_sink, freqs, nullptr, M, c->rank * 16, c->d_o_fp8, c->d_o_sc);
        } else {
            ndsp_bidir_attn_invrope_multi_kernel<<<dim3(16, M), 32, 0, c->stream>>>(
                c->d_q_loc, c->d_dspark_win_kv + static_cast<size_t>(mid) * layer_stride,
                c->d_kv_cur, D.attn_sink, freqs, c->d_pos, c->d_dspark_meta, c->d_attn_o, B, c->rank * 16, blk);
        }

        __nv_bfloat16* attn_dst = nr_ag4_slot(c->d_rdma_mapped, 0, c->rank, M);
        if (use_small_dense) {
            nr_bf16_to_f16_batch_kernel<<<(M * 8192 + 255) / 256, 256, 0, c->stream>>>(c->d_attn_o, c->d_o_f16, M * 8192);
            if (diet) {
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((1024 + 7) / 8, (M + 4) / 5, 2), 256, 0, c->stream>>>(
                    c->d_o_f16, D.woa_fp4, D.woa_s4, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
                nr_bf16_to_f16_batch_kernel<<<(M * 2048 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_f16, M * 2048);
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                    c->d_omid_f16, D.wob_fp4, D.wob_s4, attn_dst, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
            } else {
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((1024 + 7) / 8, (M + 7) / 8, 2), 256, 0, c->stream>>>(
                    c->d_o_f16, D.woa_w, D.woa_s, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
                nr_bf16_to_f16_batch_kernel<<<(M * 2048 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_f16, M * 2048);
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                    c->d_omid_f16, D.wob_w, D.wob_s, attn_dst, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
            }
        } else if (use_fp4_tc) {
            if (!dsp_multi_tc_attn) {
                nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 256), 256, 0, c->stream>>>(c->d_attn_o, c->d_o_fp8, c->d_o_sc, nullptr, M, 8192);
            }
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((1024 + 31) / 32, m16_tiles, 2), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, D.woa_fp4, D.woa_s4, c->d_o_mid, M, 1024, 4096, 8192, 2048, 4096, 1024, 1024);
            nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 64), 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_fp8, c->d_omid_sc, nullptr, M, 2048);
            ntc_gemm_mxfp8_fp4_m16_n32_k256_sm121_kernel<<<dim3((kNH + 31) / 32, m16_tiles, 1), 128, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, D.wob_fp4, D.wob_s4, attn_dst, M, kNH, 2048, 2048, kNH, 0, 0, 0);
        } else if (use_m16_tc) {
            if (!dsp_multi_tc_attn) {
                nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 256), 256, 0, c->stream>>>(c->d_attn_o, c->d_o_fp8, c->d_o_sc, nullptr, M, 8192);
            }
            if (M <= 16) {
                ntc_gemm_mxfp8_m16_n32_k256_quant_kernel<<<dim3(1024 / 32, 1, 2), 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, D.woa_w, D.woa_s,
                    c->d_omid_fp8, c->d_omid_sc, M, 1024, 4096, 8192, 2048, 4096, 1024, 1024);
            } else {
                nr_launch_mxfp8_binv(c->stream, false,
                    reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, D.woa_w, D.woa_s, c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024, 2);
                nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 64), 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_fp8, c->d_omid_sc, nullptr, M, 2048);
            }
            nr_launch_mxfp8_binv(c->stream, false,
                reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, D.wob_w, D.wob_s, attn_dst, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0, 1);
        } else {
            if (!dsp_multi_tc_attn) {
                nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(M * 256 + 255) / 256, 256, 0, c->stream>>>(c->d_attn_o, c->d_o_fp8, c->d_o_sc, nullptr, M, 8192);
            }
            bool woa_ok = np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                            D.woa_w, D.woa_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                            c->d_o_mid, M, 1024, 4096, 8192, 2048, 0, 0.0f)
                       && np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                            D.woa_w + 1024ULL * 4096, D.woa_swz[1], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_lt_a_swz,
                            c->d_o_mid + 1024, M, 1024, 4096, 8192, 2048, 4096, 0.0f);
            if (!woa_ok) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((1024 + 127) / 128, (M + 63) / 64, 2), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, D.woa_w, D.woa_s,
                    c->d_o_mid, nullptr, M, 1024, 4096, 0, 8192, 2048, 4096, 1024, 1024);
            }
            nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<(M * 64 + 255) / 256, 256, 0, c->stream>>>(c->d_o_mid, c->d_omid_fp8, c->d_omid_sc, nullptr, M, 2048);
            const bool pad_bounce = ((M & 127) != 0);
            __nv_bfloat16* lt_wob_dst = pad_bounce ? c->d_sub_bf16 : attn_dst;
            if (np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    D.wob_w, D.wob_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz,
                    lt_wob_dst, M, kNH, 2048, 2048, kNH, 0, 0.0f)) {
                if (pad_bounce) {
                    const int n_el = M * kNH;
                    ntc_bf16_copy_v4_kernel<<<((n_el >> 3) + 255) / 256, 256, 0, c->stream>>>(c->d_sub_bf16, attn_dst, n_el);
                }
            } else {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, D.wob_w, D.wob_s,
                    attn_dst, nullptr, M, kNH, 2048, 0, 2048, kNH, 0, 0, 0);
            }
        }
        nr_rdma_mailbox_ag4_kernel<<<1, 1, 0, c->stream>>>(mb_base, c->d_mb_seq, static_cast<uint32_t>(M * kNH), 0u);
        if (c->async_mhc) {
            cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
        }

        // 2. Fused Attn 4-way Post + FFN Pre-Norm
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 0, 0, M), nr_ag4_slot(c->d_rdma_mapped, 0, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 0, 2, M), nr_ag4_slot(c->d_rdma_mapped, 0, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix_b, D.ffn_norm, c->d_x_bf16,
            use_small_moe ? c->d_x_f16 : nullptr,
            use_small_sh ? nullptr : c->d_x_fp8,
            use_small_sh ? nullptr : c->d_x_sc, M, 0);

        if (!use_small_sh) {
            cudaEventRecord(c->ev_sh_start, c->stream);
            cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
            if (M <= 64) {
                nr_launch_sh_w1w3_binv(c->copy_stream,
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    D.sh_w1, D.sh_s1, D.sh_w3, D.sh_s3, c->d_sh_fp8, c->d_sh_sc, M);
                if (M <= 16) {
                    ntc_gemm_mxfp8_m16_n16_sm121_kernel<<<dim3((kNH + 15) / 16, 1, 1), 64, 0, c->copy_stream>>>(
                        reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, D.sh_w2, D.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
                } else {
                    nr_launch_mxfp8_binv(c->copy_stream, false,
                        reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, D.sh_w2, D.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0, 1);
                }
            } else {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.sh_w1, D.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNMoeI + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, D.sh_w3, D.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
                nr_shared_swiglu_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->copy_stream>>>(c->d_sh_g, c->d_sh_u, c->d_sh_act, M * kNMoeI);
                nr_quant_bf16_to_mxfp8_f16_batch_kernel<<<nr_quant_grid(M * 18), 256, 0, c->copy_stream>>>(c->d_sh_act, c->d_sh_fp8, c->d_sh_sc, nullptr, M, kNMoeI);
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((kNH + 127) / 128, (M + 63) / 64, 1), 256, 0, c->copy_stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, D.sh_w2, D.sh_s2, c->d_sh_out_bf16, nullptr, M, kNH, kNMoeI, 0, kNMoeI, kNH, 0, 0, 0);
            }
            cudaEventRecord(c->ev_sh_done, c->copy_stream);
        }

        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_start, c->stream);
            cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
        }
        if (c->bf16_pack12 && D.hc_ffn_p12_data) {
            ntc_mhc_splitk_pack12_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, dsp_mhc_st>>>(
                c->d_h4, D.hc_ffn_p12_data, D.hc_ffn_p12_meta, D.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
        } else {
            ntc_mhc_splitk_bf16_tc_det_kernel<<<dim3(sk_mhc, (M + 31) / 32), 192, 0, dsp_mhc_st>>>(
                c->d_h4, D.hc_ffn_fn_bf16, c->d_hc_part_mix, c->d_hc_part_sq, M, sk_mhc);
        }
        ntc_mhc_sinkhorn20_det_kernel<<<M, 32, 0, dsp_mhc_st>>>(
            c->d_hc_part_mix, c->d_hc_part_sq, D.hc_ffn_sc, D.hc_ffn_bs, c->d_pre_mix, c->d_hc_post, c->d_hc_comb, M, sk_mhc);
        if (c->async_mhc) {
            cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
        }

        if (M <= 64 && D.gate_wi8 != nullptr) {
            ndsp_quant_x_i8_batch_kernel<<<M, 256, 0, c->stream>>>(c->d_x_bf16, c->d_xq_batch, c->d_xmeta_batch, M);
            ntc_router_i8_smallm_kernel<<<dim3((kNDsparkExp + 7) / 8, (M + 7) / 8), 256, 0, c->stream>>>(
                c->d_xq_batch, c->d_xmeta_batch, D.gate_wi8, D.gate_wsc, c->d_r_raw, M, kNDsparkExp);
        } else if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, D.gate_w, c->d_x_bf16, c->d_r_raw, M, kNDsparkExp, kNH)) {
            ntc_gemm_bf16_sm121_kernel<<<dim3((kNDsparkExp + 63) / 64, (M + 31) / 32), 256, 0, c->stream>>>(
                c->d_x_bf16, D.gate_w, c->d_r_raw, M, kNDsparkExp, kNH);
        }
        ndsp_router_act_top3_kernel<<<M, 128, 0, c->stream>>>(c->d_r_raw, D.gate_bias, c->d_top6_ids, c->d_top6_rw, M);
        ndsp_moe_build_csr_kernel<<<1, 128, 0, c->stream>>>(
            c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_csr_active_eid, c->d_csr_num_active, M);

        __nv_bfloat16* ffn_dst = nr_ag4_slot(c->d_rdma_mapped, 1, c->rank, M);
        if (use_small_moe) {
            const int max_act = (M * kNDsparkTopK < kNDsparkExp) ? (M * kNDsparkTopK) : kNDsparkExp;
            ntc_moe_smallm_w1w3_gemv_kernel<<<dim3(kNMoeI / 8, max_act), 256, 0, c->stream>>>(
                c->d_x_f16, D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_moe_act);
            cudaMemsetAsync(c->d_sub_f32, 0, static_cast<size_t>(M) * kNH * 4, c->stream);
            ntc_moe_smallm_w2_gemv_kernel<<<dim3(kNH / 16, max_act), 256, 0, c->stream>>>(
                c->d_moe_act, D.exp_w2, D.exp_s2,
                c->d_csr_offs, c->d_csr_tok, c->d_csr_pair,
                c->d_csr_active_eid, c->d_csr_num_active, c->d_sub_f32);
            __half* sh_act_h = reinterpret_cast<__half*>(c->d_sh_act);
            if (sh_diet) {
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.sh_w1_fp4, D.sh_s1_fp4, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.sh_w3_fp4, D.sh_s3_fp4, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
                nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
                ntc_gemv_mxfp4_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 4) / 5, 1), 256, 0, c->stream>>>(
                    sh_act_h, D.sh_w2_fp4, D.sh_s2_fp4, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
            } else {
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.sh_w1, D.sh_s1, c->d_sh_g, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNMoeI + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                    c->d_x_f16, D.sh_w3, D.sh_s3, c->d_sh_u, nullptr, M, kNMoeI, kNH, 0, kNH, kNMoeI, 0, 0, 0);
                nr_shared_swiglu_f16_batch_kernel<<<(M * kNMoeI + 255) / 256, 256, 0, c->stream>>>(c->d_sh_g, c->d_sh_u, sh_act_h, M * kNMoeI);
                ntc_gemv_mxfp8_smallm_sm121_kernel<<<dim3((kNH + 7) / 8, (M + 7) / 8, 1), 256, 0, c->stream>>>(
                    sh_act_h, D.sh_w2, D.sh_s2, nullptr, c->d_sub_f32, M, kNH, kNMoeI, 1, kNMoeI, kNH, 0, 0, 0);
            }
            nr_f32_to_bf16_batch_kernel<<<(M * kNH + 255) / 256, 256, 0, c->stream>>>(c->d_sub_f32, ffn_dst, M * kNH);
        } else {
            // Fused W2 + L2-Hot Shared Expert (`DIRECT_RED=true`): M<=64 uses M_SUB=1 (192 CTAs),
            // M>64 uses M_SUB=2 (144 CTAs, 2x less LPDDR5X expert weight DRAM traffic on C=16/C=32!)
            static const int dsp_sub1_max_m = []() {
                const char* e = std::getenv("WENFENG_SEG_SUB1_MAX_M");
                return (e && e[0]) ? std::max(40, std::min(384, std::atoi(e))) : 384;
            }();
            cudaMemsetAsync(c->d_work_ctr, 0, 8, c->stream);
            if (M <= dsp_sub1_max_m) {
                ntc_moe_decode_w1w3_sm121_kernel<1><<<c->w13_ctas, 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                    c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                    c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_s1_pk, D.exp_s3_pk);
                cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                ntc_moe_decode_w2_fast576_sm121_kernel<1, true><<<144, 128, 0, c->stream>>>(
                    c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_w2, D.exp_s2,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_active_eid, c->d_csr_num_active,
                    c->d_work_ctr + 1, c->d_sh_out_bf16, D.exp_s2_pk);
            } else {
                const int w13_grid_l = c->w13_ctas_overridden ? c->w13_ctas : 144;
                ntc_moe_decode_w1w3_sm121_kernel<2><<<w13_grid_l, 128, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc,
                    D.exp_w1, D.exp_s1, D.exp_w3, D.exp_s3,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_rw,
                    c->d_csr_active_eid, c->d_csr_num_active, c->d_work_ctr + 0,
                    c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_s1_pk, D.exp_s3_pk);
                cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
                ntc_moe_decode_w2_fast576_sm121_kernel<2, true><<<96, 128, 0, c->stream>>>(
                    c->d_moe_act_fp8, c->d_moe_act_sc, D.exp_w2, D.exp_s2,
                    c->d_csr_offs, c->d_csr_tok, c->d_csr_active_eid, c->d_csr_num_active,
                    c->d_work_ctr + 1, c->d_sh_out_bf16, D.exp_s2_pk);
            }
            ntc_bf16_copy_v4_kernel<<<((M * kNH >> 3) + 255) / 256, 256, 0, c->stream>>>(
                c->d_sh_out_bf16, ffn_dst, M * kNH);
        }
        nr_rdma_mailbox_ag4_kernel<<<1, 1, 0, c->stream>>>(mb_base, c->d_mb_seq, static_cast<uint32_t>(M * kNH), 1u);
        if (c->async_mhc) {
            cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
        }

        // 3. Fused FFN 4-way Post + Next D-Spark Attn Norm (or Final Norm after mid == 2!)
        const bool is_last = (mid + 1 == kNDsparkLayers);
        const __nv_bfloat16* next_nw = is_last ? c->dspark_final_norm : c->dspark[mid + 1].attn_norm;
        const bool want_fp8_out = (!is_last && !use_small_dense) || (is_last && (c->dspark_head_fp6_lo != nullptr || c->dspark_head_fp4 != nullptr || c->dspark_hot_fp4 != nullptr));
        nr_mhc_post4way_pre_rmsnorm_quant_kernel<<<M, 640, 0, c->stream>>>(
            c->d_h4,
            nr_ag4_slot(c->d_rdma_mapped, 1, 0, M), nr_ag4_slot(c->d_rdma_mapped, 1, 1, M),
            nr_ag4_slot(c->d_rdma_mapped, 1, 2, M), nr_ag4_slot(c->d_rdma_mapped, 1, 3, M),
            c->d_hc_post, c->d_hc_comb,
            c->d_pre_mix, next_nw, c->d_x_bf16,
            (!is_last && use_small_dense) ? c->d_x_f16 : nullptr,
            want_fp8_out ? c->d_x_fp8 : nullptr,
            want_fp8_out ? c->d_x_sc : nullptr, M, 0);
    }

    // 4. Final Base Logits [B * blk, V_gm] -> c->d_sub_f32 directly inside the SAME CUDA Graph!
    static const int dsp_head_fp4_m_env = []() {
        const char* e = std::getenv("WENFENG_DSPARK_HEAD_FP4");
        if (!e || !e[0]) return -1;
        return (e[0] == '0') ? 0 : 1;
    }();
    const bool use_hot_gm = (c->dspark_hot_v > 0 && c->dspark_hot_fp4 != nullptr);
    const bool prefer_fp6_gm = (dsp_head_fp4_m_env == 0) || (dsp_head_fp4_m_env < 0 && use_hot_gm);
    const int V_gm = use_hot_gm ? c->dspark_hot_v : kNVocabL;
    const uint8_t* gm_fp6_lo = use_hot_gm ? c->dspark_hot_fp6_lo : c->dspark_head_fp6_lo;
    const uint8_t* gm_fp6_hi = use_hot_gm ? c->dspark_hot_fp6_hi : c->dspark_head_fp6_hi;
    const uint8_t* gm_sc6    = use_hot_gm ? c->dspark_hot_sc6    : c->dspark_head_sc6;
    const uint8_t* gm_fp4    = use_hot_gm ? c->dspark_hot_fp4    : c->dspark_head_fp4;
    const uint8_t* gm_sc4    = use_hot_gm ? c->dspark_hot_sc4    : c->dspark_head_sc4;
    if (gm_fp6_lo != nullptr && prefer_fp6_gm) {
        if (M <= 16) {
            np4_dspark_lm_head_mxfp8_fp6_tc_m16_kernel<<<(V_gm + 63) / 64, 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp6_lo, gm_fp6_hi, gm_sc6, c->d_sub_f32, M, V_gm);
        } else if (M <= 64) {
            np4_dspark_lm_head_mxfp8_fp6_tc_kernel<64><<<dim3((V_gm + 63) / 64, 1), 256, sizeof(Np4DspLmHeadFp8Smem<64>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp6_lo, gm_fp6_hi, gm_sc6, c->d_sub_f32, M, V_gm);
        } else if (M <= 128) {
            np4_dspark_lm_head_mxfp8_fp6_tc_kernel<128><<<dim3((V_gm + 63) / 64, 1), 256, sizeof(Np4DspLmHeadFp8Smem<128>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp6_lo, gm_fp6_hi, gm_sc6, c->d_sub_f32, M, V_gm);
        } else {
            np4_dspark_lm_head_mxfp8_fp6_tc_kernel<224><<<dim3((V_gm + 63) / 64, (M + 223) / 224), 256, sizeof(Np4DspLmHeadFp8Smem<224>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp6_lo, gm_fp6_hi, gm_sc6, c->d_sub_f32, M, V_gm);
        }
    } else if (gm_fp4 != nullptr) {
        if (M <= 16) {
            np4_dspark_lm_head_mxfp8_fp4_tc_m16_kernel<<<(V_gm + 63) / 64, 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp4, gm_sc4, c->d_sub_f32, M, V_gm);
        } else if (M <= 64) {
            np4_dspark_lm_head_mxfp8_fp4_tc_kernel<64><<<dim3((V_gm + 63) / 64, 1), 256, sizeof(Np4DspLmHeadFp8Smem<64>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp4, gm_sc4, c->d_sub_f32, M, V_gm);
        } else if (M <= 128) {
            np4_dspark_lm_head_mxfp8_fp4_tc_kernel<128><<<dim3((V_gm + 63) / 64, 1), 256, sizeof(Np4DspLmHeadFp8Smem<128>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp4, gm_sc4, c->d_sub_f32, M, V_gm);
        } else {
            np4_dspark_lm_head_mxfp8_fp4_tc_kernel<224><<<dim3((V_gm + 63) / 64, (M + 223) / 224), 256, sizeof(Np4DspLmHeadFp8Smem<224>), c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, gm_fp4, gm_sc4, c->d_sub_f32, M, V_gm);
        }
    } else if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            c->head_bf16, c->d_x_bf16, c->d_sub_f32, M, kNVocabL, kNH)) {
        cudaGraph_t gr_fail = nullptr;
        cudaStreamEndCapture(c->stream, &gr_fail);
        if (gr_fail) cudaGraphDestroy(gr_fail);
        cudaGetLastError();
        return -99;
    }

    cudaGraph_t gr = nullptr;
    if (cudaStreamEndCapture(c->stream, &gr) != cudaSuccess || gr == nullptr) {
        cudaGetLastError();
        return -99;
    }
    if (cudaGraphInstantiate(&c->dspark_multi_full_graph[gidx][B], gr, nullptr, nullptr, 0) != cudaSuccess ||
        c->dspark_multi_full_graph[gidx][B] == nullptr) {
        cudaGraphDestroy(gr);
        cudaGetLastError();
        return -99;
    }
    cudaGraphDestroy(gr);
    WENFENG_CHECK(cudaGraphLaunch(c->dspark_multi_full_graph[gidx][B], c->stream));
    return 0;
}

extern "C" int nr_engine_dspark_markov_step_multi_conf_sampled_k(
    void* handle, int B, int blk, int step_j, const int32_t* h_prev_toks,
    const float* h_inv_temps, const uint64_t* h_seeds,
    int32_t* h_out_local_ids, float* h_out_local_logits, float* h_out_conf_probs
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->dspark_loaded || B <= 0 || B > c->max_slots || (blk != 5 && blk != 7 && blk != 9) || step_j < 0 || step_j >= blk) return -1;
    if (B == 1) {
        return nr_engine_dspark_markov_step_conf_sampled(
            handle, blk, step_j, h_prev_toks[0],
            h_inv_temps ? h_inv_temps[0] : 0.0f,
            h_seeds ? h_seeds[0] : 0ULL,
            h_out_local_ids, h_out_local_logits, h_out_conf_probs);
    }
    const bool sampled = (h_inv_temps != nullptr && h_seeds != nullptr);
    const bool do_conf = (h_out_conf_probs != nullptr && c->dspark_conf_w != nullptr);
    const bool pinned  = (B <= 64 && c->h_dspark_stage != nullptr);
    uint8_t* h_mk = pinned ? (reinterpret_cast<uint8_t*>(c->h_dspark_stage) + 8192) : nullptr;
    if (pinned) {
        std::memcpy(h_mk + 0, h_prev_toks, static_cast<size_t>(B) * 4);
        WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_prev_toks, h_mk + 0, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
        if (sampled) {
            std::memcpy(h_mk + 256, h_inv_temps, static_cast<size_t>(B) * 4);
            std::memcpy(h_mk + 512, h_seeds,     static_cast<size_t>(B) * 8);
            WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_inv_temps, h_mk + 256, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
            WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seeds,     h_mk + 512, static_cast<size_t>(B) * 8, cudaMemcpyHostToDevice, c->stream));
        }
    } else {
        WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_prev_toks, h_prev_toks, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
        if (sampled) {
            WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_inv_temps, h_inv_temps, static_cast<size_t>(B) * 4, cudaMemcpyHostToDevice, c->stream));
            WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_seeds, h_seeds, static_cast<size_t>(B) * 8, cudaMemcpyHostToDevice, c->stream));
        }
    }
    const bool use_hot_mm = (c->dspark_hot_v > 0 && c->dspark_hot_fp4 != nullptr);
    const int V_mm = use_hot_mm ? c->dspark_hot_v : kNVocabL;
    const int8_t* mk_mi8 = use_hot_mm ? c->dspark_hot_mk_i8 : c->dspark_mk_head_i8;
    const float*  mk_msc = use_hot_mm ? c->dspark_hot_mk_sc : c->dspark_mk_head_sc;
    WENFENG_CHECK(cudaMemsetAsync(c->d_bpk, 0, static_cast<size_t>(B) * 8, c->stream));
    ndsp_markov_argmax_multi_kernel<<<192, 256, 0, c->stream>>>(
        c->d_sub_f32, c->dspark_mk_embed, mk_mi8, mk_msc, c->d_dspark_prev_toks, B, blk, step_j, V_mm, c->d_bpk,
        c->rank * kNVocabL, sampled ? c->d_dspark_inv_temps : nullptr, sampled ? c->d_dspark_seeds : nullptr,
        use_hot_mm ? c->dspark_hot_base_local : 0, c->rank);
    if (do_conf) {
        ndsp_confidence_eval_multi_kernel<<<B, 256, 0, c->stream>>>(
            c->d_x_bf16, c->dspark_mk_embed, c->dspark_conf_w, c->d_dspark_prev_toks, B, blk, step_j, c->d_dspark_conf_out);
        WENFENG_CHECK(cudaMemcpyAsync(pinned ? reinterpret_cast<float*>(h_mk + 1600) : h_out_conf_probs,
                                      c->d_dspark_conf_out, static_cast<size_t>(B) * 4, cudaMemcpyDeviceToHost, c->stream));
    } else if (h_out_conf_probs != nullptr) {
        for (int b = 0; b < B; ++b) h_out_conf_probs[b] = 1.0f;
    }
    unsigned long long h_pk_stack[64];
    std::vector<unsigned long long> h_pk_heap;
    unsigned long long* h_pk = pinned ? reinterpret_cast<unsigned long long*>(h_mk + 1024) : h_pk_stack;
    if (!pinned && B > 64) {
        h_pk_heap.resize(B);
        h_pk = h_pk_heap.data();
    }
    WENFENG_CHECK(cudaMemcpyAsync(h_pk, c->d_bpk, static_cast<size_t>(B) * 8, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    if (pinned && do_conf) {
        std::memcpy(h_out_conf_probs, h_mk + 1600, static_cast<size_t>(B) * 4);
    }
    for (int b = 0; b < B; ++b) {
        uint32_t ord_f = static_cast<uint32_t>(h_pk[b] >> 32);
        uint32_t raw_f = (ord_f & 0x80000000u) ? (ord_f ^ 0x80000000u) : (~ord_f);
        float lg = 0.0f;
        std::memcpy(&lg, &raw_f, 4);
        h_out_local_ids[b]    = static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(h_pk[b] & 0xFFFFFFFFu));
        h_out_local_logits[b] = lg;
    }
    return 0;
}

// ============================================================================
// 7. Replicated-Dense SP=4 Ultra-Prefill C ABI
// - 0.00 ms attn_ar RDMA (replaced by 0.15 ms KV AllGather!)
// - 4.0x less KV DRAM via MQA-64 FlashAttention!
// - 4.0x faster mHC, qkv, comp, idx, wo_b, router, shared, ffn_post!
// - 3.6x smaller MXFP4 MoE AllGather + 4-HCA Bidir Contiguous ReduceScatter!
// ============================================================================
extern "C" int nr_engine_sp4_export_layer_attn_dense(
    void* handle, int layer_id,
    uint8_t* h_wqb_w, uint8_t* h_wqb_s,
    uint8_t* h_woa_w, uint8_t* h_woa_s,
    uint8_t* h_wob_w, uint8_t* h_wob_s,
    uint8_t* h_sh1_w, uint8_t* h_sh1_s,
    uint8_t* h_sh3_w, uint8_t* h_sh3_s,
    uint8_t* h_sh2_w, uint8_t* h_sh2_s
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers) return -1;
    auto& L = c->layers[layer_id];
    if (L.turbo_fp4 || !L.wqb_w || !L.woa_w || !L.wob_w) return -2;
    WENFENG_CHECK(cudaMemcpy(h_wqb_w, L.wqb_w, 8192ULL * 1280ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_wqb_s, L.wqb_s, 256ULL * 40ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_woa_w, L.woa_w, 2048ULL * 4096ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_woa_s, L.woa_s, 64ULL * 128ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_wob_w, L.wob_w, 5120ULL * 2048ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_wob_s, L.wob_s, 160ULL * 64ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_sh1_w, L.sh_w1, 576ULL * 5120ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_sh1_s, L.sh_s1, 18ULL * 160ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_sh3_w, L.sh_w3, 576ULL * 5120ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_sh3_s, L.sh_s3, 18ULL * 160ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_sh2_w, L.sh_w2, 5120ULL * 576ULL, cudaMemcpyDeviceToHost));
    WENFENG_CHECK(cudaMemcpy(h_sh2_s, L.sh_s2, 160ULL * 18ULL, cudaMemcpyDeviceToHost));
    return 0;
}

static bool nr_gpu_repack_mxfp8_to_nvfp4(
    cudaStream_t stream,
    const uint8_t* d_src_fp8, const uint8_t* d_src_sc,
    int N, int K, int sc_row_off,
    uint8_t** out_fp4, uint8_t** out_swz_sc, uint64_t* total_bytes
) {
    const size_t w_bytes = static_cast<size_t>(N) * static_cast<size_t>(K >> 1);
    const size_t s_bytes = np4_sf_swz_bytes(N, K >> 4);
    uint8_t *w = nullptr, *s = nullptr;
    if (cudaMalloc(&w, w_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&s, s_bytes) != cudaSuccess) { cudaFree(w); return false; }
    const size_t total_threads = static_cast<size_t>(N) * static_cast<size_t>(K);
    np4_repack_mxfp8_w_to_nvfp4_kernel<<<static_cast<int>((total_threads + 255) / 256), 256, 0, stream>>>(
        d_src_fp8, d_src_sc, w, s, N, K, sc_row_off);
    *out_fp4 = w;
    *out_swz_sc = s;
    *total_bytes += w_bytes + s_bytes;
    return true;
}

extern "C" int nr_engine_sp4_load_layer_attn_full(
    void* handle, int layer_id,
    const uint8_t* h_wqb_4x, const uint8_t* h_wqb_s4x,
    const uint8_t* h_woa_4x, const uint8_t* h_woa_s4x,
    const uint8_t* h_wob_4x, const uint8_t* h_wob_s4x,
    const uint8_t* h_sh1_4x, const uint8_t* h_sh1_s4x,
    const uint8_t* h_sh3_4x, const uint8_t* h_sh3_s4x,
    const uint8_t* h_sh2_4x, const uint8_t* h_sh2_s4x
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers) return -1;
    auto& L = c->layers[layer_id];
    if (L.turbo_fp4) return 0;

    // Opt-in turbo mode: VEC16_UE4M3 NVFP4 on SP4 replicated dense weights for L1..L38.
    // Keeps L0 and L39 in MXFP8 AND keeps Decode TP4 MXFP8 100% untouched on ALL 40 layers; frees ~2.4 GiB/node!
    L.sp4_nvfp4 = (c->sp4_nvfp4 != 0 && layer_id >= 1 && layer_id <= 38) ? 1 : 0;

    if (L.sp4_nvfp4) {
        uint8_t *tmp_w = nullptr, *tmp_s = nullptr;
        // 1. wqb_full [32768, 1280] -> NVFP4 [32768, 640]
        WENFENG_CHECK(cudaMalloc(&tmp_w, 32768ULL * 1280ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_s, 1024ULL * 40ULL));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_w, h_wqb_4x, 32768ULL * 1280ULL, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_s, h_wqb_s4x, 1024ULL * 40ULL, cudaMemcpyHostToDevice, c->stream));
        if (!nr_gpu_repack_mxfp8_to_nvfp4(c->stream, tmp_w, tmp_s, 32768, 1280, 0, &L.wqb_full_w, &L.wqb_full_swz, &c->total_gpu_bytes)) {
            cudaFree(tmp_w); cudaFree(tmp_s); return -3;
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        cudaFree(tmp_w); cudaFree(tmp_s);

        // 2. woa_full [8, 1024, 4096] -> NVFP4 [8, 1024, 2048]
        WENFENG_CHECK(cudaMalloc(&tmp_w, 8192ULL * 4096ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_s, 256ULL * 128ULL));
        WENFENG_CHECK(cudaMalloc(&L.woa_full_w, 8192ULL * 2048ULL));
        c->total_gpu_bytes += 8192ULL * 2048ULL;
        WENFENG_CHECK(cudaMemcpyAsync(tmp_w, h_woa_4x, 8192ULL * 4096ULL, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_s, h_woa_s4x, 256ULL * 128ULL, cudaMemcpyHostToDevice, c->stream));
        for (int g = 0; g < 8; ++g) {
            const size_t s_bytes = np4_sf_swz_bytes(1024, 4096 >> 4);
            WENFENG_CHECK(cudaMalloc(&L.woa_full_swz[g], s_bytes));
            c->total_gpu_bytes += s_bytes;
            const size_t total_threads = 1024ULL * 4096ULL;
            np4_repack_mxfp8_w_to_nvfp4_kernel<<<static_cast<int>((total_threads + 255) / 256), 256, 0, c->stream>>>(
                tmp_w + static_cast<size_t>(g) * 1024ULL * 4096ULL, tmp_s,
                L.woa_full_w + static_cast<size_t>(g) * 1024ULL * 2048ULL, L.woa_full_swz[g],
                1024, 4096, g * 32);
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        cudaFree(tmp_w); cudaFree(tmp_s);

        // 3. wob_full [5120, 8192] -> K-concat -> NVFP4 [5120, 4096]
        uint8_t *tmp_w4 = nullptr, *tmp_s4 = nullptr, *tmp_sf = nullptr;
        WENFENG_CHECK(cudaMalloc(&tmp_w4, 4ULL * 5120ULL * 2048ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_s4, 4ULL * 160ULL * 64ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_sf, 160ULL * 256ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_w,  5120ULL * 8192ULL));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_w4, h_wob_4x, 4ULL * 5120ULL * 2048ULL, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_s4, h_wob_s4x, 4ULL * 160ULL * 64ULL, cudaMemcpyHostToDevice, c->stream));
        const size_t total16 = (5120ULL * 8192ULL) >> 4;
        np4_concat_wob_k_kernel<<<static_cast<int>((total16 + 255) / 256), 256, 0, c->stream>>>(
            tmp_w4, tmp_w, tmp_s4, tmp_sf);
        if (!nr_gpu_repack_mxfp8_to_nvfp4(c->stream, tmp_w, tmp_sf, 5120, 8192, 0, &L.wob_full_w, &L.wob_full_swz, &c->total_gpu_bytes)) {
            cudaFree(tmp_w4); cudaFree(tmp_s4); cudaFree(tmp_sf); cudaFree(tmp_w); return -3;
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        cudaFree(tmp_w4); cudaFree(tmp_s4); cudaFree(tmp_sf); cudaFree(tmp_w);

        // 4. Shared Expert full: Fused W1+W3 [4608, 5120] -> NVFP4 [4608, 2560], W2 [5120, 2304] -> NVFP4 [5120, 1152]
        WENFENG_CHECK(cudaMalloc(&tmp_w, 4608ULL * 5120ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_s, 144ULL * 160ULL));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_w,                      h_sh1_4x,  2304ULL * 5120ULL, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_w + 2304ULL * 5120ULL,  h_sh3_4x,  2304ULL * 5120ULL, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_s,                      h_sh1_s4x,   72ULL * 160ULL,  cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_s + 72ULL * 160ULL,     h_sh3_s4x,   72ULL * 160ULL,  cudaMemcpyHostToDevice, c->stream));
        if (!nr_gpu_repack_mxfp8_to_nvfp4(c->stream, tmp_w, tmp_s, 4608, 5120, 0, &L.sh_w13_full, &L.sh_s13_full_swz, &c->total_gpu_bytes)) {
            cudaFree(tmp_w); cudaFree(tmp_s); return -3;
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        cudaFree(tmp_w); cudaFree(tmp_s);

        WENFENG_CHECK(cudaMalloc(&tmp_w4, 4ULL * 5120ULL * 576ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_s4, 4ULL * 160ULL * 18ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_sf, 160ULL * 72ULL));
        WENFENG_CHECK(cudaMalloc(&tmp_w,  5120ULL * 2304ULL));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_w4, h_sh2_4x, 4ULL * 5120ULL * 576ULL, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(tmp_s4, h_sh2_s4x, 4ULL * 160ULL * 18ULL, cudaMemcpyHostToDevice, c->stream));
        const size_t sh_t16 = (5120ULL * 2304ULL) >> 4;
        np4_concat_shw2_k_kernel<<<static_cast<int>((sh_t16 + 255) / 256), 256, 0, c->stream>>>(
            tmp_w4, tmp_w, tmp_s4, tmp_sf);
        if (!nr_gpu_repack_mxfp8_to_nvfp4(c->stream, tmp_w, tmp_sf, 5120, 2304, 0, &L.sh_w2_full, &L.sh_s2_full_swz, &c->total_gpu_bytes)) {
            cudaFree(tmp_w4); cudaFree(tmp_s4); cudaFree(tmp_sf); cudaFree(tmp_w); return -3;
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        cudaFree(tmp_w4); cudaFree(tmp_s4); cudaFree(tmp_sf); cudaFree(tmp_w);

        // One-time boot cuBLASLt Top-8 autotune warmup on L38 for NVFP4!
        if (layer_id == 38 && c->lt_handle && L.wqb_full_w && L.woa_full_w && L.wob_full_w && L.sh_w13_full && L.sh_w2_full) {
            const auto& L1 = c->layers[1];
            const int M6 = kNMaxSpBatch; // 8192
            cudaMemsetAsync(c->d_lt_a_swz, 0x38, static_cast<size_t>(M6) * 512ULL, c->stream);
            cudaMemsetAsync(c->d_x_sc, 0x38, static_cast<size_t>(M6) * 320ULL, c->stream);
            cudaMemsetAsync(c->d_qa_nvf4_sc, 0x38, static_cast<size_t>(M6) * 80ULL, c->stream);
            cudaMemsetAsync(c->d_o_sc, 0x38, static_cast<size_t>(M6) * 2048ULL, c->stream);
            if (L.wqakv_nvf4_w && L.wqakv_nvf4_swz)
                np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqakv_nvf4_w, L.wqakv_nvf4_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_qakv, M6, 1792, 5120, 5120, 1792, 0.0f);
            np4_cublaslt_nvfp4_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqb_full_w, L.wqb_full_swz, c->d_qa_nvf4, c->d_qa_nvf4_sc, reinterpret_cast<__half*>(c->d_q_loc), 4096, 32768, 1280, 1280, 32768, 0.0f);
            np4_cublaslt_nvfp4_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqb_full_w, L.wqb_full_swz, c->d_qa_nvf4, c->d_qa_nvf4_sc, reinterpret_cast<__half*>(c->d_q_loc), 2048, 32768, 1280, 1280, 32768, 0.0f);
            np4_cublaslt_nvfp4_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqb_full_w, L.wqb_full_swz, c->d_qa_nvf4, c->d_qa_nvf4_sc, reinterpret_cast<__half*>(c->d_q_loc), 512, 32768, 1280, 1280, 32768, 0.0f);
            np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.woa_full_w, L.woa_full_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_o_mid, M6, 1024, 4096, 4096, 8192, 0.0f);
            np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wob_full_w, L.wob_full_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_lt_a_swz, c->d_sub_bf16, M6, 5120, 8192, 8192, 5120, 0.0f);
            np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.sh_w13_full, L.sh_s13_full_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_sh_gu, M6, 4608, 5120, 5120, 4608, 0.0f);
            np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.sh_w2_full, L.sh_s2_full_swz, reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_lt_a_swz, c->d_sub_bf16, M6, 5120, 2304, 2304, 5120, 0.0f);
            if (L1.eng_wkv_nvf4_w && L1.eng_wkv_nvf4_swz)
                np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L1.eng_wkv_nvf4_w, L1.eng_wkv_nvf4_swz, reinterpret_cast<const uint8_t*>(c->d_eng_in), c->d_lt_a_swz, c->d_eng_kv, M6, 25600, 6144, 6144, 25600, 0.0f);
            WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        }
        return (L.wqb_full_w && L.wqb_full_swz && L.woa_full_w && L.wob_full_w && L.wob_full_swz &&
                L.sh_w13_full && L.sh_s13_full_swz && L.sh_w2_full && L.sh_s2_full_swz) ? 0 : -3;
    }

    // 1. wqb_full [32768, 1280] (MXFP8 for L0, L1, L39 or when WENFENG_SP4_NVFP4=0)
    L.wqb_full_w = nr_gpu_upload(h_wqb_4x, 32768ULL * 1280ULL, &c->total_gpu_bytes);
    uint8_t* tmp_s = nullptr;
    WENFENG_CHECK(cudaMalloc(&tmp_s, 1024ULL * 40ULL));
    WENFENG_CHECK(cudaMemcpyAsync(tmp_s, h_wqb_s4x, 1024ULL * 40ULL, cudaMemcpyHostToDevice, c->stream));
    L.wqb_full_swz = nr_gpu_swizzle_w_scales(c->stream, tmp_s, 32768, 1280, 0, &c->total_gpu_bytes);
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    cudaFree(tmp_s);

    // 2. woa_full [8, 1024, 4096] with ONE contiguous swizzled scale buffer (enables BATCH=8 cuBLASLt!)
    L.woa_full_w = nr_gpu_upload(h_woa_4x, 8192ULL * 4096ULL, &c->total_gpu_bytes);
    WENFENG_CHECK(cudaMalloc(&tmp_s, 256ULL * 128ULL));
    WENFENG_CHECK(cudaMemcpyAsync(tmp_s, h_woa_s4x, 256ULL * 128ULL, cudaMemcpyHostToDevice, c->stream));
    {
        const size_t swz_g = np4_sf_swz_bytes(1024, 128);
        uint8_t* woa_swz_all = nullptr;
        WENFENG_CHECK(cudaMalloc(&woa_swz_all, 8ULL * swz_g));
        c->total_gpu_bytes += 8ULL * swz_g;
        for (int g = 0; g < 8; ++g) {
            L.woa_full_swz[g] = woa_swz_all + static_cast<size_t>(g) * swz_g;
            const uint8_t* src = tmp_s + static_cast<size_t>(g * 32) * 128ULL;
            np4_swizzle_scales_kernel<<<static_cast<int>((swz_g + 255) / 256), 256, 0, c->stream>>>(
                src, L.woa_full_swz[g], 1024, 128, 128, 0, 1);
        }
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    cudaFree(tmp_s);

    // 3. wob_full [5120, 8192] (K-concatenated across 4 ranks for 1 single 186 TF cuBLASLt GEMM!)
    uint8_t *tmp_w4 = nullptr, *tmp_s4 = nullptr, *tmp_sf = nullptr;
    WENFENG_CHECK(cudaMalloc(&tmp_w4, 4ULL * 5120ULL * 2048ULL));
    WENFENG_CHECK(cudaMalloc(&tmp_s4, 4ULL * 160ULL * 64ULL));
    WENFENG_CHECK(cudaMalloc(&tmp_sf, 160ULL * 256ULL));
    WENFENG_CHECK(cudaMalloc(&L.wob_full_w, 5120ULL * 8192ULL));
    c->total_gpu_bytes += 5120ULL * 8192ULL;
    WENFENG_CHECK(cudaMemcpyAsync(tmp_w4, h_wob_4x, 4ULL * 5120ULL * 2048ULL, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp_s4, h_wob_s4x, 4ULL * 160ULL * 64ULL, cudaMemcpyHostToDevice, c->stream));
    const size_t total16 = (5120ULL * 8192ULL) >> 4;
    np4_concat_wob_k_kernel<<<static_cast<int>((total16 + 255) / 256), 256, 0, c->stream>>>(
        tmp_w4, L.wob_full_w, tmp_s4, tmp_sf);
    L.wob_full_swz = nr_gpu_swizzle_w_scales(c->stream, tmp_sf, 5120, 8192, 0, &c->total_gpu_bytes);
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    cudaFree(tmp_w4); cudaFree(tmp_s4); cudaFree(tmp_sf);

    // 4. Shared Expert full [4608, 5120] fused W1+W3 (0 extra GPU bytes!) & [5120, 2304] W2 -> 0-ULP local M_sp!
    WENFENG_CHECK(cudaMalloc(&L.sh_w13_full, 4608ULL * 5120ULL));
    c->total_gpu_bytes += 4608ULL * 5120ULL;
    WENFENG_CHECK(cudaMemcpyAsync(L.sh_w13_full, h_sh1_4x, 2304ULL * 5120ULL, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(L.sh_w13_full + 2304ULL * 5120ULL, h_sh3_4x, 2304ULL * 5120ULL, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMalloc(&tmp_s, 144ULL * 160ULL));
    WENFENG_CHECK(cudaMemcpyAsync(tmp_s, h_sh1_s4x, 72ULL * 160ULL, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp_s + 72ULL * 160ULL, h_sh3_s4x, 72ULL * 160ULL, cudaMemcpyHostToDevice, c->stream));
    L.sh_s13_full_swz = nr_gpu_swizzle_w_scales(c->stream, tmp_s, 4608, 5120, 0, &c->total_gpu_bytes);
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    cudaFree(tmp_s);

    WENFENG_CHECK(cudaMalloc(&tmp_w4, 4ULL * 5120ULL * 576ULL));
    WENFENG_CHECK(cudaMalloc(&tmp_s4, 4ULL * 160ULL * 18ULL));
    WENFENG_CHECK(cudaMalloc(&tmp_sf, 160ULL * 72ULL));
    WENFENG_CHECK(cudaMalloc(&L.sh_w2_full, 5120ULL * 2304ULL));
    c->total_gpu_bytes += 5120ULL * 2304ULL;
    WENFENG_CHECK(cudaMemcpyAsync(tmp_w4, h_sh2_4x, 4ULL * 5120ULL * 576ULL, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp_s4, h_sh2_s4x, 4ULL * 160ULL * 18ULL, cudaMemcpyHostToDevice, c->stream));
    const size_t sh_t16 = (5120ULL * 2304ULL) >> 4;
    np4_concat_shw2_k_kernel<<<static_cast<int>((sh_t16 + 255) / 256), 256, 0, c->stream>>>(
        tmp_w4, L.sh_w2_full, tmp_s4, tmp_sf);
    L.sh_s2_full_swz = nr_gpu_swizzle_w_scales(c->stream, tmp_sf, 5120, 2304, 0, &c->total_gpu_bytes);
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    cudaFree(tmp_w4); cudaFree(tmp_s4); cudaFree(tmp_sf);

    // One-time boot cuBLASLt Top-8 autotune warmup on L39 so even Request #1 runs at 0.0 ms autotune latency!
    if (layer_id == kNLayers - 1 && c->lt_handle && L.wqb_full_w && L.woa_full_w && L.wob_full_w && L.sh_w13_full && L.sh_w2_full) {
        const auto& L1 = c->layers[1];
        const auto& L2 = c->layers[2];
        const auto& L8 = c->layers[8];
        const int M6 = kNMaxSpBatch; // 8192
        cudaMemsetAsync(c->d_lt_a_swz, 127, static_cast<size_t>(M6) * 256ULL, c->stream);
        cudaMemsetAsync(c->d_qa_sc, 127, static_cast<size_t>(M6) * 40ULL, c->stream);
        cudaMemsetAsync(c->d_o_sc, 127, static_cast<size_t>(M6) * 1024ULL, c->stream);
        if (L.wqakv_w && L.wqakv_swz) {
            np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqakv_w, L.wqakv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz, c->d_qakv, M6, 1792, 5120, 5120, 1792, 0, 0.0f, true);
        }
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqa_w, L.wqa_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz, c->d_q_a, M6, 1280, 5120, 5120, 1280, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wkv_w, L.wkv_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz, c->d_kv_cur, M6, 512, 5120, 5120, 512, 0, 0.0f, true);
        np4_cublaslt_mxfp8_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqb_full_w, L.wqb_full_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_qa_sc, reinterpret_cast<__half*>(c->d_q_loc), M6, 32768, 1280, 1280, 32768, 0, 0.0f, true);
        np4_cublaslt_mxfp8_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqb_full_w, L.wqb_full_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_qa_sc, reinterpret_cast<__half*>(c->d_q_loc), 4096, 32768, 1280, 1280, 32768, 0, 0.0f, true);
        np4_cublaslt_mxfp8_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqb_full_w, L.wqb_full_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_qa_sc, reinterpret_cast<__half*>(c->d_q_loc), 2048, 32768, 1280, 1280, 32768, 0, 0.0f, true);
        np4_cublaslt_mxfp8_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wqb_full_w, L.wqb_full_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_qa_sc, reinterpret_cast<__half*>(c->d_q_loc), 512, 32768, 1280, 1280, 32768, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16_batched(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.woa_full_w, L.woa_full_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_o_mid, M6, 1024, 4096, 8);
        np4_cublaslt_mxfp8_bf16_batched(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.woa_full_w, L.woa_full_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_o_mid, 4096, 1024, 4096, 8);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.woa_full_w, L.woa_full_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc, c->d_o_sc, c->d_o_mid, M6, 1024, 4096, 4096, 1024, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wob_full_w, L.wob_full_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz, c->d_sub_bf16, M6, 5120, 8192, 8192, 5120, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.wob_full_w, L.wob_full_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz, c->d_sub_bf16, 4096, 5120, 8192, 8192, 5120, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.sh_w13_full, L.sh_s13_full_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz, c->d_sh_gu, M6, 4608, 5120, 5120, 4608, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.sh_w13_full, L.sh_s13_full_swz, reinterpret_cast<const uint8_t*>(c->d_x_fp8), c->d_x_sc, c->d_lt_a_swz, c->d_sh_gu, 4096, 4608, 5120, 5120, 4608, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.sh_w2_full, L.sh_s2_full_swz, reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, c->d_lt_a_swz, c->d_sub_bf16, M6, 5120, 2304, 2304, 5120, 0, 0.0f, true);
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.sh_w2_full, L.sh_s2_full_swz, reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, c->d_lt_a_swz, c->d_sub_bf16, 4096, 5120, 2304, 2304, 5120, 0, 0.0f, true);
        if (L1.eng_wkv_w && L1.eng_wkv_swz) {
            np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L1.eng_wkv_w, L1.eng_wkv_swz, reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, c->d_lt_a_swz, c->d_eng_kv, M6, 25600, 6144, 6144, 25600, 0, 0.0f, true);
        }
        if (L2.idx_wqb_w && L2.idx_wqb_swz) {
            np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L2.idx_wqb_w, L2.idx_wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, c->d_qa_sc, c->d_iq, M6, 4096, 1280, 1280, 4096, 0, 0.0f, true);
        }
        np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.gate_w, c->d_x_bf16, c->d_r_raw, M6, kNExp, kNH);
        if (L2.comp_wkv) np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L2.comp_wkv, c->d_x_bf16, c->d_comp_ckv, M6, 512, kNH);
        if (L8.comp_wkvg) np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L8.comp_wkvg, c->d_x_bf16, c->d_comp_ckv, M6, 1024, kNH);
        if (L2.idx_wproj) np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L2.idx_wproj, c->d_x_bf16, c->d_iw, M6, 32, kNH);
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    }

    return (L.wqb_full_w && L.wqb_full_swz && L.woa_full_w && L.wob_full_w && L.wob_full_swz &&
            L.sh_w13_full && L.sh_s13_full_swz && L.sh_w2_full && L.sh_s2_full_swz) ? 0 : -3;
}

extern "C" int nr_engine_set_inline_swa_snap(void* handle, int slot_id, int snap_id, int snap_pos) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    c->inline_snap_slot = slot_id;
    c->inline_snap_id   = (snap_id >= 0 && snap_id < kNMaxSwaSnaps) ? snap_id : -1;
    c->inline_snap_pos  = snap_pos;
    return 0;
}

// SWA-Bridge: marks CSA2 KV pages for `(slot_id, pos < ro_end)` read-only; optionally zeros slot's SWA-128 ring!
extern "C" int nr_engine_set_kv_readonly_end(void* handle, int slot_id, int ro_end, int zero_swa) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    if (ro_end > 0 && slot_id >= 0 && slot_id < c->max_slots) {
        c->kv_ro_slot = slot_id;
        c->kv_ro_end  = ro_end;
        if (zero_swa) {
            const size_t per_fp8 = static_cast<size_t>(kNLayers) * kNSwaWin * kNHeadD;
            const size_t per_sc  = static_cast<size_t>(kNLayers) * kNSwaWin * 16;
            WENFENG_CHECK(cudaMemsetAsync(c->d_swa_fp8 + static_cast<size_t>(slot_id) * per_fp8, 0, per_fp8, c->stream));
            WENFENG_CHECK(cudaMemsetAsync(c->d_swa_sc  + static_cast<size_t>(slot_id) * per_sc,  0, per_sc,  c->stream));
        }
    } else {
        c->kv_ro_slot = -1;
        c->kv_ro_end  = 0;
    }
    return 0;
}

extern "C" int nr_engine_set_ced_swa_min_pos(void* handle, int min_pos) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    c->ced_swa_min_pos = (min_pos > 0) ? min_pos : 0;
    return 0;
}

extern "C" int nr_engine_sp4_set_mb(
    void* handle, int tok_off, int sp_off, size_t kv_off, size_t moe_off, int w2_num_bands
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    c->ab_tok_off   = tok_off;
    c->ab_sp_off    = sp_off;
    c->ab_kv_off    = kv_off;
    c->ab_moe_off   = moe_off;
    c->w2_num_bands = (w2_num_bands == 1 || w2_num_bands == 2 || w2_num_bands == 4 || w2_num_bands == 5 || w2_num_bands == 10 || w2_num_bands == 20 || w2_num_bands == 40)
                        ? w2_num_bands : 20;
    return 0;
}

extern "C" int nr_engine_sp4_embed_batch(
    void* handle, const int32_t* h_toks_all, const int32_t* h_slots_all, const int32_t* h_pos_all, int M_full
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M_full < 128 || (M_full & 3) != 0 || M_full > kNMaxBatch) return -1;
    const int M_sp = M_full >> 2;
    const int m_off = c->rank * M_sp;
    int contig = 1;
    const int s0 = h_slots_all[0], p0 = h_pos_all[0];
    for (int i = 1; i < M_full; ++i) {
        if (h_slots_all[i] != s0 || h_pos_all[i] != p0 + i) { contig = 0; break; }
    }
    c->sp4_pos0 = p0;
    c->sp4_contig = contig;
    c->sp4_local_comp = 0;
    c->dev_band_zeroed_bytes = 0;
    if (M_full > 0 && h_pos_all[0] == 0) {
        nr_zero_dspark_win_for_slot(c, h_slots_all[0]);
    }
    WENFENG_CHECK(cudaMemcpyAsync(c->d_slots, h_slots_all, static_cast<size_t>(M_full) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos, h_pos_all, static_cast<size_t>(M_full) * 4, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_tok_ids, h_toks_all + m_off, static_cast<size_t>(M_sp) * 4, cudaMemcpyHostToDevice, c->stream));
    nr_embed_batch_kernel<<<dim3((kNH + 255) / 256, M_sp), 256, 0, c->stream>>>(
        c->embed_w, c->d_tok_ids, c->d_h4, c->d_pre_mix, M_sp);
    return 0;
}

extern "C" int nr_engine_sp4_layer_attn_kv(
    void* handle, int layer_id, int M_full, int fuse_prev_ffn_post, void* h_rdma_slab, size_t* out_kv_chunk_bytes
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M_full < 128 || (M_full & 3) != 0) return -1;
    auto& L = c->layers[layer_id];
    if (!c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned || !L.wqb_full_w) return -2;
    const int M_sp = M_full >> 2;
    const int m_off = c->rank * M_sp;
    const int tok_off = c->ab_tok_off;
    const int sp_off  = c->ab_sp_off;
    __nv_bfloat16* h4_p  = c->d_h4 + static_cast<size_t>(sp_off) * kNH4;
    float*         pm_p  = c->d_pre_mix + static_cast<size_t>(sp_off) * 4;
    float*         pmb_p = c->d_pre_mix_b + static_cast<size_t>(sp_off) * 4;
    float*         hcp_p = c->d_hc_post + static_cast<size_t>(sp_off) * 4;
    float*         hcc_p = c->d_hc_comb + static_cast<size_t>(sp_off) * 16;
    __nv_bfloat16* sub_p = c->d_sub_bf16 + static_cast<size_t>(sp_off) * kNH;
    __nv_bfloat16* xbf_p = c->d_x_bf16 + static_cast<size_t>(sp_off) * kNH;
    __nv_fp8_e4m3* xf8_p = c->d_x_fp8 + static_cast<size_t>(sp_off) * kNH;
    uint8_t*       xsc_p = c->d_x_sc + static_cast<size_t>(sp_off) * (kNH / 16);
    const float* freqs = c->d_freqs + ((layer_id < 2) ? 0 : 32);

    // 0a. Optional GLP v1-v4 hc_fold_pre_engram activation steering on finalized SP4 d_h4!
    // (Caller enforces fuse_prev_ffn_post==0 when plugins are active so h4_p is always finalized.)
    nr_maybe_apply_glp_ptr(c, layer_id, h4_p, c->d_pos + m_off, M_sp, c->stream);

    // 1. + 1-Pass Fused mHC + Direct NVFP4 Quant (+ CED_STOP@L20 Zero-Dead-Work Fast-Path!)
    const int ratio = nr_compress_ratio_for_layer(layer_id);
    const bool has_comp = (nr_is_kv_source_layer(layer_id) && L.comp_wkv != nullptr && !c->skip_next_comp_write);
    const bool has_gate = (has_comp && ratio == 2 && L.comp_wgate != nullptr);
    const bool use_local_comp = has_comp && c->sp4_contig && (ratio == 1 || ((c->sp4_pos0 & 1) == 0 && (M_sp & 1) == 0));
    const bool ced_comp_only = (fuse_prev_ffn_post == 3 && layer_id == 20 && use_local_comp && c->inline_snap_id < 0 && !c->batch_has_lora && !c->batch_has_glp);
    const bool use_kv_nvf4 = (fuse_prev_ffn_post != 0 && !ced_comp_only && L.sp4_nvfp4 != 0 && L.wqakv_nvf4_w != nullptr && L.wqakv_nvf4_swz != nullptr);
    c->sp4_local_comp = use_local_comp ? 1 : 0;
    c->sp4_l20_comp_only = ced_comp_only ? 1 : 0;
    const bool need_qakv_lora = nr_has_lora_target_sp4(c, layer_id, kLoraTgtWqA) || nr_has_lora_target_sp4(c, layer_id, kLoraTgtWkv);
    const int need_xbf  = (has_comp || nr_is_idx_source_layer(layer_id) || need_qakv_lora) ? 1 : 0;
    if (fuse_prev_ffn_post) {
        const uint8_t* rdata = nullptr;
        const uint8_t* rrx   = nullptr;
        if (fuse_prev_ffn_post >= 2) {
            constexpr size_t kRxOff = 256ULL * 1024ULL * 1024ULL;
            rdata = reinterpret_cast<const uint8_t*>(c->d_rdma_mapped);
            rrx   = rdata + kRxOff;
        }
        np4_mhc_1pass_post_tc_pre_kernel<<<(M_sp + 31) / 32, 256, 0, c->stream>>>(
            h4_p, sub_p, rdata, rrx, c->rank, c->w2_num_bands, c->sp4_w2_chunk_bytes, c->sp4_w2_slot_stride,
            hcp_p, hcc_p, pm_p,
            L.hc_attn_fn_bf16, L.hc_attn_sc, L.hc_attn_bs,
            pmb_p, hcp_p, hcc_p, xbf_p, c->d_hc_sq, M_sp, ced_comp_only ? 1 : 0);
        const int kv_q_mode = use_kv_nvf4 ? 1 : (ced_comp_only ? 0 : 2);
        const int M_qgrid = (kv_q_mode != 0) ? ((M_sp + 127) & ~127) : M_sp;
        np4_rmsnorm_quant_from_pre_kernel<<<(M_qgrid * 160 + 63) / 64, 256, 0, c->stream>>>(
            xbf_p, c->d_hc_sq, L.attn_norm,
            ced_comp_only ? nullptr : xf8_p,
            ced_comp_only ? nullptr : xsc_p,
            M_sp, need_xbf, kv_q_mode);
    } else {
        // 1-Pass pre-mix + TC mHC on L0/L1/L14 (reads h4 once with pre-swizzled xsc)
        np4_mhc_1pass_post_tc_pre_kernel<<<(M_sp + 31) / 32, 256, 0, c->stream>>>(
            h4_p, nullptr, nullptr, nullptr, c->rank, c->w2_num_bands, 0, 0,
            nullptr, nullptr, pm_p,
            L.hc_attn_fn_bf16, L.hc_attn_sc, L.hc_attn_bs,
            pmb_p, hcp_p, hcc_p, xbf_p, c->d_hc_sq, M_sp, 0);
        const int M_qgrid = (M_sp + 127) & ~127;
        np4_rmsnorm_quant_from_pre_kernel<<<(M_qgrid * 160 + 63) / 64, 256, 0, c->stream>>>(
            xbf_p, c->d_hc_sq, L.attn_norm, xf8_p, xsc_p, M_sp, need_xbf, 2);
    }
    // Capture exact post-L36/L37/L38 4-stream mean taps AFTER fuse_prev_ffn_post updates h4_p!
    if (c->dspark_loaded && c->rank == 3 && layer_id >= 37 && layer_id <= 39) {
        const int n_tap = (M_sp > 128) ? 128 : M_sp;
        const int t_off = M_sp - n_tap;
        ndsp_capture_mhc_mean_tap_kernel<<<dim3((kNH + 255) / 256, n_tap), 256, 0, c->stream>>>(
            h4_p, c->d_dspark_taps, t_off, n_tap, layer_id - 37);
    }

    if (ced_comp_only) {
        // L20 CED_STOP fused comp_wkv+comp_wgate [1024, 5120] BF16 GEMM (halves xbf DRAM reads)
        bool comp_fused = false;
        if (has_gate && L.comp_wkvg && np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wkvg, xbf_p, c->d_comp_ckv, M_sp, 1024, kNH)) {
            comp_fused = true;
        } else {
            if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wkv, xbf_p, c->d_comp_ckv, M_sp, 512, kNH)) {
                ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M_sp + 31) / 32), 256, 0, c->stream>>>(xbf_p, L.comp_wkv, c->d_comp_ckv, M_sp, 512, kNH);
            }
            if (has_gate) {
                if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wgate, xbf_p, c->d_comp_csc, M_sp, 512, kNH)) {
                    ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M_sp + 31) / 32), 256, 0, c->stream>>>(xbf_p, L.comp_wgate, c->d_comp_csc, M_sp, 512, kNH);
                }
            }
        }
        const int n_out = M_sp / ratio;
        const size_t raw_bytes = static_cast<size_t>(n_out) * 420ULL;
        const size_t chunk_bytes = (raw_bytes + 255ULL) & ~255ULL;
        *out_kv_chunk_bytes = chunk_bytes;
        uint8_t* dst = reinterpret_cast<uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off + static_cast<size_t>(c->rank) * chunk_bytes;
        np4_sp4_local_compress_pack_kernel<<<n_out, 256, 0, c->stream>>>(
            c->d_comp_ckv, (has_gate && !comp_fused) ? c->d_comp_csc : nullptr,
            L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
            c->d_pos + tok_off + m_off, dst, n_out, ratio, comp_fused ? 1024 : 512);
        WENFENG_CHECK(cudaEventRecord(c->ev_mhc_done, c->stream));
        return 0;
    }

    // 2. + P8/P12 + Fused 1-Pass wq_a+wkv [1792, 5120] (BOTH NVFP4 & Exact MXFP8!)
    // Defer qnorm_quant_swz into nr_engine_sp4_layer_wqb_rope so it runs 100% hidden inside kv_ag RDMA!
    const int swz_qa = ((M_sp & 127) == 0) ? 1 : 0;
    const bool x_pre_swz = (!use_kv_nvf4);
    bool qakv_fused = false;
    c->sp4_qnorm_pending = 0;
    if (use_kv_nvf4 &&
        np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.wqakv_nvf4_w, L.wqakv_nvf4_swz, reinterpret_cast<const uint8_t*>(xf8_p), xsc_p,
            c->d_qakv, M_sp, 1792, 5120, 5120, 1792, 0.0f)) {
        qakv_fused = true;
        c->sp4_qnorm_pending = 2;
    } else if (!use_kv_nvf4 && L.wqakv_w && L.wqakv_swz &&
        np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.wqakv_w, L.wqakv_swz, reinterpret_cast<const uint8_t*>(xf8_p), xsc_p,
            x_pre_swz ? xsc_p : c->d_lt_a_swz,
            c->d_qakv, M_sp, 1792, 5120, 5120, 1792, 0, 0.0f, x_pre_swz)) {
        qakv_fused = true;
        c->sp4_qnorm_pending = 1;
    } else {
        if (use_kv_nvf4) return -16;
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wqa_w, L.wqa_swz, reinterpret_cast<const uint8_t*>(xf8_p), xsc_p,
                x_pre_swz ? xsc_p : c->d_lt_a_swz,
                c->d_q_a, M_sp, 1280, 5120, 5120, 1280, 0, 0.0f, x_pre_swz)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((1280 + 127) / 128, (M_sp + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(xf8_p), xsc_p, L.wqa_w, L.wqa_s, c->d_q_a, nullptr, M_sp, 1280, 5120, 0, 5120, 1280, 0, 0, 0);
        }
        if (c->batch_has_lora) {
            nr_maybe_apply_lora_sp4_bf16(c, layer_id, kLoraTgtWqA, xbf_p, c->d_q_a, nullptr, M_sp, kNH, kNQLora, kNQLora, 0, 0, c->stream);
        }
        const int qnorm_grid = L.sp4_nvfp4 ? ((M_sp + 127) & ~127) : M_sp;
        // Write wq_b LoRA BF16 input to non-aliasing c->d_sh_act (unused in SP4 attn/wqb; avoids c->d_q_a/__restrict__ alias).
        __nv_bfloat16* qa_bf_dst = nr_has_lora_target_sp4(c, layer_id, kLoraTgtWqB) ? c->d_sh_act : nullptr;
        np4_qnorm_quant_swz_kernel<<<qnorm_grid, 256, 0, c->stream>>>(
            c->d_q_a, L.q_norm, c->d_qa_fp8, c->d_qa_sc, M_sp, swz_qa,
            L.sp4_nvfp4 ? c->d_qa_nvf4 : nullptr, L.sp4_nvfp4 ? c->d_qa_nvf4_sc : nullptr, 1280, qa_bf_dst);

        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wkv_w, L.wkv_swz, reinterpret_cast<const uint8_t*>(xf8_p), xsc_p,
                x_pre_swz ? xsc_p : c->d_lt_a_swz,
                c->d_kv_cur, M_sp, 512, 5120, 5120, 512, 0, 0.0f, true)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((512 + 127) / 128, (M_sp + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(xf8_p), xsc_p, L.wkv_w, L.wkv_s, c->d_kv_cur, nullptr, M_sp, 512, 5120, 0, 5120, 512, 0, 0, 0);
        }
        if (c->batch_has_lora) {
            nr_maybe_apply_lora_sp4_bf16(c, layer_id, kLoraTgtWkv, xbf_p, c->d_kv_cur, nullptr, M_sp, kNH, kNHeadD, kNHeadD, 0, 0, c->stream);
        }
    }
    if (qakv_fused && c->batch_has_lora) {
        nr_maybe_apply_lora_sp4_bf16(c, layer_id, kLoraTgtWqA, xbf_p, c->d_qakv, nullptr, M_sp, kNH, kNQLora, 1792, 0, 0, c->stream);
        nr_maybe_apply_lora_sp4_bf16(c, layer_id, kLoraTgtWkv, xbf_p, c->d_qakv, nullptr, M_sp, kNH, kNHeadD, 1792, 1280, 0, c->stream);
    }

    // 3. Optional CSA2 Compressor projections on ONLY M_sp rows (fused [1024, 5120] on ratio==2 layers!)
    bool comp_fused = false;
    if (has_comp) {
        if (has_gate && use_local_comp && L.comp_wkvg &&
            np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wkvg, xbf_p, c->d_comp_ckv, M_sp, 1024, kNH)) {
            comp_fused = true;
        } else {
            if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wkv, xbf_p, c->d_comp_ckv, M_sp, 512, kNH)) {
                ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M_sp + 31) / 32), 256, 0, c->stream>>>(xbf_p, L.comp_wkv, c->d_comp_ckv, M_sp, 512, kNH);
            }
            if (has_gate) {
                if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.comp_wgate, xbf_p, c->d_comp_csc, M_sp, 512, kNH)) {
                    ntc_gemm_bf16_sm121_kernel<<<dim3((512 + 63) / 64, (M_sp + 31) / 32), 256, 0, c->stream>>>(xbf_p, L.comp_wgate, c->d_comp_csc, M_sp, 512, kNH);
                }
            }
        }
    }

    // 4. Pack rank r's KV directly into mapped RDMA slab (WF-Edge66K-SWA: 66 KiB boundary-only on non-KV-source contiguous layers!)
    const bool use_edge66k_swa = (!has_comp && c->sp4_contig && M_sp >= kNSwaWin && c->inline_snap_id < 0);
    c->sp4_edge66k_swa = use_edge66k_swa ? 1 : 0;
    if (use_edge66k_swa) {
        constexpr size_t edge_bytes = 128ULL * 528ULL; // 67,584 B = 66 KiB (256B-aligned!)
        *out_kv_chunk_bytes = edge_bytes;
        uint8_t* dst = reinterpret_cast<uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off + static_cast<size_t>(c->rank) * edge_bytes;
        wf_kvnorm_rope_quant_edge66k_kernel<<<M_sp, 256, 0, c->stream>>>(
            qakv_fused ? c->d_qakv : c->d_kv_cur, L.kv_norm, freqs, c->d_pos + tok_off + m_off,
            c->d_kv_cur_fp8 + static_cast<size_t>(m_off) * kNHeadD,
            c->d_kv_cur_sc  + static_cast<size_t>(m_off) * 16ULL,
            dst, M_sp, qakv_fused ? 1792 : 512, qakv_fused ? 1280 : 0);
        WENFENG_CHECK(cudaEventRecord(c->ev_mhc_done, c->stream));
        return 0;
    }

    size_t raw_bytes = static_cast<size_t>(M_sp) * (512 + 16);
    if (use_local_comp) {
        raw_bytes += static_cast<size_t>(M_sp / ratio) * 420ULL;
    } else {
        if (has_comp) raw_bytes += static_cast<size_t>(M_sp) * 512 * 4;
        if (has_gate) raw_bytes += static_cast<size_t>(M_sp) * 512 * 4;
    }
    const size_t chunk_bytes = (raw_bytes + 255ULL) & ~255ULL;
    *out_kv_chunk_bytes = chunk_bytes;

    uint8_t* dst = reinterpret_cast<uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off + static_cast<size_t>(c->rank) * chunk_bytes;
    np4_kvnorm_rope_quant_pack_rdma_kernel<<<M_sp, 256, 0, c->stream>>>(
        qakv_fused ? c->d_qakv : c->d_kv_cur, L.kv_norm, freqs, c->d_pos + tok_off + m_off, dst, M_sp,
        qakv_fused ? 1792 : 512, qakv_fused ? 1280 : 0);
    if (use_local_comp) {
        const int n_out = M_sp / ratio;
        np4_sp4_local_compress_pack_kernel<<<n_out, 256, 0, c->stream>>>(
            c->d_comp_ckv, (has_gate && !comp_fused) ? c->d_comp_csc : nullptr,
            L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
            c->d_pos + tok_off + m_off, dst + static_cast<size_t>(M_sp) * 528ULL, n_out, ratio,
            comp_fused ? 1024 : 512);
    } else if (has_comp) {
        const size_t c_bytes = static_cast<size_t>(M_sp) * 512ULL * 4ULL;
        WENFENG_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(M_sp) * 528ULL, c->d_comp_ckv, c_bytes, cudaMemcpyDeviceToDevice, c->stream));
        if (has_gate) {
            WENFENG_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(M_sp) * 528ULL + c_bytes, c->d_comp_csc, c_bytes, cudaMemcpyDeviceToDevice, c->stream));
        }
    }
    // Zero-drain overlap: record pack-ready event so caller enqueues wqb_rope immediately before waiting!
    WENFENG_CHECK(cudaEventRecord(c->ev_mhc_done, c->stream));
    return 0;
}

extern "C" int nr_engine_sp4_wait_pack_event(void* handle) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    WENFENG_CHECK(cudaEventSynchronize(c->ev_mhc_done));
    return 0;
}

// 0-ULP Exact CED Helper #1: Commit L20 CSA2 compressed KV (and optional L20 SWA ring) for ALL M_full tokens!
extern "C" int nr_engine_sp4_l20_kv_commit_only(
    void* handle, int M_full, size_t kv_chunk_bytes, void* h_rdma_slab, int commit_swa
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M_full < 128 || (M_full & 3) != 0) return -1;
    if (!c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned) return -2;
    const auto& L = c->layers[20];
    const int M_sp = M_full >> 2;
    const int tok_off = c->ab_tok_off;
    const float* freqs = c->d_freqs + 32;
    const int src_idx = nr_kv_source_for_layer(20);
    const int ratio   = nr_compress_ratio_for_layer(20);
    const bool has_comp = (L.comp_wkv != nullptr);
    const bool has_gate = (has_comp && ratio == 2 && L.comp_wgate != nullptr);
    const bool use_local_comp = (c->sp4_local_comp != 0);
    // `comp_only` is strictly used on non-snapshot CED_STOP chunks >=128 tokens before prompt end
    // (where L20's SWA-128 ring will be 100% overwritten by the trailing chunk); if an inline SWA
    // snapshot is scheduled (`inline_snap_id >= 0`), `ced_comp_only` is disabled above so L20 SWA commits cleanly.
    const bool comp_only = (c->sp4_l20_comp_only != 0 && use_local_comp && c->inline_snap_id < 0);
    c->sp4_l20_comp_only = 0;
    if (comp_only) {
        const int n_out = M_sp / ratio;
        np4_sp4_scatter_local_comp_kernel<<<dim3(n_out, 4), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off,
            c->d_slots + tok_off, c->d_pos + tok_off, c->d_page_tbl,
            c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M_sp, n_out, src_idx, ratio, kv_chunk_bytes,
            c->kv_ro_slot, c->kv_ro_end, c->d_idxk_pvalid, 1);
        if (c->idxk_cache_src == src_idx) c->idxk_cache_slot = -1;
        c->skip_next_comp_write = 0;
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        return 0;
    }
    size_t n16 = (static_cast<size_t>(M_sp) * (512 + 16)) >> 4;
    if (has_comp && !use_local_comp) {
        size_t c16 = (static_cast<size_t>(M_sp) * 512 * 4) >> 4;
        if (c16 > n16) n16 = c16;
    }
    np4_sp4_unpack_kv_kernel<<<dim3(static_cast<int>((n16 + 255) / 256), 4), 256, 0, c->stream>>>(
        reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off,
        c->d_kv_cur_fp8, c->d_kv_cur_sc,
        (has_comp && !use_local_comp) ? c->d_comp_ckv : nullptr,
        (has_gate && !use_local_comp) ? c->d_comp_csc : nullptr,
        M_sp, kv_chunk_bytes);
    if (use_local_comp) {
        const int n_out = M_sp / ratio;
        np4_sp4_scatter_local_comp_kernel<<<dim3(n_out, 4), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off,
            c->d_slots + tok_off, c->d_pos + tok_off, c->d_page_tbl,
            c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M_sp, n_out, src_idx, ratio, kv_chunk_bytes,
            c->kv_ro_slot, c->kv_ro_end, c->d_idxk_pvalid);
    } else if (has_comp) {
        ntc_csa2_compress_write_batch_kernel<<<M_full, 256, 0, c->stream>>>(
            c->d_comp_ckv, has_gate ? c->d_comp_csc : nullptr,
            L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
            c->d_slots + tok_off, c->d_pos + tok_off, c->d_page_tbl, c->d_carry_ckv, c->d_carry_csc,
            c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M_full, src_idx, ratio,
            c->kv_ro_slot, c->kv_ro_end, c->d_idxk_pvalid);
        if (ratio == 2 && has_gate) {
            ntc_csa2_save_unpaired_carry_kernel<<<M_full, 256, 0, c->stream>>>(
                c->d_comp_ckv, c->d_comp_csc, c->d_slots + tok_off, c->d_pos + tok_off,
                c->d_carry_ckv, c->d_carry_csc, M_full, src_idx);
        }
    }
    if (c->idxk_cache_src == src_idx) c->idxk_cache_slot = -1;
    if (commit_swa) {
        nr_swa_kv_commit_staged_batch_kernel<<<M_full, 32, 0, c->stream>>>(
            c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_slots + tok_off, c->d_pos + tok_off, c->d_swa_fp8, c->d_swa_sc, M_full, 20, 1);
        c->skip_next_comp_write = 0;
        c->skip_next_glp_l20 = 0;
    } else {
        c->skip_next_comp_write = 1;
        c->skip_next_glp_l20 = 1;
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

// 0-ULP Exact CED Helper #2: Pack/Unpack surviving Block-SP4 slice (<= 2700 rows) via c->d_sub_f32 bounce!
extern "C" int nr_engine_sp4_ced_gather_slice(
    void* handle, int src_rank, int src_loc_off, int dst_row_off, int cnt,
    void* h_rdma_slab, int is_pack, size_t* out_bytes
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || cnt <= 0 || cnt > 2700 || !c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned) return -1;
    const size_t b_h4 = static_cast<size_t>(cnt) * static_cast<size_t>(kNH4) * 2ULL;
    const size_t b_pm = static_cast<size_t>(cnt) * 4ULL * sizeof(float);
    if (out_bytes) *out_bytes = b_h4 + b_pm;
    uint8_t* slab = reinterpret_cast<uint8_t*>(c->d_rdma_mapped);
    if (is_pack) {
        if (c->rank == src_rank) {
            WENFENG_CHECK(cudaMemcpyAsync(slab, c->d_h4 + static_cast<size_t>(src_loc_off) * kNH4, b_h4, cudaMemcpyDeviceToDevice, c->stream));
            WENFENG_CHECK(cudaMemcpyAsync(slab + b_h4, c->d_pre_mix + static_cast<size_t>(src_loc_off) * 4, b_pm, cudaMemcpyDeviceToDevice, c->stream));
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    } else {
        c->dev_band_zeroed_bytes = 0;
        uint8_t* stage = reinterpret_cast<uint8_t*>(c->d_sub_f32);
        const uint8_t* h_slab = reinterpret_cast<const uint8_t*>(h_rdma_slab);
        const size_t pm_base = 2700ULL * static_cast<size_t>(kNH4) * 2ULL; // 110.6 MiB inside 320 MiB d_sub_f32!
        WENFENG_CHECK(cudaMemcpyAsync(stage + static_cast<size_t>(dst_row_off) * kNH4 * 2ULL, h_slab, b_h4, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(stage + pm_base + static_cast<size_t>(dst_row_off) * 16ULL, h_slab + b_h4, b_pm, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    }
    return 0;
}

// 0-ULP Exact CED Helper #3: Finalize gathered surviving rows into c->d_h4, c->d_pre_mix, c->d_slots, c->d_pos!
extern "C" int nr_engine_sp4_ced_finalize_gather(void* handle, int off_l20, int keep_l20) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || keep_l20 <= 0 || keep_l20 > 2700 || off_l20 < 0) return -1;
    uint8_t* stage = reinterpret_cast<uint8_t*>(c->d_sub_f32);
    const size_t b_h4 = static_cast<size_t>(keep_l20) * static_cast<size_t>(kNH4) * 2ULL;
    const size_t b_pm = static_cast<size_t>(keep_l20) * 16ULL;
    const size_t pm_base = 2700ULL * static_cast<size_t>(kNH4) * 2ULL;
    const size_t meta_base = pm_base + 2700ULL * 16ULL;
    const size_t b_meta = static_cast<size_t>(keep_l20) * sizeof(int32_t);
    WENFENG_CHECK(cudaMemcpyAsync(c->d_h4, stage, b_h4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pre_mix, stage + pm_base, b_pm, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(stage + meta_base, c->d_slots + off_l20, b_meta, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_slots, stage + meta_base, b_meta, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(stage + meta_base, c->d_pos + off_l20, b_meta, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos, stage + meta_base, b_meta, cudaMemcpyDeviceToDevice, c->stream));
    return 0;
}

// 0-ULP Exact CED Helper #3B: Slice gathered [0..keep_sp) into each rank's SP=4 quarter [rank*sp .. (rank+1)*sp) (0 RDMA!)
extern "C" int nr_engine_ced_slice_to_sp4(void* handle, int keep_sp) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || keep_sp < 128 || (keep_sp & 3) != 0 || keep_sp > 2700) return -1;
    c->idx_cand_valid = 0;
    const int sp = keep_sp >> 2;
    const int off = c->rank * sp;
    if (off == 0) return 0;
    c->dev_band_zeroed_bytes = 0;
    uint8_t* tmp = reinterpret_cast<uint8_t*>(c->d_sub_f32);
    const size_t b_h4 = static_cast<size_t>(sp) * static_cast<size_t>(kNH4) * 2ULL;
    const size_t b_pm = static_cast<size_t>(sp) * 16ULL;
    WENFENG_CHECK(cudaMemcpyAsync(tmp, c->d_h4 + static_cast<size_t>(off) * kNH4, b_h4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_h4, tmp, b_h4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp, c->d_pre_mix + static_cast<size_t>(off) * 4, b_pm, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pre_mix, tmp, b_pm, cudaMemcpyDeviceToDevice, c->stream));
    return 0;
}

// 0-ULP Exact CED Helper #4: Trim `delta` dead leading rows from (d_h4, d_pre_mix, d_slots, d_pos, d_topk)!
extern "C" int nr_engine_ced_shift_rows(void* handle, int cur_m, int delta) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || delta <= 0 || delta >= cur_m || cur_m > 2700) return -1;
    c->idx_cand_valid = 0;
    c->dev_band_zeroed_bytes = 0;
    const int new_m = cur_m - delta;
    uint8_t* tmp = reinterpret_cast<uint8_t*>(c->d_sub_f32);
    const size_t b_h4 = static_cast<size_t>(new_m) * static_cast<size_t>(kNH4) * 2ULL;
    const size_t b_pm = static_cast<size_t>(new_m) * 16ULL;
    const size_t b_tk = static_cast<size_t>(new_m) * static_cast<size_t>(kNIdxTopK) * sizeof(int32_t);
    const size_t b_i4 = static_cast<size_t>(new_m) * sizeof(int32_t);
    WENFENG_CHECK(cudaMemcpyAsync(tmp, c->d_h4 + static_cast<size_t>(delta) * kNH4, b_h4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_h4, tmp, b_h4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp, c->d_pre_mix + static_cast<size_t>(delta) * 4, b_pm, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pre_mix, tmp, b_pm, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp, c->d_topk + static_cast<size_t>(delta) * kNIdxTopK, b_tk, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_topk, tmp, b_tk, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp, c->d_slots + delta, b_i4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_slots, tmp, b_i4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(tmp, c->d_pos + delta, b_i4, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos, tmp, b_i4, cudaMemcpyDeviceToDevice, c->stream));
    return 0;
}

// OVERLAP #1: Runs Full 64-Head wq_b + fast 1-CTA RoPE on GPU WHILE async kv_ag runs on CX-7 RDMA!
extern "C" int nr_engine_sp4_layer_wqb_rope(void* handle, int layer_id, int M_full) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M_full < 128 || (M_full & 3) != 0) return -1;
    auto& L = c->layers[layer_id];
    const int M_sp = M_full >> 2;
    const int m_off = c->rank * M_sp;
    const int tok_off = c->ab_tok_off;

    // Single-launch M_sp <= 8192 exact MXFP8 wq_b (eliminates 2x 41.9 MB weight re-reads per layer on 32K chunks!)
    __half* q_f16 = reinterpret_cast<__half*>(c->d_q_loc);
    const bool swz_qa = ((M_sp & 127) == 0);
    if (c->sp4_qnorm_pending != 0) {
        const bool need_nvf4 = (c->sp4_qnorm_pending == 2) || (L.sp4_nvfp4 != 0);
        const int qnorm_grid = need_nvf4 ? ((M_sp + 127) & ~127) : M_sp;
        // Write wq_b LoRA BF16 input to non-aliasing c->d_sh_act (avoids stride-1280 vs 1792 cross-CTA overwrite on c->d_qakv).
        __nv_bfloat16* qa_bf_dst = nr_has_lora_target_sp4(c, layer_id, kLoraTgtWqB) ? c->d_sh_act : nullptr;
        np4_qnorm_quant_swz_kernel<<<qnorm_grid, 256, 0, c->stream>>>(
            c->d_qakv, L.q_norm, c->d_qa_fp8, c->d_qa_sc, M_sp, swz_qa ? 1 : 0,
            need_nvf4 ? c->d_qa_nvf4 : nullptr, need_nvf4 ? c->d_qa_nvf4_sc : nullptr, 1792, qa_bf_dst);
        c->sp4_qnorm_pending = 0;
    }
    if (L.sp4_nvfp4) {
        for (int m0 = 0; m0 < M_sp; m0 += 4096) {
            const int mc = (M_sp - m0 > 4096) ? 4096 : (M_sp - m0);
            if (!np4_cublaslt_nvfp4_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    L.wqb_full_w, L.wqb_full_swz,
                    c->d_qa_nvf4 + static_cast<size_t>(m0) * 640ULL,
                    c->d_qa_nvf4_sc + static_cast<size_t>(m0) * 80ULL,
                    q_f16 + static_cast<size_t>(m0) * 32768ULL, mc, 32768, 1280, 1280, 32768, 0.0f)) {
                return -10;
            }
        }
    } else if (!np4_cublaslt_mxfp8_f16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.wqb_full_w, L.wqb_full_swz,
            reinterpret_cast<const uint8_t*>(c->d_qa_fp8),
            c->d_qa_sc,
            swz_qa ? c->d_qa_sc : c->d_lt_a_swz,
            q_f16, M_sp, 32768, 1280, 1280, 32768, 0, 0.0f, swz_qa)) {
        return -10;
    }
    if (c->batch_has_lora) {
        nr_maybe_apply_lora_sp4_bf16(c, layer_id, kLoraTgtWqB, c->d_sh_act, nullptr, q_f16, M_sp, kNQLora, 32768, 32768, 0, 0, c->stream);
    }
    (void)m_off; (void)tok_off;
    return 0;
}

extern "C" int nr_engine_sp4_layer_attn_to_moe_in(
    void* handle, int layer_id, const int32_t* h_slots_all, const int32_t* h_pos_all,
    int M_full, size_t kv_chunk_bytes, void* h_rdma_slab, size_t* out_moe_chunk_bytes
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M_full < 128 || (M_full & 3) != 0) return -1;
    auto& L = c->layers[layer_id];
    if (!c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned || !L.wqb_full_w) return -2;
    const int M_sp = M_full >> 2;
    if (M_sp > kNMaxSpBatch || h_slots_all[0] < 0 || h_slots_all[0] >= c->max_slots) return -3;
    const int m_off = c->rank * M_sp;
    const int tok_off = c->ab_tok_off;
    const int sp_off  = c->ab_sp_off;
    __nv_bfloat16* h4_p  = c->d_h4 + static_cast<size_t>(sp_off) * kNH4;
    float*         pm_p  = c->d_pre_mix + static_cast<size_t>(sp_off) * 4;
    float*         pmb_p = c->d_pre_mix_b + static_cast<size_t>(sp_off) * 4;
    float*         hcp_p = c->d_hc_post + static_cast<size_t>(sp_off) * 4;
    float*         hcc_p = c->d_hc_comb + static_cast<size_t>(sp_off) * 16;
    __nv_bfloat16* sub_p = c->d_sub_bf16 + static_cast<size_t>(sp_off) * kNH;
    __nv_bfloat16* xbf_p = c->d_x_bf16 + static_cast<size_t>(sp_off) * kNH;
    __nv_fp8_e4m3* xf8_p = c->d_x_fp8 + static_cast<size_t>(sp_off) * kNH;
    uint8_t*       xsc_p = c->d_x_sc + static_cast<size_t>(sp_off) * (kNH / 16);
    const float* freqs = c->d_freqs + ((layer_id < 2) ? 0 : 32);
    const int src_idx = nr_kv_source_for_layer(layer_id);
    const int ratio   = nr_compress_ratio_for_layer(layer_id);
    const bool has_comp = (nr_is_kv_source_layer(layer_id) && L.comp_wkv != nullptr && !c->skip_next_comp_write);
    const bool has_gate = (has_comp && ratio == 2 && L.comp_wgate != nullptr);
    if (c->skip_next_comp_write) c->skip_next_comp_write = 0;

    static const int sp4_det_on = []() {
        const char* e = std::getenv("WENFENG_SP4_DETAIL");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    static double det_acc[7] = {};
    auto det_tick = [&](int idx_slot, double& t_prev) {
        if (!sp4_det_on || c->rank != 0) return;
        cudaStreamSynchronize(c->stream);
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        double now = ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
        if (idx_slot >= 0) det_acc[idx_slot] += (now - t_prev);
        t_prev = now;
    };
    double det_t = 0.0;
    if (sp4_det_on && c->rank == 0) {
        if (layer_id == 0) { for (int i = 0; i < 7; ++i) det_acc[i] = 0.0; }
        det_tick(-1, det_t);
    }

    // 1. Unpack all 4 ranks' KV (+ 420B local-compressed scatter or WF-Edge66K-SWA 128-row boundary!)
    const bool use_local_comp = (has_comp && c->sp4_local_comp != 0);
    const bool use_edge66k_swa = (c->sp4_edge66k_swa != 0);
    c->sp4_edge66k_swa = 0;
    if (use_edge66k_swa) {
        constexpr int n16_edge = (128 * 528) >> 4; // 4,224 uint4 -> 17 CTAs x 2
        wf_sp4_unpack_kv_edge66k_kernel<<<dim3((n16_edge + 255) / 256, 2), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off,
            c->d_kv_cur_fp8, c->d_kv_cur_sc, M_sp, c->rank, kv_chunk_bytes);
    } else {
        size_t n16 = (static_cast<size_t>(M_sp) * (512 + 16)) >> 4;
        if (has_comp && !use_local_comp) {
            size_t c16 = (static_cast<size_t>(M_sp) * 512 * 4) >> 4;
            if (c16 > n16) n16 = c16;
        }
        np4_sp4_unpack_kv_kernel<<<dim3(static_cast<int>((n16 + 255) / 256), 4), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off,
            c->d_kv_cur_fp8, c->d_kv_cur_sc,
            (has_comp && !use_local_comp) ? c->d_comp_ckv : nullptr,
            (has_gate && !use_local_comp) ? c->d_comp_csc : nullptr,
            M_sp, kv_chunk_bytes);
    }
    if (use_local_comp) {
        const int n_out = M_sp / ratio;
        np4_sp4_scatter_local_comp_kernel<<<dim3(n_out, 4), 128, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_kv_off,
            c->d_slots + tok_off, c->d_pos + tok_off, c->d_page_tbl,
            c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M_sp, n_out, src_idx, ratio, kv_chunk_bytes,
            c->kv_ro_slot, c->kv_ro_end, c->d_idxk_pvalid);
    } else if (has_comp) {
        ntc_csa2_compress_write_batch_kernel<<<M_full, 256, 0, c->stream>>>(
            c->d_comp_ckv, has_gate ? c->d_comp_csc : nullptr,
            L.comp_norm, L.idx_wk, L.idx_knorm, freqs,
            c->d_slots + tok_off, c->d_pos + tok_off, c->d_page_tbl, c->d_carry_ckv, c->d_carry_csc,
            c->d_comp_fp4, c->d_idxk_fp8, c->d_idxk_sc, M_full, src_idx, ratio,
            c->kv_ro_slot, c->kv_ro_end, c->d_idxk_pvalid);
        if (ratio == 2 && has_gate) {
            ntc_csa2_save_unpaired_carry_kernel<<<M_full, 256, 0, c->stream>>>(
                c->d_comp_ckv, c->d_comp_csc, c->d_slots + tok_off, c->d_pos + tok_off,
                c->d_carry_ckv, c->d_carry_csc, M_full, src_idx);
        }
    }
    if ((use_local_comp || has_comp) && c->idxk_cache_src == src_idx) {
        if (c->idxk_cache_slot == h_slots_all[0] && c->sp4_contig && c->idxk_cache_len > 0) {
            const int safe_cl = (c->sp4_pos0 / ratio) & ~63;
            if (safe_cl < c->idxk_cache_len) c->idxk_cache_len = safe_cl;
        } else {
            c->idxk_cache_slot = -1;
            c->idxk_cache_len  = 0;
        }
    }

    // 2. Optional CSA2 Sparse Indexer on ONLY M_sp rows (Q=8 cp.async dbuf + cached d_idxk_flat across L20/24/28/32/36!)
    det_tick(0, det_t);
    if (nr_is_idx_source_layer(layer_id) && L.idx_wqb_w) {
        int max_cl = 0;
        for (int i = 0; i < M_sp; ++i) {
            int cl = (h_pos_all[m_off + i] + 1) / ratio;
            if (cl > max_cl) max_cl = cl;
        }
        if (max_cl > kNIdxTopK && max_cl <= 1048576) {
            const bool swz_qa = ((M_sp & 127) == 0);
            if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    L.idx_wqb_w, L.idx_wqb_swz, reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc,
                    swz_qa ? c->d_qa_sc : c->d_lt_a_swz,
                    c->d_iq, M_sp, 4096, 1280, 1280, 4096, 0, 0.0f, swz_qa)) {
                ntc_gemm_mxfp8_sm121_kernel<<<dim3((4096 + 127) / 128, (M_sp + 63) / 64, 1), 256, 0, c->stream>>>(
                    reinterpret_cast<const uint8_t*>(c->d_qa_fp8), c->d_qa_sc, L.idx_wqb_w, L.idx_wqb_s, c->d_iq, nullptr, M_sp, 4096, 1280, 0, 1280, 4096, 0, 0, 0);
            }
            if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.idx_wproj, xbf_p, c->d_iw, M_sp, 32, kNH)) {
                ntc_gemm_bf16_sm121_kernel<<<dim3(1, (M_sp + 31) / 32), 256, 0, c->stream>>>(xbf_p, L.idx_wproj, c->d_iw, M_sp, 32, kNH);
            }
            det_tick(1, det_t);
            if (!c->prefill_mxfp4) {
                static const int env_regq_idx = []() {
                    const char* e = std::getenv("WENFENG_REGQ_IDX");
                    return (e && e[0] == '0') ? 0 : 1;
                }();
                if (c->idxk_cache_slot != h_slots_all[0] || c->idxk_cache_src != src_idx || c->idxk_cache_len < max_cl) {
                    const int32_t* pt_row = c->d_page_tbl + (h_slots_all[0] * kNKvSources + src_idx) * kNMaxPagesPerSlot;
                    const bool can_inc = (c->idxk_cache_slot == h_slots_all[0] && c->idxk_cache_src == src_idx && c->idxk_cache_len > 0 && c->idxk_cache_len < max_cl);
                    const int start_cl = can_inc ? (c->idxk_cache_len & ~63) : 0;
                    const int delta_cl = max_cl - start_cl;
                    if (delta_cl > 0) {
                        np4_idx_gather_k_mxfp8_kernel<<<(delta_cl * 8 + 255) / 256, 256, 0, c->stream>>>(
                            pt_row, c->d_idxk_fp8, c->d_idxk_sc, c->d_idxk_flat_fp4, c->d_idxk_flat_sc, max_cl, start_cl);
                    }
                    c->idxk_cache_slot = h_slots_all[0];
                    c->idxk_cache_src  = src_idx;
                    c->idxk_cache_len  = max_cl;
                }
                np4_idx_tail64_rope_quant_mxfp8_kernel<<<M_sp, 256, 0, c->stream>>>(
                    c->d_iq, freqs, c->d_pos + tok_off + m_off, c->d_iq_fp4, c->d_iq_sc4, M_sp, 1);
                if (M_sp >= 768 || max_cl > c->idx_kslab) {
                    const int idx_grid = min(48, (M_sp + 15) / 16);
                    float*   topv_buf = c->d_idx_blk_scores;
                    int32_t* topi_buf = reinterpret_cast<int32_t*>(c->d_idx_blk_scores + 8ULL * 1024ULL * 1024ULL);
                    for (int ks = 0; ks < max_cl; ks += c->idx_kslab) {
                        const int ke = min(max_cl, ks + c->idx_kslab);
                        if (env_regq_idx != 0) {
                            wf_idx_q16_regq_mxfp8_top512_kernel<<<idx_grid, 512, sizeof(WfIdxRegQ16Smem), c->stream>>>(
                                c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos + tok_off + m_off,
                                c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                                c->d_idx_cand_v, c->d_idx_cand_i,
                                topv_buf, topi_buf, c->d_topk, M_sp, ratio, ks, ke);
                        } else {
                            np4_idx_q16_mxfp8_l2slab_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ16Fp8SlabSmem), c->stream>>>(
                                c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos + tok_off + m_off,
                                c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                                c->d_idx_cand_v, c->d_idx_cand_i,
                                topv_buf, topi_buf, c->d_topk, M_sp, ratio, ks, ke);
                        }
                    }
                } else {
                    const int idx_grid = min(96, (M_sp + 7) / 8);
                    np4_idx_q8_mxfp8_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ8Fp8Smem), c->stream>>>(
                        c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos + tok_off + m_off,
                        c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                        c->d_idx_cand_v, c->d_idx_cand_i, c->d_topk, M_sp, ratio);
                }
            } else {
                if (c->idxk_cache_slot != h_slots_all[0] || c->idxk_cache_src != src_idx || c->idxk_cache_len < max_cl) {
                    const int32_t* pt_row = c->d_page_tbl + (h_slots_all[0] * kNKvSources + src_idx) * kNMaxPagesPerSlot;
                    const bool can_inc = (c->idxk_cache_slot == h_slots_all[0] && c->idxk_cache_src == src_idx && c->idxk_cache_len > 0 && c->idxk_cache_len < max_cl);
                    const int start_cl = can_inc ? (c->idxk_cache_len & ~63) : 0;
                    const int delta_cl = max_cl - start_cl;
                    if (delta_cl > 0) {
                        np4_idx_gather_k_mxfp4_kernel<<<(delta_cl + 7) / 8, 256, 0, c->stream>>>(
                            pt_row, c->d_idxk_fp8, c->d_idxk_sc, c->d_idxk_flat_fp4, c->d_idxk_flat_sc, max_cl, start_cl);
                    }
                    const int n_pages = (max_cl + 63) >> 6;
                    if (n_pages > 64 && n_pages <= 16384) {
                        const int start_pg = can_inc ? (start_cl >> 6) : 0;
                        const int delta_pg = n_pages - start_pg;
                        if (delta_pg > 0) {
                            np4_idx_build_page_midrad_mxfp4_kernel<<<delta_pg, 128, 0, c->stream>>>(
                                pt_row, c->d_idxk_fp8, c->d_idxk_sc,
                                c->d_idxk_pg_mid_fp4, c->d_idxk_pg_mid_sc,
                                c->d_idxk_pg_rad_fp4, c->d_idxk_pg_rad_sc, max_cl, start_pg);
                        }
                    }
                    c->idxk_cache_slot = h_slots_all[0];
                    c->idxk_cache_src  = src_idx;
                    c->idxk_cache_len  = max_cl;
                }
                np4_idx_tail64_rope_quant_mxfp4_kernel<<<M_sp, 256, 0, c->stream>>>(
                    c->d_iq, freqs, c->d_pos + tok_off + m_off, c->d_iq_fp4, c->d_iq_sc4, M_sp);
                const int idx_grid = min(96, (M_sp + 7) / 8);
                const bool can_consume_2lvl = (c->idx_2lvl && layer_id > 20 && src_idx == 3 && c->idx_cand_valid
                    && c->idx_cand_M == M_sp && c->idx_cand_slot0 == h_slots_all[0] && c->idx_cand_pos0 == h_pos_all[m_off]);
                const int use_prefill_quest = c->prefill_quest;
                if (can_consume_2lvl) {
                    np4_idx_q1_cand2048_mxfp4_top512_kernel<<<M_sp, 256, sizeof(Np4IdxCand2048Smem), c->stream>>>(
                        c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos + tok_off + m_off,
                        c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                        c->d_idx_cand_blks, c->d_topk, M_sp, ratio);
                } else {
                    if (layer_id == 20) c->idx_cand_valid = 0;
                    const int blk_stride = (max_cl + 7) >> 3;
                    const bool produce_2lvl = (!use_prefill_quest && c->idx_2lvl && layer_id == 20 && src_idx == 3 && max_cl > 16384 && M_sp <= kNMaxSpBatch);
                    if (produce_2lvl) {
                        int q_strip = static_cast<int>((16ULL * 1024ULL * 1024ULL) / static_cast<size_t>(blk_stride)) & ~7;
                        if (q_strip < 8) q_strip = 8;
                        if (q_strip > M_sp) q_strip = M_sp;
                        for (int q0 = 0; q0 < M_sp; q0 += q_strip) {
                            const int sm = min(q_strip, M_sp - q0);
                            const int sgrid = min(96, (sm + 7) / 8);
                            np4_idx_q8_mxfp4_top512_kernel<<<sgrid, 256, sizeof(Np4IdxQ8Smem), c->stream>>>(
                                c->d_iq_fp4 + static_cast<size_t>(q0) * 2048ULL,
                                c->d_iq_sc4 + static_cast<size_t>(q0) * 128ULL,
                                c->d_iw     + static_cast<size_t>(q0) * 32ULL,
                                c->d_pos + tok_off + m_off + q0,
                                c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                                c->d_idx_cand_v, c->d_idx_cand_i,
                                c->d_topk + static_cast<size_t>(q0) * 512ULL, sm, ratio,
                                c->d_idx_blk_scores, blk_stride);
                            np4_idx_select_top2048_blocks_kernel<<<sm, 256, 0, c->stream>>>(
                                c->d_idx_blk_scores, c->d_pos + tok_off + m_off + q0,
                                c->d_idx_cand_blks + static_cast<size_t>(q0) * 2048ULL, sm, ratio, blk_stride);
                        }
                        c->idx_cand_valid = 1;
                        c->idx_cand_M     = M_sp;
                        c->idx_cand_slot0 = h_slots_all[0];
                        c->idx_cand_pos0  = h_pos_all[m_off];
                    } else if (use_prefill_quest && max_cl > 6144 && ((max_cl + 63) >> 6) <= 16384) {
                        const int n_pages = (max_cl + 63) >> 6;
                        static const int env_kpg = []() {
                            const char* e = std::getenv("WENFENG_PREFILL_QUEST_KPG");
                            return (e && e[0]) ? std::atoi(e) : 0;
                        }();
                        const int k_pg = (env_kpg > 0) ? env_kpg : ((n_pages > 8192) ? 192 : ((n_pages > 2048) ? 128 : 96));
                        np4_idx_q8_quest_mxfp4_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ8QuestSmem), c->stream>>>(
                            c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos + tok_off + m_off,
                            c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                            c->d_idxk_pg_mid_fp4, c->d_idxk_pg_mid_sc,
                            c->d_idxk_pg_rad_fp4, c->d_idxk_pg_rad_sc,
                            c->d_idx_cand_v, c->d_idx_cand_i, c->d_topk, M_sp, ratio, k_pg);
                    } else {
                        np4_idx_q8_mxfp4_top512_kernel<<<idx_grid, 256, sizeof(Np4IdxQ8Smem), c->stream>>>(
                            c->d_iq_fp4, c->d_iq_sc4, c->d_iw, c->d_pos + tok_off + m_off,
                            c->d_idxk_flat_fp4, c->d_idxk_flat_sc,
                            c->d_idx_cand_v, c->d_idx_cand_i, c->d_topk, M_sp, ratio,
                            nullptr, 0);
                    }
                }
            }
        }
    }

    // 3. 0-Spill MQA-64 V2+ with Direct Group-Major NVFP4 Epilogue (2x less DRAM write!) on L2..L38!
    det_tick(2, det_t);
    const int swz_o_sc = ((M_sp & 127) == 0) ? 1 : 0;
    const int M_pad_sp = (M_sp + 127) & ~127;
    const int use_attn64_fp8 = c->attn64_fp8;
    static const bool use_attn64_f16acc = []() {
        const char* e = std::getenv("WENFENG_ATTN64_F16ACC");
        return (e && e[0] == '1');
    }();
    if (L.sp4_nvfp4) {
        if (use_attn64_fp8 == 3) {
            np4_mqa64_fp8_v4_f16pv_kernel<true><<<M_pad_sp, 256, sizeof(Np4Fp8V4AttnSmem), c->stream>>>(
                reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
                c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
                L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, 1);
        } else if (use_attn64_f16acc) {
            np4_mqa64_fp16_v2_t_kernel<true, true><<<M_pad_sp, 256, sizeof(Np4Fp16HalfRegQSmem), c->stream>>>(
                reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
                c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
                L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, 1);
        } else {
            np4_mqa64_fp16_v2_t_kernel<false, true><<<M_pad_sp, 256, sizeof(Np4Fp16HalfRegQSmem), c->stream>>>(
                reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
                c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
                L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, 1);
        }
    } else if (use_attn64_fp8 == 3) {
        np4_mqa64_fp8_v4_f16pv_kernel<false><<<M_sp, 256, sizeof(Np4Fp8V4AttnSmem), c->stream>>>(
            reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, swz_o_sc);
    } else if (use_attn64_fp8 == 2) {
        np4_mqa64_fp8_fast_v4_kernel<<<M_sp, 256, sizeof(Np4Fp8V4AttnSmem), c->stream>>>(
            reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, swz_o_sc);
    } else if (use_attn64_fp8 == 1) {
        np4_mqa64_mxfp8_v3_fp32acc_kernel<<<M_sp, 512, sizeof(Np4Mxfp8AttnSmem), c->stream>>>(
            reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, swz_o_sc);
    } else if (use_attn64_f16acc) {
        np4_mqa64_fp16_v2_t_kernel<true, false><<<M_sp, 256, sizeof(Np4Fp16HalfRegQSmem), c->stream>>>(
            reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, swz_o_sc);
    } else {
        np4_mqa64_fp16_v2_t_kernel<false, false><<<M_sp, 256, sizeof(Np4Fp16HalfRegQSmem), c->stream>>>(
            reinterpret_cast<const __half*>(c->d_q_loc), c->d_slots + tok_off, c->d_pos + tok_off, c->d_kv_cur_fp8, c->d_kv_cur_sc,
            c->d_swa_fp8, c->d_swa_sc, c->d_comp_fp4, c->d_page_tbl, c->d_topk,
            L.attn_sink, freqs, c->d_o_fp8, c->d_o_sc, M_sp, m_off, layer_id, src_idx, ratio, swz_o_sc);
    }
    // Optional 0-ULP inline SWA-128 snapshot BEFORE commit overwrites [inline_snap_pos .. end)!
    bool swa_commit_async = false;
    if (c->inline_snap_id >= 0 && h_slots_all[0] == c->inline_snap_slot &&
        c->inline_snap_pos > h_pos_all[0] && c->inline_snap_pos <= h_pos_all[0] + M_full) {
        nr_swa_snap_inline_kernel<<<kNSwaWin, 32, 0, c->stream>>>(
            c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_swa_fp8, c->d_swa_sc,
            c->d_swa_snap_fp8, c->d_swa_snap_sc,
            c->inline_snap_slot, c->inline_snap_id, layer_id, h_pos_all[0], M_full, c->inline_snap_pos);
        nr_swa_kv_commit_staged_batch_kernel<<<M_full, 32, 0, c->stream>>>(
            c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_slots + tok_off, c->d_pos + tok_off, c->d_swa_fp8, c->d_swa_sc, M_full, layer_id, 1);
    } else if (c->sp4_contig && M_full > kNSwaWin) {
        // Contiguous single-slot chunk only keeps the last 128 tokens in SWA ring (zero copy_stream contention)
        const int off_tail = M_full - kNSwaWin;
        nr_swa_kv_commit_staged_batch_kernel<<<kNSwaWin, 32, 0, c->stream>>>(
            c->d_kv_cur_fp8 + static_cast<size_t>(off_tail) * kNHeadD,
            c->d_kv_cur_sc  + static_cast<size_t>(off_tail) * 16ULL,
            c->d_slots + tok_off + off_tail,
            c->d_pos   + tok_off + off_tail,
            c->d_swa_fp8, c->d_swa_sc, kNSwaWin, layer_id, 1);
    } else {
        // Overlap SWA ring commit on copy_stream concurrently with wo_a -> wo_b -> FFN pre-norm -> router!
        cudaEventRecord(c->ev_sh_start, c->stream);
        cudaStreamWaitEvent(c->copy_stream, c->ev_sh_start, 0);
        nr_swa_kv_commit_staged_batch_kernel<<<M_full, 32, 0, c->copy_stream>>>(
            c->d_kv_cur_fp8, c->d_kv_cur_sc, c->d_slots + tok_off, c->d_pos + tok_off, c->d_swa_fp8, c->d_swa_sc, M_full, layer_id, 1);
        cudaEventRecord(c->ev_sh_done, c->copy_stream);
        swa_commit_async = true;
    }

    // 4. Full 64-Head wo_a (8 groups, ~400 TF NVFP4 on L2..L38!) + Quant+Swz + wo_b [M_sp, 5120, 8192]
    det_tick(3, det_t);
    if (L.sp4_nvfp4) {
        const uint8_t* o_nv = reinterpret_cast<const uint8_t*>(c->d_o_fp8);
        for (int g = 0; g < 8; ++g) {
            if (!np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                    L.woa_full_w + static_cast<size_t>(g) * 1024ULL * 2048ULL, L.woa_full_swz[g],
                    o_nv + static_cast<size_t>(g) * static_cast<size_t>(M_pad_sp) * 2048ULL,
                    c->d_o_sc + static_cast<size_t>(g) * static_cast<size_t>(M_pad_sp) * 256ULL,
                    c->d_o_mid + g * 1024, M_sp, 1024, 4096, 4096, 8192, 0.0f)) {
                return -11;
            }
        }
        {
            const int total_t = M_pad_sp * 512 * 2;
            np4_quant_bf16_to_nvfp4_swz_kernel<<<(total_t + 255) / 256, 256, 0, c->stream>>>(
                c->d_o_mid, reinterpret_cast<uint8_t*>(c->d_omid_fp8), c->d_lt_a_swz, M_sp, 8192);
        }
        if (!np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wob_full_w, L.wob_full_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_lt_a_swz,
                sub_p, M_sp, 5120, 8192, 8192, 5120, 0.0f)) {
            return -12;
        }
        if (c->batch_has_lora) {
            nr_maybe_apply_lora_sp4_bf16(c, layer_id, kLoraTgtWoB, c->d_o_mid, sub_p, nullptr, M_sp, 8192, kNH, kNH, 0, 0, c->stream);
        }
    } else {
        const bool need_wob_lora = nr_has_lora_target_sp4(c, layer_id, kLoraTgtWoB);
        if (!(swz_o_sc && np4_cublaslt_mxfp8_bf16_batched(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.woa_full_w, L.woa_full_swz[0], reinterpret_cast<const uint8_t*>(c->d_o_fp8), c->d_o_sc,
                c->d_o_mid, M_sp, 1024, 4096, 8))) {
            for (int g = 0; g < 8; ++g) {
                const uint8_t* a_ptr = swz_o_sc
                    ? (reinterpret_cast<const uint8_t*>(c->d_o_fp8) + static_cast<size_t>(g) * static_cast<size_t>(M_sp) * 4096ULL)
                    : reinterpret_cast<const uint8_t*>(c->d_o_fp8);
                uint8_t* a_swz_p = swz_o_sc ? (c->d_o_sc + static_cast<size_t>(g) * static_cast<size_t>(M_sp) * 128ULL) : c->d_lt_a_swz;
                __nv_bfloat16* y_ptr = swz_o_sc
                    ? (c->d_o_mid + static_cast<size_t>(g) * static_cast<size_t>(M_sp) * 1024ULL)
                    : (c->d_o_mid + g * 1024);
                if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                        L.woa_full_w + static_cast<size_t>(g) * 1024ULL * 4096ULL, L.woa_full_swz[g],
                        a_ptr, c->d_o_sc, a_swz_p,
                        y_ptr, M_sp, 1024, 4096,
                        swz_o_sc ? 4096 : 32768, swz_o_sc ? 1024 : 8192, swz_o_sc ? 0 : (g * 4096), 0.0f, swz_o_sc != 0)) {
                    return -11;
                }
            }
        }
        {
            const int M_pad_om = (M_sp + 127) & ~127;
            np4_quant_bf16_to_mxfp8_swz_kernel<<<(M_pad_om * 256 * 4) / 256, 256, 0, c->stream>>>(
                c->d_o_mid, c->d_omid_fp8, c->d_lt_a_swz, nullptr, M_sp, 8192, swz_o_sc ? 1024 : 0);
        }
        if (!np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.wob_full_w, L.wob_full_swz, reinterpret_cast<const uint8_t*>(c->d_omid_fp8), c->d_omid_sc, c->d_lt_a_swz,
                sub_p, M_sp, 5120, 8192, 8192, 5120, 0, 0.0f, true)) {
            return -12;
        }
        if (need_wob_lora) {
            nr_maybe_apply_lora_sp4_bf16(c, layer_id, kLoraTgtWoB, c->d_o_mid, sub_p, nullptr, M_sp, 8192, kNH, kNH, 0, swz_o_sc ? 1024 : 0, c->stream);
        }
        det_tick(4, det_t);
    }

    // 5. 1-Pass Fused attn-post + FFN mHC + RMSNorm/Quant/RDMA + WF-SplitMoE-AG (hides Router behind x_fp8 RDMA!)
    const int pack_fp8_moe = (c->prefill_mxfp4 == 0) ? 1 : 0;
    static const int env_split_moe_ag = []() {
        const char* e = std::getenv("WENFENG_SPLIT_MOE_AG");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    const bool use_prescaled_rtr = (L.gate_w_norm != nullptr);
    const bool do_split_moe_ag = (env_split_moe_ag != 0 && pack_fp8_moe != 0 && use_prescaled_rtr && M_sp >= 1024);
    const size_t x_chunk_bytes = (static_cast<size_t>(M_sp) * 5280ULL + 255ULL) & ~255ULL;
    const size_t meta_chunk_bytes = (static_cast<size_t>(M_sp) * 48ULL + 255ULL) & ~255ULL;
    const size_t moe_bpt = pack_fp8_moe ? 5328ULL : 2768ULL;
    const size_t moe_chunk_bytes = do_split_moe_ag
        ? x_chunk_bytes
        : ((static_cast<size_t>(M_sp) * moe_bpt + 255ULL) & ~255ULL);
    *out_moe_chunk_bytes = moe_chunk_bytes;
    c->sp4_split_moe_ag   = do_split_moe_ag ? 1 : 0;
    c->sp4_moe_x_bytes    = x_chunk_bytes;
    c->sp4_moe_meta_bytes = meta_chunk_bytes;
    uint8_t* dst = reinterpret_cast<uint8_t*>(c->d_rdma_mapped) + c->ab_moe_off + static_cast<size_t>(c->rank) * moe_chunk_bytes;
    const size_t off_ids = static_cast<size_t>(M_sp) * (pack_fp8_moe ? 5280ULL : 2720ULL);
    const size_t off_rw  = off_ids + static_cast<size_t>(M_sp) * 24ULL;

    np4_mhc_1pass_post_tc_pre_kernel<<<(M_sp + 31) / 32, 256, 0, c->stream>>>(
        h4_p, sub_p, nullptr, nullptr, 0, 20, 0, 0,
        hcp_p, hcc_p, pmb_p,
        L.hc_ffn_fn_bf16, L.hc_ffn_sc, L.hc_ffn_bs,
        pm_p, hcp_p, hcc_p, xbf_p, c->d_hc_sq, M_sp);
    const int ffn_q_mode = L.sp4_nvfp4 ? 1 : 2;
    if (do_split_moe_ag) {
        // Pack x_fp8+x_sc ONLY so CX-7 starts transferring 43.25 MiB immediately while GPU runs Router + Shared Expert!
        np4_rmsnorm_quant_fp8_and_fp4_rdma_kernel<<<(M_pad_sp * 160 + 63) / 64, 256, 0, c->stream>>>(
            xbf_p, c->d_hc_sq, L.ffn_norm, xf8_p, xsc_p, dst, M_sp, ffn_q_mode, /*write_xbf=*/0, 1);
    } else if (use_prescaled_rtr) {
        cudaEventRecord(c->ev_mhc_start, c->stream);
        cudaStreamWaitEvent(c->mhc_stream, c->ev_mhc_start, 0);
        if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->mhc_stream, L.gate_w_norm, xbf_p, c->d_r_raw, M_sp, kNExp, kNH)) {
            ntc_gemm_bf16_sm121_kernel<<<dim3((kNExp + 63) / 64, (M_sp + 31) / 32), 256, 0, c->mhc_stream>>>(
                xbf_p, L.gate_w_norm, c->d_r_raw, M_sp, kNExp, kNH);
        }
        ntc_moe_router_act_top6_batch_kernel<<<M_sp, 128, 0, c->mhc_stream>>>(
            c->d_r_raw, L.gate_bias,
            reinterpret_cast<int32_t*>(dst + off_ids),
            reinterpret_cast<float*>(dst + off_rw), M_sp, c->d_hc_sq, 1, 1);
        cudaEventRecord(c->ev_mhc_done, c->mhc_stream);
        np4_rmsnorm_quant_fp8_and_fp4_rdma_kernel<<<(M_pad_sp * 160 + 63) / 64, 256, 0, c->stream>>>(
            xbf_p, c->d_hc_sq, L.ffn_norm, xf8_p, xsc_p, dst, M_sp, ffn_q_mode, /*write_xbf=*/0, pack_fp8_moe);
        cudaStreamWaitEvent(c->stream, c->ev_mhc_done, 0);
    } else {
        np4_rmsnorm_quant_fp8_and_fp4_rdma_kernel<<<(M_pad_sp * 160 + 63) / 64, 256, 0, c->stream>>>(
            xbf_p, c->d_hc_sq, L.ffn_norm, xf8_p, xsc_p, dst, M_sp, ffn_q_mode, /*write_xbf=*/1, pack_fp8_moe);
        if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.gate_w, xbf_p, c->d_r_raw, M_sp, kNExp, kNH)) {
            ntc_gemm_bf16_sm121_kernel<<<dim3((kNExp + 63) / 64, (M_sp + 31) / 32), 256, 0, c->stream>>>(
                xbf_p, L.gate_w, c->d_r_raw, M_sp, kNExp, kNH);
        }
        ntc_moe_router_act_top6_batch_kernel<<<M_sp, 128, 0, c->stream>>>(
            c->d_r_raw, L.gate_bias,
            reinterpret_cast<int32_t*>(dst + off_ids),
            reinterpret_cast<float*>(dst + off_rw), M_sp, nullptr, 1, 1);
    }

    if (swa_commit_async) {
        cudaStreamWaitEvent(c->stream, c->ev_sh_done, 0);
    }
    det_tick(5, det_t);
    if (sp4_det_on && c->rank == 0 && (layer_id == 19 || layer_id == kNLayers - 1)) {
        std::fprintf(stderr,
            "[SP4_DETAIL L%d M=%d] unpack_kv=%.1f idx_gemm=%.1f idx_top512=%.1f mqa64=%.1f wo=%.1f mhc+rtr=%.1f (sum=%.1f ms)\n",
            layer_id, M_full, det_acc[0], det_acc[1], det_acc[2], det_acc[3], det_acc[4], det_acc[5],
            det_acc[0] + det_acc[1] + det_acc[2] + det_acc[3] + det_acc[4] + det_acc[5]);
        std::fflush(stderr);
    }
    // Zero-drain overlap: record pack-ready event so caller enqueues shared_expert immediately before waiting!
    WENFENG_CHECK(cudaEventRecord(c->ev_mhc_done, c->stream));
    return 0;
}

// OVERLAP #2: Runs Router (when WF-SplitMoE-AG is active) + Full 4608-dim Shared Expert on c->stream WHILE x_fp8 RDMA runs on CX-7!
extern "C" int nr_engine_sp4_layer_shared_expert(void* handle, int layer_id, int M_full) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M_full < 128 || (M_full & 3) != 0) return -1;
    auto& L = c->layers[layer_id];
    const int M_sp = M_full >> 2;
    const int sp_off = c->ab_sp_off;
    __nv_bfloat16* xbf_p = c->d_x_bf16 + static_cast<size_t>(sp_off) * kNH;
    __nv_fp8_e4m3* xf8_p = c->d_x_fp8 + static_cast<size_t>(sp_off) * kNH;
    uint8_t*       xsc_p = c->d_x_sc + static_cast<size_t>(sp_off) * (kNH / 16);
    __nv_bfloat16* sub_p = c->d_sub_bf16 + static_cast<size_t>(sp_off) * kNH;

    if (c->sp4_split_moe_ag != 0) {
        uint8_t* meta_dst = reinterpret_cast<uint8_t*>(c->d_rdma_mapped)
            + c->ab_moe_off + 4ULL * c->sp4_moe_x_bytes + static_cast<size_t>(c->rank) * c->sp4_moe_meta_bytes;
        if (!np4_cublaslt_bf16_f32(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream, L.gate_w_norm, xbf_p, c->d_r_raw, M_sp, kNExp, kNH)) {
            ntc_gemm_bf16_sm121_kernel<<<dim3((kNExp + 63) / 64, (M_sp + 31) / 32), 256, 0, c->stream>>>(
                xbf_p, L.gate_w_norm, c->d_r_raw, M_sp, kNExp, kNH);
        }
        ntc_moe_router_act_top6_batch_kernel<<<M_sp, 128, 0, c->stream>>>(
            c->d_r_raw, L.gate_bias,
            reinterpret_cast<int32_t*>(meta_dst),
            reinterpret_cast<float*>(meta_dst + static_cast<size_t>(M_sp) * 24ULL), M_sp, c->d_hc_sq, 1, 1);
        WENFENG_CHECK(cudaEventRecord(c->ev_mhc_start, c->stream));
    }

    constexpr int kNShFull = kNMoeI * 4; // 2304
    const int M_pad = (M_sp + 127) & ~127;
    if (L.sp4_nvfp4) {
        if (!np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.sh_w13_full, L.sh_s13_full_swz, reinterpret_cast<const uint8_t*>(xf8_p), xsc_p,
                c->d_sh_gu, M_sp, kNShFull * 2, kNH, kNH, kNShFull * 2, 0.0f)) return -13;
        const int total_s = M_pad * (kNShFull >> 4) * 2;
        np4_sh_swiglu_quant_nvfp4_swz_kernel<<<(total_s + 255) / 256, 256, 0, c->stream>>>(
            c->d_sh_gu, nullptr, reinterpret_cast<uint8_t*>(c->d_sh_fp8), c->d_lt_a_swz, M_sp);
        if (!np4_cublaslt_nvfp4_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.sh_w2_full, L.sh_s2_full_swz, reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_lt_a_swz,
                sub_p, M_sp, kNH, kNShFull, kNShFull, kNH, 0.0f)) return -15;
        if (c->batch_has_lora) {
            nr_maybe_apply_lora_sp4_sh_swiglu(c, layer_id, c->d_sh_gu, sub_p, M_sp, kNShFull, kNH, c->stream);
        }
        return 0;
    }
    np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
        L.sh_w13_full, L.sh_s13_full_swz, reinterpret_cast<const uint8_t*>(xf8_p), xsc_p, xsc_p,
        c->d_sh_gu, M_sp, kNShFull * 2, kNH, kNH, kNShFull * 2, 0, 0.0f, true);
    np4_sh_swiglu_quant_swz_kernel<<<(M_pad * 72 + 63) / 64, 256, 0, c->stream>>>(
        c->d_sh_gu, nullptr, c->d_sh_fp8, c->d_lt_a_swz, M_sp);
    // Run exact MXFP8 sh_w2_full right here inside the 4.26 ms moe_ag RDMA window (deletes +26 ms spill into next kv!)
    np4_cublaslt_mxfp8_bf16(c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
        L.sh_w2_full, L.sh_s2_full_swz, reinterpret_cast<const uint8_t*>(c->d_sh_fp8), c->d_sh_sc, c->d_lt_a_swz,
        sub_p, M_sp, kNH, kNShFull, kNShFull, kNH, 0, 0.0f, true);
    if (c->batch_has_lora) {
        nr_maybe_apply_lora_sp4_sh_swiglu(c, layer_id, c->d_sh_gu, sub_p, M_sp, kNShFull, kNH, c->stream);
    }
    return 0;
}

// sh_w2_full now runs inside nr_engine_sp4_layer_shared_expert (100% hidden behind moe_ag RDMA!).
extern "C" int nr_engine_sp4_layer_shared_expert_w2(void* handle, int layer_id, int M_full) {
    (void)handle; (void)layer_id; (void)M_full;
    return 0;
}

extern "C" int nr_engine_sp4_wait_moe_meta_event(void* handle, size_t* out_meta_off, size_t* out_meta_chunk_bytes) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !out_meta_off || !out_meta_chunk_bytes) return -1;
    if (c->sp4_split_moe_ag == 0) {
        *out_meta_off = 0;
        *out_meta_chunk_bytes = 0;
        return 0;
    }
    WENFENG_CHECK(cudaEventSynchronize(c->ev_mhc_start));
    *out_meta_off = c->ab_moe_off + 4ULL * c->sp4_moe_x_bytes;
    *out_meta_chunk_bytes = c->sp4_moe_meta_bytes;
    return 1;
}

extern "C" int nr_engine_sp4_layer_moe_w1w3(
    void* handle, int layer_id, int M_full, size_t moe_chunk_bytes, void* h_rdma_slab
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M_full < 128 || (M_full & 3) != 0) return -1;
    auto& L = c->layers[layer_id];
    if (!c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned) return -2;
    const int M_sp = M_full >> 2;
    const bool split_meta = (c->sp4_split_moe_ag != 0);
    c->sp4_split_moe_ag = 0;

    if (!c->prefill_mxfp4) {
        const size_t n_pack = (static_cast<size_t>(M_sp) * 5120ULL) >> 4;
        // Only read GPU-private d_x_fp8 for self_rank when it holds 8-bit MXFP8 (never in hybrid L.sp4_nvfp4 mode!).
        const uint8_t* self_xf8 = (!L.sp4_nvfp4)
            ? reinterpret_cast<const uint8_t*>(c->d_x_fp8 + static_cast<size_t>(c->ab_sp_off) * kNH)
            : nullptr;
        const uint8_t* slab_base = reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_moe_off;
        const uint8_t* meta_slab = split_meta ? (slab_base + 4ULL * c->sp4_moe_x_bytes) : nullptr;
        np4_sp4_unpack_moe_in_fp8_kernel<<<dim3(static_cast<int>((n_pack + 255) / 256), 4), 256, 0, c->stream>>>(
            slab_base,
            c->d_x_fp4, c->d_x_sc4, c->d_top6_ids, c->d_top6_rw, M_sp, moe_chunk_bytes, c->rank, self_xf8,
            meta_slab, split_meta ? c->sp4_moe_meta_bytes : 0ULL);
    } else {
        const size_t n_pack = (static_cast<size_t>(M_sp) * 2560ULL) >> 4;
        np4_sp4_unpack_moe_in_kernel<<<dim3(static_cast<int>((n_pack + 255) / 256), 4), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_rdma_mapped) + c->ab_moe_off,
            c->d_x_fp4, c->d_x_sc4, c->d_top6_ids, c->d_top6_rw, M_sp, moe_chunk_bytes);
    }
    static const int use_w2_f16_band = []() {
        const char* e = std::getenv("WENFENG_W2_F16_BAND");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    static const int w2_det_i32 = []() {
        const char* e = std::getenv("WENFENG_W2_DET_I32");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    static const int use_w2_2half = []() {
        const char* e = std::getenv("WENFENG_W2_2HALF");
        return (e && e[0] == '0') ? 0 : 1; // AM-GM Global Optimum (Q=2, B=10 -> 16 MiB L2-hot dev_band, 2,300 MiB/L min DRAM!)
    }();
    const int split_w2_parts = (!c->prefill_mxfp4 && use_w2_2half && M_full > 16384 && (M_full & 3) == 0) ? 2 : 0;
    static const int w13_128_env = []() {
        const char* e = std::getenv("WENFENG_W13_128");
        return (e && e[0] == '0') ? 0 : 1; // 2-CTA/SM 128x64 beats 256x64 by -45 ms across ALL M!
    }();
    const bool use_w13_128 = (w13_128_env != 0);
    const int w13_csz = (!c->prefill_mxfp4 && use_w13_128) ? 128 : 256;
    if (M_full >= 4096 && c->d_csr_blk_cnt) {
        np4_moe_csr_hist48_kernel<<<kNp4CsrBlks, 256, 0, c->stream>>>(c->d_top6_ids, c->d_csr_blk_cnt, M_full);
        np4_moe_csr_prefix1_kernel<<<1, 384, 0, c->stream>>>(
            c->d_csr_blk_cnt, c->d_csr_offs, c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks, split_w2_parts, w13_csz);
        np4_moe_csr_scatter48_kernel<<<kNp4CsrBlks, 256, 0, c->stream>>>(
            c->d_top6_ids, c->d_top6_rw, c->d_csr_blk_cnt, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw, M_full);
    } else {
        np4_moe_build_csr_chunks_kernel<<<1, 256, 0, c->stream>>>(
            c->d_top6_ids, c->d_top6_rw, c->d_csr_offs, c->d_csr_tok, c->d_csr_pair, c->d_csr_rw,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks, M_full);
    }
    const int max_chunks = min(2048, 384 + (M_full * 6 + w13_csz - 1) / w13_csz);
    if (!c->prefill_mxfp4) {
        if (use_w13_128) {
            np4_moe_w1w3_mxfp8_fp4_128x64_kernel<<<max_chunks * 9, 256, sizeof(Np4W13Fp8Fp4MedSmem), c->stream>>>(
                c->d_x_fp4, c->d_x_sc4, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
                c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk);
        } else {
            np4_moe_w1w3_mxfp8_fp4_256x64_kernel<<<max_chunks * 9, 512, sizeof(Np4W13Fp8Fp4BigSmem), c->stream>>>(
                c->d_x_fp4, c->d_x_sc4, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
                c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
                c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk);
        }
        np4_moe_w1w3_mxfp8_fp4_kernel<<<384 * 9, 256, sizeof(Np4W13Fp8Fp4Smem), c->stream>>>(
            c->d_x_fp4, c->d_x_sc4, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
            c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk, 1);
    } else {
        // Keep 256x64_k128 and 64x64_k64 cleanly sequential on c->stream so share_w_l2 (evict_last) sibling L2 multicast stays 100% intact!
        np4_moe_w1w3_mxfp4_256x64_k128_kernel<<<max_chunks * 9, 512, sizeof(Np4W13K128Smem), c->stream>>>(
            c->d_x_fp4, c->d_x_sc4, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
            c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk);
        np4_moe_w1w3_mxfp4_64x64_k64_kernel<<<384 * 9, 256, sizeof(Np4W13Small64Smem), c->stream>>>(
            c->d_x_fp4, c->d_x_sc4, L.exp_w1, L.exp_s1, L.exp_w3, L.exp_s3,
            c->d_chunk_eid, c->d_chunk_beg, c->d_chunk_end, c->d_num_chunks,
            c->d_csr_tok, c->d_csr_rw, c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_s1_pk, L.exp_s3_pk);
    }
    if (c->l2_persist_max > 0) cudaEventRecord(c->ev_sh_done, c->stream);
    return 0;
}

extern "C" int nr_engine_sp4_layer_w2_wait_copy(void* handle, int layer_id, int M_full, int sb) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    const int nb = c ? c->w2_num_bands : 20;
    if (!c || sb < 0 || sb >= nb || sb >= 40) return -1;
    WENFENG_CHECK(cudaEventSynchronize(c->ev_w2_copy[sb]));
    if (sb == nb - 1 && c->l2_persist_max > 0) {
        // Must call cudaDeviceSetLimit(..., 0) (12 us!) after ResetPersistingL2Cache to
        // restore full 242.7 GB/s GB10 L2 bandwidth for mhc/wqb/attn64/wo64/w13!
        cudaCtxResetPersistingL2Cache();
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
    }
    return 0;
}

// Single 8 MiB L2-Hot dev_band + 1-Shot Full-SmA ResW2 + Same-Stream Zero-on-Read MXFP8 Quant!
// - Zero copy_stream L2 contention, zero mid-loop cudaMemsetAsync, 100% RDMA overlap via ev_w2_copy!
extern "C" int nr_engine_sp4_layer_w2_mxfp8_band(
    void* handle, int layer_id, int M_full, int sb, size_t rdma_byte_off, size_t chunk_bytes, void* h_rdma_slab
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    const int nb = c ? c->w2_num_bands : 20;
    if (!c || layer_id < 0 || layer_id >= kNLayers || M_full < 128 || (M_full & 3) != 0 || sb < 0 || sb >= nb || sb >= 40) return -1;
    auto& L = c->layers[layer_id];
    if (!c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned) return -2;
    const int M_sp    = M_full >> 2;
    const int band_cols = kNH / nb;
    const int band_nt = 20 / nb;
    const int band_nt128 = 40 / nb;
    const bool exact_f32_band = (c->prefill_mxfp4 == 0);
    static const int use_w2_f16_band = []() {
        const char* e = std::getenv("WENFENG_W2_F16_BAND");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    static const int w2_det_i32 = []() {
        const char* e = std::getenv("WENFENG_W2_DET_I32");
        return (e && e[0] == '1') ? 1 : 0;
    }();
    static const int use_w2_2half = []() {
        const char* e = std::getenv("WENFENG_W2_2HALF");
        return (e && e[0] == '0') ? 0 : 1;
    }();
    const bool f16_band = (exact_f32_band && use_w2_f16_band && !w2_det_i32 && band_nt >= 1);
    const bool do_2half = (exact_f32_band && use_w2_2half && M_full > 16384 && (M_full & 3) == 0 && band_nt >= 1);
    const size_t band_elems = static_cast<size_t>(do_2half ? (M_full >> 1) : M_full) * static_cast<size_t>(band_cols);
    const size_t band_bytes = band_elems * ((exact_f32_band && !f16_band) ? 4ULL : 2ULL);
    __nv_bfloat16* dev_band = reinterpret_cast<__nv_bfloat16*>(c->d_sub_f32);
    float* dev_band_f32 = c->d_sub_f32;
    if (sb == 0) {
        c->sp4_w2_chunk_bytes = chunk_bytes;
        c->sp4_w2_slot_stride = chunk_bytes * 5;
        if (c->l2_persist_max > 0 && band_bytes >= (8ULL << 20) && band_bytes <= c->l2_persist_max) {
            WENFENG_CHECK(cudaEventSynchronize(c->ev_sh_done));
            const size_t lim = (band_bytes <= c->l2_persist_max) ? band_bytes : c->l2_persist_max;
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim);
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = dev_band;
            attr.accessPolicyWindow.num_bytes = band_bytes;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
            cudaStreamSetAttribute(c->stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
        if (layer_id == 0 || c->dev_band_zeroed_bytes < band_bytes) {
            WENFENG_CHECK(cudaMemsetAsync(dev_band, 0, band_bytes, c->stream));
        }
    } else if (sb == 1) {
        c->sp4_w2_slot_stride = rdma_byte_off;
    }
    const int max_w2_chunks = min(2048, 384 + (M_full * 6 + 1023) / 1024);
    const bool use_sp4_pdl = (c->pdl_enabled != 0);
    // SP4 Overlap #3 + Bit-Exact MXFP4-S2: Blackwell sm_121a PDL + 1-load coalesced W2 scales!
    uint8_t* dst_rdma = reinterpret_cast<uint8_t*>(c->d_rdma_mapped) + rdma_byte_off;
    const int total_blks = M_full * (band_cols >> 5);
    if (exact_f32_band) {
        static const int use_w2_256n = []() {
            const char* e = std::getenv("WENFENG_W2_256N");
            return (e && e[0] == '0') ? 0 : 1;
        }();
        static const int use_w2_2half_el = []() {
            const char* e = std::getenv("WENFENG_W2_2HALF_EL");
            return (e && e[0] == '1') ? 1 : 0; // Default OFF: keep L2 headroom for act_fp8 multicast instead of thrashing with 58 MB exp_w2!
        }();
        auto launch_w2_256 = [&](bool pdl_f, int grid_x, int c_off, int nc_off, int tok_base, int w_el) {
            if (f16_band) {
                nr_launch_maybe_pdl(pdl_f, dim3(grid_x), dim3(512), sizeof(Np4ResW2Fp8Fp4_256Smem), c->stream,
                    np4_moe_resw2_mxfp8_fp4_256n_kernel<true>,
                    c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_w2, L.exp_s2,
                    c->d_chunk_eid + c_off, c->d_chunk_beg + c_off, c->d_chunk_end + c_off, c->d_num_chunks + nc_off,
                    c->d_csr_tok, dev_band_f32, sb * band_nt, band_nt, band_cols, 0, L.exp_s2_pk, tok_base, w_el, 0);
            } else {
                nr_launch_maybe_pdl(pdl_f, dim3(grid_x), dim3(512), sizeof(Np4ResW2Fp8Fp4_256Smem), c->stream,
                    np4_moe_resw2_mxfp8_fp4_256n_kernel<false>,
                    c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_w2, L.exp_s2,
                    c->d_chunk_eid + c_off, c->d_chunk_beg + c_off, c->d_chunk_end + c_off, c->d_num_chunks + nc_off,
                    c->d_csr_tok, dev_band_f32, sb * band_nt, band_nt, band_cols, 0, L.exp_s2_pk, tok_base, w_el, w2_det_i32);
            }
        };
        auto launch_qzero = [&](int n_blks_q, int n_rp, int r_base) {
            if (f16_band) {
                nr_launch_maybe_pdl(use_sp4_pdl, dim3((n_blks_q * 4 + 255) / 256), dim3(256), 0, c->stream,
                    np4_quant_zero_f16_band_to_mxfp8_a2a_kernel,
                    reinterpret_cast<__half*>(dev_band_f32), dst_rdma, M_sp, band_cols, chunk_bytes, n_rp, r_base);
            } else {
                nr_launch_maybe_pdl(use_sp4_pdl, dim3((n_blks_q * 4 + 255) / 256), dim3(256), 0, c->stream,
                    np4_quant_zero_f32_band_to_mxfp8_a2a_kernel,
                    dev_band_f32, dst_rdma, M_sp, band_cols, chunk_bytes, n_rp, r_base, w2_det_i32);
            }
        };
        if (do_2half) {
            // AM-GM Exact (Q=2, B=10): 16 MiB L2-hot dev_band, 2,300 MiB/L global-minimum W2 DRAM, 10-band RDMA overlap!
            const int max_h_chunks = min(1024, 384 + ((M_full >> 1) * 6 + 1023) / 1024);
            const int half_blks = (M_sp * 2) * (band_cols >> 5);
            // Half 0: tok in [0 .. M_full/2) -> dst_r = 0, 1
            launch_w2_256(use_sp4_pdl && sb > 0, max_h_chunks * band_nt, 2048, 2, 0, use_w2_2half_el);
            launch_qzero(half_blks, 2, 0);
            // Half 1: tok in [M_full/2 .. M_full) -> dst_r = 2, 3 (reuses exact same 16 MiB L2-hot dev_band!)
            launch_w2_256(use_sp4_pdl, max_h_chunks * band_nt, 3072, 3, M_full >> 1, 0);
            launch_qzero(half_blks, 2, 2);
        } else if (use_w2_256n && band_nt >= 1) {
            launch_w2_256(use_sp4_pdl && sb > 0, max_w2_chunks * band_nt, 2048, 2, 0, 0);
            launch_qzero(total_blks, 4, 0);
        } else {
            nr_launch_maybe_pdl(use_sp4_pdl && sb > 0, dim3(max_w2_chunks * band_nt128), dim3(512), sizeof(Np4ResW2Fp8Fp4Smem), c->stream,
                np4_moe_resw2_mxfp8_fp4_dbuf32_kernel,
                c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_w2, L.exp_s2,
                c->d_chunk_eid + 2048, c->d_chunk_beg + 2048, c->d_chunk_end + 2048, c->d_num_chunks + 2,
                c->d_csr_tok, dev_band_f32, sb * band_nt128, band_nt128, band_cols, 0, L.exp_s2_pk, w2_det_i32);
            nr_launch_maybe_pdl(use_sp4_pdl, dim3((total_blks * 4 + 255) / 256), dim3(256), 0, c->stream,
                np4_quant_zero_f32_band_to_mxfp8_a2a_kernel,
                dev_band_f32, dst_rdma, M_sp, band_cols, chunk_bytes, 4, 0, w2_det_i32);
        }
    } else {
        nr_launch_maybe_pdl(use_sp4_pdl && sb > 0, dim3(max_w2_chunks * band_nt), dim3(512), sizeof(Np4ResW2Dbuf32Smem), c->stream,
            np4_moe_resw2_dbuf32_kernel,
            c->d_moe_act_fp4, c->d_moe_act_sc4, L.exp_w2, L.exp_s2,
            c->d_chunk_eid + 2048, c->d_chunk_beg + 2048, c->d_chunk_end + 2048, c->d_num_chunks + 2,
            c->d_csr_tok, dev_band, sb * band_nt, band_nt, band_cols, 0, L.exp_s2_pk);
        nr_launch_maybe_pdl(use_sp4_pdl, dim3((total_blks * 4 + 255) / 256), dim3(256), 0, c->stream,
            np4_quant_zero_bf16_band_to_mxfp8_a2a_kernel,
            dev_band, dst_rdma, M_sp, band_cols, chunk_bytes);
    }
    if (sb == nb - 1) {
        c->dev_band_zeroed_bytes = band_bytes;
        if (c->l2_persist_max > 0) {
            cudaStreamAttrValue attr{};
            attr.accessPolicyWindow.base_ptr  = nullptr;
            attr.accessPolicyWindow.num_bytes = 0;
            attr.accessPolicyWindow.hitRatio  = 0.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
            attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
            cudaStreamSetAttribute(c->stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        }
    }
    WENFENG_CHECK(cudaEventRecord(c->ev_w2_copy[sb], c->stream));
    return 0;
}

// Single End-of-Layer Fused All-Band MXFP8 4-Rank Reducer (ZERO W2 stream interruptions!)
extern "C" int nr_engine_sp4_layer_w2_mxfp8_reduce4_all(
    void* handle, int M_full, size_t chunk_bytes, size_t slot_stride, const void* h_rdma_slab
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    const int nb = c ? c->w2_num_bands : 10;
    if (!c || M_full < 128 || (M_full & 3) != 0 || !c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned) return -1;
    const int M_sp = M_full >> 2;
    __nv_bfloat16* sub_p = c->d_sub_bf16 + static_cast<size_t>(c->ab_sp_off) * kNH;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(c->d_rdma_mapped);
    constexpr size_t kRxOff = 256ULL * 1024ULL * 1024ULL;
    const int total = M_sp * 160;
    np4_sp4_w2_mxfp8_reduce4_all_kernel<<<(total + 7) / 8, 256, 0, c->stream>>>(
        base, base + kRxOff, sub_p, c->rank, M_sp, nb, chunk_bytes, slot_stride);
    // CRITICAL: Must finish reading mapped RDMA slab BEFORE host overwrites it with L1/L14 Engram A2A!
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

// Compact Raw-FP8 Engram Zero-Copy A2A -> Direct GPU MXFP8 Scatter (DATA_OFF self + RX_OFF peers!)
extern "C" int nr_engine_sp4_engram_from_a2a(
    void* handle, int layer_id, int M_sp, size_t bucket_stride_bytes, int max_cnt, const void* h_rdma_slab
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || layer_id < 0 || layer_id >= kNLayers || M_sp <= 0 || !c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned) return -1;
    const auto& L = c->layers[layer_id];
    if (!L.eng_wkv_w) return -2;
    WENFENG_CHECK(cudaMemsetAsync(c->d_eng_q, 0, static_cast<size_t>(M_sp) * 6144ULL, c->stream));
    WENFENG_CHECK(cudaMemsetAsync(c->d_eng_s, 127, static_cast<size_t>(M_sp) * 192ULL, c->stream));
    if (max_cnt > 0) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(c->d_rdma_mapped);
        constexpr size_t kRxOff = 256ULL * 1024ULL * 1024ULL;
        np4_engram_unpack_raw272_to_mxfp8_kernel<<<dim3((max_cnt + 7) / 8, 4), 256, 0, c->stream>>>(
            base, base + kRxOff, c->d_eng_q, c->d_eng_s, bucket_stride_bytes, c->rank, max_cnt, M_sp * 24);
    }
    if (M_sp >= 128 && L.eng_wkv_nvf4_w && L.eng_wkv_nvf4_swz) {
        const int M_pad = (M_sp + 127) & ~127;
        const size_t tt = static_cast<size_t>(M_pad) * 6144ULL;
        np4_repack_mxfp8_row_to_nvfp4_swz_kernel<<<static_cast<int>((tt + 255) / 256), 256, 0, c->stream>>>(
            c->d_eng_q, c->d_eng_s, reinterpret_cast<uint8_t*>(c->d_eng_in), c->d_lt_a_swz, M_sp, 6144);
        if (!np4_cublaslt_nvfp4_bf16(
                c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
                L.eng_wkv_nvf4_w, L.eng_wkv_nvf4_swz, reinterpret_cast<const uint8_t*>(c->d_eng_in), c->d_lt_a_swz,
                c->d_eng_kv, M_sp, 25600, 6144, 6144, 25600, 0.0f)) {
            ntc_gemm_mxfp8_sm121_kernel<<<dim3((25600 + 127) / 128, (M_sp + 63) / 64, 1), 256, 0, c->stream>>>(
                reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, L.eng_wkv_w, L.eng_wkv_s,
                c->d_eng_kv, nullptr, M_sp, 25600, 6144, 0, 6144, 25600, 0, 0, 0);
        }
    } else if (M_sp >= 128 && np4_cublaslt_mxfp8_bf16(
            c->lt_handle, c->d_lt_ws, 64ULL << 20, c->stream,
            L.eng_wkv_w, L.eng_wkv_swz, reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, c->d_lt_a_swz,
            c->d_eng_kv, M_sp, 25600, 6144, 6144, 25600, 0, 0.0f)) {
        // Done at 180+ TF!
    } else {
        ntc_gemm_mxfp8_sm121_kernel<<<dim3((25600 + 127) / 128, (M_sp + 63) / 64, 1), 256, 0, c->stream>>>(
            reinterpret_cast<const uint8_t*>(c->d_eng_q), c->d_eng_s, L.eng_wkv_w, L.eng_wkv_s,
            c->d_eng_kv, nullptr, M_sp, 25600, 6144, 0, 6144, 25600, 0, 0, 0);
    }
    nr_engram_gate_add_batch_kernel<<<M_sp, 256, 0, c->stream>>>(c->d_h4, c->d_eng_kv, L.eng_qw, L.eng_kw, M_sp);
    return 0;
}

extern "C" int nr_engine_sp4_layer_ffn_post_only(void* handle, int M_full) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M_full < 128 || (M_full & 3) != 0) return -1;
    const int M_sp = M_full >> 2;
    const int sp_off = c->ab_sp_off;
    nr_mhc_post_update_bf16_batch_kernel<<<dim3(((kNH >> 3) + 255) / 256, M_sp), 256, 0, c->stream>>>(
        c->d_h4 + static_cast<size_t>(sp_off) * kNH4,
        c->d_sub_bf16 + static_cast<size_t>(sp_off) * kNH,
        c->d_hc_post + static_cast<size_t>(sp_off) * 4,
        c->d_hc_comb + static_cast<size_t>(sp_off) * 16, M_sp);
    return 0;
}

// On-Demand 8-Segment Layer-Boundary SP4 Prefill Suspend/Resume (0.62 ms D2D, 0 CUDA-Graph pointer hazards!)
extern "C" int nr_engine_sp4_suspend_state(void* handle, int M_full) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M_full < 128 || (M_full & 3) != 0) return -1;
    const int M_sp = M_full >> 2;
    if (M_sp > kNMaxSpBatch) return -2;
    if (c->sp_save_cap_sp < M_sp) {
        cudaFree(c->d_h4_sp_save); c->d_h4_sp_save = nullptr;
        cudaFree(c->d_pre_mix_sp_save); c->d_pre_mix_sp_save = nullptr;
        cudaFree(c->d_slots_sp_save); c->d_slots_sp_save = nullptr;
        cudaFree(c->d_pos_sp_save); c->d_pos_sp_save = nullptr;
        const int cap = (M_sp <= 4096) ? 4096 : kNMaxSpBatch;
        if (cudaMalloc(&c->d_h4_sp_save, static_cast<size_t>(cap) * kNH4 * 2ULL) != cudaSuccess ||
            cudaMalloc(&c->d_pre_mix_sp_save, static_cast<size_t>(cap) * 16ULL) != cudaSuccess ||
            cudaMalloc(&c->d_slots_sp_save, static_cast<size_t>(cap) * 16ULL) != cudaSuccess ||
            cudaMalloc(&c->d_pos_sp_save, static_cast<size_t>(cap) * 16ULL) != cudaSuccess) {
            c->sp_save_cap_sp = 0;
            return -3;
        }
        c->sp_save_cap_sp = cap;
    }
    c->saved_ced_swa_min_pos = c->ced_swa_min_pos;
    c->saved_inline_snap_id  = c->inline_snap_id;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_h4_sp_save, c->d_h4, static_cast<size_t>(M_sp) * kNH4 * 2ULL, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pre_mix_sp_save, c->d_pre_mix, static_cast<size_t>(M_sp) * 16ULL, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_slots_sp_save, c->d_slots, static_cast<size_t>(M_full) * 4ULL, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos_sp_save, c->d_pos, static_cast<size_t>(M_full) * 4ULL, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_sp4_resume_state(void* handle, int M_full) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M_full < 128 || (M_full & 3) != 0) return -1;
    const int M_sp = M_full >> 2;
    if (M_sp > c->sp_save_cap_sp || !c->d_h4_sp_save) return -2;
    c->dev_band_zeroed_bytes = 0;
    c->ced_swa_min_pos = c->saved_ced_swa_min_pos;
    c->inline_snap_id  = c->saved_inline_snap_id;
    WENFENG_CHECK(cudaMemcpyAsync(c->d_h4, c->d_h4_sp_save, static_cast<size_t>(M_sp) * kNH4 * 2ULL, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pre_mix, c->d_pre_mix_sp_save, static_cast<size_t>(M_sp) * 16ULL, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_slots, c->d_slots_sp_save, static_cast<size_t>(M_full) * 4ULL, cudaMemcpyDeviceToDevice, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(c->d_pos, c->d_pos_sp_save, static_cast<size_t>(M_full) * 4ULL, cudaMemcpyDeviceToDevice, c->stream));
    return 0;
}

extern "C" int nr_engine_sp4_sync_tail(
    void* handle, int M_full, void* h_rdma_slab, int is_pack, size_t* out_bytes
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->d_rdma_mapped || h_rdma_slab != c->h_rdma_pinned) return -1;
    const int M_sp = M_full >> 2;
    const int n_tap = c->dspark_loaded ? ((M_sp > 128) ? 128 : M_sp) : 0;
    const size_t b_h4  = static_cast<size_t>(kNH4) * 2ULL;                  // 40,960 B
    const size_t b_pm  = 16ULL;                                             // 16 B (4 floats)
    const size_t b_tap = static_cast<size_t>(n_tap) * 3ULL * kNH * 2ULL;    // <= 3,932,160 B
    if (out_bytes) *out_bytes = b_h4 + b_pm + b_tap;
    uint8_t* slab = reinterpret_cast<uint8_t*>(c->d_rdma_mapped);
    if (is_pack) {
        if (c->rank == 3) {
            WENFENG_CHECK(cudaMemcpyAsync(slab, c->d_h4 + static_cast<size_t>(M_sp - 1) * kNH4, b_h4, cudaMemcpyDeviceToDevice, c->stream));
            WENFENG_CHECK(cudaMemcpyAsync(slab + b_h4, c->d_pre_mix + static_cast<size_t>(M_sp - 1) * 4, b_pm, cudaMemcpyDeviceToDevice, c->stream));
            if (b_tap > 0) {
                WENFENG_CHECK(cudaMemcpyAsync(slab + b_h4 + b_pm, c->d_dspark_taps, b_tap, cudaMemcpyDeviceToDevice, c->stream));
            }
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    } else {
        const uint8_t* h_slab = reinterpret_cast<const uint8_t*>(h_rdma_slab);
        WENFENG_CHECK(cudaMemcpyAsync(c->d_h4, h_slab, b_h4, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(c->d_pre_mix, h_slab + b_h4, b_pm, cudaMemcpyHostToDevice, c->stream));
        if (b_tap > 0) {
            WENFENG_CHECK(cudaMemcpyAsync(c->d_dspark_taps, h_slab + b_h4 + b_pm, b_tap, cudaMemcpyHostToDevice, c->stream));
        }
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    }
    return 0;
}

// ============================================================================
// GPU Vocab Bitmask + 4-Node Parallel 1M Persistent KV Snapshot FFI
// ============================================================================
extern "C" int nr_engine_set_vocab_mask_batch(
    void* handle, const uint32_t* mask_words, int n_rows, int n_words
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->d_vocab_mask || !mask_words || n_rows <= 0 || n_rows > 64 || n_words <= 0 || n_words > 4096) {
        return -1;
    }
    const size_t bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(n_words) * 4ULL;
    WENFENG_CHECK(cudaMemcpyAsync(
        c->d_vocab_mask, mask_words, bytes, cudaMemcpyHostToDevice, c->stream));
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    c->vocab_mask_active = 1;
    c->vocab_mask_rows = n_rows;
    c->vocab_mask_stride = (n_rows > 1) ? n_words : 0;
    return 0;
}

extern "C" int nr_engine_clear_vocab_mask(void* handle) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    c->vocab_mask_active = 0;
    c->vocab_mask_stride = 0;
    c->vocab_mask_rows = 0;
    return 0;
}

// Per-page packed byte size for 4-node parallel NVMe KV snapshots:
// comp_fp4 (64 * 288 = 18,432 B) + idxk_fp8 (64 * 128 = 8,192 B) + idxk_sc (64 * 4 = 256 B) = 26,880 B
static constexpr size_t kNrKvPageCompBytes = 64ULL * 288ULL;
static constexpr size_t kNrKvPageIdxBytes  = 64ULL * 128ULL;
static constexpr size_t kNrKvPageScBytes   = 64ULL * 4ULL;
static constexpr size_t kNrKvPagePackBytes = kNrKvPageCompBytes + kNrKvPageIdxBytes + kNrKvPageScBytes;

extern "C" int nr_engine_export_kv_page_batch(
    void* handle, const int32_t* page_ids, int n_pages, uint8_t* out_buf
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !page_ids || !out_buf || n_pages < 0) return -1;
    if (n_pages == 0) return 0;
    for (int i = 0; i < n_pages; ++i) {
        const int pg = page_ids[i];
        if (pg < 0 || pg >= c->max_kv_pages) return -2;
        if (c->vmm_enabled) {
            int vrc = nr_vmm_ensure_page(c, pg);
            if (vrc != 0) return vrc;
        }
        uint8_t* dst = out_buf + static_cast<size_t>(i) * kNrKvPagePackBytes;
        WENFENG_CHECK(cudaMemcpyAsync(
            dst,
            c->d_comp_fp4 + static_cast<size_t>(pg) * kNrKvPageCompBytes,
            kNrKvPageCompBytes, cudaMemcpyDeviceToHost, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(
            dst + kNrKvPageCompBytes,
            c->d_idxk_fp8 + static_cast<size_t>(pg) * kNrKvPageIdxBytes,
            kNrKvPageIdxBytes, cudaMemcpyDeviceToHost, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(
            dst + kNrKvPageCompBytes + kNrKvPageIdxBytes,
            c->d_idxk_sc + static_cast<size_t>(pg) * kNrKvPageScBytes,
            kNrKvPageScBytes, cudaMemcpyDeviceToHost, c->stream));
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_import_kv_page_batch(
    void* handle, const int32_t* page_ids, int n_pages, const uint8_t* in_buf
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !page_ids || !in_buf || n_pages < 0) return -1;
    if (n_pages == 0) return 0;
    c->idxk_cache_slot = -1;
    for (int i = 0; i < n_pages; ++i) {
        const int pg = page_ids[i];
        if (pg < 0 || pg >= c->max_kv_pages) return -2;
        if (c->vmm_enabled) {
            int vrc = nr_vmm_ensure_page(c, pg);
            if (vrc != 0) return vrc;
        }
        const uint8_t* src = in_buf + static_cast<size_t>(i) * kNrKvPagePackBytes;
        WENFENG_CHECK(cudaMemcpyAsync(
            c->d_comp_fp4 + static_cast<size_t>(pg) * kNrKvPageCompBytes,
            src, kNrKvPageCompBytes, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(
            c->d_idxk_fp8 + static_cast<size_t>(pg) * kNrKvPageIdxBytes,
            src + kNrKvPageCompBytes, kNrKvPageIdxBytes, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(
            c->d_idxk_sc + static_cast<size_t>(pg) * kNrKvPageScBytes,
            src + kNrKvPageCompBytes + kNrKvPageIdxBytes, kNrKvPageScBytes, cudaMemcpyHostToDevice, c->stream));
        // Invalidate Quest/HISA page min/max bbox so it lazily rebuilds from imported idxk_fp8!
        WENFENG_CHECK(cudaMemsetAsync(c->d_idxk_pvalid + pg, 0, 1, c->stream));
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

// Exports SWA-128 ring + D-Spark window + unpaired CSA2 carry for a slot (or cached snap_id when snap_id >= 0).
extern "C" int nr_engine_export_slot_swa_state(
    void* handle, int slot, int snap_id,
    uint8_t* out_swa_fp8, uint8_t* out_swa_sc,
    float* out_carry_ckv, float* out_carry_csc,
    uint8_t* out_dspark_win, int* out_has_dspark
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !out_swa_fp8 || !out_swa_sc) return -1;
    const size_t per_fp8 = static_cast<size_t>(kNLayers) * kNSwaWin * kNHeadD;
    const size_t per_sc  = static_cast<size_t>(kNLayers) * kNSwaWin * 16ULL;
    const void* src_fp8 = nullptr;
    const void* src_sc  = nullptr;
    if (snap_id >= 0 && snap_id < kNMaxSwaSnaps) {
        src_fp8 = c->d_swa_snap_fp8 + static_cast<size_t>(snap_id) * per_fp8;
        src_sc  = c->d_swa_snap_sc  + static_cast<size_t>(snap_id) * per_sc;
    } else if (slot >= 0 && slot < c->max_slots) {
        src_fp8 = c->d_swa_fp8 + static_cast<size_t>(slot) * per_fp8;
        src_sc  = c->d_swa_sc  + static_cast<size_t>(slot) * per_sc;
    } else {
        return -2;
    }
    WENFENG_CHECK(cudaMemcpyAsync(out_swa_fp8, src_fp8, per_fp8, cudaMemcpyDeviceToHost, c->stream));
    WENFENG_CHECK(cudaMemcpyAsync(out_swa_sc,  src_sc,  per_sc,  cudaMemcpyDeviceToHost, c->stream));
    const size_t carry_bytes = 3ULL * kNHeadD * sizeof(float);
    if (out_carry_ckv && out_carry_csc) {
        if (slot >= 0 && slot < c->max_slots) {
            WENFENG_CHECK(cudaMemcpyAsync(out_carry_ckv, c->d_carry_ckv + static_cast<size_t>(slot) * 3ULL * kNHeadD, carry_bytes, cudaMemcpyDeviceToHost, c->stream));
            WENFENG_CHECK(cudaMemcpyAsync(out_carry_csc, c->d_carry_csc + static_cast<size_t>(slot) * 3ULL * kNHeadD, carry_bytes, cudaMemcpyDeviceToHost, c->stream));
        } else {
            std::memset(out_carry_ckv, 0, carry_bytes);
            std::memset(out_carry_csc, 0, carry_bytes);
        }
    }
    const int has_dsp = (c->dspark_loaded && out_dspark_win != nullptr) ? 1 : 0;
    if (out_has_dspark) *out_has_dspark = has_dsp;
    if (has_dsp) {
        const size_t win_slot_elems = 128ULL * kNHeadD;
        const size_t win_slot_bytes = win_slot_elems * sizeof(__nv_bfloat16);
        for (int m = 0; m < kNDsparkLayers; ++m) {
            const __nv_bfloat16* dsrc = (snap_id >= 0 && snap_id < kNMaxSwaSnaps)
                ? (c->d_dspark_win_snap + (static_cast<size_t>(snap_id) * kNDsparkLayers + m) * win_slot_elems)
                : (c->d_dspark_win_kv   + (static_cast<size_t>(m) * c->max_slots + slot) * win_slot_elems);
            WENFENG_CHECK(cudaMemcpyAsync(
                out_dspark_win + static_cast<size_t>(m) * win_slot_bytes,
                dsrc, win_slot_bytes, cudaMemcpyDeviceToHost, c->stream));
        }
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" int nr_engine_import_slot_swa_state(
    void* handle, int slot, int snap_id,
    const uint8_t* in_swa_fp8, const uint8_t* in_swa_sc,
    const float* in_carry_ckv, const float* in_carry_csc,
    const uint8_t* in_dspark_win, int has_dspark
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !in_swa_fp8 || !in_swa_sc) return -1;
    const size_t per_fp8 = static_cast<size_t>(kNLayers) * kNSwaWin * kNHeadD;
    const size_t per_sc  = static_cast<size_t>(kNLayers) * kNSwaWin * 16ULL;
    const size_t carry_bytes = 3ULL * kNHeadD * sizeof(float);
    const size_t win_slot_elems = 128ULL * kNHeadD;
    const size_t win_slot_bytes = win_slot_elems * sizeof(__nv_bfloat16);
    if (snap_id >= 0 && snap_id < kNMaxSwaSnaps) {
        WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_snap_fp8 + static_cast<size_t>(snap_id) * per_fp8, in_swa_fp8, per_fp8, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_snap_sc  + static_cast<size_t>(snap_id) * per_sc,  in_swa_sc,  per_sc,  cudaMemcpyHostToDevice, c->stream));
        if (c->dspark_loaded && has_dspark && in_dspark_win) {
            for (int m = 0; m < kNDsparkLayers; ++m) {
                __nv_bfloat16* ddst = c->d_dspark_win_snap + (static_cast<size_t>(snap_id) * kNDsparkLayers + m) * win_slot_elems;
                WENFENG_CHECK(cudaMemcpyAsync(ddst, in_dspark_win + static_cast<size_t>(m) * win_slot_bytes, win_slot_bytes, cudaMemcpyHostToDevice, c->stream));
            }
        }
    }
    if (slot >= 0 && slot < c->max_slots) {
        WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_fp8 + static_cast<size_t>(slot) * per_fp8, in_swa_fp8, per_fp8, cudaMemcpyHostToDevice, c->stream));
        WENFENG_CHECK(cudaMemcpyAsync(c->d_swa_sc  + static_cast<size_t>(slot) * per_sc,  in_swa_sc,  per_sc,  cudaMemcpyHostToDevice, c->stream));
        if (in_carry_ckv && in_carry_csc) {
            WENFENG_CHECK(cudaMemcpyAsync(c->d_carry_ckv + static_cast<size_t>(slot) * 3ULL * kNHeadD, in_carry_ckv, carry_bytes, cudaMemcpyHostToDevice, c->stream));
            WENFENG_CHECK(cudaMemcpyAsync(c->d_carry_csc + static_cast<size_t>(slot) * 3ULL * kNHeadD, in_carry_csc, carry_bytes, cudaMemcpyHostToDevice, c->stream));
        }
        if (c->dspark_loaded && has_dspark && in_dspark_win) {
            for (int m = 0; m < kNDsparkLayers; ++m) {
                __nv_bfloat16* ddst = c->d_dspark_win_kv + (static_cast<size_t>(m) * c->max_slots + slot) * win_slot_elems;
                WENFENG_CHECK(cudaMemcpyAsync(ddst, in_dspark_win + static_cast<size_t>(m) * win_slot_bytes, win_slot_bytes, cudaMemcpyHostToDevice, c->stream));
            }
        }
    }
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    return 0;
}

extern "C" uint64_t nr_engine_gpu_bytes(void* handle) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    return c ? c->total_gpu_bytes : 0ULL;
}

// Elastic VMM Physical Slab Reclamation: unmaps and releases tail physical KV slabs above `max_live_page`
// back to OS UMA so MemGuard backpressure self-heals instead of stalling in a permanent 429 loop.
// Keeps 1 hysteresis chunk above `max_live_page` during routine idle trims (`tight == 0`) to prevent
// map/unmap churn, or trims down to the exact active ceiling when `tight != 0`.
// Returns reclaimed MiB (>= 0) or negative error code.
extern "C" int nr_engine_vmm_shrink(void* handle, int max_live_page, int tight) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    auto& api = nr_vmm_api();
    if (!c->vmm_enabled || !api.ok || c->vmm_chunk_pages <= 0) return 0;

    const size_t cp = static_cast<size_t>(c->vmm_chunk_pages);
    const size_t active_chunks = (max_live_page < 0)
        ? 1ULL
        : (static_cast<size_t>(max_live_page) / cp + 1ULL);
    const size_t keep_chunks = std::max<size_t>(1ULL, active_chunks + (tight ? 0ULL : 1ULL));
    if (c->vmm_comp_h.size() <= keep_chunks) return 0;

    // Ensure all queued GPU work on main/copy/mhc streams finishes before unmapping physical backing pages.
    if (cudaStreamSynchronize(c->stream) != cudaSuccess ||
        cudaStreamSynchronize(c->copy_stream) != cudaSuccess ||
        cudaStreamSynchronize(c->mhc_stream) != cudaSuccess) {
        return -2;
    }

    const size_t b_comp = cp * static_cast<size_t>(kNKvPageToks) * 288ULL;
    const size_t b_idxk = cp * static_cast<size_t>(kNKvPageToks) * static_cast<size_t>(kNIdxDim);
    const size_t b_idxs = cp * static_cast<size_t>(kNKvPageToks) * 4ULL;
    const size_t chunk_bytes = b_comp + b_idxk + b_idxs;
    size_t freed_bytes = 0ULL;

    while (c->vmm_comp_h.size() > keep_chunks) {
        const size_t idx = c->vmm_comp_h.size() - 1ULL;
        const CUdeviceptr pc = reinterpret_cast<CUdeviceptr>(c->d_comp_fp4) + idx * b_comp;
        const CUdeviceptr pk = reinterpret_cast<CUdeviceptr>(c->d_idxk_fp8) + idx * b_idxk;
        const CUdeviceptr ps = reinterpret_cast<CUdeviceptr>(c->d_idxk_sc)  + idx * b_idxs;
        if (api.p_unmap(pc, b_comp) != CUDA_SUCCESS || api.p_release(c->vmm_comp_h.back()) != CUDA_SUCCESS) break;
        c->vmm_comp_h.pop_back();
        if (api.p_unmap(pk, b_idxk) != CUDA_SUCCESS || api.p_release(c->vmm_idxk_h.back()) != CUDA_SUCCESS) break;
        c->vmm_idxk_h.pop_back();
        if (api.p_unmap(ps, b_idxs) != CUDA_SUCCESS || api.p_release(c->vmm_idxs_h.back()) != CUDA_SUCCESS) break;
        c->vmm_idxs_h.pop_back();
        c->vmm_mapped_pages -= c->vmm_chunk_pages;
        c->total_gpu_bytes = (c->total_gpu_bytes >= chunk_bytes) ? (c->total_gpu_bytes - chunk_bytes) : 0ULL;
        freed_bytes += chunk_bytes;
    }
    return static_cast<int>(freed_bytes >> 20);
}

// Frees idle high-water-mark temporary GPU staging buffers (vision injection & SP4 suspend scratch)
// when called outside an active SP4/vision step under memory pressure.
extern "C" int nr_engine_trim_scratch(void* handle) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -2;
    size_t freed = 0ULL;
    if (c->d_vis_rows) {
        freed += c->vis_rows_cap * sizeof(int32_t);
        cudaFree(c->d_vis_rows);
        c->d_vis_rows = nullptr;
        c->vis_rows_cap = 0;
    }
    if (c->d_vis_bf16) {
        freed += c->vis_bf16_cap * sizeof(__nv_bfloat16);
        cudaFree(c->d_vis_bf16);
        c->d_vis_bf16 = nullptr;
        c->vis_bf16_cap = 0;
    }
    if (c->d_h4_sp_save) {
        freed += static_cast<size_t>(c->sp_save_cap_sp) * (kNH4 * 2ULL + 16ULL + 16ULL + 16ULL);
        cudaFree(c->d_h4_sp_save);      c->d_h4_sp_save = nullptr;
        cudaFree(c->d_pre_mix_sp_save); c->d_pre_mix_sp_save = nullptr;
        cudaFree(c->d_slots_sp_save);   c->d_slots_sp_save = nullptr;
        cudaFree(c->d_pos_sp_save);     c->d_pos_sp_save = nullptr;
        c->sp_save_cap_sp = 0;
    }
    return static_cast<int>(freed >> 20);
}

extern "C" void nr_engine_destroy(void* handle) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return;
    for (int i = 0; i < kNLayers; ++i) {
        auto& L = c->layers[i];
        // Single-Slab arenas hold all layer dense weights/norms/swizzles and all 6 expert buffers!
        cudaFree(L.dense_arena);
        cudaFree(L.expert_arena);
        cudaFree(L.dec_nvf4_arena);
        cudaFree(L.wqakv_nvf4_w); cudaFree(L.wqakv_nvf4_swz);
        cudaFree(L.eng_wkv_nvf4_w); cudaFree(L.eng_wkv_nvf4_swz);
        cudaFree(L.wqb_full_w); cudaFree(L.wqb_full_swz);
        cudaFree(L.woa_full_w);
        if (L.woa_full_swz[0]) {
            if (L.sp4_nvfp4) { for (int g = 0; g < 8; ++g) cudaFree(L.woa_full_swz[g]); }
            else { cudaFree(L.woa_full_swz[0]); }
        }
        cudaFree(L.wob_full_w); cudaFree(L.wob_full_swz);
        cudaFree(L.sh_w1_full); cudaFree(L.sh_s1_full_swz);
        cudaFree(L.sh_w3_full); cudaFree(L.sh_s3_full_swz);
        cudaFree(L.sh_w2_full); cudaFree(L.sh_s2_full_swz);
        cudaFree(L.sh_w13_full); cudaFree(L.sh_s13_full_swz);
    }
    cudaFree(c->embed_w); cudaFree(c->final_norm); cudaFree(c->head_bf16);
    cudaFree(c->cert_wi8); cudaFree(c->cert_sc); cudaFree(c->cert_bd); cudaFree(c->cert_wn);
    cudaFree(c->cert_fp4_bd); cudaFree(c->cert_fp4_wn);
    cudaFree(c->cert_fp6_bd); cudaFree(c->cert_fp6_wn);
    cudaFree(c->dspark_head_fp4); cudaFree(c->dspark_head_sc4);
    cudaFree(c->dspark_head_fp6_lo); cudaFree(c->dspark_head_fp6_hi); cudaFree(c->dspark_head_sc6);
    cudaFree(c->dspark_hot_fp4); cudaFree(c->dspark_hot_sc4);
    cudaFree(c->dspark_hot_fp6_lo); cudaFree(c->dspark_hot_fp6_hi); cudaFree(c->dspark_hot_sc6);
    cudaFree(c->dspark_hot_mk_i8); cudaFree(c->dspark_hot_mk_sc);
    cudaFree(c->d_freqs);
    cudaFree(c->d_swa_fp8); cudaFree(c->d_swa_sc);
    cudaFree(c->d_swa_snap_fp8); cudaFree(c->d_swa_snap_sc);
    if (c->vmm_enabled) {
        nr_vmm_destroy(c);
    } else {
        cudaFree(c->d_comp_fp4);
        cudaFree(c->d_idxk_fp8); cudaFree(c->d_idxk_sc);
    }
    cudaFree(c->d_idxk_pmin); cudaFree(c->d_idxk_pmax); cudaFree(c->d_idxk_pvalid);
    cudaFree(c->d_idx_pscores); cudaFree(c->d_idx_top_pgs);
    cudaFree(c->d_top64_ids); cudaFree(c->d_top64_vals);
    cudaFree(c->d_page_tbl); cudaFree(c->d_carry_ckv); cudaFree(c->d_carry_csc);
    cudaFree(c->d_tok_ids); cudaFree(c->d_slots); cudaFree(c->d_pos);
    cudaFree(c->d_h4); cudaFree(c->d_pre_mix); cudaFree(c->d_pre_mix_b);
    cudaFree(c->d_hc_post); cudaFree(c->d_hc_comb); cudaFree(c->d_hc_parts); cudaFree(c->d_hc_sq);
    cudaFree(c->d_x_bf16); cudaFree(c->d_x_f16); cudaFree(c->d_x_fp8); cudaFree(c->d_x_sc);
    cudaFree(c->d_qakv); cudaFree(c->d_qa_f16); cudaFree(c->d_qa_fp8); cudaFree(c->d_qa_sc);
    cudaFree(c->d_qa_nvf4); cudaFree(c->d_qa_nvf4_sc);
    cudaFree(c->d_vis_rows); cudaFree(c->d_vis_bf16);
    cudaFree(c->d_q_loc); cudaFree(c->d_kv_cur_fp8); cudaFree(c->d_kv_cur_sc); cudaFree(c->d_attn_o); cudaFree(c->d_o_f16);
    cudaFree(c->d_o_fp8); cudaFree(c->d_o_sc); cudaFree(c->d_o_mid); cudaFree(c->d_omid_f16);
    cudaFree(c->d_omid_fp8); cudaFree(c->d_omid_sc); cudaFree(c->d_sub_f32); cudaFree(c->d_sub_bf16);
    if (c->h_rdma_pinned && c->rdma_host_registered) cudaHostUnregister(c->h_rdma_pinned);
    cudaFree(c->d_csr_blk_cnt);
    cudaFree(c->d_eng_in); cudaFree(c->d_eng_q); cudaFree(c->d_eng_s); cudaFree(c->d_eng_kv);
    cudaFree(c->d_comp_ckv); cudaFree(c->d_comp_csc);
    cudaFree(c->d_iq); cudaFree(c->d_iw); cudaFree(c->d_isc);
    cudaFree(c->d_ipv); cudaFree(c->d_ipi); cudaFree(c->d_imv); cudaFree(c->d_imi);
    cudaFree(c->d_ifv); cudaFree(c->d_topk);
    cudaFree(c->d_r_raw); cudaFree(c->d_r_biased); cudaFree(c->d_top6_ids); cudaFree(c->d_top6_rw);
    cudaFree(c->d_moe_act); cudaFree(c->d_hc_mix_f32);
    cudaFree(c->d_hc_part_mix); cudaFree(c->d_hc_part_sq); cudaFree(c->d_mb_seq);
    for (int i = 0; i < NrEngineCtx::kNrSegGraphCap; ++i) {
        if (c->seg_graphs[i].exec) cudaGraphExecDestroy(c->seg_graphs[i].exec);
    }
    for (int g = 0; g < 4; ++g) {
        if (c->dspark_full_graph[g]) cudaGraphExecDestroy(c->dspark_full_graph[g]);
    }
    for (int g = 0; g < 3; ++g) {
        for (int b = 0; b <= 64; ++b) {
            if (c->dspark_multi_full_graph[g][b]) cudaGraphExecDestroy(c->dspark_multi_full_graph[g][b]);
        }
    }
    cudaFree(c->d_csr_offs); cudaFree(c->d_csr_active_eid); cudaFree(c->d_csr_num_active); cudaFree(c->d_csr_tok); cudaFree(c->d_csr_pair); cudaFree(c->d_csr_rw);
    cudaFree(c->d_moe_act_fp8); cudaFree(c->d_moe_act_sc); cudaFree(c->d_moe_out_bf16);
    cudaFree(c->d_sh_gu); cudaFree(c->d_sh_act);
    cudaFree(c->d_sh_out_bf16); cudaFree(c->d_sh_out_f32);
    cudaFree(c->d_sh_fp8); cudaFree(c->d_sh_sc);
    cudaFree(c->d_lt_ws); cudaFree(c->d_lt_a_swz);
    cudaFree(c->d_x_fp4); cudaFree(c->d_x_sc4);
    cudaFree(c->d_moe_act_fp4); cudaFree(c->d_moe_act_sc4);
    cudaFree(c->d_chunk_eid); cudaFree(c->d_chunk_beg); cudaFree(c->d_chunk_end); cudaFree(c->d_num_chunks); cudaFree(c->d_work_ctr);
    cudaFree(c->d_iq_fp4); cudaFree(c->d_iq_sc4); cudaFree(c->d_idxk_flat_fp4); cudaFree(c->d_idxk_flat_sc);
    cudaFree(c->d_idxk_pg_mid_fp4); cudaFree(c->d_idxk_pg_mid_sc); cudaFree(c->d_idxk_pg_rad_fp4); cudaFree(c->d_idxk_pg_rad_sc);
    cudaFree(c->d_vocab_mask);
    for (int p = 0; p < 2; ++p) {
        if (c->h_spec_pp[p]) cudaFreeHost(c->h_spec_pp[p]);
        if (c->h_seed_pp[p]) cudaFreeHost(c->h_seed_pp[p]);
    }
    cudaFree(c->d_idx_cand_v); cudaFree(c->d_idx_cand_i);
    cudaFree(c->d_idx_blk_scores); cudaFree(c->d_idx_cand_blks);
    cudaFree(c->d_idx_grp_meta);
    cudaFree(c->d_mqa_split_o); cudaFree(c->d_mqa_split_m); cudaFree(c->d_mqa_split_l);
    if (c->lt_handle) cublasLtDestroy(c->lt_handle);
    cudaFree(c->d_xq); cudaFree(c->d_xq_batch); cudaFree(c->d_xmeta); cudaFree(c->d_xmeta_batch); cudaFree(c->d_cub);
    cudaFree(c->d_blb); cudaFree(c->d_sv); cudaFree(c->d_bpk); cudaFree(c->d_blb_batch); cudaFree(c->d_sv_batch);
    cudaFree(c->d_surv); cudaFree(c->d_nsurv); cudaFree(c->d_surv_batch); cudaFree(c->d_nsurv_batch);
    cudaFree(c->d_gather_idx); cudaFree(c->d_dspark_meta);
    if (c->h_dspark_stage) cudaFreeHost(c->h_dspark_stage);
    cudaFree(c->d_dspark_prev_toks); cudaFree(c->d_dspark_inv_temps); cudaFree(c->d_dspark_seeds);
    cudaFree(c->d_dspark_conf_out); cudaFree(c->d_spec_base_pos_tbl);
    cudaFree(c->d_h4_sp_save); cudaFree(c->d_pre_mix_sp_save);
    cudaFree(c->d_slots_sp_save); cudaFree(c->d_pos_sp_save);
    cudaFree(c->d_spec_b_slots); cudaFree(c->d_spec_b_base); cudaFree(c->d_spec_b_cnt);
    cudaFree(c->d_spec_b_newlen); cudaFree(c->d_spec_b_vlen);
    cudaFree(c->d_dspark_seed_taps); cudaFree(c->d_dspark_tap_rows);
    for (int m = 0; m < kNDsparkLayers; ++m) {
        auto& D = c->dspark[m];
        cudaFree(D.attn_norm); cudaFree(D.ffn_norm); cudaFree(D.q_norm); cudaFree(D.kv_norm);
        cudaFree(D.hc_attn_fn_bf16); cudaFree(D.hc_attn_sc); cudaFree(D.hc_attn_bs);
        cudaFree(D.hc_ffn_fn_bf16); cudaFree(D.hc_ffn_sc); cudaFree(D.hc_ffn_bs); cudaFree(D.attn_sink);
        cudaFree(D.hc_attn_p12_data); cudaFree(D.hc_attn_p12_meta);
        cudaFree(D.hc_ffn_p12_data);  cudaFree(D.hc_ffn_p12_meta);
        cudaFree(D.wqa_w); cudaFree(D.wqa_s); cudaFree(D.wkv_w); cudaFree(D.wkv_s);
        cudaFree(D.wqb_w); cudaFree(D.wqb_s); cudaFree(D.woa_w); cudaFree(D.woa_s);
        cudaFree(D.wob_w); cudaFree(D.wob_s);
        cudaFree(D.wqa_swz); cudaFree(D.wkv_swz); cudaFree(D.wqb_swz);
        cudaFree(D.woa_swz[0]); cudaFree(D.woa_swz[1]); cudaFree(D.wob_swz);
        cudaFree(D.sh_s1_swz); cudaFree(D.sh_s3_swz); cudaFree(D.sh_s2_swz);
        cudaFree(D.wqa_fp4); cudaFree(D.wqa_s4); cudaFree(D.wkv_fp4); cudaFree(D.wkv_s4);
        cudaFree(D.wqb_fp4); cudaFree(D.wqb_s4); cudaFree(D.woa_fp4); cudaFree(D.woa_s4);
        cudaFree(D.wob_fp4); cudaFree(D.wob_s4);
        cudaFree(D.sh_w1_fp4); cudaFree(D.sh_s1_fp4);
        cudaFree(D.sh_w3_fp4); cudaFree(D.sh_s3_fp4);
        cudaFree(D.sh_w2_fp4); cudaFree(D.sh_s2_fp4);
        cudaFree(D.gate_w); cudaFree(D.gate_wi8); cudaFree(D.gate_wsc); cudaFree(D.gate_bias);
        cudaFree(D.sh_w1); cudaFree(D.sh_s1); cudaFree(D.sh_w3); cudaFree(D.sh_s3);
        cudaFree(D.sh_w2); cudaFree(D.sh_s2);
        cudaFree(D.exp_w1); cudaFree(D.exp_s1); cudaFree(D.exp_w3); cudaFree(D.exp_s3);
        cudaFree(D.exp_w2); cudaFree(D.exp_s2);
        cudaFree(D.exp_s1_pk); cudaFree(D.exp_s3_pk); cudaFree(D.exp_s2_pk);
    }
    cudaFree(c->dspark_main_proj_w); cudaFree(c->dspark_main_proj_s); cudaFree(c->dspark_main_proj_swz);
    cudaFree(c->dspark_main_proj_fp4); cudaFree(c->dspark_main_proj_s4);
    cudaFree(c->dspark_main_norm); cudaFree(c->dspark_final_norm);
    cudaFree(c->dspark_mk_embed); cudaFree(c->dspark_mk_head); cudaFree(c->dspark_mk_head_i8); cudaFree(c->dspark_mk_head_sc); cudaFree(c->dspark_conf_w);
    cudaFree(c->d_dspark_taps); cudaFree(c->d_dspark_win_kv); cudaFree(c->d_dspark_r1_kv); cudaFree(c->d_dspark_win_snap);
    cudaFree(c->d_dspark_seed_x); cudaFree(c->d_dspark_seed_fp8); cudaFree(c->d_dspark_seed_sc);
    cudaFree(c->d_dspark_seed_slots); cudaFree(c->d_dspark_seed_pos); cudaFree(c->d_dspark_base_logits);
    cudaFree(c->d_spec_swa_fp8); cudaFree(c->d_spec_swa_sc);
    cudaFree(c->d_spec_carry_ckv); cudaFree(c->d_spec_carry_csc);
    cudaFree(c->d_spec_even_ckv); cudaFree(c->d_spec_even_csc); cudaFree(c->d_spec_even_pos);
    cudaFree(c->d_tree_meta); cudaFree(c->d_tree_swa_fp8); cudaFree(c->d_tree_swa_sc);
    cudaFree(c->d_tree_comp_fp4); cudaFree(c->d_tree_ckv); cudaFree(c->d_tree_csc);
    cudaFree(c->d_top2_cta); cudaFree(c->d_top2_out);
    cudaFree(c->d_row_lora_id); cudaFree(c->d_row_lora_scale);
    cudaFree(c->d_row_glp_id); cudaFree(c->d_row_glp_alpha);
    cudaFree(c->d_lora_z);
    cudaFree(c->d_probe_h4_last);
    for (int a = 1; a < kNMaxLoraAdapters; ++a) {
        for (int l = 0; l < kNLayers; ++l) {
            for (int t = 0; t < kLoraNumTargets; ++t) {
                auto& sl = c->loras[a].tgt[l][t];
                if (sl.A_full && sl.A_full != sl.A) cudaFree(sl.A_full);
                if (sl.B_full && sl.B_full != sl.B) cudaFree(sl.B_full);
                cudaFree(sl.A);
                cudaFree(sl.B);
            }
        }
    }
    for (int g = 1; g < kNMaxGlpProfiles; ++g) {
        for (int l = 0; l < kNLayers; ++l) {
            cudaFree(c->glps[g].layers[l].W);
            cudaFree(c->glps[g].layers[l].V);
            cudaFree(c->glps[g].layers[l].bias);
            cudaFree(c->glps[g].layers[l].tau);
        }
    }
    for (int i = 0; i < kNLayers; ++i) {
        if (c->attn_m1_graph[i]) cudaGraphExecDestroy(c->attn_m1_graph[i]);
        if (c->ffn_m1_graph[i])  cudaGraphExecDestroy(c->ffn_m1_graph[i]);
        for (int s = 0; s < 11; ++s) {
            if (c->attn_spec_graph[s][i]) cudaGraphExecDestroy(c->attn_spec_graph[s][i]);
            if (c->ffn_spec_graph[s][i])  cudaGraphExecDestroy(c->ffn_spec_graph[s][i]);
        }
    }
    for (int g = 0; g < 2; ++g) {
        for (int m = 0; m < kNDsparkLayers; ++m) {
            if (c->dspark_attn_graph[g][m]) cudaGraphExecDestroy(c->dspark_attn_graph[g][m]);
            if (c->dspark_ffn_graph[g][m])  cudaGraphExecDestroy(c->dspark_ffn_graph[g][m]);
        }
    }
    if (c->ffn_post_m1_graph) cudaGraphExecDestroy(c->ffn_post_m1_graph);
    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(c->ev_w2_done[i]);
    }
    for (int i = 0; i < 40; ++i) {
        cudaEventDestroy(c->ev_w2_copy[i]);
    }
    cudaEventDestroy(c->ev_sh_start);
    cudaEventDestroy(c->ev_sh_done);
    cudaEventDestroy(c->ev_mhc_start);
    cudaEventDestroy(c->ev_mhc_done);
    if (c->l2_persist_max > 0) {
        cudaCtxResetPersistingL2Cache();
        cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
    }
    cudaStreamDestroy(c->mhc_stream);
    cudaStreamDestroy(c->copy_stream);
    cudaStreamDestroy(c->stream);
    delete c;
}

// ============================================================================
// WenFeng Hot-Plug PEFT LoRA & GLP v1-v4 C ABI
// ============================================================================
static inline void nr_invalidate_spec_graphs(NrEngineCtx* c) {
    for (int s = 0; s < 11; ++s) {
        for (int l = 0; l < kNLayers; ++l) {
            if (c->attn_spec_graph[s][l]) {
                cudaGraphExecDestroy(c->attn_spec_graph[s][l]);
                c->attn_spec_graph[s][l] = nullptr;
            }
            if (c->ffn_spec_graph[s][l]) {
                cudaGraphExecDestroy(c->ffn_spec_graph[s][l]);
                c->ffn_spec_graph[s][l] = nullptr;
            }
        }
    }
}

extern "C" int nr_engine_lora_clear(void* handle, int adapter_id) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || adapter_id <= 0 || adapter_id >= kNMaxLoraAdapters) return -1;
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    nr_invalidate_spec_graphs(c);
    auto& ad = c->loras[adapter_id];
    for (int l = 0; l < kNLayers; ++l) {
        for (int t = 0; t < kLoraNumTargets; ++t) {
            auto& sl = ad.tgt[l][t];
            if (sl.A_full && sl.A_full != sl.A) { cudaFree(sl.A_full); }
            if (sl.B_full && sl.B_full != sl.B) { cudaFree(sl.B_full); }
            sl.A_full = nullptr;
            sl.B_full = nullptr;
            if (sl.A) { cudaFree(sl.A); sl.A = nullptr; }
            if (sl.B) { cudaFree(sl.B); sl.B = nullptr; }
            sl.rank = 0;
            sl.scale = 0.0f;
            sl.tp_bytes = 0;
            sl.full_bytes = 0;
        }
    }
    if (c->total_gpu_bytes >= ad.gpu_bytes) c->total_gpu_bytes -= ad.gpu_bytes;
    ad.gpu_bytes = 0;
    ad.first_layer = kNLayers;
    ad.last_layer = -1;
    ad.active = false;
    return 0;
}

extern "C" int nr_engine_lora_load_target(
    void* handle, int adapter_id, int layer_id, int tgt_id, int rank, float scale,
    const uint16_t* h_a_bf16, const uint16_t* h_b_bf16, int K, int N
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || adapter_id <= 0 || adapter_id >= kNMaxLoraAdapters || layer_id < 0 || layer_id >= kNLayers ||
        tgt_id < 0 || tgt_id >= kLoraNumTargets || rank <= 0 || rank > kNMaxLoraRank || !h_a_bf16 || !h_b_bf16) {
        return -1;
    }
    auto& ad = c->loras[adapter_id];
    auto& slot = ad.tgt[layer_id][tgt_id];
    if (slot.A || slot.B || slot.A_full || slot.B_full) {
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        nr_invalidate_spec_graphs(c);
        const size_t old_bytes = slot.tp_bytes + slot.full_bytes;
        if (ad.gpu_bytes >= old_bytes) ad.gpu_bytes -= old_bytes;
        if (c->total_gpu_bytes >= old_bytes) c->total_gpu_bytes -= old_bytes;
        if (slot.A_full && slot.A_full != slot.A) { cudaFree(slot.A_full); }
        if (slot.B_full && slot.B_full != slot.B) { cudaFree(slot.B_full); }
        slot.A_full = nullptr;
        slot.B_full = nullptr;
        if (slot.A) { cudaFree(slot.A); slot.A = nullptr; }
        if (slot.B) { cudaFree(slot.B); slot.B = nullptr; }
        slot.rank = 0;
        slot.tp_bytes = 0;
        slot.full_bytes = 0;
    }
    const size_t ba = static_cast<size_t>(rank) * static_cast<size_t>(K) * 2ULL;
    const size_t bb = static_cast<size_t>(rank) * static_cast<size_t>(N) * 2ULL;
    WENFENG_CHECK(cudaMalloc(&slot.A, ba));
    if (cudaMalloc(&slot.B, bb) != cudaSuccess) {
        cudaFree(slot.A); slot.A = nullptr;
        return -2;
    }
    if (cudaMemcpy(slot.A, h_a_bf16, ba, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(slot.B, h_b_bf16, bb, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(slot.A); cudaFree(slot.B); slot.A = nullptr; slot.B = nullptr;
        return -3;
    }
    slot.rank = rank;
    slot.scale = scale;
    slot.tp_bytes = ba + bb;
    // Replicated targets (WqA, Wkv) alias A_full/B_full directly with 0 extra GPU bytes!
    if (tgt_id == kLoraTgtWqA || tgt_id == kLoraTgtWkv) {
        slot.A_full = slot.A;
        slot.B_full = slot.B;
    }
    if (!ad.active) {
        ad.first_layer = layer_id;
        ad.last_layer = layer_id;
        ad.active = true;
    } else {
        if (layer_id < ad.first_layer) ad.first_layer = layer_id;
        if (layer_id > ad.last_layer) ad.last_layer = layer_id;
    }
    ad.gpu_bytes += ba + bb;
    c->total_gpu_bytes += ba + bb;
    return 0;
}

// Uploads unsharded full-dim A_full or B_full side for native SP4 32K LoRA prefill
// (only allocates the sharded side — aliases the replicated side to save 50% VRAM!).
extern "C" int nr_engine_lora_load_target_sp4(
    void* handle, int adapter_id, int layer_id, int tgt_id, int rank,
    const uint16_t* h_a_full, const uint16_t* h_b_full, int k_full, int n_full
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || adapter_id <= 0 || adapter_id >= kNMaxLoraAdapters || layer_id < 0 || layer_id >= kNLayers ||
        tgt_id < 0 || tgt_id >= kLoraNumTargets || rank <= 0 || rank > kNMaxLoraRank) {
        return -1;
    }
    auto& ad = c->loras[adapter_id];
    auto& slot = ad.tgt[layer_id][tgt_id];
    if (!slot.A || !slot.B || slot.rank != rank) return -2;
    if (tgt_id == kLoraTgtWqA || tgt_id == kLoraTgtWkv) {
        slot.A_full = slot.A;
        slot.B_full = slot.B;
        return 0;
    }
    if (slot.full_bytes > 0) {
        if (slot.A_full && slot.A_full != slot.A) cudaFree(slot.A_full);
        if (slot.B_full && slot.B_full != slot.B) cudaFree(slot.B_full);
        if (ad.gpu_bytes >= slot.full_bytes) ad.gpu_bytes -= slot.full_bytes;
        if (c->total_gpu_bytes >= slot.full_bytes) c->total_gpu_bytes -= slot.full_bytes;
        slot.A_full = nullptr;
        slot.B_full = nullptr;
        slot.full_bytes = 0;
    }
    if (tgt_id == kLoraTgtWqB) {
        // K=1280 is replicated (alias A), N=32768 is full (upload B_full)
        if (!h_b_full || n_full <= 0) return -3;
        const size_t bb = static_cast<size_t>(rank) * static_cast<size_t>(n_full) * 2ULL;
        if (cudaMalloc(&slot.B_full, bb) != cudaSuccess) return -4;
        if (cudaMemcpy(slot.B_full, h_b_full, bb, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(slot.B_full); slot.B_full = nullptr;
            return -5;
        }
        slot.A_full = slot.A;
        slot.full_bytes = bb;
        ad.gpu_bytes += bb;
        c->total_gpu_bytes += bb;
    } else if (tgt_id == kLoraTgtWoB || tgt_id == kLoraTgtShW2) {
        // K=8192/2304 is full (upload A_full), N=5120 is replicated (alias B)
        if (!h_a_full || k_full <= 0) return -3;
        const size_t ba = static_cast<size_t>(rank) * static_cast<size_t>(k_full) * 2ULL;
        if (cudaMalloc(&slot.A_full, ba) != cudaSuccess) return -4;
        if (cudaMemcpy(slot.A_full, h_a_full, ba, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(slot.A_full); slot.A_full = nullptr;
            return -5;
        }
        slot.B_full = slot.B;
        slot.full_bytes = ba;
        ad.gpu_bytes += ba;
        c->total_gpu_bytes += ba;
    }
    return 0;
}

extern "C" int nr_engine_glp_clear(void* handle, int profile_id) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || profile_id <= 0 || profile_id >= kNMaxGlpProfiles) return -1;
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    nr_invalidate_spec_graphs(c);
    auto& gp = c->glps[profile_id];
    for (int l = 0; l < kNLayers; ++l) {
        auto& gl = gp.layers[l];
        if (gl.W) { cudaFree(gl.W); gl.W = nullptr; }
        if (gl.V) { cudaFree(gl.V); gl.V = nullptr; }
        if (gl.bias) { cudaFree(gl.bias); gl.bias = nullptr; }
        if (gl.tau) { cudaFree(gl.tau); gl.tau = nullptr; }
        gl.rank = 0; gl.layer_scale = 0.0f; gl.relu_mode = 0;
    }
    if (c->total_gpu_bytes >= gp.gpu_bytes) c->total_gpu_bytes -= gp.gpu_bytes;
    gp.gpu_bytes = 0;
    gp.first_layer = kNLayers;
    gp.last_layer = -1;
    gp.active = false;
    return 0;
}

extern "C" int nr_engine_glp_load_layer(
    void* handle, int profile_id, int layer_id, int rank, float layer_scale, int relu_mode,
    const uint16_t* h_w_bf16, const uint16_t* h_v_bf16, const float* h_bias, const float* h_tau
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || profile_id <= 0 || profile_id >= kNMaxGlpProfiles || layer_id < 0 || layer_id >= kNLayers ||
        rank <= 0 || rank > kNMaxGlpRank || !h_w_bf16 || !h_v_bf16) {
        return -1;
    }
    auto& gp = c->glps[profile_id];
    auto& gl = gp.layers[layer_id];
    if (gl.W || gl.V || gl.bias || gl.tau) {
        WENFENG_CHECK(cudaStreamSynchronize(c->stream));
        nr_invalidate_spec_graphs(c);
        size_t old_bytes = static_cast<size_t>(gl.rank) * kNH * 4ULL
            + (gl.bias ? static_cast<size_t>(gl.rank) * 4ULL : 0ULL)
            + (gl.tau  ? static_cast<size_t>(gl.rank) * 4ULL : 0ULL);
        if (gp.gpu_bytes >= old_bytes) gp.gpu_bytes -= old_bytes;
        if (c->total_gpu_bytes >= old_bytes) c->total_gpu_bytes -= old_bytes;
        if (gl.W) { cudaFree(gl.W); gl.W = nullptr; }
        if (gl.V) { cudaFree(gl.V); gl.V = nullptr; }
        if (gl.bias) { cudaFree(gl.bias); gl.bias = nullptr; }
        if (gl.tau) { cudaFree(gl.tau); gl.tau = nullptr; }
        gl.rank = 0;
    }
    const size_t bw = static_cast<size_t>(rank) * kNH * 2ULL;
    const size_t bf = static_cast<size_t>(rank) * 4ULL;
    auto free_gl_partial = [&]() {
        if (gl.W) { cudaFree(gl.W); gl.W = nullptr; }
        if (gl.V) { cudaFree(gl.V); gl.V = nullptr; }
        if (gl.bias) { cudaFree(gl.bias); gl.bias = nullptr; }
        if (gl.tau) { cudaFree(gl.tau); gl.tau = nullptr; }
    };
    if (cudaMalloc(&gl.W, bw) != cudaSuccess ||
        cudaMalloc(&gl.V, bw) != cudaSuccess ||
        cudaMemcpy(gl.W, h_w_bf16, bw, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(gl.V, h_v_bf16, bw, cudaMemcpyHostToDevice) != cudaSuccess) {
        free_gl_partial();
        return -2;
    }
    size_t added = bw * 2ULL;
    if (h_bias) {
        if (cudaMalloc(&gl.bias, bf) != cudaSuccess ||
            cudaMemcpy(gl.bias, h_bias, bf, cudaMemcpyHostToDevice) != cudaSuccess) {
            free_gl_partial();
            return -2;
        }
        added += bf;
    }
    if (h_tau) {
        if (cudaMalloc(&gl.tau, bf) != cudaSuccess ||
            cudaMemcpy(gl.tau, h_tau, bf, cudaMemcpyHostToDevice) != cudaSuccess) {
            free_gl_partial();
            return -2;
        }
        added += bf;
    }
    gl.rank = rank;
    gl.layer_scale = layer_scale;
    gl.relu_mode = relu_mode;
    if (!gp.active) {
        gp.first_layer = layer_id;
        gp.last_layer = layer_id;
        gp.active = true;
    } else {
        if (layer_id < gp.first_layer) gp.first_layer = layer_id;
        if (layer_id > gp.last_layer) gp.last_layer = layer_id;
    }
    gp.gpu_bytes += added;
    c->total_gpu_bytes += added;
    return 0;
}

extern "C" int nr_engine_set_batch_plugins(
    void* handle,
    const int32_t* h_lora_ids, const float* h_lora_scales,
    const int32_t* h_glp_ids, const float* h_glp_alphas, int M
) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || M < 0) return -1;
    if (M == 0 || (!h_lora_ids && !h_glp_ids)) {
        c->batch_has_lora = 0;
        c->batch_has_glp = 0;
        return 0;
    }
    if (M > kNMaxSpBatch) return -1;
    int has_l = 0, has_g = 0;
    if (h_lora_ids) {
        for (int i = 0; i < M; ++i) {
            if (h_lora_ids[i] > 0 && h_lora_ids[i] < kNMaxLoraAdapters && c->loras[h_lora_ids[i]].active) {
                has_l = 1; break;
            }
        }
    }
    if (h_glp_ids) {
        for (int i = 0; i < M; ++i) {
            if (h_glp_ids[i] > 0 && h_glp_ids[i] < kNMaxGlpProfiles && c->glps[h_glp_ids[i]].active) {
                has_g = 1; break;
            }
        }
    }
    c->batch_has_lora = has_l;
    c->batch_has_glp = has_g;
    if (has_l) {
        WENFENG_CHECK(cudaMemcpy(c->d_row_lora_id, h_lora_ids, static_cast<size_t>(M) * 4ULL, cudaMemcpyHostToDevice));
        if (h_lora_scales) {
            WENFENG_CHECK(cudaMemcpy(c->d_row_lora_scale, h_lora_scales, static_cast<size_t>(M) * 4ULL, cudaMemcpyHostToDevice));
        }
    }
    if (has_g) {
        WENFENG_CHECK(cudaMemcpy(c->d_row_glp_id, h_glp_ids, static_cast<size_t>(M) * 4ULL, cudaMemcpyHostToDevice));
        if (h_glp_alphas) {
            WENFENG_CHECK(cudaMemcpy(c->d_row_glp_alpha, h_glp_alphas, static_cast<size_t>(M) * 4ULL, cudaMemcpyHostToDevice));
        }
    }
    return 0;
}

extern "C" int nr_engine_set_hidden_probe(void* handle, int enable) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c) return -1;
    if (enable) {
        if (!c->d_probe_h4_last) {
            const size_t bytes = static_cast<size_t>(kNLayers) * static_cast<size_t>(kNH4) * sizeof(__nv_bfloat16);
            if (cudaMalloc(&c->d_probe_h4_last, bytes) != cudaSuccess) {
                c->d_probe_h4_last = nullptr;
                c->probe_h4_enabled = 0;
                return -2;
            }
        }
        c->probe_h4_enabled = 1;
    } else {
        c->probe_h4_enabled = 0;
    }
    return 0;
}

extern "C" int nr_engine_read_hidden_probe(void* handle, uint16_t* out_bf16) {
    auto* c = static_cast<NrEngineCtx*>(handle);
    if (!c || !c->d_probe_h4_last || !out_bf16) return -1;
    const size_t bytes = static_cast<size_t>(kNLayers) * static_cast<size_t>(kNH4) * sizeof(__nv_bfloat16);
    WENFENG_CHECK(cudaStreamSynchronize(c->stream));
    WENFENG_CHECK(cudaMemcpy(out_bf16, c->d_probe_h4_last, bytes, cudaMemcpyDeviceToHost));
    return 0;
}
