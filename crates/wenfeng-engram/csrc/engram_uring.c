#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    int    ok;
    uint64_t total_pages;
    double batch4_us;
    double batch8_us;
    double batch32_us;
    double batch32_kiops;
    double batch32_mbps;
} WenfengEngramBenchResult;

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, NULL, 0);
}

static int sys_io_uring_register(int fd, unsigned opcode, void* arg, unsigned nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

static uint64_t now_ms_u64(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)(ts.tv_nsec / 1000000L);
}

typedef struct {
    int fd;
    struct io_uring_params params;
    void* sq_ptr;
    size_t sq_sz;
    void* cq_ptr;
    size_t cq_sz;
    struct io_uring_sqe* sqes;
    size_t sqes_sz;
    uint32_t* sq_head;
    uint32_t* sq_tail;
    uint32_t* sq_mask;
    uint32_t* sq_array;
    uint32_t* cq_head;
    uint32_t* cq_tail;
    uint32_t* cq_mask;
    struct io_uring_cqe* cqes;
    uint64_t batch_gen;
} UringCtx;

static int uring_init(UringCtx* u, unsigned entries) {
    memset(u, 0, sizeof(*u));
    u->fd = sys_io_uring_setup(entries, &u->params);
    if (u->fd < 0) return -1;

    u->sq_sz = u->params.sq_off.array + u->params.sq_entries * sizeof(uint32_t);
    u->cq_sz = u->params.cq_off.cqes + u->params.cq_entries * sizeof(struct io_uring_cqe);
    if (u->params.features & IORING_FEAT_SINGLE_MMAP) {
        if (u->cq_sz > u->sq_sz) u->sq_sz = u->cq_sz;
        u->cq_sz = u->sq_sz;
    }
    u->sq_ptr = mmap(NULL, u->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                     u->fd, IORING_OFF_SQ_RING);
    if (u->sq_ptr == MAP_FAILED) {
        u->sq_ptr = NULL;
        close(u->fd); u->fd = -1;
        return -2;
    }
    if (u->params.features & IORING_FEAT_SINGLE_MMAP) {
        u->cq_ptr = u->sq_ptr;
    } else {
        u->cq_ptr = mmap(NULL, u->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                         u->fd, IORING_OFF_CQ_RING);
        if (u->cq_ptr == MAP_FAILED) {
            u->cq_ptr = NULL;
            munmap(u->sq_ptr, u->sq_sz); u->sq_ptr = NULL;
            close(u->fd); u->fd = -1;
            return -3;
        }
    }
    u->sqes_sz = u->params.sq_entries * sizeof(struct io_uring_sqe);
    u->sqes = (struct io_uring_sqe*)mmap(NULL, u->sqes_sz, PROT_READ | PROT_WRITE,
                                         MAP_SHARED | MAP_POPULATE, u->fd, IORING_OFF_SQES);
    if (u->sqes == MAP_FAILED) {
        u->sqes = NULL;
        if (u->cq_ptr && u->cq_ptr != u->sq_ptr) munmap(u->cq_ptr, u->cq_sz);
        munmap(u->sq_ptr, u->sq_sz);
        u->sq_ptr = NULL; u->cq_ptr = NULL;
        close(u->fd); u->fd = -1;
        return -4;
    }

    u->sq_head  = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.head);
    u->sq_tail  = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.tail);
    u->sq_mask  = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.ring_mask);
    u->sq_array = (uint32_t*)((uint8_t*)u->sq_ptr + u->params.sq_off.array);
    u->cq_head  = (uint32_t*)((uint8_t*)u->cq_ptr + u->params.cq_off.head);
    u->cq_tail  = (uint32_t*)((uint8_t*)u->cq_ptr + u->params.cq_off.tail);
    u->cq_mask  = (uint32_t*)((uint8_t*)u->cq_ptr + u->params.cq_off.ring_mask);
    u->cqes     = (struct io_uring_cqe*)((uint8_t*)u->cq_ptr + u->params.cq_off.cqes);
    return 0;
}

static void uring_destroy(UringCtx* u) {
    if (u->sqes && u->sqes != MAP_FAILED) munmap(u->sqes, u->sqes_sz);
    if (u->cq_ptr && u->cq_ptr != MAP_FAILED && u->cq_ptr != u->sq_ptr) munmap(u->cq_ptr, u->cq_sz);
    if (u->sq_ptr && u->sq_ptr != MAP_FAILED) munmap(u->sq_ptr, u->sq_sz);
    if (u->fd >= 0) close(u->fd);
}

static int engram_uring_submit_reap(UringCtx* u, size_t n_sqes, const int* min_res);

static double bench_batch(UringCtx* u, int file_fd, uint8_t* slab, uint64_t total_pages, int batch, int iters) {
    if (batch <= 0 || batch > 64) return -1.0;
    int min_res[64];
    for (int b = 0; b < batch; ++b) min_res[b] = 4096;
    uint64_t rng = 0x9e3779b97f4a7c15ULL ^ (uint64_t)batch;
    const int WARMUP = 32;
    double t0 = 0.0;
    for (int it = 0; it < WARMUP + iters; ++it) {
        if (it == WARMUP) t0 = now_us();
        uint32_t tail = *u->sq_tail;
        uint32_t mask = *u->sq_mask;
        uint64_t bgen = ++u->batch_gen;
        for (int b = 0; b < batch; ++b) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            uint64_t pg = (rng * 0x2545F4914F6CDD1DULL) % total_pages;
            uint32_t idx = tail & mask;
            struct io_uring_sqe* sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_READ;
            sqe->fd = file_fd;
            sqe->off = pg * 4096ULL;
            sqe->addr = (uint64_t)(uintptr_t)(slab + (size_t)b * 4096ULL);
            sqe->len = 4096;
            sqe->user_data = (bgen << 16) | (uint64_t)b;
            u->sq_array[idx] = idx;
            tail++;
        }
        __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);
        int rc = engram_uring_submit_reap(u, (size_t)batch, min_res);
        if (rc == -3) return -1.0;
        if (rc != 0) return -2.0;
    }
    return (now_us() - t0) / (double)iters;
}

int wenfeng_bench_engram_uring(const char* path, WenfengEngramBenchResult* out) {
    memset(out, 0, sizeof(*out));
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 4096) { close(fd); return -2; }
    uint64_t total_pages = (uint64_t)st.st_size / 4096ULL;
    out->total_pages = total_pages;

    void* slab_raw = NULL;
    if (posix_memalign(&slab_raw, 4096, 64 * 4096) != 0) { close(fd); return -3; }
    uint8_t* slab = (uint8_t*)slab_raw;

    UringCtx u;
    if (uring_init(&u, 128) != 0) { free(slab_raw); close(fd); return -4; }

    out->batch4_us  = bench_batch(&u, fd, slab, total_pages, 4, 250);
    out->batch8_us  = bench_batch(&u, fd, slab, total_pages, 8, 250);
    out->batch32_us = bench_batch(&u, fd, slab, total_pages, 32, 250);
    if (out->batch32_us > 0.0) {
        out->batch32_kiops = (32.0 / (out->batch32_us * 1e-6)) / 1000.0;
        out->batch32_mbps  = (32.0 * 4096.0 / (1024.0 * 1024.0)) / (out->batch32_us * 1e-6);
    }

    uring_destroy(&u);
    free(slab_raw);
    close(fd);
    out->ok = (out->batch4_us > 0.0 && out->batch8_us > 0.0 && out->batch32_us > 0.0) ? 1 : 0;
    return out->ok ? 0 : -5;
}

/* ============================================================================
 * Persistent 8-Queue Multi-Thread O_DIRECT io_uring Engram Reader (L1 & L14)
 * - Up to 8 independent io_uring rings (QD=128 x 8 = 1024) unlocking full NVMe blk-mq IOPS
 * - Async-boot 100% RAM-resident UE8M0 scale tables (2.86 GiB x 2 = 5.72 GiB -> 0 scale NVMe IOPS!)
 * - 3-pass 10-bit LSD radix LBA sort + gid dedup + 8 KiB physical-page coalescing
 * - Persistent zero-page-fault scratch buffers + 256-stripe race-free row cache
 * ============================================================================ */
#define ENGRAM_NQ 8
#define ENGRAM_Q_QD 128
#define ENGRAM_QD (ENGRAM_NQ * ENGRAM_Q_QD)
#define ENGRAM_ROWS_PER_TOK 24
#define ENGRAM_ROW_CACHE_BITS_HI 24
#define ENGRAM_ROW_CACHE_BITS_LO 21
#define ENGRAM_ROW_CACHE_BITS_FS 21
#define ENGRAM_CACHE_LOCK_STRIPES 256

static uint64_t engram_host_mem_avail_mib(void) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0ULL;
    char line[256];
    uint64_t avail_kb = 0ULL;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long v = 0ULL;
            if (sscanf(line + 13, "%llu", &v) == 1) avail_kb = (uint64_t)v;
            break;
        }
    }
    fclose(f);
    return avail_kb / 1024ULL;
}

static inline size_t engram_row_hash(uint64_t local_row, uint64_t mask) {
    return (size_t)(((local_row * 2654435761ULL) >> 8) & mask);
}

static inline void engram_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

typedef struct {
    uint64_t page;
    uint32_t slot;
    uint32_t dst_row; /* m * 24 + head_idx */
} EngramReq;

typedef struct {
    UringCtx u;
    uint8_t* slab;        /* ENGRAM_Q_QD * 8192 (4 KiB aligned, IORING_REGISTER_BUFFERS) */
    int fixed_buf_ok;
} EngramIoQueue;

typedef struct WenfengEngramReader WenfengEngramReader;

typedef struct {
    WenfengEngramReader* r;
    int qid;
    int pin_cpu;
} EngramWorkerArg;

typedef struct {
    WenfengEngramReader* r;
    char* s_path[2];
} EngramScaleLoaderArg;

struct WenfengEngramReader {
    int mode;             /* 1 = HF safetensors Head (direct O_DIRECT io_uring), 2 = HF zero-disk Worker */
    int fd_l1;
    int hf_w_fd[2];       /* mode==1: raw *.safetensors FDs for L1/L14 engram.embed.weight */
    int hf_s_fd[2];       /* mode==1: raw *.safetensors FDs for L1/L14 engram.embed.scale */
    uint64_t hf_w_off[2]; /* byte offset of weight tensor inside safetensors file */
    uint64_t hf_s_off[2]; /* byte offset of scale tensor inside safetensors file */
    uint32_t hf_s_elem[2];/* bytes per scale element: 1 (U8/F8_E8M0), 2 (BF16), or 4 (F32) */
    uint64_t hf_s_rows[2];/* total rows in scale tensor */
    int rank;
    /* 4-queue io_uring engine: q=0 runs on caller thread, q=1..3 run on persistent pinned workers */
    EngramIoQueue queues[ENGRAM_NQ];
    int n_queues;
    pthread_t pool_thr[ENGRAM_NQ];
    int pool_started[ENGRAM_NQ];
    EngramWorkerArg pool_args[ENGRAM_NQ];
    pthread_mutex_t pool_mu;
    pthread_cond_t pool_cv;
    volatile uint64_t pool_epoch;
    volatile int pool_stop;
    volatile int pool_sleepers;
    volatile uint64_t w_done_epoch[ENGRAM_NQ];
    int w_rc[ENGRAM_NQ];
    /* Current parallel weight-fetch job descriptor */
    int job_li;
    int job_use_full_scale;
    int job_n_active;
    const EngramReq* job_sorted;
    uint8_t* job_out_rows;
    size_t job_u_beg[ENGRAM_NQ];
    size_t job_u_end[ENGRAM_NQ];
    /* NVMe APST PS0 keepalive */
    uint8_t* ka_buf;      /* 4 KiB aligned buffer for 15ms NVMe APST PS0 keepalive */
    pthread_t ka_thr;
    int ka_started;
    volatile int ka_stop;
    volatile uint64_t last_io_ms;
    /* Reusable zero-page-fault scratch buffers */
    EngramReq* reqs;
    EngramReq* reqs_tmp;  /* scratch for 3-pass 10-bit LSD radix sort */
    size_t reqs_cap;
    size_t reqs_tmp_cap;
    uint64_t* uniq_pages;
    uint32_t* uniq_beg;
    uint32_t* uniq_end;
    size_t uniq_cap;
    uint64_t* miss_idx;
    size_t miss_cap;
    uint8_t* tmp_rows;
    size_t tmp_rows_cap;
    /* Direct-mapped 264B row cache + 256-stripe atomic spinlock */
    uint64_t  cache_mask;
    uint32_t* cache_tags[2]; /* 0=L1, 1=L14; 0xFFFFFFFFu = empty */
    uint8_t*  cache_data[2]; /* cache_slots * 264 */
    volatile uint8_t cache_locks[ENGRAM_CACHE_LOCK_STRIPES];
    /* Full RAM-resident bit-exact 3-bit differential UE8M0 scale table:
     * 1 uint32_t per 8-scale row (base_min:8 | 8x3-bit deltas:24) = 1.43 GiB x 2 = 2.86 GiB (2x smaller!)
     * Automatically falls back to 64 MiB scale-page cache if any row has span > 7 -> 100% bit-exact! */
    uint32_t* full_scale[2];
    uint64_t full_scale_rows[2];
    int full_scale_enabled;
    volatile int full_scale_ready;
    int full_scale_ok;
    pthread_t scale_thr;
    int scale_thr_started;
    int scale_thr_joined;
    pthread_mutex_t scale_mu;
    /* Fallback: Direct-mapped 4 KiB Scale-Page Cache (8192 pages/layer = 32 MiB/layer) */
    uint64_t* sc_pg_tags[2]; /* 0xFFFFFFFFFFFFFFFFULL = empty */
    uint8_t*  sc_pg_data[2]; /* 8192 * 4096 bytes */
    float fp8_lut[256];
    float ue8_lut[256];
};

#define ENGRAM_SC_PG_SLOTS 8192ULL
#define ENGRAM_SC_PG_MASK  (ENGRAM_SC_PG_SLOTS - 1ULL)

static inline size_t engram_sc_pg_hash(uint64_t pg_off) {
    uint64_t p = pg_off >> 12;
    return (size_t)(((p * 11400714819323198485ULL) >> 51) & ENGRAM_SC_PG_MASK);
}

static uint8_t engram_f32_to_ue8m0(float v) {
    if (v < 0.0f) v = -v;
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0u || exp == 255u) return 127u;
    return (uint8_t)exp;
}

static void engram_decode_scale_bytes(const uint8_t* src, uint32_t elem_bytes, uint8_t dst8[8]) {
    if (elem_bytes == 1u) {
        memcpy(dst8, src, 8);
    } else if (elem_bytes == 2u) {
        for (int i = 0; i < 8; ++i) {
            uint16_t b;
            memcpy(&b, src + i * 2, 2);
            uint32_t u = (uint32_t)b << 16;
            float fv;
            memcpy(&fv, &u, 4);
            dst8[i] = engram_f32_to_ue8m0(fv);
        }
    } else {
        for (int i = 0; i < 8; ++i) {
            float fv;
            memcpy(&fv, src + i * 4, 4);
            dst8[i] = engram_f32_to_ue8m0(fv);
        }
    }
}

static void engram_init_row_cache(WenfengEngramReader* r, int default_bits) {
    int req_bits = default_bits;
    const char* eb = getenv("WENFENG_ENGRAM_BITS");
    if (eb && eb[0]) {
        int v = atoi(eb);
        if (v >= 16 && v <= 25) req_bits = v;
    }
    int try_bits[2] = { req_bits, (req_bits > 22) ? (req_bits - 1) : ((req_bits > 16) ? (req_bits - 1) : 16) };
    for (int bi = 0; bi < 2; ++bi) {
        const uint64_t slots = 1ULL << try_bits[bi];
        const size_t data_bytes = (size_t)(slots * 264ULL);
        int ok = 1;
        for (int li = 0; li < 2; ++li) {
            void* dptr = NULL;
            uint32_t* tptr = (uint32_t*)malloc((size_t)(slots * sizeof(uint32_t)));
            if (tptr && posix_memalign(&dptr, 4096, data_bytes) == 0) {
                madvise(dptr, data_bytes, MADV_NOHUGEPAGE);
                memset(tptr, 0xFF, (size_t)(slots * sizeof(uint32_t)));
                /* Leave dptr untouched so Linux demand-faults pages lazily only on cache misses
                 * (tags are all 0xFFFFFFFF = empty, so dptr is never read before being written;
                 * saves >1–4 GiB of physical UMA RAM immediately after boot!). */
                r->cache_tags[li] = tptr;
                r->cache_data[li] = (uint8_t*)dptr;
            } else {
                free(tptr);
                ok = 0;
                break;
            }
        }
        if (ok) {
            r->cache_mask = slots - 1ULL;
            break;
        }
        for (int li = 0; li < 2; ++li) {
            free(r->cache_tags[li]); r->cache_tags[li] = NULL;
            free(r->cache_data[li]); r->cache_data[li] = NULL;
        }
    }
}

static void* engram_apst_keepalive_main(void* arg) {
    WenfengEngramReader* r = (WenfengEngramReader*)arg;
    while (!__atomic_load_n(&r->ka_stop, __ATOMIC_ACQUIRE)) {
        usleep(15000); /* 15 ms << 100 ms Samsung NVMe APST ITPT cliff! */
        if (__atomic_load_n(&r->ka_stop, __ATOMIC_ACQUIRE)) break;
        uint64_t now = now_ms_u64();
        uint64_t last = __atomic_load_n(&r->last_io_ms, __ATOMIC_RELAXED);
        if (now >= last && (now - last) >= 15ULL && r->ka_buf && r->fd_l1 >= 0) {
            ssize_t n = pread(r->fd_l1, r->ka_buf, 4096, 0);
            (void)n;
            __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
        }
    }
    return NULL;
}

static void init_luts(WenfengEngramReader* r) {
    for (int code = 0; code < 256; ++code) {
        int sign = code >> 7;
        int exp  = (code >> 3) & 0x0F;
        int mant = code & 0x07;
        float val = 0.0f;
        if (!(exp == 15 && mant == 7)) {
            if (exp == 0) {
                val = (float)mant * (1.0f / 512.0f);
            } else {
                uint32_t pbits = (uint32_t)(exp + 120) << 23;
                float p2;
                memcpy(&p2, &pbits, 4);
                val = (1.0f + (float)mant * 0.125f) * p2;
            }
            if (sign) val = -val;
        }
        r->fp8_lut[code] = val;

        if (code == 255) {
            r->ue8_lut[code] = 0.0f;
        } else {
            uint32_t u = (uint32_t)code << 23;
            float sc;
            memcpy(&sc, &u, 4);
            r->ue8_lut[code] = sc;
        }
    }
}

void wenfeng_engram_reader_close(void* handle);

/* Forward declarations moved to top of file for bench_batch reuse. */

static inline void engram_cache_insert_locked(
    WenfengEngramReader* r, int li, uint64_t g, const uint8_t* row264
) {
    uint32_t* ctags = r->cache_tags[li];
    if (!ctags) return;
    size_t hslot = engram_row_hash(g, r->cache_mask);
    volatile uint8_t* lk = &r->cache_locks[(hslot >> 12) & (ENGRAM_CACHE_LOCK_STRIPES - 1)];
    while (__atomic_test_and_set(lk, __ATOMIC_ACQUIRE)) {
        engram_cpu_relax();
    }
    memcpy(r->cache_data[li] + hslot * 264ULL, row264, 264);
    ctags[hslot] = (uint32_t)g;
    __atomic_clear(lk, __ATOMIC_RELEASE);
}

/* Executes coalesced 8 KiB O_DIRECT io_uring weight reads for [u_beg, u_end) on queue `qid`.
 * When `use_full_scale == 1`, immediately attaches the 8-byte scale from RAM-resident
 * `full_scale[li]`, populates the row cache, and scatters to all duplicate `orig_idx` rows —
 * 100% single-RTT, 0 scale NVMe IOPS, and fully parallel across all 4 NVMe blk-mq queues! */
static int engram_run_weight_slice(WenfengEngramReader* r, int qid) {
    const size_t u_beg = r->job_u_beg[qid];
    const size_t u_end = r->job_u_end[qid];
    if (u_beg >= u_end) return 0;

    const int li = r->job_li;
    const int use_fs = r->job_use_full_scale;
    const int w_fd = r->hf_w_fd[li];
    const uint64_t w_base = r->hf_w_off[li];
    const EngramReq* sorted = r->job_sorted;
    uint8_t* out_rows = r->job_out_rows;
    const uint32_t* fs_ptr = use_fs ? r->full_scale[li] : NULL;
    const uint64_t fs_rows = use_fs ? r->full_scale_rows[li] : 0ULL;
    EngramIoQueue* q = &r->queues[qid];
    UringCtx* u = &q->u;

    size_t w_u_beg[ENGRAM_Q_QD];
    size_t w_u_end[ENGRAM_Q_QD];
    uint64_t w_win_pg[ENGRAM_Q_QD];
    int w_min_res[ENGRAM_Q_QD];

    size_t u_pos = u_beg;
    while (u_pos < u_end) {
        size_t n_sqes = 0;
        uint32_t tail = *u->sq_tail;
        uint32_t mask = *u->sq_mask;
        uint64_t bgen = ++u->batch_gen;
        while (u_pos < u_end && n_sqes < (size_t)ENGRAM_Q_QD) {
            uint64_t g0 = sorted[r->miss_idx[u_pos]].page;
            uint64_t a0 = w_base + g0 * 256ULL;
            uint64_t pg0 = a0 & ~4095ULL;
            uint64_t max_end = a0 + 256ULL;
            size_t b = u_pos;
            u_pos++;
            while (u_pos < u_end) {
                uint64_t gx = sorted[r->miss_idx[u_pos]].page;
                uint64_t ax = w_base + gx * 256ULL;
                if (ax + 256ULL <= pg0 + 8192ULL) {
                    if (ax + 256ULL > max_end) max_end = ax + 256ULL;
                    u_pos++;
                } else {
                    break;
                }
            }
            uint32_t len = (max_end - pg0 <= 4096ULL) ? 4096u : 8192u;
            w_u_beg[n_sqes] = b;
            w_u_end[n_sqes] = u_pos;
            w_win_pg[n_sqes] = pg0;
            w_min_res[n_sqes] = (int)(max_end - pg0);

            uint32_t idx = tail & mask;
            struct io_uring_sqe* sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = q->fixed_buf_ok ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd = w_fd;
            sqe->off = pg0;
            sqe->addr = (uint64_t)(uintptr_t)(q->slab + n_sqes * 8192ULL);
            sqe->len = len;
            sqe->buf_index = 0;
            sqe->user_data = (bgen << 16) | (uint64_t)n_sqes;
            u->sq_array[idx] = idx;
            tail++;
            n_sqes++;
        }
        __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);
        int rc = engram_uring_submit_reap(u, n_sqes, w_min_res);
        if (rc != 0) return rc;

        for (size_t s = 0; s < n_sqes; ++s) {
            const uint8_t* win = q->slab + s * 8192ULL;
            uint64_t pg0 = w_win_pg[s];
            for (size_t ui = w_u_beg[s]; ui < w_u_end[s]; ++ui) {
                size_t beg = (size_t)r->miss_idx[ui];
                uint64_t g = sorted[beg].page;
                size_t in_off = (size_t)((w_base + g * 256ULL) - pg0);
                uint8_t* dst0 = out_rows + (size_t)sorted[beg].dst_row * 264ULL;
                memcpy(dst0, win + in_off, 256);
                if (fs_ptr) {
                    if (g < fs_rows) {
                        uint32_t pk = fs_ptr[g];
                        uint8_t base = (uint8_t)(pk & 0xFFu);
                        for (int si = 0; si < 8; ++si) {
                            dst0[256 + si] = (uint8_t)(base + ((pk >> (8 + si * 3)) & 7u));
                        }
                    } else {
                        memset(dst0 + 256, 0x7F, 8);
                    }
                    engram_cache_insert_locked(r, li, g, dst0);
                    size_t end = (size_t)r->uniq_end[ui];
                    for (size_t j = beg + 1; j < end; ++j) {
                        memcpy(out_rows + (size_t)sorted[j].dst_row * 264ULL, dst0, 264);
                    }
                }
            }
        }
    }
    return 0;
}

static void* engram_pool_worker_main(void* arg) {
    EngramWorkerArg* wa = (EngramWorkerArg*)arg;
    WenfengEngramReader* r = wa->r;
    const int qid = wa->qid;
    if (wa->pin_cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(wa->pin_cpu, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
    uint64_t local_ep = 0;
    for (;;) {
        uint64_t ep = __atomic_load_n(&r->pool_epoch, __ATOMIC_ACQUIRE);
        if (ep == local_ep) {
            /* Brief ~25 us active spin for sub-microsecond decode wakeup, then 0% CPU condvar sleep */
            for (int sp = 0; sp < 4000; ++sp) {
                engram_cpu_relax();
                ep = __atomic_load_n(&r->pool_epoch, __ATOMIC_ACQUIRE);
                if (ep != local_ep || __atomic_load_n(&r->pool_stop, __ATOMIC_ACQUIRE)) break;
            }
        }
        if (__atomic_load_n(&r->pool_stop, __ATOMIC_ACQUIRE)) break;
        if (ep == local_ep) {
            pthread_mutex_lock(&r->pool_mu);
            /* C11 Dekker SEQ_CST pair prevents lost-wakeup deadlock with main thread. */
            __atomic_fetch_add(&r->pool_sleepers, 1, __ATOMIC_SEQ_CST);
            while ((ep = __atomic_load_n(&r->pool_epoch, __ATOMIC_SEQ_CST)) == local_ep &&
                   !__atomic_load_n(&r->pool_stop, __ATOMIC_ACQUIRE)) {
                pthread_cond_wait(&r->pool_cv, &r->pool_mu);
            }
            __atomic_fetch_sub(&r->pool_sleepers, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&r->pool_mu);
            if (__atomic_load_n(&r->pool_stop, __ATOMIC_ACQUIRE)) break;
        }
        local_ep = ep;
        int rc = 0;
        if (qid < r->job_n_active) {
            rc = engram_run_weight_slice(r, qid);
        }
        r->w_rc[qid] = rc;
        __atomic_store_n(&r->w_done_epoch[qid], ep, __ATOMIC_RELEASE);
    }
    return NULL;
}

/* Async background loader for 100% RAM-resident UE8M0 scale tables (L1 + L14 = 5.72 GiB).
 * Overlaps completely with L0..L39 GPU boot (+0.0 s cold boot latency!) and evicts OS page cache. */
static void* engram_scale_loader_main(void* arg) {
    EngramScaleLoaderArg* la = (EngramScaleLoaderArg*)arg;
    WenfengEngramReader* r = la->r;
    double t0 = now_us();
    int all_ok = 1;
    const size_t CHUNK_ROWS = 1ULL << 20; /* 1M rows = 8 MiB (UE8M0) per pread */
    uint8_t* raw_buf = NULL;

    for (int li = 0; li < 2; ++li) {
        uint64_t nrows = r->full_scale_rows[li];
        uint32_t* dst = r->full_scale[li];
        uint32_t s_elem = r->hf_s_elem[li];
        if (!dst || nrows == 0 || !la->s_path[li]) {
            all_ok = 0;
            break;
        }
        int fd = open(la->s_path[li], O_RDONLY);
        if (fd < 0) {
            all_ok = 0;
            break;
        }
        uint64_t s_row_bytes = (uint64_t)s_elem * 8ULL;
        uint64_t total_src_bytes = nrows * s_row_bytes;
        (void)posix_fadvise(fd, (off_t)r->hf_s_off[li], (off_t)total_src_bytes, POSIX_FADV_SEQUENTIAL);

        size_t chunk_src_b = CHUNK_ROWS * (size_t)s_row_bytes;
        uint8_t* tmp_buf = (uint8_t*)realloc(raw_buf, chunk_src_b);
        if (!tmp_buf) {
            close(fd);
            all_ok = 0;
            break;
        }
        raw_buf = tmp_buf;
        uint64_t row_off = 0;
        while (row_off < nrows) {
            uint64_t take = (nrows - row_off > CHUNK_ROWS) ? CHUNK_ROWS : (nrows - row_off);
            size_t need_b = (size_t)(take * s_row_bytes);
            size_t got_b = 0;
            while (got_b < need_b) {
                ssize_t n = pread(fd, raw_buf + got_b, need_b - got_b,
                                  (off_t)(r->hf_s_off[li] + row_off * s_row_bytes + got_b));
                if (n <= 0) {
                    if (n < 0 && errno == EINTR) continue;
                    all_ok = 0;
                    break;
                }
                got_b += (size_t)n;
            }
            if (!all_ok) break;
            for (uint64_t i = 0; i < take; ++i) {
                uint8_t s8[8];
                if (s_elem == 1u) {
                    memcpy(s8, raw_buf + i * 8ULL, 8);
                } else {
                    engram_decode_scale_bytes(raw_buf + i * s_row_bytes, s_elem, s8);
                }
                uint8_t mn = s8[0], mx = s8[0];
                for (int k = 1; k < 8; ++k) {
                    if (s8[k] < mn) mn = s8[k];
                    if (s8[k] > mx) mx = s8[k];
                }
                if ((uint32_t)(mx - mn) > 7u) {
                    /* Fail-closed: if any row exceeds 3-bit differential span, disable packed full_scale */
                    all_ok = 0;
                    break;
                }
                uint32_t pk = (uint32_t)mn;
                for (int k = 0; k < 8; ++k) {
                    pk |= ((uint32_t)(s8[k] - mn) & 7u) << (8 + k * 3);
                }
                dst[row_off + i] = pk;
            }
            if (!all_ok) break;
            row_off += take;
        }
        (void)posix_fadvise(fd, (off_t)r->hf_s_off[li], (off_t)total_src_bytes, POSIX_FADV_DONTNEED);
        close(fd);
        if (!all_ok) break;
    }
    free(raw_buf);
    free(la->s_path[0]);
    free(la->s_path[1]);
    free(la);

    r->full_scale_ok = all_ok;
    __atomic_store_n(&r->full_scale_ready, 1, __ATOMIC_RELEASE);
    if (all_ok) {
        double dt_s = (now_us() - t0) * 1e-6;
        double gib = (double)((r->full_scale_rows[0] + r->full_scale_rows[1]) * 4ULL) / 1073741824.0;
        fprintf(stderr,
                "[WenFeng Engram] Full RAM-resident 3-bit packed UE8M0 scales READY (%.2f GiB in %.2fs -> 0 scale NVMe IOPS!)\n",
                gib, dt_s);
    }
    return NULL;
}

static inline void engram_wait_scale_ready(WenfengEngramReader* r) {
    if (!r->scale_thr_started) return;
    if (__atomic_load_n(&r->full_scale_ready, __ATOMIC_ACQUIRE) && r->scale_thr_joined) return;
    pthread_mutex_lock(&r->scale_mu);
    if (r->scale_thr_started && !r->scale_thr_joined) {
        pthread_join(r->scale_thr, NULL);
        r->scale_thr_joined = 1;
    }
    pthread_mutex_unlock(&r->scale_mu);
}

/* Direct Hugging Face Safetensors 8-Queue O_DIRECT + io_uring Reader (Rank 0 Head, 0 weight conversion!) */
void* wenfeng_engram_reader_open_hf_head(
    const char* w_path_l1, uint64_t w_off_l1, const char* s_path_l1, uint64_t s_off_l1, uint32_t s_elem_l1, uint64_t s_rows_l1,
    const char* w_path_l14, uint64_t w_off_l14, const char* s_path_l14, uint64_t s_off_l14, uint32_t s_elem_l14, uint64_t s_rows_l14
) {
    WenfengEngramReader* r = (WenfengEngramReader*)calloc(1, sizeof(WenfengEngramReader));
    if (!r) return NULL;
    r->mode = 1;
    r->fd_l1 = -1;
    r->hf_w_fd[0] = r->hf_w_fd[1] = -1;
    r->hf_s_fd[0] = r->hf_s_fd[1] = -1;
    for (int q = 0; q < ENGRAM_NQ; ++q) r->queues[q].u.fd = -1;
    r->rank = 0;
    pthread_mutex_init(&r->pool_mu, NULL);
    pthread_cond_init(&r->pool_cv, NULL);
    pthread_mutex_init(&r->scale_mu, NULL);
    init_luts(r);

    const char* wpaths[2] = { w_path_l1, w_path_l14 };
    const char* spaths[2] = { s_path_l1, s_path_l14 };
    r->hf_w_off[0] = w_off_l1;   r->hf_w_off[1] = w_off_l14;
    r->hf_s_off[0] = s_off_l1;   r->hf_s_off[1] = s_off_l14;
    r->hf_s_elem[0] = (s_elem_l1 == 2u || s_elem_l1 == 4u) ? s_elem_l1 : 1u;
    r->hf_s_elem[1] = (s_elem_l14 == 2u || s_elem_l14 == 4u) ? s_elem_l14 : 1u;
    r->hf_s_rows[0] = s_rows_l1; r->hf_s_rows[1] = s_rows_l14;

    /* Fail-closed O_DIRECT enforcement: prevent silent degradation to buffered page-cache I/O
     * (e.g., on NFS/CIFS/overlayfs) which floods GB10 unified memory until OOM/429 storms.
     * Synthetic/local test harnesses may opt into buffered fallback via WENFENG_ENGRAM_ALLOW_BUFFERED=1. */
    const char* allow_buf_env = getenv("WENFENG_ENGRAM_ALLOW_BUFFERED");
    const int allow_buffered = (allow_buf_env && allow_buf_env[0] == '1') ? 1 : 0;
    for (int li = 0; li < 2; ++li) {
        if (!wpaths[li] || !spaths[li]) { wenfeng_engram_reader_close(r); return NULL; }
        r->hf_w_fd[li] = open(wpaths[li], O_RDONLY | O_DIRECT);
        if (r->hf_w_fd[li] < 0) {
            if (!allow_buffered) {
                fprintf(stderr,
                        "[WenFeng Engram] ERROR: O_DIRECT open failed for '%s' (errno=%d: %s). "
                        "Ensure model weights reside on local NVMe (not NFS/CIFS/overlayfs), or set WENFENG_ENGRAM_ALLOW_BUFFERED=1 for testing.\n",
                        wpaths[li], errno, strerror(errno));
                wenfeng_engram_reader_close(r);
                return NULL;
            }
            fprintf(stderr, "[WenFeng Engram] WARN: O_DIRECT failed for '%s' (errno=%d); using buffered fallback as requested\n",
                    wpaths[li], errno);
            r->hf_w_fd[li] = open(wpaths[li], O_RDONLY);
        }
        r->hf_s_fd[li] = open(spaths[li], O_RDONLY | O_DIRECT);
        if (r->hf_s_fd[li] < 0) {
            if (!allow_buffered) {
                fprintf(stderr,
                        "[WenFeng Engram] ERROR: O_DIRECT open failed for '%s' (errno=%d: %s).\n",
                        spaths[li], errno, strerror(errno));
                wenfeng_engram_reader_close(r);
                return NULL;
            }
            fprintf(stderr, "[WenFeng Engram] WARN: O_DIRECT failed for '%s' (errno=%d); using buffered fallback as requested\n",
                    spaths[li], errno);
            r->hf_s_fd[li] = open(spaths[li], O_RDONLY);
        }
        if (r->hf_w_fd[li] < 0 || r->hf_s_fd[li] < 0) {
            wenfeng_engram_reader_close(r);
            return NULL;
        }
    }
    /* Keepalive uses hf_w_fd[0] */
    r->fd_l1 = r->hf_w_fd[0];

    /* Initialize up to ENGRAM_NQ=8 independent io_uring queues (QD=128 each = 1024 aggregate) */
    int want_nq = ENGRAM_NQ;
    const char* nq_env = getenv("WENFENG_ENGRAM_QUEUES");
    if (nq_env && nq_env[0]) {
        int v = atoi(nq_env);
        if (v >= 1 && v <= ENGRAM_NQ) want_nq = v;
    }
    for (int q = 0; q < want_nq; ++q) {
        void* slab_raw = NULL;
        if (posix_memalign(&slab_raw, 4096, (size_t)ENGRAM_Q_QD * 8192ULL) != 0) {
            if (q == 0) { r->fd_l1 = -1; wenfeng_engram_reader_close(r); return NULL; }
            break;
        }
        r->queues[q].slab = (uint8_t*)slab_raw;
        if (uring_init(&r->queues[q].u, ENGRAM_Q_QD * 2) != 0) {
            free(r->queues[q].slab);
            r->queues[q].slab = NULL;
            if (q == 0) { r->fd_l1 = -1; wenfeng_engram_reader_close(r); return NULL; }
            break;
        }
        struct iovec iov;
        iov.iov_base = r->queues[q].slab;
        iov.iov_len  = (size_t)ENGRAM_Q_QD * 8192ULL;
        if (sys_io_uring_register(r->queues[q].u.fd, IORING_REGISTER_BUFFERS, &iov, 1) == 0) {
            r->queues[q].fixed_buf_ok = 1;
        }
        r->n_queues = q + 1;
    }

    /* Spawn persistent pinned io_uring helper threads for queues 1..n_queues-1 (A725 cores 12..18) */
    const int worker_cpus[ENGRAM_NQ] = { -1, 12, 13, 14, 15, 16, 17, 18 };
    for (int q = 1; q < r->n_queues; ++q) {
        r->pool_args[q].r = r;
        r->pool_args[q].qid = q;
        r->pool_args[q].pin_cpu = worker_cpus[q];
        if (pthread_create(&r->pool_thr[q], NULL, engram_pool_worker_main, &r->pool_args[q]) == 0) {
            r->pool_started[q] = 1;
        } else {
            r->n_queues = q;
            break;
        }
    }

    {
        void* ka_raw = NULL;
        if (posix_memalign(&ka_raw, 4096, 4096) == 0) {
            r->ka_buf = (uint8_t*)ka_raw;
            memset(r->ka_buf, 0, 4096);
            r->last_io_ms = now_ms_u64();
            r->ka_stop = 0;
            if (pthread_create(&r->ka_thr, NULL, engram_apst_keepalive_main, r) == 0) {
                r->ka_started = 1;
            }
        }
    }

    /* Async-boot 100% RAM-resident 3-bit differential UE8M0 scale tables (2.86 GiB total — 2x smaller
     * than raw 5.72 GiB! Default ON when host has >= 14 GiB pre-boot MemAvailable so 0 scale NVMe IOPS;
     * operators may force ON with WENFENG_ENGRAM_FULL_SCALE=1 or OFF with =0). */
    const char* fs_env = getenv("WENFENG_ENGRAM_FULL_SCALE");
    int force_fs_on = (fs_env && fs_env[0] == '1');
    int force_fs_off = (fs_env && fs_env[0] == '0');
    uint64_t pre_avail_mib = engram_host_mem_avail_mib();
    int want_fs = !force_fs_off && (s_rows_l1 > 0ULL && s_rows_l14 > 0ULL);
    if (want_fs && !force_fs_on && pre_avail_mib > 0ULL && pre_avail_mib < 14000ULL) {
        fprintf(stderr,
                "[WenFeng Engram] Host MemAvailable=%llu MiB < 14000 MiB -> auto-disabling 2.86 GiB 3-bit full_scale "
                "(using 64 MiB 4KiB Scale-Page Cache; set WENFENG_ENGRAM_FULL_SCALE=1 to force)\n",
                (unsigned long long)pre_avail_mib);
        want_fs = 0;
    }
    if (want_fs) {
        int alloc_ok = 1;
        for (int li = 0; li < 2; ++li) {
            size_t nbytes = (size_t)(r->hf_s_rows[li] * 4ULL);
            size_t alloc_b = (nbytes + 4095ULL) & ~4095ULL;
            void* p = NULL;
            if (posix_memalign(&p, 4096, alloc_b) == 0) {
                /* 3-bit packed full_scale (2.86 GiB total) is eagerly loaded at boot; enable THP
                 * (MADV_HUGEPAGE) to cut dTLB pressure 512x! */
                madvise(p, alloc_b, MADV_HUGEPAGE);
                r->full_scale[li] = (uint32_t*)p;
                r->full_scale_rows[li] = r->hf_s_rows[li];
            } else {
                alloc_ok = 0;
                break;
            }
        }
        if (alloc_ok) {
            EngramScaleLoaderArg* la = (EngramScaleLoaderArg*)calloc(1, sizeof(EngramScaleLoaderArg));
            if (la) {
                la->r = r;
                la->s_path[0] = strdup(spaths[0]);
                la->s_path[1] = strdup(spaths[1]);
                if (la->s_path[0] && la->s_path[1] &&
                    pthread_create(&r->scale_thr, NULL, engram_scale_loader_main, la) == 0) {
                    r->full_scale_enabled = 1;
                    r->scale_thr_started = 1;
                } else {
                    free(la->s_path[0]);
                    free(la->s_path[1]);
                    free(la);
                    alloc_ok = 0;
                }
            } else {
                alloc_ok = 0;
            }
        }
        if (!alloc_ok) {
            for (int li = 0; li < 2; ++li) {
                free(r->full_scale[li]);
                r->full_scale[li] = NULL;
                r->full_scale_rows[li] = 0;
            }
        }
    }

    engram_init_row_cache(r, r->full_scale_enabled ? ENGRAM_ROW_CACHE_BITS_FS : ENGRAM_ROW_CACHE_BITS_LO);

    /* Fallback 32 MiB/layer 4 KiB Scale-Page Cache (only allocated when full_scale is disabled) */
    if (!r->full_scale_enabled) {
        for (int li = 0; li < 2; ++li) {
            void* sp_raw = NULL;
            uint64_t* st_ptr = (uint64_t*)malloc((size_t)(ENGRAM_SC_PG_SLOTS * sizeof(uint64_t)));
            if (st_ptr && posix_memalign(&sp_raw, 4096, (size_t)(ENGRAM_SC_PG_SLOTS * 4096ULL)) == 0) {
                memset(st_ptr, 0xFF, (size_t)(ENGRAM_SC_PG_SLOTS * sizeof(uint64_t)));
                r->sc_pg_tags[li] = st_ptr;
                r->sc_pg_data[li] = (uint8_t*)sp_raw;
            } else {
                free(st_ptr);
            }
        }
    }
    fprintf(stderr,
            "[WenFeng Engram] Multi-Queue io_uring READY (queues=%d, QD=%d, full_scale=%s, row_cache_slots=%llu)\n",
            r->n_queues, r->n_queues * ENGRAM_Q_QD,
            r->full_scale_enabled ? "ON(async)" : "OFF(32MiB-pg)",
            (unsigned long long)(r->cache_tags[0] ? (r->cache_mask + 1ULL) : 0ULL));
    return r;
}

/* Zero-Disk Worker Proxy (Ranks 1..3 in Direct HF Safetensors mode: 0 B disk, 0 B Engram cache RAM!) */
void* wenfeng_engram_reader_open_hf_worker(int rank) {
    WenfengEngramReader* r = (WenfengEngramReader*)calloc(1, sizeof(WenfengEngramReader));
    if (!r) return NULL;
    r->mode = 2;
    r->fd_l1 = -1;
    r->hf_w_fd[0] = r->hf_w_fd[1] = -1;
    r->hf_s_fd[0] = r->hf_s_fd[1] = -1;
    for (int q = 0; q < ENGRAM_NQ; ++q) r->queues[q].u.fd = -1;
    r->rank = rank;
    return r;
}

void wenfeng_engram_reader_close(void* handle) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r) return;
    if (r->mode == 1) {
        if (r->scale_thr_started && !r->scale_thr_joined) {
            pthread_join(r->scale_thr, NULL);
            r->scale_thr_joined = 1;
        }
        __atomic_store_n(&r->pool_stop, 1, __ATOMIC_RELEASE);
        pthread_mutex_lock(&r->pool_mu);
        pthread_cond_broadcast(&r->pool_cv);
        pthread_mutex_unlock(&r->pool_mu);
        for (int q = 1; q < ENGRAM_NQ; ++q) {
            if (r->pool_started[q]) {
                pthread_join(r->pool_thr[q], NULL);
                r->pool_started[q] = 0;
            }
        }
        if (r->ka_started) {
            __atomic_store_n(&r->ka_stop, 1, __ATOMIC_RELEASE);
            pthread_join(r->ka_thr, NULL);
        }
        for (int q = 0; q < ENGRAM_NQ; ++q) {
            if (r->queues[q].u.fd >= 0) uring_destroy(&r->queues[q].u);
            if (r->queues[q].slab) free(r->queues[q].slab);
        }
        pthread_mutex_destroy(&r->pool_mu);
        pthread_cond_destroy(&r->pool_cv);
        pthread_mutex_destroy(&r->scale_mu);
    }
    if (r->ka_buf) free(r->ka_buf);
    if (r->reqs) free(r->reqs);
    if (r->reqs_tmp) free(r->reqs_tmp);
    if (r->uniq_pages) free(r->uniq_pages);
    if (r->uniq_beg) free(r->uniq_beg);
    if (r->uniq_end) free(r->uniq_end);
    if (r->miss_idx) free(r->miss_idx);
    if (r->tmp_rows) free(r->tmp_rows);
    for (int li = 0; li < 2; ++li) {
        if (r->cache_tags[li]) free(r->cache_tags[li]);
        if (r->cache_data[li]) free(r->cache_data[li]);
        if (r->full_scale[li]) free(r->full_scale[li]);
        if (r->sc_pg_tags[li]) free(r->sc_pg_tags[li]);
        if (r->sc_pg_data[li]) free(r->sc_pg_data[li]);
    }
    if (r->mode == 1) {
        for (int li = 0; li < 2; ++li) {
            if (r->hf_w_fd[li] >= 0) close(r->hf_w_fd[li]);
            if (r->hf_s_fd[li] >= 0) close(r->hf_s_fd[li]);
        }
    }
    free(r);
}

/* Helper: issue IORING_OP_ASYNC_CANCEL for all in-flight SQEs on `u` and drain cancelled CQEs for up to
 * 500 ms so stale completions do not corrupt subsequent batches after a timeout. */
static void engram_uring_cancel_and_drain(UringCtx* u, uint32_t* chead_io, size_t remaining_inflight, uint64_t expect_gen) {
    /* Discard any unsubmitted SQEs left behind by a partial-submit timeout so the cancel SQE
     * is placed directly at sq_head and submitted cleanly as the single next SQE. */
    uint32_t shead = __atomic_load_n(u->sq_head, __ATOMIC_ACQUIRE);
    uint32_t stail = shead;
    uint32_t smask = *u->sq_mask;
    uint32_t cmask = *u->cq_mask;
    int sent_cancel = 0;
    {
        struct io_uring_sqe* sqe = &u->sqes[stail & smask];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_ASYNC_CANCEL;
#if defined(IORING_ASYNC_CANCEL_ALL) && defined(IORING_ASYNC_CANCEL_ANY)
        /* Pin the uapi bit values — a renumbered header would silently change cancel
         * semantics (and the fallback below must then be re-derived). */
        _Static_assert(IORING_ASYNC_CANCEL_ALL == (1U << 0) && IORING_ASYNC_CANCEL_ANY == (1U << 2),
                       "unexpected IORING_ASYNC_CANCEL bit values");
        sqe->cancel_flags = IORING_ASYNC_CANCEL_ALL | IORING_ASYNC_CANCEL_ANY;
#elif defined(IORING_ASYNC_CANCEL_ALL)
        /* older headers may lack IORING_ASYNC_CANCEL_ANY. The uapi value is (1U << 2);
         * (1U << 1) is IORING_ASYNC_CANCEL_FD — with the zeroed sqe->fd that would key
         * cancellation on fd 0 and make the cancel a silent no-op. */
        sqe->cancel_flags = IORING_ASYNC_CANCEL_ALL | (1U << 2);
#else
        sqe->cancel_flags = (1U << 0) | (1U << 2);
#endif
        sqe->user_data = UINT64_MAX;
        u->sq_array[stail & smask] = stail & smask;
        __atomic_store_n(u->sq_tail, stail + 1, __ATOMIC_RELEASE);
        if (sys_io_uring_enter(u->fd, 1, 0, 0) > 0) {
            sent_cancel = 1;
        } else {
            /* Roll back sq_tail on failed submit so the next batch never submits a stale cancel SQE! */
            __atomic_store_n(u->sq_tail, __atomic_load_n(u->sq_head, __ATOMIC_ACQUIRE), __ATOMIC_RELEASE);
        }
    }
    const size_t want_drain = remaining_inflight + (size_t)sent_cancel;
    const uint64_t drain_dl = now_ms_u64() + 500ULL;
    uint32_t chead = *chead_io;
    size_t drained = 0;
    while (drained < want_drain) {
        uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
        if (chead != ctail) {
            while (chead != ctail) {
                uint64_t ud = u->cqes[chead & cmask].user_data;
                chead++;
                if (ud == UINT64_MAX || (ud >> 16) == expect_gen) {
                    drained++;
                }
            }
            __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
            continue;
        }
        __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
        uint64_t now = now_ms_u64();
        if (now >= drain_dl) break;
        struct pollfd pfd;
        pfd.fd = u->fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int prc = poll(&pfd, 1, (int)(drain_dl - now));
        if (prc == 0 || (prc < 0 && errno != EINTR)) break;
    }
    *chead_io = chead;
    __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
}

/* Submit `n_sqes` filled into u->sqes[tail0..tail0+n_sqes) and reap ALL kernel-inflight CQEs,
 * verifying each CQE res >= min_res[cqe->user_data].
 * Invariants:
 *  - Per-queue max in-flight payload is ENGRAM_Q_QD (128) * 8 KiB = 1 MiB (8 MiB aggregate << 96 MiB blk-mq cap).
 *  - Tracks exact `kernel_inflight = submitted - done`; NEVER calls poll() when kernel_inflight == 0.
 *  - Enforces a 15s NVMe deadline and cancels+drains remaining CQEs on timeout so the ring stays clean. */
static int engram_uring_submit_reap(UringCtx* u, size_t n_sqes, const int* min_res) {
    if (n_sqes == 0) return 0;
    const uint64_t deadline_ms = now_ms_u64() + 15000ULL;
    const uint64_t expect_gen = u->batch_gen;
    size_t submitted = 0;
    size_t done = 0;
    int err = 0;
    uint32_t chead = *u->cq_head;
    uint32_t cmask = *u->cq_mask;

    while (submitted < n_sqes) {
        unsigned rem_sub = (unsigned)(n_sqes - submitted);
        int enter_rc = sys_io_uring_enter(u->fd, rem_sub, 0, 0);
        if (enter_rc < 0) {
            if (errno == EINTR) continue;
            if (errno != EBUSY && errno != EAGAIN) {
                err = -3;
                break;
            }
        } else if (enter_rc > 0) {
            submitted += (size_t)enter_rc;
            continue;
        }

        /* enter_rc == 0, or errno == EBUSY / EAGAIN: drain ready CQEs and publish cq_head */
        uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
        uint32_t prev_chead = chead;
        size_t reaped = 0;
        while (chead != ctail && done < submitted) {
            struct io_uring_cqe* cqe = &u->cqes[chead & cmask];
            int res = cqe->res;
            uint64_t ud = cqe->user_data;
            chead++;
            if (ud == UINT64_MAX || (ud >> 16) != expect_gen) continue;
            size_t tag = (size_t)(ud & 0xFFFFULL);
            done++;
            reaped++;
            if (tag >= n_sqes || res < min_res[tag]) {
                err = -5;
            }
        }
        if (chead != prev_chead) {
            __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
        }
        if (reaped > 0) {
            continue;
        }
        if (done < submitted) {
            uint64_t now = now_ms_u64();
            if (now >= deadline_ms) {
                engram_uring_cancel_and_drain(u, &chead, submitted - done, expect_gen);
                return -6;
            }
            struct pollfd pfd;
            pfd.fd = u->fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int prc = poll(&pfd, 1, (int)(deadline_ms - now));
            if (prc > 0 || (prc < 0 && errno == EINTR)) continue;
            engram_uring_cancel_and_drain(u, &chead, submitted - done, expect_gen);
            return -6;
        }
        err = -3;
        break;
    }
    if (submitted < n_sqes) {
        /* Discard unsubmitted SQEs so the next batch cannot submit stale slab pointers. */
        __atomic_store_n(u->sq_tail, __atomic_load_n(u->sq_head, __ATOMIC_ACQUIRE), __ATOMIC_RELEASE);
    }

    while (done < submitted) {
        uint32_t ctail = __atomic_load_n(u->cq_tail, __ATOMIC_ACQUIRE);
        if (chead == ctail) {
            /* Publish cq_head BEFORE poll() so kernel io_uring_poll sleeps until new CQEs arrive! */
            __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
            uint64_t now = now_ms_u64();
            if (now >= deadline_ms) {
                engram_uring_cancel_and_drain(u, &chead, submitted - done, expect_gen);
                fprintf(stderr, "[WenFeng Engram] ERROR: io_uring read timed out after 15s (done=%zu/%zu)\n", done, submitted);
                return -6;
            }
            struct pollfd pfd;
            pfd.fd = u->fd;
            pfd.events = POLLIN;
            pfd.revents = 0;
            int prc = poll(&pfd, 1, (int)(deadline_ms - now));
            if (prc < 0 && errno == EINTR) continue;
            if (prc <= 0) {
                engram_uring_cancel_and_drain(u, &chead, submitted - done, expect_gen);
                fprintf(stderr, "[WenFeng Engram] ERROR: io_uring poll failed/timeout (prc=%d errno=%d done=%zu/%zu)\n", prc, errno, done, submitted);
                return -6;
            }
            continue;
        }
        while (chead != ctail && done < submitted) {
            struct io_uring_cqe* cqe = &u->cqes[chead & cmask];
            int res = cqe->res;
            uint64_t ud = cqe->user_data;
            chead++;
            if (ud == UINT64_MAX || (ud >> 16) != expect_gen) continue;
            size_t tag = (size_t)(ud & 0xFFFFULL);
            done++;
            if (tag >= n_sqes || res < min_res[tag]) {
                err = -5;
            }
        }
    }
    __atomic_store_n(u->cq_head, chead, __ATOMIC_RELEASE);
    return err;
}

/* Batch 4-Queue Multi-Thread LBA-sorted + deduplicated + physical-page-coalesced O_DIRECT io_uring
 * fetch of raw HF safetensors rows (264 B = 256B FP8 + 8B UE8M0) into out_rows[n_rows * 264]!
 * Fast Path (full_scale_ok): 100% single-RTT Weight-ONLY across 4 NVMe queues (0 scale IOPS!). */
static int engram_hf_read_rows_uring(
    WenfengEngramReader* r, int li, const uint64_t* gids, size_t n_rows, uint8_t* out_rows
) {
    if (n_rows == 0) return 0;
    if (r->full_scale_enabled) engram_wait_scale_ready(r);
    const int use_fs = (r->full_scale_ok && r->full_scale[li] != NULL) ? 1 : 0;

    /* 1. Build (gid, orig_idx) array and LBA-sort via 3-pass 10-bit LSD radix sort (n_rows > 1) */
    EngramReq* sorted = r->reqs;
    size_t n_uniq = 0;
    if (n_rows == 1) {
        r->reqs[0].page = gids[0];
        r->reqs[0].dst_row = 0u;
        r->miss_idx[0] = 0u;
        r->uniq_end[0] = 1u;
        n_uniq = 1;
    } else {
        for (size_t i = 0; i < n_rows; ++i) {
            r->reqs[i].page = gids[i];
            r->reqs[i].slot = 0u;
            r->reqs[i].dst_row = (uint32_t)i;
        }
        uint32_t hist[1024];
        EngramReq* src = r->reqs;
        EngramReq* dst = r->reqs_tmp;
        for (int pass = 0; pass < 3; ++pass) {
            const unsigned shift = (unsigned)(pass * 10);
            memset(hist, 0, sizeof(hist));
            for (size_t i = 0; i < n_rows; ++i) {
                hist[(src[i].page >> shift) & 1023ULL]++;
            }
            uint32_t sum = 0u;
            for (int b = 0; b < 1024; ++b) {
                uint32_t c = hist[b];
                hist[b] = sum;
                sum += c;
            }
            for (size_t i = 0; i < n_rows; ++i) {
                uint32_t pos = hist[(src[i].page >> shift) & 1023ULL]++;
                dst[pos] = src[i];
            }
            EngramReq* tmp = src;
            src = dst;
            dst = tmp;
        }
        sorted = src; /* after 3 passes, sorted lives in r->reqs_tmp */

        /* 2. Deduplicate consecutive identical gids into [miss_idx[u], uniq_end[u]) spans */
        size_t i = 0;
        while (i < n_rows) {
            uint64_t g = sorted[i].page;
            size_t j = i + 1;
            while (j < n_rows && sorted[j].page == g) j++;
            r->miss_idx[n_uniq] = (uint64_t)i;
            r->uniq_end[n_uniq] = (uint32_t)j;
            n_uniq++;
            i = j;
        }
    }

    /* 3. Phase A: Parallel 4-Queue Coalesced Weight Reads (+ instant RAM-scale assembly when use_fs==1!) */
    int n_active = 1;
    if (r->n_queues > 1) {
        if (n_uniq >= 32) n_active = r->n_queues;
        else if (n_uniq >= 16) n_active = (r->n_queues >= 4) ? 4 : r->n_queues;
        else if (n_uniq >= 6) n_active = (r->n_queues >= 2) ? 2 : 1;
    }
    r->job_li = li;
    r->job_use_full_scale = use_fs;
    r->job_n_active = n_active;
    r->job_sorted = sorted;
    r->job_out_rows = out_rows;
    for (int q = 0; q < ENGRAM_NQ; ++q) {
        if (q < n_active) {
            r->job_u_beg[q] = (n_uniq * (size_t)q) / (size_t)n_active;
            r->job_u_end[q] = (n_uniq * (size_t)(q + 1)) / (size_t)n_active;
        } else {
            r->job_u_beg[q] = 0;
            r->job_u_end[q] = 0;
        }
    }

    int rc = 0;
    if (n_active > 1) {
        uint64_t ep = r->pool_epoch + 1ULL;
        /* C11 Dekker SEQ_CST pair prevents lost-wakeup deadlock with sleeping workers. */
        __atomic_store_n(&r->pool_epoch, ep, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&r->pool_sleepers, __ATOMIC_SEQ_CST) > 0) {
            pthread_mutex_lock(&r->pool_mu);
            pthread_cond_broadcast(&r->pool_cv);
            pthread_mutex_unlock(&r->pool_mu);
        }
        int rc0 = engram_run_weight_slice(r, 0);
        if (rc0 != 0) rc = rc0;
        /* Broadcast wakes all 1..n_queues-1 workers and each updates w_done_epoch[q] = ep; join all before returning. */
        for (int q = 1; q < r->n_queues; ++q) {
            /* bounded completion wait — the old pure spin had no deadline, so a stuck
             * worker (kernel-level NVMe hang etc.) pinned this core at 100% forever. Spin ~25 ms
             * actively for the normal sub-millisecond case, then usleep backoff; after a generous
             * 120 s absolute cap (>> the 15 s per-batch io_uring deadline inside the worker) log
             * and fail the batch instead of hanging the whole engine. */
            const uint64_t w_dl = now_ms_u64() + 120000ULL;
            uint32_t w_spins = 0;
            while (__atomic_load_n(&r->w_done_epoch[q], __ATOMIC_ACQUIRE) < ep) {
                if (++w_spins < 25000u) {
                    engram_cpu_relax();
                    continue;
                }
                usleep(200);
                uint64_t now = now_ms_u64();
                if (now >= w_dl) {
                    fprintf(stderr, "[WenFeng Engram] ERROR: worker q=%d completion wait exceeded 120s (ep=%llu done=%llu) — failing batch\n",
                            q, (unsigned long long)ep, (unsigned long long)__atomic_load_n(&r->w_done_epoch[q], __ATOMIC_ACQUIRE));
                    if (rc == 0) rc = -7;
                    break;
                }
            }
            /* on timeout skip this queue's stale w_rc (never completed for this epoch). */
            if (__atomic_load_n(&r->w_done_epoch[q], __ATOMIC_ACQUIRE) < ep) continue;
            if (r->w_rc[q] != 0 && rc == 0) rc = r->w_rc[q];
        }
    } else {
        rc = engram_run_weight_slice(r, 0);
    }
    if (rc != 0) return rc;
    if (use_fs) {
        __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
        return 0;
    }

    /* 4. Fallback Phase B (only when WENFENG_ENGRAM_FULL_SCALE=0): Scale-Page Cache + Coalesced Scale Reads */
    const int s_fd = r->hf_s_fd[li];
    const uint64_t s_base = r->hf_s_off[li];
    const uint32_t s_elem = r->hf_s_elem[li];
    const uint64_t s_row_bytes = (uint64_t)s_elem * 8ULL;
    uint32_t* ctags = r->cache_tags[li];
    uint8_t*  cdata = r->cache_data[li];
    uint64_t* sptags = r->sc_pg_tags[li];
    uint8_t*  spdata = r->sc_pg_data[li];
    EngramIoQueue* q0 = &r->queues[0];
    UringCtx* u = &q0->u;

    size_t s_u_beg[ENGRAM_Q_QD];
    size_t s_u_end[ENGRAM_Q_QD];
    uint64_t s_win_pg[ENGRAM_Q_QD];
    uint32_t s_win_len[ENGRAM_Q_QD];
    int s_min_res[ENGRAM_Q_QD];

    size_t u_pos = 0;
    while (u_pos < n_uniq) {
        size_t n_sqes = 0;
        uint32_t tail = *u->sq_tail;
        uint32_t mask = *u->sq_mask;
        uint64_t bgen = ++u->batch_gen;
        while (u_pos < n_uniq && n_sqes < (size_t)ENGRAM_Q_QD) {
            size_t beg0 = (size_t)r->miss_idx[u_pos];
            uint64_t g0 = sorted[beg0].page;
            uint64_t a0 = s_base + g0 * s_row_bytes;
            uint64_t pg0 = a0 & ~4095ULL;
            size_t in0 = (size_t)(a0 - pg0);

            if (sptags && in0 + s_row_bytes <= 4096ULL) {
                size_t ph = engram_sc_pg_hash(pg0);
                if (sptags[ph] == pg0) {
                    uint8_t* row0 = out_rows + (size_t)sorted[beg0].dst_row * 264ULL;
                    engram_decode_scale_bytes(spdata + ph * 4096ULL + in0, s_elem, row0 + 256);
                    if (ctags) {
                        size_t hslot = engram_row_hash(g0, r->cache_mask);
                        memcpy(cdata + hslot * 264ULL, row0, 264);
                        ctags[hslot] = (uint32_t)g0;
                    }
                    size_t end0 = (size_t)r->uniq_end[u_pos];
                    for (size_t j = beg0 + 1; j < end0; ++j) {
                        memcpy(out_rows + (size_t)sorted[j].dst_row * 264ULL, row0, 264);
                    }
                    u_pos++;
                    continue;
                }
            }

            uint64_t max_end = a0 + s_row_bytes;
            size_t b = u_pos;
            u_pos++;
            while (u_pos < n_uniq) {
                uint64_t gx = sorted[r->miss_idx[u_pos]].page;
                uint64_t ax = s_base + gx * s_row_bytes;
                if (ax + s_row_bytes <= pg0 + 8192ULL) {
                    if (ax + s_row_bytes > max_end) max_end = ax + s_row_bytes;
                    u_pos++;
                } else {
                    break;
                }
            }
            uint32_t len = (max_end - pg0 <= 4096ULL) ? 4096u : 8192u;
            s_u_beg[n_sqes] = b;
            s_u_end[n_sqes] = u_pos;
            s_win_pg[n_sqes] = pg0;
            s_win_len[n_sqes] = len;
            s_min_res[n_sqes] = (int)(max_end - pg0);

            uint32_t idx = tail & mask;
            struct io_uring_sqe* sqe = &u->sqes[idx];
            memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = q0->fixed_buf_ok ? IORING_OP_READ_FIXED : IORING_OP_READ;
            sqe->fd = s_fd;
            sqe->off = pg0;
            sqe->addr = (uint64_t)(uintptr_t)(q0->slab + n_sqes * 8192ULL);
            sqe->len = len;
            sqe->buf_index = 0;
            sqe->user_data = (bgen << 16) | (uint64_t)n_sqes;
            u->sq_array[idx] = idx;
            tail++;
            n_sqes++;
        }
        if (n_sqes == 0) continue;

        __atomic_store_n(u->sq_tail, tail, __ATOMIC_RELEASE);
        int rc_s = engram_uring_submit_reap(u, n_sqes, s_min_res);
        if (rc_s != 0) return -6;

        for (size_t s = 0; s < n_sqes; ++s) {
            const uint8_t* win = q0->slab + s * 8192ULL;
            uint64_t pg0 = s_win_pg[s];
            if (sptags && (s_win_len[s] == 4096u || s_win_len[s] == 8192u)) {
                size_t ph0 = engram_sc_pg_hash(pg0);
                memcpy(spdata + ph0 * 4096ULL, win, 4096);
                sptags[ph0] = pg0;
                if (s_win_len[s] == 8192u) {
                    uint64_t pg1 = pg0 + 4096ULL;
                    size_t ph1 = engram_sc_pg_hash(pg1);
                    memcpy(spdata + ph1 * 4096ULL, win + 4096, 4096);
                    sptags[ph1] = pg1;
                }
            }
            for (size_t ui = s_u_beg[s]; ui < s_u_end[s]; ++ui) {
                size_t beg = (size_t)r->miss_idx[ui];
                size_t end = (size_t)r->uniq_end[ui];
                uint64_t g = sorted[beg].page;
                size_t in_off = (size_t)((s_base + g * s_row_bytes) - pg0);
                uint8_t* row0 = out_rows + (size_t)sorted[beg].dst_row * 264ULL;
                engram_decode_scale_bytes(win + in_off, s_elem, row0 + 256);
                if (ctags) {
                    size_t hslot = engram_row_hash(g, r->cache_mask);
                    memcpy(cdata + hslot * 264ULL, row0, 264);
                    ctags[hslot] = (uint32_t)g;
                }
                for (size_t j = beg + 1; j < end; ++j) {
                    memcpy(out_rows + (size_t)sorted[j].dst_row * 264ULL, row0, 264);
                }
            }
        }
    }
    __atomic_store_n(&r->last_io_ms, now_ms_u64(), __ATOMIC_RELAXED);
    return 0;
}

static int engram_ensure_scratch(WenfengEngramReader* r, size_t total_rows) {
    if (total_rows > r->reqs_cap) {
        EngramReq* nr = (EngramReq*)realloc(r->reqs, total_rows * sizeof(EngramReq));
        if (!nr) return -2;
        r->reqs = nr;
        uint64_t* up = (uint64_t*)realloc(r->uniq_pages, total_rows * sizeof(uint64_t));
        if (!up) return -2;
        r->uniq_pages = up;
        uint32_t* ub = (uint32_t*)realloc(r->uniq_beg, total_rows * sizeof(uint32_t));
        if (!ub) return -2;
        r->uniq_beg = ub;
        uint32_t* ue = (uint32_t*)realloc(r->uniq_end, total_rows * sizeof(uint32_t));
        if (!ue) return -2;
        r->uniq_end = ue;
        r->reqs_cap = total_rows;
        r->uniq_cap = total_rows;
    }
    if (total_rows > r->miss_cap) {
        uint64_t* mi = (uint64_t*)realloc(r->miss_idx, total_rows * sizeof(uint64_t));
        if (!mi) return -2;
        r->miss_idx = mi;
        r->miss_cap = total_rows;
    }
    if (total_rows > r->reqs_tmp_cap) {
        EngramReq* nt = (EngramReq*)realloc(r->reqs_tmp, total_rows * sizeof(EngramReq));
        if (!nt) return -2;
        r->reqs_tmp = nt;
        r->reqs_tmp_cap = total_rows;
    }
    if (total_rows > r->tmp_rows_cap) {
        uint8_t* tr = (uint8_t*)realloc(r->tmp_rows, total_rows * 264ULL);
        if (!tr) return -2;
        r->tmp_rows = tr;
        r->tmp_rows_cap = total_rows;
    }
    return 0;
}

int wenfeng_engram_fetch_batch_f32(
    void* handle, int layer_id, const uint64_t* row_ids, int M, float* out_f32
) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r || !row_ids || !out_f32 || M <= 0) return -1;
    const size_t total_rows = (size_t)M * ENGRAM_ROWS_PER_TOK;
    if (r->mode == 2) {
        memset(out_f32, 0, total_rows * 256ULL * sizeof(float));
        return 0; /* HF zero-disk Worker: Rank 0 owns all rows, Ring4 AllReduce distributes */
    }
    if (r->mode == 1) {
        const int li = (layer_id == 1) ? 0 : 1;
        uint32_t* ctags = r->cache_tags[li];
        uint8_t*  cdata = r->cache_data[li];
        const float* fp8 = r->fp8_lut;
        const float* ue8 = r->ue8_lut;
        if (engram_ensure_scratch(r, total_rows) != 0) return -2;
        size_t n_miss = 0;
        for (size_t i = 0; i < total_rows; ++i) {
            uint64_t gid = row_ids[i];
            if (ctags) {
                size_t hslot = engram_row_hash(gid, r->cache_mask);
                if (ctags[hslot] == (uint32_t)gid) {
                    const uint8_t* row_buf = cdata + hslot * 264ULL;
                    float* dst = out_f32 + i * 256ULL;
                    for (int blk = 0; blk < 8; ++blk) {
                        const float sc = ue8[row_buf[256 + blk]];
                        const uint8_t* src32 = row_buf + blk * 32;
                        float* dst32 = dst + blk * 32;
                        for (int j = 0; j < 32; ++j) dst32[j] = fp8[src32[j]] * sc;
                    }
                    continue;
                }
            }
            r->uniq_pages[n_miss] = gid;
            r->uniq_beg[n_miss]   = (uint32_t)i;
            n_miss++;
        }
        if (n_miss == 0) return 0;
        uint8_t* tmp_rows = r->tmp_rows;
        int rc = engram_hf_read_rows_uring(r, li, r->uniq_pages, n_miss, tmp_rows);
        if (rc == 0) {
            for (size_t k = 0; k < n_miss; ++k) {
                const uint8_t* row_buf = tmp_rows + k * 264ULL;
                float* dst = out_f32 + (size_t)r->uniq_beg[k] * 256ULL;
                for (int blk = 0; blk < 8; ++blk) {
                    const float sc = ue8[row_buf[256 + blk]];
                    const uint8_t* src32 = row_buf + blk * 32;
                    float* dst32 = dst + blk * 32;
                    for (int j = 0; j < 32; ++j) dst32[j] = fp8[src32[j]] * sc;
                }
            }
        }
        return rc;
    }
    return -1;
}

void wenfeng_f32_to_bf16_slice(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        memcpy(&bits, &src[i], 4);
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = (uint16_t)((bits >> 16) | 0x0040u);
        } else {
            uint32_t lsb = (bits >> 16) & 1u;
            dst[i] = (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
        }
    }
}

static inline uint16_t engram_f32_to_bf16(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    uint32_t lsb = (bits >> 16) & 1u;
    return (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
}

int wenfeng_engram_fetch_batch_bf16(
    void* handle, int layer_id, const uint64_t* row_ids, int M, uint16_t* out_bf16
) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r || !row_ids || !out_bf16 || M <= 0) return -1;
    const size_t total_rows = (size_t)M * ENGRAM_ROWS_PER_TOK;
    if (r->mode == 2) {
        memset(out_bf16, 0, total_rows * 256ULL * sizeof(uint16_t));
        return 0; /* HF zero-disk Worker: Rank 0 owns all rows */
    }
    if (r->mode == 1) {
        const int li = (layer_id == 1) ? 0 : 1;
        uint32_t* ctags = r->cache_tags[li];
        uint8_t*  cdata = r->cache_data[li];
        const float* fp8 = r->fp8_lut;
        const float* ue8 = r->ue8_lut;
        if (engram_ensure_scratch(r, total_rows) != 0) return -2;
        size_t n_miss = 0;
        for (size_t i = 0; i < total_rows; ++i) {
            uint64_t gid = row_ids[i];
            if (ctags) {
                size_t hslot = engram_row_hash(gid, r->cache_mask);
                if (ctags[hslot] == (uint32_t)gid) {
                    const uint8_t* row_buf = cdata + hslot * 264ULL;
                    uint16_t* dst = out_bf16 + i * 256ULL;
                    for (int blk = 0; blk < 8; ++blk) {
                        const float sc = ue8[row_buf[256 + blk]];
                        const uint8_t* src32 = row_buf + blk * 32;
                        uint16_t* dst32 = dst + blk * 32;
                        for (int j = 0; j < 32; ++j) dst32[j] = engram_f32_to_bf16(fp8[src32[j]] * sc);
                    }
                    continue;
                }
            }
            r->uniq_pages[n_miss] = gid;
            r->uniq_beg[n_miss]   = (uint32_t)i;
            n_miss++;
        }
        if (n_miss == 0) return 0;
        uint8_t* tmp_rows = r->tmp_rows;
        int rc = engram_hf_read_rows_uring(r, li, r->uniq_pages, n_miss, tmp_rows);
        if (rc == 0) {
            for (size_t k = 0; k < n_miss; ++k) {
                const uint8_t* row_buf = tmp_rows + k * 264ULL;
                uint16_t* dst = out_bf16 + (size_t)r->uniq_beg[k] * 256ULL;
                for (int blk = 0; blk < 8; ++blk) {
                    const float sc = ue8[row_buf[256 + blk]];
                    const uint8_t* src32 = row_buf + blk * 32;
                    uint16_t* dst32 = dst + blk * 32;
                    for (int j = 0; j < 32; ++j) dst32[j] = engram_f32_to_bf16(fp8[src32[j]] * sc);
                }
            }
        }
        return rc;
    }
    return -1;
}

/* Compact Raw-FP8 SP=4 Engram Fetch (ZERO 192 MiB memset, ZERO CPU FP8->BF16 dequant!):
 * Packs ONLY this rank's owned rows as 272-byte entries { u32 local_row_idx, u8 raw[264], u8 pad[4] }
 * directly into 4 contiguous per-dst buckets (`out_buckets + dst * bucket_stride_bytes`)!
 * First 16 bytes of each bucket hold `uint32_t count` (zero-padded). */
int wenfeng_engram_fetch_sp4_packed(
    void* handle, int layer_id, const uint64_t* row_ids, int M_full,
    uint8_t* out_buckets, size_t bucket_stride_bytes, uint32_t out_counts[4]
) {
    WenfengEngramReader* r = (WenfengEngramReader*)handle;
    if (!r || !row_ids || !out_buckets || !out_counts || M_full <= 0 || (M_full & 3) != 0) return -1;
    const int li = (layer_id == 1) ? 0 : 1;
    const int M_sp = M_full >> 2;
    const size_t total_rows = (size_t)M_full * ENGRAM_ROWS_PER_TOK;
    const size_t cap_per_bucket = (bucket_stride_bytes > 16ULL) ? ((bucket_stride_bytes - 16ULL) / 272ULL) : 0ULL;
    for (int d = 0; d < 4; ++d) {
        out_counts[d] = 0u;
        memset(out_buckets + (size_t)d * bucket_stride_bytes, 0, 16);
    }
    if (r->mode == 2) return 0; /* HF zero-disk Worker: 0 local rows, receives all from Rank 0 via A2A! */
    if (r->mode == 1) {
        if (engram_ensure_scratch(r, total_rows) != 0) return -2;
        uint32_t* ctags = r->cache_tags[li];
        uint8_t*  cdata = r->cache_data[li];
        const uint32_t rows_per_rank = (uint32_t)(M_sp * ENGRAM_ROWS_PER_TOK);
        size_t n_miss = 0;
        for (size_t i = 0; i < total_rows; ++i) {
            uint64_t gid = row_ids[i];
            if (ctags) {
                size_t hslot = engram_row_hash(gid, r->cache_mask);
                if (ctags[hslot] == (uint32_t)gid) {
                    uint32_t gr = (uint32_t)i;
                    uint32_t d  = gr / rows_per_rank;
                    uint32_t lr = gr - d * rows_per_rank;
                    uint32_t pos = out_counts[d];
                    if ((size_t)pos >= cap_per_bucket) return -7;
                    out_counts[d] = pos + 1u;
                    uint8_t* dst_p = out_buckets + (size_t)d * bucket_stride_bytes + 16ULL + (size_t)pos * 272ULL;
                    memcpy(dst_p, &lr, 4);
                    memcpy(dst_p + 4, cdata + hslot * 264ULL, 264);
                    continue;
                }
            }
            r->uniq_pages[n_miss] = gid;
            r->uniq_beg[n_miss]   = (uint32_t)i;
            n_miss++;
        }
        if (n_miss > 0) {
            uint8_t* tmp_rows = r->tmp_rows;
            int rc = engram_hf_read_rows_uring(r, li, r->uniq_pages, n_miss, tmp_rows);
            if (rc != 0) return rc;
            for (size_t k = 0; k < n_miss; ++k) {
                uint32_t gr = r->uniq_beg[k];
                uint32_t d  = gr / rows_per_rank;
                uint32_t lr = gr - d * rows_per_rank;
                uint32_t pos = out_counts[d];
                if ((size_t)pos >= cap_per_bucket) return -7;
                out_counts[d] = pos + 1u;
                uint8_t* dst_p = out_buckets + (size_t)d * bucket_stride_bytes + 16ULL + (size_t)pos * 272ULL;
                memcpy(dst_p, &lr, 4);
                memcpy(dst_p + 4, tmp_rows + k * 264ULL, 264);
            }
        }
        for (int d = 0; d < 4; ++d) {
            memcpy(out_buckets + (size_t)d * bucket_stride_bytes, &out_counts[d], 4);
        }
        return 0;
    }
    return -1;
}
