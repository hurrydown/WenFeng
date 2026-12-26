#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

typedef struct {
    int    ok;
    int    rank;
    int    verified;
    double ar_10k_us;
    double ar_10k_bidir_us;
    double ar_10k_inline_us;
    double ar_80k_us;
    double ar_320k_us;
    double ag_16m_ms;
    double ag_16m_gbps;
    double ag_16m_bidir_ms;
    double ag_16m_bidir_gbps;
    double bcast_10k_us;
} WenfengRing4BenchResult;

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t vaddr;
    uint8_t  gid[16];
} QpWireInfo;

typedef struct {
    char                dev_name[64];
    int                 owns_device_res;
    enum ibv_mtu        active_mtu;
    struct ibv_context* ctx;
    struct ibv_pd*      base_pd;
    struct ibv_td*      td;
    struct ibv_pd*      parent_pd;
    struct ibv_cq*      cq;
    struct ibv_qp*      qp;
    struct ibv_qp_ex*   qpx;
    struct ibv_mr*      mr;
    int                 max_inline;
    int                 gid_idx;
    uint32_t            unsignaled;
    uint32_t            remote_rkey;
    uint64_t            remote_vaddr;
    QpWireInfo          local_info;
} RailLink;

typedef struct {
    int mtu_bytes;      /* 0 = auto from port active_mtu */
    int traffic_class;  /* 0..255 (RoCEv2 DSCP/ECN TOS) */
    int sl;             /* 0..7   (RoCEv2 service level / PCP) */
    int hop_limit;      /* 1..255 (IPv4 TTL / IPv6 hop limit, default 64 for L2/L3 switched) */
    int timeout;        /* 0..31  (IBV_QP_TIMEOUT, default 14 shared / 12 switchless) */
    int retry_cnt;      /* 0..7   (default 7) */
    int rnr_retry;      /* 0..7   (default 7) */
} RoceLinkConfig;

static int parse_env_int_clamped(const char* name, int def_val, int min_val, int max_val) {
    const char* raw = getenv(name);
    if (!raw || !raw[0]) return def_val;
    char* end = NULL;
    long v = strtol(raw, &end, 0);
    if (end == raw) return def_val;
    if (v < min_val) v = min_val;
    if (v > max_val) v = max_val;
    return (int)v;
}

static RoceLinkConfig load_roce_link_config(int shared_hca) {
    RoceLinkConfig cfg;
    cfg.mtu_bytes     = parse_env_int_clamped("WENFENG_ROCE_MTU", 0, 0, 4096);
    cfg.traffic_class = parse_env_int_clamped("WENFENG_ROCE_TC", 0, 0, 255);
    cfg.sl            = parse_env_int_clamped("WENFENG_ROCE_SL", 0, 0, 7);
    cfg.hop_limit     = parse_env_int_clamped("WENFENG_ROCE_HOP_LIMIT", 64, 1, 255);
    cfg.timeout       = parse_env_int_clamped("WENFENG_ROCE_TIMEOUT", shared_hca ? 16 : 16, 0, 31);
    cfg.retry_cnt     = parse_env_int_clamped("WENFENG_ROCE_RETRY_CNT", 7, 0, 7);
    cfg.rnr_retry     = 7;
    return cfg;
}

static enum ibv_mtu resolve_path_mtu(int req_mtu_bytes, enum ibv_mtu active_mtu) {
    enum ibv_mtu port_mtu = (active_mtu >= IBV_MTU_256 && active_mtu <= IBV_MTU_4096)
        ? active_mtu : IBV_MTU_4096;
    if (req_mtu_bytes <= 0) return port_mtu;
    enum ibv_mtu req;
    if (req_mtu_bytes <= 256)       req = IBV_MTU_256;
    else if (req_mtu_bytes <= 512)  req = IBV_MTU_512;
    else if (req_mtu_bytes <= 1024) req = IBV_MTU_1024;
    else if (req_mtu_bytes <= 2048) req = IBV_MTU_2048;
    else                            req = IBV_MTU_4096;
    return (req < port_mtu) ? req : port_mtu;
}

static int mtu_enum_to_bytes(enum ibv_mtu m) {
    switch (m) {
        case IBV_MTU_256:  return 256;
        case IBV_MTU_512:  return 512;
        case IBV_MTU_1024: return 1024;
        case IBV_MTU_2048: return 2048;
        case IBV_MTU_4096: return 4096;
        default:           return 0;
    }
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void enable_tcp_keepalive(int fd) {
    int yes = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &yes, sizeof(yes));
#ifdef TCP_KEEPIDLE
    int idle = 10;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle));
#endif
#ifdef TCP_KEEPINTVL
    int intvl = 5;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl));
#endif
#ifdef TCP_KEEPCNT
    int cnt = 3;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt));
#endif
}

static int send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int recv_all(int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) { if (errno == EINTR) continue; return -1; }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

/* Bounded TCP transfer with a *progress-based* idle timeout for the >64 KiB bcast_cmd
 * path. The old fixed 30 s SO_SNDTIMEO/RCVTIMEO wall clock could false-abort a live broadcast
 * whenever a peer was merely busy (e.g. mid large-prefill) and not yet draining the socket,
 * even though bytes were flowing. Now the 30 s limit applies to the time WITHOUT progress
 * (every transferred byte resets it), plus a 300 s absolute cap so a silently dead peer still
 * aborts well inside the 600 s relaunch window instead of the kernel's ~15 min retransmit
 * timeout. POLLERR/HUP/NVAL abort immediately (peer gone). */
#define RING4_TCP_IDLE_SEC 30
#define RING4_TCP_TOTAL_SEC 300
static int sock_xfer_bounded(int fd, void* buf, size_t nbytes, int is_send) {
    size_t done = 0;
    const double t0 = now_us();
    while (done < nbytes) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = is_send ? POLLOUT : POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, RING4_TCP_IDLE_SEC * 1000);
        if (pr < 0 && errno == EINTR) continue;
        if (pr == 0) { errno = ETIMEDOUT; return -1; }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) { errno = EPIPE; return -1; }
        ssize_t n;
        if (is_send) n = send(fd, (const uint8_t*)buf + done, nbytes - done, MSG_NOSIGNAL);
        else         n = recv(fd, (uint8_t*)buf + done, nbytes - done, 0);
        if (n < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return -1;
        }
        if (n == 0) { errno = ECONNRESET; return -1; }
        done += (size_t)n;
        if (now_us() - t0 > (double)RING4_TCP_TOTAL_SEC * 1000000.0) { errno = ETIMEDOUT; return -1; }
    }
    return 0;
}

static int auto_detect_rocev2_ipv4_gid(struct ibv_context* ctx, const char* dev_name, uint8_t port_num) {
    struct ibv_port_attr pattr;
    memset(&pattr, 0, sizeof(pattr));
    int gid_tbl_len = 16;
    if (ibv_query_port(ctx, port_num, &pattr) == 0) {
        if (pattr.gid_tbl_len > 0) {
            gid_tbl_len = (pattr.gid_tbl_len > 256) ? 256 : pattr.gid_tbl_len;
        }
    } else {
        fprintf(stderr,
                "[WenFeng Ring4] WARN: ibv_query_port(dev='%s', port=%u) failed (errno=%d) during GID scan; probing first %d entries\n",
                dev_name, (unsigned)port_num, errno, gid_tbl_len);
    }

    int fallback_v4_ll = -1;
    int fallback_v2 = -1;
    for (int i = 0; i < gid_tbl_len; ++i) {
        char path[256];
        snprintf(path, sizeof(path),
                 "/sys/class/infiniband/%s/ports/%u/gid_attrs/types/%d",
                 dev_name, (unsigned)port_num, i);
        FILE* f = fopen(path, "r");
        if (!f) continue;
        char buf[64];
        memset(buf, 0, sizeof(buf));
        size_t nr = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        if (nr == 0 || strstr(buf, "RoCE v2") == NULL) continue;
        union ibv_gid g;
        if (ibv_query_gid(ctx, port_num, i, &g) != 0) continue;
        int nonzero = 0;
        for (int b = 0; b < 16; ++b) nonzero |= g.raw[b];
        if (!nonzero) continue;
        if (fallback_v2 < 0) fallback_v2 = i;
        int is_v4 = 1;
        for (int b = 0; b < 10; ++b) {
            if (g.raw[b] != 0) { is_v4 = 0; break; }
        }
        if (is_v4 && g.raw[10] == 0xff && g.raw[11] == 0xff &&
            (g.raw[12] | g.raw[13] | g.raw[14] | g.raw[15]) != 0) {
            if (g.raw[12] == 169 && g.raw[13] == 254) {
                if (fallback_v4_ll < 0) fallback_v4_ll = i;
            } else {
                return i;
            }
        }
    }
    if (fallback_v4_ll >= 0) return fallback_v4_ll;
    if (fallback_v2 >= 0) return fallback_v2;
    fprintf(stderr,
            "[WenFeng Ring4] ERROR: no non-zero RoCEv2 GID found on dev='%s' port=%u (scanned gid_tbl_len=%d, errno=%d)\n",
            dev_name, (unsigned)port_num, gid_tbl_len, errno);
    return -1;
}

static int init_rail(
    RailLink* r, const char* dev_name, void* slab, size_t slab_bytes,
    int gid_idx, RailLink* existing[], int n_existing
) {
    memset(r, 0, sizeof(*r));
    snprintf(r->dev_name, sizeof(r->dev_name), "%s", dev_name);

    /* Switched dual-rail / shared-HCA optimization: when next & prev reuse the same physical HCA,
     * share ctx + base_pd + 528 MiB MR (halving NIC MTT/MPT entries & registration latency) while
     * keeping an independent lockless Thread Domain, CQ, and RC QP per logical ring link. */
    RailLink* donor = NULL;
    for (int i = 0; i < n_existing; ++i) {
        if (existing[i] && existing[i]->ctx && existing[i]->base_pd && existing[i]->mr &&
            strcmp(existing[i]->dev_name, dev_name) == 0) {
            donor = existing[i];
            break;
        }
    }
    if (donor) {
        r->ctx = donor->ctx;
        r->base_pd = donor->base_pd;
        r->mr = donor->mr;
        r->active_mtu = donor->active_mtu;
        r->owns_device_res = 0;
    } else {
        int ndevs = 0;
        struct ibv_device** list = ibv_get_device_list(&ndevs);
        if (!list) {
            fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_get_device_list failed while opening dev='%s' port=1 (errno=%d)\n",
                    dev_name, errno);
            return -1;
        }
        struct ibv_device* found = NULL;
        for (int i = 0; i < ndevs; ++i) {
            if (strcmp(ibv_get_device_name(list[i]), dev_name) == 0) {
                found = list[i];
                break;
            }
        }
        if (!found) {
            fprintf(stderr, "[WenFeng Ring4] ERROR: IB device '%s' not found! Available devices (%d):", dev_name, ndevs);
            for (int i = 0; i < ndevs; ++i) fprintf(stderr, " %s", ibv_get_device_name(list[i]));
            fprintf(stderr, " (pass --rails or --next/--prev)\n");
            ibv_free_device_list(list);
            return -2;
        }
        r->ctx = ibv_open_device(found);
        ibv_free_device_list(list);
        if (!r->ctx) {
            fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_open_device('%s') failed (errno=%d)\n", dev_name, errno);
            return -3;
        }
        r->owns_device_res = 1;

        struct ibv_port_attr pattr;
        if (ibv_query_port(r->ctx, 1, &pattr) == 0) {
            if (pattr.active_mtu >= IBV_MTU_256 && pattr.active_mtu <= IBV_MTU_4096) {
                r->active_mtu = pattr.active_mtu;
            } else {
                r->active_mtu = IBV_MTU_4096;
            }
            /* Guard against DGX Spark CX-7 cable re-enum degraded-link pitfall (~13 Gbps instead of 200 Gbps) */
            double lane_gbps = 0.0;
            switch (pattr.active_speed) {
                case 1: lane_gbps = 2.5; break;
                case 2: lane_gbps = 5.0; break;
                case 4: case 8: lane_gbps = 10.0; break;
                case 16: lane_gbps = 14.0625; break;
                case 32: lane_gbps = 25.78125; break;
                case 64: lane_gbps = 53.125; break;
                case 128: lane_gbps = 106.25; break;
                default: lane_gbps = 50.0; break;
            }
            int lanes = (pattr.active_width == 1) ? 1 : (pattr.active_width == 2) ? 4 :
                        (pattr.active_width == 4) ? 8 : (pattr.active_width == 8) ? 12 : 2;
            double link_gbps = lane_gbps * (double)lanes;
            if (pattr.state != IBV_PORT_ACTIVE) {
                fprintf(stderr, "[WenFeng Ring4] WARNING: dev='%s' port=1 state=%d (not ACTIVE!)\n",
                        dev_name, (int)pattr.state);
            } else if (link_gbps < 90.0) {
                fprintf(stderr,
                        "[WenFeng Ring4] WARNING: dev='%s' port=1 DEGRADED LINK %.1f Gbps (width=%u speed=%u; expected 200 Gbps — check cable/re-enum QoS reset!)\n",
                        dev_name, link_gbps, (unsigned)pattr.active_width, (unsigned)pattr.active_speed);
            }
        } else {
            r->active_mtu = IBV_MTU_4096;
        }

        r->base_pd = ibv_alloc_pd(r->ctx);
        if (!r->base_pd) {
            fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_alloc_pd(dev='%s', port=1) failed (errno=%d)\n",
                    dev_name, errno);
            return -4;
        }

#ifdef MADV_NOHUGEPAGE
        /* Mitigate Linux 7.0.0-1019-nvidia 4K-page ibv_reg_mr_iova2 ENOMEM on THP slabs */
        (void)madvise(slab, slab_bytes, MADV_NOHUGEPAGE);
#endif
        r->mr = ibv_reg_mr(r->base_pd, slab, slab_bytes,
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        if (!r->mr) {
            fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_reg_mr('%s', %zu MiB) failed (errno=%d) — run 'ulimit -l unlimited' on all 4 nodes (on kernel 7.0.0-1019 4K pages, switch to 6.17 or 64k kernel)!\n",
                    dev_name, slab_bytes >> 20, errno);
            return -5;
        }
    }

    struct ibv_td_init_attr tda;
    memset(&tda, 0, sizeof(tda));
    r->td = ibv_alloc_td(r->ctx, &tda);
    struct ibv_pd* use_pd = r->base_pd;
    if (r->td) {
        struct ibv_parent_domain_init_attr pda;
        memset(&pda, 0, sizeof(pda));
        pda.td = r->td;
        pda.pd = r->base_pd;
        r->parent_pd = ibv_alloc_parent_domain(r->ctx, &pda);
        if (r->parent_pd) use_pd = r->parent_pd;
    }

    r->cq = ibv_create_cq(r->ctx, 512, NULL, NULL, 0);
    if (!r->cq) {
        fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_create_cq(dev='%s', port=1, gid=%d) failed (errno=%d)\n",
                dev_name, gid_idx, errno);
        return -6;
    }

    const uint32_t tries[3] = {924, 512, 256};
    for (int k = 0; k < 3 && !r->qp; ++k) {
        struct ibv_qp_init_attr_ex qia;
        memset(&qia, 0, sizeof(qia));
        qia.send_cq = r->cq;
        qia.recv_cq = r->cq;
        qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr = 512;
        qia.cap.max_recv_wr = 64;
        qia.cap.max_send_sge = 2;
        qia.cap.max_recv_sge = 1;
        qia.cap.max_inline_data = tries[k];
        qia.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
        qia.pd = use_pd;
        qia.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE | IBV_QP_EX_WITH_RDMA_WRITE_WITH_IMM | IBV_QP_EX_WITH_SEND;
        r->qp = ibv_create_qp_ex(r->ctx, &qia);
        if (r->qp) r->max_inline = (int)qia.cap.max_inline_data;
    }
    if (!r->qp) {
        fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_create_qp_ex(dev='%s', port=1, gid=%d) failed (errno=%d)\n",
                dev_name, gid_idx, errno);
        return -7;
    }
    r->qpx = ibv_qp_to_qp_ex(r->qp);

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(r->qp, &attr,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
        fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_modify_qp(INIT, dev='%s', port=1, gid=%d) failed (errno=%d)\n",
                dev_name, gid_idx, errno);
        return -8;
    }

    int eff_gid = (gid_idx >= 0) ? gid_idx : auto_detect_rocev2_ipv4_gid(r->ctx, dev_name, 1);
    if (eff_gid < 0) {
        fprintf(stderr, "[WenFeng Ring4] ERROR: failed to select RoCEv2 GID (dev='%s', port=1, gid=%d, errno=%d)\n",
                dev_name, eff_gid, errno);
        return -9;
    }
    r->gid_idx = eff_gid;
    union ibv_gid gid;
    if (ibv_query_gid(r->ctx, 1, eff_gid, &gid) != 0) {
        fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_query_gid(dev='%s', port=1, gid=%d) failed (errno=%d) -- check --gid / RoCEv2 IP config\n",
                dev_name, eff_gid, errno);
        return -9;
    }
    r->local_info.qpn = r->qp->qp_num;
    r->local_info.psn = 0;
    r->local_info.rkey = r->mr->rkey;
    r->local_info.vaddr = (uint64_t)(uintptr_t)slab;
    memcpy(r->local_info.gid, gid.raw, 16);
    return 0;
}

static void destroy_rails(RailLink next_r[2], RailLink prev_r[2]) {
    RailLink* all[4] = { &next_r[0], &next_r[1], &prev_r[0], &prev_r[1] };
    /* Pass 1: destroy all QPs, CQs, parent domains, and TDs before freeing any shared MR/PD/ctx */
    for (int i = 0; i < 4; ++i) {
        if (all[i]->qp)        { ibv_destroy_qp(all[i]->qp);        all[i]->qp = NULL; }
        if (all[i]->cq)        { ibv_destroy_cq(all[i]->cq);        all[i]->cq = NULL; }
        if (all[i]->parent_pd) { ibv_dealloc_pd(all[i]->parent_pd); all[i]->parent_pd = NULL; }
        if (all[i]->td)        { ibv_dealloc_td(all[i]->td);        all[i]->td = NULL; }
    }
    /* Pass 2: deregister MRs, dealloc base PDs, and close device contexts on owners only */
    for (int i = 0; i < 4; ++i) {
        if (all[i]->owns_device_res) {
            if (all[i]->mr)      { ibv_dereg_mr(all[i]->mr);        all[i]->mr = NULL; }
            if (all[i]->base_pd) { ibv_dealloc_pd(all[i]->base_pd); all[i]->base_pd = NULL; }
            if (all[i]->ctx)     { ibv_close_device(all[i]->ctx);   all[i]->ctx = NULL; }
        }
    }
}

static int init_all_rails(
    RailLink next_r[2], RailLink prev_r[2],
    const char* next0, const char* next1, const char* prev0, const char* prev1,
    void* slab, size_t slab_bytes, int gid_idx, int* out_unique_hcas
) {
    memset(next_r, 0, 2 * sizeof(RailLink));
    memset(prev_r, 0, 2 * sizeof(RailLink));
    RailLink* seen[4] = { &next_r[0], &next_r[1], &prev_r[0], &prev_r[1] };
    if (init_rail(&next_r[0], next0, slab, slab_bytes, gid_idx, seen, 0) != 0 ||
        init_rail(&next_r[1], next1, slab, slab_bytes, gid_idx, seen, 1) != 0 ||
        init_rail(&prev_r[0], prev0, slab, slab_bytes, gid_idx, seen, 2) != 0 ||
        init_rail(&prev_r[1], prev1, slab, slab_bytes, gid_idx, seen, 3) != 0) {
        destroy_rails(next_r, prev_r);
        return -1;
    }
    if (out_unique_hcas) {
        *out_unique_hcas = next_r[0].owns_device_res + next_r[1].owns_device_res +
                           prev_r[0].owns_device_res + prev_r[1].owns_device_res;
    }
    return 0;
}

static int connect_rail(RailLink* r, const QpWireInfo* rem, int gid_idx, const RoceLinkConfig* cfg) {
    int eff_gid = (r->gid_idx >= 0) ? r->gid_idx : ((gid_idx >= 0) ? gid_idx : 3);
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = resolve_path_mtu(cfg->mtu_bytes, r->active_mtu);
    attr.dest_qp_num = rem->qpn;
    attr.rq_psn = rem->psn;
    attr.max_dest_rd_atomic = 4;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.sl = (uint8_t)cfg->sl;
    memcpy(attr.ah_attr.grh.dgid.raw, rem->gid, 16);
    attr.ah_attr.grh.sgid_index = (uint8_t)eff_gid;
    attr.ah_attr.grh.traffic_class = (uint8_t)cfg->traffic_class;
    attr.ah_attr.grh.hop_limit = (uint8_t)cfg->hop_limit;
    if (ibv_modify_qp(r->qp, &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
        fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_modify_qp(RTR, dev='%s', port=1, gid=%d, dest_qpn=%u) failed (errno=%d) -- check RoCEv2 GID / MTU 9000 / cable wiring!\n",
                r->dev_name, eff_gid, rem->qpn, errno);
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.sq_psn = r->local_info.psn;
    attr.timeout = (uint8_t)cfg->timeout;
    attr.retry_cnt = (uint8_t)cfg->retry_cnt;
    attr.rnr_retry = (uint8_t)cfg->rnr_retry;
    attr.max_rd_atomic = 4;
    if (ibv_modify_qp(r->qp, &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
        fprintf(stderr, "[WenFeng Ring4] ERROR: ibv_modify_qp(RTS, dev='%s', port=1, gid=%d, dest_qpn=%u) failed (errno=%d)\n",
                r->dev_name, eff_gid, rem->qpn, errno);
        return -2;
    }

    r->remote_rkey = rem->rkey;
    r->remote_vaddr = rem->vaddr;
    return 0;
}

/* Chained Single-Doorbell RDMA WRITE + trailing 8B inline epoch flag in ONE ibv_wr_complete()!
 * Supports both single-WR SGE DMA and multi-WR pure-inline BlueFlame chunking.
 * Exact WR counting guarantees zero SQ overflow; caller controls signaling cadence for 4-slot FIFO safety. */
static int post_write_and_flag_opt(
    RailLink* r, uint8_t* slab,
    size_t local_off, size_t remote_off, size_t payload_bytes,
    size_t flag_off, uint64_t* local_flag_ptr, uint64_t epoch,
    int force_signaled, int force_inline_chunks, int* out_signaled
) {
    uint32_t n_wrs = 1; /* trailing flag WR */
    size_t inline_step = 0;
    int do_inline_chunks = (payload_bytes > 0 && force_inline_chunks && r->max_inline >= 512 && payload_bytes <= 8192);
    if (do_inline_chunks) {
        inline_step = (size_t)r->max_inline & ~63ULL;
        if (inline_step < 256) inline_step = 256;
        n_wrs += (uint32_t)((payload_bytes + inline_step - 1) / inline_step);
    } else if (payload_bytes > 0) {
        n_wrs += 1;
    }

    int sig = force_signaled;
    if (!sig) {
        r->unsignaled += n_wrs;
        if (r->unsignaled >= 64) {
            sig = 1;
            r->unsignaled = 0;
        }
    } else {
        r->unsignaled = 0;
    }
    if (out_signaled) *out_signaled = sig;
    *local_flag_ptr = epoch;
    ibv_wr_start(r->qpx);
    if (payload_bytes > 0) {
        if (do_inline_chunks) {
            size_t off = 0;
            while (off < payload_bytes) {
                size_t chunk = payload_bytes - off;
                if (chunk > inline_step) chunk = inline_step;
                r->qpx->wr_id = epoch;
                r->qpx->wr_flags = IBV_SEND_INLINE;
                ibv_wr_rdma_write(r->qpx, r->remote_rkey, r->remote_vaddr + remote_off + off);
                ibv_wr_set_inline_data(r->qpx, slab + local_off + off, chunk);
                off += chunk;
            }
        } else {
            r->qpx->wr_id = epoch;
            r->qpx->wr_flags = ((int)payload_bytes <= r->max_inline) ? IBV_SEND_INLINE : 0;
            ibv_wr_rdma_write(r->qpx, r->remote_rkey, r->remote_vaddr + remote_off);
            if ((int)payload_bytes <= r->max_inline) {
                ibv_wr_set_inline_data(r->qpx, slab + local_off, payload_bytes);
            } else {
                ibv_wr_set_sge(r->qpx, r->mr->lkey, (uintptr_t)(slab + local_off), (uint32_t)payload_bytes);
            }
        }
    }
    /* Chained 8B inline epoch flag inside the SAME BlueFlame doorbell! */
    r->qpx->wr_id = epoch | (1ULL << 62);
    r->qpx->wr_flags = (sig ? IBV_SEND_SIGNALED : 0) | IBV_SEND_INLINE;
    ibv_wr_rdma_write(r->qpx, r->remote_rkey, r->remote_vaddr + flag_off);
    ibv_wr_set_inline_data(r->qpx, local_flag_ptr, sizeof(uint64_t));
    return ibv_wr_complete(r->qpx);
}

static int post_write_and_flag(
    RailLink* r, uint8_t* slab,
    size_t local_off, size_t remote_off, size_t payload_bytes,
    size_t flag_off, uint64_t* local_flag_ptr, uint64_t epoch
) {
    return post_write_and_flag_opt(r, slab, local_off, remote_off, payload_bytes, flag_off, local_flag_ptr, epoch, 1, 0, NULL);
}

/* Single-Doorbell Dual RDMA WRITE + trailing 8B inline epoch flag (strict RC FIFO ordering).
 * Pipelines two disjoint RDMA writes (e.g. All-to-All 1-hop direct + 2-hop opp staging) in ONE RTT! */
static int post_dual_write_and_flag(
    RailLink* r, uint8_t* slab,
    size_t local_off1, size_t remote_off1, size_t bytes1,
    size_t local_off2, size_t remote_off2, size_t bytes2,
    size_t flag_off, uint64_t* local_flag_ptr, uint64_t epoch
) {
    r->unsignaled = 0;
    *local_flag_ptr = epoch;
    ibv_wr_start(r->qpx);
    if (bytes1 > 0) {
        r->qpx->wr_id = epoch;
        r->qpx->wr_flags = ((int)bytes1 <= r->max_inline) ? IBV_SEND_INLINE : 0;
        ibv_wr_rdma_write(r->qpx, r->remote_rkey, r->remote_vaddr + remote_off1);
        if ((int)bytes1 <= r->max_inline) {
            ibv_wr_set_inline_data(r->qpx, slab + local_off1, bytes1);
        } else {
            ibv_wr_set_sge(r->qpx, r->mr->lkey, (uintptr_t)(slab + local_off1), (uint32_t)bytes1);
        }
    }
    if (bytes2 > 0) {
        r->qpx->wr_id = epoch;
        r->qpx->wr_flags = ((int)bytes2 <= r->max_inline) ? IBV_SEND_INLINE : 0;
        ibv_wr_rdma_write(r->qpx, r->remote_rkey, r->remote_vaddr + remote_off2);
        if ((int)bytes2 <= r->max_inline) {
            ibv_wr_set_inline_data(r->qpx, slab + local_off2, bytes2);
        } else {
            ibv_wr_set_sge(r->qpx, r->mr->lkey, (uintptr_t)(slab + local_off2), (uint32_t)bytes2);
        }
    }
    r->qpx->wr_id = epoch | (1ULL << 62);
    r->qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    ibv_wr_rdma_write(r->qpx, r->remote_rkey, r->remote_vaddr + flag_off);
    ibv_wr_set_inline_data(r->qpx, local_flag_ptr, sizeof(uint64_t));
    return ibv_wr_complete(r->qpx);
}

/* One-line fault diagnostics for the
 * CMD/collective channel. Every -2/-3 return used to be silent, so intermittent head
 * FATALs (bcast_cmd rc=-2) and worker exits (recv cmd rc=-3) could not be root-caused.
 * These failure paths are terminal for the caller (ring4_latch_fault + error return), so
 * unbounded logging is safe and the normal (success) path pays nothing. Complements —
 * does not replace — the ring4_latch_fault CAS latch (first fault code wins);
 * rule at every -2/-3 site: ring4_fault_log BEFORE ring4_latch_fault. */
static void ring4_fault_log(int rank, const char* site, uint64_t ep, const RailLink* r, int rc) {
    fprintf(stderr,
            "[WenFeng Ring4 FAULT] rank=%d site=%s ep=%llu dev=%s qp_state=%d rc=%d errno=%d(%s)\n",
            rank, site, (unsigned long long)ep, r ? r->dev_name : "?",
            (r && r->qp) ? (int)r->qp->state : -1, rc, errno, strerror(errno));
}

static int drain_one_cq(RailLink* r) {
    struct ibv_wc wc;
    double deadline = 0.0;
    uint32_t spins = 0;
    int n;
    while ((n = ibv_poll_cq(r->cq, 1, &wc)) == 0) {
        if ((++spins & 4095u) == 0) {
            if (deadline == 0.0) deadline = now_us() + 5000000.0;
            else if (now_us() > deadline) {
                /* Fault diagnostics: CQ drain timeout was silent; log device + QP state
                 * so intermittent head FATALs (bcast_cmd rc=-2) can be root-caused. */
                fprintf(stderr, "[WenFeng Ring4 FAULT] drain_one_cq TIMEOUT 5s dev=%s qp_state=%d\n",
                        r->dev_name, r->qp ? (int)r->qp->state : -1);
                return -1;
            }
        }
    }
    if (n < 0 || wc.status != IBV_WC_SUCCESS) {
        /* Fault diagnostics: capture WC error detail (status/opcode/vendor_err/wr_id)
         * that previously vanished with the bare -2 return. Covers all call sites
         * (in-function change); error paths only, hot path untouched. */
        fprintf(stderr,
                "[WenFeng Ring4 FAULT] drain_one_cq WC error dev=%s qp_state=%d n=%d status=%d opcode=%d vendor_err=0x%x wr_id=0x%llx qp_num=%u\n",
                r->dev_name, r->qp ? (int)r->qp->state : -1, n,
                (int)wc.status, (int)wc.opcode, wc.vendor_err,
                (unsigned long long)wc.wr_id, wc.qp_num);
        return -2;
    }
    return 0;
}

static int wait_flag(volatile uint64_t* flag_ptr, uint64_t epoch) {
    double deadline = 0.0;
    uint32_t spins = 0;
    while (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) < epoch) {
        if ((++spins & 4095u) == 0) {
            if (deadline == 0.0) deadline = now_us() + 5000000.0;
            else if (now_us() > deadline) return -1;
        }
    }
    return 0;
}

/* Dual-Rail Bidirectional Ring4 AllReduce (simultaneous CW on next[0,1] + CCW on prev[0,1]):
 *  - Splits buffer into 4 quadrants [Q0, Q1, Q2, Q3] (each Q = N/4 floats),
 *    runs 2-hop bidirectional Reduce-Scatter + AllGather across both 200GbE rails!
 *  - For tiny/medium vectors (10K/80K/320K), uses 2-rail striped 3-step Ring RS+AG
 *    simultaneously over rail0 (first half) & rail1 (second half) = 400Gbps full duplex!
 */
static int ring4_allreduce_f32(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t nbytes,
    size_t data_off, size_t rx_off, size_t flag_base, uint64_t* epoch_io
) {
    /* 4-rank Ring Reduce-Scatter (3 steps) + AllGather (3 steps), striped 50/50 across 2x200G rails! */
    const size_t chunk = nbytes / 4;
    const size_t half0 = (chunk / 2) & ~63ULL;
    const size_t half1 = chunk - half0;
    volatile uint64_t* rx_flags = (volatile uint64_t*)(slab + flag_base);
    uint64_t* tx_flags = (uint64_t*)(slab + flag_base + 256);
    float* data = (float*)(slab + data_off);
    float* rx   = (float*)(slab + rx_off);

    /* Phase 1: Reduce-Scatter (3 steps CW on both rails in parallel) */
    for (int s = 0; s < 3; ++s) {
        uint64_t ep = ++(*epoch_io);
        int send_q = (rank - s + 4) & 3;
        int recv_q = (rank - s - 1 + 4) & 3;
        size_t s_off = data_off + (size_t)send_q * chunk;
        size_t r_off = rx_off   + (size_t)send_q * chunk; /* remote rx slot matches sent quadrant */
        if (post_write_and_flag(&next_r[0], slab, s_off, r_off, half0,
                                flag_base + 0, &tx_flags[0], ep) != 0) return -1;
        if (post_write_and_flag(&next_r[1], slab, s_off + half0, r_off + half0, half1,
                                flag_base + 8, &tx_flags[1], ep) != 0) return -2;
        if (wait_flag(&rx_flags[0], ep) != 0 || wait_flag(&rx_flags[1], ep) != 0) return -3;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0) return -4;

        /* Accumulate received quadrant `recv_q` into local `data` */
        size_t q_floats = chunk / sizeof(float);
        float* dst = data + (size_t)recv_q * q_floats;
        const float* src = rx + (size_t)recv_q * q_floats;
        for (size_t i = 0; i < q_floats; ++i) dst[i] += src[i];
    }

    /* Phase 2: AllGather (3 steps CW on both rails directly into remote `data`!) */
    for (int s = 0; s < 3; ++s) {
        uint64_t ep = ++(*epoch_io);
        int send_q = (rank + 1 - s + 4) & 3;
        size_t s_off = data_off + (size_t)send_q * chunk;
        if (post_write_and_flag(&next_r[0], slab, s_off, s_off, half0,
                                flag_base + 0, &tx_flags[0], ep) != 0) return -5;
        if (post_write_and_flag(&next_r[1], slab, s_off + half0, s_off + half0, half1,
                                flag_base + 8, &tx_flags[1], ep) != 0) return -6;
        if (wait_flag(&rx_flags[0], ep) != 0 || wait_flag(&rx_flags[1], ep) != 0) return -7;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0) return -8;
    }
    (void)prev_r;
    return 0;
}

/* True 4-HCA Bidirectional Full-Duplex Ring4 AllReduce (CW on next_r[0,1] + CCW on prev_r[0,1]!)
 * Splits buffer into 2 halves (H0 CW + H1 CCW), each running 3-step RS + 3-step AG over 2x200G rails
 * simultaneously -> utilizes ALL 4 ConnectX-7 HCAs (~40 GB/s wire bandwidth)! */
static inline uint16_t bf16_add_rn(uint16_t a, uint16_t b) {
    uint32_t ua = (uint32_t)a << 16;
    uint32_t ub = (uint32_t)b << 16;
    float fa, fb;
    memcpy(&fa, &ua, 4);
    memcpy(&fb, &ub, 4);
    float s = fa + fb;
    uint32_t us;
    memcpy(&us, &s, 4);
    uint32_t lsb = (us >> 16) & 1u;
    return (uint16_t)((us + 0x7FFFu + lsb) >> 16);
}

static void vec_add_f32_range(float* __restrict__ d, const float* __restrict__ s, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(d + i +  0, vaddq_f32(vld1q_f32(d + i +  0), vld1q_f32(s + i +  0)));
        vst1q_f32(d + i +  4, vaddq_f32(vld1q_f32(d + i +  4), vld1q_f32(s + i +  4)));
        vst1q_f32(d + i +  8, vaddq_f32(vld1q_f32(d + i +  8), vld1q_f32(s + i +  8)));
        vst1q_f32(d + i + 12, vaddq_f32(vld1q_f32(d + i + 12), vld1q_f32(s + i + 12)));
    }
#endif
    for (; i < n; ++i) d[i] += s[i];
}

static void vec_add_bf16_range(uint16_t* __restrict__ d, const uint16_t* __restrict__ s, size_t n) {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16)
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t da = vreinterpretq_bf16_u16(vld1q_u16(d + i));
        bfloat16x8_t sa = vreinterpretq_bf16_u16(vld1q_u16(s + i));
        float32x4_t r_lo = vaddq_f32(vcvt_f32_bf16(vget_low_bf16(da)), vcvt_f32_bf16(vget_low_bf16(sa)));
        float32x4_t r_hi = vaddq_f32(vcvt_high_f32_bf16(da), vcvt_high_f32_bf16(sa));
        bfloat16x8_t out = vcvt_high_bf16_f32(vcvt_bf16_f32(r_lo), r_hi);
        vst1q_u16(d + i, vreinterpretq_u16_bf16(out));
    }
#elif defined(__aarch64__)
    const uint32x4_t c_round = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_one   = vdupq_n_u32(1u);
    for (; i + 8 <= n; i += 8) {
        uint16x8_t da = vld1q_u16(d + i);
        uint16x8_t sa = vld1q_u16(s + i);
        uint32x4_t d_lo = vshll_n_u16(vget_low_u16(da), 16);
        uint32x4_t s_lo = vshll_n_u16(vget_low_u16(sa), 16);
        uint32x4_t d_hi = vshll_high_n_u16(da, 16);
        uint32x4_t s_hi = vshll_high_n_u16(sa, 16);
        uint32x4_t r_lo = vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(d_lo), vreinterpretq_f32_u32(s_lo)));
        uint32x4_t r_hi = vreinterpretq_u32_f32(vaddq_f32(vreinterpretq_f32_u32(d_hi), vreinterpretq_f32_u32(s_hi)));
        r_lo = vaddq_u32(r_lo, vaddq_u32(c_round, vandq_u32(vshrq_n_u32(r_lo, 16), c_one)));
        r_hi = vaddq_u32(r_hi, vaddq_u32(c_round, vandq_u32(vshrq_n_u32(r_hi, 16), c_one)));
        uint16x8_t out = vcombine_u16(vshrn_n_u32(r_lo, 16), vshrn_n_u32(r_hi, 16));
        vst1q_u16(d + i, out);
    }
#endif
    for (; i < n; ++i) d[i] = bf16_add_rn(d[i], s[i]);
}

/* 100% Rank-Invariant & Batch-Invariant Canonical 4-Way BF16 Reduction:
 * Computes bf16((f32(p0) + f32(p1)) + (f32(p2) + f32(p3))) in ONE single pass! */
static inline uint16_t bf16_add4_canon_rn(uint16_t a, uint16_t b, uint16_t c, uint16_t e) {
    uint32_t ua = (uint32_t)a << 16, ub = (uint32_t)b << 16, uc = (uint32_t)c << 16, ue = (uint32_t)e << 16;
    float fa, fb, fc, fe;
    memcpy(&fa, &ua, 4); memcpy(&fb, &ub, 4); memcpy(&fc, &uc, 4); memcpy(&fe, &ue, 4);
    float s = (fa + fb) + (fc + fe);
    uint32_t us;
    memcpy(&us, &s, 4);
    uint32_t lsb = (us >> 16) & 1u;
    return (uint16_t)((us + 0x7FFFu + lsb) >> 16);
}

static void vec_add4_bf16_canon(
    uint16_t* __restrict__ d,
    const uint16_t* __restrict__ p0, const uint16_t* __restrict__ p1,
    const uint16_t* __restrict__ p2, const uint16_t* __restrict__ p3, size_t n
) {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16)
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t v0 = vreinterpretq_bf16_u16(vld1q_u16(p0 + i));
        bfloat16x8_t v1 = vreinterpretq_bf16_u16(vld1q_u16(p1 + i));
        bfloat16x8_t v2 = vreinterpretq_bf16_u16(vld1q_u16(p2 + i));
        bfloat16x8_t v3 = vreinterpretq_bf16_u16(vld1q_u16(p3 + i));
        float32x4_t lo01 = vaddq_f32(vcvt_f32_bf16(vget_low_bf16(v0)), vcvt_f32_bf16(vget_low_bf16(v1)));
        float32x4_t lo23 = vaddq_f32(vcvt_f32_bf16(vget_low_bf16(v2)), vcvt_f32_bf16(vget_low_bf16(v3)));
        float32x4_t hi01 = vaddq_f32(vcvt_high_f32_bf16(v0), vcvt_high_f32_bf16(v1));
        float32x4_t hi23 = vaddq_f32(vcvt_high_f32_bf16(v2), vcvt_high_f32_bf16(v3));
        bfloat16x8_t out = vcvt_high_bf16_f32(vcvt_bf16_f32(vaddq_f32(lo01, lo23)), vaddq_f32(hi01, hi23));
        vst1q_u16(d + i, vreinterpretq_u16_bf16(out));
    }
#elif defined(__aarch64__)
    const uint32x4_t c_round = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_one   = vdupq_n_u32(1u);
    for (; i + 8 <= n; i += 8) {
        uint16x8_t v0 = vld1q_u16(p0 + i), v1 = vld1q_u16(p1 + i);
        uint16x8_t v2 = vld1q_u16(p2 + i), v3 = vld1q_u16(p3 + i);
        float32x4_t lo01 = vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16)),
                                     vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v1), 16)));
        float32x4_t lo23 = vaddq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v2), 16)),
                                     vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v3), 16)));
        float32x4_t hi01 = vaddq_f32(vreinterpretq_f32_u32(vshll_high_n_u16(v0, 16)),
                                     vreinterpretq_f32_u32(vshll_high_n_u16(v1, 16)));
        float32x4_t hi23 = vaddq_f32(vreinterpretq_f32_u32(vshll_high_n_u16(v2, 16)),
                                     vreinterpretq_f32_u32(vshll_high_n_u16(v3, 16)));
        uint32x4_t r_lo = vreinterpretq_u32_f32(vaddq_f32(lo01, lo23));
        uint32x4_t r_hi = vreinterpretq_u32_f32(vaddq_f32(hi01, hi23));
        r_lo = vaddq_u32(r_lo, vaddq_u32(c_round, vandq_u32(vshrq_n_u32(r_lo, 16), c_one)));
        r_hi = vaddq_u32(r_hi, vaddq_u32(c_round, vandq_u32(vshrq_n_u32(r_hi, 16), c_one)));
        vst1q_u16(d + i, vcombine_u16(vshrn_n_u32(r_lo, 16), vshrn_n_u32(r_hi, 16)));
    }
#endif
    for (; i < n; ++i) d[i] = bf16_add4_canon_rn(p0[i], p1[i], p2[i], p3[i]);
}

/* Lightweight 12-thread spin-assisted reduce pool (keeps 20-core Grace CPU hot between W2 bands!) */
#define RED_WORKERS 11
typedef struct {
    pthread_t th[RED_WORKERS];
    int started;
    volatile int stop;
    volatile uint64_t gen;
    volatile uint32_t done_cnt;
    volatile int sleepers;
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;
    uint8_t* d0; const uint8_t* s0; size_t n0;
    uint8_t* d1; const uint8_t* s1; size_t n1;
    const uint16_t* c0; const uint16_t* c1; const uint16_t* c2; const uint16_t* c3;
    int is_bf16;
} ReducePool;

static ReducePool g_red_pool = {
    .wake_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_cv = PTHREAD_COND_INITIALIZER,
};
static int g_red_pool_sessions = 0;
static pthread_mutex_t g_red_pool_mu = PTHREAD_MUTEX_INITIALIZER;

static void reduce_pool_exec_slice(int tid) {
    const int nt = RED_WORKERS + 1;
    const size_t n0 = g_red_pool.n0, n1 = g_red_pool.n1;
    size_t b0 = (n0 * (size_t)tid) / (size_t)nt;
    size_t e0 = (n0 * (size_t)(tid + 1)) / (size_t)nt;
    size_t b1 = (n1 * (size_t)tid) / (size_t)nt;
    size_t e1 = (n1 * (size_t)(tid + 1)) / (size_t)nt;
    if (g_red_pool.is_bf16 == 2) {
        b0 &= ~7ULL; if (tid + 1 < nt) e0 &= ~7ULL;
        if (e0 > b0) vec_add4_bf16_canon((uint16_t*)g_red_pool.d0 + b0,
                                         g_red_pool.c0 + b0, g_red_pool.c1 + b0,
                                         g_red_pool.c2 + b0, g_red_pool.c3 + b0, e0 - b0);
    } else if (g_red_pool.is_bf16) {
        b0 &= ~7ULL; if (tid + 1 < nt) e0 &= ~7ULL;
        b1 &= ~7ULL; if (tid + 1 < nt) e1 &= ~7ULL;
        if (e0 > b0) vec_add_bf16_range((uint16_t*)g_red_pool.d0 + b0, (const uint16_t*)g_red_pool.s0 + b0, e0 - b0);
        if (e1 > b1) vec_add_bf16_range((uint16_t*)g_red_pool.d1 + b1, (const uint16_t*)g_red_pool.s1 + b1, e1 - b1);
    } else {
        b0 &= ~15ULL; if (tid + 1 < nt) e0 &= ~15ULL;
        b1 &= ~15ULL; if (tid + 1 < nt) e1 &= ~15ULL;
        if (e0 > b0) vec_add_f32_range((float*)g_red_pool.d0 + b0, (const float*)g_red_pool.s0 + b0, e0 - b0);
        if (e1 > b1) vec_add_f32_range((float*)g_red_pool.d1 + b1, (const float*)g_red_pool.s1 + b1, e1 - b1);
    }
}

static void* reduce_worker_main(void* arg) {
    int tid = (int)(intptr_t)arg;
#ifdef __linux__
    /* Disjoint cores from hot loop (core 9), async RDMA worker (core 8),
     * Engram io_uring workers (cores 12..18), and PersistentEngramWorker (core 19)! */
    static const int kRedCores[11] = {1, 2, 3, 4, 6, 7, 10, 11, 5, 0, 1};
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    int c = (tid >= 1 && tid <= 11) ? kRedCores[tid - 1] : 1;
    if (nprocs > c) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(c, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
#endif
    uint64_t my_gen = 0;
    while (!__atomic_load_n(&g_red_pool.stop, __ATOMIC_ACQUIRE)) {
        uint64_t g = __atomic_load_n(&g_red_pool.gen, __ATOMIC_ACQUIRE);
        if (g == my_gen) {
            /* Short hot spin (~40 us) during active W2 bands, then park on condvar (0% idle CPU!) */
            for (int sp = 0; sp < 4096 && g == my_gen; ++sp) {
                g = __atomic_load_n(&g_red_pool.gen, __ATOMIC_ACQUIRE);
            }
            if (g == my_gen) {
                pthread_mutex_lock(&g_red_pool.wake_mu);
                __atomic_add_fetch(&g_red_pool.sleepers, 1, __ATOMIC_SEQ_CST);
                while ((g = __atomic_load_n(&g_red_pool.gen, __ATOMIC_SEQ_CST)) == my_gen &&
                       !__atomic_load_n(&g_red_pool.stop, __ATOMIC_SEQ_CST)) {
                    pthread_cond_wait(&g_red_pool.wake_cv, &g_red_pool.wake_mu);
                }
                __atomic_sub_fetch(&g_red_pool.sleepers, 1, __ATOMIC_SEQ_CST);
                pthread_mutex_unlock(&g_red_pool.wake_mu);
                if (__atomic_load_n(&g_red_pool.stop, __ATOMIC_ACQUIRE)) break;
                if (g == my_gen) continue;
            }
        }
        if (__atomic_load_n(&g_red_pool.stop, __ATOMIC_ACQUIRE)) break;
        my_gen = g;
        reduce_pool_exec_slice(tid);
        __atomic_add_fetch(&g_red_pool.done_cnt, 1u, __ATOMIC_RELEASE);
    }
    return NULL;
}

static inline void reduce_pool_kick(void) {
    __atomic_add_fetch(&g_red_pool.gen, 1ULL, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&g_red_pool.sleepers, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&g_red_pool.wake_mu);
        pthread_cond_broadcast(&g_red_pool.wake_cv);
        pthread_mutex_unlock(&g_red_pool.wake_mu);
    }
}

static void reduce_pool_ensure(void) {
    if (__atomic_load_n(&g_red_pool.started, __ATOMIC_ACQUIRE)) return;
    pthread_mutex_lock(&g_red_pool_mu);
    if (!__atomic_load_n(&g_red_pool.started, __ATOMIC_ACQUIRE)) {
        g_red_pool.stop = 0;
        g_red_pool.gen = 0;
        for (int i = 0; i < RED_WORKERS; ++i) {
            pthread_create(&g_red_pool.th[i], NULL, reduce_worker_main, (void*)(intptr_t)(i + 1));
        }
        __atomic_store_n(&g_red_pool.started, 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&g_red_pool_mu);
}

static void reduce_pool_shutdown_if_unused(void) {
    pthread_mutex_lock(&g_red_pool_mu);
    if (g_red_pool_sessions > 0) g_red_pool_sessions--;
    if (g_red_pool_sessions == 0 && __atomic_load_n(&g_red_pool.started, __ATOMIC_ACQUIRE)) {
        pthread_mutex_lock(&g_red_pool.wake_mu);
        __atomic_store_n(&g_red_pool.stop, 1, __ATOMIC_SEQ_CST);
        __atomic_add_fetch(&g_red_pool.gen, 1ULL, __ATOMIC_SEQ_CST);
        pthread_cond_broadcast(&g_red_pool.wake_cv);
        pthread_mutex_unlock(&g_red_pool.wake_mu);
        for (int i = 0; i < RED_WORKERS; ++i) {
            pthread_join(g_red_pool.th[i], NULL);
        }
        __atomic_store_n(&g_red_pool.started, 0, __ATOMIC_RELEASE);
        g_red_pool.stop = 0;
    }
    pthread_mutex_unlock(&g_red_pool_mu);
}

static void reduce_dual_parallel(
    uint8_t* d0, const uint8_t* s0, size_t bytes0,
    uint8_t* d1, const uint8_t* s1, size_t bytes1, int is_bf16
) {
    const size_t n0 = is_bf16 ? (bytes0 >> 1) : (bytes0 >> 2);
    const size_t n1 = is_bf16 ? (bytes1 >> 1) : (bytes1 >> 2);
    if (bytes0 + bytes1 < 49152ULL) {
        if (is_bf16) {
            vec_add_bf16_range((uint16_t*)d0, (const uint16_t*)s0, n0);
            vec_add_bf16_range((uint16_t*)d1, (const uint16_t*)s1, n1);
        } else {
            vec_add_f32_range((float*)d0, (const float*)s0, n0);
            vec_add_f32_range((float*)d1, (const float*)s1, n1);
        }
        return;
    }
    reduce_pool_ensure();
    g_red_pool.d0 = d0; g_red_pool.s0 = s0; g_red_pool.n0 = n0;
    g_red_pool.d1 = d1; g_red_pool.s1 = s1; g_red_pool.n1 = n1;
    g_red_pool.is_bf16 = is_bf16;
    __atomic_store_n(&g_red_pool.done_cnt, 0u, __ATOMIC_RELAXED);
    reduce_pool_kick();
    reduce_pool_exec_slice(0);
    while (__atomic_load_n(&g_red_pool.done_cnt, __ATOMIC_ACQUIRE) < (uint32_t)RED_WORKERS) {}
}

static void reduce4_bf16_canon_parallel(
    uint16_t* dst, const uint16_t* p0, const uint16_t* p1,
    const uint16_t* p2, const uint16_t* p3, size_t n_elems
) {
    if (n_elems < 32768ULL) {
        vec_add4_bf16_canon(dst, p0, p1, p2, p3, n_elems);
        return;
    }
    reduce_pool_ensure();
    g_red_pool.d0 = (uint8_t*)dst; g_red_pool.n0 = n_elems; g_red_pool.n1 = 0;
    g_red_pool.c0 = p0; g_red_pool.c1 = p1; g_red_pool.c2 = p2; g_red_pool.c3 = p3;
    g_red_pool.is_bf16 = 2;
    __atomic_store_n(&g_red_pool.done_cnt, 0u, __ATOMIC_RELAXED);
    reduce_pool_kick();
    reduce_pool_exec_slice(0);
    while (__atomic_load_n(&g_red_pool.done_cnt, __ATOMIC_ACQUIRE) < (uint32_t)RED_WORKERS) {}
}

static int ring4_allreduce_bidir_4hca(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t pad_bytes,
    size_t data_off, size_t rx_off, size_t flag_base, uint64_t* epoch_io, int is_bf16
) {
    /* pad_bytes MUST be a multiple of 1024 bytes! */
    const size_t H0 = (pad_bytes / 2) & ~511ULL;
    const size_t H1 = pad_bytes - H0;
    const size_t q0 = H0 / 4, h0a = (q0 / 2) & ~63ULL, h0b = q0 - h0a;
    const size_t q1 = H1 / 4, h1a = (q1 / 2) & ~63ULL, h1b = q1 - h1a;

    volatile uint64_t* rx_f = (volatile uint64_t*)(slab + flag_base + 128);
    uint64_t* tx_f = (uint64_t*)(slab + flag_base + 384);
    int sig_n0 = 0, sig_n1 = 0, sig_p0 = 0, sig_p1 = 0;

    /* Phase 1: Simultaneous CW + CCW Reduce-Scatter (3 steps, all 4 HCAs active!)
     * When pad_bytes >= 512 KiB (q0 >= 64 KiB), pipeline each step in 2 slices so 12-thread NEON BF16
     * reduction of slice 0 overlaps 100% behind 4-HCA CX-7 RDMA wire transfer of slice 1! */
    if (pad_bytes >= 524288ULL) {
        const size_t s0[2] = { (q0 / 2) & ~127ULL, q0 - ((q0 / 2) & ~127ULL) };
        const size_t s1[2] = { (q1 / 2) & ~127ULL, q1 - ((q1 / 2) & ~127ULL) };
        const size_t o0 = s0[0], o1 = s1[0];
        const size_t a0 = (s0[0] / 2) & ~63ULL, b0 = s0[0] - a0;
        const size_t c0 = (s1[0] / 2) & ~63ULL, d0 = s1[0] - c0;
        const size_t a1 = (s0[1] / 2) & ~63ULL, b1 = s0[1] - a1;
        const size_t c1 = (s1[1] / 2) & ~63ULL, d1 = s1[1] - c1;
        for (int s = 0; s < 3; ++s) {
            int cw_sq  = (rank - s + 4) & 3;
            int cw_rq  = (rank - s - 1 + 4) & 3;
            int ccw_sq = (rank + s) & 3;
            int ccw_rq = (rank + s + 1) & 3;

            size_t cw_sb  = data_off + (size_t)cw_sq * q0;
            size_t cw_rb  = rx_off   + (size_t)cw_sq * q0;
            size_t ccw_sb = data_off + H0 + (size_t)ccw_sq * q1;
            size_t ccw_rb = rx_off   + H0 + (size_t)ccw_sq * q1;

            int sn0 = 0, sn1 = 0, sp0 = 0, sp1 = 0;
            uint64_t ep0 = ++(*epoch_io);
            if (post_write_and_flag_opt(&next_r[0], slab, cw_sb,      cw_rb,      a0, flag_base + 128, &tx_f[0], ep0, 0, 0, &sn0) != 0) return -1;
            if (post_write_and_flag_opt(&next_r[1], slab, cw_sb + a0, cw_rb + a0, b0, flag_base + 136, &tx_f[1], ep0, 0, 0, &sn1) != 0) return -2;
            if (post_write_and_flag_opt(&prev_r[0], slab, ccw_sb,      ccw_rb,      c0, flag_base + 144, &tx_f[2], ep0, 0, 0, &sp0) != 0) return -3;
            if (post_write_and_flag_opt(&prev_r[1], slab, ccw_sb + c0, ccw_rb + c0, d0, flag_base + 152, &tx_f[3], ep0, 0, 0, &sp1) != 0) return -4;
            sig_n0 += sn0; sig_n1 += sn1; sig_p0 += sp0; sig_p1 += sp1;

            if (wait_flag(&rx_f[0], ep0) != 0 || wait_flag(&rx_f[1], ep0) != 0 ||
                wait_flag(&rx_f[2], ep0) != 0 || wait_flag(&rx_f[3], ep0) != 0) return -5;

            /* Immediately launch slice 1 BEFORE reducing slice 0 (overlaps CPU reduce behind RDMA!) */
            uint64_t ep1 = ++(*epoch_io);
            int fsig_p1 = (s == 2) ? 1 : 0;
            if (post_write_and_flag_opt(&next_r[0], slab, cw_sb + o0,      cw_rb + o0,      a1, flag_base + 128, &tx_f[0], ep1, fsig_p1, 0, &sn0) != 0) return -1;
            if (post_write_and_flag_opt(&next_r[1], slab, cw_sb + o0 + a1, cw_rb + o0 + a1, b1, flag_base + 136, &tx_f[1], ep1, fsig_p1, 0, &sn1) != 0) return -2;
            if (post_write_and_flag_opt(&prev_r[0], slab, ccw_sb + o1,      ccw_rb + o1,      c1, flag_base + 144, &tx_f[2], ep1, fsig_p1, 0, &sp0) != 0) return -3;
            if (post_write_and_flag_opt(&prev_r[1], slab, ccw_sb + o1 + c1, ccw_rb + o1 + c1, d1, flag_base + 152, &tx_f[3], ep1, fsig_p1, 0, &sp1) != 0) return -4;
            sig_n0 += sn0; sig_n1 += sn1; sig_p0 += sp0; sig_p1 += sp1;

            size_t dst0 = data_off + (size_t)cw_rq * q0;
            size_t src0 = rx_off   + (size_t)cw_rq * q0;
            size_t dst1 = data_off + H0 + (size_t)ccw_rq * q1;
            size_t src1 = rx_off   + H0 + (size_t)ccw_rq * q1;
            reduce_dual_parallel(slab + dst0, slab + src0, s0[0], slab + dst1, slab + src1, s1[0], is_bf16);

            if (wait_flag(&rx_f[0], ep1) != 0 || wait_flag(&rx_f[1], ep1) != 0 ||
                wait_flag(&rx_f[2], ep1) != 0 || wait_flag(&rx_f[3], ep1) != 0) return -5;
            reduce_dual_parallel(slab + dst0 + o0, slab + src0 + o0, s0[1],
                                 slab + dst1 + o1, slab + src1 + o1, s1[1], is_bf16);
        }
    } else {
        for (int s = 0; s < 3; ++s) {
            uint64_t ep = ++(*epoch_io);
            int cw_sq  = (rank - s + 4) & 3;
            int cw_rq  = (rank - s - 1 + 4) & 3;
            int ccw_sq = (rank + s) & 3;
            int ccw_rq = (rank + s + 1) & 3;

            size_t cw_s  = data_off + (size_t)cw_sq * q0;
            size_t cw_r  = rx_off   + (size_t)cw_sq * q0;
            size_t ccw_s = data_off + H0 + (size_t)ccw_sq * q1;
            size_t ccw_r = rx_off   + H0 + (size_t)ccw_sq * q1;

            int sn0 = 0, sn1 = 0, sp0 = 0, sp1 = 0;
            int fsig_p1 = (s == 2) ? 1 : 0;
            if (post_write_and_flag_opt(&next_r[0], slab, cw_s,       cw_r,       h0a, flag_base + 128, &tx_f[0], ep, fsig_p1, 0, &sn0) != 0) return -1;
            if (post_write_and_flag_opt(&next_r[1], slab, cw_s + h0a, cw_r + h0a, h0b, flag_base + 136, &tx_f[1], ep, fsig_p1, 0, &sn1) != 0) return -2;
            if (post_write_and_flag_opt(&prev_r[0], slab, ccw_s,       ccw_r,       h1a, flag_base + 144, &tx_f[2], ep, fsig_p1, 0, &sp0) != 0) return -3;
            if (post_write_and_flag_opt(&prev_r[1], slab, ccw_s + h1a, ccw_r + h1a, h1b, flag_base + 152, &tx_f[3], ep, fsig_p1, 0, &sp1) != 0) return -4;
            sig_n0 += sn0; sig_n1 += sn1; sig_p0 += sp0; sig_p1 += sp1;

            if (wait_flag(&rx_f[0], ep) != 0 || wait_flag(&rx_f[1], ep) != 0 ||
                wait_flag(&rx_f[2], ep) != 0 || wait_flag(&rx_f[3], ep) != 0) return -5;

            size_t dst0_off = data_off + (size_t)cw_rq * q0;
            size_t src0_off = rx_off   + (size_t)cw_rq * q0;
            size_t dst1_off = data_off + H0 + (size_t)ccw_rq * q1;
            size_t src1_off = rx_off   + H0 + (size_t)ccw_rq * q1;
            reduce_dual_parallel(slab + dst0_off, slab + src0_off, q0,
                                 slab + dst1_off, slab + src1_off, q1, is_bf16);
        }
    }
    /* Fence Phase-1 TX CQs before Phase-2 in-place AllGather writes into data_off! */
    while (sig_n0 > 0) { if (drain_one_cq(&next_r[0]) != 0) return -6; sig_n0--; }
    while (sig_n1 > 0) { if (drain_one_cq(&next_r[1]) != 0) return -6; sig_n1--; }
    while (sig_p0 > 0) { if (drain_one_cq(&prev_r[0]) != 0) return -6; sig_p0--; }
    while (sig_p1 > 0) { if (drain_one_cq(&prev_r[1]) != 0) return -6; sig_p1--; }

    /* Phase 2: Simultaneous CW + CCW AllGather (3 steps, signal ONLY final step -> RC FIFO fences all TX!) */
    for (int s = 0; s < 3; ++s) {
        uint64_t ep = ++(*epoch_io);
        int cw_sq  = (rank + 1 - s + 4) & 3;
        int ccw_sq = (rank - 1 + s + 4) & 3;
        size_t cw_s  = data_off + (size_t)cw_sq * q0;
        size_t ccw_s = data_off + H0 + (size_t)ccw_sq * q1;
        int fsig = (s == 2) ? 1 : 0;
        int sn0 = 0, sn1 = 0, sp0 = 0, sp1 = 0;

        if (post_write_and_flag_opt(&next_r[0], slab, cw_s,       cw_s,       h0a, flag_base + 128, &tx_f[0], ep, fsig, 0, &sn0) != 0) return -7;
        if (post_write_and_flag_opt(&next_r[1], slab, cw_s + h0a, cw_s + h0a, h0b, flag_base + 136, &tx_f[1], ep, fsig, 0, &sn1) != 0) return -8;
        if (post_write_and_flag_opt(&prev_r[0], slab, ccw_s,       ccw_s,       h1a, flag_base + 144, &tx_f[2], ep, fsig, 0, &sp0) != 0) return -9;
        if (post_write_and_flag_opt(&prev_r[1], slab, ccw_s + h1a, ccw_s + h1a, h1b, flag_base + 152, &tx_f[3], ep, fsig, 0, &sp1) != 0) return -10;
        sig_n0 += sn0; sig_n1 += sn1; sig_p0 += sp0; sig_p1 += sp1;

        if (wait_flag(&rx_f[0], ep) != 0 || wait_flag(&rx_f[1], ep) != 0 ||
            wait_flag(&rx_f[2], ep) != 0 || wait_flag(&rx_f[3], ep) != 0) return -11;
    }
    while (sig_n0-- > 0) if (drain_one_cq(&next_r[0]) != 0) return -12;
    while (sig_n1-- > 0) if (drain_one_cq(&next_r[1]) != 0) return -12;
    while (sig_p0-- > 0) if (drain_one_cq(&prev_r[0]) != 0) return -12;
    while (sig_p1-- > 0) if (drain_one_cq(&prev_r[1]) != 0) return -12;
    return 0;
}

/* Size-Adaptive Full-Duplex 4-HCA In-Place AllGather:
 * Rank r owns [base + r*chunk_bytes, base + (r+1)*chunk_bytes).
 *   - chunk_bytes < 8 MiB (e.g. 4.3 MiB kv_ag overlapping GPU wqb): 3-step 4-rail bidir (smaller per-step DMA bursts
 *     -> zero LPDDR5X contention with concurrent GPU wqb, verified -16 ms faster on kv_ovl!).
 *   - chunk_bytes >= 8 MiB (e.g. 22 MiB moe_ag): 2-hop per-rail early-relay (cuts 3 serial ring barriers -> 2 steps
 *     and 12 CQ drains -> 8 CQ drains, verified -17.5 ms faster on moe_ovl!). */
/* Receiver-Ready (RTR) 2-neighbor inline RDMA barrier (~2 us):
 * Guarantees both CW and CCW neighbors have entered the collective (and finished
 * all prior GPU reads of DATA_OFF / RX_OFF) before any one-sided RDMA WRITE lands! */
static inline int ring4_rtr_sync_2way(
    RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t flag_base, uint64_t* epoch_io
) {
    const uint64_t ep = ++(*epoch_io);
    volatile uint64_t* rx_rtr = (volatile uint64_t*)(slab + flag_base + 192);
    uint64_t* tx_rtr = (uint64_t*)(slab + flag_base + 448);
    if (post_write_and_flag(&next_r[0], slab, 0, 0, 0, flag_base + 192, &tx_rtr[0], ep) != 0) return -91;
    if (post_write_and_flag(&prev_r[0], slab, 0, 0, 0, flag_base + 200, &tx_rtr[1], ep) != 0) return -92;
    if (wait_flag(&rx_rtr[0], ep) != 0 || wait_flag(&rx_rtr[1], ep) != 0) return -93;
    if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&prev_r[0]) != 0) return -94;
    return 0;
}

static int ring4_allgather_chunk_bidir_4hca(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t chunk_bytes,
    size_t data_off, size_t flag_base, uint64_t* epoch_io
) {
    /* chunk_bytes MUST be a multiple of 256 bytes */
    if (ring4_rtr_sync_2way(next_r, prev_r, slab, flag_base, epoch_io) != 0) return -90;
    volatile uint64_t* rx_f = (volatile uint64_t*)(slab + flag_base + 128);
    uint64_t* tx_f = (uint64_t*)(slab + flag_base + 384);

    if (chunk_bytes < (8ULL << 20)) {
        const size_t dir_bytes = (chunk_bytes / 2) & ~127ULL;
        const size_t dir1_bytes = chunk_bytes - dir_bytes;
        const size_t r0_cw  = (dir_bytes / 2) & ~63ULL,  r1_cw  = dir_bytes - r0_cw;
        const size_t r0_ccw = (dir1_bytes / 2) & ~63ULL, r1_ccw = dir1_bytes - r0_ccw;
        for (int s = 0; s < 3; ++s) {
            const uint64_t ep = ++(*epoch_io);
            const int cw_q  = (rank - s + 4) & 3;
            const int ccw_q = (rank + s) & 3;
            const size_t cw_off  = data_off + (size_t)cw_q * chunk_bytes;
            const size_t ccw_off = data_off + (size_t)ccw_q * chunk_bytes + dir_bytes;
            if (post_write_and_flag(&next_r[0], slab, cw_off,         cw_off,         r0_cw,  flag_base + 128, &tx_f[0], ep) != 0) return -1;
            if (post_write_and_flag(&next_r[1], slab, cw_off + r0_cw, cw_off + r0_cw, r1_cw,  flag_base + 136, &tx_f[1], ep) != 0) return -2;
            if (post_write_and_flag(&prev_r[0], slab, ccw_off,          ccw_off,          r0_ccw, flag_base + 144, &tx_f[2], ep) != 0) return -3;
            if (post_write_and_flag(&prev_r[1], slab, ccw_off + r0_ccw, ccw_off + r0_ccw, r1_ccw, flag_base + 152, &tx_f[3], ep) != 0) return -4;
            if (wait_flag(&rx_f[0], ep) != 0 || wait_flag(&rx_f[1], ep) != 0 ||
                wait_flag(&rx_f[2], ep) != 0 || wait_flag(&rx_f[3], ep) != 0) return -5;
            if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
                drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -6;
        }
        return 0;
    }

    const int prev_rank = (rank + 3) & 3;
    const int next_rank = (rank + 1) & 3;
    const size_t my_off   = data_off + (size_t)rank * chunk_bytes;
    const size_t prev_off = data_off + (size_t)prev_rank * chunk_bytes;
    const size_t next_off = data_off + (size_t)next_rank * chunk_bytes;
    const size_t half0 = (chunk_bytes / 2) & ~127ULL;
    const size_t half1 = chunk_bytes - half0;
    const size_t q0 = (half0 / 2) & ~63ULL, q1 = half0 - q0;
    const size_t q2 = (half1 / 2) & ~63ULL, q3 = half1 - q2;

    const uint64_t ep1 = ++(*epoch_io);
    const uint64_t ep2 = ++(*epoch_io);

    /* Hop 1: Simultaneous CW + CCW full-chunk delivery across all 4 CX-7 rails */
    if (post_write_and_flag(&next_r[0], slab, my_off,         my_off,         half0, flag_base + 128, &tx_f[0], ep1) != 0) return -1;
    if (post_write_and_flag(&next_r[1], slab, my_off + half0, my_off + half0, half1, flag_base + 136, &tx_f[1], ep1) != 0) return -2;
    if (post_write_and_flag(&prev_r[0], slab, my_off,         my_off,         half0, flag_base + 144, &tx_f[2], ep1) != 0) return -3;
    if (post_write_and_flag(&prev_r[1], slab, my_off + half0, my_off + half0, half1, flag_base + 152, &tx_f[3], ep1) != 0) return -4;

    /* Hop 2: Independent per-direction early relay the instant Hop 1 half lands! */
    int h2_cw = 0, h2_ccw = 0;
    double deadline = 0.0;
    uint32_t spins = 0;
    while (!h2_cw || !h2_ccw) {
        if (!h2_cw && __atomic_load_n(&rx_f[0], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag(&next_r[0], slab, prev_off,      prev_off,      q0, flag_base + 160, &tx_f[4], ep2) != 0) return -5;
            if (post_write_and_flag(&next_r[1], slab, prev_off + q0, prev_off + q0, q1, flag_base + 168, &tx_f[5], ep2) != 0) return -6;
            h2_cw = 1;
        }
        if (!h2_ccw && __atomic_load_n(&rx_f[3], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag(&prev_r[0], slab, next_off + half0,      next_off + half0,      q2, flag_base + 176, &tx_f[6], ep2) != 0) return -7;
            if (post_write_and_flag(&prev_r[1], slab, next_off + half0 + q2, next_off + half0 + q2, q3, flag_base + 184, &tx_f[7], ep2) != 0) return -8;
            h2_ccw = 1;
        }
        if (!h2_cw || !h2_ccw) {
            if ((++spins & 4095u) == 0u) {
                if (deadline == 0.0) deadline = now_us() + 5000000.0;
                else if (now_us() > deadline) return -9;
            }
        }
    }

    if (wait_flag(&rx_f[1], ep1) != 0 || wait_flag(&rx_f[2], ep1) != 0) return -10;
    if (wait_flag(&rx_f[4], ep2) != 0 || wait_flag(&rx_f[5], ep2) != 0 ||
        wait_flag(&rx_f[6], ep2) != 0 || wait_flag(&rx_f[7], ep2) != 0) return -11;
    if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
        drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0 ||
        drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
        drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -12;
    return 0;
}

/* 4-HCA Bidirectional In-Place Contiguous Reduce-Scatter (BF16 or F32):
 * Splits each rank's chunk [q*chunk .. (q+1)*chunk) into c_h0 (CW) + c_h1 (CCW).
 * After 3 steps, Rank r holds its EXACT contiguous reduced chunk [r*chunk .. (r+1)*chunk)!
 */
static int ring4_reducescatter_bidir_4hca(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t chunk_bytes,
    size_t data_off, size_t rx_off, size_t flag_base, uint64_t* epoch_io, int is_bf16
) {
    /* chunk_bytes MUST be a multiple of 256 bytes.
     * For chunk_bytes >= 512 KiB, pipeline each step in 2 slices (p=0,1) so 12-thread BFCVT CPU reduce
     * of slice 0 overlaps 100% behind 4-HCA CX-7 RDMA wire transfer of slice 1! */
    const size_t h0  = (chunk_bytes / 2) & ~127ULL;
    const size_t h1  = chunk_bytes - h0;
    volatile uint64_t* rx_f = (volatile uint64_t*)(slab + flag_base + 128);
    uint64_t* tx_f = (uint64_t*)(slab + flag_base + 384);

    if (chunk_bytes >= 524288ULL) {
        const size_t s0[2] = { (h0 / 2) & ~127ULL, h0 - ((h0 / 2) & ~127ULL) };
        const size_t s1[2] = { (h1 / 2) & ~127ULL, h1 - ((h1 / 2) & ~127ULL) };
        const size_t o0[2] = { 0ULL, s0[0] };
        const size_t o1[2] = { 0ULL, s1[0] };
        for (int s = 0; s < 3; ++s) {
            int cw_sq  = (rank + 3 - s) & 3;
            int cw_rq  = (rank + 2 - s) & 3;
            int ccw_sq = (rank + 1 + s) & 3;
            int ccw_rq = (rank + 2 + s) & 3;

            size_t cw_sb  = data_off + (size_t)cw_sq * chunk_bytes;
            size_t cw_rb  = rx_off   + (size_t)cw_sq * chunk_bytes;
            size_t ccw_sb = data_off + (size_t)ccw_sq * chunk_bytes + h0;
            size_t ccw_rb = rx_off   + (size_t)ccw_sq * chunk_bytes + h0;

            /* Post slice 0 on all 4 HCAs */
            uint64_t ep0 = ++(*epoch_io);
            size_t a0 = (s0[0] / 2) & ~63ULL, b0 = s0[0] - a0;
            size_t c0 = (s1[0] / 2) & ~63ULL, d0 = s1[0] - c0;
            if (post_write_and_flag(&next_r[0], slab, cw_sb,      cw_rb,      a0, flag_base + 128, &tx_f[0], ep0) != 0) return -1;
            if (post_write_and_flag(&next_r[1], slab, cw_sb + a0, cw_rb + a0, b0, flag_base + 136, &tx_f[1], ep0) != 0) return -2;
            if (post_write_and_flag(&prev_r[0], slab, ccw_sb,      ccw_rb,      c0, flag_base + 144, &tx_f[2], ep0) != 0) return -3;
            if (post_write_and_flag(&prev_r[1], slab, ccw_sb + c0, ccw_rb + c0, d0, flag_base + 152, &tx_f[3], ep0) != 0) return -4;

            if (wait_flag(&rx_f[0], ep0) != 0 || wait_flag(&rx_f[1], ep0) != 0 ||
                wait_flag(&rx_f[2], ep0) != 0 || wait_flag(&rx_f[3], ep0) != 0) return -5;
            if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
                drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -6;

            /* Immediately post slice 1 on all 4 HCAs BEFORE reducing slice 0 (100% wire/CPU overlap!) */
            uint64_t ep1 = ++(*epoch_io);
            size_t a1 = (s0[1] / 2) & ~63ULL, b1 = s0[1] - a1;
            size_t c1 = (s1[1] / 2) & ~63ULL, d1 = s1[1] - c1;
            if (post_write_and_flag(&next_r[0], slab, cw_sb + o0[1],      cw_rb + o0[1],      a1, flag_base + 128, &tx_f[0], ep1) != 0) return -7;
            if (post_write_and_flag(&next_r[1], slab, cw_sb + o0[1] + a1, cw_rb + o0[1] + a1, b1, flag_base + 136, &tx_f[1], ep1) != 0) return -8;
            if (post_write_and_flag(&prev_r[0], slab, ccw_sb + o1[1],      ccw_rb + o1[1],      c1, flag_base + 144, &tx_f[2], ep1) != 0) return -9;
            if (post_write_and_flag(&prev_r[1], slab, ccw_sb + o1[1] + c1, ccw_rb + o1[1] + c1, d1, flag_base + 152, &tx_f[3], ep1) != 0) return -10;

            /* Reduce slice 0 while slice 1 flies on wire! */
            size_t dst0 = data_off + (size_t)cw_rq * chunk_bytes;
            size_t src0 = rx_off   + (size_t)cw_rq * chunk_bytes;
            size_t dst1 = data_off + (size_t)ccw_rq * chunk_bytes + h0;
            size_t src1 = rx_off   + (size_t)ccw_rq * chunk_bytes + h0;
            reduce_dual_parallel(slab + dst0, slab + src0, s0[0], slab + dst1, slab + src1, s1[0], is_bf16);

            if (wait_flag(&rx_f[0], ep1) != 0 || wait_flag(&rx_f[1], ep1) != 0 ||
                wait_flag(&rx_f[2], ep1) != 0 || wait_flag(&rx_f[3], ep1) != 0) return -11;
            if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
                drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -12;

            reduce_dual_parallel(slab + dst0 + o0[1], slab + src0 + o0[1], s0[1],
                                 slab + dst1 + o1[1], slab + src1 + o1[1], s1[1], is_bf16);
        }
        return 0;
    }

    const size_t h0a = (h0 / 2) & ~63ULL, h0b = h0 - h0a;
    const size_t h1a = (h1 / 2) & ~63ULL, h1b = h1 - h1a;
    for (int s = 0; s < 3; ++s) {
        uint64_t ep = ++(*epoch_io);
        int cw_sq  = (rank + 3 - s) & 3;
        int cw_rq  = (rank + 2 - s) & 3;
        int ccw_sq = (rank + 1 + s) & 3;
        int ccw_rq = (rank + 2 + s) & 3;

        size_t cw_s  = data_off + (size_t)cw_sq * chunk_bytes;
        size_t cw_r  = rx_off   + (size_t)cw_sq * chunk_bytes;
        size_t ccw_s = data_off + (size_t)ccw_sq * chunk_bytes + h0;
        size_t ccw_r = rx_off   + (size_t)ccw_sq * chunk_bytes + h0;

        if (post_write_and_flag(&next_r[0], slab, cw_s,       cw_r,       h0a, flag_base + 128, &tx_f[0], ep) != 0) return -1;
        if (post_write_and_flag(&next_r[1], slab, cw_s + h0a, cw_r + h0a, h0b, flag_base + 136, &tx_f[1], ep) != 0) return -2;
        if (post_write_and_flag(&prev_r[0], slab, ccw_s,       ccw_r,       h1a, flag_base + 144, &tx_f[2], ep) != 0) return -3;
        if (post_write_and_flag(&prev_r[1], slab, ccw_s + h1a, ccw_r + h1a, h1b, flag_base + 152, &tx_f[3], ep) != 0) return -4;

        if (wait_flag(&rx_f[0], ep) != 0 || wait_flag(&rx_f[1], ep) != 0 ||
            wait_flag(&rx_f[2], ep) != 0 || wait_flag(&rx_f[3], ep) != 0) return -5;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
            drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -6;

        size_t dst0_off = data_off + (size_t)cw_rq * chunk_bytes;
        size_t src0_off = rx_off   + (size_t)cw_rq * chunk_bytes;
        size_t dst1_off = data_off + (size_t)ccw_rq * chunk_bytes + h0;
        size_t src1_off = rx_off   + (size_t)ccw_rq * chunk_bytes + h0;
        reduce_dual_parallel(slab + dst0_off, slab + src0_off, h0,
                             slab + dst1_off, slab + src1_off, h1, is_bf16);
    }
    return 0;
}

/* 4-HCA Full-Duplex In-Place All-to-All (3x wire savings vs ReduceScatter for sparse/sharded payloads!):
 * Before: data[d * chunk_bytes] holds payload destined for rank d (d=0..3).
 * After : data[s * chunk_bytes] holds payload received from rank s (s=0..3). */
static int ring4_alltoall_4hca(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t chunk_bytes,
    size_t data_off, size_t rx_off, size_t flag_base, uint64_t* epoch_io, int skip_memcpy, int need_rtr
) {
    /* chunk_bytes MUST be a multiple of 256 bytes; uses rx[0..4] (5 * chunk_bytes <= LIVE_DATA_BYTES)! */
    if (need_rtr && ring4_rtr_sync_2way(next_r, prev_r, slab, flag_base, epoch_io) != 0) return -90;
    const size_t half0 = (chunk_bytes / 2) & ~127ULL;
    const size_t half1 = chunk_bytes - half0;
    const size_t h0a = (half0 / 2) & ~63ULL, h0b = half0 - h0a;
    const size_t h1a = (half1 / 2) & ~63ULL, h1b = half1 - h1a;
    const size_t full_a = (chunk_bytes / 2) & ~63ULL, full_b = chunk_bytes - full_a;
    volatile uint64_t* rx_f = (volatile uint64_t*)(slab + flag_base + 128);
    uint64_t* tx_f = (uint64_t*)(slab + flag_base + 384);

    /* Step 0: local self copy (skipped in zero-copy mode where GPU reads self from data_off!) */
    if (!skip_memcpy) {
        memcpy(slab + rx_off + (size_t)rank * chunk_bytes,
               slab + data_off + (size_t)rank * chunk_bytes, chunk_bytes);
    }

    /* Step 1+2A Pipelined (Single-Doorbell 2-Barrier A2A!):
     * Disjoint destinations rx[rank] (1-hop direct) and rx[4] (2-hop opposite staging) are chained
     * back-to-back on the same RC QPs -> 1 RTT barrier + 4 CQ drains instead of 2 RTTs + 8 drains! */
    {
        uint64_t ep = ++(*epoch_io);
        int dst_cw  = (rank + 1) & 3;
        int dst_ccw = (rank + 3) & 3;
        int opp     = (rank + 2) & 3;
        size_t s_cw  = data_off + (size_t)dst_cw  * chunk_bytes;
        size_t s_ccw = data_off + (size_t)dst_ccw * chunk_bytes;
        size_t s_opp = data_off + (size_t)opp     * chunk_bytes;
        size_t r_dst = rx_off   + (size_t)rank    * chunk_bytes;
        size_t stg   = rx_off   + 4ULL            * chunk_bytes;
        if (post_dual_write_and_flag(&next_r[0], slab, s_cw,          r_dst,          full_a, s_opp,                stg,                h0a, flag_base + 128, &tx_f[0], ep) != 0) return -1;
        if (post_dual_write_and_flag(&next_r[1], slab, s_cw + full_a, r_dst + full_a, full_b, s_opp + h0a,          stg + h0a,          h0b, flag_base + 136, &tx_f[1], ep) != 0) return -2;
        if (post_dual_write_and_flag(&prev_r[0], slab, s_ccw,         r_dst,          full_a, s_opp + half0,        stg + half0,        h1a, flag_base + 144, &tx_f[2], ep) != 0) return -3;
        if (post_dual_write_and_flag(&prev_r[1], slab, s_ccw + full_a,r_dst + full_a, full_b, s_opp + half0 + h1a,  stg + half0 + h1a,  h1b, flag_base + 152, &tx_f[3], ep) != 0) return -4;
        if (wait_flag(&rx_f[0], ep) != 0 || wait_flag(&rx_f[1], ep) != 0 ||
            wait_flag(&rx_f[2], ep) != 0 || wait_flag(&rx_f[3], ep) != 0) return -5;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
            drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -6;
    }

    /* Step 2B: Forward neighbor's staging rx[4] into opposite destination's rx[src]! */
    {
        uint64_t ep = ++(*epoch_io);
        int src_from_prev = (rank + 3) & 3; /* arrived CW -> forward CW to (rank+1)&3's rx[src_from_prev] */
        int src_from_next = (rank + 1) & 3; /* arrived CCW -> forward CCW to (rank+3)&3's rx[src_from_next] */
        size_t stg    = rx_off + 4ULL * chunk_bytes;
        size_t r_cw   = rx_off + (size_t)src_from_prev * chunk_bytes;
        size_t r_ccw  = rx_off + (size_t)src_from_next * chunk_bytes + half0;
        if (post_write_and_flag(&next_r[0], slab, stg,               r_cw,        h0a, flag_base + 128, &tx_f[0], ep) != 0) return -13;
        if (post_write_and_flag(&next_r[1], slab, stg + h0a,         r_cw + h0a,  h0b, flag_base + 136, &tx_f[1], ep) != 0) return -14;
        if (post_write_and_flag(&prev_r[0], slab, stg + half0,       r_ccw,       h1a, flag_base + 144, &tx_f[2], ep) != 0) return -15;
        if (post_write_and_flag(&prev_r[1], slab, stg + half0 + h1a, r_ccw + h1a, h1b, flag_base + 152, &tx_f[3], ep) != 0) return -16;
        if (wait_flag(&rx_f[0], ep) != 0 || wait_flag(&rx_f[1], ep) != 0 ||
            wait_flag(&rx_f[2], ep) != 0 || wait_flag(&rx_f[3], ep) != 0) return -17;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
            drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -18;
    }

    if (!skip_memcpy) {
        memcpy(slab + data_off, slab + rx_off, 4ULL * chunk_bytes);
    }
    return 0;
}

/* 2-Hop Bidirectional Ring4 Broadcast from arbitrary src_rank (0..3) */
static int ring4_bcast_2hop_from(
    int rank, int src_rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t nbytes,
    size_t data_off, size_t flag_base, uint64_t* epoch_io
) {
    int rel = (rank - src_rank + 4) & 3;
    uint64_t ep = ++(*epoch_io);
    const size_t half0 = (nbytes / 2) & ~63ULL;
    const size_t half1 = nbytes - half0;
    volatile uint64_t* cw_flags  = (volatile uint64_t*)(slab + flag_base + 16);
    volatile uint64_t* ccw_flags = (volatile uint64_t*)(slab + flag_base + 32);
    uint64_t* tx_flags = (uint64_t*)(slab + flag_base + 288);

    if (rel == 0) {
        if (post_write_and_flag(&next_r[0], slab, data_off, data_off, half0,
                                flag_base + 16, &tx_flags[0], ep) != 0) return -1;
        if (post_write_and_flag(&next_r[1], slab, data_off + half0, data_off + half0, half1,
                                flag_base + 24, &tx_flags[1], ep) != 0) return -2;
        if (post_write_and_flag(&prev_r[0], slab, data_off, data_off, half0,
                                flag_base + 32, &tx_flags[2], ep) != 0) return -3;
        if (post_write_and_flag(&prev_r[1], slab, data_off + half0, data_off + half0, half1,
                                flag_base + 40, &tx_flags[3], ep) != 0) return -4;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
            drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -5;
    } else if (rel == 1) {
        if (wait_flag(&cw_flags[0], ep) != 0 || wait_flag(&cw_flags[1], ep) != 0) return -6;
        if (post_write_and_flag(&next_r[0], slab, data_off, data_off, half0,
                                flag_base + 16, &tx_flags[0], ep) != 0) return -7;
        if (post_write_and_flag(&next_r[1], slab, data_off + half0, data_off + half0, half1,
                                flag_base + 24, &tx_flags[1], ep) != 0) return -8;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0) return -9;
    } else if (rel == 2) {
        if (wait_flag(&cw_flags[0], ep) != 0 || wait_flag(&cw_flags[1], ep) != 0) return -10;
    } else if (rel == 3) {
        if (wait_flag(&ccw_flags[0], ep) != 0 || wait_flag(&ccw_flags[1], ep) != 0) return -11;
    }
    return 0;
}

/* 2-Hop Bidirectional Ring4 Broadcast from rank 0:
 *   Hop 1: rank 0 sends CW -> rank 1 AND CCW -> rank 3 simultaneously (dual-rail!)
 *   Hop 2: rank 1 forwards CW -> rank 2 (rank 2 receives in only 2 hops!)
 */
static int ring4_bcast_2hop(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t nbytes,
    size_t data_off, size_t flag_base, uint64_t* epoch_io
) {
    uint64_t ep = ++(*epoch_io);
    const size_t half0 = (nbytes / 2) & ~63ULL;
    const size_t half1 = nbytes - half0;
    volatile uint64_t* cw_flags  = (volatile uint64_t*)(slab + flag_base + 16);
    volatile uint64_t* ccw_flags = (volatile uint64_t*)(slab + flag_base + 32);
    uint64_t* tx_flags = (uint64_t*)(slab + flag_base + 288);

    if (rank == 0) {
        if (post_write_and_flag(&next_r[0], slab, data_off, data_off, half0,
                                flag_base + 16, &tx_flags[0], ep) != 0) return -1;
        if (post_write_and_flag(&next_r[1], slab, data_off + half0, data_off + half0, half1,
                                flag_base + 24, &tx_flags[1], ep) != 0) return -2;
        if (post_write_and_flag(&prev_r[0], slab, data_off, data_off, half0,
                                flag_base + 32, &tx_flags[2], ep) != 0) return -3;
        if (post_write_and_flag(&prev_r[1], slab, data_off + half0, data_off + half0, half1,
                                flag_base + 40, &tx_flags[3], ep) != 0) return -4;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
            drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -5;
    } else if (rank == 1) {
        if (wait_flag(&cw_flags[0], ep) != 0 || wait_flag(&cw_flags[1], ep) != 0) return -6;
        if (post_write_and_flag(&next_r[0], slab, data_off, data_off, half0,
                                flag_base + 16, &tx_flags[0], ep) != 0) return -7;
        if (post_write_and_flag(&next_r[1], slab, data_off + half0, data_off + half0, half1,
                                flag_base + 24, &tx_flags[1], ep) != 0) return -8;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0) return -9;
    } else if (rank == 2) {
        if (wait_flag(&cw_flags[0], ep) != 0 || wait_flag(&cw_flags[1], ep) != 0) return -10;
    } else if (rank == 3) {
        if (wait_flag(&ccw_flags[0], ep) != 0 || wait_flag(&ccw_flags[1], ep) != 0) return -11;
    }
    return 0;
}

/* Dual-Rail AllGather 16 MiB (4 MiB per rank -> 16 MiB on all 4 ranks, 3 steps CW over 2x200G rails) */
static int ring4_allgather_dual_rail(
    int rank, RailLink next_r[2],
    uint8_t* slab, size_t total_bytes,
    size_t data_off, size_t flag_base, uint64_t* epoch_io
) {
    const size_t chunk = total_bytes / 4;
    const size_t half0 = (chunk / 2) & ~63ULL;
    const size_t half1 = chunk - half0;
    volatile uint64_t* rx_flags = (volatile uint64_t*)(slab + flag_base);
    uint64_t* tx_flags = (uint64_t*)(slab + flag_base + 256);

    for (int s = 0; s < 3; ++s) {
        uint64_t ep = ++(*epoch_io);
        int send_q = (rank - s + 4) & 3;
        size_t s_off = data_off + (size_t)send_q * chunk;
        if (post_write_and_flag(&next_r[0], slab, s_off, s_off, half0,
                                flag_base + 0, &tx_flags[0], ep) != 0) return -1;
        if (post_write_and_flag(&next_r[1], slab, s_off + half0, s_off + half0, half1,
                                flag_base + 8, &tx_flags[1], ep) != 0) return -2;
        if (wait_flag(&rx_flags[0], ep) != 0 || wait_flag(&rx_flags[1], ep) != 0) return -3;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0) return -4;
    }
    return 0;
}

#define RING4_2HOP_SLOTS            8ULL
#define RING4_2HOP_BUFS_PER_SLOT    4ULL
#define RING4_2HOP_F32_MAX_BYTES    81920ULL
#define RING4_2HOP_F32_SLOT_STRIDE  ((RING4_2HOP_F32_MAX_BYTES + 4095ULL) & ~4095ULL)
#define RING4_2HOP_BF16_MAX_BYTES   4194304ULL
#define RING4_2HOP_BF16_SLOT_STRIDE ((RING4_2HOP_BF16_MAX_BYTES + 4095ULL) & ~4095ULL)

_Static_assert((RING4_2HOP_F32_SLOT_STRIDE & 4095ULL) == 0ULL, "f32 2-hop slot stride must be 4K aligned");
_Static_assert(RING4_2HOP_F32_MAX_BYTES <= RING4_2HOP_F32_SLOT_STRIDE, "f32 MAX_2HOP exceeds fixed slot stride");
_Static_assert((RING4_2HOP_BF16_SLOT_STRIDE & 4095ULL) == 0ULL, "bf16 2-hop slot stride must be 4K aligned");
_Static_assert(RING4_2HOP_BF16_MAX_BYTES <= RING4_2HOP_BF16_SLOT_STRIDE, "bf16 MAX_2HOP exceeds fixed slot stride");
_Static_assert(
    RING4_2HOP_SLOTS * RING4_2HOP_BUFS_PER_SLOT * RING4_2HOP_F32_SLOT_STRIDE <= (16ULL * 1024ULL * 1024ULL),
    "8-slot 2-hop f32 RX region must fit inside 16 MiB bench RX slab"
);

/* 8-Slot Race-Free Overlapped-Sum 2-Hop Bidirectional Full-Duplex AllReduce (10K..80K):
 *  - Uses 8 rotating (tx_copy, rx_prev, rx_next, rx_opp) slots indexed by `slot = seq & 7`.
 *  - Fixed slot stride guarantees consecutive variable-length calls never collide across slots.
 *  - Per-rail early Hop-2 launch: as soon as rail 0 OR rail 1 finishes Hop 1 CW, fires its Hop 2 immediately!
 *  - Compute/Comm Overlap: while Hop 2 is in flight on the wire (~3.5 us), CPU NEON-sums `dst = t + rx_prev`,
 *    then upon CCW arrival adds `dst += rx_next` -> 100% HIDDEN behind Hop 2 wire latency!
 *  - Only slot==7 (1-in-8 calls!) signals & drains CQs -> hardware RC FIFO fences all 8 slots' TX DMA reads!
 */
static int ring4_allreduce_bidir_2hop_f32(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t nbytes,
    const float* src_opt, float* dst_opt,
    size_t data_off, size_t rx_base, size_t flag_base,
    uint64_t* epoch_io, uint64_t* seq_io, int inline_chunks
) {
    (void)rank;
    if (nbytes == 0 || nbytes > RING4_2HOP_F32_SLOT_STRIDE || (nbytes & 15ULL) != 0) return -11;
    const uint64_t seq = (*seq_io)++;
    const size_t slot = (size_t)(seq & (RING4_2HOP_SLOTS - 1ULL));
    const size_t stride = RING4_2HOP_F32_SLOT_STRIDE;
    const size_t slot_base = rx_base + slot * RING4_2HOP_BUFS_PER_SLOT * stride;
    const size_t tx_off  = slot_base + 0 * stride; /* READ-ONLY outbound copy! */
    const size_t rx_prev = slot_base + 1 * stride; /* receives from rank-1 (via CW) */
    const size_t rx_next = slot_base + 2 * stride; /* receives from rank+1 (via CCW) */
    const size_t rx_opp  = slot_base + 3 * stride; /* receives from rank+2 (via CW hop 2) */
    const size_t half0 = (nbytes / 2) & ~63ULL;
    const size_t half1 = nbytes - half0;

    const float* src_ptr = src_opt ? src_opt : (const float*)(slab + data_off);
    float* dst_ptr = dst_opt ? dst_opt : (float*)(slab + data_off);
    size_t send_src_off = data_off;
    if (!inline_chunks || src_opt != NULL) {
        memcpy(slab + tx_off, src_ptr, nbytes);
        send_src_off = tx_off;
    }

    volatile uint64_t* f_cw  = (volatile uint64_t*)(slab + flag_base + 64);
    volatile uint64_t* f_ccw = (volatile uint64_t*)(slab + flag_base + 80);
    volatile uint64_t* f_h2  = (volatile uint64_t*)(slab + flag_base + 96);
    uint64_t* tx_f = (uint64_t*)(slab + flag_base + 1664 + slot * 64);

    /* Force CQ signal ONLY on slot==7 (1-in-8 calls!) -> RC FIFO fences all 8 slots! */
    const int force_sig = (slot == 7) ? 1 : 0;
    int sn0 = 0, sn1 = 0, sp0 = 0, sp1 = 0, sh0 = 0, sh1 = 0;

    /* Hop 1: simultaneous 4-HCA send CW + CCW */
    uint64_t ep1 = ++(*epoch_io);
    uint64_t ep2 = ++(*epoch_io);
    if (post_write_and_flag_opt(&next_r[0], slab, send_src_off, rx_prev, half0,
                                flag_base + 64, &tx_f[0], ep1, 0, inline_chunks, &sn0) != 0) return -1;
    if (post_write_and_flag_opt(&next_r[1], slab, send_src_off + half0, rx_prev + half0, half1,
                                flag_base + 72, &tx_f[1], ep1, 0, inline_chunks, &sn1) != 0) return -2;
    if (post_write_and_flag_opt(&prev_r[0], slab, send_src_off, rx_next, half0,
                                flag_base + 80, &tx_f[2], ep1, force_sig, inline_chunks, &sp0) != 0) return -3;
    if (post_write_and_flag_opt(&prev_r[1], slab, send_src_off + half0, rx_next + half0, half1,
                                flag_base + 88, &tx_f[3], ep1, force_sig, inline_chunks, &sp1) != 0) return -4;

    /* Independent per-rail early Hop-2 trigger: whichever rail arrives first forwards immediately! */
    int h2_sent0 = 0, h2_sent1 = 0;
    double deadline = 0.0;
    uint32_t spins = 0;
    while (!h2_sent0 || !h2_sent1) {
        if (!h2_sent0 && __atomic_load_n(&f_cw[0], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag_opt(&next_r[0], slab, rx_prev, rx_opp, half0,
                                        flag_base + 96, &tx_f[4], ep2, force_sig, inline_chunks, &sh0) != 0) return -6;
            h2_sent0 = 1;
        }
        if (!h2_sent1 && __atomic_load_n(&f_cw[1], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag_opt(&next_r[1], slab, rx_prev + half0, rx_opp + half0, half1,
                                        flag_base + 104, &tx_f[5], ep2, force_sig, inline_chunks, &sh1) != 0) return -7;
            h2_sent1 = 1;
        }
        if (!h2_sent0 || !h2_sent1) {
            if ((++spins & 4095u) == 0) {
                if (deadline == 0.0) deadline = now_us() + 5000000.0;
                else if (now_us() > deadline) return -5;
            }
        }
    }

    /* OVERLAPPED COMPUTE WHILE HOP 2 IS IN FLIGHT ON THE 200GbE WIRE! */
    const size_t nf = nbytes / sizeof(float);
    const float* restrict t = (const float*)(slab + send_src_off);
    const float* restrict a = (const float*)(slab + rx_prev);
    const float* restrict b = (const float*)(slab + rx_next);
    const float* restrict c = (const float*)(slab + rx_opp);
    float* restrict dst = dst_ptr;

    /* Pass 1 (hidden behind Hop 2): dst = t + rx_prev */
    for (size_t i = 0; i < nf; ++i) dst[i] = t[i] + a[i];

    /* Wait for CCW (usually already landed!) -> Pass 2 (still hidden behind Hop 2!): dst += rx_next */
    if (wait_flag(&f_ccw[0], ep1) != 0 || wait_flag(&f_ccw[1], ep1) != 0) return -8;
    for (size_t i = 0; i < nf; ++i) dst[i] += b[i];

    /* Wait for Hop 2 -> Final single-stream pass: dst += rx_opp */
    if (wait_flag(&f_h2[0], ep2) != 0  || wait_flag(&f_h2[1], ep2) != 0) return -9;
    for (size_t i = 0; i < nf; ++i) dst[i] += c[i];

    /* Drain any signaled CQEs (slot==7 fences all 8 slots' TX DMA reads!) */
    if ((sn0 && drain_one_cq(&next_r[0]) != 0) || (sn1 && drain_one_cq(&next_r[1]) != 0) ||
        (sp0 && drain_one_cq(&prev_r[0]) != 0) || (sp1 && drain_one_cq(&prev_r[1]) != 0) ||
        (sh0 && drain_one_cq(&next_r[0]) != 0) || (sh1 && drain_one_cq(&next_r[1]) != 0)) return -10;
    return 0;
}

/* 8-Slot 2-Hop Bidirectional Full-Duplex BF16 AllReduce (for M=4..16 & D-Spark M=5..6: 3x lower latency!) */
static int ring4_allreduce_bidir_2hop_bf16(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t nbytes,
    size_t data_off, size_t rx_base, size_t flag_base,
    uint64_t* epoch_io, uint64_t* seq_io
) {
    (void)rank;
    if (nbytes == 0 || nbytes > RING4_2HOP_BF16_SLOT_STRIDE || (nbytes & 15ULL) != 0) return -11;
    const uint64_t seq = (*seq_io)++;
    const size_t slot = (size_t)(seq & (RING4_2HOP_SLOTS - 1ULL));
    const size_t stride = RING4_2HOP_BF16_SLOT_STRIDE;
    const size_t slot_base = rx_base + slot * RING4_2HOP_BUFS_PER_SLOT * stride;
    const size_t tx_off  = slot_base + 0 * stride;
    const size_t rx_prev = slot_base + 1 * stride;
    const size_t rx_next = slot_base + 2 * stride;
    const size_t rx_opp  = slot_base + 3 * stride;
    const size_t half0 = (nbytes / 2) & ~63ULL;
    const size_t half1 = nbytes - half0;

    memcpy(slab + tx_off, slab + data_off, nbytes);

    volatile uint64_t* f_cw  = (volatile uint64_t*)(slab + flag_base + 64);
    volatile uint64_t* f_ccw = (volatile uint64_t*)(slab + flag_base + 80);
    volatile uint64_t* f_h2  = (volatile uint64_t*)(slab + flag_base + 96);
    uint64_t* tx_f = (uint64_t*)(slab + flag_base + 512 + slot * 64);

    const int force_sig = (slot == 7) ? 1 : 0;
    int sn0 = 0, sn1 = 0, sp0 = 0, sp1 = 0, sh0 = 0, sh1 = 0;

    uint64_t ep1 = ++(*epoch_io);
    uint64_t ep2 = ++(*epoch_io);
    if (post_write_and_flag_opt(&next_r[0], slab, tx_off, rx_prev, half0,
                                flag_base + 64, &tx_f[0], ep1, 0, 0, &sn0) != 0) return -1;
    if (post_write_and_flag_opt(&next_r[1], slab, tx_off + half0, rx_prev + half0, half1,
                                flag_base + 72, &tx_f[1], ep1, 0, 0, &sn1) != 0) return -2;
    if (post_write_and_flag_opt(&prev_r[0], slab, tx_off, rx_next, half0,
                                flag_base + 80, &tx_f[2], ep1, force_sig, 0, &sp0) != 0) return -3;
    if (post_write_and_flag_opt(&prev_r[1], slab, tx_off + half0, rx_next + half0, half1,
                                flag_base + 88, &tx_f[3], ep1, force_sig, 0, &sp1) != 0) return -4;

    int h2_sent0 = 0, h2_sent1 = 0;
    double deadline = 0.0;
    uint32_t spins = 0;
    while (!h2_sent0 || !h2_sent1) {
        if (!h2_sent0 && __atomic_load_n(&f_cw[0], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag_opt(&next_r[0], slab, rx_prev, rx_opp, half0,
                                        flag_base + 96, &tx_f[4], ep2, force_sig, 0, &sh0) != 0) return -6;
            h2_sent0 = 1;
        }
        if (!h2_sent1 && __atomic_load_n(&f_cw[1], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag_opt(&next_r[1], slab, rx_prev + half0, rx_opp + half0, half1,
                                        flag_base + 104, &tx_f[5], ep2, force_sig, 0, &sh1) != 0) return -7;
            h2_sent1 = 1;
        }
        if (!h2_sent0 || !h2_sent1) {
            if ((++spins & 4095u) == 0) {
                if (deadline == 0.0) deadline = now_us() + 5000000.0;
                else if (now_us() > deadline) return -5;
            }
        }
    }

    if (wait_flag(&f_ccw[0], ep1) != 0 || wait_flag(&f_ccw[1], ep1) != 0) return -8;
    if (wait_flag(&f_h2[0], ep2) != 0 || wait_flag(&f_h2[1], ep2) != 0) return -9;

    /* Map all 4 ranks into canonical order [r0, r1, r2, r3] -> 1-pass exact FP32 ((r0+r1)+(r2+r3))!
     * Eliminates rank-order BF16 drift AND guarantees 0-ULP BINV=1 parity across M=1..341! */
    const size_t ne = nbytes >> 1;
    uint16_t* dst = (uint16_t*)(slab + data_off);
    const uint16_t* p[4];
    p[rank & 3]       = (const uint16_t*)(slab + tx_off);
    p[(rank + 3) & 3] = (const uint16_t*)(slab + rx_prev);
    p[(rank + 1) & 3] = (const uint16_t*)(slab + rx_next);
    p[(rank + 2) & 3] = (const uint16_t*)(slab + rx_opp);
    reduce4_bf16_canon_parallel(dst, p[0], p[1], p[2], p[3], ne);

    if ((sn0 && drain_one_cq(&next_r[0]) != 0) || (sn1 && drain_one_cq(&next_r[1]) != 0) ||
        (sp0 && drain_one_cq(&prev_r[0]) != 0) || (sp1 && drain_one_cq(&prev_r[1]) != 0) ||
        (sh0 && drain_one_cq(&next_r[0]) != 0) || (sh1 && drain_one_cq(&next_r[1]) != 0)) return -10;
    return 0;
}

/* Full-Duplex Bidirectional 4-HCA AllGather (CW on next[0,1] + CCW on prev[0,1] simultaneously!):
 *  Each rank splits its 4 MiB shard into 2 MiB CW-half + 2 MiB CCW-half.
 *  All 4 x 200GbE HCAs fire in parallel on every step -> up to ~40+ GB/s busBW!
 */
static int ring4_allgather_bidir_4hca(
    int rank, RailLink next_r[2], RailLink prev_r[2],
    uint8_t* slab, size_t total_bytes,
    size_t data_off, size_t flag_base, uint64_t* epoch_io
) {
    const size_t chunk = total_bytes / 4;
    const size_t dir_bytes = chunk / 2;              /* 2 MiB CW + 2 MiB CCW */
    const size_t rail0_b = (dir_bytes / 2) & ~63ULL; /* 1 MiB per HCA per step */
    const size_t rail1_b = dir_bytes - rail0_b;

    volatile uint64_t* f_cw  = (volatile uint64_t*)(slab + flag_base + 112);
    volatile uint64_t* f_ccw = (volatile uint64_t*)(slab + flag_base + 128);
    uint64_t* tx_f = (uint64_t*)(slab + flag_base + 384);

    for (int s = 0; s < 3; ++s) {
        uint64_t ep = ++(*epoch_io);
        int cw_q  = (rank - s + 4) & 3;
        int ccw_q = (rank + s) & 3;
        size_t cw_off  = data_off + (size_t)cw_q * chunk;
        size_t ccw_off = data_off + (size_t)ccw_q * chunk + dir_bytes;

        if (post_write_and_flag(&next_r[0], slab, cw_off, cw_off, rail0_b,
                                flag_base + 112, &tx_f[0], ep) != 0) return -1;
        if (post_write_and_flag(&next_r[1], slab, cw_off + rail0_b, cw_off + rail0_b, rail1_b,
                                flag_base + 120, &tx_f[1], ep) != 0) return -2;
        if (post_write_and_flag(&prev_r[0], slab, ccw_off, ccw_off, rail0_b,
                                flag_base + 128, &tx_f[2], ep) != 0) return -3;
        if (post_write_and_flag(&prev_r[1], slab, ccw_off + rail0_b, ccw_off + rail0_b, rail1_b,
                                flag_base + 136, &tx_f[3], ep) != 0) return -4;

        if (wait_flag(&f_cw[0], ep) != 0  || wait_flag(&f_cw[1], ep) != 0 ||
            wait_flag(&f_ccw[0], ep) != 0 || wait_flag(&f_ccw[1], ep) != 0) return -5;
        if (drain_one_cq(&next_r[0]) != 0 || drain_one_cq(&next_r[1]) != 0 ||
            drain_one_cq(&prev_r[0]) != 0 || drain_one_cq(&prev_r[1]) != 0) return -6;
    }
    return 0;
}

static void set_sock_timeout_sec(int fd, int secs) {
    struct timeval tv;
    tv.tv_sec = secs;
    tv.tv_usec = 0;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

static int poll_fd_readable(int fd, int timeout_ms) {
    for (;;) {
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int rc = poll(&pfd, 1, timeout_ms);
        if (rc < 0 && errno == EINTR) continue;
        return rc;
    }
}

static int tcp_barrier(int rank, int peer_fds[4]) {
    const uint32_t tok = 0x5746454Eu;
    const int BARRIER_TIMEOUT_MS = 15000;
    if (rank == 0) {
        for (int r = 1; r < 4; ++r) {
            uint32_t v = 0;
            if (poll_fd_readable(peer_fds[r], BARRIER_TIMEOUT_MS) <= 0) return -5;
            if (recv_all(peer_fds[r], &v, 4) != 0 || v != tok) return -1;
        }
        for (int r = 1; r < 4; ++r) {
            if (send_all(peer_fds[r], &tok, 4) != 0) return -2;
        }
    } else {
        uint32_t v = 0;
        if (send_all(peer_fds[0], &tok, 4) != 0) return -3;
        if (poll_fd_readable(peer_fds[0], BARRIER_TIMEOUT_MS) <= 0) return -5;
        if (recv_all(peer_fds[0], &v, 4) != 0 || v != tok) return -4;
    }
    return 0;
}

int wenfeng_run_ring4_bench(
    int rank, const char* head_ip, int port, int gid_index,
    const char* next0, const char* next1,
    const char* prev0, const char* prev1,
    WenfengRing4BenchResult* out
) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (rank < 0 || rank > 3) return -1;
    out->rank = rank;

    /* Allocate 40 MiB page-aligned RDMA slab:
     *   [0..16 MiB): data buffer
     *   [16..32 MiB): rx staging buffer
     *   [32 MiB..32 MiB+4K): atomic epoch flags
     */
    const size_t SLAB_BYTES = 40ULL * 1024ULL * 1024ULL;
    const size_t DATA_OFF   = 0;
    const size_t RX_OFF     = 16ULL * 1024ULL * 1024ULL;
    const size_t FLAG_OFF   = 32ULL * 1024ULL * 1024ULL;
    void* slab_raw = NULL;
    if (posix_memalign(&slab_raw, 4096, SLAB_BYTES) != 0) return -10;
    memset(slab_raw, 0, SLAB_BYTES);
    uint8_t* slab = (uint8_t*)slab_raw;

    RailLink next_r[2], prev_r[2];
    int unique_hcas = 4;
    if (init_all_rails(next_r, prev_r, next0, next1, prev0, prev1, slab, SLAB_BYTES, gid_index, &unique_hcas) != 0) {
        free(slab_raw);
        return -11;
    }
    const RoceLinkConfig rcfg = load_roce_link_config(unique_hcas < 4);

    /* Star TCP rendezvous on rank 0 to exchange 4-rank QP metadata */
    int peer_fds[4] = {-1, -1, -1, -1};
    int listen_fd = -1;
    QpWireInfo all_next[4][2], all_prev[4][2];
    memset(all_next, 0, sizeof(all_next));
    memset(all_prev, 0, sizeof(all_prev));
    all_next[rank][0] = next_r[0].local_info;
    all_next[rank][1] = next_r[1].local_info;
    all_prev[rank][0] = prev_r[0].local_info;
    all_prev[rank][1] = prev_r[1].local_info;

    int bench_rc = 0;
    const uint32_t HANDSHAKE_MAGIC = 0x57465234u;
#define BENCH_FAIL(code) do { bench_rc = (code); goto bench_cleanup; } while (0)

    if (rank == 0) {
        listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd < 0) BENCH_FAIL(-12);
        int one = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in sa;
        memset(&sa, 0, sizeof(sa));
        sa.sin_family = AF_INET;
        sa.sin_port = htons((uint16_t)port);
        sa.sin_addr.s_addr = INADDR_ANY;
        if (bind(listen_fd, (struct sockaddr*)&sa, sizeof(sa)) != 0 || listen(listen_fd, 8) != 0) {
            BENCH_FAIL(-12);
        }
        int connected_bench = 0;
        while (connected_bench < 3) {
            struct pollfd lpfd;
            lpfd.fd = listen_fd;
            lpfd.events = POLLIN;
            lpfd.revents = 0;
            int prc = poll(&lpfd, 1, 30000);
            if (prc <= 0) BENCH_FAIL(-13);
            int cfd = accept(listen_fd, NULL, NULL);
            if (cfd < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                BENCH_FAIL(-13);
            }
            int one2 = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one2, sizeof(one2));
            set_sock_timeout_sec(cfd, 10);
            uint32_t magic = 0;
            int32_t wrank = -1;
            QpWireInfo wn[2], wp[2];
            if (recv_all(cfd, &magic, 4) != 0 || magic != HANDSHAKE_MAGIC ||
                recv_all(cfd, &wrank, 4) != 0 || wrank < 1 || wrank > 3 ||
                peer_fds[wrank] >= 0 ||
                recv_all(cfd, wn, sizeof(wn)) != 0 || recv_all(cfd, wp, sizeof(wp)) != 0) {
                close(cfd);
                continue;
            }
            peer_fds[wrank] = cfd;
            all_next[wrank][0] = wn[0]; all_next[wrank][1] = wn[1];
            all_prev[wrank][0] = wp[0]; all_prev[wrank][1] = wp[1];
            connected_bench++;
        }
        close(listen_fd);
        listen_fd = -1;
        for (int r = 1; r < 4; ++r) {
            if (send_all(peer_fds[r], all_next, sizeof(all_next)) != 0 ||
                send_all(peer_fds[r], all_prev, sizeof(all_prev)) != 0)
                BENCH_FAIL(-15);
        }
    } else {
        struct in_addr head_addr;
        int pton_rc = head_ip ? inet_pton(AF_INET, head_ip, &head_addr) : 0;
        if (pton_rc != 1) {
            fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: invalid IPv4 head_ip '%s' (inet_pton rc=%d, errno=%d)\n",
                    rank, head_ip ? head_ip : "(null)", pton_rc, (pton_rc < 0) ? errno : 0);
            BENCH_FAIL(-16);
        }
        int cfd = -1;
        for (int tries = 0; tries < 50; ++tries) {
            cfd = socket(AF_INET, SOCK_STREAM, 0);
            if (cfd < 0) { usleep(100000); continue; }
            struct sockaddr_in sa;
            memset(&sa, 0, sizeof(sa));
            sa.sin_family = AF_INET;
            sa.sin_port = htons((uint16_t)port);
            sa.sin_addr = head_addr;
            if (connect(cfd, (struct sockaddr*)&sa, sizeof(sa)) == 0) break;
            close(cfd);
            cfd = -1;
            usleep(100000);
        }
        if (cfd < 0) BENCH_FAIL(-16);
        int one2 = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one2, sizeof(one2));
        peer_fds[0] = cfd;
        set_sock_timeout_sec(cfd, 10);
        uint32_t magic = HANDSHAKE_MAGIC;
        int32_t wrank = rank;
        if (send_all(cfd, &magic, 4) != 0 ||
            send_all(cfd, &wrank, 4) != 0 ||
            send_all(cfd, all_next[rank], sizeof(all_next[rank])) != 0 ||
            send_all(cfd, all_prev[rank], sizeof(all_prev[rank])) != 0 ||
            recv_all(cfd, all_next, sizeof(all_next)) != 0 ||
            recv_all(cfd, all_prev, sizeof(all_prev)) != 0) {
            BENCH_FAIL(-17);
        }
    }

    int next_rank = (rank + 1) & 3;
    int prev_rank = (rank + 3) & 3;
    if (connect_rail(&next_r[0], &all_prev[next_rank][0], gid_index, &rcfg) != 0 ||
        connect_rail(&next_r[1], &all_prev[next_rank][1], gid_index, &rcfg) != 0 ||
        connect_rail(&prev_r[0], &all_next[prev_rank][0], gid_index, &rcfg) != 0 ||
        connect_rail(&prev_r[1], &all_next[prev_rank][1], gid_index, &rcfg) != 0) {
        BENCH_FAIL(-18);
    }

    if (tcp_barrier(rank, peer_fds) != 0) BENCH_FAIL(-19);

    uint64_t epoch = 0;
    uint64_t bidir_seq = 0;

    /* 1. Bit-exact 4-rank AllReduce verification on 10,240 B (2,560 floats) */
    float* fdata = (float*)(slab + DATA_OFF);
    for (int i = 0; i < 2560; ++i) fdata[i] = (float)(rank + 1) + (float)(i & 15) * 0.25f;
    if (ring4_allreduce_f32(rank, next_r, prev_r, slab, 10240, DATA_OFF, RX_OFF, FLAG_OFF, &epoch) != 0)
        BENCH_FAIL(-20);
    int ok_v = 1;
    for (int i = 0; i < 2560; ++i) {
        float expect = 10.0f + 4.0f * ((float)(i & 15) * 0.25f); /* 1+2+3+4=10 */
        if (fdata[i] != expect) { ok_v = 0; break; }
    }
    out->verified = ok_v;
    tcp_barrier(rank, peer_fds);

    /* 20-iter back-to-back bit-exact stress verification for BOTH SGE-DMA and Pure-Inline 4-slot 2-hop! */
    for (int mode = 0; mode < 2; ++mode) {
        for (int it = 0; it < 20; ++it) {
            float bias = (float)(it + 1) * 0.5f;
            for (int i = 0; i < 2560; ++i) fdata[i] = (float)(rank + 1) + bias + (float)(i & 15) * 0.25f;
            if (ring4_allreduce_bidir_2hop_f32(rank, next_r, prev_r, slab, 10240, NULL, NULL,
                                               DATA_OFF, RX_OFF, FLAG_OFF, &epoch, &bidir_seq, mode) != 0)
                BENCH_FAIL(-21 - mode);
            for (int i = 0; i < 2560; ++i) {
                float expect = 10.0f + 4.0f * (bias + (float)(i & 15) * 0.25f);
                if (fdata[i] != expect) { out->verified = 0; break; }
            }
        }
        tcp_barrier(rank, peer_fds);
    }

    /* 2. Latency & BW sweeps */
    const int ITERS_SM = 500;
    for (int w = 0; w < 32; ++w)
        ring4_allreduce_f32(rank, next_r, prev_r, slab, 10240, DATA_OFF, RX_OFF, FLAG_OFF, &epoch);
    tcp_barrier(rank, peer_fds);
    double t0 = now_us();
    for (int it = 0; it < ITERS_SM; ++it)
        ring4_allreduce_f32(rank, next_r, prev_r, slab, 10240, DATA_OFF, RX_OFF, FLAG_OFF, &epoch);
    out->ar_10k_us = (now_us() - t0) / (double)ITERS_SM;

    tcp_barrier(rank, peer_fds);
    for (int w = 0; w < 32; ++w)
        ring4_allreduce_bidir_2hop_f32(rank, next_r, prev_r, slab, 10240, NULL, NULL, DATA_OFF, RX_OFF, FLAG_OFF, &epoch, &bidir_seq, 0);
    tcp_barrier(rank, peer_fds);
    t0 = now_us();
    for (int it = 0; it < ITERS_SM; ++it)
        ring4_allreduce_bidir_2hop_f32(rank, next_r, prev_r, slab, 10240, NULL, NULL, DATA_OFF, RX_OFF, FLAG_OFF, &epoch, &bidir_seq, 0);
    out->ar_10k_bidir_us = (now_us() - t0) / (double)ITERS_SM;

    tcp_barrier(rank, peer_fds);
    for (int w = 0; w < 32; ++w)
        ring4_allreduce_bidir_2hop_f32(rank, next_r, prev_r, slab, 10240, NULL, NULL, DATA_OFF, RX_OFF, FLAG_OFF, &epoch, &bidir_seq, 1);
    tcp_barrier(rank, peer_fds);
    t0 = now_us();
    for (int it = 0; it < ITERS_SM; ++it)
        ring4_allreduce_bidir_2hop_f32(rank, next_r, prev_r, slab, 10240, NULL, NULL, DATA_OFF, RX_OFF, FLAG_OFF, &epoch, &bidir_seq, 1);
    out->ar_10k_inline_us = (now_us() - t0) / (double)ITERS_SM;

    tcp_barrier(rank, peer_fds);
    for (int w = 0; w < 16; ++w)
        ring4_allreduce_f32(rank, next_r, prev_r, slab, 81920, DATA_OFF, RX_OFF, FLAG_OFF, &epoch);
    tcp_barrier(rank, peer_fds);
    t0 = now_us();
    for (int it = 0; it < 300; ++it)
        ring4_allreduce_f32(rank, next_r, prev_r, slab, 81920, DATA_OFF, RX_OFF, FLAG_OFF, &epoch);
    out->ar_80k_us = (now_us() - t0) / 300.0;

    tcp_barrier(rank, peer_fds);
    for (int w = 0; w < 8; ++w)
        ring4_allreduce_f32(rank, next_r, prev_r, slab, 327680, DATA_OFF, RX_OFF, FLAG_OFF, &epoch);
    tcp_barrier(rank, peer_fds);
    t0 = now_us();
    for (int it = 0; it < 200; ++it)
        ring4_allreduce_f32(rank, next_r, prev_r, slab, 327680, DATA_OFF, RX_OFF, FLAG_OFF, &epoch);
    out->ar_320k_us = (now_us() - t0) / 200.0;

    tcp_barrier(rank, peer_fds);
    for (int w = 0; w < 32; ++w)
        ring4_bcast_2hop(rank, next_r, prev_r, slab, 10240, DATA_OFF, FLAG_OFF, &epoch);
    tcp_barrier(rank, peer_fds);
    t0 = now_us();
    for (int it = 0; it < ITERS_SM; ++it)
        ring4_bcast_2hop(rank, next_r, prev_r, slab, 10240, DATA_OFF, FLAG_OFF, &epoch);
    out->bcast_10k_us = (now_us() - t0) / (double)ITERS_SM;

    tcp_barrier(rank, peer_fds);
    const size_t AG_BYTES = 16ULL * 1024ULL * 1024ULL;
    for (int w = 0; w < 4; ++w)
        ring4_allgather_dual_rail(rank, next_r, slab, AG_BYTES, DATA_OFF, FLAG_OFF, &epoch);
    tcp_barrier(rank, peer_fds);
    t0 = now_us();
    const int AG_ITERS = 60;
    for (int it = 0; it < AG_ITERS; ++it)
        ring4_allgather_dual_rail(rank, next_r, slab, AG_BYTES, DATA_OFF, FLAG_OFF, &epoch);
    double ag_us = (now_us() - t0) / (double)AG_ITERS;
    out->ag_16m_ms = ag_us / 1000.0;
    /* Effective bus bandwidth: (3/4)*16 MiB moved per rank over wire per step */
    out->ag_16m_gbps = ((double)AG_BYTES * 0.75 / 1e9) / (ag_us * 1e-6);

    tcp_barrier(rank, peer_fds);
    for (int w = 0; w < 4; ++w)
        ring4_allgather_bidir_4hca(rank, next_r, prev_r, slab, AG_BYTES, DATA_OFF, FLAG_OFF, &epoch);
    tcp_barrier(rank, peer_fds);
    t0 = now_us();
    for (int it = 0; it < AG_ITERS; ++it)
        ring4_allgather_bidir_4hca(rank, next_r, prev_r, slab, AG_BYTES, DATA_OFF, FLAG_OFF, &epoch);
    double agb_us = (now_us() - t0) / (double)AG_ITERS;
    out->ag_16m_bidir_ms = agb_us / 1000.0;
    out->ag_16m_bidir_gbps = ((double)AG_BYTES * 0.75 / 1e9) / (agb_us * 1e-6);

    tcp_barrier(rank, peer_fds);
    out->ok = 1;

bench_cleanup:
#undef BENCH_FAIL
    for (int r = 0; r < 4; ++r) if (peer_fds[r] >= 0) close(peer_fds[r]);
    if (listen_fd >= 0) close(listen_fd);
    destroy_rails(next_r, prev_r);
    free(slab_raw);
    return bench_rc;
}

/* ============================================================================
 * Persistent Live 4-Node CX-7 4-HCA Ring4 Session for WenFeng Inference
 * ============================================================================ */
typedef struct {
    int rank;
    int listen_fd;
    int peer_fds[4];
    uint8_t* slab;
    size_t slab_bytes;
    RailLink next_r[2];
    RailLink prev_r[2];
    uint64_t epoch;
    uint64_t bidir_seq;
    uint64_t bidir_seq_bf16;
    uint64_t bidir_seq_f32;
    uint64_t cmd_epoch;
    uint64_t cmd_seq;
    uint64_t mailbox_seq;
    /* Persistent async comm thread for overlapping RDMA (kv_ag, moe_ag, banded w2_rs) behind GPU compute! */
    pthread_t       async_thr;
    pthread_mutex_t async_mu;
    pthread_cond_t  async_cv_go;
    pthread_cond_t  async_cv_done;
    int             async_started;
    int             async_stop;
    int             async_busy;
    int             async_op;    /* 1 = allgather_inplace, 2 = reducescatter_bf16, 3 = alltoall_zerocopy */
    size_t          async_off;
    size_t          async_arg;
    int             async_rc;
    int             peer_faulted; /* atomically CAS-latched to first non-zero fault code so close() skips blocking barrier */
} WenfengRing4Handle;

static inline void ring4_latch_fault(WenfengRing4Handle* h, int code) {
    if (!h) return;
    int expected = 0;
    int val = (code != 0) ? code : -1;
    (void)__atomic_compare_exchange_n(&h->peer_faulted, &expected, val, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

static inline int ring4_is_faulted(const WenfengRing4Handle* h) {
    return h && (__atomic_load_n(&h->peer_faulted, __ATOMIC_ACQUIRE) != 0);
}

static inline int ring4_sync_gate(WenfengRing4Handle* h) {
    if (!h) return -1;
    if (ring4_is_faulted(h)) return -21;
    if (h->async_started) {
        pthread_mutex_lock(&h->async_mu);
        int busy = h->async_busy;
        pthread_mutex_unlock(&h->async_mu);
        if (busy) {
            ring4_latch_fault(h, -22);
            return -22;
        }
    }
    return 0;
}

static int ring4_allgather_inplace_bytes_impl(WenfengRing4Handle* h, size_t byte_off, size_t chunk_bytes);
static int ring4_reducescatter_inplace_bf16_impl(WenfengRing4Handle* h, size_t byte_off, size_t total_elems);
static int ring4_alltoall_zerocopy_impl(WenfengRing4Handle* h, size_t byte_off, size_t chunk_bytes);

static void* ring4_async_worker(void* arg) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)arg;
#ifdef __linux__
    /* Dedicated 3.9 GHz Cortex-X925 core 8 (disjoint from hot loop on core 9)! */
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    if (nprocs > 8) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(8, &set);
        (void)sched_setaffinity(0, sizeof(set), &set);
    }
#endif
    for (;;) {
        pthread_mutex_lock(&h->async_mu);
        while (!h->async_busy && !h->async_stop) {
            pthread_cond_wait(&h->async_cv_go, &h->async_mu);
        }
        if (h->async_stop) {
            pthread_mutex_unlock(&h->async_mu);
            break;
        }
        int op = h->async_op;
        size_t off = h->async_off;
        size_t a = h->async_arg;
        pthread_mutex_unlock(&h->async_mu);

        int rc = -99;
        if (op == 1) {
            rc = ring4_allgather_inplace_bytes_impl(h, off, a);
        } else if (op == 2) {
            rc = ring4_reducescatter_inplace_bf16_impl(h, off, a);
        } else if (op == 3) {
            rc = ring4_alltoall_zerocopy_impl(h, off, a);
        }
        if (rc != 0) ring4_latch_fault(h, rc);

        pthread_mutex_lock(&h->async_mu);
        h->async_rc = rc;
        h->async_busy = 0;
        pthread_cond_signal(&h->async_cv_done);
        pthread_mutex_unlock(&h->async_mu);
    }
    return NULL;
}

static int ring4_async_ensure(WenfengRing4Handle* h) {
    if (h->async_started) return 0;
    if (pthread_mutex_init(&h->async_mu, NULL) != 0) return -1;
    if (pthread_cond_init(&h->async_cv_go, NULL) != 0) {
        pthread_mutex_destroy(&h->async_mu);
        return -1;
    }
    pthread_condattr_t cattr;
    pthread_condattr_init(&cattr);
    pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
    int c_rc = pthread_cond_init(&h->async_cv_done, &cattr);
    pthread_condattr_destroy(&cattr);
    if (c_rc != 0) {
        pthread_cond_destroy(&h->async_cv_go);
        pthread_mutex_destroy(&h->async_mu);
        return -1;
    }
    if (pthread_create(&h->async_thr, NULL, ring4_async_worker, h) != 0) {
        pthread_cond_destroy(&h->async_cv_done);
        pthread_cond_destroy(&h->async_cv_go);
        pthread_mutex_destroy(&h->async_mu);
        ring4_latch_fault(h, -1);
        return -1;
    }
    h->async_started = 1;
    return 0;
}

void* wenfeng_ring4_open(
    int rank, const char* head_ip, int port, int gid_index,
    const char* next0, const char* next1,
    const char* prev0, const char* prev1
) {
    if (rank < 0 || rank > 3) return NULL;
    WenfengRing4Handle* h = (WenfengRing4Handle*)calloc(1, sizeof(WenfengRing4Handle));
    if (!h) return NULL;
    h->rank = rank;
    h->listen_fd = -1;
    for (int r = 0; r < 4; ++r) h->peer_fds[r] = -1;
    h->slab_bytes = 528ULL * 1024ULL * 1024ULL; /* 528 MiB slab: 256M data + 256M rx + 16M flags (fits M=16384!) */
    void* raw = NULL;
    int pm_rc = posix_memalign(&raw, 4096, h->slab_bytes);
    if (pm_rc != 0) {
        fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: posix_memalign(%zu bytes) failed (rc=%d: %s)\n",
                rank, h->slab_bytes, pm_rc, strerror(pm_rc));
        free(h);
        return NULL;
    }
    memset(raw, 0, h->slab_bytes);
    h->slab = (uint8_t*)raw;

    int unique_hcas = 4;
    if (init_all_rails(h->next_r, h->prev_r, next0, next1, prev0, prev1, h->slab, h->slab_bytes, gid_index, &unique_hcas) != 0) {
        fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: init_all_rails failed (next=%s,%s prev=%s,%s gid=%d)\n",
                rank, next0, next1, prev0, prev1, gid_index);
        goto fail;
    }
    const RoceLinkConfig rcfg = load_roce_link_config(unique_hcas < 4);

    QpWireInfo all_next[4][2], all_prev[4][2];
    memset(all_next, 0, sizeof(all_next));
    memset(all_prev, 0, sizeof(all_prev));
    all_next[rank][0] = h->next_r[0].local_info;
    all_next[rank][1] = h->next_r[1].local_info;
    all_prev[rank][0] = h->prev_r[0].local_info;
    all_prev[rank][1] = h->prev_r[1].local_info;

    if (rank == 0) {
        h->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (h->listen_fd < 0) {
            fprintf(stderr, "[WenFeng Ring4 rank=0] ERROR: TCP listen socket failed on port %d (errno=%d)\n",
                    port, errno);
            goto fail;
        }
        int one = 1;
        setsockopt(h->listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in sa;
        memset(&sa, 0, sizeof(sa));
        sa.sin_family = AF_INET;
        sa.sin_port = htons((uint16_t)port);
        sa.sin_addr.s_addr = INADDR_ANY;
        if (bind(h->listen_fd, (struct sockaddr*)&sa, sizeof(sa)) != 0 || listen(h->listen_fd, 8) != 0) {
            fprintf(stderr, "[WenFeng Ring4 rank=0] ERROR: TCP bind/listen on port %d failed (errno=%d)\n",
                    port, errno);
            goto fail;
        }
        /* Accept the 3 worker ranks with a 60s overall deadline and "WFR4" protocol magic check
         * so stray port probes or silent connections never hang or abort cluster bringup. */
        const uint32_t HANDSHAKE_MAGIC = 0x57465234u;
        struct timespec ts_start;
        clock_gettime(CLOCK_MONOTONIC, &ts_start);
        int connected_peers = 0;
        while (connected_peers < 3) {
            struct timespec ts_now;
            clock_gettime(CLOCK_MONOTONIC, &ts_now);
            long elapsed_ms = (ts_now.tv_sec - ts_start.tv_sec) * 1000L + (ts_now.tv_nsec - ts_start.tv_nsec) / 1000000L;
            if (elapsed_ms >= 60000L) {
                fprintf(stderr, "[WenFeng Ring4 rank=0] ERROR: timed out waiting for 3 worker peers on port %d (connected=%d/3)\n",
                        port, connected_peers);
                goto fail;
            }
            int prc = poll_fd_readable(h->listen_fd, (int)(60000L - elapsed_ms));
            if (prc <= 0) {
                fprintf(stderr, "[WenFeng Ring4 rank=0] ERROR: TCP accept poll failed/timeout on port %d (prc=%d errno=%d)\n",
                        port, prc, errno);
                goto fail;
            }
            int cfd = accept(h->listen_fd, NULL, NULL);
            if (cfd < 0) {
                if (errno == EINTR || errno == EAGAIN) continue;
                fprintf(stderr, "[WenFeng Ring4 rank=0] ERROR: TCP accept failed on port %d (errno=%d)\n",
                        port, errno);
                goto fail;
            }
            int one2 = 1;
            setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one2, sizeof(one2));
            set_sock_timeout_sec(cfd, 10);
            uint32_t magic = 0;
            int32_t wrank = -1;
            QpWireInfo wn[2], wp[2];
            if (recv_all(cfd, &magic, 4) != 0 || magic != HANDSHAKE_MAGIC) {
                fprintf(stderr, "[WenFeng Ring4 rank=0] WARN: ignoring non-WenFeng TCP connection on port %d (magic=0x%08x)\n",
                        port, magic);
                close(cfd);
                continue;
            }
            if (recv_all(cfd, &wrank, 4) != 0 || wrank < 1 || wrank > 3 ||
                h->peer_fds[wrank] >= 0 ||
                recv_all(cfd, wn, sizeof(wn)) != 0 || recv_all(cfd, wp, sizeof(wp)) != 0) {
                fprintf(stderr, "[WenFeng Ring4 rank=0] WARN: ignoring duplicate/truncated peer handshake (wrank=%d, port=%d, errno=%d)\n",
                        wrank, port, errno);
                close(cfd);
                continue;
            }
            h->peer_fds[wrank] = cfd;
            all_next[wrank][0] = wn[0]; all_next[wrank][1] = wn[1];
            all_prev[wrank][0] = wp[0]; all_prev[wrank][1] = wp[1];
            connected_peers++;
        }
        /* Close bootstrap listening socket immediately so foreign probes cannot queue on port during serving. */
        if (h->listen_fd >= 0) {
            close(h->listen_fd);
            h->listen_fd = -1;
        }
        for (int r = 1; r < 4; ++r) {
            if (send_all(h->peer_fds[r], all_next, sizeof(all_next)) != 0 ||
                send_all(h->peer_fds[r], all_prev, sizeof(all_prev)) != 0) {
                fprintf(stderr, "[WenFeng Ring4 rank=0] ERROR: TCP handshake send to rank %d failed (errno=%d)\n",
                        r, errno);
                goto fail;
            }
        }
    } else {
        struct in_addr head_addr;
        int pton_rc = head_ip ? inet_pton(AF_INET, head_ip, &head_addr) : 0;
        if (pton_rc != 1) {
            fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: invalid IPv4 head_ip '%s' (inet_pton rc=%d, errno=%d)\n",
                    rank, head_ip ? head_ip : "(null)", pton_rc, (pton_rc < 0) ? errno : 0);
            goto fail;
        }
        int cfd = -1;
        int last_errno = 0;
        for (int tries = 0; tries < 1200; ++tries) { /* up to 60s boot sync window */
            cfd = socket(AF_INET, SOCK_STREAM, 0);
            if (cfd < 0) { last_errno = errno; usleep(50000); continue; }
            struct sockaddr_in sa;
            memset(&sa, 0, sizeof(sa));
            sa.sin_family = AF_INET;
            sa.sin_port = htons((uint16_t)port);
            sa.sin_addr = head_addr;
            if (connect(cfd, (struct sockaddr*)&sa, sizeof(sa)) == 0) break;
            last_errno = errno;
            close(cfd); cfd = -1; usleep(50000);
        }
        if (cfd < 0) {
            fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: TCP connect to %s:%d timed out after 60s (errno=%d)\n",
                    rank, head_ip, port, last_errno);
            goto fail;
        }
        int one2 = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one2, sizeof(one2));
        /* Match Rank 0's 60s staggered worker accept window (+5s margin) before clearing post-handshake */
        set_sock_timeout_sec(cfd, 65);
        h->peer_fds[0] = cfd;
        const uint32_t HANDSHAKE_MAGIC = 0x57465234u;
        int32_t wrank = rank;
        if (send_all(cfd, &HANDSHAKE_MAGIC, 4) != 0 ||
            send_all(cfd, &wrank, 4) != 0 ||
            send_all(cfd, all_next[rank], sizeof(all_next[rank])) != 0 ||
            send_all(cfd, all_prev[rank], sizeof(all_prev[rank])) != 0 ||
            recv_all(cfd, all_next, sizeof(all_next)) != 0 ||
            recv_all(cfd, all_prev, sizeof(all_prev)) != 0) {
            fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: TCP handshake exchange with %s:%d failed (errno=%d)\n",
                    rank, head_ip, port, errno);
            goto fail;
        }
    }

    int next_rank = (rank + 1) & 3;
    int prev_rank = (rank + 3) & 3;
    if (connect_rail(&h->next_r[0], &all_prev[next_rank][0], gid_index, &rcfg) != 0 ||
        connect_rail(&h->next_r[1], &all_prev[next_rank][1], gid_index, &rcfg) != 0 ||
        connect_rail(&h->prev_r[0], &all_next[prev_rank][0], gid_index, &rcfg) != 0 ||
        connect_rail(&h->prev_r[1], &all_next[prev_rank][1], gid_index, &rcfg) != 0) {
        fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: connect_rail failed (next_rank=%d prev_rank=%d gid=%d)\n",
                rank, next_rank, prev_rank, h->next_r[0].gid_idx);
        goto fail;
    }

    if (tcp_barrier(rank, h->peer_fds) != 0) {
        fprintf(stderr, "[WenFeng Ring4 rank=%d] ERROR: initial TCP barrier failed (errno=%d)\n",
                rank, errno);
        goto fail;
    }
    /* Clear handshake socket timeouts once the 4-node ring is live so idle serving never falsely times out,
     * and enable TCP keepalive (10s idle + 5s x 3 probes = ~25s silent peer power-loss detection). */
    for (int r = 0; r < 4; ++r) {
        if (h->peer_fds[r] >= 0) {
            set_sock_timeout_sec(h->peer_fds[r], 0);
            enable_tcp_keepalive(h->peer_fds[r]);
        }
    }
    fprintf(
        stderr,
        "[WenFeng Fabric rank=%d] mode=%s (unique_hcas=%d, mr_regs=%d) next=%s,%s prev=%s,%s gid=%d mtu=%dB tc=%d sl=%d hop=%d timeout=%d\n",
        rank,
        (unique_hcas < 4) ? "switched-shared-hca" : "ring4-4hca",
        unique_hcas,
        unique_hcas,
        next0, next1, prev0, prev1,
        h->next_r[0].gid_idx,
        mtu_enum_to_bytes(resolve_path_mtu(rcfg.mtu_bytes, h->next_r[0].active_mtu)),
        rcfg.traffic_class, rcfg.sl, rcfg.hop_limit, rcfg.timeout
    );
    pthread_mutex_lock(&g_red_pool_mu);
    g_red_pool_sessions++;
    pthread_mutex_unlock(&g_red_pool_mu);
    return h;

fail:
    for (int r = 0; r < 4; ++r) {
        if (h->peer_fds[r] >= 0) { close(h->peer_fds[r]); h->peer_fds[r] = -1; }
    }
    if (h->listen_fd >= 0) { close(h->listen_fd); h->listen_fd = -1; }
    destroy_rails(h->next_r, h->prev_r);
    free(h->slab);
    free(h);
    return NULL;
}

#define LIVE_DATA_BYTES  (256ULL * 1024ULL * 1024ULL)
#define LIVE_DATA_OFF    (0ULL)
#define LIVE_MAILBOX_OFF (LIVE_DATA_BYTES - 4096ULL)
#define LIVE_RX_OFF      (256ULL * 1024ULL * 1024ULL)
#define LIVE_FLAG_OFF    (512ULL * 1024ULL * 1024ULL)
#define LIVE_RX_F32_OFF  (LIVE_RX_OFF + RING4_2HOP_SLOTS * RING4_2HOP_BUFS_PER_SLOT * RING4_2HOP_BF16_SLOT_STRIDE)

_Static_assert(
    RING4_2HOP_SLOTS * RING4_2HOP_BUFS_PER_SLOT * RING4_2HOP_BF16_SLOT_STRIDE +
    RING4_2HOP_SLOTS * RING4_2HOP_BUFS_PER_SLOT * RING4_2HOP_F32_SLOT_STRIDE
    <= (LIVE_FLAG_OFF - LIVE_RX_OFF),
    "8-slot 2-hop bf16 + f32 RX regions must fit inside LIVE_RX_OFF..LIVE_FLAG_OFF"
);

typedef struct {
    volatile uint64_t gpu_req_seq;   /* +0  (CL0): GPU release-stores next seq after __threadfence_system */
    volatile uint32_t req_elems;     /* +8  (CL0): BF16 element count (M * 5120) */
    volatile uint32_t req_buf_idx;   /* +12 (CL0): 0 (attn) or 1 (ffn) */
    uint8_t           pad0[48];
    volatile uint64_t cpu_ack_seq;   /* +64 (CL1): CPU release-stores seq after CX-7 allgather4 completes */
    volatile uint32_t abort_flag;    /* +72 (CL1): non-zero wakes GPU spin-wait cleanly on error */
    uint8_t           pad1[52];
} WenfengRdmaMailbox;

/* Pin calling thread to a fast 3.9 GHz Cortex-X925 core on GB10 Grace (CPUs 5..9, 15..19)!
 * Default core 9 avoids mlx5_comp5 IRQs on core 5 and stays disjoint from async RDMA (8) & reduce_pool! */
int wenfeng_pin_fast_cpu(int core_id) {
#ifdef __linux__
    long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
    int target = core_id;
    if (target < 0) {
        const char* env = getenv("WENFENG_PIN_CPU");
        if (env && env[0]) {
            target = atoi(env);
        } else {
            target = (nprocs >= 10) ? 9 : -1;
        }
    }
    if (target < 0 || target >= CPU_SETSIZE || (nprocs > 0 && target >= nprocs)) return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(target, &set);
    return (sched_setaffinity(0, sizeof(set), &set) == 0) ? target : -1;
#else
    (void)core_id;
    return 0;
#endif
}

void* wenfeng_ring4_data_ptr(void* handle) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    return h ? (void*)(h->slab + LIVE_DATA_OFF) : NULL;
}

size_t wenfeng_ring4_data_bytes(void* handle) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    return h ? LIVE_DATA_BYTES : 0;
}

int wenfeng_ring4_allreduce_inplace_f32(void* handle, size_t n_floats) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (n_floats == 0 || n_floats * 4 > LIVE_DATA_BYTES) return -1;
    const size_t nbytes = n_floats * 4;
    int rc;
    if (nbytes <= RING4_2HOP_F32_MAX_BYTES && (nbytes & 15ULL) == 0) {
        rc = ring4_allreduce_bidir_2hop_f32(
            h->rank, h->next_r, h->prev_r, h->slab, nbytes,
            NULL, NULL, LIVE_DATA_OFF, LIVE_RX_F32_OFF, LIVE_FLAG_OFF, &h->epoch, &h->bidir_seq_f32, 0);
    } else {
        const size_t pad_bytes = (nbytes + 1023ULL) & ~1023ULL;
        if (pad_bytes > nbytes) memset(h->slab + LIVE_DATA_OFF + nbytes, 0, pad_bytes - nbytes);
        rc = ring4_allreduce_bidir_4hca(
            h->rank, h->next_r, h->prev_r, h->slab, pad_bytes,
            LIVE_DATA_OFF, LIVE_RX_OFF, LIVE_FLAG_OFF, &h->epoch, 0);
    }
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

int wenfeng_ring4_allreduce_inplace_bf16(void* handle, size_t n_elems) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (n_elems == 0 || n_elems * 2 > LIVE_MAILBOX_OFF) return -1;
    const size_t nbytes = n_elems * 2;
    /* Up to 4 MiB (M <= 341 Engram: 8*4*4 MiB = 128 MiB <= 256 MiB LIVE_RX_OFF!):
     * 100% canonical 1-pass ((r0+r1)+(r2+r3)) BF16 reduction -> 0-ULP BINV=1 across M=1..256! */
    int rc;
    if (nbytes <= RING4_2HOP_BF16_MAX_BYTES && (nbytes & 15ULL) == 0) {
        rc = ring4_allreduce_bidir_2hop_bf16(
            h->rank, h->next_r, h->prev_r, h->slab, nbytes,
            LIVE_DATA_OFF, LIVE_RX_OFF, LIVE_FLAG_OFF, &h->epoch, &h->bidir_seq_bf16);
    } else {
        const size_t pad_bytes = (nbytes + 1023ULL) & ~1023ULL;
        if (pad_bytes > LIVE_MAILBOX_OFF) return -2;
        if (pad_bytes > nbytes) memset(h->slab + LIVE_DATA_OFF + nbytes, 0, pad_bytes - nbytes);
        rc = ring4_allreduce_bidir_4hca(
            h->rank, h->next_r, h->prev_r, h->slab, pad_bytes,
            LIVE_DATA_OFF, LIVE_RX_OFF, LIVE_FLAG_OFF, &h->epoch, 1);
    }
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

/* 2-Hop Bidirectional 4-HCA Zero-CPU AllGather4 into Coherent Unified Memory!
 *  - Ping-pong buffers: buf_idx=0 @ [32..64 MiB), buf_idx=1 @ [64..96 MiB) -> 100% race-free across layers!
 *  - Rank r's GPU writes its partial directly into base + r * stride (fixed 8 MiB stride per rank).
 *  - Hop 1 (parallel CW + CCW across all 4x 200G CX-7 HCAs): delivers rank r's partial to neighbors.
 *  - Hop 2 (CW relay of prev_rank's freshly landed partial): delivers opposite rank's partial.
 *  - ZERO memcpy, ZERO CPU BF16 math -> GPU fuses exact fixed-order ((p0+p1)+(p2+p3)) into mHC post-update! */
int wenfeng_ring4_allgather4_bf16(void* handle, size_t n_elems, int buf_idx) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (n_elems == 0) return -1;
    const size_t nbytes = n_elems * 2ULL;
    /* Fixed 8 MiB per-rank slot stride (> max M_pad=512 * 10 KiB = 5 MiB):
     * mathematically guarantees cuBLASLt M_pad=(M+127)&~127 tail writes NEVER touch neighbor slots! */
    const size_t stride = 8ULL * 1024ULL * 1024ULL; /* 8 MiB/rank -> supports M <= 512 (C=64!) */
    if (nbytes > stride) return -2;

    const int rank = h->rank;
    const int prev_rank = (rank + 3) & 3;
    const int next_rank = (rank + 1) & 3;
    const size_t base     = LIVE_DATA_OFF + ((buf_idx & 1) ? (64ULL * 1024ULL * 1024ULL) : (32ULL * 1024ULL * 1024ULL));
    const size_t my_off   = base + (size_t)rank * stride;
    const size_t prev_off = base + (size_t)prev_rank * stride;
    const size_t next_off = base + (size_t)next_rank * stride;
    const size_t half0    = (nbytes / 2ULL) & ~63ULL;
    const size_t half1    = nbytes - half0;
    const size_t q0       = (half0 / 2ULL) & ~63ULL;
    const size_t q1       = half0 - q0;
    const size_t q2       = (half1 / 2ULL) & ~63ULL;
    const size_t q3       = half1 - q2;
    const int do_inl      = (half0 <= 4096ULL && half1 <= 4096ULL) ? 1 : 0;
    const int do_inl_h2   = (q0 <= 4096ULL && q1 <= 4096ULL && q2 <= 4096ULL && q3 <= 4096ULL) ? 1 : 0;

    const uint64_t seq = h->bidir_seq++;
    const size_t fslot = (size_t)(seq & 7ULL);
    const size_t rx_fbase = LIVE_FLAG_OFF + 1024ULL + ((buf_idx & 1) ? 64ULL : 0ULL);
    volatile uint64_t* f_cw  = (volatile uint64_t*)(h->slab + rx_fbase + 0ULL);
    volatile uint64_t* f_ccw = (volatile uint64_t*)(h->slab + rx_fbase + 16ULL);
    volatile uint64_t* f_h2  = (volatile uint64_t*)(h->slab + rx_fbase + 32ULL);
    uint64_t* tx_f = (uint64_t*)(h->slab + LIVE_FLAG_OFF + 1152ULL + fslot * 64ULL);

    const int force_sig = (fslot == 7) ? 1 : 0;
    int sn0 = 0, sn1 = 0, sp0 = 0, sp1 = 0, sh0 = 0, sh1 = 0, sh2 = 0, sh3 = 0;

    const uint64_t ep1 = ++h->epoch;
    const uint64_t ep2 = ++h->epoch;

    /* Hop 1: Simultaneous CW + CCW across all 4 CX-7 rails (local_off == remote_off == my_off!) */
    if (post_write_and_flag_opt(&h->next_r[0], h->slab, my_off,         my_off,         half0,
                                rx_fbase + 0ULL,  &tx_f[0], ep1, 0, do_inl, &sn0) != 0) { ring4_latch_fault(h, -3); return -3; }
    if (post_write_and_flag_opt(&h->next_r[1], h->slab, my_off + half0, my_off + half0, half1,
                                rx_fbase + 8ULL,  &tx_f[1], ep1, 0, do_inl, &sn1) != 0) { ring4_latch_fault(h, -4); return -4; }
    if (post_write_and_flag_opt(&h->prev_r[0], h->slab, my_off,         my_off,         half0,
                                rx_fbase + 16ULL, &tx_f[2], ep1, 0, do_inl, &sp0) != 0) { ring4_latch_fault(h, -5); return -5; }
    if (post_write_and_flag_opt(&h->prev_r[1], h->slab, my_off + half0, my_off + half0, half1,
                                rx_fbase + 24ULL, &tx_f[3], ep1, 0, do_inl, &sp1) != 0) { ring4_latch_fault(h, -6); return -6; }

    /* Hop 2: Full-Duplex 4-HCA Split!
     *  - Relay prev_rank's [0..half0) CW over next_r[0,1] (q0 + q1) -> opp's [0..half0) on next_rank
     *  - Relay next_rank's [half0..nbytes) CCW over prev_r[0,1] (q2 + q3) -> opp's [half0..nbytes) on prev_rank
     *  Cuts Hop 2 wire time in HALF -> 1.5x total wire volume instead of 2.0x (-25% RDMA, 100% 0-ULP BINV=1!) */
    int h2_cw = 0, h2_ccw = 0;
    double deadline = 0.0;
    uint32_t spins = 0;
    while (!h2_cw || !h2_ccw) {
        if (!h2_cw && __atomic_load_n(&f_cw[0], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag_opt(&h->next_r[0], h->slab, prev_off,      prev_off,      q0,
                                        rx_fbase + 32ULL, &tx_f[4], ep2, force_sig, do_inl_h2, &sh0) != 0) { ring4_latch_fault(h, -7); return -7; }
            if (post_write_and_flag_opt(&h->next_r[1], h->slab, prev_off + q0, prev_off + q0, q1,
                                        rx_fbase + 40ULL, &tx_f[5], ep2, force_sig, do_inl_h2, &sh1) != 0) { ring4_latch_fault(h, -8); return -8; }
            h2_cw = 1;
        }
        if (!h2_ccw && __atomic_load_n(&f_ccw[1], __ATOMIC_ACQUIRE) >= ep1) {
            if (post_write_and_flag_opt(&h->prev_r[0], h->slab, next_off + half0,      next_off + half0,      q2,
                                        rx_fbase + 48ULL, &tx_f[6], ep2, force_sig, do_inl_h2, &sh2) != 0) { ring4_latch_fault(h, -7); return -7; }
            if (post_write_and_flag_opt(&h->prev_r[1], h->slab, next_off + half0 + q2, next_off + half0 + q2, q3,
                                        rx_fbase + 56ULL, &tx_f[7], ep2, force_sig, do_inl_h2, &sh3) != 0) { ring4_latch_fault(h, -8); return -8; }
            h2_ccw = 1;
        }
        if (!h2_cw || !h2_ccw) {
            if ((++spins & 4095u) == 0) {
                if (deadline == 0.0) deadline = now_us() + 5000000.0;
                else if (now_us() > deadline) { ring4_latch_fault(h, -9); return -9; }
            }
        }
    }

    if (wait_flag(&f_cw[1],  ep1) != 0 || wait_flag(&f_ccw[0], ep1) != 0) { ring4_latch_fault(h, -10); return -10; }
    if (wait_flag(&f_h2[0],  ep2) != 0 || wait_flag(&f_h2[1],  ep2) != 0 ||
        wait_flag(&f_h2[2],  ep2) != 0 || wait_flag(&f_h2[3],  ep2) != 0) { ring4_latch_fault(h, -11); return -11; }

    if ((sn0 && drain_one_cq(&h->next_r[0]) != 0) || (sn1 && drain_one_cq(&h->next_r[1]) != 0) ||
        (sp0 && drain_one_cq(&h->prev_r[0]) != 0) || (sp1 && drain_one_cq(&h->prev_r[1]) != 0) ||
        (sh0 && drain_one_cq(&h->next_r[0]) != 0) || (sh1 && drain_one_cq(&h->next_r[1]) != 0) ||
        (sh2 && drain_one_cq(&h->prev_r[0]) != 0) || (sh3 && drain_one_cq(&h->prev_r[1]) != 0)) {
        ring4_latch_fault(h, -12);
        return -12;
    }
    return 0;
}

/* Zero-Thread In-Graph GPU-Triggered CX-7 AllGather4 Mailbox Proxy!
 * Serves `n_ops` back-to-back GPU-triggered RDMA ops inside ONE single CUDA Graph segment with
 * zero host-GPU cudaStreamSynchronize round-trips across all 13/26 layers! */
int wenfeng_ring4_mailbox_serve_ag4(void* handle, int n_ops) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (n_ops <= 0) return -1;
    WenfengRdmaMailbox* mb = (WenfengRdmaMailbox*)(h->slab + LIVE_DATA_OFF + LIVE_MAILBOX_OFF);
    for (int i = 0; i < n_ops; ++i) {
        const uint64_t want = ++h->mailbox_seq;
        double deadline = 0.0;
        uint32_t spins = 0;
        while (__atomic_load_n(&mb->gpu_req_seq, __ATOMIC_ACQUIRE) < want) {
            if ((++spins & 4095u) == 0u) {
                if (deadline == 0.0) deadline = now_us() + 8000000.0;
                else if (now_us() > deadline) {
                    ring4_latch_fault(h, -20);
                    /* Set abort_flag and advance cpu_ack_seq past any remaining ops in this segment
                     * so the GPU never deadlocks waiting on a failed mailbox sequence. */
                    __atomic_store_n(&mb->abort_flag, 1u, __ATOMIC_RELEASE);
                    __atomic_store_n(&mb->cpu_ack_seq, want + (uint64_t)n_ops + 64ULL, __ATOMIC_RELEASE);
                    return -20;
                }
            }
        }
        const size_t n_elems = (size_t)__atomic_load_n(&mb->req_elems, __ATOMIC_RELAXED);
        const int buf_idx    = (int)__atomic_load_n(&mb->req_buf_idx, __ATOMIC_RELAXED);
        int rc = wenfeng_ring4_allgather4_bf16(handle, n_elems, buf_idx);
        if (rc != 0) {
            ring4_latch_fault(h, rc);
            __atomic_store_n(&mb->abort_flag, 1u, __ATOMIC_RELEASE);
            __atomic_store_n(&mb->cpu_ack_seq, want + (uint64_t)n_ops + 64ULL, __ATOMIC_RELEASE);
            return rc;
        }
        __atomic_store_n(&mb->cpu_ack_seq, want, __ATOMIC_RELEASE);
    }
    return 0;
}

int wenfeng_ring4_allreduce_f32(void* handle, float* buf, size_t n_floats) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (!buf || n_floats == 0 || n_floats * 4 > LIVE_DATA_BYTES) return -1;
    const size_t nbytes = n_floats * 4;
    if (nbytes <= RING4_2HOP_F32_MAX_BYTES && (nbytes & 15ULL) == 0) {
        int rc = ring4_allreduce_bidir_2hop_f32(
            h->rank, h->next_r, h->prev_r, h->slab, nbytes,
            buf, buf, LIVE_DATA_OFF, LIVE_RX_F32_OFF, LIVE_FLAG_OFF, &h->epoch, &h->bidir_seq_f32, 0);
        if (rc != 0) ring4_latch_fault(h, rc);
        return rc;
    }
    const size_t pad_bytes = (nbytes + 1023ULL) & ~1023ULL;
    memcpy(h->slab + LIVE_DATA_OFF, buf, nbytes);
    if (pad_bytes > nbytes) memset(h->slab + LIVE_DATA_OFF + nbytes, 0, pad_bytes - nbytes);
    int rc = ring4_allreduce_bidir_4hca(
        h->rank, h->next_r, h->prev_r, h->slab, pad_bytes,
        LIVE_DATA_OFF, LIVE_RX_OFF, LIVE_FLAG_OFF, &h->epoch, 0);
    if (rc != 0) { ring4_latch_fault(h, rc); return rc; }
    memcpy(buf, h->slab + LIVE_DATA_OFF, nbytes);
    return 0;
}

static int wait_flag_cmd_idle(volatile uint64_t* flag_ptr, uint64_t epoch, int tcp_fd, double timeout_us, const char* site) {
    /* Fast active spin (~25 ms) for 3.5 us decode/prefill wakeup, then 200 us sleep (0% idle CPU!)
     * with periodic peer-alive TCP poll + peek so workers exit promptly on head disconnect or power loss
     * (TCP_KEEPALIVE detects silent peer power-loss in ~25s and surfaces POLLERR/POLLHUP/ETIMEDOUT).
     * `timeout_us == 0.0` is used for inter-request idle command waits (f_cw/f_ccw) so an idle cluster
     * never kills its workers after 2 minutes of zero traffic; `timeout_us > 0.0` (120 s) is used for
     * ring credit ACK waits (f_ack) where a command is actively in flight and a dead rank 1/2 would
     * otherwise stall the ACK chain indefinitely. */
    const double deadline = (timeout_us > 0.0) ? (now_us() + timeout_us) : 0.0;
    for (uint32_t sp = 0; sp < 400000u; ++sp) {
        if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= epoch) return 0;
    }
    uint32_t sleeps = 0;
    for (;;) {
        if (__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) >= epoch) return 0;
        usleep(200);
        if ((++sleeps & 511u) == 0) {
            if (deadline > 0.0 && now_us() > deadline) {
                /* Fault diagnostics: distinguish bounded-deadline expiry from TCP peer faults.
                 * Only fires when timeout_us > 0 (active-command ACK waits); idle f_cw/f_ccw
                 * waits (timeout_us == 0) stay unbounded by design — timeout_us semantics
                 * (0.0 idle / 120s ack) are UNCHANGED by this port. */
                fprintf(stderr, "[WenFeng Ring4 FAULT] wait_flag_cmd_idle TIMEOUT timeout_us=%.0f site=%s fd=%d\n",
                        timeout_us, site, tcp_fd);
                return -1;
            }
            if (tcp_fd >= 0) {
                struct pollfd pfd;
                pfd.fd = tcp_fd;
                pfd.events = POLLIN | POLLERR | POLLHUP;
                pfd.revents = 0;
                int prc = poll(&pfd, 1, 0);
                if (prc > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
                    fprintf(stderr, "[WenFeng Ring4 FAULT] wait_flag_cmd_idle peer TCP fault site=%s fd=%d revents=0x%x\n",
                            site, tcp_fd, pfd.revents);
                    return -1;
                }
                uint8_t probe = 0;
                ssize_t r = recv(tcp_fd, &probe, 1, MSG_PEEK | MSG_DONTWAIT);
                if (r == 0 || (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                    fprintf(stderr, "[WenFeng Ring4 FAULT] wait_flag_cmd_idle peer closed/err site=%s fd=%d r=%zd errno=%d\n",
                            site, tcp_fd, r, errno);
                    return -1;
                }
            }
        }
    }
}

int wenfeng_ring4_bcast_cmd(void* handle, void* buf, size_t nbytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (!buf || nbytes == 0) return -1;
    /* 64-slot x 64 KiB Race-Free 2-Hop RDMA Command Broadcast (3.5 us vs 250 us TCP):
     *   - Per-slot flags f_cw[slot]/f_ccw[slot] (64 independent flags, zero cross-slot clobber!)
     *   - Every 32 commands ((ep & 31) == 0), a 3-us ring credit ACK (1->2->3->0 on next_r[0])
     *     guarantees rank 0 is NEVER >31 commands ahead of any worker (impossible to wrap 64 slots!).
     *   - Commands > 64 KiB (only rare huge prefill payloads) use TCP directly. */
    const size_t CMD_SLOT_BYTES = 65536ULL; /* 64 KiB x 64 = 4 MiB in [513..517 MiB] of 528 MiB slab */
    if (nbytes <= CMD_SLOT_BYTES) {
        const size_t CMD_FLAG_OFF  = LIVE_FLAG_OFF + 4096ULL;
        const size_t CMD_CW_OFF    = CMD_FLAG_OFF + 0ULL;     /* 64 x 8B = 512B */
        const size_t CMD_CCW_OFF   = CMD_FLAG_OFF + 512ULL;   /* 64 x 8B = 512B */
        const size_t CMD_ACK_OFF   = CMD_FLAG_OFF + 1024ULL;  /* 8B ring credit ack */
        const size_t CMD_TX_OFF    = CMD_FLAG_OFF + 2048ULL;  /* 64 x 24B */
        const size_t CMD_DATA_BASE = LIVE_FLAG_OFF + 1048576ULL;
        const size_t slot = (size_t)((h->cmd_seq++) & 63ULL);
        const size_t slot_off = CMD_DATA_BASE + slot * CMD_SLOT_BYTES;
        const uint64_t ep = ++h->cmd_epoch;
        volatile uint64_t* f_cw  = (volatile uint64_t*)(h->slab + CMD_CW_OFF  + slot * 8ULL);
        volatile uint64_t* f_ccw = (volatile uint64_t*)(h->slab + CMD_CCW_OFF + slot * 8ULL);
        volatile uint64_t* f_ack = (volatile uint64_t*)(h->slab + CMD_ACK_OFF);
        uint64_t* tx_f = (uint64_t*)(h->slab + CMD_TX_OFF + slot * 32ULL);

        if (h->rank == 0) {
            memcpy(h->slab + slot_off, buf, nbytes);
            if (post_write_and_flag(&h->next_r[0], h->slab, slot_off, slot_off, nbytes,
                                    CMD_CW_OFF + slot * 8ULL, &tx_f[0], ep) != 0) {
                ring4_fault_log(0, "bcast_cmd rank0 post CW", ep, &h->next_r[0], -2);
                ring4_latch_fault(h, -2); return -2; }
            if (post_write_and_flag(&h->prev_r[0], h->slab, slot_off, slot_off, nbytes,
                                    CMD_CCW_OFF + slot * 8ULL, &tx_f[1], ep) != 0) {
                ring4_fault_log(0, "bcast_cmd rank0 post CCW", ep, &h->prev_r[0], -2);
                ring4_latch_fault(h, -2); return -2; }
            if (drain_one_cq(&h->next_r[0]) != 0 || drain_one_cq(&h->prev_r[0]) != 0) {
                ring4_fault_log(0, "bcast_cmd rank0 drain", ep, &h->next_r[0], -2);
                ring4_latch_fault(h, -2); return -2; }
            if ((ep & 31ULL) == 0ULL) {
                /* Active in-flight ring credit ACK: bound at 120s so a dead rank 1/2 cannot hang rank 0. */
                if (wait_flag_cmd_idle(f_ack, ep, h->peer_fds[3], 120000000.0, "rank0 ack-wait") != 0) {
                    ring4_fault_log(0, "bcast_cmd rank0 ack-wait", ep, &h->next_r[0], -2);
                    ring4_latch_fault(h, -2); return -2; }
            }
        } else if (h->rank == 1) {
            if (wait_flag_cmd_idle(f_cw, ep, h->peer_fds[0], 0.0, "rank1 cw-wait") != 0) {
                ring4_fault_log(1, "bcast_cmd rank1 cw-wait", ep, &h->next_r[0], -3);
                ring4_latch_fault(h, -3); return -3; }
            if (post_write_and_flag(&h->next_r[0], h->slab, slot_off, slot_off, nbytes,
                                    CMD_CW_OFF + slot * 8ULL, &tx_f[0], ep) != 0) {
                ring4_fault_log(1, "bcast_cmd rank1 post CW", ep, &h->next_r[0], -3);
                ring4_latch_fault(h, -3); return -3; }
            memcpy(buf, h->slab + slot_off, nbytes);
            if (drain_one_cq(&h->next_r[0]) != 0) {
                ring4_fault_log(1, "bcast_cmd rank1 drain", ep, &h->next_r[0], -3);
                ring4_latch_fault(h, -3); return -3; }
            if ((ep & 31ULL) == 0ULL) {
                if (post_write_and_flag(&h->next_r[0], h->slab, 0, 0, 0,
                                        CMD_ACK_OFF, &tx_f[2], ep) != 0) {
                    ring4_fault_log(1, "bcast_cmd rank1 ack post", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
                if (drain_one_cq(&h->next_r[0]) != 0) {
                    ring4_fault_log(1, "bcast_cmd rank1 ack drain", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
            }
        } else if (h->rank == 2) {
            if (wait_flag_cmd_idle(f_cw, ep, h->peer_fds[0], 0.0, "rank2 cw-wait") != 0) {
                ring4_fault_log(2, "bcast_cmd rank2 cw-wait", ep, &h->next_r[0], -3);
                ring4_latch_fault(h, -3); return -3; }
            memcpy(buf, h->slab + slot_off, nbytes);
            if ((ep & 31ULL) == 0ULL) {
                if (wait_flag_cmd_idle(f_ack, ep, h->peer_fds[0], 120000000.0, "rank2 ack-wait") != 0) {
                    ring4_fault_log(2, "bcast_cmd rank2 ack-wait", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
                if (post_write_and_flag(&h->next_r[0], h->slab, 0, 0, 0,
                                        CMD_ACK_OFF, &tx_f[2], ep) != 0) {
                    ring4_fault_log(2, "bcast_cmd rank2 ack post", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
                if (drain_one_cq(&h->next_r[0]) != 0) {
                    ring4_fault_log(2, "bcast_cmd rank2 ack drain", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
            }
        } else {
            if (wait_flag_cmd_idle(f_ccw, ep, h->peer_fds[0], 0.0, "rank3 ccw-wait") != 0) {
                ring4_fault_log(3, "bcast_cmd rank3 ccw-wait", ep, &h->next_r[0], -3);
                ring4_latch_fault(h, -3); return -3; }
            memcpy(buf, h->slab + slot_off, nbytes);
            if ((ep & 31ULL) == 0ULL) {
                if (wait_flag_cmd_idle(f_ack, ep, h->peer_fds[0], 120000000.0, "rank3 ack-wait") != 0) {
                    ring4_fault_log(3, "bcast_cmd rank3 ack-wait", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
                if (post_write_and_flag(&h->next_r[0], h->slab, 0, 0, 0,
                                        CMD_ACK_OFF, &tx_f[2], ep) != 0) {
                    ring4_fault_log(3, "bcast_cmd rank3 ack post", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
                if (drain_one_cq(&h->next_r[0]) != 0) {
                    ring4_fault_log(3, "bcast_cmd rank3 ack drain", ep, &h->next_r[0], -3);
                    ring4_latch_fault(h, -3); return -3; }
            }
        }
        return 0;
    }
    /* Large command (>64 KiB: vision embeddings, LoRA bundles, >16K prompts): bounded transfer
     * with a progress-based idle timeout so silent peer failure cannot stall the
     * cluster for 15+ min, while a slow-but-progressing peer is no longer false-aborted by a
     * fixed 30 s wall clock. */
    if (h->rank == 0) {
        for (int r = 1; r < 4; ++r) {
            int rc = sock_xfer_bounded(h->peer_fds[r], buf, nbytes, 1);
            if (rc != 0) {
                /* Fault log kept; transfer uses the bounded primitive
                 * (sock_xfer_bounded: 30s no-progress + 300s cap). */
                fprintf(stderr, "[WenFeng Ring4 FAULT] rank=0 site=bcast_cmd large TCP send peer=%d nbytes=%zu errno=%d(%s)\n",
                        r, nbytes, errno, strerror(errno));
                ring4_latch_fault(h, -2);
                return -2;
            }
        }
    } else {
        int rc = sock_xfer_bounded(h->peer_fds[0], buf, nbytes, 0);
        if (rc != 0) {
            /* Fault log kept; transfer uses the bounded primitive
             * (sock_xfer_bounded: 30s no-progress + 300s cap). */
            fprintf(stderr, "[WenFeng Ring4 FAULT] rank=%d site=bcast_cmd large TCP recv nbytes=%zu errno=%d(%s)\n",
                    h->rank, nbytes, errno, strerror(errno));
            ring4_latch_fault(h, -3);
            return -3;
        }
    }
    return 0;
}

/* 3-us RDMA Ring-Credit ACK (1 -> 2 -> 3 -> 0) guaranteeing every worker has copied out of slab
 * before rank 0 reuses LIVE_DATA_OFF (eliminates 150-us TCP barriers during pure-HF weight streaming!). */
static int ring4_rdma_credit_ack(WenfengRing4Handle* h, uint64_t ep) {
    const size_t ACK_OFF = LIVE_FLAG_OFF + 512ULL;
    volatile uint64_t* f_ack = (volatile uint64_t*)(h->slab + ACK_OFF);
    uint64_t* tx_ack = (uint64_t*)(h->slab + LIVE_FLAG_OFF + 520ULL);
    if (h->rank == 0) {
        if (wait_flag(f_ack, ep) != 0) return -20;
    } else if (h->rank == 1) {
        if (post_write_and_flag(&h->next_r[0], h->slab, 0, 0, 0, ACK_OFF, tx_ack, ep) != 0) return -21;
        if (drain_one_cq(&h->next_r[0]) != 0) return -22;
    } else {
        if (wait_flag(f_ack, ep) != 0) return -23;
        if (post_write_and_flag(&h->next_r[0], h->slab, 0, 0, 0, ACK_OFF, tx_ack, ep) != 0) return -24;
        if (drain_one_cq(&h->next_r[0]) != 0) return -25;
    }
    return 0;
}

int wenfeng_ring4_bcast_bytes(void* handle, void* buf, size_t nbytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (!buf || nbytes == 0 || nbytes > 64ULL * 1024ULL * 1024ULL) return -1;
    const size_t pad_bytes = (nbytes + 127ULL) & ~127ULL;
    const size_t DATA_OFF  = LIVE_DATA_OFF;
    const size_t FLAG_OFF  = LIVE_FLAG_OFF;
    if (h->rank == 0) {
        memcpy(h->slab + DATA_OFF, buf, nbytes);
        if (pad_bytes > nbytes) memset(h->slab + DATA_OFF + nbytes, 0, pad_bytes - nbytes);
    }
    int rc = ring4_bcast_2hop(h->rank, h->next_r, h->prev_r, h->slab, pad_bytes, DATA_OFF, FLAG_OFF, &h->epoch);
    if (rc != 0) { ring4_latch_fault(h, rc); return rc; }
    if (h->rank != 0) {
        memcpy(buf, h->slab + DATA_OFF, nbytes);
    }
    rc = ring4_rdma_credit_ack(h, h->epoch);
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

/* Native 200GbE 4-Rail 2-Hop RDMA Scatter: Rank 0 sends ONLY each worker's 1/4 shard!
 * Cuts TP4 weight-streaming RDMA volume by 4x vs broadcast + 3-us RDMA credit ACK (0 TCP barriers).
 * `per_rank_bytes` <= 64 MiB (4 x 64 MiB = 256 MiB == LIVE_DATA_BYTES). */
int wenfeng_ring4_scatter_bytes(void* handle, const void* send_4x, void* recv_buf, size_t per_rank_bytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    /* Cap at 60 MiB/rank so OFF3 (192 MiB) + 60 MiB = 252 MiB stays 4 MiB below LIVE_MAILBOX_OFF (256 MiB - 4 KiB)! */
    if (!recv_buf || per_rank_bytes == 0 || per_rank_bytes > 60ULL * 1024ULL * 1024ULL) return -1;
    if (h->rank == 0 && !send_4x) return -1;

    const size_t pad = (per_rank_bytes + 127ULL) & ~127ULL;
    const size_t half0 = (pad / 2) & ~63ULL;
    const size_t half1 = pad - half0;
    const size_t SLOT = 64ULL * 1024ULL * 1024ULL;
    const size_t OFF1 = LIVE_DATA_OFF + 1ULL * SLOT;
    const size_t OFF2 = LIVE_DATA_OFF + 2ULL * SLOT;
    const size_t OFF3 = LIVE_DATA_OFF + 3ULL * SLOT;
    const size_t FLAG_OFF = LIVE_FLAG_OFF;
    const uint64_t ep = ++h->epoch;

    volatile uint64_t* f_r1 = (volatile uint64_t*)(h->slab + FLAG_OFF + 16ULL); /* [0..1] */
    volatile uint64_t* f_r3 = (volatile uint64_t*)(h->slab + FLAG_OFF + 32ULL); /* [0..1] */
    volatile uint64_t* f_r2 = (volatile uint64_t*)(h->slab + FLAG_OFF + 48ULL); /* [0..1] */
    uint64_t* tx_f = (uint64_t*)(h->slab + FLAG_OFF + 288ULL);                  /* [0..5] */

    if (h->rank == 0) {
        const uint8_t* src = (const uint8_t*)send_4x;
        memcpy(recv_buf, src, per_rank_bytes);
        memcpy(h->slab + OFF1, src + 1ULL * per_rank_bytes, per_rank_bytes);
        memcpy(h->slab + OFF2, src + 2ULL * per_rank_bytes, per_rank_bytes);
        memcpy(h->slab + OFF3, src + 3ULL * per_rank_bytes, per_rank_bytes);
        if (pad > per_rank_bytes) {
            memset(h->slab + OFF1 + per_rank_bytes, 0, pad - per_rank_bytes);
            memset(h->slab + OFF2 + per_rank_bytes, 0, pad - per_rank_bytes);
            memset(h->slab + OFF3 + per_rank_bytes, 0, pad - per_rank_bytes);
        }
        /* Post Rank 2's shard FIRST on CW so Rank 1 forwards it to Rank 2 while receiving Rank 1's shard! */
        if (post_write_and_flag(&h->next_r[0], h->slab, OFF2, OFF2, half0, FLAG_OFF + 48ULL, &tx_f[0], ep) != 0) { ring4_latch_fault(h, -2); return -2; }
        if (post_write_and_flag(&h->next_r[1], h->slab, OFF2 + half0, OFF2 + half0, half1, FLAG_OFF + 56ULL, &tx_f[1], ep) != 0) { ring4_latch_fault(h, -3); return -3; }
        if (post_write_and_flag(&h->prev_r[0], h->slab, OFF3, OFF3, half0, FLAG_OFF + 32ULL, &tx_f[2], ep) != 0) { ring4_latch_fault(h, -4); return -4; }
        if (post_write_and_flag(&h->prev_r[1], h->slab, OFF3 + half0, OFF3 + half0, half1, FLAG_OFF + 40ULL, &tx_f[3], ep) != 0) { ring4_latch_fault(h, -5); return -5; }
        if (post_write_and_flag(&h->next_r[0], h->slab, OFF1, OFF1, half0, FLAG_OFF + 16ULL, &tx_f[4], ep) != 0) { ring4_latch_fault(h, -6); return -6; }
        if (post_write_and_flag(&h->next_r[1], h->slab, OFF1 + half0, OFF1 + half0, half1, FLAG_OFF + 24ULL, &tx_f[5], ep) != 0) { ring4_latch_fault(h, -7); return -7; }
        /* Drain 2 CQEs each on next_r[0..1], 1 CQE each on prev_r[0..1] */
        if (drain_one_cq(&h->next_r[0]) != 0 || drain_one_cq(&h->next_r[0]) != 0 ||
            drain_one_cq(&h->next_r[1]) != 0 || drain_one_cq(&h->next_r[1]) != 0 ||
            drain_one_cq(&h->prev_r[0]) != 0 || drain_one_cq(&h->prev_r[1]) != 0) { ring4_latch_fault(h, -8); return -8; }
    } else if (h->rank == 1) {
        /* Wait for Rank 2's shard and immediately forward CW to Rank 2 */
        if (wait_flag(&f_r2[0], ep) != 0 || wait_flag(&f_r2[1], ep) != 0) { ring4_latch_fault(h, -9); return -9; }
        if (post_write_and_flag(&h->next_r[0], h->slab, OFF2, OFF2, half0, FLAG_OFF + 48ULL, &tx_f[0], ep) != 0) { ring4_latch_fault(h, -10); return -10; }
        if (post_write_and_flag(&h->next_r[1], h->slab, OFF2 + half0, OFF2 + half0, half1, FLAG_OFF + 56ULL, &tx_f[1], ep) != 0) { ring4_latch_fault(h, -11); return -11; }
        /* While forwarding to Rank 2, receive & copy Rank 1's own shard */
        if (wait_flag(&f_r1[0], ep) != 0 || wait_flag(&f_r1[1], ep) != 0) { ring4_latch_fault(h, -12); return -12; }
        memcpy(recv_buf, h->slab + OFF1, per_rank_bytes);
        if (drain_one_cq(&h->next_r[0]) != 0 || drain_one_cq(&h->next_r[1]) != 0) { ring4_latch_fault(h, -13); return -13; }
    } else if (h->rank == 2) {
        if (wait_flag(&f_r2[0], ep) != 0 || wait_flag(&f_r2[1], ep) != 0) { ring4_latch_fault(h, -14); return -14; }
        memcpy(recv_buf, h->slab + OFF2, per_rank_bytes);
    } else {
        if (wait_flag(&f_r3[0], ep) != 0 || wait_flag(&f_r3[1], ep) != 0) { ring4_latch_fault(h, -15); return -15; }
        memcpy(recv_buf, h->slab + OFF3, per_rank_bytes);
    }
    int ack_rc = ring4_rdma_credit_ack(h, ep);
    if (ack_rc != 0) ring4_latch_fault(h, ack_rc);
    return ack_rc;
}

static int ring4_allgather_inplace_bytes_impl(WenfengRing4Handle* h, size_t byte_off, size_t chunk_bytes) {
    if (!h) return -1;
    if (ring4_is_faulted(h)) return -21;
    if (chunk_bytes == 0 || (chunk_bytes & 255ULL) != 0) return -1;
    if (byte_off + chunk_bytes * 4ULL > LIVE_MAILBOX_OFF) return -2;
    int rc = ring4_allgather_chunk_bidir_4hca(
        h->rank, h->next_r, h->prev_r, h->slab, chunk_bytes,
        LIVE_DATA_OFF + byte_off, LIVE_FLAG_OFF, &h->epoch);
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

int wenfeng_ring4_allgather_inplace_bytes(void* handle, size_t byte_off, size_t chunk_bytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    return ring4_allgather_inplace_bytes_impl(h, byte_off, chunk_bytes);
}

static int ring4_reducescatter_inplace_bf16_impl(WenfengRing4Handle* h, size_t byte_off, size_t total_elems) {
    if (!h) return -1;
    if (ring4_is_faulted(h)) return -21;
    if (total_elems == 0 || (total_elems & 3ULL) != 0) return -1;
    const size_t chunk_bytes = (total_elems / 4ULL) * 2ULL;
    if ((chunk_bytes & 255ULL) != 0 || byte_off + chunk_bytes * 4ULL > LIVE_MAILBOX_OFF) return -2;
    int rc = ring4_reducescatter_bidir_4hca(
        h->rank, h->next_r, h->prev_r, h->slab, chunk_bytes,
        LIVE_DATA_OFF + byte_off, LIVE_RX_OFF + byte_off, LIVE_FLAG_OFF, &h->epoch, 1);
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

int wenfeng_ring4_reducescatter_inplace_bf16(void* handle, size_t byte_off, size_t total_elems) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    return ring4_reducescatter_inplace_bf16_impl(h, byte_off, total_elems);
}

int wenfeng_ring4_alltoall_inplace(void* handle, size_t byte_off, size_t chunk_bytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (chunk_bytes == 0 || (chunk_bytes & 255ULL) != 0) return -1;
    if (byte_off + chunk_bytes * 5ULL > LIVE_MAILBOX_OFF) return -2;
    int rc = ring4_alltoall_4hca(
        h->rank, h->next_r, h->prev_r, h->slab, chunk_bytes,
        LIVE_DATA_OFF + byte_off, LIVE_RX_OFF + byte_off, LIVE_FLAG_OFF, &h->epoch, 0, 1);
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

static int ring4_alltoall_zerocopy_impl(WenfengRing4Handle* h, size_t byte_off, size_t chunk_bytes) {
    if (!h) return -1;
    if (ring4_is_faulted(h)) return -21;
    if (chunk_bytes == 0 || (chunk_bytes & 255ULL) != 0) return -1;
    if (byte_off + chunk_bytes * 5ULL > LIVE_MAILBOX_OFF) return -2;
    int rc = ring4_alltoall_4hca(
        h->rank, h->next_r, h->prev_r, h->slab, chunk_bytes,
        LIVE_DATA_OFF + byte_off, LIVE_RX_OFF + byte_off, LIVE_FLAG_OFF, &h->epoch, 1, (byte_off == 0) ? 1 : 0);
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

int wenfeng_ring4_alltoall_zerocopy(void* handle, size_t byte_off, size_t chunk_bytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    return ring4_alltoall_zerocopy_impl(h, byte_off, chunk_bytes);
}

int wenfeng_ring4_bcast_from_rank_inplace(void* handle, int src_rank, size_t byte_off, size_t nbytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (src_rank < 0 || src_rank > 3 || nbytes == 0) return -1;
    const size_t pad_bytes = (nbytes + 127ULL) & ~127ULL;
    if (byte_off + pad_bytes > LIVE_MAILBOX_OFF) return -2;
    /* 2-way RTR handshake prevents src_rank from overwriting LIVE_DATA_OFF on peers
     * that are still unpacking the previous rank's broadcast slice. */
    int rtr_rc = ring4_rtr_sync_2way(h->next_r, h->prev_r, h->slab, LIVE_FLAG_OFF, &h->epoch);
    if (rtr_rc != 0) { ring4_latch_fault(h, rtr_rc); return rtr_rc; }
    int rc = ring4_bcast_2hop_from(
        h->rank, src_rank, h->next_r, h->prev_r, h->slab, pad_bytes,
        LIVE_DATA_OFF + byte_off, LIVE_FLAG_OFF, &h->epoch);
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

int wenfeng_ring4_allgather_bytes(void* handle, const void* send_ptr, void* recv_4x_ptr, size_t chunk_bytes) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    if (!send_ptr || !recv_4x_ptr || chunk_bytes == 0) return -1;
    const size_t pad_chunk = (chunk_bytes + 255ULL) & ~255ULL;
    if (pad_chunk * 4ULL > LIVE_MAILBOX_OFF) return -2;
    const size_t DATA_OFF  = LIVE_DATA_OFF;
    const size_t FLAG_OFF  = LIVE_FLAG_OFF;
    memcpy(h->slab + DATA_OFF + (size_t)h->rank * pad_chunk, send_ptr, chunk_bytes);
    if (pad_chunk > chunk_bytes) {
        memset(h->slab + DATA_OFF + (size_t)h->rank * pad_chunk + chunk_bytes, 0, pad_chunk - chunk_bytes);
    }
    int rc = ring4_allgather_chunk_bidir_4hca(
        h->rank, h->next_r, h->prev_r, h->slab, pad_chunk, DATA_OFF, FLAG_OFF, &h->epoch);
    if (rc != 0) { ring4_latch_fault(h, rc); return rc; }
    for (int r = 0; r < 4; ++r) {
        memcpy((uint8_t*)recv_4x_ptr + (size_t)r * chunk_bytes,
               h->slab + DATA_OFF + (size_t)r * pad_chunk, chunk_bytes);
    }
    return 0;
}

static int ring4_async_submit(WenfengRing4Handle* h, int op, size_t off, size_t arg) {
    if (!h) return -1;
    if (ring4_is_faulted(h)) return -21;
    if (ring4_async_ensure(h) != 0) {
        ring4_latch_fault(h, -1);
        return -1;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    ts.tv_sec += 30;
    pthread_mutex_lock(&h->async_mu);
    int timed_out = 0;
    while (h->async_busy) {
        if (pthread_cond_timedwait(&h->async_cv_done, &h->async_mu, &ts) == ETIMEDOUT) {
            timed_out = 1;
            break;
        }
    }
    if (timed_out) {
        ring4_latch_fault(h, -25);
        pthread_mutex_unlock(&h->async_mu);
        return -25;
    }
    if (h->async_rc != 0 || ring4_is_faulted(h)) {
        int err = (h->async_rc != 0) ? h->async_rc : -21;
        ring4_latch_fault(h, err);
        pthread_mutex_unlock(&h->async_mu);
        return err;
    }
    h->async_op = op;
    h->async_off = off;
    h->async_arg = arg;
    h->async_busy = 1;
    pthread_cond_signal(&h->async_cv_go);
    pthread_mutex_unlock(&h->async_mu);
    return 0;
}

int wenfeng_ring4_async_allgather_inplace(void* handle, size_t byte_off, size_t chunk_bytes) {
    return ring4_async_submit((WenfengRing4Handle*)handle, 1, byte_off, chunk_bytes);
}

int wenfeng_ring4_async_reducescatter_inplace_bf16(void* handle, size_t byte_off, size_t total_elems) {
    return ring4_async_submit((WenfengRing4Handle*)handle, 2, byte_off, total_elems);
}

int wenfeng_ring4_async_alltoall_zerocopy(void* handle, size_t byte_off, size_t chunk_bytes) {
    return ring4_async_submit((WenfengRing4Handle*)handle, 3, byte_off, chunk_bytes);
}

int wenfeng_ring4_async_wait(void* handle) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    if (!h || !h->async_started) return 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    ts.tv_sec += 30;
    pthread_mutex_lock(&h->async_mu);
    int timed_out = 0;
    while (h->async_busy) {
        if (pthread_cond_timedwait(&h->async_cv_done, &h->async_mu, &ts) == ETIMEDOUT) {
            timed_out = 1;
            break;
        }
    }
    int rc = timed_out ? -25 : h->async_rc;
    if (rc != 0) ring4_latch_fault(h, rc);
    pthread_mutex_unlock(&h->async_mu);
    return rc;
}

int wenfeng_ring4_barrier(void* handle) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    int gate = ring4_sync_gate(h);
    if (gate != 0) return gate;
    int rc = tcp_barrier(h->rank, h->peer_fds);
    if (rc != 0) ring4_latch_fault(h, rc);
    return rc;
}

void wenfeng_ring4_close(void* handle) {
    WenfengRing4Handle* h = (WenfengRing4Handle*)handle;
    if (!h) return;
    if (h->async_started) {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_sec += 2;
        pthread_mutex_lock(&h->async_mu);
        while (h->async_busy) {
            if (pthread_cond_timedwait(&h->async_cv_done, &h->async_mu, &ts) == ETIMEDOUT) break;
        }
        int still_busy = h->async_busy;
        h->async_stop = 1;
        pthread_cond_signal(&h->async_cv_go);
        pthread_mutex_unlock(&h->async_mu);
        if (still_busy) {
            /* Async RDMA thread is stuck on a dead peer; detach and skip freeing h/slab/rails
             * during faulted process exit to avoid use-after-free SIGSEGV. */
            pthread_detach(h->async_thr);
            return;
        }
        pthread_join(h->async_thr, NULL);
        pthread_cond_destroy(&h->async_cv_go);
        pthread_cond_destroy(&h->async_cv_done);
        pthread_mutex_destroy(&h->async_mu);
    }
    if (!ring4_is_faulted(h)) {
        tcp_barrier(h->rank, h->peer_fds);
    }
    reduce_pool_shutdown_if_unused();
    for (int r = 0; r < 4; ++r) if (h->peer_fds[r] >= 0) close(h->peer_fds[r]);
    if (h->listen_fd >= 0) close(h->listen_fd);
    destroy_rails(h->next_r, h->prev_r);
    free(h->slab);
    free(h);
}
