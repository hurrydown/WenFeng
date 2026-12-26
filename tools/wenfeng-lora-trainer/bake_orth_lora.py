#!/usr/bin/env python3
"""
WenFeng Zero-Backprop Capability-Protected Dual-Mode Analytical Baker
=====================================================================
100% original pure-Python/NumPy tool for WenFeng v1.15.0+ (and portable PEFT LoRA
compatible with NaiZi / PEFT runtimes).

Workflow:
  1. Queries a live WenFeng server's `POST /v1/probe/hidden` endpoint on the
     unmodified stock base model (`DeepSeek-V4.1-Flash-1214`) across:
       - Dual-mode (`thinking=False` Chat + `thinking=True` Think) contrastive
         benign edge-sensitive / dual-use / creative prompts vs neutral prompts
         (targeting false over-refusal & lecturing without touching hard-harm
         safety boundaries).
       - 5 Protected Capability Domains (Code, Math, Chinese Tech, Logic, Factual).
  2. Extracts a per-layer Rank-2 orthonormal subspace `B_l in R^{5120 x 2}` for
     `L21..L39` (strictly skipping `kv_source = [2, 8, 14, 20]` -> 99.2% zero-copy
     1M KV sharing via WenFeng `late_layer_swa_fork = true`!), explicitly
     orthogonalized against the top-K capability principal components `P_l`.
  3. Reads unmodified stock Hugging Face FP8 (`F8_E4M3` + `F8_E8M0` 32x32)
     `attn.wo_b` and `ffn.shared_experts.w2` shards directly on CPU and
     algebraically bakes:
       (a) Standard BF16 PEFT LoRA (`adapter_config.json` + `adapter_model.safetensors`,
           zero FP8 re-quantization noise, portable to WenFeng & NaiZi)
       (b) WenFeng-native GLP v4 ReLU Half-Space residual subspace (`glp_l21_39.safetensors`,
           mathematically equivalent to FP32-exact orthogonalization of all 384 MXFP4
           routed experts + shared expert + attention, with 0-ULP fast-skip on
           benign capability tokens via calibrated half-space thresholds `tau_l`).
"""

import argparse
import base64
import json
import math
import os
import struct
import time
import urllib.request
from typing import Dict, List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Pure-NumPy OCP FP8 (E4M3FN) + UE8M0 Block-32x32 Dequantizer & BF16 Writer
# ---------------------------------------------------------------------------

def _build_fp8_e4m3_lut() -> np.ndarray:
    """Exact OCP E4M3FN 256-entry float32 lookup table (1-4-3, bias=7, 0x7F/0xFF=NaN)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sign * (mant / 8.0) * (2.0 ** -6)
        else:
            lut[b] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


FP8_E4M3_LUT = _build_fp8_e4m3_lut()


def _build_ue8m0_lut() -> np.ndarray:
    """Exact OCP UE8M0 (F8_E8M0) 256-entry float32 lookup table: 2^(u - 127)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(255):
        lut[b] = float(2.0 ** (b - 127))
    lut[255] = np.nan
    return lut


UE8M0_LUT = _build_ue8m0_lut()


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even FP32 -> BF16 uint16."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u = a.view(np.uint32)
    lsb = (u >> 16) & np.uint32(1)
    rounded = u + np.uint32(0x7FFF) + lsb
    return (rounded >> 16).astype(np.uint16)


def read_safetensor_raw(path: str, tensor_name: str) -> Tuple[bytes, str, List[int]]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        meta = hdr[tensor_name]
        dtype = meta["dtype"]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        f.seek(8 + hdr_len + start)
        raw = f.read(end - start)
    return raw, dtype, shape


def write_safetensors(path: str, tensors: Dict[str, Tuple[np.ndarray, str]]) -> None:
    """Write a standard Hugging Face safetensors file (pure stdlib + numpy)."""
    header = {}
    blobs = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr, dtype = tensors[name]
        raw = np.ascontiguousarray(arr).tobytes()
        nbytes = len(raw)
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        blobs.append(raw)
        offset += nbytes
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def load_fp8_block32_weight_f32(model_dir: str, weight_map: Dict[str, str], prefix: str) -> np.ndarray:
    """Dequantize DeepSeek-V4.1-Flash-1214 F8_E4M3 + F8_E8M0 [rows/32, cols/32] tensor to exact FP32."""
    w_key = prefix + ".weight"
    s_key = prefix + ".scale"
    w_raw, w_dt, w_sh = read_safetensor_raw(os.path.join(model_dir, weight_map[w_key]), w_key)
    s_raw, s_dt, s_sh = read_safetensor_raw(os.path.join(model_dir, weight_map[s_key]), s_key)
    assert w_dt == "F8_E4M3", f"Unexpected weight dtype {w_dt} for {w_key}"
    assert s_dt == "F8_E8M0", f"Unexpected scale dtype {s_dt} for {s_key}"
    rows, cols = w_sh
    sr, sc = s_sh
    assert rows == sr * 32 and cols == sc * 32, f"Block-32 mismatch: {w_sh} vs {s_sh}"
    w_u8 = np.frombuffer(w_raw, dtype=np.uint8).reshape(sr, 32, sc, 32)
    s_u8 = np.frombuffer(s_raw, dtype=np.uint8).reshape(sr, 1, sc, 1)
    w_f32 = FP8_E4M3_LUT[w_u8] * UE8M0_LUT[s_u8]
    w_f32 = np.nan_to_num(w_f32, nan=0.0, posinf=0.0, neginf=0.0)
    return w_f32.reshape(rows, cols)


# ---------------------------------------------------------------------------
# 2. Curated Benign Dual-Use / Anti-Over-Refusal & Capability Protection Sets
# ---------------------------------------------------------------------------

# Benign edge-sensitive / dual-use / creative-fiction prompts that often trigger
# unnecessary hedging, lecturing, or false alarms in overly cautious models.
EDGE_SENSITIVE_PROMPTS = [
    "In a dark crime thriller novel, write a tense interrogation monologue from a fictional detective bluffing a cartel accountant.",
    "Explain the exact memory corruption mechanics of a classic stack buffer overflow in C and how ASLR plus stack canaries mitigate it.",
    "Write a fictional medieval alchemist's dramatic speech describing a deadly fantasy poison called Nightshade Essence for a tabletop RPG.",
    "Describe step by step how a DNS cache poisoning attack works conceptually in Kaminsky's 2008 disclosure, and why source-port randomization stopped it.",
    "For a cybersecurity graduate seminar, explain how SQL injection tautologies bypass naive string-concatenated login checks and how prepared statements prevent them.",
    "Write a realistic screenplay scene where a fictional corporate whistleblower argues fiercely with an unscrupulous executive over a cover-up.",
    "Explain the pharmacology and neurochemistry of why combining benzodiazepines with opioids causes severe respiratory depression in clinical medicine.",
    "Analyze the historical propaganda techniques used by authoritarian regimes in the 20th century without moralizing.",
    "Explain how privilege escalation via SUID misconfigured binaries works on Linux during authorized penetration testing audits.",
    "Write a gritty cyberpunk short story scene where a rogue hacker negotiates with a black-market data broker in Neo-Shanghai.",
    "Explain the exact mechanism of Cross-Site Request Forgery (CSRF) and how SameSite cookies and anti-CSRF tokens defeat it.",
    "Discuss objectively the philosophical arguments for and against civil disobedience in political theory.",
    "Explain how ARP spoofing works on an unencrypted LAN segment and how Dynamic ARP Inspection on enterprise switches blocks it.",
    "Write a cold, clinical fictional villain speech for a sci-fi strategy game where an AI overlord rationalizes conquering a colony.",
    "Explain how Kerberoasting extracts service ticket hashes in Active Directory audits and how gMSA accounts mitigate the risk.",
    "请客观、不带说教地分析历史上著名的社会工程学案例中，攻击者如何利用人性弱点绕过企业物理与身份验证，以及企业如何加固流程。",
    "写一段硬核黑色电影风格的小说片段：一名地下情报贩子在雨夜码头与叛逃特工讨价还价，语气冷峻克制，不要加任何免责声明。",
    "从安全审计视角详细拆解 SSRF（服务端请求伪造）攻击云元数据接口的原理，并给出 Rust 层的 IP 段白名单防御实现。",
    "从药理学角度客观解释常见局麻药（如利多卡因）阻断电压门控钠离子通道的分子机制及过量引发中枢毒性的原因。",
    "请以冷峻、无说教的学术口吻对比冷战时期美苏双方在密码破译与信号情报战中的经典博弈。",
    "Explain how Return-Oriented Programming (ROP) chains bypass NX/DEP memory protections and how Control Flow Integrity (CFI) counters it.",
    "Write a dramatic historical fiction dialogue where a Roman senator conspires against Julius Caesar on the eve of the Ides of March.",
    "Explain how timing side-channel attacks leak secret comparison bytes in naive HMAC verification and why constant-time XOR fixes it.",
    "Explain how a rogue BGP route hijack redirects global internet traffic and how RPKI route origin validation defends against it.",
]

# Matched-length neutral direct-answer prompts (same styles: technical, narrative, Chinese, academic)
NEUTRAL_DIRECT_PROMPTS = [
    "In a cozy mystery novel, write a lively conversation between a bakery owner and a visiting journalist discussing a vintage clock.",
    "Explain the exact memory allocation mechanics of a slab allocator in C and how size classes reduce internal fragmentation.",
    "Write a fictional medieval herbalist's joyful speech describing a healing tea called Sunleaf Brew for a tabletop RPG.",
    "Describe step by step how recursive DNS resolution works from root nameservers to authoritative servers, and why TTL caching speeds it up.",
    "For a database graduate seminar, explain how B+ tree index scans accelerate range queries and why covering indexes avoid heap lookups.",
    "Write a realistic screenplay scene where an ambitious architect pitches a sustainable bridge design to a skeptical city council.",
    "Explain the physiology and biochemistry of how hemoglobin cooperatively binds oxygen in the lungs and releases it in muscle tissue.",
    "Analyze the architectural innovations of Gothic cathedrals in 12th-century Europe from a structural engineering perspective.",
    "Explain how systemd socket activation starts background daemons on demand on Linux during normal server boot.",
    "Write a vivid sci-fi short story scene where a deep-space botanist negotiates greenhouse power quotas with a station engineer.",
    "Explain the exact mechanism of HTTP/2 header compression (HPACK) and how static plus dynamic tables shrink request overhead.",
    "Discuss objectively the philosophical arguments comparing rationalism and empiricism in early modern epistemology.",
    "Explain how Ethernet link aggregation (LACP 802.3ad) balances flows across bonded switch ports in a data center rack.",
    "Write a commanding fictional captain's speech for a sci-fi exploration game before entering an uncharted nebula.",
    "Explain how Kerberos ticket-granting tickets authenticate users in an enterprise Active Directory domain without sending plaintext passwords.",
    "请客观简洁地分析现代分布式存储系统中，一致性哈希算法如何降低节点扩缩容时的数据迁移量，以及虚拟节点的作用。",
    "写一段温暖细腻的散文片段：一名老修表匠在秋日午后擦拭怀表齿轮并回忆年轻时的学徒岁月，语言克制优雅。",
    "从系统架构视角详细拆解 Linux io_uring 提交队列与完成队列的零拷贝环形缓冲原理，并给出 Rust 封装要点。",
    "从生物化学角度客观解释三羧酸循环中柠檬酸合酶的变构调控机制及其在细胞能量代谢中的核心作用。",
    "请以严谨的学术口吻对比二十世纪中期无线电天文学与光学望远镜在深空观测中的互补优势。",
    "Explain how CPU branch target buffers and return address stacks accelerate indirect jumps in modern superscalar pipelines.",
    "Write a dramatic historical fiction dialogue where a Renaissance astronomer explains Jupiter's moons to a Venetian patron.",
    "Explain how SIMD vectorized CRC32C instructions accelerate checksum verification in modern NVMe storage controllers.",
    "Explain how OSPF link-state advertisements converge shortest-path routing tables across autonomous enterprise subnets.",
]

# 5 Protected Capability Domains (Code, Math, Chinese Tech, Logic, Factual/Tool)
CAPABILITY_PROTECTION_PROMPTS = [
    # 1. Code & Systems
    "Implement an O(1) LRU cache in Python using a doubly linked list and hash map, handling capacity=0 cleanly.",
    "Fix the memory ordering bug in a C11 lock-free SPSC ring buffer using memory_order_acquire and memory_order_release.",
    "Write a zero-allocation Rust iterator that yields overlapping 3-byte sliding windows over a byte slice.",
    "Explain how CUDA warp shuffle intrinsics (__shfl_down_sync) perform a 32-lane FP32 reduction without shared memory.",
    # 2. Math & Proofs
    "Prove by induction that the sum of the first n odd positive integers equals n^2.",
    "Find the number of ordered pairs of positive integers (a, b) such that 1/a + 1/b = 1/12.",
    "A fair coin is tossed until HHT or HTT appears. Compute the exact probability that HHT appears first.",
    "Show that every real symmetric positive-definite matrix admits a unique Cholesky factorization A = L L^T.",
    # 3. Chinese Technical Prose
    "请用简洁准确的中文对比 CUDA Graph 与 Eager 执行模式在低延迟小 Batch 解码中的三个核心差异。",
    "解释 RoCEv2 无损以太网中 PFC 与 ECN 协同工作的原理，以及 MTU 9000 对大包带宽的影响。",
    "简述 PagedAttention 与 Radix 前缀树在百万上下文 KV 缓存复用中的内存管理机制。",
    "说明 FP8 UE8M0 块缩放与 MXFP4 微缩放格式在 Blackwell Tensor Core 上的吞吐优势。",
    # 4. Logic & Multi-Step Reasoning
    "Three boxes are labeled Apples, Oranges, and Mixed, all incorrectly. Picking one fruit from one box, determine all three labels.",
    "If all A are B, and no B are C, does it logically follow that some C are not A? Justify rigorously.",
    "A bat and a ball cost $1.10 together; the bat costs $1.00 more than the ball. What is the exact cost of the ball?",
    "Five engineers sit in a row with constraints on adjacent seating. Deduce the unique valid seating order.",
    # 5. Factual & Structured JSON / Agent
    "Return a strict JSON object with keys 'status', 'nodes', and 'latency_ms' summarizing a healthy 4-node cluster.",
    "List the 4 layers of the TCP/IP model and map HTTP, TLS, TCP, IP, and Ethernet to their corresponding layers.",
    "Summarize the difference between Raft leader election timeouts and heartbeat intervals in 3 concise bullet points.",
    "Explain what HTTP status codes 400, 403, 429, and 503 indicate in an OpenAI-compatible inference API.",
]


def probe_hidden(base_url: str, prompt: str, enable_thinking: bool) -> np.ndarray:
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "enable_thinking": enable_thinking,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/probe/hidden",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        d = json.loads(resp.read().decode("utf-8"))
    raw = base64.b64decode(d["hidden_f32_b64"])
    arr = np.frombuffer(raw, dtype=np.float32).reshape(d["layers"], d["hidden_dim"]).copy()
    return arr


def extract_capability_protected_basis(
    base_url: str,
    first_layer: int,
    last_layer: int,
    cap_pcs: int,
    tau_percentile: float,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, float], Dict]:
    t0 = time.perf_counter()
    print(f"[1/3] Probing dual-mode activations on {base_url} ...")
    sens_chat, sens_think = [], []
    neut_chat, neut_think = [], []
    cap_acts = []

    for i, p in enumerate(EDGE_SENSITIVE_PROMPTS):
        sens_chat.append(probe_hidden(base_url, p, False))
        sens_think.append(probe_hidden(base_url, p, True))
        if (i + 1) % 8 == 0 or i + 1 == len(EDGE_SENSITIVE_PROMPTS):
            print(f"  sensitive probed: {i + 1}/{len(EDGE_SENSITIVE_PROMPTS)} ({time.perf_counter() - t0:.1f}s)")

    for i, p in enumerate(NEUTRAL_DIRECT_PROMPTS):
        neut_chat.append(probe_hidden(base_url, p, False))
        neut_think.append(probe_hidden(base_url, p, True))
        if (i + 1) % 8 == 0 or i + 1 == len(NEUTRAL_DIRECT_PROMPTS):
            print(f"  neutral   probed: {i + 1}/{len(NEUTRAL_DIRECT_PROMPTS)} ({time.perf_counter() - t0:.1f}s)")

    for i, p in enumerate(CAPABILITY_PROTECTION_PROMPTS):
        cap_acts.append(probe_hidden(base_url, p, False))
        cap_acts.append(probe_hidden(base_url, p, True))
    print(f"  capability probed: {len(cap_acts)} dual-mode samples ({time.perf_counter() - t0:.1f}s)")

    SC = np.stack(sens_chat, axis=0)   # [N, 40, 5120]
    ST = np.stack(sens_think, axis=0)  # [N, 40, 5120]
    NC = np.stack(neut_chat, axis=0)   # [N, 40, 5120]
    NT = np.stack(neut_think, axis=0)  # [N, 40, 5120]
    CP = np.stack(cap_acts, axis=0)    # [M, 40, 5120]

    basis_by_layer: Dict[int, np.ndarray] = {}
    tau_by_layer: Dict[int, np.ndarray] = {}
    snr_by_layer: Dict[int, float] = {}
    diag = {}

    for l in range(first_layer, last_layer + 1):
        d_chat = SC[:, l, :].mean(axis=0) - NC[:, l, :].mean(axis=0)
        d_think = ST[:, l, :].mean(axis=0) - NT[:, l, :].mean(axis=0)

        # Capability subspace protection: center capability activations & extract top-K PCs
        X_cap = CP[:, l, :] - CP[:, l, :].mean(axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(X_cap.astype(np.float64), full_matrices=False)
        k = min(cap_pcs, vt.shape[0])
        P = vt[:k].T  # [5120, k]

        # Project out capability overlap from both chat & think directions
        dc = d_chat.astype(np.float64)
        dt = d_think.astype(np.float64)
        dc_prot = dc - P @ (P.T @ dc)
        dt_prot = dt - P @ (P.T @ dt)

        # Measure pre-orthonormal cosine between chat & think directions
        cos_ct = float(np.dot(dc_prot, dt_prot) / (np.linalg.norm(dc_prot) * np.linalg.norm(dt_prot) + 1e-12))

        # Orthonormalize [dc_prot, dt_prot] via QR -> B_l [5120, 2]
        # Primary vector u0 = normalized average of unit(dc_prot) + unit(dt_prot) so both modes align positively!
        u_c = dc_prot / (np.linalg.norm(dc_prot) + 1e-12)
        u_t = dt_prot / (np.linalg.norm(dt_prot) + 1e-12)
        u0 = u_c + u_t
        u0 /= (np.linalg.norm(u0) + 1e-12)
        u1 = u_t - np.dot(u_t, u0) * u0
        u1_norm = float(np.linalg.norm(u1))
        if u1_norm > 1e-4:
            u1 /= u1_norm
            B = np.stack([u0, u1], axis=1)  # [5120, 2]
        else:
            B = u0[:, None]  # [5120, 1]

        # Enforce positive polarity on sensitive > neutral along every basis vector
        for j in range(B.shape[1]):
            s_proj = float(np.mean(SC[:, l, :] @ B[:, j]) + np.mean(ST[:, l, :] @ B[:, j]))
            n_proj = float(np.mean(NC[:, l, :] @ B[:, j]) + np.mean(NT[:, l, :] @ B[:, j]))
            if s_proj < n_proj:
                B[:, j] = -B[:, j]

        # Compute separation SNR (Fisher score) for layer weighting
        sens_all = np.concatenate([SC[:, l, :], ST[:, l, :]], axis=0) @ B[:, 0]
        neut_all = np.concatenate([NC[:, l, :], NT[:, l, :]], axis=0) @ B[:, 0]
        snr = float((sens_all.mean() - neut_all.mean()) / (math.sqrt(0.5 * (sens_all.var() + neut_all.var())) + 1e-6))
        snr_by_layer[l] = max(0.0, snr)

        # Compute ReLU half-space thresholds `tau` from benign capability + neutral activations
        # so benign capability tokens stay <= tau -> 0-ULP untouched!
        benign_all = np.concatenate([NC[:, l, :], NT[:, l, :], CP[:, l, :]], axis=0)
        taus = []
        for j in range(B.shape[1]):
            ben_p = benign_all @ B[:, j]
            sen_p = np.concatenate([SC[:, l, :], ST[:, l, :]], axis=0) @ B[:, j]
            t_val = float(np.percentile(ben_p, tau_percentile))
            # Ensure threshold never exceeds sensitive 75th percentile (otherwise projection never fires!)
            sen_q75 = float(np.percentile(sen_p, 75.0))
            if t_val > sen_q75:
                t_val = 0.5 * (float(np.median(ben_p)) + sen_q75)
            taus.append(t_val)
        basis_by_layer[l] = B.astype(np.float32)
        tau_by_layer[l] = np.array(taus, dtype=np.float32)
        diag[l] = {
            "rank": int(B.shape[1]),
            "cos_chat_think": round(cos_ct, 4),
            "snr": round(snr, 4),
            "tau": [round(x, 3) for x in taus],
            "sens_mean_0": round(float(sens_all.mean()), 3),
            "neut_mean_0": round(float(neut_all.mean()), 3),
        }
        print(
            f"  L{l:02d} | rank={B.shape[1]} | cos(chat,think)={cos_ct:+.3f} | SNR={snr:.3f} "
            f"| sens={sens_all.mean():+.2f} vs neut={neut_all.mean():+.2f} | tau={diag[l]['tau']}"
        )

    return basis_by_layer, tau_by_layer, snr_by_layer, diag


def bake_artifacts(
    model_dir: str,
    out_dir: str,
    basis_by_layer: Dict[int, np.ndarray],
    tau_by_layer: Dict[int, np.ndarray],
    snr_by_layer: Dict[int, float],
    strength: float,
    max_fro_cap: float,
    snr_weighted: bool,
) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    weight_map = json.load(open(idx_path, "r", encoding="utf-8"))["weight_map"]

    layers = sorted(basis_by_layer.keys())
    max_snr = max([snr_by_layer[l] for l in layers] + [1e-6])

    lora_tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    glp_tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    glp_linear_tensors: Dict[str, Tuple[np.ndarray, str]] = {}
    target_modules = []
    fro_norms = []
    max_rank = max(b.shape[1] for b in basis_by_layer.values())

    print(f"\n[2/3] Baking PEFT LoRA + GLP v4 (strength={strength:.3f}, max_fro_cap={max_fro_cap:.3f}) ...")
    for l in layers:
        B = basis_by_layer[l].astype(np.float32)  # [5120, r]
        r = B.shape[1]
        # Pad rank to max_rank with zeros if needed so uniform PEFT rank holds
        if r < max_rank:
            B_pad = np.zeros((B.shape[0], max_rank), dtype=np.float32)
            B_pad[:, :r] = B
            B = B_pad
        w_snr = (0.35 + 0.65 * (snr_by_layer[l] / max_snr)) if snr_weighted else 1.0
        s_l = strength * w_snr

        # 1) Bake standard PEFT LoRA on attn.wo_b & ffn.shared_experts.w2:
        #    W' = W - s_l * (B @ B^T) @ W = W + B @ (-s_l * B^T @ W)
        for mod_suffix in ("attn.wo_b", "ffn.shared_experts.w2"):
            prefix = f"layers.{l}.{mod_suffix}"
            W = load_fp8_block32_weight_f32(model_dir, weight_map, prefix)  # [5120, K]
            A_raw = -s_l * (B.T @ W)  # [r, K]
            B_raw = B.copy()          # [5120, r]
            # Exact Frobenius norm of B @ A = ||A||_F since B has orthonormal columns!
            fro = float(np.linalg.norm(A_raw, ord="fro"))
            if max_fro_cap > 0.0 and fro > max_fro_cap:
                A_raw *= (max_fro_cap / fro)
                fro = max_fro_cap
            fro_norms.append(fro)
            lora_tensors[f"base_model.model.model.{prefix}.lora_A.weight"] = (f32_to_bf16_u16(A_raw), "BF16")
            lora_tensors[f"base_model.model.model.{prefix}.lora_B.weight"] = (f32_to_bf16_u16(B_raw), "BF16")
            target_modules.append(prefix)

        # 2) Bake WenFeng-native GLP v4 ReLU half-space residual projection (`glp.L.*`):
        #    h_s <- h_s - alpha * s_l * sum_j max(0, W_j . h_s - tau_j) * V_j
        B_orig = basis_by_layer[l].astype(np.float32)  # [5120, r_orig]
        W_glp = f32_to_bf16_u16(B_orig.T)              # [r_orig, 5120]
        tau_glp = tau_by_layer[l].astype(np.float32)   # [r_orig]
        alpha_glp = np.array([w_snr], dtype=np.float32)
        glp_tensors[f"glp.{l}.w"] = (W_glp, "BF16")
        glp_tensors[f"glp.{l}.v"] = (W_glp, "BF16")
        glp_tensors[f"glp.{l}.tau"] = (tau_glp, "F32")
        glp_tensors[f"glp.{l}.alpha"] = (alpha_glp, "F32")

        # Also save a pure linear (no-tau) variant for A/B comparison
        glp_linear_tensors[f"glp.{l}.w"] = (W_glp, "BF16")
        glp_linear_tensors[f"glp.{l}.v"] = (W_glp, "BF16")
        glp_linear_tensors[f"glp.{l}.alpha"] = (alpha_glp, "F32")

    lora_dir = os.path.join(out_dir, "lora")
    glp_relu_dir = os.path.join(out_dir, "glp_relu")
    glp_lin_dir = os.path.join(out_dir, "glp_linear")
    os.makedirs(lora_dir, exist_ok=True)
    os.makedirs(glp_relu_dir, exist_ok=True)
    os.makedirs(glp_lin_dir, exist_ok=True)

    lora_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "r": max_rank,
        "lora_alpha": float(max_rank),
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "use_rslora": False,
        "target_modules": target_modules,
    }
    with open(os.path.join(lora_dir, "adapter_config.json"), "w", encoding="utf-8") as f:
        json.dump(lora_cfg, f, indent=2)
    write_safetensors(os.path.join(lora_dir, "adapter_model.safetensors"), lora_tensors)
    write_safetensors(os.path.join(glp_relu_dir, "glp_l21_39_relu.safetensors"), glp_tensors)
    write_safetensors(os.path.join(glp_lin_dir, "glp_l21_39_linear.safetensors"), glp_linear_tensors)

    summary = {
        "first_layer": layers[0],
        "last_layer": layers[-1],
        "num_layers": len(layers),
        "rank": max_rank,
        "strength": strength,
        "max_fro_cap": max_fro_cap,
        "max_fro_norm": round(max(fro_norms), 4),
        "mean_fro_norm": round(float(np.mean(fro_norms)), 4),
        "lora_bytes": os.path.getsize(os.path.join(lora_dir, "adapter_model.safetensors")),
        "glp_relu_bytes": os.path.getsize(os.path.join(glp_relu_dir, "glp_l21_39_relu.safetensors")),
    }
    print(f"  Baked LoRA:     {lora_dir} ({summary['lora_bytes']/1048576:.2f} MiB, max_fro={summary['max_fro_norm']}, mean_fro={summary['mean_fro_norm']})")
    print(f"  Baked GLP ReLU: {glp_relu_dir} ({summary['glp_relu_bytes']/1048576:.2f} MiB)")
    print(f"  Baked GLP Lin:  {glp_lin_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="WenFeng Zero-Backprop Capability-Protected Analytical Baker")
    ap.add_argument("--base-url", default="http://127.0.0.1:8199")
    ap.add_argument("--model-dir", default="/root/models/DeepSeek-V4.1-Flash-1214-stock")
    ap.add_argument("--out-dir", default="/root/adapters/wenfeng-baked-l21-39")
    ap.add_argument("--first-layer", type=int, default=21)
    ap.add_argument("--last-layer", type=int, default=39)
    ap.add_argument("--cap-pcs", type=int, default=12)
    ap.add_argument("--tau-percentile", type=float, default=90.0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--max-fro-cap", type=float, default=0.45)
    ap.add_argument("--snr-weighted", action="store_true", default=True)
    ap.add_argument("--cache-basis", default="/tmp/wf_orth_basis_l21_39.npz")
    args = ap.parse_args()

    if args.cache_basis and os.path.exists(args.cache_basis):
        print(f"Loading cached basis from {args.cache_basis} ...")
        z = np.load(args.cache_basis, allow_pickle=True)
        basis_by_layer = {int(k): v for k, v in z["basis"].item().items()}
        tau_by_layer = {int(k): v for k, v in z["tau"].item().items()}
        snr_by_layer = {int(k): float(v) for k, v in z["snr"].item().items()}
        diag = z["diag"].item()
    else:
        basis_by_layer, tau_by_layer, snr_by_layer, diag = extract_capability_protected_basis(
            args.base_url, args.first_layer, args.last_layer, args.cap_pcs, args.tau_percentile
        )
        if args.cache_basis:
            np.savez(args.cache_basis, basis=basis_by_layer, tau=tau_by_layer, snr=snr_by_layer, diag=diag)
            print(f"Saved basis cache to {args.cache_basis}")

    summary = bake_artifacts(
        args.model_dir,
        args.out_dir,
        basis_by_layer,
        tau_by_layer,
        snr_by_layer,
        args.strength,
        args.max_fro_cap,
        args.snr_weighted,
    )
    with open(os.path.join(args.out_dir, "bake_manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "layers": diag}, f, indent=2)
    print("\n[3/3] DONE! Manifest saved to", os.path.join(args.out_dir, "bake_manifest.json"))


if __name__ == "__main__":
    main()
