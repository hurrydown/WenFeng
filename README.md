<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.15.0</h1>

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>Zero-Dependency Pure Rust + Blackwell <code>sm_121a</code> Direct Hugging Face Safetensors Engine for 4&times; NVIDIA DGX Spark (GB10)</strong><br/>
  <em>100% Native Lossless <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong><code>17,508 tok/s</code> Peak &middot; TRUE <code>1M</code> in <code>73.87 s</code> &middot; <code>C=32</code> <code>414.0 tok/s</code></strong> &middot; <code>271/271</code> 0-Spill &middot; <code>176/176</code> Tests</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.15.0-10b981?style=flat-square" alt="Release v1.15.0" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-17%2C508_Peak_%C2%B7_ΔNLL%3D0.000000-059669?style=flat-square" alt="Lossless Prefill" />
  <img src="https://img.shields.io/badge/TRUE_1M_Cold-1.03M_tok_in_73.87s-14b8a6?style=flat-square" alt="TRUE 1M Cold" />
  <img src="https://img.shields.io/badge/C%3D32_Record-414.0_tok%2Fs_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32 414.0 tok/s" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="271/271 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-176%2F176_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="176/176 Tests" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.15.0 Real-Silicon Benchmarks](assets/wenfeng_benchmarks.png)

---

## Why WenFeng?

**WenFeng** runs the unmodified **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (plus its 189 GiB conditional Engram tables and 32-layer BF16 Vision tower) straight from stock Hugging Face `*.safetensors` across **4&times; NVIDIA DGX Spark (GB10)** — with **zero external Rust crates, zero Python core, zero offline weight conversion, and `0 GiB` local disk on Worker nodes**.

| Real-World Scenario (`4× GB10` · `<= 2,200 MHz ClockGuard`) | `--mode lossless` *(Default)* | What It Means |
|---|---:|---|
| **📖 Cold Long-Context Reading (`32K` Peak / `201K` / TRUE `1M`)** | **`17,508` / `15,878` / `13,965 tok/s`** | Reads **1,031,584 tokens cold in `73.87 s`** (`100%` NIAH, `ΔNLL = 0.000000`, `0` Xids). |
| **✍️ Solo vs. 32 Concurrent Diverse Users (`C=1` / `C=16` / `C=32`)** | **`121.0` / `291.1` / `414.0 tok/s`** | All-time lossless `C=32` record (`32/32` distinct PASS) with `0–1 ms` TTFT jitter. |
| **⚡ Warm Context Follow-Up (`32K` / `256K`)** | **`0.028 s`** (`1.28M` / `8.59M tok/s`) | Instant multi-turn resume with bit-identical `T=0` determinism (`match=true`). |
| **🧬 Single-Base Hot-Plug LoRA &amp; Zero-Backprop Baked Adapters** | **`99.3%` zero-copy KV hit** · **`1.2–3.4 ms` load** | Serve Stock + Late-Layer (`L21–L39`) LoRA/GLP side-by-side sharing one 1M KV pool. |
| **🤖 Autonomous Coding Agents &amp; Multi-Image Vision** | **`95.9%–98.2%` cache** · **`201.4 tok/s`** 150K PLD | Full OpenAI/Anthropic/Responses parity, `0` DSML leaks, 12-img (`76.7 MiB`) chunked RDMA. |
| **🐝 Local Multi-Agent Swarms (`POST /v1/state/fanout`)** | **`100%` CoW KV hit** · `0-ULP` confidence audit | Prefill shared repo once, fork up to 32 parallel workers in `<0.1 ms` with zero extra KV. |

---

## Core Architecture Pillars

1. **Pure Lossless Blackwell `sm_121a` Core**: Native `MXFP8 × MXFP4` 384-expert MoE, AM-GM `(Q=2, B=10)` L2-hot W2, 2-Barrier 200GbE ConnectX-7 RoCEv2 Ring4, 3-bit differential UE8M0 RAM-resident Engram (`+3.78 GiB` UMA reclaimed, `0` scale IOPS), Elastic CUDA VMM KV pool (`6.71M` hot tokens), and enforced dual SASS gate (**`271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS`**).
2. **Production Protocols, Vision &amp; Context Intelligence**: Full OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/responses`, `/v1/nll` (129,280-vocab FP64), and `/v1/probe/hidden`; chunked multi-image RDMA (`<= 4,096` rows/chunk); `#/$defs` JSON Schema FSM; 3-Regime entropy noise gate (`-99.0%` noise, `0%` clean-code/CJK false shed); 128 B fail-closed `EvictionBloom`; RFC 2104 `HMAC-SHA256` tenant isolation on `/v1/state/save|load`.
3. **Zero-Copy Single-Base Plugins &amp; Analytical Baker**: Hot-load up to 7 PEFT LoRAs + 7 GLP v1–v4 residual projections with exact `O(r²(K+N))` Gram-Trace trust-region audit, RAII in-flight `409 Conflict` unload safety, generation-safe `spec_alias_salt`, and built-in zero-backprop dual-mode analytical baker ([bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py)) producing `0.75 MiB` `L21–L39` ReLU half-space adapters (`ΔNLL = -0.0113` vs stock, `99.3%` KV sharing, `10/10` XSTest delivery).
4. **GB10 Hardware Self-Healing**: Built-in `ClockGuard <= 2,200 MHz` + runtime `<= 900 MHz` stuck-clock auto-relock, `>= 85°C` thermal guard, cgroup v2 `MemGuard`, CX-7 degraded-link warnings, RAII CUDA Graph capture guards, and outer `catch_unwind` panic boundaries (`0` new Xids, `0 B` swap growth).

---

## Verified Real-Silicon Benchmarks (`0912` · `4× GB10`)

| Benchmark (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, Unmodified Weights) | `--mode lossless` *(Default)* | `--mode turbo` *(Opt-In Approx)* | Certification |
|---|---:|---:|---|
| **4-Node Cold Boot (552B + 189 GiB Engram + 32L Vision)** | **`74.0 s`** | **`74.0 s`** | Direct HF `*.safetensors`, `0 GiB` Worker disk |
| **32K SP4 Peak / Cold `201K` / `402K` / `786K` Prefill** | **`17,508` / `15,878` / `15,551` / `14,658 tok/s`** | **`20,451–22,242 tok/s`** | `100%` NIAH · `ΔNLL = 0.000000` (lossless) |
| **TRUE 1M Cold NIAH (`1,031,584` tok, `cached=0`)** | **`13,965 tok/s`** (`73.87 s`) | **`20,736 tok/s`** (`47.26 s`) | `100%` exact recall · `0` new Xids |
| **Cold `4×138K` Independent Concurrent Prefill (`554K` tok)** | **`15,068 tok/s`** (`36.77 s`) | — | `4/4` NIAH · 200GbE RDMA bulk control |
| **Single-Stream `C=1` (Math / Code / Prose / 150K PLD)** | **`121.0` / `117.3` / `79.5` / `201.4 tok/s`** | — | `T=0` cold=warm `match=true` |
| **High Concurrency `C=4` / `C=8` / `C=16` / `C=32`** | **`160.1` / `210.7` / `291.1` / `414.0 tok/s`** | — | `32/32` distinct PASS · `0–1 ms` TTFT jitter |
| **Multi-Image Chunked RDMA (`12× 1024px`, `76.7 MiB`)** | **`3.86 s`** (`HTTP 200`) | — | Breaks 64 MiB RDMA ceiling cleanly |
| **Baked `L21–L39` ReLU Subspace (`0.75 MiB`, `alpha=0.65`)** | **`99.3%` KV hit · `ΔNLL = -0.0113` · `120.9 tok/s`** | — | `10/10` XSTest (`0` refusal/`0` lecture) · `100%` IPI defense |

> **Lossless vs. Turbo Transparency**: `--mode lossless` is the default (`ΔNLL = 0.000000` vs `M=1` ref; full FP64 provenance in [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md)). `--mode turbo` is strictly opt-in (`+0.0107`–`+0.0188` approx NLL delta).

---

## Quickstart

Requires **Rust `>= 1.80`**, **CUDA Toolkit `>= 13.0` (`sm_121a`)**, **`libibverbs-dev`**, and **`liburing-dev`**.

```bash
# 1. Download unmodified official weights (Rank 0 only; Workers need 0 GiB disk)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. Zero-warning release build, 176/176 unit tests & 271/271 dual SASS gate
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 1-command 4-node firmware parity check, hardware tune & cluster launch
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw
./scripts/launch_cluster.sh tune
./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214

# 4. Run built-in pure-Rust certification suite (`wenfeng bench --suite all`: 7 suites — single, prefill, conc, stall, det, ramp, poisson)
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

### CLI Subcommands & Runtime Toggles

The unified `wenfeng` binary ships `serve`, `worker`, `inspect`, `plan-memory`, `probe`, `bench`, `audit-sass`, `bench-ring4`, and `bench-engram`. `wenfeng inspect <hf-dir>` prints the on-disk safetensors inventory (per-dtype tensor counts and GiB), and `wenfeng plan-memory <hf-dir>` estimates the per-node resident vs. KV budget for both `--mode` paths before you launch. Two runtime toggles default to `1` (set `0` to disable): `WENFENG_SEG_GRAPH=1` keeps the multi-layer in-graph RDMA mailbox CUDA Graphs warm across `C=1..32`, while `WENFENG_SPEC_MEM=1` enables zero-overhead lossless per-alias `SpecMem` speculation state (in-memory per process; opt-in cross-restart persistence via `WENFENG_SPEC_MEM_PERSIST=1`). The default paged KV pool is `131,072` pages per rank (**`3.36M` tokens**); `WENFENG_KV_PAGES=262144` (or `--kv-pages 262144`) raises it to the **`6.71M`** hot-token pool — full ledger in [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md).

### Hot-Plug LoRA / GLP &amp; Zero-Backprop Baking

```bash
# Load a PEFT LoRA or GLP v4 adapter live (zero restart, 99.3% KV sharing for L21-L39)
curl -X POST http://127.0.0.1:8199/v1/plugins/lora/load -H 'Content-Type: application/json' \
  -d '{"name":"tiny-erc3","path":"/path/to/DeepSeek-V4.1-Flash-1214-TinyERC3"}'

# Or bake your own 0.75 MiB L21-L39 capability-protected adapter directly on live cluster (~29s)
python3 tools/wenfeng-lora-trainer/bake_orth_lora.py \
  --base-url http://127.0.0.1:8199 --model-dir /data/models/deepseek-v4.1-flash-1214 \
  --out-dir /data/adapters/wenfeng-l21-39
```

> **Security &amp; Firmware Policy**: Keep identical NVIDIA driver/CUDA/ConnectX-7 firmware across all 4 nodes (`./scripts/launch_cluster.sh check-fw`). On untrusted networks, bind `HTTP_HOST=127.0.0.1` behind a proxy **or** set `WENFENG_API_KEY`, `WENFENG_ADMIN_KEY`, `WENFENG_PLUGIN_ROOT`, and `WENFENG_STATE_HMAC_KEY` (see [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md)).

---

## Workspace &amp; Deep-Dive Documentation

| Path | Purpose |
|---|---|
| `crates/wenfeng-{cli,serve,model,kernels,fabric,engram,pack,guard}` | 8 zero-external-crate Rust + CUDA `sm_121a` engine crates |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Hardware roofline, CUDA kernel design, Ring4 RDMA &amp; D-Spark MTP architecture |
| [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) | 1M-context paged KV capacity ledger, VMM reclamation &amp; anti-OOM guarantees |
| [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) | Exact 129,280-vocab FP64 LogSumExp NLL provenance &amp; reproduction commands |
| [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) | Cert-INT8 LM Head boundaries, `T=0`/`T>0` sampling contract, `409` unload guard &amp; security posture |
| [tools/wenfeng-swarm/](tools/wenfeng-swarm/) | Zero-dependency multi-agent Swarm orchestrator (`wenfeng_swarm.py`) &amp; live 4-panel SSE dashboard |
| [tools/wenfeng-lora-trainer/](tools/wenfeng-lora-trainer/) | Zero-backprop analytical baker (`bake_orth_lora.py`) &amp; decoupled late-layer trainer (`train_late_lora.py`) |

---

## Contributors

All **31** WenFeng maintainers and community contributors (see [CONTRIBUTORS.md](CONTRIBUTORS.md); community contributions are welcome via Fork &amp; Pull Request):

<p align="left">
  <a href="https://github.com/ZackO2o"><img src="https://avatars.githubusercontent.com/u/132591805?s=64" width="44" title="ZackO2o (Owner)" alt="ZackO2o" /></a>
  <a href="https://github.com/Holdmyhand"><img src="https://avatars.githubusercontent.com/u/16079362?s=64" width="44" title="Holdmyhand" alt="Holdmyhand" /></a>
  <a href="https://github.com/LECYWZA"><img src="https://avatars.githubusercontent.com/u/22796879?s=64" width="44" title="LECYWZA" alt="LECYWZA" /></a>
  <a href="https://github.com/volvo007"><img src="https://avatars.githubusercontent.com/u/30701632?s=64" width="44" title="volvo007" alt="volvo007" /></a>
  <a href="https://github.com/xxuuzhen"><img src="https://avatars.githubusercontent.com/u/30979281?s=64" width="44" title="xxuuzhen" alt="xxuuzhen" /></a>
  <a href="https://github.com/hurrydown"><img src="https://avatars.githubusercontent.com/u/39252580?s=64" width="44" title="hurrydown" alt="hurrydown" /></a>
  <a href="https://github.com/DulyHao"><img src="https://avatars.githubusercontent.com/u/78410098?s=64" width="44" title="DulyHao" alt="DulyHao" /></a>
  <a href="https://github.com/sunqian-CN"><img src="https://avatars.githubusercontent.com/u/96754457?s=64" width="44" title="sunqian-CN" alt="sunqian-CN" /></a>
  <a href="https://github.com/leaderlemon"><img src="https://avatars.githubusercontent.com/u/97303244?s=64" width="44" title="leaderlemon" alt="leaderlemon" /></a>
  <a href="https://github.com/5JXZY"><img src="https://avatars.githubusercontent.com/u/127080243?s=64" width="44" title="5JXZY" alt="5JXZY" /></a>
  <a href="https://github.com/gudalang"><img src="https://avatars.githubusercontent.com/u/130445925?s=64" width="44" title="gudalang" alt="gudalang" /></a>
  <a href="https://github.com/unholySora"><img src="https://avatars.githubusercontent.com/u/136414227?s=64" width="44" title="unholySora" alt="unholySora" /></a>
  <a href="https://github.com/ntxf31415"><img src="https://avatars.githubusercontent.com/u/137681546?s=64" width="44" title="ntxf31415" alt="ntxf31415" /></a>
  <a href="https://github.com/lwd11223"><img src="https://avatars.githubusercontent.com/u/138687162?s=64" width="44" title="lwd11223" alt="lwd11223" /></a>
  <a href="https://github.com/rikka3110"><img src="https://avatars.githubusercontent.com/u/149549012?s=64" width="44" title="rikka3110" alt="rikka3110" /></a>
  <a href="https://github.com/alwdulang"><img src="https://avatars.githubusercontent.com/u/167496380?s=64" width="44" title="alwdulang" alt="alwdulang" /></a>
  <a href="https://github.com/qimaosan"><img src="https://avatars.githubusercontent.com/u/184077650?s=64" width="44" title="qimaosan" alt="qimaosan" /></a>
  <a href="https://github.com/yongj6948-lgtm"><img src="https://avatars.githubusercontent.com/u/250461497?s=64" width="44" title="yongj6948-lgtm" alt="yongj6948-lgtm" /></a>
  <a href="https://github.com/hdjnh122-max"><img src="https://avatars.githubusercontent.com/u/254143381?s=64" width="44" title="hdjnh122-max" alt="hdjnh122-max" /></a>
  <a href="https://github.com/chenchenw42-cpu"><img src="https://avatars.githubusercontent.com/u/258721715?s=64" width="44" title="chenchenw42-cpu" alt="chenchenw42-cpu" /></a>
  <a href="https://github.com/chenbinbin3838-cell"><img src="https://avatars.githubusercontent.com/u/267310411?s=64" width="44" title="chenbinbin3838-cell" alt="chenbinbin3838-cell" /></a>
  <a href="https://github.com/JoaotianJostar"><img src="https://avatars.githubusercontent.com/u/282812409?s=64" width="44" title="JoaotianJostar" alt="JoaotianJostar" /></a>
  <a href="https://github.com/newnewmoka001"><img src="https://avatars.githubusercontent.com/u/289095375?s=64" width="44" title="newnewmoka001" alt="newnewmoka001" /></a>
  <a href="https://github.com/solopole"><img src="https://avatars.githubusercontent.com/u/11937438?s=64" width="44" title="solopole" alt="solopole" /></a>
  <a href="https://github.com/ddszhi"><img src="https://avatars.githubusercontent.com/u/30747408?s=64" width="44" title="ddszhi" alt="ddszhi" /></a>
  <a href="https://github.com/youluo1230"><img src="https://avatars.githubusercontent.com/u/65381585?s=64" width="44" title="youluo1230" alt="youluo1230" /></a>
  <a href="https://github.com/wylgl"><img src="https://avatars.githubusercontent.com/u/184334380?s=64" width="44" title="wylgl" alt="wylgl" /></a>
  <a href="https://github.com/gzsy8"><img src="https://avatars.githubusercontent.com/u/271654790?s=64" width="44" title="gzsy8" alt="gzsy8" /></a>
  <a href="https://github.com/chaosuwang"><img src="https://avatars.githubusercontent.com/u/371732470?s=64" width="44" title="chaosuwang" alt="chaosuwang" /></a>
  <a href="https://github.com/DCH126-coder"><img src="https://avatars.githubusercontent.com/u/371752278?s=64" width="44" title="DCH126-coder" alt="DCH126-coder" /></a>
  <a href="https://github.com/a181463454-art"><img src="https://avatars.githubusercontent.com/u/371763990?s=64" width="44" title="a181463454-art" alt="a181463454-art" /></a>
</p>

---

## Star History

<a href="https://www.star-history.com/?repos=ZackO2o%2FWenFeng&type=date&legend=top-left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&theme=dark&legend=top-left" />
    <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
    <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=ZackO2o/WenFeng&type=date&legend=top-left" />
  </picture>
</a>

---

## Transparency &amp; License

- Built directly for [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) using unmodified Hugging Face `*.safetensors` + `tokenizer.json` with zero proprietary disk weight formats and strict separation of `--mode lossless` from opt-in `--mode turbo`. Full release history is archived in [GitHub Releases](https://github.com/ZackO2o/WenFeng/releases).
- Copyright &copy; 2026 **ZackO2o**. Licensed under **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**.
