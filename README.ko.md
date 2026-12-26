<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.15.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;|&nbsp;
  <strong>한국어</strong>
</p>

<p align="center">
  <strong>의존성 제로 순수 Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 직접 추론 엔진 (4&times; NVIDIA DGX Spark / GB10 전용)</strong><br/>
  <em>100% 네이티브 무손실 <code>--mode lossless</code> (<code>&Delta;NLL = 0.000000</code>) &middot; <strong>32K 최고 <code>17,508 tok/s</code> &middot; TRUE <code>1M</code> <code>73.87초</code> &middot; <code>C=32</code> <code>414.0 tok/s</code></strong> &middot; <code>271/271</code> 0-Spill &middot; <code>176/176</code> 테스트</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v1.15.0-10b981?style=flat-square" alt="Release v1.15.0" />
  <img src="https://img.shields.io/badge/Lossless_Prefill-17%2C508_Peak_%C2%B7_ΔNLL%3D0.000000-059669?style=flat-square" alt="Lossless Prefill" />
  <img src="https://img.shields.io/badge/TRUE_1M_Cold-1.03M_tok_73.87s-14b8a6?style=flat-square" alt="TRUE 1M Cold" />
  <img src="https://img.shields.io/badge/C%3D32_Record-414.0_tok%2Fs_%C2%B7_0_Xids-f59e0b?style=flat-square" alt="C=32 414.0 tok/s" />
  <img src="https://img.shields.io/badge/SASS_Dual_Gate-271%2F271_0--Spill_%C2%B7_0_Odd--UR-0ea5e9?style=flat-square" alt="271/271 0-Spill" />
  <img src="https://img.shields.io/badge/Tests-176%2F176_PASS_%C2%B7_0_Warn-3b82f6?style=flat-square" alt="176/176 PASS" />
  <img src="https://img.shields.io/badge/Zero_Deps-0_Crates_%C2%B7_0_Python_Core-6366f1?style=flat-square" alt="Zero Deps" />
  <img src="https://img.shields.io/badge/license-MITNC--1.0-64748b?style=flat-square" alt="MITNC-1.0" />
</p>

![WenFeng v1.15.0 실측 벤치마크](assets/wenfeng_benchmarks.png)

---

## 한눈에 보기

**WenFeng** 은 무개조·무양자화 **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (189 GiB Engram + 32층 BF16 Vision 포함)를 Hugging Face `*.safetensors` 에서 **4대의 NVIDIA DGX Spark (GB10)** 로 직접 추론합니다 (**외부 Rust crate 0 · 코어 Python 0 · 오프라인 변환 없음 · Worker 디스크 `0 GiB`**).

| 실무 시나리오 (`4× GB10` · `<= 2,200 MHz ClockGuard`) | `--mode lossless` *(기본)* | 검증 요약 |
|---|---:|---|
| **📖 콜드 프리필 (`32K` 피크 / `201K` / `402K` / TRUE `1M`)** | **`17,508` / `15,878` / `15,551` / `13,965 tok/s`** | **1,031,584 토큰을 `73.87초`** 만에 완전 무손실 판독 (100% NIAH · `ΔNLL = 0.000000`). |
| **✍️ 단일 vs 고동시성 (`C=1` / `C=16` / `C=32`)** | **`121.0` / `291.1` / `414.0 tok/s`** | 무손실 `C=32` 역대 최고 (`32/32` 이종 대화 통과) · TTFT 편차 `0–1 ms`. |
| **⚡ 웜 캐시 재사용 (`32K` / `256K`)** | **`0.028초`** (`128만` / `859만 tok/s`) | `T=0` 콜드=웜 비트 단위 완전 일치 (`match=true`). |
| **🧬 단일 베이스 LoRA / GLP &amp; 제로 역전파 베이커** | **`99.3%` 제로카피 KV 공유** · **`0.75 MiB`** | `L21–L39` 능력 보호 ReLU 반공간 플러그인 (`ΔNLL = -0.0113` · XSTest `10/10` · `120.9 tok/s`). |
| **🤖 에이전트 · 멀티이미지 · Swarm Fanout** | **`95.9%–98.2%` 프리픽스 적중** · **`100%` CoW** | OpenAI/Anthropic/Responses 완전 대응 · DSML 누출 `0` · 12장 `76.7 MiB` 청크 RDMA (`3.86 s`). |

---

## 4대 핵심 아키텍처

1. **100% 무손실 Blackwell `sm_121a` 코어**: 네이티브 `MXFP8 × MXFP4` 384 전문가 MoE, 2-Barrier 200GbE RoCEv2 Ring4, 3-bit 차분 UE8M0 RAM 상주 Engram (`+3.78 GiB` UMA 확보), 탄력 CUDA VMM 1M KV 풀, `271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS 듀얼 게이트.
2. **프로덕션 프로토콜 &amp; 정보이론 컨텍스트 가드**: OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`, 멀티이미지 `<= 4,096`행 청크 RDMA, `#/$defs` JSON Schema FSM, 3-Regime 노이즈 게이트 (`-99.0%`), `128 B` `EvictionBloom`, RFC 2104 `HMAC-SHA256` 테넌트 격리.
3. **제로카피 핫플러그 &amp; 제로 역전파 베이커**: 최대 7개 PEFT LoRA + 7개 GLP v1–v4 무중단 로드, Gram-Trace 신뢰영역 감사, 활성 요청 `409 Conflict` 안전 언로드 보호, 세대 격리 `spec_alias_salt`, [bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 내장.
4. **GB10 하드웨어 자가치유**: `ClockGuard <= 2,200 MHz` + `<= 900 MHz` 자동 재잠금, `>= 85°C` 감시, cgroup v2 `MemGuard`, RAII Graph 캡처 보호, `catch_unwind` 경계 (신규 Xid `0` · Swap 증가 `0 B`).

---

## 빠른 시작

```bash
# 1. 공식 가중치를 Rank 0 에만 다운로드 (Worker 는 0 GiB)
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. 경고 제로 빌드 · 176/176 단위 테스트 · 271/271 SASS 감사
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4노드 클러스터 기동 & 내장 벤치마크
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

상세 문서: [README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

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

License: **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** &copy; 2026 **ZackO2o**
