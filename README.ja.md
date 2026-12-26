<p align="center">
  <img src="assets/wenfeng_logo.png" alt="WenFeng" width="168" />
</p>

<h1 align="center">WenFeng v1.15.0</h1>

<p align="center">
  <a href="README.md">English</a> &nbsp;|&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;|&nbsp;
  <strong>日本語</strong> &nbsp;|&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <strong>ゼロ依存 Pure Rust + Blackwell <code>sm_121a</code> Hugging Face Safetensors 直接推論エンジン（4&times; NVIDIA DGX Spark / GB10 向け）</strong><br/>
  <em>100% ネイティブ無劣化 <code>--mode lossless</code>（<code>&Delta;NLL = 0.000000</code>）&middot; <strong>32K 最高 <code>17,508 tok/s</code> &middot; TRUE <code>1M</code> <code>73.87 秒</code> &middot; <code>C=32</code> <code>414.0 tok/s</code></strong> &middot; <code>271/271</code> 0-Spill &middot; <code>176/176</code> テスト</em>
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

![WenFeng v1.15.0 実機ベンチマーク](assets/wenfeng_benchmarks.png)

---

## ひと目でわかる WenFeng

**WenFeng** は未改変・無量子化の **552B `deepseek-ai/DeepSeek-V4.1-Flash-1214`**（189 GiB Engram + 32 層 BF16 Vision を含む）を Hugging Face `*.safetensors` から **4 台の NVIDIA DGX Spark (GB10)** で直接高速推論するエンジンです（**外部 Rust crate 0・コア Python 0・オフライン変換不要・Worker ディスク `0 GiB`**）。

| 実運用シナリオ（`4× GB10` · `<= 2,200 MHz ClockGuard`） | `--mode lossless` *(既定)* | 検証メモ |
|---|---:|---|
| **📖 冷態プリフィル（`32K` 最高 / `201K` / `402K` / TRUE `1M`）** | **`17,508` / `15,878` / `15,551` / `13,965 tok/s`** | **1,031,584 トークンを `73.87 秒`** で完全無劣化読込（100% NIAH・`ΔNLL = 0.000000`）。 |
| **✍️ 単流 vs 高並列（`C=1` / `C=16` / `C=32`）** | **`121.0` / `291.1` / `414.0 tok/s`** | 無劣化 `C=32` 過去最高（`32/32` 異種対話全合格）・TTFT ばらつき `0–1 ms`。 |
| **⚡ 温キャッシュ再利用（`32K` / `256K`）** | **`0.028 秒`**（`128万` / `859万 tok/s`） | `T=0` 冷/温ビット完全一致（`match=true`）。 |
| **🧬 単一ベース LoRA / GLP ＆ ゼロ逆伝播ベーカー** | **`99.3%` ゼロコピー KV 共有** · **`0.75 MiB`** | `L21–L39` 能力保護 ReLU 半空間プラグイン（`ΔNLL = -0.0113`・XSTest `10/10`・`120.9 tok/s`）。 |
| **🤖 Agent・マルチ画像・Swarm Fanout** | **`95.9%–98.2%` 接頭辞命中** · **`100%` CoW** | OpenAI/Anthropic/Responses 完全準拠・DSML 漏洩 `0`・12 枚 `76.7 MiB` 分割 RDMA (`3.86 s`)。 |

---

## 4 つの技術柱

1. **完全無劣化 Blackwell `sm_121a` コア**：ネイティブ `MXFP8 × MXFP4` 384 エキスパート MoE、2-Barrier 200GbE RoCEv2 Ring4、3-bit 差分 UE8M0 RAM 常駐 Engram（`+3.78 GiB` UMA 解放）、弾性 CUDA VMM 1M KV プール、`271/271` 0-Spill &amp; 0-Odd-UR `LDGSTS` SASS デュアルゲート。
2. **本番プロトコル &amp; 情報理論コンテキストガード**：OpenAI / Anthropic / `/v1/responses` / `/v1/nll` / `/v1/probe/hidden`、マルチ画像 `<= 4,096` 行分割 RDMA、`#/$defs` JSON Schema FSM、3 領域ノイズゲート（`-99.0%` ノイズ削減）、`128 B` `EvictionBloom`、RFC 2104 `HMAC-SHA256` テナント隔離。
3. **ゼロコピー熱着脱プラグイン &amp; ゼロ逆伝播ベーカー**：最大 7 本の PEFT LoRA + 7 本の GLP v1–v4 を無停止ロード、Gram-Trace 信頼領域監査、実行中 `409 Conflict` 安全アンロード保護、世代隔離 `spec_alias_salt`、[bake_orth_lora.py](tools/wenfeng-lora-trainer/bake_orth_lora.py) 付属。
4. **GB10 ハードウェア自己修復**：`ClockGuard <= 2,200 MHz` + `<= 900 MHz` 自動再ロック、`>= 85°C` 監視、cgroup v2 `MemGuard`、RAII Graph キャプチャ保護、`catch_unwind` 境界（新規 Xid `0`・Swap 増加 `0 B`）。

---

## クイックスタート

```bash
# 1. 公式重みを Rank 0 のみにダウンロード（Worker は 0 GiB）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /data/models/deepseek-v4.1-flash-1214

# 2. ゼロ警告ビルド・176/176 単体テスト・271/271 SASS 監査
RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng
RUSTFLAGS="-D warnings" cargo test --release --workspace
./target/release/wenfeng audit-sass ./target/release/wenfeng

# 3. 4 ノード起動 & 内蔵ベンチマーク
export NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13
./scripts/launch_cluster.sh check-fw && ./scripts/launch_cluster.sh up /data/models/deepseek-v4.1-flash-1214
./target/release/wenfeng bench --url http://127.0.0.1:8199 --suite all
```

詳細ドキュメント：[README.md](README.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [docs/KV_POOL_ANALYSIS.md](docs/KV_POOL_ANALYSIS.md) · [docs/NLL_PROVENANCE.md](docs/NLL_PROVENANCE.md) · [docs/SAMPLING_AND_EXACTNESS.md](docs/SAMPLING_AND_EXACTNESS.md) · [CONTRIBUTORS.md](CONTRIBUTORS.md)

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
