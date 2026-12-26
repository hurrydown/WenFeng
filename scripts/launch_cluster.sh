#!/usr/bin/env bash
# WenFeng v1.15.0 — Effortless 1-Command 4x GB10 Cluster Launcher
# Direct unmodified Hugging Face *.safetensors on Rank 0 + 200GbE zero-disk streaming to Workers (0 GiB disk on Ranks 1..3)!
#
# Quickstart:
#   NODE0=192.168.100.10 NODE1=192.168.100.11 NODE2=192.168.100.12 NODE3=192.168.100.13 \
#     ./scripts/launch_cluster.sh up /data/models/DeepSeek-V4.1-Flash-1214
#   ./scripts/launch_cluster.sh status
#   ./scripts/launch_cluster.sh check-fw
#   ./scripts/launch_cluster.sh stop
set -euo pipefail
export LC_ALL=C LC_NUMERIC=C

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

CMD="${1:-help}"
MODEL_ARG="${2:-}"

BIN="${WENFENG_BIN:-$ROOT_DIR/target/release/wenfeng}"
SSH_USER="${SSH_USER:-root}"
SSH_OPTS="${SSH_OPTS:--o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new}"

NODE0="${NODE0:-127.0.0.1}"
NODE1="${NODE1:-}"
NODE2="${NODE2:-}"
NODE3="${NODE3:-}"
HEAD_IP="${HEAD_IP:-$NODE0}"
CTRL_PORT="${WENFENG_CTRL_PORT:-29799}"
ROCE_GID="${WENFENG_ROCE_GID:--1}"
HTTP_HOST="${HTTP_HOST:-0.0.0.0}"
HTTP_PORT="${HTTP_PORT:-8199}"
MODE="${WENFENG_MODE:-lossless}"
MAX_CONC="${WENFENG_MAX_CONCURRENCY:-32}"
KV_PAGES="${WENFENG_KV_PAGES:-131072}"
MODEL_DIR="${MODEL_ARG:-${WENFENG_MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}}"
if [[ -n "${WENFENG_LOG_DIR:-}" ]]; then
  LOG_DIR="$WENFENG_LOG_DIR"
elif [[ "$SSH_USER" != "root" ]]; then
  LOG_DIR="/tmp/wenfeng-logs-${SSH_USER}"
elif [[ "$NODE0" == "127.0.0.1" || "$NODE0" == "localhost" ]] && [[ "$(id -u)" -ne 0 ]]; then
  LOG_DIR="/tmp/wenfeng-logs-$(id -un)"
else
  LOG_DIR="/var/log/wenfeng"
fi

# Optional per-node dual-rail ConnectX-7 HCA wiring overrides (defaults match standard symmetric ring)
RANK0_NEXT="${RANK0_NEXT:-rocep1s0f1,roceP2p1s0f1}"
RANK0_PREV="${RANK0_PREV:-rocep1s0f0,roceP2p1s0f0}"
RANK1_NEXT="${RANK1_NEXT:-rocep1s0f1,roceP2p1s0f1}"
RANK1_PREV="${RANK1_PREV:-rocep1s0f0,roceP2p1s0f0}"
RANK2_NEXT="${RANK2_NEXT:-rocep1s0f1,roceP2p1s0f1}"
RANK2_PREV="${RANK2_PREV:-rocep1s0f0,roceP2p1s0f0}"
RANK3_NEXT="${RANK3_NEXT:-rocep1s0f1,roceP2p1s0f1}"
RANK3_PREV="${RANK3_PREV:-rocep1s0f0,roceP2p1s0f0}"

# Production GB10 sm_121a Tuning Profile (0-Spill SASS, 100% Exact Lossless, 2200 MHz Safe ClockGuard)
export WENFENG_GPU_MAX_CLK_MHZ="${WENFENG_GPU_MAX_CLK_MHZ:-2200}"
export WENFENG_GPU_MIN_CLK_MHZ="${WENFENG_GPU_MIN_CLK_MHZ:-2200}"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda-13.5/lib64:${LD_LIBRARY_PATH:-}"

lock_gpu_clock_local() {
  if [[ "${WENFENG_GPU_MAX_CLK_MHZ}" == "0" ]]; then
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -pm 1 >/dev/null 2>&1 || true
    nvidia-smi -lgc "${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}" >/dev/null 2>&1 || true
  fi
}

verify_model_dir() {
  local dir="$1"
  if ls "$dir"/*.safetensors >/dev/null 2>&1 || [[ -f "$dir/model.safetensors.index.json" ]]; then
    return 0
  fi
  echo "[WenFeng] ERROR: No Hugging Face *.safetensors checkpoint found in $dir" >&2
  exit 1
}

ssh_run() {
  local host="$1"; shift
  if [[ "$host" == "127.0.0.1" || "$host" == "localhost" ]]; then
    bash -lc "$*"
  else
    ssh $SSH_OPTS "${SSH_USER}@${host}" "$*"
  fi
}

case "$CMD" in
  rank0|serve)
    export WENFENG_LOG_DIR="$LOG_DIR"
    lock_gpu_clock_local
    ulimit -l unlimited 2>/dev/null || true
    ulimit -n 65536 2>/dev/null || true
    verify_model_dir "$MODEL_DIR"
    if [[ "$HTTP_HOST" != "127.0.0.1" && "$HTTP_HOST" != "localhost" && -z "${WENFENG_API_KEY:-}" && -z "${WENFENG_ADMIN_KEY:-}" ]]; then
      echo "[WenFeng Security WARN] HTTP_HOST=$HTTP_HOST with no WENFENG_API_KEY / WENFENG_ADMIN_KEY. Set HTTP_HOST=127.0.0.1 or export WENFENG_API_KEY, WENFENG_ADMIN_KEY, and WENFENG_PLUGIN_ROOT on untrusted networks." >&2
    fi
    echo "[WenFeng v1.15.0] Starting Rank 0 Head (model_dir=$MODEL_DIR, mode=$MODE, gid=$ROCE_GID)..."
    exec "$BIN" serve --cluster \
      --model-dir "$MODEL_DIR" \
      --head-ip "$HEAD_IP" \
      --port "$CTRL_PORT" \
      --bind "${HTTP_HOST}:${HTTP_PORT}" \
      --mode "$MODE" \
      --max-concurrency "$MAX_CONC" \
      --kv-pages "$KV_PAGES" \
      --gid "$ROCE_GID" \
      --next "$RANK0_NEXT" \
      --prev "$RANK0_PREV"
    ;;

  worker)
    export WENFENG_LOG_DIR="$LOG_DIR"
    lock_gpu_clock_local
    ulimit -l unlimited 2>/dev/null || true
    ulimit -n 65536 2>/dev/null || true
    RANK="${2:?Usage: $0 worker <rank 1|2|3> [model_dir]}"
    WMODEL="${3:-$MODEL_DIR}"
    nvar="RANK${RANK}_NEXT"
    pvar="RANK${RANK}_PREV"
    WNEXT="${!nvar:-rocep1s0f1,roceP2p1s0f1}"
    WPREV="${!pvar:-rocep1s0f0,roceP2p1s0f0}"
    echo "[WenFeng v1.15.0] Starting Rank $RANK Worker (head=$HEAD_IP:$CTRL_PORT, gid=$ROCE_GID)..."
    exec "$BIN" worker \
      --rank "$RANK" \
      --head-ip "$HEAD_IP" \
      --port "$CTRL_PORT" \
      --model-dir "$WMODEL" \
      --mode "$MODE" \
      --max-concurrency "$MAX_CONC" \
      --kv-pages "$KV_PAGES" \
      --gid "$ROCE_GID" \
      --next "$WNEXT" \
      --prev "$WPREV"
    ;;

  up)
    if [[ -z "$NODE1" || -z "$NODE2" || -z "$NODE3" ]]; then
      echo "Set NODE0, NODE1, NODE2, NODE3 (e.g. NODE0=192.168.100.10 NODE1=... NODE2=... NODE3=... $0 up /path/to/model)"
      exit 1
    fi
    verify_model_dir "$MODEL_DIR"
    echo "[WenFeng v1.15.0] Launching 4-node cluster (model_dir=$MODEL_DIR, mode=$MODE, gid=$ROCE_GID, log_dir=$LOG_DIR)..."
    printf -v q_log_dir '%q' "$LOG_DIR"
    printf -v q_bin '%q' "$BIN"
    printf -v q_head '%q' "$HEAD_IP"
    printf -v q_port '%q' "$CTRL_PORT"
    printf -v q_model '%q' "$MODEL_DIR"
    printf -v q_mode '%q' "$MODE"
    printf -v q_conc '%q' "$MAX_CONC"
    printf -v q_kv '%q' "$KV_PAGES"
    printf -v q_gid '%q' "$ROCE_GID"
    printf -v q_bind '%q' "${HTTP_HOST}:${HTTP_PORT}"
    printf -v q_clk_range '%q' "${WENFENG_GPU_MIN_CLK_MHZ},${WENFENG_GPU_MAX_CLK_MHZ}"
    EXTRA_ENV="export WENFENG_LOG_DIR=${q_log_dir}; "
    while IFS= read -r k; do
      case "$k" in
        WENFENG_BIN|WENFENG_MODEL_DIR|WENFENG_CTRL_PORT|WENFENG_ROCE_GID|WENFENG_MODE|WENFENG_MAX_CONCURRENCY|WENFENG_KV_PAGES|WENFENG_LOG_DIR)
          continue ;;
        WENFENG_*)
          [[ "$k" =~ ^WENFENG_[A-Za-z0-9_]+$ ]] || continue
          v="${!k}"
          printf -v qv '%q' "$v"
          EXTRA_ENV+="export ${k}=${qv}; " ;;
      esac
    done < <(compgen -e)
    for idx in 1 2 3; do
      var="NODE${idx}"
      host="${!var}"
      nvar="RANK${idx}_NEXT"
      pvar="RANK${idx}_PREV"
      printf -v q_wn '%q' "${!nvar}"
      printf -v q_wp '%q' "${!pvar}"
      echo "  -> Rank $idx ($host)..."
      ssh_run "$host" "mkdir -p ${q_log_dir}; pkill -x wenfeng 2>/dev/null || true; sleep 0.3; \
        ulimit -l unlimited 2>/dev/null || true; ulimit -n 65536 2>/dev/null || true; \
        export LD_LIBRARY_PATH='/usr/local/cuda/lib64:/usr/local/cuda-13.5/lib64:'\"\${LD_LIBRARY_PATH:-}\"; \
        ${EXTRA_ENV} \
        (nvidia-smi -pm 1 >/dev/null 2>&1 && nvidia-smi -lgc ${q_clk_range} >/dev/null 2>&1) || true; \
        nohup ${q_bin} worker --rank ${idx} --head-ip ${q_head} --port ${q_port} \
        --model-dir ${q_model} --mode ${q_mode} --max-concurrency ${q_conc} --kv-pages ${q_kv} --gid ${q_gid} \
        --next ${q_wn} --prev ${q_wp} \
        >${q_log_dir}/rank${idx}.log 2>&1 </dev/null &"
    done
    printf -v q_r0n '%q' "$RANK0_NEXT"
    printf -v q_r0p '%q' "$RANK0_PREV"
    echo "  -> Rank 0 Head ($NODE0, HTTP ${HTTP_HOST}:${HTTP_PORT})..."
    ssh_run "$NODE0" "mkdir -p ${q_log_dir}; pkill -x wenfeng 2>/dev/null || true; sleep 0.3; \
      ulimit -l unlimited 2>/dev/null || true; ulimit -n 65536 2>/dev/null || true; \
      export LD_LIBRARY_PATH='/usr/local/cuda/lib64:/usr/local/cuda-13.5/lib64:'\"\${LD_LIBRARY_PATH:-}\"; \
      ${EXTRA_ENV} \
      (nvidia-smi -pm 1 >/dev/null 2>&1 && nvidia-smi -lgc ${q_clk_range} >/dev/null 2>&1) || true; \
      nohup ${q_bin} serve --cluster --model-dir ${q_model} --head-ip ${q_head} --port ${q_port} \
      --bind ${q_bind} --mode ${q_mode} --max-concurrency ${q_conc} --kv-pages ${q_kv} --gid ${q_gid} \
      --next ${q_r0n} --prev ${q_r0p} \
      >${q_log_dir}/rank0.log 2>&1 </dev/null &"
    echo "[WenFeng v1.15.0] All 4 ranks spawned. Logs: $LOG_DIR/rank{0..3}.log"
    echo "[WenFeng v1.15.0] Poll readiness: curl -s http://${NODE0}:${HTTP_PORT}/health"
    ;;

  stop)
    for host in "$NODE0" "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "  -> Stopping $host..."
      ssh_run "$host" "pkill -x wenfeng 2>/dev/null || true"
    done
    echo "[WenFeng v1.15.0] Cluster stopped."
    ;;

  status)
    echo "=== HTTP Health (${NODE0} -> ${HTTP_HOST}:${HTTP_PORT}) ==="
    if [[ "$HTTP_HOST" == "127.0.0.1" || "$HTTP_HOST" == "0.0.0.0" ]]; then
      ssh_run "$NODE0" "curl -s --max-time 3 'http://127.0.0.1:${HTTP_PORT}/health'" 2>/dev/null || echo "(offline)"
    else
      curl -s --max-time 3 "http://${HTTP_HOST}:${HTTP_PORT}/health" || echo "(offline)"
    fi
    echo ""
    echo "=== Node UMA & GPU Clocks ==="
    for idx in 0 1 2 3; do
      var="NODE${idx}"
      host="${!var}"
      [[ -z "$host" ]] && continue
      printf "rank%d (%s): " "$idx" "$host"
      if node_out="$(ssh_run "$host" "awk '/MemAvailable/{printf \"UMA_avail=%.1fGiB \", \$2/1048576}' /proc/meminfo; \
        nvidia-smi --query-gpu=clocks.gr,temperature.gpu,power.draw --format=csv,noheader 2>/dev/null || true" 2>/dev/null)"; then
        printf '%s\n' "$node_out"
      else
        echo "(unreachable)"
      fi
    done
    ;;

  check-fw)
    echo "=== WenFeng v1.15.0 4-Node Firmware, Driver & NIC Parity Check ==="
    fw_mismatch=0
    checked_nodes=0
    ref_set=0
    ref_ota=""
    ref_kern=""
    ref_drv=""
    ref_cx7=""
    for idx in 0 1 2 3; do
      var="NODE${idx}"
      host="${!var}"
      [[ -z "$host" ]] && continue
      checked_nodes=$((checked_nodes + 1))
      echo "--- rank${idx} (${host}) ---"
      if ! fw_out="$(ssh_run "$host" '
        ota=$(grep -oE "DGX_OTA_VERSION=\"[^\"]+\"" /etc/dgx-release 2>/dev/null | cut -d\" -f2 || true)
        [[ -z "$ota" ]] && ota="N/A"
        kern=$(uname -r 2>/dev/null || true)
        [[ -z "$kern" ]] && kern="N/A"
        drv=$(nvidia-smi --query-gpu=driver_version,vbios_version,clocks.gr --format=csv,noheader 2>/dev/null | head -n1 || true)
        [[ -z "$drv" ]] && drv="N/A"
        cx7=$(ibv_devinfo 2>/dev/null | awk "/fw_ver:/{print \$2}" | sort -u | paste -sd, - || true)
        [[ -z "$cx7" ]] && cx7="N/A"
        printf "%s\n%s\n%s\n%s\n" "$ota" "$kern" "$drv" "$cx7"
      ')"; then
        echo "  ERROR: unreachable or firmware query failed on rank${idx} (${host})" >&2
        fw_mismatch=1
        continue
      fi
      {
        IFS= read -r ota || true
        IFS= read -r kern || true
        IFS= read -r drv || true
        IFS= read -r cx7 || true
      } <<< "$fw_out"
      [[ -z "$ota" ]] && ota="N/A"
      [[ -z "$kern" ]] && kern="N/A"
      [[ -z "$drv" ]] && drv="N/A"
      [[ -z "$cx7" ]] && cx7="N/A"
      drv_ver="$(printf '%s' "$drv" | cut -d',' -f1 | tr -d '[:space:]')"
      [[ -z "$drv_ver" ]] && drv_ver="N/A"
      echo "  DGX_OTA=$ota | KERNEL=$kern | GPU(drv,vbios,clk)=$drv | CX7_FW=$cx7"
      for field_name in KERNEL DRIVER CX7_FW; do
        case "$field_name" in
          KERNEL) val="$kern" ;;
          DRIVER) val="$drv_ver" ;;
          CX7_FW) val="$cx7" ;;
        esac
        if [[ -z "$val" || "$val" == "N/A" ]]; then
          echo "  ERROR rank${idx} (${host}): missing required ${field_name} (got '${val:-empty}')" >&2
          fw_mismatch=1
        fi
      done
      if [[ "$ref_set" -eq 0 ]]; then
        ref_set=1
        ref_ota="$ota"
        ref_kern="$kern"
        ref_drv="$drv_ver"
        ref_cx7="$cx7"
      else
        if [[ "$ota" != "$ref_ota" ]]; then
          echo "  MISMATCH rank${idx} (${host}): DGX_OTA '$ota' != expected '$ref_ota'" >&2
          fw_mismatch=1
        fi
        if [[ "$kern" != "$ref_kern" ]]; then
          echo "  MISMATCH rank${idx} (${host}): KERNEL '$kern' != expected '$ref_kern'" >&2
          fw_mismatch=1
        fi
        if [[ "$drv_ver" != "$ref_drv" ]]; then
          echo "  MISMATCH rank${idx} (${host}): DRIVER '$drv_ver' != expected '$ref_drv'" >&2
          fw_mismatch=1
        fi
        if [[ "$cx7" != "$ref_cx7" ]]; then
          echo "  MISMATCH rank${idx} (${host}): CX7_FW '$cx7' != expected '$ref_cx7'" >&2
          fw_mismatch=1
        fi
      fi
    done
    if [[ "$checked_nodes" -eq 0 ]]; then
      echo "[WenFeng check-fw] ERROR: no nodes configured (set NODE0..NODE3)" >&2
      exit 1
    fi
    if [[ "$fw_mismatch" -ne 0 ]]; then
      echo "[WenFeng check-fw] ERROR: firmware/driver/kernel parity mismatch detected" >&2
      exit 1
    fi
    ota_summary="$ref_ota"
    [[ "$ota_summary" == "N/A" ]] && ota_summary="N/A (exempt)"
    echo "[WenFeng check-fw] PASS: ${checked_nodes} node(s) match (DGX_OTA=${ota_summary}, KERNEL=${ref_kern}, DRIVER=${ref_drv}, CX7_FW=${ref_cx7})"
    ;;

  tune)
    for host in "$NODE0" "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "=== Tuning $host ==="
      if [[ "$host" == "127.0.0.1" || "$host" == "localhost" ]]; then
        bash "$SCRIPT_DIR/hw_tune.sh" "${2:-}"
      else
        ssh $SSH_OPTS "${SSH_USER}@${host}" "bash -s -- ${2:-}" < "$SCRIPT_DIR/hw_tune.sh"
      fi
    done
    ;;

  build)
    echo "[WenFeng v1.15.0] Building release binary (RUSTFLAGS=-D warnings) + 0-Spill SASS audit..."
    (cd "$ROOT_DIR" && RUSTFLAGS="-D warnings" cargo build --release --bin wenfeng)
    "$ROOT_DIR/target/release/wenfeng" audit-sass "$ROOT_DIR/target/release/wenfeng"
    sha=$(sha256sum "$ROOT_DIR/target/release/wenfeng" | awk '{print $1}')
    echo "[WenFeng v1.15.0] Built $ROOT_DIR/target/release/wenfeng (sha256=$sha)"
    for host in "$NODE1" "$NODE2" "$NODE3"; do
      [[ -z "$host" ]] && continue
      echo "  -> Syncing binary to $host..."
      ssh_run "$host" "mkdir -p '$(dirname "$BIN")'"
      scp $SSH_OPTS "$ROOT_DIR/target/release/wenfeng" "${SSH_USER}@${host}:${BIN}.tmp"
      ssh_run "$host" "mv -f '${BIN}.tmp' '$BIN' && chmod +x '$BIN'"
    done
    ;;

  *)
    cat <<EOF
WenFeng v1.15.0 — Ultra-Lightweight 4x GB10 Cluster Launcher

Usage:
  $0 up [model_dir]         Start all 4 nodes (direct HF *.safetensors, 0 GiB Worker disk, auto-GID!)
  $0 stop                   Stop all 4 nodes cleanly
  $0 status                 Check /health, UMA free memory, GPU clocks & temps across all 4 nodes
  $0 check-fw               Verify DGX OTA, Kernel, NVIDIA Driver & ConnectX-7 NIC FW parity
  $0 tune [--unlock]        Apply GB10 UMA + ConnectX-7 PCIe 4096B + MTU 9000 + 2200 MHz ClockGuard
  $0 build                  Compile release binary, run 0-Spill SASS audit, sync to workers
  $0 rank0 [model_dir]      Run Rank 0 head in foreground (for systemd)
  $0 worker <1|2|3>         Run Rank <r> worker in foreground (for systemd)
EOF
    ;;
esac
