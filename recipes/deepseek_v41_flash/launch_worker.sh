#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Parameterized MTT S5000 (8x 80 GiB) SGLang-MUSA worker launcher for DeepSeek-V4.1-Flash
# (and general MXFP4 MoE models). Supports Unified, Prefill, and Decode roles with:
#   - Role-aware MUSA_USERQ=auto (P=0 avoids multi-stream mudnnNonzero deadlock; D=1 fast decode)
#   - Automatic --runtime=mthreads /dev/mtgpu.0 probe with runc device passthrough fallback
#   - Native MP31 TCE FP4xFP8 MUBIN MoE, P0 fusions, SWA Bounded Replay & HiCache L2/L3 SSD
set -euo pipefail

NODE="$(hostname -s)"
ROLE="${DEEPINFER_ROLE:-unified}"             # unified | prefill | decode
IMG="${DEEPINFER_IMAGE:?Set DEEPINFER_IMAGE to your SGLang-MUSA container image}"
MODEL_DIR="${DEEPINFER_MODEL_DIR:?Set DEEPINFER_MODEL_DIR to your model checkpoint directory}"
SERVED_NAME="${DEEPINFER_MODEL_NAME:-deepseek-v4-1-flash}"
API_KEY="${DEEPINFER_API_KEY:-EMPTY}"
PORT="${DEEPINFER_PORT:-30000}"
BOOTSTRAP_PORT="${DEEPINFER_BOOTSTRAP_PORT:-8998}"
HOST_IP="${DEEPINFER_HOST_IP:-$(hostname -I | awk '{print $1}')}"
CNAME="${DEEPINFER_CONTAINER_NAME:-deepinfer_${NODE}_${ROLE}}"

CTX_LEN="${DEEPINFER_CTX_LEN:-65536}"
# Keep per-GPU HBM KV < 2 GiB (int32 cosize) on MUSA 5.3.0-beta
MAX_TOTAL_TOKENS="${DEEPINFER_MAX_TOTAL_TOKENS:-65536}"
MEM_FRAC="${DEEPINFER_MEM_FRAC:-0.88}"
MUSA_USERQ_MODE="${DEEPINFER_MUSA_USERQ:-auto}"  # auto | 0 | 1
ENABLE_DSPARK="${DEEPINFER_DSPARK:-1}"
ENABLE_P0="${DEEPINFER_P0_FUSIONS:-1}"
ENABLE_SWA_REPLAY="${DEEPINFER_SWA_REPLAY:-1}"
ENABLE_FP4FP8_DECODE="${DEEPINFER_FP4FP8_DECODE:-1}"
ENABLE_FP4FP8_PREFILL="${DEEPINFER_FP4FP8_PREFILL:-1}"
ENABLE_HICACHE_SSD="${DEEPINFER_HICACHE_SSD:-1}"
HICACHE_RATIO="${DEEPINFER_HICACHE_RATIO:-2.5}"
HICACHE_SSD_DIR="${DEEPINFER_SSD_DIR:-/data/sglang_hicache}"
TRITON_HOOK_FILE="${DEEPINFER_TRITON_HOOK:-}"
CUDA_GRAPH_BS_DECODE="${DEEPINFER_CUDA_GRAPH_BS_DECODE:-1 2 4 8 12 16 20}"
REASONING_PARSER="${DEEPINFER_REASONING_PARSER:-deepseek-v41}"
REASONING_EFFORT="${DEEPINFER_REASONING_EFFORT:-low}"
MAX_NEW_TOKENS_LIMIT="${DEEPINFER_MAX_NEW_TOKENS_LIMIT:-8192}"
IB_DEVICES="${DEEPINFER_IB_DEVICES:-}"

if [ ! -f "${MODEL_DIR}/config.json" ]; then
  echo "ERROR: ${MODEL_DIR}/config.json not found." >&2
  exit 1
fi

# Resolve MUSA_USERQ safely per role
USE_USERQ="${MUSA_USERQ_MODE}"
if [ "${USE_USERQ}" = "auto" ]; then
  if [ "${ROLE}" = "prefill" ]; then
    USE_USERQ="0"
  else
    USE_USERQ="1"
  fi
fi

# Auto-detect whether --runtime=mthreads exposes /dev/mtgpu.0; fallback to runc if not
HAS_MTHREADS_RT=0
if docker info 2>/dev/null | grep -q "Runtimes:.*mthreads"; then
  if docker run --rm --runtime=mthreads -e MTHREADS_VISIBLE_DEVICES=all --entrypoint "" "${IMG}" test -e /dev/mtgpu.0 >/dev/null 2>&1; then
    HAS_MTHREADS_RT=1
  else
    echo "[deepinfer] --runtime=mthreads did not expose /dev/mtgpu.0 on ${NODE}; using runc passthrough"
  fi
fi

CACHE_BASE="/tmp/deepinfer_cache_${NODE}_${ROLE}"
mkdir -p "${CACHE_BASE}/tilelang" "${CACHE_BASE}/tmp" "${CACHE_BASE}/sglang" "${CACHE_BASE}/musa"

RT_ARGS=(--ulimit memlock=-1:-1 -v "${MODEL_DIR}:${MODEL_DIR}:ro" -v "${CACHE_BASE}:/tmp/sglang_cache")
if [ "${HAS_MTHREADS_RT}" -eq 1 ]; then
  RT_ARGS+=(--runtime=mthreads --security-opt seccomp=unconfined --cap-add SYS_NICE -e MTHREADS_VISIBLE_DEVICES=all -e MTHREADS_DRIVER_CAPABILITIES=compute,utility)
else
  RT_ARGS+=(--runtime=runc --privileged -v /dev/dri:/dev/dri -v /sys:/sys:ro)
  for d in /dev/mtgpu.*; do
    [ -e "$d" ] && RT_ARGS+=(--device "${d}:${d}")
  done
  for f in /etc/musa.ini /usr/lib/libmtml.so /usr/bin/mthreads-gmi /usr/lib/x86_64-linux-gnu/libmusa.so*; do
    [ -e "$f" ] && RT_ARGS+=(-v "${f}:${f}:ro")
  done
fi

[ -e /dev/infiniband/rdma_cm ] && RT_ARGS+=(--device /dev/infiniband/rdma_cm:/dev/infiniband/rdma_cm)
for uv in /dev/infiniband/uverbs*; do
  [ -e "$uv" ] && RT_ARGS+=(--device "${uv}:${uv}")
done

ENV_ARGS=(
  -e MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
  -e MKL_NUM_THREADS=1
  -e TORCH_COMPILE_DISABLE=1
  -e MCCL_LOCAL_REGISTER=0
  -e MCCL_NET_GDR_READ=1
  -e MCCL_IB_DISABLE=1
  -e NCCL_IB_DISABLE=1
  -e MCCL_SOCKET_IFNAME=lo
  -e GLOO_SOCKET_IFNAME=lo
  -e MCCL_MAX_NCHANNELS=16
  -e SGLANG_HOST_IP="${HOST_IP}"
  -e SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
  -e SGLANG_DSV41_ENGRAM_HOST_TABLE_PIN=1
  -e SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=numa_shared
  -e SGLANG_MUSA_FP8_GEMM_SPECIALIZE=1
  -e SGLANG_MUSA_MOE_GROUPED_GEMM=1
  -e TILELANG_CACHE_DIR=/tmp/sglang_cache/tilelang
  -e TILELANG_TMP_DIR=/tmp/sglang_cache/tmp
  -e SGLANG_CACHE_DIR=/tmp/sglang_cache/sglang
  -e SGLANG_MUSA_JIT_CACHE_DIR=/tmp/sglang_cache/musa
  -e PYTHONUNBUFFERED=1
)

[ "${USE_USERQ}" = "1" ] && ENV_ARGS+=(-e MUSA_USERQ=1)

if [ "${ENABLE_P0}" = "1" ]; then
  ENV_ARGS+=(-e SGLANG_OPT_MUSA_MHC_MIX_DOT=1 -e SGLANG_MUSA_MHC_COMBINE_NORM=1)
  if [ "${ROLE}" != "prefill" ]; then
    ENV_ARGS+=(-e SGLANG_MUSA_FP8_LINEAR_OPT=1 -e SGLANG_MUSA_FP8_TP1_LINEAR_OPT=1 -e SGLANG_MUSA_MATE_DECODE_BLOCK128=1)
  fi
  if [ "${ROLE}" != "decode" ]; then
    ENV_ARGS+=(-e SGLANG_MUSA_MATE_DENSE_BLOCK128=1)
  fi
fi

if [ -n "${TRITON_HOOK_FILE}" ] && [ -f "${TRITON_HOOK_FILE}" ]; then
  RT_ARGS+=(-v "${TRITON_HOOK_FILE}:/workspace/sglang/python/sglang/srt/layers/moe/moe_runner/triton.py:ro")
fi
ENV_ARGS+=(
  -e SGLANG_MUSA_FP4FP8_MUBIN_DECODE="${ENABLE_FP4FP8_DECODE}"
  -e SGLANG_MUSA_FP4FP8_MUBIN_DECODE_MIN_TOKENS=2
  -e SGLANG_MUSA_FP4FP8_MUBIN_DECODE_MAX_M=256
  -e SGLANG_MUSA_FP4FP8_MUBIN_PREFILL="${ENABLE_FP4FP8_PREFILL}"
)
[ -n "${REASONING_EFFORT}" ] && ENV_ARGS+=(-e SGLANG_DSV41_REASONING_EFFORT="${REASONING_EFFORT}")
[ -n "${MAX_NEW_TOKENS_LIMIT}" ] && ENV_ARGS+=(-e SGLANG_MAX_NEW_TOKENS_LIMIT="${MAX_NEW_TOKENS_LIMIT}")

SRV_ARGS=(
  --model-path "${MODEL_DIR}"
  --served-model-name "${SERVED_NAME}"
  --trust-remote-code
  --device musa
  --tp-size 8
  --ep-size 8
  --attention-backend dsv4
  --moe-runner-backend triton
  --mem-fraction-static "${MEM_FRAC}"
  --context-length "${CTX_LEN}"
  --max-total-tokens "${MAX_TOTAL_TOKENS}"
  --watchdog-timeout 1800
  --host 0.0.0.0
  --port "${PORT}"
  --api-key "${API_KEY}"
)

if [ "${ENABLE_DSPARK}" = "1" ]; then
  read -r -a _BS_ARR <<< "${CUDA_GRAPH_BS_DECODE}"
  SRV_ARGS+=(--speculative-algorithm DSPARK --speculative-dspark-block-size 5 --cuda-graph-bs-decode "${_BS_ARR[@]}")
fi

if [ "${ENABLE_SWA_REPLAY}" = "1" ] && [ "${ROLE}" != "decode" ]; then
  SRV_ARGS+=(--enable-decoder-swa-bounded-replay)
fi

if [ "${ENABLE_HICACHE_SSD}" = "1" ] && [ "${ROLE}" != "decode" ]; then
  mkdir -p "${HICACHE_SSD_DIR}"
  RT_ARGS+=(-v "${HICACHE_SSD_DIR}:${HICACHE_SSD_DIR}")
  SRV_ARGS+=(
    --enable-hierarchical-cache
    --hicache-ratio "${HICACHE_RATIO}"
    --hicache-mem-layout page_first
    --hicache-storage-backend file
    --hicache-storage-backend-extra-config "{\"file_path\":\"${HICACHE_SSD_DIR}\"}"
  )
fi

if [ "${ROLE}" = "prefill" ] || [ "${ROLE}" = "decode" ]; then
  if [ -z "${IB_DEVICES}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    IB_DEVICES="$(bash "${SCRIPT_DIR}/detect_roce_map.sh")"
  fi
  SRV_ARGS+=(
    --disaggregation-mode "${ROLE}"
    --disaggregation-transfer-backend mooncake
    --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}"
  )
  [ -n "${IB_DEVICES}" ] && SRV_ARGS+=(--disaggregation-ib-device "${IB_DEVICES}")
fi

if [ -n "${REASONING_PARSER}" ]; then
  SRV_ARGS+=(--reasoning-parser "${REASONING_PARSER}")
fi
if [ -n "${REASONING_EFFORT}" ]; then
  SRV_ARGS+=(--default-chat-template-kwargs "{\"thinking\":true,\"reasoning_effort\":\"${REASONING_EFFORT}\"}")
fi

docker rm -f "${CNAME}" >/dev/null 2>&1 || true
echo "[deepinfer] Launching ${CNAME} (role=${ROLE}, MUSA_USERQ=${USE_USERQ}, port=${PORT}, ib=${IB_DEVICES:-none})"
exec docker run -d --name "${CNAME}" --network host --ipc host --shm-size 128g \
  "${RT_ARGS[@]}" "${ENV_ARGS[@]}" "${IMG}" \
  bash -lc '
    # Keep host libmusa.so.5.2.0 symlink consistent when running a 5.3.0-beta image on 5.2.0 host driver
    if [ -f /usr/lib/x86_64-linux-gnu/libmusa.so.5.2.0 ]; then
      ln -sf /usr/lib/x86_64-linux-gnu/libmusa.so.5.2.0 /usr/lib/x86_64-linux-gnu/libmusa.so.1
      ln -sf /usr/lib/x86_64-linux-gnu/libmusa.so.1 /usr/lib/x86_64-linux-gnu/libmusa.so
    fi
    exec python3 -m sglang.launch_server "$@"
  ' -- "${SRV_ARGS[@]}"
