#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Multi-node 1P:1D or 1P:2D Mooncake RoCEv2 PD-disaggregated launcher for MTT S5000.
# Example (1P:2D):
#   DEEPINFER_IMAGE=... DEEPINFER_MODEL_DIR=/models/DeepSeek-V4.1-Flash \
#   PREFILL_NODE=node0 DECODE_NODES="node1 node2" bash launch_pd_cluster.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFILL_NODE="${PREFILL_NODE:?Set PREFILL_NODE (SSH hostname)}"
DECODE_NODES="${DECODE_NODES:?Set DECODE_NODES (space-separated SSH hostnames)}"
IMG="${DEEPINFER_IMAGE:?Set DEEPINFER_IMAGE}"
MODEL_DIR="${DEEPINFER_MODEL_DIR:?Set DEEPINFER_MODEL_DIR}"
API_KEY="${DEEPINFER_API_KEY:-EMPTY}"
ROUTER_PORT="${DEEPINFER_ROUTER_PORT:-30000}"
PREFILL_PORT="${DEEPINFER_PREFILL_PORT:-30011}"
DECODE_PORT="${DEEPINFER_DECODE_PORT:-30002}"
BOOTSTRAP_PORT="${DEEPINFER_BOOTSTRAP_PORT:-8998}"

PREFILL_IP="$(ssh "${PREFILL_NODE}" "hostname -I | awk '{print \$1}'")"
echo "[deepinfer-pd] Prefill node=${PREFILL_NODE} (${PREFILL_IP}:${PREFILL_PORT}, MUSA_USERQ=0)"
ssh "${PREFILL_NODE}" "DEEPINFER_ROLE=prefill DEEPINFER_IMAGE='${IMG}' DEEPINFER_MODEL_DIR='${MODEL_DIR}' DEEPINFER_API_KEY='${API_KEY}' DEEPINFER_PORT='${PREFILL_PORT}' DEEPINFER_BOOTSTRAP_PORT='${BOOTSTRAP_PORT}' DEEPINFER_HOST_IP='${PREFILL_IP}' bash '${SCRIPT_DIR}/launch_worker.sh'"

ROUTER_DECODE_ARGS=()
for dnode in ${DECODE_NODES}; do
  dip="$(ssh "${dnode}" "hostname -I | awk '{print \$1}'")"
  echo "[deepinfer-pd] Decode node=${dnode} (${dip}:${DECODE_PORT}, MUSA_USERQ=1)"
  ssh "${dnode}" "DEEPINFER_ROLE=decode DEEPINFER_IMAGE='${IMG}' DEEPINFER_MODEL_DIR='${MODEL_DIR}' DEEPINFER_API_KEY='${API_KEY}' DEEPINFER_PORT='${DECODE_PORT}' DEEPINFER_HOST_IP='${dip}' bash '${SCRIPT_DIR}/launch_worker.sh'"
  ROUTER_DECODE_ARGS+=(--decode "http://${dip}:${DECODE_PORT}")
done

echo "[deepinfer-pd] Launching PD Router on ${PREFILL_NODE}:${ROUTER_PORT} (cache_aware + power_of_two)"
ssh "${PREFILL_NODE}" "docker rm -f deepinfer_router_${PREFILL_NODE} >/dev/null 2>&1 || true; \
  docker run -d --name deepinfer_router_${PREFILL_NODE} --network host '${IMG}' \
  python3 -m sglang_router.launch_router --pd-disaggregation \
    --host 0.0.0.0 --port '${ROUTER_PORT}' \
    --prefill-policy cache_aware --decode-policy power_of_two \
    --prefill 'http://${PREFILL_IP}:${PREFILL_PORT}' '${BOOTSTRAP_PORT}' \
    ${ROUTER_DECODE_ARGS[*]}"

echo "[deepinfer-pd] Endpoint ready once workers finish graph capture: http://${PREFILL_IP}:${ROUTER_PORT}/v1"
