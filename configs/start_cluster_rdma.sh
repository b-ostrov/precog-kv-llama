#!/usr/bin/env bash
# Launch PreCogKV against an active multi-node llama-cluster (:8090 over RPC/RDMA)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${1:-$SCRIPT_DIR/cluster_rdma.env}"

export LLAMA_SWAT_DIR
echo "Connecting to llama-cluster at $CLUSTER_URL..."
precog-kv serve \
  --mode cluster \
  --cluster-url "$CLUSTER_URL" \
  --main-model "$MAIN_MODEL_ID" \
  --decider-model "$DECIDER_MODEL_ID" \
  --bundle "$PRECOG_BUNDLE" \
  --embd "$MAIN_TOKEN_EMBD" \
  --swat-dir "$LLAMA_SWAT_DIR" \
  --port "$PROXY_PORT"
