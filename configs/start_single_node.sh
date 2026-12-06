#!/usr/bin/env bash
# Launch PreCogKV on a SINGLE machine (no cluster, no RDMA needed):
#   1. Decider (pplx-decider-flash-v1.2, 4B non-causal) on :8082
#   2. Main (Qwen3.8-Flash-Next Q4_K_XL, q8_0 KV)       on :8081
#   3. OpenAI-compatible PreCogKV Proxy                 on :8095
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${1:-$SCRIPT_DIR/single_node.env}"

mkdir -p "$LLAMA_SWAT_DIR"
export LLAMA_SWAT_DIR

# Generate SWAT auth token if absent
if [ ! -f "$LLAMA_SWAT_DIR/.authorization.json" ]; then
  python3 -c "import json, os, time; open('$LLAMA_SWAT_DIR/.authorization.json','w').write(json.dumps({'token': os.urandom(32).hex(), 'expires': int(time.time()) + 86400*365}))"
fi

echo "[1/3] Starting Decider (4B non-causal) on :$DECIDER_PORT..."
"$LLAMA_SERVER_BIN" \
  -m "$DECIDER_GGUF" \
  --port "$DECIDER_PORT" --host 127.0.0.1 \
  -c 16384 -b 8192 -ub 8192 \
  -ctk f16 -ctv f16 -np 1 \
  > "$LLAMA_SWAT_DIR/decider.log" 2>&1 &
DEC_PID=$!

echo "[2/3] Starting Main (Qwen3.8-Flash-Next) on :$MAIN_PORT..."
"$LLAMA_SERVER_BIN" \
  -m "$MAIN_GGUF" \
  --port "$MAIN_PORT" --host 127.0.0.1 \
  -c 32768 -b 2048 -ub 2048 \
  -ctk q8_0 -ctv q8_0 -np 1 \
  > "$LLAMA_SWAT_DIR/main.log" 2>&1 &
MAIN_PID=$!

trap 'echo "Stopping llama-servers..."; kill $DEC_PID $MAIN_PID 2>/dev/null || true' EXIT

echo "Waiting for both llama-servers to report /health..."
for port in "$DECIDER_PORT" "$MAIN_PORT"; do
  until curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    sleep 1
  done
done

echo "[3/3] Starting PreCogKV OpenAI-compatible proxy on :$PROXY_PORT..."
precog-kv serve \
  --mode single \
  --main-url "http://127.0.0.1:$MAIN_PORT" \
  --decider-url "http://127.0.0.1:$DECIDER_PORT" \
  --bundle "$PRECOG_BUNDLE" \
  --embd "$MAIN_TOKEN_EMBD" \
  --swat-dir "$LLAMA_SWAT_DIR" \
  --port "$PROXY_PORT"
