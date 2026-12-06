"""Drop-in OpenAI-compatible HTTP proxy for PreCogKV (/v1/chat/completions, /v1/models, /health).

Works identically on single-node llama-server setups AND multi-node llama-cluster RDMA setups.
Any OpenAI SDK / OpenWebUI / Cursor / Continue / MCP agent can point its base_url here.
"""
from __future__ import annotations

import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .runtime import PreCogKVRuntime


def make_handler(runtime: PreCogKVRuntime, model_name: str):
    class PreCogProxyHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "endpoints": runtime.ep.health()})
                return
            if self.path in ("/v1/models", "/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": model_name, "object": "model", "owned_by": "precog-kv"}],
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            messages = req.get("messages", [])
            tools = req.get("tools")
            max_tokens = int(req.get("max_tokens", 1024))

            t0 = time.monotonic()
            try:
                res = runtime.complete_turn(messages, tools=tools, max_tokens=max_tokens)
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc), "type": "precog_kv_error"}})
                return

            msg: dict[str, Any] = {"role": "assistant", "content": res.get("content") or ""}
            if res.get("calls"):
                msg["tool_calls"] = res["calls"]
            if res.get("reasoning_content"):
                msg["reasoning_content"] = res["reasoning_content"]

            self._send_json(200, {
                "id": f"chatcmpl-precog-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.get("model", model_name),
                "choices": [{
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if res.get("calls") else "stop",
                }],
                "precog_kv": {
                    "path": res.get("path"),
                    "decider": res.get("decider"),
                    "format_gate": res.get("format_gate"),
                    "mapped_tokens": res.get("mapped_tokens", 0),
                    "elapsed_seconds": round(time.monotonic() - t0, 3),
                },
            })

        def log_message(self, fmt: str, *args) -> None:
            print(f"[precog-kv] {self.address_string()} {fmt % args}", flush=True)

    return PreCogProxyHandler


def serve_proxy(runtime: PreCogKVRuntime, host: str = "127.0.0.1", port: int = 8095, model_name: str = "precog-kv-1.0") -> None:
    server = ThreadingHTTPServer((host, port), make_handler(runtime, model_name))
    print(f"PreCogKV OpenAI-compatible proxy listening on http://{host}:{port}/v1/chat/completions", flush=True)
    print(f"  Main endpoint    : {runtime.ep.main_url}", flush=True)
    print(f"  Decider endpoint : {runtime.ep.decider_url}", flush=True)
    print(f"  Compute device   : {runtime.dev}", flush=True)
    server.serve_forever()
