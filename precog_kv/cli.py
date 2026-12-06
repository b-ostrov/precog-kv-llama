"""Command-line interface for PreCogKV (`precog-kv serve | demo | extract-embd | check`)."""
from __future__ import annotations

import argparse
import json

from .extract_embd import extract_token_embd_from_gguf
from .proxy import serve_proxy
from .runtime import PreCogKVRuntime
from .transport import LlamaEndpoint


def _build_endpoint(args) -> LlamaEndpoint:
    if args.mode == "cluster":
        return LlamaEndpoint.from_cluster(
            cluster_url=args.cluster_url,
            main_model_id=args.main_model,
            decider_model_id=args.decider_model,
            swat_dir=args.swat_dir,
        )
    return LlamaEndpoint.from_single_node(
        main_url=args.main_url,
        decider_url=args.decider_url,
        swat_dir=args.swat_dir,
        main_model=args.main_model,
    )


def _add_conn_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=["single", "cluster"], default="single",
                   help="single: two standalone llama-server URLs (1 machine); cluster: llama-cluster router (:8090)")
    p.add_argument("--main-url", default="http://127.0.0.1:8081", help="Main llama-server URL (single mode)")
    p.add_argument("--decider-url", default="http://127.0.0.1:8082", help="Decider llama-server URL (single mode)")
    p.add_argument("--cluster-url", default="http://127.0.0.1:8090", help="llama-cluster router URL (cluster mode)")
    p.add_argument("--main-model", default="qwen3.8-flash-next-split-mtp", help="Main model ID")
    p.add_argument("--decider-model", default="pplx-decider-flash-spark", help="Decider model ID (cluster mode)")
    p.add_argument("--swat-dir", default=None, help="Shared IPC directory (LLAMA_SWAT_DIR)")


def main() -> None:
    ap = argparse.ArgumentParser(prog="precog-kv", description="PreCogKV for llama.cpp (single-node & RDMA cluster)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ext = sub.add_parser("extract-embd", help="Extract token_embd.weight f16 from your local Qwen3.8 GGUF")
    p_ext.add_argument("--gguf", required=True, help="Path to local Qwen3.8-Flash-Next GGUF file")
    p_ext.add_argument("--out", default="./main_token_embd_f16.npy", help="Output .npy path")

    p_chk = sub.add_parser("check", help="Check connectivity to Main and Decider llama-server endpoints")
    _add_conn_args(p_chk)

    p_srv = sub.add_parser("serve", help="Run OpenAI-compatible PreCogKV proxy (/v1/chat/completions)")
    _add_conn_args(p_srv)
    p_srv.add_argument("--bundle", required=True, help="Local path or HuggingFace repo ID (e.g. B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38)")
    p_srv.add_argument("--embd", required=True, help="Path to main_token_embd_f16.npy extracted via `precog-kv extract-embd`")
    p_srv.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8095)

    p_demo = sub.add_parser("demo", help="Run a quick single-turn live test against your llama-server setup")
    _add_conn_args(p_demo)
    p_demo.add_argument("--bundle", required=True)
    p_demo.add_argument("--embd", required=True)
    p_demo.add_argument("--device", default="auto")
    p_demo.add_argument("--prompt", default="What is 37 * 43 - 19 * 11? Reply with only the integer.")

    args = ap.parse_args()
    if args.cmd == "extract-embd":
        out = extract_token_embd_from_gguf(args.gguf, args.out)
        print(f"Extracted token_embd.weight -> {out}")
        return
    if args.cmd == "check":
        ep = _build_endpoint(args)
        print(json.dumps(ep.health(), indent=2))
        return
    if args.cmd == "serve":
        ep = _build_endpoint(args)
        rt = PreCogKVRuntime(ep, args.bundle, args.embd, device=args.device)
        serve_proxy(rt, host=args.host, port=args.port)
        return
    if args.cmd == "demo":
        ep = _build_endpoint(args)
        rt = PreCogKVRuntime(ep, args.bundle, args.embd, device=args.device)
        res = rt.complete_turn([{"role": "user", "content": args.prompt}])
        print(json.dumps({k: v for k, v in res.items() if k != "raw"}, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
