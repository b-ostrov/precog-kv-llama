# PreCogKV 1.0 (`precog-kv-llama`)

**Precognitive KV-Cache Injection & Latent Prefill Teleportation for `llama.cpp`** — runs on **both single-machine setups** (1 Mac / 1 Linux GPU) **and multi-node RPC/RDMA clusters** (e.g. Mac Studio + NVIDIA DGX Spark over ConnectX-5 RoCEv2).

<p align="center">
  <img src="assets/precog_kv_lattice.gif" alt="PreCogKV 1.0 — High-confidence premonition vs low-confidence pause and study (B&W Dot-Lattice Art)" width="920">
</p>

> *"It happens: you're standing in front of the coffee machine, and your hand just reaches for 'Americano,' even though you hadn't even thought, 'What would be good with that.' It's a confidence that's grown out of a hundred previous mornings. And sometimes it's the opposite: you see a new word on the packaging, and your brain goes, 'Wait, what is this? I need to figure it out.' And you're no longer acting — you're learning.*
>
> *In PreCogKV, this is exactly the mechanism at play. **Decider** is that very quick mind: it looks, feels confident, and makes the decision. And **Main** is 'the one who knows how to doubt': if the confidence is high, it acts immediately; if it's low, it takes a pause and goes to study on its own. And the most interesting thing is: the decision doesn't come in text form. It fits right into the model's internal representations — as if the model itself came up with it. Like a premonition..."*

---

## Research Inspiration

**PreCogKV 1.0** is an open-source, production `llama.cpp` implementation inspired by direct latent KV-cache communication research:

- **Swarm Telepathy** — [arXiv:2610.15095](https://arxiv.org/abs/2610.15095)
- **Cache-to-Cache (C2C): Direct Semantic Communication Between Large Language Models** — Tianyu Fu, Zihan Min, Hanling Zhang, Jichao Yan, Guohao Dai, Wanli Ouyang, Yu Wang (Tsinghua University, ICLR) — [arXiv:2510.03215](https://arxiv.org/abs/2510.03215) · [thu-nics/C2C](https://github.com/thu-nics/C2C)

Instead of forcing a small routing model to emit text directives (paying generation latency + semantic loss) and forcing a giant main model to re-prefill massive structured JSON/SQL/CSV tool responses token by token, **PreCogKV 1.0** writes directly into the receiver's quantized attention KV cache & sparse indexer (`Qwen/Qwen3.8-Flash-Next Q4_K_XL`, `q8_0` KV) from a fast 4B non-causal sender (`perplexity-ai/pplx-decider-flash-v1.2`).

---

## The Problem We Solve

<p align="center">
  <img src="assets/chart_problem_solution.png" alt="What Problem PreCogKV Solves" width="920">
</p>

Agentic workflows on large hybrid reasoning models hit two severe bottlenecks:
1. **Thinking-token tax:** The main model burns hundreds of reasoning tokens per turn just to decide *which* tool to call or *when* to stop.
2. **Structured prefill wall:** Real MCP/API tool calls (`get_route`, `search_avia`, SQL dumps, K8s JSON, CSVs) return `2,000–12,000+` tokens of structured data that stall the main model's prefill.

**PreCogKV 1.0** solves both simultaneously with **three lightweight modules (`1.72 GB` total, `0 GB` kNN)**:

| Production Module (v1.0) | Params / Size | What It Does | Real `llama-server Q4_K_XL` Score |
|---|---:|---|---:|
| **PreCogKV Steering Projector 1.0** (`precog_projector_v1.0.safetensors`) | 130.8M · 499 MB | Writes `K=16` token-aligned virtual QSA KV+Indexer slots before Main's assistant header (**0 text directives**, **0 GDN mutation**, **26.9 ms MPS**) | **342 / 343 (99.71%)** OOD · **100%** zero-shot new tools |
| **PreCogKV Structured Mapper 1.0** (`precog_mapper_{trunk,khead,vhead}_v1.0.safetensors`) | 1.03 GB · **0 GB kNN** | Translates 8 layers of the 4B Decider into Main's 12 QSA layers + indexer keys (`tail=256`), skipping 85–95% of structured payload prefill | **478 / 479 (99.79%)** (`118/118 = 100%` 12 EN+RU domains) |
| **PreCogKV Format Gate 1.0** | `< 0.1 ms` CPU | Deterministic structured-vs-prose gate ensuring unstructured prose always uses native prefill | **158 / 158 (100.0%)** (`0%` false prose maps) |

<p align="center">
  <img src="assets/chart_benchmark_250.png" alt="PreCogKV 1.0 — 250-Task Live Cluster Release Benchmark" width="920">
</p>

### 250-Task Live RDMA Cluster Summary (`750` runs · 8 tracks · EN+RU)

| Mode | Pass Rate | Avg Compute | Speedup vs Think | Avg Main GPU | Avg Think Tok | Skipped Prefill | Hijacked Tools |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`PreCogKV 1.0`** | **229/250 (91.6%)** *(236/250 = 94.4% w/ `respect_reasoning`)* | **7.93s** | **1.53×** *(**2.58×** Live MCP)* | **5.03s** *(2.42× less)* | **10.1** *(15.6× less)* | **327,778** | **0** |
| `decider_main_text` | 244/250 (97.6%) | 11.11s | 1.09× | 9.92s | 41.2 | 0 | 0 |
| `main_think` | 241/250 (96.4%) | 12.15s | 1.00× | 12.15s | 157.9 | 0 | 1 |

**Transport v2 + `respect_reasoning` Micro-Verification (Live RDMA):**
- **Persistent `llama_context` + zero-disk inline `fp16` Projector IPC:** `ctx_init` **11.4× faster** (`26.3 ms → 2.3 ms` Decider, `78.0 ms → 7.9 ms` Main), **0 disk files**, `-108 ms` per turn.
- **2-file packed `fp16` Mapper IPC (vs 108 `.f32` files):** KV insert **2.12× faster** (`150.0 ms → 70.8 ms`), `4/4 (100%)` exact match, `-259 ms` per mapped turn.
- **Reasoning-aware policy recovery:** **7 / 7 (100%)** of audited reasoning & multi-step misses (`R06`, `R10`, `R12`, `R26`, `C02`, `C06`, `C11`) recovered — including turning `C11`'s `102.8s` loop into a `39.6s` clean pass!

<p align="center">
  <img src="assets/chart_offline_verification.png" alt="Real llama-server Q4_K_XL Verification" width="920">
</p>

---

## Model Weights (HuggingFace)

- **PreCogKV 1.0 Bundle (`1.72 GB`, `0 GB` kNN):** [`B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38`](https://huggingface.co/B-ostrov/PreCogKV-v1.0-Decider4B-Qwen38)
- **Sender Base Model:** [`perplexity-ai/pplx-decider-flash-v1.2`](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) (`Q8_0` GGUF)
- **Receiver Base Model:** [`Qwen/Qwen3.8-Flash-Next`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (`Q4_K_XL` GGUF, `q8_0` KV)

---

## Quickstart (`llama.cpp` — Single Machine OR Multi-Node Cluster)

### 1. Apply the `llama.cpp` Patch & Build `llama-server`

PreCogKV adds a clean opt-in `/internal/swat` KV-insertion endpoint (`insert_rows`, `qwen4exp` sparse-attention `mark_idx_stale`, 2-slot `pinned + rolling` prefix cache, persistent `llama_context` pool, and zero-disk/packed `fp16` tensor IPC) to `llama-server`:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git apply /path/to/precog-kv-llama/patches/llama-cpp-precog-kv.patch
cmake -B build && cmake --build build --target llama-server -j
```

### 2. Install `precog-kv` & Extract Local Token Embeddings (~2s)

No base Qwen weights are redistributed. Extract `token_embd.weight` (`f16`) once from your own local `Qwen3.8-Flash-Next` GGUF:

```bash
git clone https://github.com/b-ostrov/precog-kv-llama
cd precog-kv-llama
pip install -e . gguf

precog-kv extract-embd \
  --gguf /path/to/Qwen3.8-Flash-Next-Q4_K_XL.gguf \
  --out ./main_token_embd_f16.npy
```

### 3A. Single-Machine Mode (NO Cluster / NO RDMA Needed)

Runs both `pplx-decider-flash-v1.2` (`:8082`) and `Qwen3.8-Flash-Next` (`:8081`) on one Apple Silicon Mac or Linux GPU box and exposes a drop-in OpenAI proxy on `:8095`:

```bash
# Edit GGUF & bundle paths in configs/single_node.env, then:
./configs/start_single_node.sh configs/single_node.env
```

### 3B. Multi-Node RDMA Cluster Mode (`llama-cluster` `:8090`)

Auto-discovers active child `llama-server` ports from your distributed cluster (e.g. Mac Studio M2 Ultra + NVIDIA DGX Spark over ConnectX-5 RoCEv2 RDMA):

```bash
# Edit configs/cluster_rdma.env, then:
./configs/start_cluster_rdma.sh configs/cluster_rdma.env
```

### 4. Use with Any OpenAI Client / OpenWebUI / Cursor / MCP Agent

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8095/v1", api_key="local")
resp = client.chat.completions.create(
    model="precog-kv-1.0",
    messages=[{"role": "user", "content": "What is the weather tomorrow in Berlin?"}],
    tools=[...],
)
print(resp.choices[0].message)
```

---

## Live Benchmarks & Documentation

- **[BENCHMARKS.md](BENCHMARKS.md)** — Complete 250-task (`750`-run, 8-track, EN+RU) live cluster benchmark + Transport v2 micro-verification.
- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Deep dive into token-aligned KV projection, `q8_0` Hadamard rotation, `qwen4exp` DSA `k-pool` invalidation, and 2-slot prefix caching.
- **[ROADMAP.md](ROADMAP.md)** — Transparent audit of every failure mode & bottleneck plus our v2 engineering plan.

## Citation

```bibtex
@misc{precogkv2026,
  title  = {PreCogKV 1.0: Precognitive KV-Cache Injection and Latent Prefill Teleportation for llama.cpp},
  year   = {2026},
  url    = {https://github.com/b-ostrov/precog-kv-llama}
}

@article{swarmtelepathy2026,
  title   = {Swarm Telepathy},
  journal = {arXiv preprint arXiv:2610.15095},
  year    = {2026}
}

@inproceedings{fu2025c2c,
  title     = {Cache-to-Cache: Direct Semantic Communication Between Large Language Models},
  author    = {Fu, Tianyu and Min, Zihan and Zhang, Hanling and Yan, Jichao and Dai, Guohao and Ouyang, Wanli and Wang, Yu},
  booktitle = {ICLR},
  year      = {2026},
  eprint    = {2510.03215}
}
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
