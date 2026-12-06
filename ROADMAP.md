# PreCogKV 1.0 — Known Limitations, Failure Audit & v2 Roadmap

This document transparently catalogs every failure mode and latency bottleneck observed during our live **250-task (`750`-run, 8-track, EN+RU) RDMA cluster benchmark** and lays out the prioritized engineering roadmap for **PreCogKV v2**.

---

## 1. Complete 250-Task Failure Audit & Bottleneck Analysis

In the full `N = 250` live benchmark (`PreCogKV 1.0` pre-policy baseline: `229/250 = 91.6%`, `1.53×` compute speedup, `2.42×` less Main GPU, `15.6×` fewer thinking tokens, `327,778` skipped prefill tokens, `0` hijacked tools), every single miss out of the 21 non-exact runs fell into 5 clearly diagnosable buckets:

| # | Area | Observed in Live 250-Task Battle | Root Cause | Status |
|---|---|---|---|---|
| **P1** | **Forced `think=0` on reasoning-heavy turns** (`8` misses) | `direct_reason` math/string/logic (`R06`, `R10`, `R12`, `R26`) and complex multi-step chains (`C02`, `C06`, `C11` 102.8s loop, `M25`). | Even when Decider explicitly flagged `reasoning = low / medium / high`, the v1 benchmark wrapper forced `enable_thinking=False`. | **Fixed in v1.0 (`respect_reasoning=True`, verified in live micro-check)** |
| **P2** | **Per-request `llama_init_from_model` & 108-file SSD IPC** | ~30–130 ms context re-allocation per call + 108 separate `.f32` files per Mapper turn + 20–160 MB `H-31.f32` dump on Projector turns. | Research-era `/internal/swat` allocated a fresh `llama_context` per request and exchanged tensors as separate `.f32` files. | **Fixed in Transport v2 (`ctx_init` 10× faster, `0` disk files on Projector, `2` packed `fp16` files on Mapper, `1.8×–2.1×` faster KV insert)** |
| **P3** | **No MTP speculative drafting inside `/internal/swat`** | Generation in `/internal/swat` decoded 1 token/step (~17–25 tok/s) vs ~38–45 tok/s with MTP. | `server-swat.h::op=generate` ran a single-token loop without `ctx_dft`. | **Shipped in v1.1.0 (`49.7 avg / 75.4 peak tok/s`, `62.5%` accept, `2.83×` on Mapper)** |
| **P4** | **Two-pass Decider on Projector turns (`decide` + `H-31`)** | On Projector turns, Decider ran `/v1/decisions` (~0.35s) plus a second `op=features` pass (~0.24s) for `H-31[-1]`. | `/v1/decisions` did not return `l_out-31` alongside decision probabilities. | **Shipped in v1.1.0 (`return_h31: true`, −240 ms/turn)** |
| **P5** | **URL tool-suppression on `http_fetch` (`M32`, `M34`)** | On 2 live URL-fetching tasks (`httpbin.org/json`, `example.com`), Decider chose `no_tool` and Main answered from parametric memory. | Missing URL-presence guard + truncation marker in `_decider_context()`. | **Shipped in v1.1.0 (`M32` & `M34` PASS live)** |
| **P6** | **Dense-table neighbor slips on Mapper (`S21`, `S45`, `S53`, `S55`)** | 4/55 unseen 12-domain structured docs (`92.7%` exact-match, `55/55` mapped) picked an adjacent row/value (e.g., `209` instead of `200`, neighboring endpoint path). | Pure parametric `0 GB` kNN `K`-head occasionally blurs adjacent identical-schema rows in ultra-dense API logs (`tail=256`). | **v2.0 (dense-table contrastive K-head loss + optional `tail=512`)** |
| **P7** | **`no_tool` slot phrase leakage (`P01`) & universal unanswerable misses (`P03`, `P06`, `C17`)** | On 1/30 unanswerable SQuAD2 prose tasks (`P01`), Main echoed *"provide direct answer without tools"*. (On `P20`/`P25`, answers were semantically exact Russian inflections missed only by strict substring matching.) | Natural-language English tokens in the `no_tool` slot template `"ANSWER_DIRECTLY_WITHOUT_TOOLS\n"` can surface when the prompt has no grounded answer. | **v2.0 (non-lexical special control tokens for `no_tool`)** |
| **P8** | **Short-document break-even threshold** | At 512–1,500 tokens, Decider 8-layer extraction + Mapper forward (~1.8s) roughly breaks even with Main prefill (~2.0s); the biggest win (`2.5×–3.5×`) is at `2,500–15,000+` tokens. | 2-hop transfer of 8 hidden layers (`20,480`-dim/token). | **Improved in Transport v2 (`fp16` + persistent ctx); full win in v2.1 zero-copy shm/RDMA** |

---

## 2. Prioritized Engineering Roadmap

### Phase 1 — Transport v2 & Reasoning Policy (Shipped in PreCogKV 1.0)
- [x] **`mark_idx_stale(0, begin)` fix** in `server-swat.h` (`0/8 → 4/4 = 100%` sparse-attention visibility at `L > 2048`).
- [x] **2-slot `pinned + rolling` prefix cache** inside `do_insert()` (`~15 ms` multi-turn prefix restore).
- [x] **16K `op=features` limit** for large `8k–15k` JSON payloads.
- [x] **Persistent `llama_context` pool** in `server-swat.h` (`ctx_init`: `26–129 ms → 2.3–13.7 ms`, **10× faster**).
- [x] **Zero-disk inline `fp16` Projector IPC & 2-file packed `fp16` Mapper IPC** (`0` disk files on Projector; `2` files instead of `108` on Mapper; `150 ms → 71 ms` KV insert with `4/4 = 100%` exact match).
- [x] **Reasoning-aware turn policy (`respect_reasoning=True`)**: honors Decider's `reasoning` signal when uncertain or on math/logic/multi-step chains.

### Phase 2 — v1.1.0 Engine Upgrades (Shipped!) & v2.0 Weights
- [x] **MTP speculative drafting (`K=4`, `n_rs_seq` exact rollback, user-turn seeding) inside `/internal/swat`** (`49.7 avg / 75.4 peak tok/s`, `62.5%` accept; `3.08×` slice / `4.34×` Main GPU / `2.18×` cal. 250 / `3.56×` Live MCP).
- [x] **Single-pass `/v1/decisions` with `return_h31: true`**: captures `l_out-31` in one Decider pass (`−240 ms/turn`, all 8/8 tracks faster than `main_think`).
- [x] **URL-presence guard & explicit `[TRUNCATED]` pagination markers** in `precog_kv/runtime.py` (`M32` & `M34` PASS live).
- [ ] **Native `server_slot` SSE streaming (`stream: true`)** for token-by-token UI streaming.
- [ ] **Steering Projector 2.0 (weight retraining):** replace English `no_tool` template words with non-lexical special control tokens (`0%` phrase leakage on `P01`).
- [ ] **Structured Mapper 2.0 (weight retraining):** add hard-negative adjacent-row contrastive loss on dense logs/tables to push unseen 12-domain exact-match from `92.7%` → `98%+` while staying `0 GB` kNN.

### Phase 3 — Zero-Copy Multi-Node & New Model Pairs (v2.1+)
- [ ] **Zero-copy POSIX `shm` / GPU-direct RDMA KV handoff** between Decider and Main processes.
- [ ] **Adaptive Format Gate threshold** (auto-calibrating `min_tokens` based on local prefill speed vs Mapper throughput).
- [ ] **Weights for additional open-weight model pairs** (e.g., Qwen3-4B → Qwen3-32B/235B, Llama-4 Scout → Maverick, DeepSeek-V3.2).
