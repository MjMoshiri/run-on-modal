# Choosing & Configuring the GPU

This document explains how to pick and configure a Modal GPU for serving an OpenAI-compatible LLM endpoint (llama.cpp / vLLM) for a ~35B-A3B MoE model (35B total parameters, 3B active). Everything below is grounded in current Modal docs; source URLs are cited inline.

> Verified 2026-07-12 against Modal's live pricing page and GPU guide. Modal's string-based GPU API is intentionally forward-compatible ("allows for the introduction of new GPU models without requiring SDK upgrades"), so new GPU names can appear without an SDK bump — re-check the pricing page before committing to a number.

---

## 1. GPU types, VRAM, and current pricing

Prices below are Modal's on-demand per-hour rates, read directly from the pricing page (https://modal.com/pricing). VRAM figures marked "(Modal docs)" are quoted from https://modal.com/docs/guide/gpu; the rest are the standard NVIDIA SKU capacities for the parts Modal provisions.

| GPU | VRAM | $/hour | $/second | Notes |
|---|---|---|---|---|
| Nvidia T4 | 16 GB | $0.59 | $0.000164 | Cheapest; small/quantized models only |
| Nvidia L4 | 24 GB | $0.80 | $0.000222 | Efficient inference, low power |
| Nvidia A10 | 24 GB | $1.10 | $0.000306 | (was exposed as "A10G") |
| Nvidia L40S | 48 GB (Modal docs) | $1.95 | $0.000542 | Ada; strong fp8/bf16 inference value |
| Nvidia A100 40GB | 40 GB (Modal docs) | $2.10 | $0.000583 | |
| Nvidia A100 80GB | 80 GB (Modal docs) | $2.50 | $0.000694 | |
| Nvidia RTX PRO 6000 | 96 GB | $3.03 | $0.000842 | Blackwell workstation part |
| Nvidia H100 | 80 GB | $3.95 | $0.001097 | Hopper; high throughput |
| Nvidia H200 | 141 GB (Modal docs) | $4.54 | $0.001261 | Same compute as H100, more/faster VRAM |
| Nvidia B200 | 180 GB | $6.25 | $0.001736 | Blackwell datacenter |
| Nvidia B300 | ~288 GB | $7.10 | $0.001972 | Newest, largest |

Billing is per-second with no charge for idle time ("pay for what you use ... billing occurs exclusively during actual computation"), source: https://modal.com/pricing.

Max GPUs per container (https://modal.com/docs/guide/gpu): "B300, B200, H200, H100, A100, L4, T4 and L40S instances support up to 8 GPUs (up to 2,304 GB GPU RAM), and A10 instances support up to 4 GPUs (up to 96 GB GPU RAM)."

---

## 2. Requesting GPUs — exact syntax

Modal uses **strings** in the function/server decorator. Strings are case-insensitive (source: https://modal.com/docs/guide/modal-1-0-migration).

```python
gpu="H100"          # single GPU
gpu="H100:8"        # 8 GPUs in one container ("TYPE:count")
gpu="A100-80GB"     # a specific memory variant
```

Your repo builds this from env vars, which is the idiomatic pattern:

```python
GPU   = os.environ.get("GPU", "L40S")
N_GPU = int(os.environ.get("N_GPU", "1"))

@app.server(gpu=f"{GPU}:{N_GPU}")   # e.g. "L40S:2"
def serve(): ...
```

Note: `f"{GPU}:1"` (i.e. `"L40S:1"`) is accepted and equivalent to `"L40S"`. No special-casing of the single-GPU case is required.

### A100 memory variants
- `gpu="A100"` → 40GB by default; Modal "may automatically upgrade A100 requests to 80GB versions at no extra cost."
- `gpu="A100-80GB"` → pins the 80GB part.
(Source: https://modal.com/docs/guide/gpu)

### Special variants (from the GPU guide)
- `gpu="H100!"` — the trailing `!` prevents Modal from silently upgrading you to an H200.
- `gpu="B200+"` — lets Modal use either B200 or B300, billed at the B200 rate.

### Deprecated form — do NOT use
The old object API is deprecated (source: https://modal.com/docs/guide/modal-1-0-migration):

| Deprecated | Current |
|---|---|
| `gpu=modal.gpu.H100()` | `gpu="H100"` |
| `gpu=modal.gpu.A100(size="80GB")` | `gpu="A100-80GB"` |
| `gpu=modal.gpu.H100(count=8)` | `gpu="H100:8"` |

**Common misconception to avoid:** `modal.gpu.A100(...)` still appears in older blog posts and StackOverflow answers. It is deprecated in Modal 1.0. Use the string form; it is the only form that gets new GPU models without an SDK upgrade.

### Mapping to vLLM `--tensor-parallel-size`
The GPU count in the string must equal vLLM's tensor-parallel size. Modal's own vLLM example does exactly this (source: https://modal.com/docs/examples/vllm_inference):

```python
N_GPU = 1
@app.server(gpu=f"H200:{N_GPU}"): ...
cmd += ["--tensor-parallel-size", str(N_GPU)]
```

So in your repo, `N_GPU` should feed **both** `gpu=f"{GPU}:{N_GPU}"` **and** `--tensor-parallel-size {N_GPU}`. For **llama.cpp** there is no tensor-parallel flag in the same sense; multi-GPU is handled via `--split-mode` / `--tensor-split` / layer offload, and a single GPU is by far the common case for GGUF.

Constraint: vLLM requires `num_attention_heads` to be divisible by tensor-parallel size, so valid `N_GPU` values are typically 1, 2, 4, 8 — not arbitrary.

---

## 3. VRAM sizing

### Step 1 — weights
Multiply total parameters by bytes/param for the chosen precision:

| Precision | Bytes/param | 35B total weights | 3B active (compute only) |
|---|---|---|---|
| bf16/fp16 | ~2.0 | ~70 GB | — |
| fp8 | ~1.0 | ~35 GB | — |
| Q4 GGUF | ~0.5–0.6 | ~18–21 GB | — |

**Critical MoE point:** for a 35B-A3B model you must size VRAM to the **full 35B parameters**, not the 3B active ones. All experts live in GPU memory simultaneously; only 3B are *computed* per token. Active-param count drives speed/compute, **not** memory footprint. Do not size a GPU as if this were a 3B model.

### Step 2 — KV cache (grows with context and concurrency)
Rough estimate:

```
KV bytes ≈ 2 (K+V) × n_layers × n_kv_heads × head_dim × bytes/elem × context_len × concurrent_seqs
```

For a 30–35B-class model with grouped-query attention, budget on the order of **~0.1–0.2 GB per 1K tokens** of context, per concurrent sequence (fp16 KV). Example: 32K context, a handful of concurrent requests → several GB. For coding workloads (long contexts, big prompt prefill) the KV cache is a real, not negligible, term. vLLM reserves most free VRAM for KV/paging via `--gpu-memory-utilization` (default 0.9).

### Step 3 — overhead
Add ~10–20% headroom for CUDA context, activations, fragmentation, and vLLM's paged allocator.

### Rule-of-thumb: cheapest GPU that fits a 35B-A3B model

| Engine / precision | Weights | + KV + overhead | Cheapest single GPU that fits | $/hr |
|---|---|---|---|---|
| Q4 GGUF (llama.cpp) | ~18–21 GB | ~24–30 GB | **L40S (48 GB)** — or A100-40GB | $1.95 |
| Q4 GGUF, tight/short ctx | ~18–21 GB | ~22–24 GB | A10 / L4 (24 GB) — long ctx risky | $1.10 / $0.80 |
| fp8 (vLLM) | ~35 GB | ~42–48 GB | **L40S (48 GB)** for modest ctx; **A100-80GB / H100 (80 GB)** for long ctx + concurrency | $1.95 / $2.50 / $3.95 |
| bf16 (vLLM) | ~70 GB | ~80–90 GB | **H100/A100-80GB (80 GB)**, tight; **H200 (141 GB)** for comfortable KV | $3.95 / $4.54 |

Practical defaults:
- **llama.cpp Q4** → single **L40S** ($1.95/hr) is the sweet spot; drop to A10 only for short-context experiments.
- **vLLM fp8** → single **L40S** if VRAM budget allows; step to a single **H100/A100-80GB** when you need long context or high concurrency.
- **vLLM bf16** → single **H100 or H200**; use H200 to avoid multi-GPU.

---

## 4. Multi-GPU / tensor parallelism vs. one bigger GPU

Use **multiple GPUs (tensor parallelism)** when:
- The model + KV cache does not fit in the largest single GPU you can get, or
- You need more aggregate memory bandwidth / throughput than one card provides.

Prefer **one bigger GPU** when it fits, because tensor parallelism adds cross-GPU communication (NCCL all-reduce) overhead and near-linear cost with sub-linear latency benefit for a single request.

**Cost tradeoff for a 35B-A3B model:** this model fits comfortably on a single card at fp8 or Q4, so **`N_GPU=1` is the right default**. Multi-GPU only makes sense here for (a) bf16 with very long context that overflows 80–141 GB, or (b) pushing higher throughput under heavy concurrency. Examples:
- `L40S:2` = 2 × $1.95 = **$3.90/hr** for 96 GB — vs. a single **H100 (80 GB) at $3.95/hr** or **H200 (141 GB) at $4.54/hr**. The single H200 gives more VRAM, no TP overhead, and simpler config for nearly the same price. **Prefer the single bigger GPU.**
- Only go to `H100:8` / `H200:8` territory for models far larger than 35B (e.g. Llama-405B fp8, which is the guide's own `H100:8` example).

Reminder: `N_GPU` must divide the model's attention-head count for vLLM, and must equal `--tensor-parallel-size`.

---

## 5. Availability, regions, and fallbacks

**Fallback lists are supported** — verified. Pass a list; Modal "respects the ordering of this list and will try to allocate the most preferred GPU type before falling back to less preferred ones" (source: https://modal.com/docs/guide/gpu):

```python
@app.function(gpu=["H100", "A100-40GB:2"])
def run(): ...
```

- Entries can include counts (`"A100-40GB:2"`).
- `"any"` as the last entry means "any available GPU" — Modal notes this resolves to one of L4, A10, or T4 (source: https://modal.com/docs/examples/gpu_fallbacks).
- `single_use_containers=True` re-rolls the GPU selection on each invocation (useful for benchmarking availability).

Example pattern for your repo (fallback when a preferred type is scarce):

```python
@app.function(gpu=["H100", "A100-80GB", "L40S"])
```

**Caveat for tensor parallelism:** a fallback list mixing different counts (e.g. `["H100:2", "A100-80GB"]`) means the container may boot with a different GPU count than expected — your vLLM `--tensor-parallel-size` is fixed at launch, so only list fallbacks that share the same count, or derive TP from the actually-provisioned device count at runtime.

**Regions:** the GPU guide does not document per-GPU region pinning; Modal schedules GPUs across its available regions automatically. Region controls exist separately in Modal (region/cloud selection on the function) but are orthogonal to GPU type and not required for GPU selection. Don't assume a specific region is guaranteed for a given GPU — rely on fallback lists for resilience instead.

---

## 6. Cost-per-token intuition ($/token vs $/hour)

The number that matters for a deployed endpoint is **$/token**, not $/hour:

```
$ per 1M tokens = ($/hour) / (tokens/sec × 3600) × 1e6
```

A more expensive, faster GPU can be **cheaper per token** if its throughput gain outpaces its price premium. For a 35B-A3B model (only 3B params active → compute-light, memory-bandwidth-bound):

- **H100/H200** have far higher memory bandwidth than L40S, so tokens/sec is often 2–4× higher. If H100 ($3.95/hr) is ~2× the throughput of L40S ($1.95/hr) at ~2× the price, $/token is roughly a **wash** — but latency is much better, which matters for interactive coding.
- **Cheaper GPU (L40S/A10) + slower** wins on $/token for **batch / low-QPS / bursty experimental** workloads where per-second idle billing dominates and you don't care about latency.
- **Expensive GPU + faster** wins on $/token when you can **keep it saturated** (high concurrency) so the higher throughput is actually realized, and always wins on latency.

Decision guide:
- **Experiments / occasional calls / cost-first:** cheapest GPU that fits (L40S for fp8/Q4). Per-second billing means idle time is free, so a slow-but-cheap card is fine.
- **Interactive coding assistant (latency matters):** single **H100/H200** — the memory bandwidth directly reduces token latency, and for a 35B-A3B model one card suffices.
- **Always measure:** benchmark real tokens/sec on 1–2 candidate GPUs, then compute $/1M tokens with the formula above. Don't infer throughput from $/hour alone.

---

### Sources
- Pricing (all $/hr, $/sec): https://modal.com/pricing
- GPU guide (syntax, VRAM for L40S/H200/A100, counts, fallbacks, A100 upgrade, `H100!`/`B200+`): https://modal.com/docs/guide/gpu
- Deprecation of `modal.gpu` objects → strings: https://modal.com/docs/guide/modal-1-0-migration
- GPU fallbacks example (`"any"`, `single_use_containers`): https://modal.com/docs/examples/gpu_fallbacks
- vLLM example (`gpu=f"H200:{N_GPU}"` ↔ `--tensor-parallel-size N_GPU`): https://modal.com/docs/examples/vllm_inference
