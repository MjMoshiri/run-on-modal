# Benchmarking a Model on Modal

A practical guide for `opencode-on-modal`: how to measure whether an OpenAI-compatible LLM endpoint (vLLM or llama.cpp) is fast enough to keep, and how to separate steady-state serving speed from Modal cold-start cost.

> Scope: this document is about **token-output serving performance** — how fast tokens come out, under load. It does not cover quality/accuracy evals.

All endpoints here expose `/v1/chat/completions`, `/v1/models`, and streaming SSE, so every tool and script below talks plain OpenAI protocol.

---

## 1. The metrics that matter

Inference serving has two distinct regimes — the **prefill** (process the prompt) and **decode** (generate tokens one at a time) — and the metrics map onto them.

| Metric | Definition | Regime |
|---|---|---|
| **TTFT** (Time To First Token) | Wall-clock from sending the request to receiving the first streamed token/chunk. Dominated by queueing + prefill of the prompt. | Prefill |
| **ITL** (Inter-Token Latency) | Time between two consecutive output tokens. Reported as a distribution (mean/p99). | Decode |
| **TPOT** (Time Per Output Token) | The mean ITL for a request: `(e2e_latency − TTFT) / (output_tokens − 1)`. Effectively `1 / per-stream-decode-rate`. | Decode |
| **Decode throughput (single stream)** | `output_tokens / (e2e_latency − TTFT)` tok/s for **one** request. This is `1 / TPOT`. It is what a single opencode turn "feels" like. | Decode |
| **Aggregate (total) throughput** | `sum(output_tokens over all requests) / wall_clock` tok/s across **all** concurrent requests. This is the server's total useful work. | System |
| **Request throughput** | Completed `requests / sec`. | System |
| **E2E latency** | Full request duration, first byte to last. `TTFT + decode_time`. | Both |

Precise formulas are consistent with what the standard tools compute — vLLM reports `ttft, tpot, itl, e2el` percentiles ([vLLM benchmarks](https://docs.vllm.ai/en/stable/contributing/benchmarks.html)), and sglang prints Mean/Median/P99 TTFT, ITL, plus "Output token throughput (tok/s)" and "Total token throughput (tok/s)" (verified in `sglang/benchmark/serving.py`).

### How concurrency changes them, and the core tradeoff

Modern engines (vLLM, and llama.cpp with `--parallel`) use **continuous batching**: they run many requests through the GPU together, filling the compute the decode step would otherwise waste.

- As you raise concurrency from 1 → N:
  - **Aggregate throughput rises** (more tokens leave the box per second) until the GPU saturates, then plateaus.
  - **Per-request TTFT and ITL rise** — each request waits behind others in the batch and in the queue.
- Below the saturation point you get "free" throughput at little latency cost. Past it, latency climbs sharply while aggregate throughput barely moves (the knee of the curve). Beyond that the queue grows unbounded — an **over-saturation** condition.

**The tradeoff in one line:** single-stream latency (great for one interactive user) and batched aggregate throughput (great for cost-per-token across many users) are in tension. You tune concurrency to sit just below the knee: maximum throughput that still meets your per-request latency target.

A single-stream measurement (what `client.py` does today) tells you the *best case* latency a user will ever see. It says nothing about behavior under load — you need a concurrency sweep for that.

---

## 2. Standard open-source benchmarking tools

All four below drive a **remote** OpenAI-compatible URL, so they work against a deployed Modal endpoint. Replace `TARGET` / `--base-url` with your `https://…modal.run` URL and remember Modal endpoints put the OpenAI routes under `/v1`.

Note on the model name: vLLM serves under the real model id (see `/v1/models`); the llama.cpp server in this repo answers to whatever id it advertises (historically `gpt-3.5-turbo`). Always confirm with `curl $URL/v1/models`.

### 2a. vLLM built-in — `vllm bench serve`

The old `benchmarks/benchmark_serving.py` script is now wrapped by the first-class CLI `vllm bench serve` (installed with vLLM). Reports TTFT/TPOT/ITL/E2EL percentiles and throughput.

Install:
```bash
pip install vllm            # provides the `vllm bench serve` subcommand
```

Benchmark a remote endpoint (verified argument shape from vLLM stable docs):
```bash
vllm bench serve \
  --backend vllm \
  --base-url https://YOURAPP--serve.modal.run \
  --model qwen36-hauhaucs-aggressive \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 512 \
  --num-prompts 200 \
  --max-concurrency 10 \
  --percentile-metrics "ttft,tpot,itl,e2el" \
  --metric-percentiles "50,95,99" \
  --ignore-eos
```
Key flags: `--request-rate` (open-loop arrivals, `inf` = fire all at once) vs `--max-concurrency` (closed-loop cap on in-flight requests); `--dataset-name random|sharegpt`; `--ignore-eos` forces full `--random-output-len` so decode numbers are comparable.
Source: <https://docs.vllm.ai/en/stable/contributing/benchmarks.html>

### 2b. GuideLLM (vLLM project, formerly Neural Magic / Red Hat)

Purpose-built for serving benchmarks with an automatic **sweep** profile that walks concurrency for you and finds the throughput/latency knee. Emits console tables plus `benchmarks.json/csv/html`. Current PyPI release **0.7.1** uses a registry-style CLI (`guidellm run`; the older `guidellm benchmark` syntax is gone).

Install:
```bash
pip install guidellm[recommended]     # PyPI; Python 3.10–3.13
# or container: ghcr.io/vllm-project/guidellm:latest
```

Sweep a remote endpoint (auto-ramps concurrency), synthetic 256-in / 128-out:
```bash
guidellm run \
  --backend kind=openai_http,target=https://YOURAPP--serve.modal.run \
  --profile kind=sweep \
  --constraint kind=max_duration,seconds=30 \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128
```

Fixed concurrency of 16 with warmup/cooldown trimming (ideal for steady-state, see §4) and an over-saturation guard:
```bash
guidellm run \
  --backend kind=openai_http,target=https://YOURAPP--serve.modal.run \
  --profile kind=concurrent,streams=16,warmup=0.1,cooldown=0.1 \
  --constraint kind=over_saturation \
  --data kind=synthetic_text,prompt_tokens=256,output_tokens=128
```
Chat endpoint / real data variants: add `request_format=/v1/chat/completions` to the backend, or use `--data kind=huggingface,...`. Reports TTFT, ITL, throughput, latency percentiles, token counts, error rates.
Source: <https://github.com/vllm-project/guidellm>

### 2c. LLMPerf (Ray)

Simple closed-loop load tester. Measures inter-token latency and per-request + aggregate generation throughput. Installed from source.

Install:
```bash
git clone https://github.com/ray-project/llmperf.git && cd llmperf && pip install -e .
```

Benchmark a remote OpenAI-compatible endpoint:
```bash
export OPENAI_API_BASE="https://YOURAPP--serve.modal.run/v1"
export OPENAI_API_KEY="not-needed"
python token_benchmark_ray.py \
  --model "qwen36-hauhaucs-aggressive" \
  --llm-api openai \
  --mean-input-tokens 550 --stddev-input-tokens 150 \
  --mean-output-tokens 150 --stddev-output-tokens 50 \
  --num-concurrent-requests 10 \
  --max-num-completed-requests 200 \
  --timeout 600 \
  --results-dir result_outputs \
  --additional-sampling-params '{}'
```
Writes a summary file and a per-request detail file into `--results-dir`.
Source: <https://github.com/ray-project/llmperf>

### 2d. sglang serving benchmark

Ships with SGLang; talks to any OpenAI-compatible backend by choosing a backend adapter. Note: `python -m sglang.bench_serving` still works but is **deprecated** — the module moved to `sglang.benchmark.serving` (verified in the current source; the old path now prints a `FutureWarning`).

Install:
```bash
pip install "sglang[all]"     # or just the bench deps
```

Benchmark a remote chat endpoint. Use backend `vllm-chat` (or `sglang-oai-chat`) to hit `/v1/chat/completions`; `vllm`/`sglang-oai` hit `/v1/completions`:
```bash
python -m sglang.benchmark.serving \
  --backend vllm-chat \
  --base-url https://YOURAPP--serve.modal.run \
  --model qwen36-hauhaucs-aggressive \
  --dataset-name random \
  --random-input-len 1024 --random-output-len 512 \
  --num-prompts 200 \
  --max-concurrency 10 \
  --request-rate inf
```
Prints Request throughput (req/s), Output token throughput (tok/s), Total token throughput (tok/s), and Mean/Median/P99 for TTFT and ITL. Backend adapter names verified in `ASYNC_REQUEST_FUNCS`; args (`--backend`, `--base-url`, `--host/--port`, `--dataset-name`, `--num-prompts`, `--random-input-len`, `--random-output-len`, `--request-rate`, `--max-concurrency`) verified in `python/sglang/benchmark/serving.py`.
Source: <https://github.com/sgl-project/sglang> (`docs/references/benchmark_and_profiling.md`)

### Which to use here

- **Fast keep/kill decision, one command:** `guidellm run … --profile kind=sweep` — it finds the knee automatically and gives an HTML report.
- **If vLLM is your engine anyway:** `vllm bench serve` is already installed and battle-tested.
- **Minimal deps / your own CI:** the homegrown `bench.py` in §5.

---

## 3. Recommended lightweight methodology for a coding agent (opencode)

opencode traffic is a coding agent: medium-to-large prompts (system prompt + file context + tool schemas), streamed responses, usually **one or a few** concurrent turns per developer. Optimize for interactive latency first, throughput second.

**Realistic prompt shapes** — don't benchmark with 20-token toy prompts:
- Input: **1k–4k tokens** typical, bursts to 8k+ when files are attached. Test at least two sizes, e.g. `input=1024` and `input=4096`.
- Output: **256–1024 tokens** (an edit, a function, a short explanation). With Qwen3.6 thinking mode enabled, reasoning tokens inflate output substantially — benchmark both `enable_thinking=true` and `false`, because thinking directly lengthens perceived latency.

**Always measure warm, never cold** (see §4): fire a few discard requests first, or trim warmup/cooldown windows, so weight-download and model-load time don't pollute the numbers.

**Sweep concurrency 1 → N:** run at concurrency `1, 2, 4, 8, 16`. At each level record p50/p95 TTFT, p50/p95 per-stream decode tok/s, and aggregate tok/s. Plot aggregate throughput vs concurrency; the point just before it flattens (the knee) is your recommended `--max-concurrency` / batch setting. Concurrency 1 is your best-case interactive latency.

**"Good enough for a coding agent" targets** (interactive feel; adjust to taste):
- **TTFT: p95 under ~1 s** on a realistic prompt. Above ~2–3 s the agent feels sluggish between tool calls.
- **Single-stream decode: ≥ ~30 tok/s** is comfortable to read/stream; **≥ 50 tok/s** feels snappy; below ~20 tok/s is noticeably slow for long generations.
- **Aggregate throughput** only matters if you'll serve multiple developers/turns at once — track it to size the GPU, not to judge single-user feel.
- **Error rate / over-saturation:** must be ~0 at your chosen concurrency. If TTFT keeps climbing with wall-clock at fixed load, you're past saturation — lower concurrency or scale up.

Decision rule: if warm p95 TTFT and single-stream tok/s clear the targets at concurrency 1, and aggregate throughput at your expected concurrency is acceptable, **keep the model/engine/GPU combo**. Otherwise try a smaller quant, a bigger GPU, or vLLM instead of llama.cpp.

---

## 4. Cold start vs steady-state, and why it matters for Modal cost

A Modal function scales to zero. The **first** request after idle triggers a **cold start**: Modal spins up a new container, and your app code downloads weights and loads the model into GPU memory before it can answer. This is separate from — and often 10–100× larger than — steady-state per-token latency.

Modal's own guidance (<https://modal.com/docs/guide/cold-start>):
- Containers themselves boot in about a second, but startup stretches when global-scope/lifecycle code loads a model.
- For multi-GB models, **pre-downloading weights** (baked into the image or a Volume, loaded concurrently) can cut boot "from minutes to seconds."
- **Memory snapshots** capture post-warmup memory and replay it to shrink subsequent cold starts.
- `min_containers` keeps a warm floor (no scale-to-zero); `scaledown_window` (default 60 s, tunable 2–1200 s) controls how long an idle container lingers before shutdown.

**Why it matters for cost:** on Modal you pay for GPU time. Two levers pull against each other:
- **Scale to zero** (no `min_containers`) → you pay nothing when idle, but every first request eats the cold-start penalty (weight download + model load), which for a coding agent is a painful multi-second-to-minute stall.
- **Keep warm** (`min_containers≥1` and/or a long `scaledown_window`) → instant responses, but you pay for the GPU while it sits idle.

The benchmark's job is to **quantify both numbers separately** so you can choose:
1. **Cold-start time:** deploy fresh (or after idle > `scaledown_window`), send one request, and time from send to first token. That's your cold TTFT. Break it down with Modal logs (image pull → weight download → model load → first token).
2. **Steady-state:** send several warmup requests, discard them, then run the §2/§3 benchmark. Those are the numbers to compare across models.

Never average the two together — a single mixed number hides whether you have a slow model or just a cold container. Report them as two separate figures (e.g. "cold start 42 s; warm p95 TTFT 0.6 s; 55 tok/s").

---

## 5. Homegrown `bench.py` sketch

Concise, dependency-light (`aiohttp`), fires N concurrent streaming requests at `/v1/chat/completions`, measures per-request TTFT and decode rate, and reports p50/p95 plus aggregate throughput. Warm-up requests are excluded so numbers reflect steady state (§4). It parses SSE and uses server-reported `usage.completion_tokens` when available (via `stream_options.include_usage`), falling back to a chunk count.

```python
"""bench.py — concurrent load test for an OpenAI-compatible /v1/chat/completions endpoint.

  python bench.py --url https://YOURAPP--serve.modal.run \
      --model qwen36-hauhaucs-aggressive --concurrency 8 --requests 64 \
      --input-tokens 1024 --max-tokens 512
"""
from __future__ import annotations
import argparse, asyncio, json, statistics, time
import aiohttp

def pct(xs, p):
    if not xs: return float("nan")
    xs = sorted(xs); k = (len(xs) - 1) * p / 100
    lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

async def one_request(session, url, model, prompt, max_tokens):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.perf_counter()
    ttft = None; chunks = 0; usage_out = None
    async with session.post(f"{url.rstrip('/')}/v1/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:"):].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage_out = obj["usage"]["completion_tokens"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta", {})
                text = delta.get("content") or delta.get("reasoning_content") or ""
                if text:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
    e2e = time.perf_counter() - t0
    out_tokens = usage_out if usage_out else chunks
    decode = out_tokens / max(1e-6, e2e - (ttft or 0)) if out_tokens > 1 else 0.0
    return {"ttft": ttft or e2e, "e2e": e2e, "out_tokens": out_tokens, "decode": decode}

async def worker(name, queue, session, url, model, prompt, max_tokens, results):
    while True:
        try:
            _ = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        try:
            results.append(await one_request(session, url, model, prompt, max_tokens))
        except Exception as e:  # count failures, keep going
            results.append({"error": str(e)})
        finally:
            queue.task_done()

async def run(args):
    prompt = "def fib(n):\n" + ("# context line\n" * max(1, args.input_tokens // 4))
    conn = aiohttp.TCPConnector(limit=args.concurrency)
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        # --- warmup (discarded): pays cold start + fills the batch ---
        await asyncio.gather(*[
            one_request(session, args.url, args.model, prompt, 16)
            for _ in range(args.warmup)
        ], return_exceptions=True)

        # --- measured run ---
        queue = asyncio.Queue()
        for _ in range(args.requests):
            queue.put_nowait(1)
        results: list[dict] = []
        wall0 = time.perf_counter()
        await asyncio.gather(*[
            worker(i, queue, session, args.url, args.model, prompt, args.max_tokens, results)
            for i in range(args.concurrency)
        ])
        wall = time.perf_counter() - wall0

    ok = [r for r in results if "error" not in r]
    errs = len(results) - len(ok)
    ttfts = [r["ttft"] for r in ok]
    decodes = [r["decode"] for r in ok if r["decode"] > 0]
    total_out = sum(r["out_tokens"] for r in ok)

    print(f"\nconcurrency={args.concurrency} requests={args.requests} errors={errs}")
    print(f"wall={wall:.2f}s  req/s={len(ok)/wall:.2f}")
    print(f"TTFT  p50={pct(ttfts,50):.3f}s  p95={pct(ttfts,95):.3f}s")
    print(f"decode/stream (tok/s)  p50={pct(decodes,50):.1f}  p95={pct(decodes,95):.1f}")
    print(f"aggregate throughput = {total_out/wall:.1f} tok/s  (out_tokens={total_out})")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--model", default="qwen36-hauhaucs-aggressive")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--requests", type=int, default=64)
    p.add_argument("--input-tokens", type=int, default=1024)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--timeout", type=int, default=600)
    asyncio.run(run(p.parse_args()))
```

Notes / correctness caveats:
- **Warm vs cold:** the `--warmup` requests absorb the cold start and prime continuous batching, so the reported numbers are steady-state. To *measure* cold start instead, run once against a freshly deployed endpoint with `--warmup 0 --requests 1 --concurrency 1`.
- **Token accounting:** it prefers the server's `usage.completion_tokens` (exact) and only falls back to counting SSE chunks (approximate — a chunk is not always one token) when usage isn't returned. For apples-to-apples decode numbers across engines, prefer usage or set a fixed output length.
- **Closed-loop:** this is a closed-loop test (N workers, each starts a new request when its previous one finishes), which matches how a coding agent actually behaves. For open-loop arrival-rate testing (fixed req/s regardless of latency), reach for `vllm bench serve --request-rate` or `guidellm --profile kind=constant,rate=…`.
- **`input-tokens` is a rough filler**, not a tokenizer-exact count; for precise input sizing use a real tokenizer or one of the §2 tools' synthetic-data generators.

---

## Sources

- vLLM serving benchmarks (`vllm bench serve`, ttft/tpot/itl/e2el): <https://docs.vllm.ai/en/stable/contributing/benchmarks.html>
- GuideLLM 0.7.1 (`guidellm run`, sweep/concurrent profiles, warmup/cooldown, over_saturation): <https://github.com/vllm-project/guidellm>
- LLMPerf (`token_benchmark_ray.py`): <https://github.com/ray-project/llmperf>
- SGLang serving benchmark (`sglang.benchmark.serving`, backends, metrics): <https://github.com/sgl-project/sglang>
- Modal cold starts (min_containers, scaledown_window, memory snapshots, pre-download): <https://modal.com/docs/guide/cold-start>
