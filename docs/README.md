# opencode-on-modal — Docs

Research docs for using this repo as a drag-and-drop way to run an LLM on Modal, wire it into opencode, benchmark it, and tear it down cheaply. Every doc is grounded in current Modal / opencode / engine docs (verified 2026-07-12) with cited source URLs.

## The lifecycle these docs support

```
pick GPU  →  deploy  →  warm  →  benchmark  →  use from opencode  →  tear down
  (02)       (01)      (01/04)     (03)            (04)                (04)
```

## Docs

1. **[01 — Deploying & Lifecycle on Modal](./01-deploy-lifecycle.md)**
   The `@app.server` primitive (1.5.1+) and why the repo's usage is current, `modal run` vs `serve` vs `deploy`, how the `.modal.run` URL is generated/retrieved, auth (`unauthenticated=True` = fully public), cold-start knobs, volume caching, CLI lifecycle. Includes a repo-accuracy audit.

2. **[02 — Choosing & Configuring the GPU](./02-gpu-selection.md)**
   Full Modal GPU catalog with current per-hour pricing, exact `gpu="TYPE:count"` syntax (and deprecated `modal.gpu.*` forms to avoid), VRAM sizing math for the 35B-A3B MoE (size to full 35B, not 3B active), tensor-parallel mapping, fallback GPU lists, and $/token vs $/hour intuition.

3. **[03 — Benchmarking a Model on Modal](./03-benchmarking.md)**
   Metrics (TTFT, ITL/TPOT, single-stream vs aggregate throughput), the concurrency/latency tradeoff, ready-to-run commands for `vllm bench serve` / GuideLLM / LLMPerf / SGLang against a remote endpoint, a coding-agent methodology with "good enough" targets, cold-start-vs-steady-state isolation, and a dependency-light `bench.py` sketch.

4. **[04 — Teardown, Cost Control & opencode Wiring](./04-teardown-cost-opencode.md)**
   Stop vs scale-to-zero vs delete, scale-to-zero economics, volume cleanup, an experiment cheat-sheet, spend monitoring — plus the full opencode custom-provider config, model selection, timeout/limit/temperature settings, and the common gotchas (model-id mismatch, `/v1` suffix, tool-calling requirement).

## Findings worth acting on (surfaced by the research)

- **The repo's `@app.server` API is current, not outdated** — it's the modern 1.5.1+ Server primitive. Ignore older tutorials that use `@app.cls()` + `@modal.web_server`.
- **`unauthenticated=True` makes the endpoint fully public.** Fine for short-lived experiments; treat the URL as a secret and `modal app stop` promptly, or add proxy tokens.
- **`SCALEDOWN_MINUTES=30` (1800s) may exceed a documented ceiling** (the cold-start guide still lists a 20-min max). Confirm in the dashboard that containers actually stay warm 30 min; drop to 20 if they scale down early.
- **Memory snapshots are the biggest unused cold-start win** for the vLLM path (`enable_memory_snapshot=True` + `@modal.enter(snap=...)`).
- **Volumes are near-free** (< 1 TiB is in the free tier) — keep cached weights between sessions to skip the ~21 GB re-download; only `modal volume delete` when abandoning a model.
- **Size VRAM to the full 35B params, not 3B active** — all experts live in memory simultaneously.
