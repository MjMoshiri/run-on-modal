# Teardown, Cost Control & opencode Wiring

*Repo: `opencode-on-modal` — Modal app `qwen36-hauhaucs-aggressive`, provider `modal-qwen`.*
*Verified July 2026 against Modal docs (client 1.5.x, the "Modal 1.0+" autoscaler API) and opencode.ai/docs. Version-sensitive claims are flagged.*

---

## PART A — Teardown & Cost Control on Modal

### 1. Stopping billing: stop vs. scale-to-zero vs. delete

There are **two independent axes** here — the *app* (running containers) and the *volumes* (stored bytes). Stopping the app never touches your cached weights.

**a) Scale-to-zero (leave the app deployed, `min_containers=0`).**
This is the repo's default (`MIN_CONTAINERS=0`). The app stays *deployed* and the web URL stays *live*. When no request has arrived for `scaledown_window` seconds, Modal tears the GPU container down and you stop paying for compute. The next request cold-starts a new container. You keep paying **nothing for compute while idle** — only volume storage (see §3). This is the normal "I'm done for now but might come back in 10 minutes" state.

**b) Stop the app (`modal app stop`).** Fully tears down the app and terminates all running containers immediately, halting compute billing now instead of after the idle window.

```bash
modal app stop qwen36-hauhaucs-aggressive
```

> Per Modal docs: *"Stopping an app is a destructive action, and apps cannot be restarted; a new app must be deployed from the same source files. Objects associated with stopped deployments will eventually be garbage collected."* — https://modal.com/docs/guide/managing-deployments

So "stop" is not "pause" — you re-deploy (`modal deploy serve.py`) to bring it back. Because Modal derives the web URL deterministically from `workspace--app-serverclass.modal.run`, **re-deploying with the same app name and class regenerates the same URL** — your `opencode.jsonc` `baseURL` keeps working after a redeploy. (This is exactly what `setup_opencode.sh` relies on when it constructs the URL.)

**c) "Deleting."** There is no separate "delete app" for a deployed app — `modal app stop` is the teardown, and stopped apps are garbage-collected automatically. What you *do* explicitly delete is **volumes** (§3), which is how you reclaim the cached model weights.

**What happens to the deployed URL after stopping:** the web endpoint stops responding (connections fail / 404) once containers are torn down. With scale-to-zero the URL is dormant but valid and wakes on the next request; with `app stop` the URL is dead until you redeploy.

- Source: https://modal.com/docs/guide/managing-deployments
- Source: https://modal.com/docs/cli/latest/app
- Endpoint-level variant (`modal endpoint stop`): https://modal.com/docs/cli/latest/endpoint

---

### 2. Scale-to-zero economics

Your `@app.server(...)` uses:

```python
scaledown_window=SCALEDOWN,          # SCALEDOWN_MINUTES=30 → 1800s by default
min_containers=MIN_CONTAINERS,       # default 0
```

**How you're billed (`min_containers=0`):** Modal bills GPU compute **by the second, only while a container is alive** — i.e. while a request is actively being served *plus* the trailing `scaledown_window` idle period before the container shuts down. Modal's tagline: *"never pay for idle resources — just actual compute time"* (https://modal.com/pricing). The catch, straight from the docs: *"Increasing this window reduces cold start probability but incurs costs for idle resources"* (https://modal.com/docs/guide/cold-start). So with a 30-minute window, after your last opencode request you keep paying L40S rates for up to 30 more minutes of idle GPU.

**Cost math for L40S** (per Modal pricing, `$0.000542/sec`):

| Rate | Value |
|------|-------|
| Per second | $0.000542 |
| Per minute | ~$0.0325 |
| Per hour | **~$1.95/hr** |
| A 30-min idle tail after your last request | ~$0.98 |
| A 10-min idle tail | ~$0.33 |

So the `scaledown_window` is a direct dial on your idle waste. For interactive opencode sessions a longer window avoids cold-starts mid-session; when you walk away, `modal app stop` beats waiting out the window.

**`min_containers >= 1` (always-on).** Setting `MIN_CONTAINERS=1` keeps one GPU container **permanently warm** — `min_containers` is *"the minimum number of containers kept warm, even when the Function is inactive"* (https://modal.com/docs/guide/scale). That means you pay the full GPU rate **24/7 regardless of traffic**: L40S ≈ **$1.95/hr ≈ $47/day ≈ $1,400/mo**. Only use it for a bounded benchmarking or demo window, never "just in case." (`min_containers` is the renamed `keep_warm`; `scaledown_window` is the renamed `container_idle_timeout` — https://modal.com/docs/guide/modal-1-0-migration.)

> **⚠️ Version caveat to verify on your client:** Modal's cold-start guide currently documents `scaledown_window` as ranging *"from 2 seconds to 20 minutes"* (default 60s) — https://modal.com/docs/guide/cold-start. Your repo default is **30 minutes (1800s)**, which exceeds that documented ceiling. Newer Modal builds have raised this cap, but confirm it isn't being silently clamped: after deploy, check the container's actual idle-shutdown time in the dashboard, or set `SCALEDOWN_MINUTES=20` to stay within the documented range if you see early scaledowns.

- Source: https://modal.com/docs/guide/cold-start
- Source: https://modal.com/docs/guide/scale
- Source: https://modal.com/pricing

---

### 3. Managing Volumes (reclaiming cached weights)

Your weights live in three named volumes: `huggingface-cache`, `qwen36-gguf-cache` (the ~21 GB Q4_K_M GGUF), and `vllm-cache`. These are **decoupled from the app** — stopping or deleting the app leaves them intact (and still billed).

**Inspect:**
```bash
modal volume list                          # all volumes in the environment (sizes)
modal volume ls qwen36-gguf-cache          # list files inside a volume
modal volume ls qwen36-gguf-cache /models  # drill into a path
```

**Delete files vs. delete the whole volume — two different commands:**
```bash
# remove specific files/dirs inside a volume (recursive with -r)
modal volume rm qwen36-gguf-cache /models/<file>.gguf
modal volume rm -r qwen36-gguf-cache /some/dir

# destroy the entire named volume and ALL its data
modal volume delete qwen36-gguf-cache
```

> `modal volume delete` — *"Delete a named Volume and all of its data."* Options: `-y/--yes`, `--allow-missing`. (https://modal.com/docs/cli/latest/volume)

**Cost of stored data — does idle storage cost anything?** Yes, but it's cheap and there's a free tier. Volume storage is **$0.09 / GiB / month, with 1 TiB/month free** (https://modal.com/pricing). Storage is billed **whether or not the app is running** — it's separate from compute. Your three volumes together are well under the 1 TiB free allowance (the GGUF is ~21 GB; the HF cache and vLLM cache add tens of GB at most), so in practice the cached weights cost **~$0/month** at this scale. The value of keeping them is avoiding the multi-minute re-download on the next cold start.

**Rule of thumb:** keep the volumes between experiments (near-free, saves re-download); only `modal volume delete` them if you're switching models permanently or clearing space to stay under the free tier.

- Source: https://modal.com/docs/guide/volumes
- Source: https://modal.com/docs/cli/latest/volume
- Source: https://modal.com/pricing

---

### 4. Experiment lifecycle cheat-sheet (exact commands)

```bash
# 0. (once) pin the client this repo needs
uv tool install modal==1.5.2 --force && modal --version

# 1. DEPLOY (cheap-first default: L40S + llama.cpp + Q4_K_M GGUF)
modal deploy serve.py
#   → https://<workspace>--qwen36-hauhaucs-aggressive-server.modal.run

# 2. WARM (first hit downloads ~21GB GGUF into qwen36-gguf-cache, once)
export MODAL_LLM_URL="https://<workspace>--qwen36-hauhaucs-aggressive-server.modal.run"
curl -sS "$MODAL_LLM_URL/v1/models"          # confirm the served model id (gotcha §9)

# 3. BENCHMARK (ephemeral run: healthcheck + streamed tok/s)
modal run serve.py --prompt "Explain MoE in 5 bullets." --max-tokens 300
python client.py --mode thinking_code "Write a FastAPI health endpoint"

# 4. USE from opencode (see Part B)
opencode --model modal-qwen/qwen36-hauhaucs-aggressive

# 5. STOP billing when done coding  ← do this every time you finish
modal app stop qwen36-hauhaucs-aggressive

# 6. (optional) reclaim disk / stop storage billing — only if abandoning the model
modal volume delete qwen36-gguf-cache
modal volume delete huggingface-cache
modal volume delete vllm-cache
```

Notes:
- Skip step 6 between sessions — the volumes are near-free and keeping them avoids the 21 GB re-download on the next deploy.
- Redeploying (step 1) after an `app stop` yields the **same URL**, so `opencode.jsonc` needs no changes.

---

### 5. Monitoring spend (so nothing bills silently)

```bash
modal app list          # apps that are running / deployed / recently stopped
modal app list --json   # machine-readable, for scripts
modal volume list       # what storage you're keeping around
```

`modal app list` is your safety check — after `modal app stop`, confirm `qwen36-hauhaucs-aggressive` no longer shows as running. Anything in a *running/deployed* state with `min_containers>=1` is billing continuously.

For dollar figures and per-container timelines, use the **Modal dashboard** (https://modal.com — Apps view shows live containers and per-app compute; the workspace usage/billing page shows GPU-seconds and storage spend). The dashboard is the authoritative place to confirm the idle scaledown actually fired and to catch a forgotten always-on replica.

- Source: https://modal.com/docs/cli/latest/app
- Source: https://modal.com/docs/guide/managing-deployments

---

## PART B — Wiring the endpoint into opencode

*Verified against https://opencode.ai/docs (providers, config, models, agents, tui, cli).*

### 6. How opencode custom providers work

opencode uses the Vercel AI SDK under the hood. Any OpenAI-compatible server is registered by pointing the **`@ai-sdk/openai-compatible`** npm adapter at it inside the `provider` block of `opencode.jsonc`. The verified shape (from https://opencode.ai/docs/providers):

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "model": "modal-qwen/qwen36-hauhaucs-aggressive",   // provider_id/model_id
  "provider": {
    "modal-qwen": {                                    // your chosen provider id
      "npm": "@ai-sdk/openai-compatible",              // the adapter package
      "name": "Modal Qwen3.6 HauhauCS",                // display name in TUI
      "options": {
        "baseURL": "https://<workspace>--qwen36-hauhaucs-aggressive-server.modal.run/v1",
        "apiKey": "not-needed",                        // any non-empty string; server is unauthenticated
        "timeout": 600000                              // ms — see §8
      },
      "models": {
        "qwen36-hauhaucs-aggressive": {                // MUST match /v1/models id — see §9
          "name": "Qwen3.6-35B-A3B HauhauCS Aggressive",
          "limit": { "context": 16384, "output": 8192 }
        }
      }
    }
  }
}
```

Verified facts:
- `npm`, `name`, `options.baseURL`, and a `models` map are the required pieces of a custom provider. `options.apiKey` supports env interpolation like `"{env:MY_KEY}"`, and `options.headers` is available for custom auth. (https://opencode.ai/docs/providers)
- `models.<id>.limit.context` = max input tokens, `limit.output` = max generated tokens; these tell opencode the model's capabilities. (https://opencode.ai/docs/providers)
- opencode also has a `/connect` TUI flow ("select Other, enter an ID and API key") that scaffolds the provider, but you still complete the `baseURL`/`models` in `opencode.jsonc`. (https://opencode.ai/docs/providers)

This matches your `opencode.provider.snippet.jsonc` and what `setup_opencode.sh` writes — the config schema is current.

---

### 7. Selecting the model

opencode resolves the active model in this priority order (https://opencode.ai/docs/models):

1. **`--model` / `-m` CLI flag** — format `provider_id/model_id`.
2. The **`model`** field in `opencode.jsonc` (same `provider/model` format).
3. The last-used model.
4. An internal priority fallback.

For this repo:

```bash
# explicit, wins over everything
opencode --model modal-qwen/qwen36-hauhaucs-aggressive

# or set once in config (already done by setup_opencode.sh):
#   "model": "modal-qwen/qwen36-hauhaucs-aggressive"
opencode
```

Inside the TUI, run **`/models`** to list every registered model and switch interactively (https://opencode.ai/docs/tui). Your provider's models appear grouped under the `name` "Modal Qwen3.6 HauhauCS".

---

### 8. Settings that matter for a self-hosted, slow-ish model

**Request timeout (critical for cold starts + slow decode).** opencode exposes per-provider `options.timeout` (and `chunkTimeout`) in **milliseconds** (https://opencode.ai/docs/config):

```jsonc
"options": {
  "baseURL": ".../v1",
  "apiKey": "not-needed",
  "timeout": 600000,      // 10 min — covers Modal cold start + 21GB download + startup_timeout
  "chunkTimeout": 60000   // max gap between streamed chunks; raise for slow tok/s
}
```

Your repo already sets `timeout: 600000`, which is the right call: a cold container can spend minutes on `startup_timeout=25*MINUTES` + first-token latency. Without a generous timeout, opencode aborts the very first request after a stop/redeploy.

**Context / output limits.** Set `models.<id>.limit` to match the server's actual `MAX_MODEL_LEN` so opencode trims context correctly:
- llama.cpp default (L40S): `n_ctx=16384` → `"limit": { "context": 16384, "output": 8192 }` (matches your config).
- If you switch to vLLM on a big GPU (`MAX_MODEL_LEN` up to 32768/65536), raise `context`/`output` to match, or opencode may send more than the server accepts.

**Temperature per agent (build/plan).** opencode lets you set `temperature` (and `model`) per agent (https://opencode.ai/docs/agents). Your `setup_opencode.sh` sets both `build` and `plan` to `0.6`, which aligns with Qwen3.6's official *thinking-code* preset:

```jsonc
"agent": {
  "build": { "temperature": 0.6 },
  "plan":  { "temperature": 0.6 }
}
```

`build` is the primary coding agent; `plan` is read-only planning. `0.6` (Qwen's coding recommendation) is a good default; drop `plan` lower (e.g. `0.1`) if you want more deterministic plans. Note opencode also has a top-level `small_model` used for lightweight tasks (title generation) that falls back to your main model if unset — you can leave it unset here so it reuses the Modal endpoint.

- Source: https://opencode.ai/docs/config
- Source: https://opencode.ai/docs/agents
- Source: https://opencode.ai/docs/models

---

### 9. Common gotchas (specific to this repo)

**a) Model-id mismatch — the #1 failure.** The id in your `opencode.jsonc` `models` map **must exactly match** what the server returns from `GET /v1/models`. This repo has a known divergence:

- **llama.cpp path** (`llama-cpp-python` server): historically exposes the model id as **`gpt-3.5-turbo`** regardless of the real model. Your `serve.py` passes `--model_alias qwen36-hauhaucs-aggressive` to override this, but *verify* it took:
  ```bash
  curl "$MODAL_LLM_URL/v1/models"
  ```
  If it still shows `gpt-3.5-turbo`, either fix the alias or register **both** ids in `opencode.jsonc` (your snippet already lists `gpt-3.5-turbo`, `qwen36-hauhaucs-aggressive`, and `llm` for exactly this reason) and select the one that actually appears. `client.py` defaults to `gpt-3.5-turbo` for the llama.cpp deploy — that's the tell.
- **vLLM path**: `--served-model-name qwen36-hauhaucs-aggressive qwen36-35b-a3b-fp8 llm` registers multiple aliases; any of them works as the opencode `model_id`.

**b) `baseURL` must end in `/v1`.** The `@ai-sdk/openai-compatible` adapter appends `/chat/completions` etc. to `baseURL`. Point it at `https://<workspace>--qwen36-hauhaucs-aggressive-server.modal.run/v1`, **not** the bare `.modal.run` root. `setup_opencode.sh` enforces this (`BASE_URL="${URL%/}/v1"`); the snippet comment "MUST end with /v1" is correct. A missing `/v1` yields 404s on every completion.

**c) Tool-calling is mandatory for opencode-as-coding-agent.** opencode drives editing/bash through **function/tool calls** (`read`, `write`, `bash`, etc. — https://opencode.ai/docs/config, https://opencode.ai/docs/custom-tools). A server that only does plain chat completions will "talk" but never edit files. This repo handles it on both engines:
- llama.cpp: `--chat_format chatml-function-calling` (already in `serve.py`).
- vLLM: `--enable-auto-tool-choice --tool-call-parser hermes` (already in `serve.py`).

If tools silently don't fire, that flag is the first thing to check — and confirm the GGUF/quant actually supports reliable tool-calling (aggressive low-bit quants can degrade it). Test with a trivial "create a file X" prompt in the TUI.

**d) Cold-start timeouts.** Tie-in with §8: the first opencode request after `modal app stop` + redeploy (or after the idle scaledown) cold-starts the container. Keep `options.timeout` at ~600000 ms so opencode waits it out instead of erroring. If you're actively iterating, either keep the app warm with the `scaledown_window` or accept the first-request delay.

**e) `apiKey` can't be empty.** The server is `unauthenticated=True`, but the AI SDK still wants a non-empty string. Use `"not-needed"` (as the repo does) — an empty string can trip client-side validation.

- Sources: https://opencode.ai/docs/providers, https://opencode.ai/docs/config, https://opencode.ai/docs/custom-tools

---

### Quick reference

| Task | Command |
|------|---------|
| Deploy / redeploy (same URL) | `modal deploy serve.py` |
| Confirm served model id | `curl "$MODAL_LLM_URL/v1/models"` |
| Stop compute billing | `modal app stop qwen36-hauhaucs-aggressive` |
| See what's still running | `modal app list` |
| List / inspect volumes | `modal volume list` · `modal volume ls qwen36-gguf-cache` |
| Reclaim cached weights | `modal volume delete qwen36-gguf-cache` |
| Launch opencode on this model | `opencode --model modal-qwen/qwen36-hauhaucs-aggressive` |
| Switch model in TUI | `/models` |

**Cost reflexes:** `min_containers=0` (never leave `>=1` running unattended) · short-ish `scaledown_window` or `app stop` when done · keep volumes (near-free under 1 TiB) unless abandoning the model.

---

*Sources:* Modal — [managing-deployments](https://modal.com/docs/guide/managing-deployments), [cold-start](https://modal.com/docs/guide/cold-start), [scale](https://modal.com/docs/guide/scale), [1.0 migration](https://modal.com/docs/guide/modal-1-0-migration), [volumes](https://modal.com/docs/guide/volumes), [CLI: app](https://modal.com/docs/cli/latest/app) / [volume](https://modal.com/docs/cli/latest/volume) / [endpoint](https://modal.com/docs/cli/latest/endpoint), [pricing](https://modal.com/pricing). opencode — [providers](https://opencode.ai/docs/providers), [config](https://opencode.ai/docs/config), [models](https://opencode.ai/docs/models), [agents](https://opencode.ai/docs/agents), [tui](https://opencode.ai/docs/tui), [cli](https://opencode.ai/docs/cli), [custom-tools](https://opencode.ai/docs/custom-tools).
