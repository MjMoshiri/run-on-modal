# Deploying & Lifecycle on Modal

Practical reference for `opencode-on-modal` (`serve.py`), grounded in the current Modal docs. Verified against **Modal client 1.5.x** (the `@app.server` primitive was introduced in **1.5.1**, released 2026-06-23; this repo targets 1.5.2+).

> **Headline finding:** `@app.server` is a **real, current, first-class Modal primitive** — not a typo for `@modal.web_server`. It was added in 1.5.1 specifically for serving HTTP apps with low latency. The repo's `serve.py` is using the *modern* API correctly. Older Modal tutorials you may find online (which wrap a class in `@app.cls()` + a `@modal.web_server()`-decorated method) describe the **previous** pattern; `@app.server` supersedes it for this use case.

---

## 1. The `@app.server` API (Modal 1.5.1+) and how it differs from the older patterns

### What it is

From the changelog: *"We're introducing a new `@app.server()` decorator (and `modal.Server` object), representing a serverless compute primitive that shares many features with Modal Functions while being optimized for serving HTTP-based applications with ultra-low latency."* ([changelog](https://modal.com/docs/reference/changelog))

A Server is defined as a **class** with lifecycle methods. The startup logic must launch a process that binds to `0.0.0.0` on a port (default **8000**). Unlike Modal Classes, Server definitions do **not** support `@modal.method()` or the web-function decorators (`@modal.fastapi_endpoint`, `@modal.asgi_app`, etc.) — request handling is entirely delegated to the listening process. ([Servers guide](https://modal.com/docs/guide/servers))

This is exactly the repo's shape: a class launching `llama_cpp.server` / `vllm serve` on port 8000 via `subprocess.Popen` in `@modal.enter()`, torn down in `@modal.exit()`.

### Verified signature

From the API reference for `App.server` ([modal.App reference](https://modal.com/docs/reference/modal.App)):

```python
server(self, *, image=None, env=None, secrets=None, gpu=None, serialized=False,
    volumes={}, cpu=None, memory=None, ephemeral_disk=None,
    target_concurrency=None, min_containers=None, max_containers=None,
    buffer_containers=None, scaleup_window=None, scaledown_window=None,
    startup_timeout=30, port=8000, unauthenticated=False, h2_enabled=False,
    exit_grace_period=0, routing_region="us-east", compute_region=None,
    cloud=None, nonpreemptible=False, proxy=None, i6pn=None,
    enable_memory_snapshot=False, include_source=None,
    experimental_options=None)
```

Every parameter the repo passes — `image`, `gpu`, `volumes`, `scaledown_window`, `startup_timeout`, `port`, `target_concurrency`, `min_containers`, `unauthenticated` — is a valid `@app.server` argument. **The repo's decorator is correct and current.**

### How it differs from the older web patterns

| Pattern | Decorator(s) | Concurrency knob | Auth default | Status |
|---|---|---|---|---|
| **Server (this repo)** | `@app.server(...)` on a **class** | `target_concurrency=` on the decorator | **authenticated** (`unauthenticated=False`) | Current, 1.5.1+; optimized for low-latency HTTP serving ([Servers](https://modal.com/docs/guide/servers)) |
| Non-ASGI web server on a Function | `@app.function()` + `@modal.concurrent(max_inputs=...)` + `@modal.web_server(port)` on a **function/method** | `@modal.concurrent(max_inputs, target_inputs)` | **public** | Still supported; the class-form (`@app.cls()` + method-level `@modal.web_server`) was the pre-1.5.1 way to do what `@app.server` now does ([Web Functions](https://modal.com/docs/guide/webhooks)) |
| ASGI/WSGI app | `@modal.asgi_app()` / `@modal.wsgi_app()` | `@modal.concurrent` | public | For returning a FastAPI/Flask/Starlette app object ([Web Functions](https://modal.com/docs/guide/webhooks)) |
| Single Python function as HTTP handler | `@modal.fastapi_endpoint()` (renamed from `@modal.web_endpoint` in v0.73.82) | `@modal.concurrent` | public | For simple JSON endpoints, not full servers ([Web Functions](https://modal.com/docs/guide/webhooks)) |

Key conceptual difference: a `@modal.concurrent` **Function** processes one input at a time unless told otherwise; a **Server** process is *expected* to handle concurrent requests itself, so `target_concurrency` is a native decorator argument and Modal scales the container pool toward that per-container concurrent load. ([Servers](https://modal.com/docs/guide/servers), [concurrent inputs](https://modal.com/docs/guide/concurrent-inputs))

> **Repo note:** `target_concurrency=16 if llamacpp else 32` is used correctly here. Do **not** "fix" this to `@modal.concurrent(max_inputs=...)` — that decorator is for Functions, not `@app.server` classes.

---

## 2. `modal run` vs `modal serve` vs `modal deploy`

All three are documented under [developing & debugging](https://modal.com/docs/guide/developing-debugging) and [developing with LLMs](https://modal.com/docs/guide/developing-with-llms).

- **`modal run serve.py`** — runs the app **ephemerally** and executes the `@app.local_entrypoint()` (`main()` in this repo). The app and its containers exist only for the duration of the run, then are torn down. This is the repo's built-in smoke test: it spins the Server up, waits for `/health` or `/v1/models`, streams one completion with the Qwen sampling preset, prints throughput, and exits. Use it to validate a config (`ENGINE=vllm modal run serve.py`) without leaving anything running.

- **`modal serve serve.py`** — serves the Server **ephemerally with hot reload**. Modal watches your local files and live-updates the running app on every edit (works for web functions/servers, cron, and job queues) without a manual restart. Use this while iterating on `serve.py` locally: you get a live `.modal.run` URL, and edits redeploy automatically. The app stops when you Ctrl-C. ([hot reloading](https://modal.com/docs/guide/developing-debugging))

- **`modal deploy serve.py`** — creates a **persistent** deployment. The app keeps running (subject to autoscaling / `scaledown_window`) and the URL stays live across terminal sessions until you `modal app stop` it. This is what the repo's docstring and `setup_opencode.sh` flow use, since OpenCode needs a stable endpoint to point at.

**Recommended workflow for this repo:** `modal run serve.py` to test → `modal serve serve.py` to iterate → `modal deploy serve.py` for the real OpenCode endpoint → `modal app stop` when done coding.

---

## 3. Web URL generation and retrieval

**Pattern.** Modal assigns each Server a public URL of the form `https://<source>--<label>.modal.run`, where *source* is your workspace name (plus an environment suffix if not the default) and *label* is derived from the app + object name, lowercased with dashes. ([Web endpoint URLs](https://modal.com/docs/guide/webhook-urls)) For this repo that resolves to something like:

```
https://<workspace>--qwen36-hauhaucs-aggressive-server.modal.run
```

(matching the `MODAL_LLM_URL` example in `client.py`).

**Programmatic retrieval.** The Servers guide states: *"A Server's URL can be retrieved programmatically using `modal.Server.get_url()`."* ([Servers](https://modal.com/docs/guide/servers)) The repo calls `await Server.get_url.aio()` from its async `local_entrypoint` — `get_url()` is the documented method, and `.aio()` is Modal's standard async variant of methods callable from `async def` entrypoints.

> **Note the naming difference (easy to get wrong):** Servers use **`get_url()`**. Web **Functions** (`@modal.fastapi_endpoint`/`@modal.web_server`/`@modal.asgi_app`) use **`get_web_url()`**. Don't cross-apply them. The old eager `.lookup()` is deprecated in favor of `.from_name()`; if you need a deployed object's URL from another process, use `modal.Function.from_name(...)` / the Server equivalent and `.hydrate()` if metadata isn't populated. ([1.0 migration](https://modal.com/docs/guide/modal-1-0-migration))

**Custom label / domains.** For Functions you set `label=` and `custom_domains=[...]` on the web decorator ([Web endpoint URLs](https://modal.com/docs/guide/webhook-urls)). For a Server, the label follows the app/class name — rename the `@app.server` class or the `modal.App("...")` label to change it. Custom domains are a workspace feature; both the custom domain and the original `.modal.run` URL stay active.

---

## 4. Authentication

**This is the most important behavioral note for the repo.** Servers are **authenticated by default** (`unauthenticated=False`). From the guide: Servers require `Modal-Key` / `Modal-Secret` headers by default, and you must set `unauthenticated=True` to accept public web traffic; otherwise Modal's proxy returns **401** before a container is even involved. ([Servers](https://modal.com/docs/guide/servers))

- The repo sets **`unauthenticated=True`**, so the endpoint is **fully public** — anyone with the URL can burn your GPU budget. That's convenient for the "drag-and-drop, use it, tear it down" goal, but treat the URL as a secret and stop the app promptly.

**To secure the endpoint (recommended if it lives more than a few minutes):**

1. Drop `unauthenticated=True` (or set it `False`) so proxy auth is enforced.
2. Create a proxy token ([proxy auth](https://modal.com/docs/guide/webhook-proxy-auth), [endpoints](https://modal.com/docs/guide/endpoints)):
   ```bash
   modal workspace proxy-tokens create        # secret shown only once
   # or: modal workspace proxy-tokens create --json
   ```
3. Send the credentials as headers:
   ```bash
   curl -H "Modal-Key: wk-xxxx" -H "Modal-Secret: ws-xxxx" \
        https://<workspace>--qwen36-hauhaucs-aggressive-server.modal.run/v1/models
   ```

**Wiring proxy auth into OpenCode:** OpenCode/the OpenAI client only sends a single `Authorization: Bearer` header, so it can't natively send `Modal-Key`/`Modal-Secret`. Options: (a) keep `unauthenticated=True` and rely on URL secrecy + short lifetime (repo's current choice), or (b) put a lightweight auth check inside your own server process and pass a bearer token — but note that with `unauthenticated=True` your process is exposed, so a real key you feed the model provider (e.g. HF gated repos) should come from a **`modal.Secret`** attached via the `secrets=` argument of `@app.server` (as the Modal vLLM examples do with `secrets=[hf_secret]`), never hardcoded. ([Servers](https://modal.com/docs/guide/servers), [basic web example](https://modal.com/docs/examples/basic_web))

---

## 5. Cold start & container lifecycle

All autoscaling knobs apply to `@app.function`, `@app.cls`, and `@app.server` ([scaling out](https://modal.com/docs/guide/scale), [cold start](https://modal.com/docs/guide/cold-start)):

- **`scaledown_window`** (seconds) — max idle time before a container shuts down. Larger = more warm hits, but *you are billed for idle GPU time*. Repo default: `30 * 60 = 1800s`. Reasonable for interactive OpenCode sessions (tool loops, multi-turn); lower it to save money if you make sparse requests.
- **`min_containers`** — always-warm replicas (repo default `0` = scale to zero, pay only per use). Set `MIN_CONTAINERS=1` to eliminate cold starts while actively coding, at the cost of paying for an idle GPU.
- **`buffer_containers`** — extra idle containers kept during active periods to absorb bursts (not currently used by the repo; worth adding if OpenCode fans out many concurrent tool calls).
- **`startup_timeout`** — how long Modal waits for the process to bind the port and become healthy before failing the container. **Default is 30s**, far too short for downloading + loading a 35B model; the repo's `25 * 60 = 1500s` is appropriate. Keep it generous.
- **`target_concurrency`** — the per-container concurrent-request level the autoscaler targets before adding containers (repo: 16 llama.cpp / 32 vLLM). ([Servers](https://modal.com/docs/guide/servers), [concurrent inputs](https://modal.com/docs/guide/concurrent-inputs))
- **`@modal.enter()` / `@modal.exit()`** — startup/shutdown hooks. Repo launches the inference server in `enter` and `process.terminate()`s in `exit`. Correct.

**Warm vs pay-per-use tradeoff:** `min_containers=0` + a moderate `scaledown_window` = cheapest, but every first request after idle pays the cold start (container schedule + weight load). `min_containers>=1` = no cold start, continuous cost.

> **Optimization the repo is *not* using (flagged):** the current Modal vLLM/SGLang Server examples pair `@app.server(enable_memory_snapshot=True, experimental_options={"enable_gpu_snapshot": True})` with `@modal.enter(snap=True)` / `@modal.enter(snap=False)` and vLLM sleep-mode to dramatically cut cold starts by restoring a memory snapshot instead of reloading weights each time ([ministral example](https://modal.com/docs/examples/ministral3_inference), [lfm_snapshot example](https://modal.com/docs/examples/lfm_snapshot), [memory snapshots](https://modal.com/docs/guide/memory-snapshots)). This is optional and adds complexity, but it's the single biggest cold-start win available for this workload — consider it for the vLLM path.

---

## 6. Volumes for model-weight caching

The repo uses three `modal.Volume.from_name(..., create_if_missing=True)` volumes (`huggingface-cache`, `qwen36-gguf-cache`, `vllm-cache`) mounted at `/root/.cache/huggingface`, `/models`, and `/root/.cache/vllm`. This is the documented pattern. ([model weights guide](https://modal.com/docs/guide/model-weights))

A Volume is a distributed filesystem that **persists across invocations and cold starts**. The first cold start downloads the multi-GB GGUF/HF weights into the mounted Volume; every subsequent cold start finds them already present and skips the download entirely — which is exactly the repo's `if not path.exists(): hf_hub_download(...)` guard for llama.cpp, and vLLM's HF cache reuse. ([model weights](https://modal.com/docs/guide/model-weights))

- `create_if_missing=True` provisions the Volume on first use so you don't have to pre-create it — good for the drag-and-drop goal.
- The image sets `HF_HUB_ENABLE_HF_TRANSFER=1` and `HF_XET_HIGH_PERFORMANCE=1` to speed the *initial* download. ([model weights](https://modal.com/docs/guide/model-weights))
- **Best-practice note:** after writing weights into a Volume inside a long-running process, an explicit `volume.commit()` guarantees the bytes are persisted for the next container, and `volume.reload()` picks up changes written by another container. The repo relies on Modal's background commit on container completion, which is generally fine for a server that downloads once in `@modal.enter` and keeps the file for its lifetime; add an explicit `commit()` after `hf_hub_download` if you want to be certain the very next cold start sees the cache.

---

## 7. Lifecycle management from the CLI

From the [app CLI reference](https://modal.com/docs/cli/latest/app):

```bash
# List running / deployed / recently-stopped apps (optionally --json)
modal app list

# Stream logs by app name or app ID
modal app logs qwen36-hauhaucs-aggressive
modal app logs ap-123456 --tail 1000

# Stop the app: terminates running containers, frees the GPU, kills the URL
modal app stop qwen36-hauhaucs-aggressive        # add -y to skip confirmation
```

Note `modal app stop` takes an **`APP_IDENTIFIER`** (the app name — here `qwen36-hauhaucs-aggressive`, matching `modal.App("qwen36-hauhaucs-aggressive")` — or an app ID). This is the "tear it down cheaply" step in the repo's workflow: after coding, `modal app stop qwen36-hauhaucs-aggressive` immediately stops billing (with `min_containers=0` it would also scale down on its own after `scaledown_window`, but stopping is instant and definitive).

---

## Summary of repo accuracy vs current docs

| Repo usage | Verdict |
|---|---|
| `@app.server(...)` decorator on a class | **Correct & current** (1.5.1+). Not outdated. |
| `image`, `gpu`, `volumes`, `scaledown_window`, `startup_timeout`, `port`, `target_concurrency`, `min_containers`, `unauthenticated` args | All valid `@app.server` parameters. |
| `@modal.enter()` / `@modal.exit()` lifecycle | Correct. |
| `Server.get_url.aio()` in local_entrypoint | Correct method name for Servers (`get_url`, not `get_web_url`). |
| `modal.Volume.from_name(create_if_missing=True)` caching | Correct, documented pattern. |
| `modal deploy` / `modal run` in docstring | Correct usage. |
| `unauthenticated=True` | Valid, but makes the endpoint **fully public** — flagged as a security/cost risk; use proxy tokens if it lives more than briefly. |
| Memory snapshots (`enable_memory_snapshot` + `@modal.enter(snap=...)`) | **Not used** — biggest available cold-start optimization, especially for the vLLM path. |
| Explicit `volume.commit()` after download | Not used — relies on background commit; add it for guaranteed cache persistence. |

---

## Sources
- [Servers guide](https://modal.com/docs/guide/servers)
- [modal.App reference (App.server signature)](https://modal.com/docs/reference/modal.App)
- [Changelog (Servers introduced in 1.5.1)](https://modal.com/docs/reference/changelog)
- [Web Functions / webhooks](https://modal.com/docs/guide/webhooks)
- [Web endpoint URLs](https://modal.com/docs/guide/webhook-urls)
- [Proxy auth](https://modal.com/docs/guide/webhook-proxy-auth) · [Endpoints](https://modal.com/docs/guide/endpoints) · [basic_web example](https://modal.com/docs/examples/basic_web)
- [Cold start](https://modal.com/docs/guide/cold-start) · [Scaling out](https://modal.com/docs/guide/scale) · [Concurrent inputs](https://modal.com/docs/guide/concurrent-inputs)
- [Model weights](https://modal.com/docs/guide/model-weights)
- [Developing & debugging (modal serve / run / deploy)](https://modal.com/docs/guide/developing-debugging) · [Developing with LLMs](https://modal.com/docs/guide/developing-with-llms)
- [App CLI reference](https://modal.com/docs/cli/latest/app) · [Workspace CLI (proxy tokens)](https://modal.com/docs/cli/latest/workspace)
- [Memory snapshots](https://modal.com/docs/guide/memory-snapshots) · [ministral example](https://modal.com/docs/examples/ministral3_inference) · [lfm_snapshot example](https://modal.com/docs/examples/lfm_snapshot)
- [Modal 1.0 migration (lookup→from_name)](https://modal.com/docs/guide/modal-1-0-migration)
