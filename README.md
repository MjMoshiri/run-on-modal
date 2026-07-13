# run-on-modal

Run HuggingFace GGUF models on [Modal](https://modal.com) as an OpenAI-compatible endpoint.

## What's here

- `models.py` — pull GGUF models from HuggingFace into a Modal volume
- `bench.py` — benchmark a model across GPUs (load time, TTFT, tok/s, concurrent throughput)
- `serve/` — one deploy file per model; each serves an OpenAI-compatible endpoint (llama-server) that scales to zero when idle
- `modal-wrapper.sh` — adds a `modal add` subcommand; everything else passes through to the real `modal` CLI
- `docs/` — notes on deploy lifecycle, GPU selection, benchmarking, and cost

## Setup

```sh
source modal-wrapper.sh   # or add to your shell rc
```

## Usage

```sh
# list the GGUF files in a public HF repo
modal add bartowski/Llama-3.2-1B-Instruct-GGUF

# download one into the `hf-models` volume (server-side, no local round-trip)
modal add bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf

# benchmark it across GPUs, results append to bench-results.txt
modal run bench.py --model Llama-3.2-1B-Instruct-Q4_K_M.gguf --gpus A10,L40S,A100

# serve a model as an OpenAI-compatible endpoint (one file per model —
# copy an existing file in serve/, edit the config block at the top, deploy)
modal secret create llama-api-key API_KEY=<your key>   # once
modal deploy serve/qwen36_35b_a3b.py
```

The deployed URL works directly as a provider base URL (e.g. in
[opencode](https://opencode.ai)) with `Authorization: Bearer <your key>`.
Endpoints scale to zero after 5 idle minutes; a cold start costs roughly the
model load time.

GPUs too small for the model are skipped automatically. The benchmark workload
approximates a coding agent: ~1.5k tokens of context in, 1000 tokens out,
single-stream and 4 concurrent requests.
