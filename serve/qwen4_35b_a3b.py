"""
Qwen4-35B-A3B Uncensored (AtomicChat v6, AD-IQ3_S) + Repair LoRA + vision on an
L40S, as an OpenAI-compatible endpoint with llama-server's built-in chat UI at /.

  modal deploy serve/qwen4_35b_a3b.py

One file per model: copy this file, edit the block below, deploy. Each model
is its own Modal app with its own URL.

The IQ3_S build is two shards (~31 GB total; shard 2 is the per-layer n-gram
table), too big for an A10's 24 GB, so this runs on a 48 GB L40S. Open shard 1
and llama.cpp finds shard 2 next to it. The Repair LoRA is the rank-8 adapter
the model card pairs with the v6 GGUFs (fewer tokens, slightly better scores).
The mmproj file adds image input: attach pictures in the chat UI, or send
OpenAI-style image_url parts to /v1/chat/completions.

Chat UI: open the deployed URL in a browser, then paste the API key into the
UI's Settings (gear icon) once. The API itself (/v1/chat/completions,
/v1/models) works directly as a provider base URL. Scales to zero after 5 idle
minutes; cold start is roughly the model load time. Auth: Bearer key from the
`llama-api-key` Modal secret.
"""

import modal

# --- model config ------------------------------------------------------------
APP_NAME = "serve-qwen4-35b-a3b"
REPO_DIR = "AtomicChat__Qwen4-35B-A3B-Uncensored-GGUF"
MODEL = f"{REPO_DIR}/Qwen4-35B-A3B-Uncensored-AD-IQ3_S-00001-of-00002.gguf"
LORA = f"{REPO_DIR}/Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf"
# vision projector: lets the chat UI / API take images (~0.9 GB)
MMPROJ = f"{REPO_DIR}/mmproj-Qwen4-35B-A3B-F16.gguf"
ALIAS = "qwen4-35b-a3b-uncensored"
GPU = "L40S"
CTX = 65536  # total KV budget, split across --parallel slots (32k per slot)
PARALLEL = 2
# Sampling the model card used for its v6 benchmarks; requests can override
SAMPLING = ["--temp", "0.7", "--top-p", "0.9", "--top-k", "20", "--min-p", "0"]
# ------------------------------------------------------------------------------

PORT = 8080

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("hf-models")

image = modal.Image.from_registry(
    "ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12"
).entrypoint([])


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/models": volume},
    secrets=[modal.Secret.from_name("llama-api-key")],
    scaledown_window=300,
    max_containers=1,  # personal chat; never fan out L40S spend
)
@modal.concurrent(max_inputs=8)
@modal.web_server(PORT, startup_timeout=600)  # ~31 GB off the volume
def serve():
    import os
    import subprocess

    subprocess.Popen([
        "/app/llama-server",
        "-m", f"/models/{MODEL}",
        "--lora", f"/models/{LORA}",
        "--mmproj", f"/models/{MMPROJ}",
        "--alias", ALIAS,
        "-ngl", "999",
        "-c", str(CTX),
        "--parallel", str(PARALLEL),
        "-fa", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--jinja",  # real chat template -> proper tool calling for agents
        *SAMPLING,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--api-key", os.environ["API_KEY"],
    ])
