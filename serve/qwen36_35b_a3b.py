"""
Qwen3.6-35B-A3B (IQ4_NL) on an A10 as an OpenAI-compatible endpoint.

  modal deploy serve/qwen36_35b_a3b.py

One file per model: copy this file, edit the block below, deploy. Each model
is its own Modal app with its own URL.

llama-server natively speaks the OpenAI API (/v1/chat/completions, /v1/models),
so the deployed URL works directly as a provider base URL in opencode etc.
Scales to zero after 5 idle minutes -- no cost while unused; cold start is
roughly the model load time. Auth: Bearer key from the `llama-api-key` Modal
secret (create with `modal secret create llama-api-key API_KEY=...`).
"""

import modal

# --- model config ------------------------------------------------------------
APP_NAME = "serve-qwen36-35b-a3b"
MODEL = (
    "HauhauCS__Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/"
    "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ4_NL.gguf"
)
ALIAS = "qwen3.6-35b-a3b"
GPU = "A10"
CTX = 65536  # total KV budget, split across --parallel slots
PARALLEL = 2
# Qwen-recommended sampling for coding/precise tasks (model's HF page);
# requests can still override per-call
SAMPLING = ["--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"]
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
)
@modal.concurrent(max_inputs=8)
@modal.web_server(PORT, startup_timeout=300)
def serve():
    import os
    import subprocess

    subprocess.Popen([
        "/app/llama-server",
        "-m", f"/models/{MODEL}",
        "--alias", ALIAS,
        "-ngl", "999",
        "-c", str(CTX),
        "--parallel", str(PARALLEL),
        # q8 KV cache halves KV memory so 64k fits next to the 18 GiB model on 24 GiB
        "-fa", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--jinja",  # real chat template -> proper tool calling for agents
        *SAMPLING,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--api-key", os.environ["API_KEY"],
    ])
