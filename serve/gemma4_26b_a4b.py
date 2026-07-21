"""
Gemma4-26B-A4B QAT HauhauCS Balanced (Q4_K_M) on an A10 as an OpenAI-compatible
endpoint, with the MTP draft head for lossless speculative decoding (+50% tok/s).

  modal deploy serve/gemma4_26b_a4b.py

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
APP_NAME = "serve-gemma4-26b-a4b"
MODEL = (
    "HauhauCS__Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP/"
    "Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
)
# MTP draft head: verified speculative decoding, identical output, ~1.5x tok/s
DRAFT = "HauhauCS__Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-MTP/mtp-gemma-4-26B-A4B-it.gguf"
ALIAS = "gemma4-26b-a4b"
GPU = "A10"
CTX = 32768  # total KV budget, split across --parallel slots (8k per slot)
PARALLEL = 4
# HauhauCS-recommended sampling for this build (model's HF page);
# requests can still override per-call
SAMPLING = ["--temp", "0.6", "--top-p", "0.9", "--top-k", "64",
            "--min-p", "0.05", "--repeat-penalty", "1.1"]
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
    max_containers=3,  # batch cleaning jobs can fan out; bounded A10 spend
)
# match llama-server --parallel so extra load scales out instead of queueing
# behind a full container
@modal.concurrent(max_inputs=4)
@modal.web_server(PORT, startup_timeout=300)
def serve():
    import os
    import subprocess

    subprocess.Popen([
        "/app/llama-server",
        "-m", f"/models/{MODEL}",
        "-md", f"/models/{DRAFT}",
        "--spec-type", "draft-mtp",
        "--alias", ALIAS,
        "-ngl", "999",
        "-c", str(CTX),
        "--parallel", str(PARALLEL),
        # q8 KV cache halves KV memory so 32k fits next to the 15.6 GiB model
        # + 240 MiB draft on 24 GiB
        "-fa", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--jinja",  # real chat template -> proper tool calling for agents
        # this build thinks by default, burning 2-7x output tokens on hidden
        # reasoning; batch text-cleaning doesn't need it
        "--reasoning-budget", "0",
        *SAMPLING,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--api-key", os.environ["API_KEY"],
    ])
