"""
Qwen3.8-27B Uncensored HauhauCS Aggressive (IQ4_XS) on an A10 as an
OpenAI-compatible endpoint, with the embedded MTP head for lossless
speculative decoding (+tok/s).

  modal deploy serve/qwen38_27b.py

One file per model: copy this file, edit the block below, deploy. Each model
is its own Modal app with its own URL.

llama-server natively speaks the OpenAI API (/v1/chat/completions, /v1/models),
so the deployed URL works directly as a provider base URL in opencode etc.
Scales to zero after 5 idle minutes -- no cost while unused; cold start is
roughly the model load time. Auth: Bearer key from the `llama-api-key` Modal
secret (create with `modal secret create llama-api-key API_KEY=...`).

MTP note: this build ships two speculative-decoding paths (model's HF card).
  - Embedded MTP  -> `--spec-type draft-mtp`, stock llama.cpp, no draft file.
  - HauhauCS FastMTP (the *-FastMTP-32K.gguf) -> needs a *patched* llama.cpp
    build + `--spec-draft-model`; the stock ggml-org image can't run it, so we
    use the embedded path here.
"""

import modal

# --- model config ------------------------------------------------------------
APP_NAME = "serve-qwen38-27b"
MODEL = (
    "HauhauCS__Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF/"
    "Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf"
)
ALIAS = "qwen3.8-27b"
GPU = "A10"
CTX = 32768  # total KV budget, split across --parallel slots (16k per slot)
PARALLEL = 2
# HauhauCS-recommended non-thinking (instruct) sampling for this build
# (model's HF card); requests can still override per-call. Thinking is
# disabled below via --reasoning off.
SAMPLING = ["--temp", "0.7", "--top-p", "0.80", "--top-k", "20",
            "--min-p", "0", "--presence-penalty", "1.5"]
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
        # embedded MTP head -> verified speculative decoding, identical output
        "--spec-type", "draft-mtp",
        "--alias", ALIAS,
        "-ngl", "999",
        "-c", str(CTX),
        "--parallel", str(PARALLEL),
        # q8 KV cache halves KV memory so 32k fits next to the 14.6 GiB model
        # + MTP head on 24 GiB
        "-fa", "on",
        "--cache-type-k", "q8_0",
        "--cache-type-v", "q8_0",
        "--jinja",  # real chat template -> proper tool calling for agents
        # this build thinks by default, burning extra output tokens on hidden
        # reasoning; disable it server-wide. (In this llama.cpp build
        # --reasoning-budget 0 is ignored and --chat-template-kwargs
        # enable_thinking is deprecated; --reasoning off is the live switch.)
        # Requests can still opt back in per-call with "/think".
        "--reasoning", "off",
        *SAMPLING,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--api-key", os.environ["API_KEY"],
    ])
