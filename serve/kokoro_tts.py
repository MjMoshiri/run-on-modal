"""
Kokoro-82M TTS on an A10 as an OpenAI-compatible speech endpoint.

  modal deploy serve/kokoro_tts.py

Exposes POST /v1/audio/speech ({"input": ..., "voice": ..., "speed": ...})
returning a WAV body, so it drops in wherever the OpenAI speech API works.
Kokoro runs ~100x realtime on an A10, so a paragraph renders in well under a
second. Scales to zero after 5 idle minutes; weights are cached on the
hf-models volume so cold starts skip the download. Auth: Bearer key from the
`llama-api-key` Modal secret (same key as the LLM endpoints).
"""

import modal

# --- config -------------------------------------------------------------------
APP_NAME = "serve-kokoro-tts"
GPU = "A10"
DEFAULT_VOICE = "af_heart"
SAMPLE_RATE = 24000
# --------------------------------------------------------------------------------

app = modal.App(APP_NAME)
volume = modal.Volume.from_name("hf-models")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("espeak-ng")
    .pip_install("kokoro>=0.9.4", "soundfile", "fastapi[standard]")
    .env({"HF_HOME": "/models/hf-cache"})
)


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/models": volume},
    secrets=[modal.Secret.from_name("llama-api-key")],
    scaledown_window=300,
    max_containers=1,  # ~100x realtime per container; don't autoscale extra A10s
)
@modal.concurrent(max_inputs=4)
@modal.asgi_app()
def serve():
    import io
    import os

    import numpy as np
    import soundfile as sf
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import Response
    from kokoro import KPipeline

    api = FastAPI()
    pipeline = KPipeline(lang_code="a")  # American English; voice picks accent
    volume.commit()  # persist freshly downloaded weights for the next cold start

    def check_auth(request: Request) -> None:
        expected = f"Bearer {os.environ['API_KEY']}"
        if request.headers.get("authorization") != expected:
            raise HTTPException(status_code=401, detail="bad token")

    @api.get("/v1/models")
    def models(request: Request):
        check_auth(request)
        return {"data": [{"id": "kokoro-82m", "object": "model"}]}

    @api.post("/v1/audio/speech")
    async def speech(request: Request):
        check_auth(request)
        body = await request.json()
        text = (body.get("input") or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="empty input")
        voice = body.get("voice") or DEFAULT_VOICE
        speed = float(body.get("speed") or 1.0)

        chunks = [audio for _, _, audio in pipeline(text, voice=voice, speed=speed)]
        if not chunks:
            raise HTTPException(status_code=500, detail="no audio generated")
        samples = np.concatenate([np.asarray(c) for c in chunks])

        buf = io.BytesIO()
        sf.write(buf, samples, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        return Response(content=buf.getvalue(), media_type="audio/wav")

    return api
