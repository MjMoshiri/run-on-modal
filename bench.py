"""
Benchmark a GGUF model from the `hf-models` volume across GPUs.

  modal run bench.py --model <file.gguf> --gpus A10,L40S,H100

The model must already be in the volume (see `modal add`). Each GPU runs in
parallel: load the model with llama-server, then measure load time,
time-to-first-token, single-stream speed, and 4-way concurrent throughput.
GPUs whose VRAM is smaller than the model are skipped; load failures (OOM)
are reported, not fatal.
"""

import modal

VOLUME_NAME = "hf-models"
MODELS_DIR = "/models"
PORT = 8080
# Approximate an agent workload: ~1k tokens of code context in, 1k tokens out.
PROMPT = (
    "You are a coding assistant. Here is the codebase:\n"
    + "def step(state, action):\n    total = state.total + action.cost\n    return State(total, state.depth + 1)\n" * 60
    + "\nExplain this codebase and suggest improvements."
)
N_PREDICT = 1000
PARALLEL = 4

app = modal.App("model-bench")
volume = modal.Volume.from_name(VOLUME_NAME)

image = modal.Image.from_registry(
    "ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12"
).entrypoint([])


@app.function(image=image, volumes={MODELS_DIR: volume}, timeout=30 * 60)
def bench(file: str, draft: str = ""):
    import json
    import subprocess
    import tempfile
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    def completion(n_predict=N_PREDICT):
        req = urllib.request.Request(
            f"http://127.0.0.1:{PORT}/completion",
            data=json.dumps(
                # cache_prompt off, or repeat requests skip prompt processing
                # and report a near-zero TTFT
                {"prompt": PROMPT, "n_predict": n_predict, "temperature": 0, "cache_prompt": False}
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        return json.load(urllib.request.urlopen(req, timeout=600))

    path = next(Path(MODELS_DIR).rglob(file), None)
    if path is None:
        have = "\n  ".join(str(p.relative_to(MODELS_DIR)) for p in Path(MODELS_DIR).rglob("*.gguf"))
        raise SystemExit(f"'{file}' not in volume '{VOLUME_NAME}'. It has:\n  {have or '(nothing)'}")

    vram_mib = int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True
        ).splitlines()[0]
    )
    size_mib = path.stat().st_size / 2**20
    if size_mib > vram_mib * 0.95:
        return {"status": "skipped", "note": f"model {size_mib / 1024:.0f} GiB > {vram_mib / 1024:.0f} GiB VRAM"}

    cmd = ["/app/llama-server", "-m", str(path), "-ngl", "999", "-fa", "on",
           "-c", "16384", "--parallel", str(PARALLEL), "--port", str(PORT)]
    if draft:
        draft_path = next(Path(MODELS_DIR).rglob(draft), None)
        if draft_path is None:
            raise SystemExit(f"draft '{draft}' not in volume '{VOLUME_NAME}'")
        cmd += ["-md", str(draft_path), "--spec-type", "draft-mtp"]

    log = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            tail = "\n".join(open(log.name).read().splitlines()[-15:])
            return {"status": "failed", "note": f"server exited while loading (OOM?):\n{tail}"}
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except Exception:
            time.sleep(1)
        if time.time() - t0 > 900:
            proc.kill()
            return {"status": "failed", "note": "model load timed out (15 min)"}
    load_s = time.time() - t0

    completion(16)  # warmup
    t = completion()["timings"]

    t0 = time.time()
    with ThreadPoolExecutor(PARALLEL) as ex:
        rs = list(ex.map(lambda _: completion(), range(PARALLEL)))
    wall = time.time() - t0
    conc_tps = sum(r["timings"]["predicted_n"] for r in rs) / wall

    proc.terminate()
    return {
        "status": "ok",
        "load_s": round(load_s, 1),
        "ttft_ms": round(t["prompt_ms"]),
        "tok_s": round(t["predicted_per_second"], 1),
        "conc_tok_s": round(conc_tps, 1),
    }


@app.local_entrypoint()
def main(model: str, draft: str = "", gpus: str = "A10,L40S", out: str = "bench-results.txt"):
    import datetime

    calls = {g.strip(): bench.with_options(gpu=g.strip()).spawn(model, draft) for g in gpus.split(",") if g.strip()}
    lines = [
        f"{model}{f'  + draft {draft} (spec-type draft-mtp)' if draft else ''}  ({datetime.datetime.now():%Y-%m-%d %H:%M})",
        f"{'GPU':<10} {'load s':>7} {'ttft ms':>8} {'tok/s':>7} {f'tok/s x{PARALLEL}':>10}  notes",
    ]
    for gpu, call in calls.items():
        try:
            r = call.get()
        except Exception as e:
            r = {"status": "failed", "note": str(e).splitlines()[-1][:120]}
        if r["status"] == "ok":
            lines.append(f"{gpu:<10} {r['load_s']:>7} {r['ttft_ms']:>8} {r['tok_s']:>7} {r['conc_tok_s']:>10}")
        else:
            lines.append(f"{gpu:<10} {'-':>7} {'-':>8} {'-':>7} {'-':>10}  {r['status']}: {r['note']}")
    print("\n" + "\n".join(lines) + "\n")
    with open(out, "a") as f:
        f.write("\n".join(lines) + "\n\n")
    print(f"Saved to {out}")
