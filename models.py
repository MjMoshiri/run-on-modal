"""
Add a GGUF model to the `hf-models` Modal Volume.

  modal add <repo>          # list the repo's .gguf files (instant, local, stdlib-only)
  modal add <repo> <file>   # download that file into the volume (server-side)
"""

import json
import urllib.request

VOLUME_NAME = "hf-models"
MODELS_DIR = "/models"


def _human(n):
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if n < 1024 or unit == "TiB":
            return f"{n:.1f} {unit}"
        n /= 1024


def list_ggufs(repo):
    """List .gguf files in a public HF repo."""
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=1"
    try:
        data = json.load(urllib.request.urlopen(url))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            raise SystemExit(f"'{repo}' not found or not public.")
        raise SystemExit(f"Could not read repo '{repo}': HTTP {e.code}")
    except Exception as e:
        raise SystemExit(f"Could not read repo '{repo}': {e}")
    if not isinstance(data, list):
        raise SystemExit(f"Could not read repo '{repo}': {data}")

    ggufs = sorted((e["path"], e.get("size", 0)) for e in data if e["path"].endswith(".gguf"))
    if not ggufs:
        raise SystemExit(f"No .gguf files in {repo}")

    print(f"GGUF files in {repo}:\n")
    for path, size in ggufs:
        print(f"  {_human(size):>10}  {path}")
    print("\nDownload one with:  modal add <repo> <file>")


if __name__ == "__main__":
    # `python3 models.py <repo>` -> list only. 
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 models.py <repo>")
    list_ggufs(sys.argv[1])
    sys.exit()


import modal

app = modal.App("model-manager")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim()
    .pip_install("huggingface_hub[hf_transfer]>=0.27")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(image=image, volumes={MODELS_DIR: volume}, timeout=60 * 60)
def download(repo: str, file: str):
    import os
    from huggingface_hub import hf_hub_download

    target = os.path.join(MODELS_DIR, repo.replace("/", "__"))
    print(f"Downloading {repo}/{file} -> {target}")
    hf_hub_download(repo_id=repo, filename=file, local_dir=target)
    volume.commit() 
    print("Done.")


@app.local_entrypoint()
def main(repo: str, file: str):
    download.remote(repo, file)
