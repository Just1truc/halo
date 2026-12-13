"""Runs reference rows on Modal CPU containers in Halo's hopper image, one container per model, in parallel.

Usage: put rows.sh and `git bundle create halo.bundle tokenization-native` in one directory, then
ROWS_DIR=/abs/path/to/that/directory modal run modal_rows.py
Each container runs in/rows.sh with that model's rows and returns its log.
"""

import os
import subprocess
import sys

import modal

ROWS_DIR = os.environ.get("ROWS_DIR", "")
MODELS = ["qwen3-4b", "mistral-small-4", "nemotron-3.5-lightning", "inkling2-small", "gemma4-26b-a4b"]

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HALO_IN_CONTAINER": "1"})
)
if ROWS_DIR:
    image = image.add_local_dir(ROWS_DIR, "/in")

app = modal.App("halo-tokenization-rows")


@app.function(image=image, cpu=(16.0, 24.0), memory=65536, timeout=2 * 3600)
def rows(model: str) -> str:
    names = [f"{model}-tokenization-cpu16", f"{model}-data-processing-cpu16"]
    done = subprocess.run(["bash", "/in/rows.sh", *names], capture_output=True, text=True, check=False)
    return f"#### model {model} rc {done.returncode}\n{done.stdout}\n#### stderr\n{done.stderr[-4000:]}"


@app.local_entrypoint()
def main() -> None:
    if not ROWS_DIR:
        raise SystemExit("set ROWS_DIR to the rows' in/ directory")
    out = os.path.join(os.path.dirname(ROWS_DIR.rstrip("/")), "logs")
    os.makedirs(out, exist_ok=True)
    for model, log in zip(MODELS, rows.map(MODELS, return_exceptions=True), strict=True):
        with open(os.path.join(out, f"{model}.log"), "w") as fh:
            fh.write(str(log))
        sys.stdout.write(f"#### finished {model}\n")
        sys.stdout.flush()
