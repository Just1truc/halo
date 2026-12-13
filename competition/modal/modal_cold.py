"""Cold reproduce-command runs on Modal CPU containers in Halo's hopper image, one container per row, in parallel.

Usage: put cold.sh and `git bundle create halo.bundle tokenization-native` in one directory, then
COLD_DIR=/abs/path/to/that/directory modal run modal_cold.py
"""

import os
import subprocess
import sys

import modal

COLD_DIR = os.environ.get("COLD_DIR", "")
ROWS = ["gpt-oss-20b-tokenization-cpu16", "gpt-oss-20b-data-processing-cpu16"]

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HALO_IN_CONTAINER": "1"})
)
if COLD_DIR:
    image = image.add_local_dir(COLD_DIR, "/in")

app = modal.App("halo-tokenization-cold")


@app.function(image=image, cpu=(16.0, 24.0), memory=65536, timeout=2 * 3600)
def cold(row: str) -> str:
    done = subprocess.run(["bash", "/in/cold.sh", row], capture_output=True, text=True, check=False)
    return f"#### row {row} rc {done.returncode}\n{done.stdout}\n#### stderr\n{done.stderr[-4000:]}"


@app.local_entrypoint()
def main() -> None:
    if not COLD_DIR:
        raise SystemExit("set COLD_DIR to the cold runs' in/ directory")
    out = os.path.join(os.path.dirname(COLD_DIR.rstrip("/")), "logs")
    os.makedirs(out, exist_ok=True)
    for row, log in zip(ROWS, cold.map(ROWS, return_exceptions=True), strict=True):
        with open(os.path.join(out, f"{row}.log"), "w") as fh:
            fh.write(str(log))
        sys.stdout.write(f"#### finished {row}\n")
        sys.stdout.flush()
