"""Runs kit.sh, the final kit job, on one Modal H200 container in Halo's hopper image (the rows use its CPUs only).

Usage: put kit.sh and `git bundle create halo.bundle tokenization-native` in one directory, then
PROBE_DIR=/abs/path/to/that/directory modal run modal_kit.py
The probe sees its inputs at /in; PIN names 16 logical CPUs on distinct physical cores of one socket.
"""

import os
import subprocess
import sys

import modal

PROBE_DIR = os.environ.get("PROBE_DIR", "")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HALO_IN_CONTAINER": "1"})
)
if PROBE_DIR:
    image = image.add_local_dir(PROBE_DIR, "/in")

app = modal.App("halo-tokenization-probe")

PIN_SCRIPT = r"""
import os
seen, pins = set(), []
for cpu in sorted(os.sched_getaffinity(0)):
    base = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
    try:
        package = int(open(base + "physical_package_id").read())
        core = int(open(base + "core_id").read())
    except OSError:
        package, core = 0, cpu
    if package == 0 and (package, core) not in seen:
        seen.add((package, core))
        pins.append(cpu)
print(",".join(map(str, pins[:16])))
"""


@app.function(image=image, gpu="H200", cpu=(16.0, 24.0), memory=65536, timeout=2 * 3600)
def probe() -> int:
    pin = subprocess.run(["python", "-c", PIN_SCRIPT], capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(
        ["bash", "-c", "lscpu | grep -E 'Model name|Socket|Core|Thread|NUMA node[0-9]'; nproc"], check=False
    )
    sys.stdout.write(f"PIN {pin}\n")
    sys.stdout.flush()
    return subprocess.run(["bash", "/in/kit.sh"], env={**os.environ, "PIN": pin}, check=False).returncode


@app.local_entrypoint()
def main() -> None:
    if not PROBE_DIR:
        raise SystemExit("set PROBE_DIR to the probe's in/ directory")
    rc = probe.remote()
    if rc:
        raise SystemExit(rc)
