"""Full interleaved base-vs-head sweep on H200:8 for nemotron-3.5-lightning-sft-ep8 (aworld068 workspace).

  modal run modal_sweep.py --mode prep                       # build the row's data into the volume (CPU)
  modal run modal_sweep.py --mode sweep --points all --out sweep_full
  modal run modal_sweep.py --mode sweep --points "1024x1,2048x1" --out sweep_a
Bundle: HALO_BUNDLE (default halo.bundle.q2); the head is checked out as a worktree per run.
"""

import os
import subprocess
from pathlib import Path

import modal

ROW = "nemotron-3.5-lightning-sft-ep8"
MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
BUNDLE = os.path.expanduser(os.environ.get("HALO_BUNDLE", "~/halo-scratch/modal_ab/halo.bundle.q2"))

base = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .env({"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"})
    .run_commands(f"HF_HOME=/hf hf download {MODEL} --quiet > /dev/null && du -sh /hf")
)
image = base.add_local_file(BUNDLE, "/src/halo.bundle", copy=True).run_commands(
    "git config --global --add safe.directory '*'",
    "git init -q /repo && git -C /repo fetch -q /src/halo.bundle '+refs/*:refs/*'",
)
vol = modal.Volume.from_name("halo-quick-ab", create_if_missing=True)
app = modal.App("halo-sweep", image=image)

COMMON = "echo '32768 60999' > /proc/sys/net/ipv4/ip_local_port_range; mkdir -p /tmp/scratch/tmp; "
ENV = COMMON + "export HF_HOME=/hf HF_HUB_OFFLINE=1 HALO_DATA_ROOT=/tmp/scratch TMPDIR=/tmp/scratch/tmp; "
ENV_ON = COMMON + "export HF_HOME=/hf HALO_DATA_ROOT=/tmp/scratch TMPDIR=/tmp/scratch/tmp; "
JIT_TAR = "/vol/jit_cache_h200.tar"
JIT_DIRS = "/hf/triton_cache /root/.triton /root/.deep_ep"


def sh(cmd: str) -> int:
    print(f"$ {cmd[:200]}", flush=True)
    return subprocess.run(["bash", "-lc", cmd]).returncode


def tree(sha: str) -> str:
    path = f"/trees/{sha[:12]}"
    if not Path(path).exists():
        sh(f"git -C /repo worktree add -q --detach {path} {sha}")
    return path


def restore_jit() -> None:
    sh(f"[ -f {JIT_TAR} ] && tar -xf {JIT_TAR} -C / && du -sh {JIT_DIRS} 2>/dev/null; "
       "(find /hf -type f -name '*.safetensors' -exec cat {} + > /dev/null &)")


def save_jit() -> None:
    sh(f"tar -cf {JIT_TAR}.tmp {JIT_DIRS} 2>/dev/null; mv -f {JIT_TAR}.tmp {JIT_TAR}")
    vol.commit()


@app.function(volumes={"/vol": vol}, timeout=2 * 60 * 60, memory=128 * 1024, cpu=16)
def prep(sha: str) -> str:
    """Build the row's canonical data into the volume; needs the Hub, so online and no offline flag."""
    rc = sh(f"{ENV_ON}cd {tree(sha)} && python scripts/benchmarks/reference/compare.py data {ROW} --root /vol/refroot")
    sh(f"ls /vol/refroot/data/{ROW}")
    vol.commit()
    print(f"### prep exit={rc}", flush=True)
    return f"prep exit={rc}"


@app.function(gpu="H200:8", volumes={"/vol": vol}, timeout=6 * 60 * 60, memory=512 * 1024, cpu=32)
def sweep(head: str, base_sha: str, points: str, repeats: int, out: str) -> str:
    restore_jit()
    d = f"/vol/{out}"
    try:
        rc = sh(f"rm -rf {d}; {ENV}cd {tree(head)} && python scripts/benchmarks/reference/compare.py run {ROW} "
                f"--base {base_sha} --repeats {repeats} --points {points} --root /vol/refroot --out {d} "
                f"--timeout 1800 > /tmp/run.log 2>&1; cp /tmp/run.log {d}/ 2>/dev/null")
        sh(f"{ENV}cd {tree(head)} && python scripts/benchmarks/reference/compare.py report {d} 2>&1 | tail -90")
    finally:
        save_jit()
    print(f"### sweep points={points} exit={rc} -> {d}", flush=True)
    return f"sweep exit={rc}"


@app.local_entrypoint()
def main(mode: str = "sweep", head: str = "2a118a27", base_sha: str = "db5cca3f",
         points: str = "all", repeats: int = 3, out: str = "sweep_full", prep_sha: str = "2a118a27"):
    if mode == "prep":
        print(prep.remote(prep_sha))
    else:
        print(sweep.remote(head, base_sha, points, repeats, out))
