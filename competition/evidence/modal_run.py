"""One interleaved base-vs-head `compare.py run` on H200:8 via Modal: 3 repeats a side at one point.

  modal run modal_run.py --head 2a118a27 --base-sha db5cca3f --point 8192x1 --repeats 3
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
app = modal.App("halo-run", image=image)

ENV = (
    "echo '32768 60999' > /proc/sys/net/ipv4/ip_local_port_range; "
    "export HF_HOME=/hf HF_HUB_OFFLINE=1 HALO_DATA_ROOT=/tmp/scratch TMPDIR=/tmp/scratch/tmp; mkdir -p $TMPDIR; "
)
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


@app.function(gpu="H200:8", volumes={"/vol": vol}, timeout=2 * 60 * 60, memory=512 * 1024, cpu=32)
def run(head: str, base_sha: str, point: str, repeats: int, out: str) -> str:
    sh(f"[ -f {JIT_TAR} ] && tar -xf {JIT_TAR} -C / && du -sh {JIT_DIRS} 2>/dev/null; "
       "(find /hf -type f -name '*.safetensors' -exec cat {} + > /dev/null &)")
    d = f"/vol/{out}/{point}"
    rc = sh(f"rm -rf {d}; {ENV}cd {tree(head)} && python scripts/benchmarks/reference/compare.py run {ROW} "
            f"--base {base_sha} --repeats {repeats} --points {point} --root /vol/refroot --out {d} "
            f"--timeout 1800 > /tmp/run.log 2>&1; cp /tmp/run.log {d}/ 2>/dev/null")
    sh(f"{ENV}cd {tree(head)} && python scripts/benchmarks/reference/compare.py report {d} 2>&1 | tail -70")
    sh(f"tar -cf {JIT_TAR}.tmp {JIT_DIRS} 2>/dev/null; mv -f {JIT_TAR}.tmp {JIT_TAR}; ls -la {JIT_TAR}")
    vol.commit()
    print(f"### interleaved run exit={rc} -> {d}", flush=True)
    return f"run exit={rc}"


@app.local_entrypoint()
def main(head: str = "2a118a27", base_sha: str = "db5cca3f", point: str = "8192x1", repeats: int = 3,
         out: str = "qhead"):
    print(run.remote(head, base_sha, point, repeats, out))
