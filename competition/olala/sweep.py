#!/usr/bin/env python
"""Measure the Olala SFT step-time points, base commit and submission in turn, one process per side and point so the
family patch and the compile start clean. Writes one JSON per point under --out and prints each REFERENCE_RESULT.

    python competition/olala/sweep.py --points 1024x1,2048x1,4096x1 --out /tmp/olala-sweep
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_point(text: str) -> tuple[int, int]:
    seq, _, batch = text.partition("x")
    return int(seq), int(batch or 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", default="1024x1,2048x1,4096x1,8192x1,16384x1,32768x1")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--out", default="/tmp/olala-sweep")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for point in args.points.split(","):
        seq, batch = parse_point(point)
        for side, flag in (("baseline", "0"), ("optimized", "1")):
            target = out / f"{side}-{seq}x{batch}.json"
            if target.is_file():
                rows.append(json.loads(target.read_text()))
                continue
            env = {**os.environ, "HALO_OLALA_PATCHES": flag}
            print(f"=== {side} {seq}x{batch} ===", flush=True)
            subprocess.run(
                [sys.executable, str(HERE / "bench.py"), "--seq", str(seq), "--batch", str(batch),
                 "--steps", str(args.steps), "--out", str(target)],
                env=env, check=False,
            )
            if target.is_file():
                rows.append(json.loads(target.read_text()))
    summary = out / "summary.json"
    summary.write_text(json.dumps(rows, indent=2))
    print(f"wrote {summary} with {len(rows)} records", flush=True)


if __name__ == "__main__":
    main()
