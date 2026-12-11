#!/usr/bin/env python
"""Olala SFT step-time benchmark.

Times one optimizer step of OVH AI's Olala through the Halo model-loading path, on a fixed synthetic batch, and prints
one ``REFERENCE_RESULT`` line. It imports only Halo API that exists on the base commit and patches the model solely
through ``apply_family_patches``, so the same file measures the base commit (no family patches) and the submission
(``HALO_OLALA_PATCHES`` on). ``run.sh`` runs it once per side.

    python competition/olala/bench.py --seq 4096 --batch 1 --steps 5
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from halo.model_loading.model_preparation import apply_family_patches

_FILLER = "The capital of France is Paris, and the river is the Seine, whose banks hold the oldest quarters. "
CONFIG = Path(__file__).with_name("bench.yaml")


def parse_args() -> argparse.Namespace:
    defaults = {"model_name_or_path": "OVHaiLLM/Olala-v1.0-mini-7A1B", "seq": 4096, "batch": 1, "steps": 5, "seed": 0}
    if CONFIG.is_file():
        import yaml

        defaults.update(yaml.safe_load(CONFIG.read_text()) or {})
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=defaults["model_name_or_path"])
    parser.add_argument("--seq", type=int, default=defaults["seq"])
    parser.add_argument("--batch", type=int, default=defaults["batch"])
    parser.add_argument("--steps", type=int, default=defaults["steps"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out", default="")
    return parser.parse_args()


def build_batch(tok, seq: int, batch: int, seed: int) -> torch.Tensor:
    """`batch` rows of exactly `seq` tokens from one fixed text: identical on both sides."""
    torch.manual_seed(seed)
    ids = tok(_FILLER * (seq // 4 + 4), return_tensors="pt").input_ids[0, :seq]
    return ids.unsqueeze(0).repeat(batch, 1).contiguous().to("cuda")


def main() -> None:
    args = parse_args()
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    apply_family_patches(config, None)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16)
    model = model.to("cuda").train()
    if args.checkpointing:
        model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    ids = build_batch(tokenizer, args.seq, args.batch, args.seed)

    def step() -> float:
        out = model(ids, labels=ids)
        out.loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return float(out.loss)

    losses, times = [], []
    try:
        for index in range(args.steps + 2):  # two discarded warm-up steps carry the first compile
            torch.cuda.synchronize()
            start = time.time()
            losses.append(step())
            torch.cuda.synchronize()
            if index >= 2:
                times.append(time.time() - start)
    except torch.cuda.OutOfMemoryError:
        record = {"side": side(), "model": args.model, "seq": args.seq, "batch": args.batch, "oom": True}
        write(record, args.out)
        return
    elapsed = statistics.median(times)
    tokens = args.seq * args.batch
    record = {
        "side": side(),
        "model": args.model,
        "seq": args.seq,
        "batch": args.batch,
        "steps": len(times),
        "seed": args.seed,
        "checkpointing": args.checkpointing,
        "step_ms": round(elapsed * 1000, 2),
        "tokens_per_second": round(tokens / elapsed, 1),
        "step_ms_all": [round(t * 1000, 1) for t in times],
        "loss_first": round(losses[0], 6),
        "loss_last": round(losses[-1], 6),
        "gpu": torch.cuda.get_device_name(0),
        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    write(record, args.out)


def side() -> str:
    return "optimized" if os.environ.get("HALO_OLALA_PATCHES", "1") != "0" else "baseline"


def write(record: dict, out: str) -> None:
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(record, indent=2))
    print("REFERENCE_RESULT " + json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
