"""Compare Halo raw-text processors from two checkouts, with fresh subprocesses and exact output digests.

Run inside the Halo image. Inputs are a local tokenizer snapshot and a local Arrow dataset or Parquet file.
This experimental harness is separate from the competition reference kit and does not fill the submission manifest.
"""

import argparse
import hashlib
import importlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-tree", type=Path, required=True)
    parser.add_argument("--candidate-tree", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cpus", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--timeout", type=int, default=1700, help="Whole comparison's wall-clock budget in seconds.")
    parser.add_argument("--include-cuda", action="store_true", help="Include the experimental hybrid CUDA encoder.")
    parser.add_argument(
        "--worker-arm", choices=("base-row", "head-row", "cpu-batch", "cuda-bpe"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    for name in ("rows", "max_length", "batch_size", "workers", "cpus", "timeout"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.repeats < 3 or args.workers > args.cpus:
        parser.error("At least three repeats and workers <= cpus are required.")
    for name in ("base_tree", "candidate_tree", "dataset", "tokenizer", "output"):
        setattr(args, name, getattr(args, name).resolve())
    if any(args.output == tree or tree in args.output.parents for tree in (args.base_tree, args.candidate_tree)):
        parser.error("--output must be outside both repository trees")
    return args


def _json_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _source_record(tree):
    hashes = {
        str(path.relative_to(tree)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((tree / "halo").rglob("*.py"))
    }
    return {
        "commit": subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip(),
        "status": subprocess.check_output(["git", "-C", str(tree), "status", "--short"], text=True),
        "halo_source_sha256": _json_digest(hashes),
    }


def _worker(args):
    started = time.perf_counter()
    # Imports follow sys.path selection so the baseline uses only its own Halo sources.
    tree = args.base_tree if args.worker_arm == "base-row" else args.candidate_tree
    sys.path.insert(0, str(tree))
    datasets = importlib.import_module("datasets")
    transformers = importlib.import_module("transformers")
    torch = importlib.import_module("torch")
    processors = importlib.import_module("halo.data.pipeline.text_rows")
    rejected = importlib.import_module("halo.data.pipeline.rejected_rows")
    dataset = (
        datasets.Dataset.from_parquet(str(args.dataset))
        if args.dataset.is_file()
        else datasets.load_from_disk(str(args.dataset))
    )
    if not isinstance(dataset, datasets.Dataset):
        raise ValueError("Point --dataset at one split, not a DatasetDict.")
    if args.rows > len(dataset):
        raise ValueError(f"Requested {args.rows} rows but the dataset contains only {len(dataset)}.")
    dataset = dataset.select(range(args.rows))
    if args.text_field not in dataset.column_names:
        raise ValueError(f"Missing text column {args.text_field!r}.")
    input_digest = hashlib.sha256()
    for row in dataset:
        input_digest.update((_json_digest(row[args.text_field]) + "\n").encode())
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(args.tokenizer), local_files_only=True, trust_remote_code=False
    )
    options = {"max_length": args.max_length, "text_field": args.text_field, "append_eos": True, "truncate": True}
    setup_started = time.perf_counter()
    encoder = None
    if args.worker_arm == "cuda-bpe":
        encoder = importlib.import_module("halo.model_loading.byte_bpe").CudaByteBPEEncoder(tokenizer)
    setup_seconds = time.perf_counter() - setup_started
    batched = args.worker_arm in ("cpu-batch", "cuda-bpe")
    processor = (
        processors.build_text_batch_processor(tokenizer, **options, encode_batch=encoder)
        if batched
        else processors.build_text_row_processor(tokenizer, **options)
    )
    workers = 1 if encoder is not None else args.workers
    if encoder is not None:
        torch.cuda.synchronize()
    timed = time.perf_counter()
    result = dataset.map(
        processor,
        batched=batched,
        batch_size=args.batch_size,
        num_proc=workers if workers > 1 else None,
        remove_columns=dataset.column_names,
        load_from_cache_file=False,
        cache_file_name=str(args.output.with_suffix(".arrow")),
        # A unique, cold-cache benchmark operation; never serialize a live CUDA encoder for fingerprinting.
        new_fingerprint=_json_digest({"arm": args.worker_arm, "output": str(args.output)}),
    )
    result = result.filter(
        rejected.is_valid_example,
        num_proc=workers if workers > 1 else None,
        load_from_cache_file=False,
        cache_file_name=str(args.output.with_suffix(".filtered.arrow")),
    )
    if encoder is not None:
        torch.cuda.synchronize()
    pipeline_seconds = time.perf_counter() - timed
    until_effect_seconds = time.perf_counter() - started
    digest, tokens = hashlib.sha256(), 0
    for row in result:
        digest.update((_json_digest(row) + "\n").encode())
        tokens += len(row["input_ids"])
    record = {
        "arm": args.worker_arm,
        "source": _source_record(tree),
        "input_sha256": input_digest.hexdigest(),
        "output_sha256": digest.hexdigest(),
        "input_rows": len(dataset),
        "output_rows": len(result),
        "output_tokens": tokens,
        "encoder_setup_seconds": setup_seconds,
        "pipeline_seconds": pipeline_seconds,
        "worker_until_effect_seconds": until_effect_seconds,
        "pipeline_tokens_per_second": tokens / pipeline_seconds,
        "gpu": torch.cuda.get_device_name() if encoder is not None else None,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "map_workers": workers,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": datasets.__version__,
        },
    }
    args.output.write_text(json.dumps(record, indent=2) + "\n")


def main():
    args = _arguments()
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("Run this benchmark on the Linux Halo image, not the host.")
    available = sorted(os.sched_getaffinity(0))
    if len(available) < args.cpus:
        raise ValueError(f"Requested {args.cpus} CPUs; affinity exposes only {len(available)}.")
    os.sched_setaffinity(0, available[: args.cpus])
    if args.worker_arm:
        _worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    runs = []
    arms = ["base-row", "head-row", "cpu-batch", *(["cuda-bpe"] if args.include_cuda else [])]
    rng = random.Random(args.seed)
    common = [str(Path(__file__).resolve()), *sys.argv[1:]]
    environment = {
        **os.environ,
        "HF_HUB_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "RAYON_NUM_THREADS": "1",
    }
    tokenizer_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(args.tokenizer.glob("*.json"))
    }
    report = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "tokenizer_files_sha256": tokenizer_hashes,
        "runs": runs,
        "status": "incomplete",
    }
    report_path = args.output / "report.json"
    try:
        for repeat in range(args.repeats):
            order = rng.sample(arms, len(arms))
            for arm in order:
                target = args.output / f"{repeat}-{arm}.json"
                command = [sys.executable, *common, "--worker-arm", arm, "--output", str(target)]
                remaining = args.timeout - (time.perf_counter() - started)
                if remaining <= 0:
                    raise TimeoutError("Comparison exceeded its whole-job budget.")
                worker_started = time.perf_counter()
                with (
                    tempfile.TemporaryDirectory(prefix="halo-tokenization-") as cache,
                    target.with_suffix(".log").open("w") as log,
                ):
                    subprocess.run(
                        command,
                        env={**environment, "HF_DATASETS_CACHE": cache},
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=remaining,
                    )
                record = json.loads(target.read_text())
                record["repeat"] = repeat
                record["process_seconds"] = time.perf_counter() - worker_started
                runs.append(record)
                report_path.write_text(json.dumps(report, indent=2) + "\n")
        signatures = {
            (run["input_sha256"], run["output_sha256"], run["output_rows"], run["output_tokens"]) for run in runs
        }
        if len(signatures) != 1:
            raise RuntimeError("Tokenization outputs differ. All measurements retained; no valid speedup result.")
        report["status"] = "exact-match"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["whole_job_seconds"] = time.perf_counter() - started
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Exact output match for all {len(runs)} runs. Measurements: {report_path}")


if __name__ == "__main__":
    main()
