# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: @Just1truc
- Branch of the public fork that holds the final code: work

## What changed and why

With `use_reentrant` checkpointing on, every decoder layer's forward runs twice, so Nemotron-H's SFT step spends most
of its backward recomputing what the first pass already produced. Halo's `RecomputeScope` (already in the base) keeps a
first-pass output in a budgeted slot and hands it to the recompute, so an op whose backward reads only its inputs never
recomputes: the dense projections, the fused relu2, the router logits, the MoE dispatch/combine, the Mamba scan and the
expert grouped GEMM, each behind `HALO_RECOMPUTE_REPLAY`. On top of the replay the mixer runs a fused Triton Mamba-2
chunk scan and a fused gated RMSNorm in place of the eager einsum chains, the MoE permute writes rows at the transport's
wire width so DeepEP sends them uncopied, the expert forward and its input gradient run on QuACK's bf16 grouped GEMM,
four decoder layers share one FSDP2 ZeRO-2 shard group, and each Mamba block trains through a per-block CUDA graph.
The rows, token IDs, per-rank micro-batch digests and loss are unchanged.

## Result

**1.90x** at seq 8k, batch 1: base **7,238** to head **13,761** tokens/s/GPU, 8x H200, seed 42, `ultrachat_200k`
`train_sft`, gradient checkpointing on, `moe_balancing bias_update`, 3 repeats a side in one interleaved
`compare.py run` (base `db5cca3f` vs head `2a118a27`), 25 steps measured from step 6. Every kit check passed —
identical per-rank micro-batch digests, step-1 loss within 1%, the loss series within band, finite loss. Peak 39.6 GiB
base, 67.9 GiB head.

- seq 1k, batch 1: base 2,239, head 3,642 (1.63x)
- seq 2k, batch 1: base 4,490, head 7,342 (1.64x)
- seq 8k, batch 1: base 7,238, head 13,761 (1.90x)

The batch-max points and the remaining sequence lengths were not measured, so the full-row result block is not complete.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Needs 8 GPUs (the row's ep8 layout), on one node; measured on H200. One launch is a few minutes.

## What it builds on

nothing

## Limits

Measured at seq 1k, 2k and 8k, batch 1 only; the batch-max points and the remaining sequence lengths were not
measured. The replay is bit-exact: the EP
forward, backward and gradients match the base commit bit for bit under `make verify-ep BASE=db5cca3f` (cpu tier). The
fused Mamba scan and fused gated RMSNorm reorder fp32 reductions, so they are faithful but not bit-exact (the scan's
internal grouped body differs by ~6e-3 on a scaled test block; one mixer layer's `d_hidden` is 3.3e-3 from the eager
body's). The fused scan only replaces the eager body when `initial_states is None`, `return_final_states` is False and
the row length is a multiple of the chunk size; caching and document-packed rows keep the eager body. The replay's slots
and the CUDA graphs raise peak memory (39.6 to 67.9 GiB at 8k/batch 1). The CUDA-graph path covers the Mamba blocks and
falls back to eager for a shape it cannot hold. The QuACK grouped GEMM runs on Hopper.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Just1truc, 2026-12-01
