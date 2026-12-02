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

Nemotron-H's Mamba-2 mixer ran a per-group chunk scan as a sequence of eager PyTorch einsums on every Mamba layer.
`halo/kernels/mamba_scan.py` is a fused Triton scan — the per-chunk end state, the intra-chunk diagonal and the
off-diagonal output, each tiled, with a fused adjoint — dispatched from `nemotron_h._document_chunk_scan` and gated by
`HALO_MAMBA_SCAN`. It drops the eager scan's intermediate tensors and runs its contractions on tensor cores, cutting the
mixer's forward and backward per layer without touching the rest of the model. The rows, tokens and losses are
unchanged: the reference kit's loss checks pass at every measured point.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it. Then one line per
measured point. Filled from compare.py report after the full run of nemotron-3.5-lightning-sft-ep8. -->

TBD — the full row has not been run yet.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 8192x1
```

Needs 8 GPUs (the row's ep8 layout), on one node; measured on H200. One launch is a few minutes.

## What it builds on

nothing

## Limits

Numerically faithful but not bit-exact: the fused tiling reorders the fp32 reductions, so Halo's internal
`the_grouped_body_equals_upstreams` differs by ~6e-3 on the mixer test block's inputs (its scaled `in_proj` drives the
decay cumsum to ~-6400, where the direct cumsum subtraction loses digits). The kernel only replaces the scan when
`initial_states is None`, `return_final_states` is False and the row length is a multiple of the chunk size; caching and
document-packed rows keep the eager body.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Just1truc, 2026-12-01
