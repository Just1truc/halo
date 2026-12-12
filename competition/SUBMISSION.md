# Submission

## Track

- Track: opt-hf
- Model: OVHaiLLM/Olala-v1.0-mini-7A1B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none — no row covers Olala, so the points are measured with a benchmark of our
  own (competition/olala/)
- Best-use tracks: none
- Team lead: @Just1truc
- Branch of the public fork that holds the final code: olala-hf

## What changed and why

OVH AI's Olala (`model_type: olala`) is a Mamba-3 hybrid MoE — 29 Mamba-3 MIMO layers and 7 differential
tensor-product attention layers, each with a 256-expert top-6 MoE — shipped as Hugging Face remote code. Halo's image
has neither `scattermoe` nor `mamba_ssm`, so both of the remote file's own fallbacks fire, and both are far from the
hardware:

- the MoE expert FFN runs a per-expert Python loop, and counts each layer's expert loads with `torch.bincount`, whose
  CUDA path reads the largest index back to the host — a pipeline stall per layer per forward;
- the Mamba-3 MIMO chunk scan runs as a Python loop of eager fp32 einsums, materialising an `(H, L, L, R, R)`
  decay-weighted score tensor per chunk.

`halo/models/families/olala.py`, reached through Halo's remote-class hook, replaces both with Halo-native machinery.
The expert loop becomes one padded batched GEMM per projection — rows sorted by expert, every expert padded to the
busiest, both projections as `torch.bmm`, then one weighted scatter-add into fp32 — with its offsets from
`halo.kernels.histogram.sync_free_bincount`; a batch whose busiest expert passes the cap keeps `F.grouped_mm`. The
chunk scan is compiled in place, so its per-chunk launches collapse into one graph; a single `[0, S]` `cu_seqlens` is
dropped before the call so no `tolist` device sync enters the graph, and the single-document offsets are built with
`arange` rather than a host tensor. Both patches are gated on `HALO_OLALA_PATCHES` (default on).

The rows, token IDs and losses are unchanged: the first-step loss on identical weights and token IDs agrees to 0.4%
(0.072835 against 0.073099), inside the reference kit's 1% floor, and the expert path's forward is bit-identical to the
loop it replaces.

## Result

Measured on one RTX PRO 6000 (96 GB), base commit and submission in one job, batch 1, Halo's fused `AdamWBF16`:

| point | base | submission | ratio | submission |
|---|---:|---:|---:|---:|
| 1024 tokens, no checkpointing | 5988 ms | **630 ms** | **9.50x** | **1625 tok/s** |
| 2048 tokens | 10708 ms | 1720 ms | 6.23x | 1191 tok/s |
| 4096 tokens | 18163 ms | 2779 ms | 6.54x | 1474 tok/s |
| 8192 tokens | 41186 ms | 5303 ms | 7.77x | 1545 tok/s |
| 16384 tokens | 121096 ms | 14827 ms | **8.17x** | 1105 tok/s |

Geometric mean over 1k–16k: **7.5x**. The ratio rises with length because the base's eager fp32 scan degrades
super-linearly (10.7 → 18 → 41 → 121 s per step from 2k to 16k). 32768 tokens does not fit on either side on a 96 GB
card. Longer points need gradient checkpointing, which the memory requires; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
is needed at 16k.

## How to reproduce

```bash
bash competition/olala/run.sh
```

One RTX PRO 6000, one process per side. It runs the base commit (`HALO_OLALA_PATCHES=0`, the remote fallbacks) and the
submission (`HALO_OLALA_PATCHES=1`) in one job on a fixed token batch and prints a `REFERENCE_RESULT` line for each.
`python competition/olala/sweep.py` walks the points.

## What it builds on

nothing

## Limits

32768 tokens is not measured — it exceeds the card on both sides. The 2k–8k points sit near 6.2–7.8x because under
gradient checkpointing the expert path falls back to `F.grouped_mm`: the padded path's per-expert width depends on the
batch and the compiled scan is not reproducible across a recompute, so a guard keeps it out there. A step at a sequence
length not seen before carries a one-off compile of the scan, which the benchmark's discarded warm-up steps absorb.
The change is numerically faithful but not bit-exact: the batched GEMM reorders the fp32 reductions.

## Acknowledgment

- Rules read and accepted by: @Just1truc, 2026-12-01
