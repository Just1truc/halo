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
chunk scan becomes `halo/kernels/mamba3_mimo.py`, a hand-written Triton kernel. A single `[0, S]` `cu_seqlens` is
dropped before the call so no `tolist` device sync enters the graph, and the single-document offsets are built with
`arange` rather than a host tensor. Both patches are gated on `HALO_OLALA_PATCHES` (default on).

### The chunk scan

Compiling the remote fallback collapses its per-chunk launches, but its call still costs 2.38 ms on an RTX PRO 6000,
and the first kernel written against it was 3.40 ms: the q/k bias, the q/k rotary and the MIMO projection of v ran
eager, and the rotary alone writes four `(S, R, H, N)` fp32 temporaries per tensor before a kernel sees anything.
`_mamba3_rotate` only rotates the column pairs `(i, i + N/2)` for `i < 32` of an `N = 128` head and passes every other
column through, so all of that fits in the tiles.

The kernel takes the mixer's raw projections — the group-1 q/k at `(S, R, 1, N)`, the pre-projection v, the
pre-sigmoid `trap` — and applies the per-head bias, the rotary, the MIMO projection of v and the output head
projection in registers. Three passes cover the scan:

- one program per (chunk, head) walks the chunk's `L*R` rows, builds the causal weight
  `w[t, s] = exp(cs_t - cs_s) (gam_s + dlt_next_s [s < t])` per tile from the per-row `cs`, `gam` and `dlt_next`, and
  accumulates the chunk's state contribution `push = sum_s w_end[s] (k[s] ⊗ v[s])` with `k` biased and rotated on the
  fly;
- one descended pass per (head, state tile) carries the SSM state, `h_in[c] = exp(cs_last[c-1]) h_in[c-1] + push[c-1]`;
- one program per (chunk, head) computes the intra-chunk output `(W ∘ (Q K^T)) V`, the off-diagonal
  `exp(cs) (Q h_in^T)` and the head projection `y = sum_r (o + D v) silu(z · MIMO_Z) MIMO_Out`, tiled so that no
  `(L, L, R, R)` score tensor is ever materialized.

The result is deterministic by construction — no atomics, one reduction order, fp32 `ieee` dots. On a real captured
call from the loaded model:

| scan call | ms | vs the reference segment |
|---|---:|---:|
| remote reference segment, eager | 7.530 | — |
| remote reference segment, compiled | 2.412 | 0.32x |
| remote fallback, compiled (what the scan was) | 2.378 | 0.32x |
| fused Triton kernel | **1.685** | **0.22x** |

The forward is `4.07e-07` relative to the reference segment, under the kit's `1e-6` floor, and two consecutive
forwards on identical inputs are bit-equal.

The kernel's backward is the vectorised scan the remote reference is bit-identical to, compiled. Eager, that adjoint
swallowed the whole gain (the 1024-token step ran 846 ms against 604 ms with it compiled), so compiling it is the
default and `HALO_OLALA_MAMBA3_BWD_COMPILED=0` is the way back to the bit-exact eager recompute.

The kernel stays out of a checkpointed run. A checkpointed layer forwards twice, and the kernel's adjoint materializes
an `(C, H, L, L, R, R)` tensor whose size grows with the sequence, so a recomputed forward keeps the compiled
fallback and its bounded adjoint. That is why the points above 1024 tokens move with the step's shape and not with the
kernel; they were re-measured on the same instance to confirm no regression.

The rows, token IDs and losses are unchanged: the first-step loss on identical weights and token IDs agrees to 0.6%
(0.072835 against 0.073266), inside the reference kit's 1% floor, and the expert path's forward is bit-identical to the
loop it replaces.

## Result

Measured on one RTX PRO 6000 (96 GB), the base commit and the submission in one job per point on the same fixed token
batch, Halo's fused `AdamWBF16`, median of 5 timed steps after 2 discarded warm-up steps:

| point | base | submission | ratio | submission |
|---|---:|---:|---:|---:|
| 1024 tokens, batch 1, no checkpointing | 5684 ms | **599 ms** | **9.49x** | **1709 tok/s** |
| 1024 tokens, batch 16 | 33848 ms | 11305 ms | 2.99x | 1449 tok/s |
| 2048 tokens, batch 1 | 11812 ms | 1934 ms | 6.11x | 1059 tok/s |
| 2048 tokens, batch 8 | 38297 ms | 11413 ms | 3.36x | 1436 tok/s |
| 4096 tokens, batch 1 | 19280 ms | 2975 ms | 6.48x | 1377 tok/s |
| 4096 tokens, batch 4 | 49025 ms | 12024 ms | 4.08x | 1363 tok/s |
| 8192 tokens, batch 1 | 43666 ms | 8885 ms | 4.91x | 922 tok/s |
| 8192 tokens, batch 2 | 71781 ms | 12870 ms | 5.58x | 1273 tok/s |
| 16384 tokens, batch 1 (largest that fits) | 124314 ms | 16108 ms | 7.72x | 1017 tok/s |

These are the required points: sequence lengths 1k, 2k, 4k, 8k and 16k, each at batch 1 and at the largest batch that
fits (16, 8, 4, 2 and 1). Sequence 32768 does not fit the 96 GB card on either side, so it has no point. Every point
above 1024 tokens runs with gradient checkpointing on, which the memory requires; the 1024 batch-1 point runs without.
Geometric mean over the nine points: **5.29x**. The ratio runs from 2.99x (1k at batch 16, where the base finally
fills the GPU) to 9.49x (1k at batch 1, where the fused Triton scan runs); the batch-1 ratio rises with length because
the base's eager fp32 scan degrades super-linearly (11.8 → 19.3 → 43.7 → 124.3 s per step from 2k to 16k).
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is needed at 16k.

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

32768 tokens is not measured — it exceeds the card on both sides (the base also fails 16384 at batch 2, and the
submission does too), which is why the largest batch at 16384 is 1. The points above 1024 tokens are held to
2.99–7.72x because under gradient checkpointing the expert path falls back to `F.grouped_mm` and the scan to the
compiled fallback: the padded path's per-expert width depends on the batch, and the fused scan's adjoint materializes a
per-chunk score tensor whose size grows with the sequence, so a guard keeps both out of a recomputed forward. That path
is the one the base commit's submissions already had, and it alternates between two step times at the longer points —
its median at 8192 (8885 ms) and 16384 (16108 ms) carries a spread its stable base does not. A step at a sequence length
not seen before carries a one-off compile — Triton for the kernel, `torch.compile` for the fallback — which the
benchmark's discarded warm-up steps absorb. The change is numerically faithful but not bit-exact: the batched GEMM and
the kernel's `ieee` dots reorder the fp32 reductions.

## Acknowledgment

- Rules read and accepted by: @Just1truc, 2026-12-01
