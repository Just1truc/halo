# Tokenization bench bench-20261204-133954

## Steps (name exit-code)
```
env 0
ruff_check 0
ruff_format 0
pytest_conventions 0
pytest_data_model_loading 1
```

## Preflight
```
== preflight
Fri Dec  4 13:39:54 UTC 2026
Linux gpu 7.0.0-44-generic #44-Ubuntu SMP PREEMPT_DYNAMIC Fri Nov  6 02:38:04 UTC 2026 x86_64 GNU/Linux
repo /home/ostentatoire/halo-private  head 32de385d1bf51c899e0bcec9a29ba50f8d2b7ab7  base 2ffbfc15639dc288163214618e17a2e76d63c1fa
 M competition/SUBMISSION.md
 M competition/submission.yaml
--- cpus: 16
               total        used        free      shared  buff/cache   available
Mem:              29           3           5           0          21          26
Swap:              7           0           7
Filesystem                         Size  Used Avail Use% Mounted on
/dev/mapper/ubuntu--vg-ubuntu--lv  914G  525G  351G  60% /
name, driver_version, memory.used [MiB], memory.total [MiB], utilization.gpu [%]
NVIDIA GeForce RTX 5060 Ti, 595.99.02, 2 MiB, 16311 MiB, 0 %
pid, used_gpu_memory [MiB]
candidate.patch applied:  3 files changed, 9 insertions(+), 4 deletions(-)
candidate tree: HEAD = 32de385d, patched=1
trees: /home/ostentatoire/halo-scratch/trees/20261204-133954/{base,candidate} + /home/ostentatoire/halo-private (head)
image public.ecr.aws/whitecircle/halo:blackwell-1.3.0 sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c
```

## Kit row (measure only, warm-up excluded)

| tree | runs | rate mean | min | max | digests |
|---|---|---|---|---|---|
| head | 3 | 6,021,498 | 6,013,034 | 6,030,848 | 492a3649e34a |
| candidate | 3 | 13,585,786 | 13,448,263 | 13,722,549 | 492a3649e34a |
| base | 3 | 3,497,866 | 3,453,537 | 3,569,429 | 492a3649e34a |

unit: text-tokens/s
- head: 1.721x base, token ids identical to base: True
- candidate: 3.884x base, token ids identical to base: True
- base: 1.000x base, token ids identical to base: True

