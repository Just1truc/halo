"""Experimental byte-level BPE: one program per pre-tokenized piece, ordered by merge rank then position."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_pieces(IDS, LENGTHS, KEYS, RANKS, MERGED, OUT, OUT_LENGTHS, TABLE_MASK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    positions = tl.arange(0, BLOCK)
    count = tl.load(LENGTHS + row)
    tokens = tl.load(IDS + row * BLOCK + positions)
    running = count > 1
    while running:
        right = tl.gather(tokens, tl.minimum(positions + 1, BLOCK - 1), axis=0)
        left64 = tokens.to(tl.int64)
        right64 = right.to(tl.int64)
        pair = (left64 << 32) | right64
        slot = ((left64 * 2654435761) ^ (right64 * 2246822519)) & TABLE_MASK
        active = positions < count - 1
        ranks = tl.full((BLOCK,), 2147483647, tl.int32)
        replacements = tl.full((BLOCK,), 0, tl.int32)
        while tl.sum(active.to(tl.int32), axis=0) > 0:
            key = tl.load(KEYS + slot, mask=active, other=-1)
            found = active & (key == pair)
            ranks = tl.where(found, tl.load(RANKS + slot, mask=found, other=2147483647), ranks)
            replacements = tl.where(found, tl.load(MERGED + slot, mask=found, other=0), replacements)
            active = active & (key != -1) & ~found
            slot = (slot + 1) & TABLE_MASK
        best_rank = tl.min(ranks, axis=0)
        if best_rank == 2147483647:
            running = False
        else:
            best_position = tl.min(tl.where(ranks == best_rank, positions, 2147483647), axis=0)
            tokens = tl.where(positions == best_position, replacements, tokens)
            source = tl.minimum(positions + (positions > best_position).to(tl.int32), BLOCK - 1)
            tokens = tl.gather(tokens, source, axis=0)
            count -= 1
            running = count > 1
    tl.store(OUT + row * BLOCK + positions, tokens)
    tl.store(OUT_LENGTHS + row, count)


class ByteBPEKernel:
    """Device tables and precompiled piece widths. Construction includes compilation and device synchronization."""

    def __init__(self, keys, ranks, merged, *, max_piece_bytes: int = 4096):
        if not torch.cuda.is_available():
            raise RuntimeError("GPU BPE requires a CUDA device; no CPU fallback is provided.")
        if max_piece_bytes < 32 or max_piece_bytes & (max_piece_bytes - 1):
            raise ValueError("max_piece_bytes must be a power of two, at least 32.")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.keys = torch.as_tensor(keys, device=self.device)
        self.ranks = torch.as_tensor(ranks, device=self.device)
        self.merged = torch.as_tensor(merged, device=self.device)
        self.max_piece_bytes = max_piece_bytes
        for exponent in range(5, max_piece_bytes.bit_length()):
            width = 1 << exponent
            # A two-symbol piece exercises the merge loop at every compiled width.
            ids = torch.zeros((1, width), dtype=torch.int32, device=self.device)
            lengths = torch.full((1,), 2, dtype=torch.int32, device=self.device)
            self.merge(ids, lengths)
        torch.cuda.synchronize(self.device)

    def merge(self, ids: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Merge padded int32 pieces on the current device; callers bucket widths before launching."""
        width = ids.shape[1]
        if width < 32 or width > self.max_piece_bytes or width & (width - 1):
            raise ValueError("Piece width was not included in the kernel warmup.")
        output = torch.empty_like(ids)
        output_lengths = torch.empty_like(lengths)
        _merge_pieces[(ids.shape[0],)](
            ids,
            lengths,
            self.keys,
            self.ranks,
            self.merged,
            output,
            output_lengths,
            TABLE_MASK=self.keys.numel() - 1,
            BLOCK=width,
            num_warps=4,
        )
        return output, output_lengths
