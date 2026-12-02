"""Restricted byte-level BPE plan and an experimental CUDA batch encoder. No tokenizer fallback is implicit."""

import json
import re

import numpy as np
import torch
from tokenizers.pre_tokenizers import ByteLevel


class ByteBPEPlan:
    """Keep the tokenizer's own pre-tokenizer on CPU and expose its merge table for a device encoder.

    Accepts optional NFC normalization and literal, non-stripping added tokens. Post-processing is omitted:
    the contract is add_special_tokens=False, padding=False, truncation=False.
    """

    def __init__(self, tokenizer):
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("GPU BPE requires a Hugging Face fast tokenizer.")
        spec = json.loads(backend.to_str())
        model = spec["model"]
        unsupported = (
            model.get("type") != "BPE"
            or (spec.get("normalizer") or {}).get("type") not in (None, "NFC")
            or model.get("dropout") not in (None, 0)
            or any(
                model.get(key)
                for key in ("byte_fallback", "ignore_merges", "continuing_subword_prefix", "end_of_word_suffix")
            )
            or model.get("unk_token") is not None
            or getattr(tokenizer, "split_special_tokens", False)
        )
        if unsupported:
            raise ValueError("GPU BPE supports deterministic byte-level BPE with optional NFC and no unknown tokens.")
        pretok = spec.get("pre_tokenizer") or {}
        stages = pretok.get("pretokenizers", []) if pretok.get("type") == "Sequence" else [pretok]
        if (
            not stages
            or stages[-1].get("type") != "ByteLevel"
            or stages[-1].get("add_prefix_space")
            or any(stage.get("type") != "Split" for stage in stages[:-1])
        ):
            raise ValueError("GPU BPE requires optional Split stages followed by ByteLevel without add_prefix_space.")
        self.vocab = model["vocab"]
        if not set(ByteLevel.alphabet()).issubset(self.vocab):
            raise ValueError("GPU BPE requires all 256 byte symbols in its vocabulary.")
        if any(not isinstance(value, int) or value < 0 or value >= 2**31 for value in self.vocab.values()):
            raise ValueError("GPU BPE token ids must fit nonnegative int32.")
        self.added = {}
        for token in spec.get("added_tokens", []):
            if not token["content"] or any(
                token.get(key) for key in ("normalized", "single_word", "lstrip", "rstrip")
            ):
                raise ValueError("GPU BPE requires nonempty literal added tokens without normalization or stripping.")
            if not 0 <= token["id"] < 2**31:
                raise ValueError("GPU BPE added token ids must fit nonnegative int32.")
            self.added[token["content"]] = token["id"]
        self.added_pattern = (
            re.compile("|".join(re.escape(text) for text in sorted(self.added, key=lambda text: (-len(text), text))))
            if self.added
            else None
        )
        self.pre_tokenizer = backend.pre_tokenizer
        self.normalizer = backend.normalizer
        merges = model["merges"]
        size = 1 << max(1, (2 * len(merges)).bit_length())
        self.keys = np.full(size, -1, dtype=np.int64)
        self.ranks = np.full(size, np.iinfo(np.int32).max, dtype=np.int32)
        self.merged = np.zeros(size, dtype=np.int32)
        for rank, merge in enumerate(merges):
            left, right = merge.split(" ") if isinstance(merge, str) else merge
            left_id, right_id = self.vocab[left], self.vocab[right]
            key = (left_id << 32) | right_id
            slot = ((left_id * 2654435761) ^ (right_id * 2246822519)) & (size - 1)
            while self.keys[slot] != -1:
                if self.keys[slot] == key:
                    raise ValueError("GPU BPE does not accept duplicate merge pairs.")
                slot = (slot + 1) & (size - 1)
            self.keys[slot], self.ranks[slot], self.merged[slot] = key, rank, self.vocab[left + right]

    def split(self, text: str) -> list[list[int]]:
        """Byte-symbol ids per piece, preserving added tokens and pre-tokenizer boundaries."""
        pieces = []

        def append_text(fragment):
            if self.normalizer is not None:
                fragment = self.normalizer.normalize_str(fragment)
            pieces.extend(
                [self.vocab[symbol] for symbol in piece] for piece, _ in self.pre_tokenizer.pre_tokenize_str(fragment)
            )

        offset = 0
        if self.added_pattern is not None:
            for match in self.added_pattern.finditer(text):
                append_text(text[offset : match.start()])
                pieces.append([self.added[match.group()]])
                offset = match.end()
        append_text(text[offset:])
        return pieces


class CudaByteBPEEncoder:
    """Callable batch encoder. CPU splitting, transfers, CUDA merges and CPU reconstruction are all in each call.

    Kept out of the default offline bake until correctness and end-to-end performance have been measured on CUDA.
    A piece over the warmed limit raises instead of changing its BPE boundaries.
    """

    def __init__(self, tokenizer, *, max_piece_bytes: int = 4096, pieces_per_launch: int = 1024):
        # Optional CUDA implementation: importing the CPU plan must not initialize Triton.
        from halo.kernels.byte_bpe import ByteBPEKernel  # noqa: PLC0415

        if pieces_per_launch < 1:
            raise ValueError("pieces_per_launch must be positive.")
        self.plan = ByteBPEPlan(tokenizer)
        self.kernel = ByteBPEKernel(self.plan.keys, self.plan.ranks, self.plan.merged, max_piece_bytes=max_piece_bytes)
        self.pieces_per_launch = pieces_per_launch

    def __call__(self, texts: list[str]) -> list[list[int]]:
        documents = [self.plan.split(text) for text in texts]
        buckets = {}
        for document, pieces in enumerate(documents):
            for piece_index, piece in enumerate(pieces):
                if len(piece) > self.kernel.max_piece_bytes:
                    raise ValueError(
                        f"BPE piece has {len(piece)} bytes, above warmed limit {self.kernel.max_piece_bytes}."
                    )
                if len(piece) > 1:
                    width = max(32, 1 << (len(piece) - 1).bit_length())
                    buckets.setdefault(width, []).append((document, piece_index, piece))
        for width, bucket in buckets.items():
            for start in range(0, len(bucket), self.pieces_per_launch):
                group = bucket[start : start + self.pieces_per_launch]
                ids = np.zeros((len(group), width), dtype=np.int32)
                lengths = np.empty(len(group), dtype=np.int32)
                for index, (_, _, piece) in enumerate(group):
                    ids[index, : len(piece)] = piece
                    lengths[index] = len(piece)
                output, output_lengths = self.kernel.merge(
                    torch.as_tensor(ids, device=self.kernel.device),
                    torch.as_tensor(lengths, device=self.kernel.device),
                )
                output, output_lengths = output.cpu().tolist(), output_lengths.cpu().tolist()
                for index, (document, piece_index, _) in enumerate(group):
                    documents[document][piece_index] = output[index][: output_lengths[index]]
        return [[token for piece in pieces for token in piece] for pieces in documents]
