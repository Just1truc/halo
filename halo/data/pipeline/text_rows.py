"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus, and the
raw-text block processor a threaded map runs where the C encoder serves the tokenizer."""

import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast
from transformers.tokenization_utils_base import TruncationStrategy
from transformers.utils import PaddingStrategy

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.chunk_cached_bpe import ChunkCachedBpe, find_chunk_cached_bpe, int32_ids
from halo.data.pipeline.map_cache_key import tokenizer_cache_identity
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)

# The types ``datasets`` gives these columns when a map returns them as lists, so both text paths store one schema.
_TOKEN_ROWS_SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _text_id_cap(max_length: int, eos_id: int | None, truncate: bool) -> int | None:
    """The most ids a document keeps before its EOS, which the ``max_length`` budget counts; None without a cap."""
    if not truncate:
        return None
    return max_length - 1 if eos_id is not None else max_length


def _budgeted_text_ids(ids: list[int], max_length: int, eos_id: int | None, truncate: bool) -> list[int]:
    """A document's ids within the ``max_length`` budget, the EOS counted in it, then the EOS."""
    cap = _text_id_cap(max_length, eos_id, truncate)
    if cap is not None and len(ids) > cap:
        ids = ids[:cap]
    if eos_id is not None:
        ids = ids + [eos_id]
    return ids


def _budgeted_rows(
    ids: np.ndarray, counts: np.ndarray, max_length: int, eos_id: int | None, truncate: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Each document's int32 ``ids`` (``counts`` of them per document, in order) within the budget
    :func:`_budgeted_text_ids` applies, the documents without ids left out: the rows' ids and int32 offsets."""
    cap = _text_id_cap(max_length, eos_id, truncate)
    kept = counts[counts > 0]
    if cap is not None and kept.max(initial=0) > cap:
        starts = np.cumsum(kept) - kept
        kept = np.minimum(kept, cap)
        ids = ids[np.arange(kept.sum()) + np.repeat(starts - (np.cumsum(kept) - kept), kept)]
    if eos_id is not None:
        ids = np.insert(ids, np.cumsum(kept), eos_id)
        kept = kept + 1
    offsets = np.zeros(len(kept) + 1, np.int32)
    np.cumsum(kept, out=offsets[1:])
    return ids, offsets


def _token_rows_table(ids: np.ndarray, offsets: np.ndarray) -> pa.Table:
    """Rows of int32 ``ids`` cut at int32 ``offsets`` as ``input_ids`` with an all-ones ``attention_mask`` at the
    Arrow types the writer infers for those columns from lists, built from one buffer so neither this nor the writer
    converts an id to a Python int."""
    offsets = pa.array(offsets)
    ids = pa.array(ids.astype(np.int32, copy=False))
    mask = pa.array(np.ones(len(ids), np.int8))
    return pa.Table.from_arrays(
        [pa.ListArray.from_arrays(offsets, ids), pa.ListArray.from_arrays(offsets, mask)],
        schema=_TOKEN_ROWS_SCHEMA,
    )


def _uses_stock_fast_encode(tokenizer: Any) -> bool:
    """A fast tokenizer whose call reaches the backend through transformers' own encode, unchanged by its class."""
    cls = type(tokenizer)
    return (
        isinstance(tokenizer, PreTrainedTokenizerFast)
        and cls.__call__ is PreTrainedTokenizerBase.__call__
        and cls._encode_plus is PreTrainedTokenizerFast._encode_plus
    )


def _sync_special_tokens(tokenizer: PreTrainedTokenizerFast) -> None:
    """The backend's special-token mode set as the tokenizer's call sets it, which the chunk cache is built for."""
    backend = tokenizer.backend_tokenizer
    if backend.encode_special_tokens != tokenizer.split_special_tokens:
        backend.encode_special_tokens = tokenizer.split_special_tokens


def _set_untruncated_backend(tokenizer: PreTrainedTokenizerFast) -> None:
    """The backend state an untruncated, unpadded call of the tokenizer sets."""
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.DO_NOT_PAD,
        truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
        max_length=None,
        stride=0,
        pad_to_multiple_of=None,
        padding_side=None,
    )
    _sync_special_tokens(tokenizer)


def _encode_documents(tokenizer: Any, texts: list[str]) -> list[bytes]:
    """``tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]`` as :func:`int32_ids` bytes. A
    stock fast tokenizer encodes through its backend's ``encode_batch_fast``, which skips the character offsets nothing
    here reads, after setting the backend state that call sets, or through the chunk cache
    (:func:`find_chunk_cached_bpe`) where its backend qualifies; any other tokenizer, the gigatoken proxy included,
    takes its own call."""
    if not _uses_stock_fast_encode(tokenizer):
        return list(map(int32_ids, tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]))
    _set_untruncated_backend(tokenizer)
    chunk_cached = find_chunk_cached_bpe(tokenizer)
    if chunk_cached is not None:
        return chunk_cached.encode(texts)
    backend = tokenizer.backend_tokenizer
    return [int32_ids(encoding.ids) for encoding in backend.encode_batch_fast(texts, add_special_tokens=False)]


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], pa.Table]:
    """Batched raw-text map emitting, in order, as one Arrow table, only the row path's rows that
    :func:`~halo.data.pipeline.rejected_rows.is_valid_example` keeps (on these all-ones rows, the non-empty ones), so
    the split needs no filter pass."""
    eos_id = tokenizer.eos_token_id if append_eos else None
    if _uses_stock_fast_encode(tokenizer):
        # Built in the process that forks the map's workers, so each inherits the compiled encoder and its tables.
        _sync_special_tokens(tokenizer)
        find_chunk_cached_bpe(tokenizer)

    def process_batch(batch: dict[str, Any]) -> pa.Table:
        # A missing text column has the same outcome as a missing field in every row.
        texts = [text for text in batch.get(text_field, ()) if isinstance(text, str) and text]
        encoded = _encode_documents(tokenizer, texts) if texts else []
        counts = np.fromiter(map(len, encoded), np.int64, len(encoded)) // 4
        return _token_rows_table(
            *_budgeted_rows(np.frombuffer(b"".join(encoded), np.int32), counts, max_length, eos_id, truncate)
        )

    return process_batch


# The chunk caches a block processor encodes with, by the tokenizer identity its cache key holds.
_block_encoders: dict[str, ChunkCachedBpe] = {}


def _encode_text_block(
    table: pa.Table,
    threads: int,
    block_rows: int,
    *,
    encoder: str,
    text_field: str,
    max_length: int,
    eos_id: int | None,
    truncate: bool,
) -> pa.Table:
    column = table.column(text_field) if text_field in table.column_names else None
    # A row holding no str has the same outcome as an empty text.
    if column is None or not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return _token_rows_table(np.zeros(0, np.int32), np.zeros(1, np.int32))
    cap = _text_id_cap(max_length, eos_id, truncate)
    return _token_rows_table(*_block_encoders[encoder].encode_column(column, cap, eos_id, threads, block_rows))


def build_text_block_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[pa.Table, int, int], pa.Table] | None:
    """The rows :func:`build_text_batch_processor` makes, from a table of the source's Arrow rows, which the C chunk
    cache encodes in blocks of the given rows on the given threads, holding no GIL; None where it does not serve the
    tokenizer. The processor names the tokenizer as a map's cache key reads it, from the serialization the encoder was
    built from."""
    if not _uses_stock_fast_encode(tokenizer):
        return None
    _set_untruncated_backend(tokenizer)
    chunk_cached = find_chunk_cached_bpe(tokenizer)
    content_sig = chunk_cached.native_content_sig if chunk_cached is not None else None
    identity = tokenizer_cache_identity(tokenizer, content_sig) if content_sig is not None else None
    if identity is None:
        return None
    _block_encoders[identity] = chunk_cached
    return functools.partial(
        _encode_text_block,
        encoder=identity,
        text_field=text_field,
        max_length=max_length,
        eos_id=tokenizer.eos_token_id if append_eos else None,
        truncate=truncate,
    )


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Row map for raw-text (pretraining) documents: a trailing EOS per document so packing keeps boundaries, the typed
    rejection row for empty text. ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split``
    keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id if append_eos else None

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return build_rejection_row()
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        ids = _budgeted_text_ids(ids, max_length, eos_id, truncate)
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row
