# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gpt-oss-20b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @Just1truc
- Branch of the public fork that holds the final code: `tokenization-native` (Just1truc/halo)

## What changed and why

Raw-text preparation (`tokenize_dataset` in `halo/data/preprocessed/tokenization.py`) tokenized one document per map
call, then ran a second full pass, a row-by-row filter, to drop the rows it had rejected.

- The text map (`halo/data/pipeline/text_rows.py`) encodes up to `text_batch_size` documents per call (default 256)
  and leaves rejected rows out of its own output by the same `is_valid_example` rule, so the split takes no filter
  pass.
- A stock fast tokenizer encodes through its backend's `encode_batch_fast`, which skips the character offsets the bake
  never reads.
- A forked map worker runs the parent's callable from its copy of the parent's memory instead of unpickling the
  tokenizer (`halo/data/pipeline/coordinated_map.py`), and each task carries the callable's cache name rather than
  its pickled bytes.
- Each batch comes back as one Arrow table built from one buffer of int32 ids: the chunk cache stores each chunk's ids
  as int32 bytes, so a text's ids are one join and no id is ever a Python int.
- A chunk the cache misses joins its pieces' cached bytes. An ASCII one, most of them, is split by the stdlib `re`
  engine on the regex with each `\p{...}` class spelled out by its ASCII members, checked against `regex` on every
  ASCII character when the encoder is built, since the stdlib engine's call costs less.
- The map's cache key hashes the serialized tokenizer as the backend writes it, less its per-call padding and
  truncation, instead of parsing and re-serializing a vocabulary of megabytes (`halo/data/pipeline/map_cache_key.py`).
- Most of what remained was the pre-tokenizer regex. `halo/data/pipeline/chunk_cached_bpe.py` cuts each text before
  every space that follows a non-space and caches the ids of each chunk in each worker: a recurring word is a dict
  lookup, and only an unseen chunk runs the regex (through the `regex` module) and the backend's BPE model.
  A text with no space after whitespace is cut by `str.split(" ")`, which cuts at the same places, and a
  piece the vocabulary holds whole is read with `token_to_id` when the model ignores merges.
- Where the host has a C compiler, the cache runs in C (`halo/data/pipeline/native_chunk_bpe.c`, driven through
  ctypes by `native_chunk_bpe.py`). The batch map compiles it with the image's `cc` in the process that forks its
  workers, so they inherit it. The pre-tokenizer regex runs there as a backtracking program compiled from the pattern's
  stdlib parse, each class a one-character `regex` that gives the ASCII characters' masks, and the BPE runs from the
  tokenizer's own vocabulary and merges. One C pass encodes a batch; a chunk holding a character the encoder has not
  been taught, or one the program leaves unsplit, goes back to the Python cache above with its place, and Python
  inserts its ids and teaches the encoder the masks of its characters, so the next chunk of them stays in C.

The chunk cache keeps the ids exact:

- A parse of the tokenizer's regex proves that no match can be empty or run from a non-space into a space. It also
  proves that the regex reads nothing behind a position and at most one character ahead. A regex that fails stays on
  `encode_batch_fast`.
- Some texts go to the backend whole: those with an added token, a run the regex leaves unmatched at a cut, or a
  character this interpreter's Unicode tables leave unassigned (the two regex engines may class it differently).
- Probe texts must match the backend at build time, or the build raises. The C encoder's program must also split
  every ASCII character and every assigned character of the probe texts in a set of contexts as `regex` does, or the
  cache stays in Python. A test checks it does around every assigned code point.
- A test checks that both engines split every assigned code point alike.
- The kit's digest of every row's `input_ids` matches the base commit's.

## Result

The reference row is `gpt-oss-20b-tokenization-cpu16`: 16 pinned CPUs, 16 map workers, 3 interleaved repeats per
side. The tokenize stage went from 4,951,300.1 to 46,231,560.6 text-tokens/s, a gain of 9.3373. The inputs and
batch-digest checks passed on every repeat. `compare.py run` measured it against `base_commit` in one HuggingFace Jobs
run on an H200 machine. `result.json` and the job log are under
`competition/results/gpt-oss-20b-tokenization-cpu16/`.

End to end, the whole packed bake (row `gpt-oss-20b-data-processing-cpu16`: load, tokenize, pack, write) went from
3,996.2 to 18,775.8 input rows/s, a gain of 4.6985, in the same H200 job against the same base. Its `result.json` and
log are under `competition/results/gpt-oss-20b-data-processing-cpu16/`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16 --root /tmp/halo-reference
```

CPU only (the row pins 16 CPUs and 16 map workers); about 2 minutes from an empty root and HF cache. Run it once in a
checkout of `base_commit` and once in this branch, each with its own `--root`: both last lines start with
`REFERENCE_RESULT` and hold the same `batch_digests_sha256`. It installs nothing: the `regex` module the cache uses is
already in the public image, as a dependency of transformers, and the C encoder compiles with the image's `gcc`.

## What it builds on

Nothing outside Halo and the libraries its image already holds.

## Limits

- Only `mode: text` preparation changes. Chat and VLM bakes keep the per-row path, and refuse a non-default
  `text_batch_size`.
- The chunk cache applies to a byte-level BPE tokenizer whose pre-tokenizer is one regex `Split` then `ByteLevel`,
  with no normalizer and no added token holding a space (gpt-oss, and the cl100k form of Llama 3). Any other tokenizer
  keeps `encode_batch_fast`.
- The cut analysis reads the regex with the standard library's internal parser (`re._parser`); a parser it cannot read
  leaves the tokenizer on `encode_batch_fast`.
- Each map worker holds its own cache, emptied when it reaches its entry limit.
- `text_batch_size: 0` restores the per-row path, filter pass included.
- The C encoder needs a C compiler on the host and compiles inside the measured stage. It hands Python the first chunk
  holding each non-ASCII character it has not been taught, and every chunk holding a character this interpreter leaves
  unassigned. A host without a compiler, or a pattern with a construct its program does not run, keeps the Python
  cache, with a one-time warning and the same ids.
- Measured on the gpt-oss row only; the other tokenization rows were not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: <!-- @github-handle, YYYY-MM-DD -->
