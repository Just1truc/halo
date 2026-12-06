// The chunk-cached encoder of halo/data/pipeline/chunk_cached_bpe.py in C, compiled when a map first encodes with it
// (native_chunk_bpe.py). It cuts each text into chunks, reads cached chunk ids, and splits a chunk it has not seen with
// a backtracking program compiled from the pre-tokenizer's regex, then runs the BPE model on each new piece. Classes
// hold ASCII characters as masks and other characters as Python teaches them; a chunk holding one it has not been
// taught, or that the program leaves unsplit, is left out of a text's ids and handed back with its position.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------------------------------------------
// A map from byte strings to int32 id runs, with open addressing. Each entry is one run of an int32 arena, its key
// length, then its ids, then its key bytes, so a hit reads its slot and one place in the arena; ncb_trim empties a
// table past its entry limit, between batches only.

typedef struct {
    uint64_t hash;  // 0 marks an empty slot
    uint32_t at, ids_len;  // where the entry starts in the arena, and its id count
} slot_t;

typedef struct {
    slot_t *slots;
    size_t cap, used, limit;
    int32_t *arena;
    size_t arena_len, arena_cap;
} table_t;

static uint64_t hash_bytes(const char *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ n;
    while (n >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        h = (h ^ v) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
        p += 8;
        n -= 8;
    }
    uint64_t v = 0;
    memcpy(&v, p, n);
    h = (h ^ v) * 0x94D049BB133111EBULL;
    h ^= h >> 29;
    return h | 1;
}

static const int32_t *slot_ids(const table_t *t, const slot_t *s) { return t->arena + s->at + 1; }

static int table_init(table_t *t, size_t limit) {
    memset(t, 0, sizeof *t);
    t->cap = 1 << 16;
    t->limit = limit;
    t->slots = calloc(t->cap, sizeof(slot_t));
    t->arena_cap = 1 << 18;
    t->arena = malloc(t->arena_cap * sizeof(int32_t));
    return t->slots && t->arena ? 0 : -1;
}

static void table_clear(table_t *t) {
    memset(t->slots, 0, t->cap * sizeof(slot_t));
    t->used = t->arena_len = 0;
}

static slot_t *table_find(const table_t *t, const char *k, size_t n, uint64_t h) {
    size_t m = t->cap - 1, i = h & m;
    for (;;) {
        slot_t *s = &t->slots[i];
        if (!s->hash) return s;
        if (s->hash == h) {
            const int32_t *entry = t->arena + s->at;
            if ((size_t)entry[0] == n && !memcmp(entry + 1 + s->ids_len, k, n)) return s;
        }
        i = (i + 1) & m;
    }
}

static int table_grow(table_t *t) {
    size_t old = t->cap;
    slot_t *previous = t->slots, *slots = calloc(old * 2, sizeof(slot_t));
    if (!slots) return -1;
    t->cap = old * 2;
    t->slots = slots;
    for (size_t i = 0; i < old; i++) {
        if (!previous[i].hash) continue;
        size_t m = t->cap - 1, j = previous[i].hash & m;
        while (t->slots[j].hash) j = (j + 1) & m;
        t->slots[j] = previous[i];
    }
    free(previous);
    return 0;
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    x *= 0xC4CEB9FE1A85EC53ULL;
    x ^= x >> 33;
    return x;
}

static int reserve(void **buffer, size_t *cap, size_t need, size_t unit) {
    if (need <= *cap) return 0;
    size_t grown = *cap;
    while (grown < need) grown <<= 1;
    void *moved = realloc(*buffer, grown * unit);
    if (!moved) return -1;
    *buffer = moved;
    *cap = grown;
    return 0;
}

// The slot holding k, inserted with ids when absent; NULL when memory runs out.
static slot_t *table_put(table_t *t, const char *k, size_t n, const int32_t *ids, size_t m) {
    if ((t->used + 1) * 2 > t->cap && table_grow(t)) return NULL;
    uint64_t h = hash_bytes(k, n);
    slot_t *s = table_find(t, k, n, h);
    if (s->hash) return s;
    size_t need = t->arena_len + 1 + m + (n + 3) / 4;
    if (need > UINT32_MAX || reserve((void **)&t->arena, &t->arena_cap, need, sizeof(int32_t))) return NULL;
    int32_t *entry = t->arena + t->arena_len;
    entry[0] = (int32_t)n;
    memcpy(entry + 1, ids, m * sizeof(int32_t));
    memcpy(entry + 1 + m, k, n);
    s->hash = h;
    s->at = (uint32_t)t->arena_len;
    s->ids_len = (uint32_t)m;
    t->arena_len = need;
    t->used++;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// The pre-tokenizer regex on UTF-8 text: a backtracking program whose instructions are (op, a, b) triples.
// CLASS k: the next character is in class k. SPLIT a b: run a, and b on failure. JMP a. MATCH. LOOKNOT k: the next
// character is absent or outside class k. LOOK k: the next character is in class k. An ASCII character's classes are
// 128-bit masks; any other character's are one 64-bit mask per character, learned from Python.

enum { OP_CLASS, OP_SPLIT, OP_JMP, OP_MATCH, OP_LOOKNOT, OP_LOOK };

// Pieces of one chunk at most, and bytes of one piece the BPE runs on; a longer chunk or piece goes to Python.
#define MAX_PIECES 512
#define MAX_PIECE_BYTES 512

// A program step that met a character no class mask holds yet.
#define UNKNOWN_CHARACTER (-3)

typedef struct {
    uint32_t cp;  // 0 marks an empty slot: NUL is ASCII and never stored
    uint64_t mask;
} char_classes_t;

typedef struct {
    uint64_t key;
    int32_t rank, id;  // rank -1 marks an empty slot
} merge_t;

typedef struct {
    table_t chunks, pieces, vocab;
    int32_t *code;
    uint64_t *classes;
    char_classes_t *chars;
    size_t chars_cap, chars_used;
    int32_t *backtrack;
    size_t backtrack_cap;
    int32_t *scratch;
    size_t scratch_cap;
    merge_t *merges;  // (left id, right id) -> rank and merged id, open addressing
    size_t merge_cap;
    int32_t byte_ids[256];
    int ignore_merges;
    // Whitespace code points past ASCII, which str.isspace accepts; ASCII ones are a mask.
    uint32_t *spaces;
    size_t nspaces;
    uint64_t ascii_spaces[2];
} encoder_t;

// The code point at s[p] of valid UTF-8, and its width in bytes.
static uint32_t decode(const unsigned char *s, size_t p, size_t *width) {
    unsigned char c = s[p];
    if (c < 0x80) {
        *width = 1;
        return c;
    }
    if (c < 0xE0) {
        *width = 2;
        return ((uint32_t)(c & 0x1F) << 6) | (s[p + 1] & 0x3F);
    }
    if (c < 0xF0) {
        *width = 3;
        return ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[p + 1] & 0x3F) << 6) | (s[p + 2] & 0x3F);
    }
    *width = 4;
    return ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[p + 1] & 0x3F) << 12) | ((uint32_t)(s[p + 2] & 0x3F) << 6) |
           (s[p + 3] & 0x3F);
}

// The code point that ends just before s[i] (i > 0) of valid UTF-8.
static uint32_t last_char(const unsigned char *s, size_t i) {
    size_t p = i - 1, width;
    while (p && (s[p] & 0xC0) == 0x80) p--;
    return decode(s, p, &width);
}

static size_t char_slot(const encoder_t *e, uint32_t cp) {
    size_t m = e->chars_cap - 1, i = mix64(cp) & m;
    while (e->chars[i].cp && e->chars[i].cp != cp) i = (i + 1) & m;
    return i;
}

// Whether the character at s[p] (p < n) is in class k: 1 or 0, UNKNOWN_CHARACTER when Python has not taught it.
static int in_class(const encoder_t *e, int32_t k, const unsigned char *s, size_t p, size_t *width) {
    uint32_t cp = decode(s, p, width);
    if (cp < 128) return (e->classes[2 * k + (cp >> 6)] >> (cp & 63)) & 1;
    size_t slot = char_slot(e, cp);
    if (!e->chars[slot].cp) return UNKNOWN_CHARACTER;
    return (e->chars[slot].mask >> k) & 1;
}

// The end of the first match at pos, leftmost-first as the backtracking engines take it; -1 when none matches,
// UNKNOWN_CHARACTER when a step met a character no mask holds.
static long program_match(encoder_t *e, const unsigned char *s, size_t n, size_t pos) {
    size_t depth = 0, p = pos, width;
    int32_t pc = 0;
    int hit;
    for (;;) {
        const int32_t *ins = e->code + 3 * pc;
        switch (ins[0]) {
            case OP_CLASS:
                if (p < n) {
                    if ((hit = in_class(e, ins[1], s, p, &width)) == UNKNOWN_CHARACTER) return UNKNOWN_CHARACTER;
                    if (hit) {
                        p += width;
                        pc++;
                        continue;
                    }
                }
                break;
            case OP_SPLIT:
                if (reserve((void **)&e->backtrack, &e->backtrack_cap, depth + 2, sizeof(int32_t))) return -2;
                e->backtrack[depth++] = ins[2];
                e->backtrack[depth++] = (int32_t)p;
                pc = ins[1];
                continue;
            case OP_JMP:
                pc = ins[1];
                continue;
            case OP_MATCH:
                return (long)p;
            case OP_LOOKNOT:
            case OP_LOOK:
                hit = p < n ? in_class(e, ins[1], s, p, &width) : 0;
                if (hit == UNKNOWN_CHARACTER) return UNKNOWN_CHARACTER;
                if (hit == (ins[0] == OP_LOOK)) {
                    pc++;
                    continue;
                }
                break;
        }
        if (!depth) return -1;
        p = (size_t)e->backtrack[--depth];
        pc = e->backtrack[--depth];
    }
}

// The end of each piece of a chunk, its isolated split; -1 when a run is left unmatched or the split is long,
// UNKNOWN_CHARACTER when the chunk holds a character no mask holds.
static long split_chunk(encoder_t *e, const unsigned char *s, size_t n, uint32_t *ends) {
    size_t pos = 0, k = 0;
    while (pos < n) {
        long end = program_match(e, s, n, pos);
        if (end == UNKNOWN_CHARACTER) return UNKNOWN_CHARACTER;
        if (end <= (long)pos || k == MAX_PIECES) return -1;
        ends[k++] = (uint32_t)end;
        pos = (size_t)end;
    }
    return (long)k;
}

// ---------------------------------------------------------------------------------------------------------------
// BPE: a word in the vocabulary is its own id when merges are ignored; otherwise the lowest-ranked adjacent pair is
// merged, the leftmost on a tie, until no pair merges.

static size_t merge_slot(const encoder_t *e, uint64_t key) {
    size_t m = e->merge_cap - 1, i = mix64(key) & m;
    while (e->merges[i].rank >= 0 && e->merges[i].key != key) i = (i + 1) & m;
    return i;
}

static uint64_t pair_key(int32_t left, int32_t right) { return ((uint64_t)(uint32_t)left << 32) | (uint32_t)right; }

static size_t bpe_word(encoder_t *e, const unsigned char *w, size_t n, int32_t *out) {
    if (e->ignore_merges) {
        slot_t *s = table_find(&e->vocab, (const char *)w, n, hash_bytes((const char *)w, n));
        if (s->hash) {
            out[0] = slot_ids(&e->vocab, s)[0];
            return 1;
        }
    }
    size_t k = n;
    for (size_t i = 0; i < n; i++) out[i] = e->byte_ids[w[i]];
    for (;;) {
        int32_t best = INT32_MAX, merged = 0;
        size_t at = 0;
        for (size_t i = 0; i + 1 < k; i++) {
            const merge_t *pair = &e->merges[merge_slot(e, pair_key(out[i], out[i + 1]))];
            if (pair->rank >= 0 && pair->rank < best) {
                best = pair->rank;
                merged = pair->id;
                at = i;
            }
        }
        if (best == INT32_MAX) return k;
        out[at] = merged;
        memmove(out + at + 1, out + at + 2, (k - at - 2) * sizeof(int32_t));
        k--;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The vocabulary and merges from the tokenizer's JSON: an object of token -> id, and a list of "left right" strings
// or of [left, right] pairs, whose tokens are ByteLevel characters; byte_of maps such a code point back to its byte
// (-1: not a ByteLevel character).

static long json_string(const char *s, size_t n, size_t *pos, const int16_t *byte_of, unsigned char *out, size_t cap,
                        long *split_at) {
    size_t i = *pos, k = 0;
    if (i >= n || s[i] != '"') return -1;
    i++;
    *split_at = -1;
    while (i < n && s[i] != '"') {
        uint32_t cp;
        unsigned char c = (unsigned char)s[i];
        if (c == '\\') {
            if (i + 1 >= n) return -1;
            char x = s[i + 1];
            i += 2;
            if (x == 'u') {
                if (i + 4 > n) return -1;
                cp = (uint32_t)strtoul((char[5]){s[i], s[i + 1], s[i + 2], s[i + 3], 0}, NULL, 16);
                i += 4;
            } else {
                cp = x == 'n' ? '\n' : x == 't' ? '\t' : x == 'r' ? '\r' : x == 'b' ? '\b' : x == 'f' ? '\f' : (unsigned char)x;
            }
        } else if (c < 0x80) {
            cp = c;
            i++;
        } else if (c < 0xE0) {
            cp = ((uint32_t)(c & 0x1F) << 6) | (s[i + 1] & 0x3F);
            i += 2;
        } else if (c < 0xF0) {
            cp = ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            i += 3;
        } else {
            return -1;
        }
        if (cp == ' ') {
            *split_at = (long)k;
            continue;
        }
        if (cp >= 512 || byte_of[cp] < 0 || k == cap) return -1;
        out[k++] = (unsigned char)byte_of[cp];
    }
    if (i >= n) return -1;
    *pos = i + 1;
    return (long)k;
}

static int32_t vocab_id(const encoder_t *e, const unsigned char *k, size_t n) {
    slot_t *s = table_find(&e->vocab, (const char *)k, n, hash_bytes((const char *)k, n));
    return s->hash ? slot_ids(&e->vocab, s)[0] : -1;
}

static int add_vocab(encoder_t *e, const char *s, size_t n, const int16_t *byte_of) {
    size_t i = 0;
    unsigned char *key = malloc(n);
    while (i < n && s[i] != '{') i++;
    for (i++; key && i < n;) {
        while (i < n && (s[i] == ' ' || s[i] == ',' || s[i] == '\n')) i++;
        if (i < n && s[i] == '}') {
            free(key);
            return 0;
        }
        long split_at, len = json_string(s, n, &i, byte_of, key, n, &split_at);
        if (len <= 0 || split_at >= 0) break;  // a raw space is no ByteLevel character
        while (i < n && (s[i] == ' ' || s[i] == ':')) i++;
        int64_t id = 0;
        size_t digits = i;
        while (i < n && s[i] >= '0' && s[i] <= '9' && id <= INT32_MAX) id = id * 10 + (s[i++] - '0');
        if (i == digits || id > INT32_MAX) break;
        int32_t value = (int32_t)id;
        if (!table_put(&e->vocab, (const char *)key, (size_t)len, &value, 1)) break;
    }
    free(key);
    return -1;
}

static int add_merges(encoder_t *e, const char *s, size_t n, const int16_t *byte_of) {
    size_t i = 0;
    long rank = 0;
    unsigned char left[MAX_PIECE_BYTES * 2], right[MAX_PIECE_BYTES];
    while (i < n && s[i] != '[') i++;
    for (i++; i < n;) {
        while (i < n && (s[i] == ' ' || s[i] == ',' || s[i] == '\n')) i++;
        if (i >= n) return -1;
        if (s[i] == ']') return 0;
        long nl, nr, split_at, unused;
        if (s[i] == '[') {
            i++;
            nl = json_string(s, n, &i, byte_of, left, MAX_PIECE_BYTES, &unused);
            while (i < n && (s[i] == ' ' || s[i] == ',')) i++;
            nr = json_string(s, n, &i, byte_of, right, MAX_PIECE_BYTES, &unused);
            while (i < n && s[i] != ']') i++;
            i++;
        } else {
            long all = json_string(s, n, &i, byte_of, left, MAX_PIECE_BYTES * 2, &split_at);
            if (all < 0 || split_at < 0) return -1;
            nl = split_at;
            nr = all - split_at;
            memcpy(right, left + nl, (size_t)nr);
        }
        if (nl <= 0 || nr <= 0 || nl + nr > MAX_PIECE_BYTES * 2) return -1;
        int32_t a = vocab_id(e, left, (size_t)nl), b = vocab_id(e, right, (size_t)nr);
        memcpy(left + nl, right, (size_t)nr);
        int32_t merged = vocab_id(e, left, (size_t)(nl + nr));
        if (a < 0 || b < 0 || merged < 0) return -1;
        merge_t *pair = &e->merges[merge_slot(e, pair_key(a, b))];
        if (pair->rank < 0) {  // a repeated pair keeps its first rank
            pair->key = pair_key(a, b);
            pair->rank = (int32_t)rank;
            pair->id = merged;
        }
        rank++;
    }
    return -1;
}

// ---------------------------------------------------------------------------------------------------------------
// The exported API, called through ctypes.

static int is_space(const encoder_t *e, uint32_t cp) {
    if (cp < 128) return (e->ascii_spaces[cp >> 6] >> (cp & 63)) & 1;
    for (size_t i = 0; i < e->nspaces; i++)
        if (e->spaces[i] == cp) return 1;
    return 0;
}

static void table_free(table_t *t) {
    free(t->slots);
    free(t->arena);
}

static void encoder_free(encoder_t *e) {
    table_free(&e->chunks);
    table_free(&e->pieces);
    table_free(&e->vocab);
    free(e->code);
    free(e->classes);
    free(e->chars);
    free(e->spaces);
    free(e->backtrack);
    free(e->scratch);
    free(e->merges);
    free(e);
}

// code: ncode (op, a, b) triples; classes: nclasses pairs of 64-bit masks; spaces: every code point str.isspace takes;
// json: the tokenizer's JSON, whose model vocabulary object starts at vocab_at and merges list at merges_at, with
// nvocab tokens and at most nmerges merges; byte_of: 512 entries mapping a ByteLevel code point to its byte. Returns
// NULL when a table cannot be built.
encoder_t *ncb_new(const int32_t *code, long ncode, const uint64_t *classes, long nclasses, const uint32_t *spaces,
                   long nspaces, const char *json, long json_len, long vocab_at, long nvocab, long merges_at,
                   long nmerges, const int16_t *byte_of, int ignore_merges, long cache_limit) {
    encoder_t *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    if (table_init(&e->chunks, (size_t)cache_limit) || table_init(&e->pieces, (size_t)cache_limit) ||
        table_init(&e->vocab, (size_t)nvocab))
        goto fail;
    e->code = malloc((size_t)ncode * 3 * sizeof(int32_t));
    e->classes = malloc((size_t)nclasses * 2 * sizeof(uint64_t));
    e->spaces = malloc(((size_t)nspaces + 1) * sizeof(uint32_t));
    e->backtrack_cap = 1 << 10;
    e->backtrack = malloc(e->backtrack_cap * sizeof(int32_t));
    e->scratch_cap = 1 << 12;
    e->scratch = malloc(e->scratch_cap * sizeof(int32_t));
    e->chars_cap = 1 << 12;
    e->chars = calloc(e->chars_cap, sizeof(char_classes_t));
    if (!e->code || !e->classes || !e->spaces || !e->backtrack || !e->scratch || !e->chars) goto fail;
    memcpy(e->code, code, (size_t)ncode * 3 * sizeof(int32_t));
    memcpy(e->classes, classes, (size_t)nclasses * 2 * sizeof(uint64_t));
    for (long i = 0; i < nspaces; i++) {
        if (spaces[i] < 128) e->ascii_spaces[spaces[i] >> 6] |= 1ULL << (spaces[i] & 63);
        else e->spaces[e->nspaces++] = spaces[i];
    }
    while (e->vocab.cap < (size_t)nvocab * 2 + 2)
        if (table_grow(&e->vocab)) goto fail;
    if (add_vocab(e, json + vocab_at, (size_t)(json_len - vocab_at), byte_of)) goto fail;
    for (int b = 0; b < 256; b++) {
        unsigned char c = (unsigned char)b;
        if ((e->byte_ids[b] = vocab_id(e, &c, 1)) < 0) goto fail;
    }
    e->merge_cap = 1;
    while (e->merge_cap < (size_t)nmerges * 2 + 2) e->merge_cap <<= 1;
    e->merges = malloc(e->merge_cap * sizeof(merge_t));
    if (!e->merges) goto fail;
    for (size_t i = 0; i < e->merge_cap; i++) e->merges[i].rank = -1;
    if (add_merges(e, json + merges_at, (size_t)(json_len - merges_at), byte_of)) goto fail;
    e->ignore_merges = ignore_merges;
    return e;
fail:
    encoder_free(e);
    return NULL;
}

// The piece ends of one text, as the program splits it; -1 when a run is left unmatched, UNKNOWN_CHARACTER when it
// holds a character no mask holds.
long ncb_split(encoder_t *e, const char *s, size_t n, uint32_t *ends) {
    return split_chunk(e, (const unsigned char *)s, n, ends);
}

// Teaches the class masks of n characters past ASCII (bit k: in class k); -1 when memory runs out.
int ncb_add_chars(encoder_t *e, const uint32_t *cps, const uint64_t *masks, long n) {
    for (long i = 0; i < n; i++) {
        if ((e->chars_used + 1) * 2 > e->chars_cap) {
            size_t old = e->chars_cap;
            char_classes_t *previous = e->chars, *grown = calloc(old * 2, sizeof(char_classes_t));
            if (!grown) return -1;
            e->chars = grown;
            e->chars_cap = old * 2;
            for (size_t j = 0; j < old; j++)
                if (previous[j].cp) e->chars[char_slot(e, previous[j].cp)] = previous[j];
            free(previous);
        }
        size_t slot = char_slot(e, cps[i]);
        if (!e->chars[slot].cp) e->chars_used++;
        e->chars[slot].cp = cps[i];
        e->chars[slot].mask = masks[i];
    }
    return 0;
}

// The BPE ids of one raw-byte word, at most n of them.
long ncb_bpe(encoder_t *e, const char *w, size_t n, int32_t *out) {
    return n && n <= MAX_PIECE_BYTES ? (long)bpe_word(e, (const unsigned char *)w, n, out) : -1;
}

// Empties a cache that has reached its entry limit; called once before each batch.
void ncb_trim(encoder_t *e) {
    if (e->chunks.used >= e->chunks.limit) table_clear(&e->chunks);
    if (e->pieces.used >= e->pieces.limit) table_clear(&e->pieces);
}

int ncb_put_chunk(encoder_t *e, const char *k, size_t n, const int32_t *ids, size_t m) {
    return table_put(&e->chunks, k, n, ids, m) ? 0 : -1;
}

// A chunk's cached slot, building it from the program and the BPE; NULL when Python must encode it.
static slot_t *chunk_slot(encoder_t *e, const char *k, size_t n, uint64_t h) {
    slot_t *s = table_find(&e->chunks, k, n, h);
    if (s->hash) return s;
    uint32_t ends[MAX_PIECES];
    long npieces = split_chunk(e, (const unsigned char *)k, n, ends);
    if (npieces < 0 || reserve((void **)&e->scratch, &e->scratch_cap, n, sizeof(int32_t))) return NULL;
    size_t written = 0, begin = 0;
    for (long q = 0; q < npieces; q++) {
        size_t len = ends[q] - begin;
        slot_t *p = table_find(&e->pieces, k + begin, len, hash_bytes(k + begin, len));
        if (!p->hash) {
            int32_t ids[MAX_PIECE_BYTES];
            if (len > MAX_PIECE_BYTES) return NULL;
            size_t m = bpe_word(e, (const unsigned char *)k + begin, len, ids);
            if (!(p = table_put(&e->pieces, k + begin, len, ids, m))) return NULL;
        }
        memcpy(e->scratch + written, slot_ids(&e->pieces, p), p->ids_len * sizeof(int32_t));
        written += p->ids_len;
        begin = ends[q];
    }
    return table_put(&e->chunks, k, n, e->scratch, written);
}

// The next place at or past *from where a text of n bytes is cut: before a space that follows a non-space; n when none.
static size_t next_cut(const encoder_t *e, const unsigned char *s, size_t n, size_t *from) {
    for (;;) {
        const unsigned char *space = *from < n ? memchr(s + *from, ' ', n - *from) : NULL;
        if (!space) return *from = n;
        size_t i = (size_t)(space - s);
        *from = i + 1;
        if (i && !is_space(e, last_char(s, i))) return i;
    }
}

// Chunks looked up together, so the slots and entries of a block load while the block before it is copied.
#define BLOCK 32

// One pass over texts, a UTF-8 blob cut at offsets[ntexts + 1], cutting each before every space that follows a
// non-space; a text with skip set is passed over. It writes each text's ids to out and their count to lengths, and
// for each chunk Python must encode records a (text, position in the text's ids, start, length) quadruple in
// requests, its ids left out; *nrequests gets their count, which may pass requests_cap. Returns the ids written, -2
// when out is full.
long ncb_batch(encoder_t *e, const char *blob, const int64_t *offsets, long ntexts, const uint8_t *skip, int32_t *out,
               size_t out_cap, int64_t *lengths, uint32_t *requests, size_t requests_cap, int64_t *nrequests) {
    size_t written = 0, nreq = 0;
    for (long t = 0; t < ntexts; t++) {
        size_t base = (size_t)offsets[t], n = (size_t)(offsets[t + 1] - offsets[t]), before = written;
        if (skip[t]) {
            lengths[t] = 0;
            continue;
        }
        const unsigned char *s = (const unsigned char *)blob + base;
        size_t start = 0, from = 0;
        int ended = 0;
        while (!ended) {
            size_t begins[BLOCK], lens[BLOCK], count = 0;
            uint64_t hashes[BLOCK];
            while (count < BLOCK && !ended) {
                size_t i = next_cut(e, s, n, &from);
                ended = i == n;
                if (i > start) {
                    begins[count] = start;
                    lens[count++] = i - start;
                }
                start = i;
            }
            size_t mask = e->chunks.cap - 1;
            for (size_t j = 0; j < count; j++) {
                hashes[j] = hash_bytes((const char *)s + begins[j], lens[j]);
                __builtin_prefetch(&e->chunks.slots[hashes[j] & mask]);
            }
            for (size_t j = 0; j < count; j++) {
                const slot_t *slot = &e->chunks.slots[hashes[j] & mask];
                if (slot->hash) __builtin_prefetch(e->chunks.arena + slot->at);
            }
            for (size_t j = 0; j < count; j++) {
                slot_t *slot = chunk_slot(e, blob + base + begins[j], lens[j], hashes[j]);
                if (!slot) {
                    if (nreq < requests_cap) {
                        uint32_t *r = requests + 4 * nreq;
                        r[0] = (uint32_t)t;
                        r[1] = (uint32_t)(written - before);
                        r[2] = (uint32_t)begins[j];
                        r[3] = (uint32_t)lens[j];
                    }
                    nreq++;
                } else {
                    if (written + slot->ids_len > out_cap) return -2;
                    memcpy(out + written, slot_ids(&e->chunks, slot), slot->ids_len * sizeof(int32_t));
                    written += slot->ids_len;
                }
            }
        }
        lengths[t] = (int64_t)(written - before);
    }
    *nrequests = (int64_t)nreq;
    return (long)written;
}
