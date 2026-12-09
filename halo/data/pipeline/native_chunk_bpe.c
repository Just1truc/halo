// The chunk-cached encoder of halo/data/pipeline/chunk_cached_bpe.py in C, compiled when a map first encodes with it
// (native_chunk_bpe.py): it cuts texts into chunks, reads cached chunk ids, splits a new chunk with a backtracking
// program compiled from the pre-tokenizer's regex and runs the BPE model on each new piece. A chunk holding a
// character Python has not taught, or that the program leaves unsplit, is handed back. Clones, one per thread, share
// the encoder's tables, taught characters and cache of chunks and pieces.

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------------------------------------------
// A map from byte strings to int32 id runs, with open addressing. Each entry is one run of an int32 arena, its key
// length, then its ids, then its key bytes, so a hit reads its slot and one place in the arena; encode_block empties a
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

// Chunks and ids are a few bytes long, so these read them in fixed-size loads the compiler inlines, where a library
// call would cost more than the work.
static uint64_t load8(const char *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static uint32_t load4(const char *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

// The n < 8 bytes at p, each one read: two overlapping words from 4 bytes, the first, middle and last below.
static uint64_t load_short(const char *p, size_t n) {
    if (n >= 4) return load4(p) | (uint64_t)load4(p + n - 4) << 32;
    if (!n) return 0;
    const unsigned char *u = (const unsigned char *)p;
    return u[0] | (uint64_t)u[n >> 1] << 8 | (uint64_t)u[n - 1] << 16;
}

static uint64_t hash_bytes(const char *p, size_t n) {
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ n;
    while (n >= 8) {
        h = (h ^ load8(p)) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
        p += 8;
        n -= 8;
    }
    h = (h ^ load_short(p, n)) * 0x94D049BB133111EBULL;
    h ^= h >> 29;
    return h | 1;
}

// Whether the n bytes at a and b are equal.
static int same_bytes(const char *a, const char *b, size_t n) {
    if (n < 8) return load_short(a, n) == load_short(b, n);
    if (n <= 16) return load8(a) == load8(b) && load8(a + n - 8) == load8(b + n - 8);
    return !memcmp(a, b, n);
}

static void copy_ids(int32_t *out, const int32_t *ids, size_t m) {
    if (m > 8) {
        memcpy(out, ids, m * sizeof(int32_t));
        return;
    }
    for (size_t i = 0; i < m; i++) out[i] = ids[i];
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
            if ((size_t)entry[0] == n && same_bytes((const char *)(entry + 1 + s->ids_len), k, n)) return s;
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

// The slot holding k, of hash h, inserted with ids when absent; NULL when memory runs out.
static slot_t *table_put(table_t *t, const char *k, size_t n, uint64_t h, const int32_t *ids, size_t m) {
    if ((t->used + 1) * 2 > t->cap && table_grow(t)) return NULL;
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
// The chunk cache an encoder and its clones share across threads, insert-only and lock-free, so a chunk one thread
// encodes is a hit in every other. A slot holds 0 or an entry's address under the top 16 bits of its hash; an entry,
// written whole before a compare-and-swap publishes it, stays in place until the encoder is freed. Past its entry
// limit, or once its arena is spent, it takes no more, and each clone caches new chunks in a table of its own.

#define SHARED_KEY_MAX 256        // a longer chunk goes to the clone's own table
#define SHARED_GRAB (1 << 16)     // arena bytes a clone takes at once
#define SHARED_ENTRY_BYTES 64     // arena bytes per entry of the limit
#define SHARED_COUNT_STEP 1024    // entries a clone adds before it adds them to the table's count, which every thread
                                  // reads: one write per entry would bounce its cache line between cores
#define SHARED_PROBES 64          // slots an entry may sit past its own, so the count's lag cannot fill the table
#define PIECE_SALT 0x6A09E667F3BCC908ULL  // flips a piece's hash, even so it stays odd: a piece never reads the
                                          // entry of a chunk of the same bytes, whose ids the program may cut apart
#define ADDRESS_MASK ((1ULL << 48) - 1)

typedef struct {
    uint64_t hash;
    uint32_t key_len, ids_len;
    int32_t ids[];  // then the key's bytes
} shared_entry_t;

typedef struct {
    uint64_t *slots;
    size_t mask, limit, used;  // used is read and written atomically
    char *arena;
    size_t arena_cap, arena_used;  // arena_used is read and written atomically
} shared_t;

static shared_t *shared_new(size_t limit) {
    shared_t *sh = calloc(1, sizeof *sh);
    if (!sh) return NULL;
    size_t cap = 1;
    while (cap < limit * 2 + 2) cap <<= 1;
    sh->mask = cap - 1;
    sh->limit = limit;
    sh->slots = calloc(cap, sizeof(uint64_t));
    sh->arena_cap = limit * SHARED_ENTRY_BYTES;
    sh->arena = malloc(sh->arena_cap);  // its pages are touched as entries fill it
    if (sh->slots && sh->arena) return sh;
    free(sh->slots);
    free(sh->arena);
    free(sh);
    return NULL;
}

static void shared_free(shared_t *sh) {
    if (!sh) return;
    free(sh->slots);
    free(sh->arena);
    free(sh);
}

static const char *entry_key(const shared_entry_t *en) { return (const char *)(en->ids + en->ids_len); }

// The entry a slot value v holds when it is the key's of n bytes at k with hash h, else NULL.
static const shared_entry_t *entry_of(uint64_t v, const char *k, size_t n, uint64_t h) {
    if (!v || (v >> 48) != (h >> 48)) return NULL;
    const shared_entry_t *en = (const shared_entry_t *)(uintptr_t)(v & ADDRESS_MASK);
    return en->hash == h && en->key_len == n && same_bytes(entry_key(en), k, n) ? en : NULL;
}

static const shared_entry_t *shared_find(const shared_t *sh, const char *k, size_t n, uint64_t h) {
    for (size_t probe = 0, i = h & sh->mask; probe < SHARED_PROBES; probe++, i = (i + 1) & sh->mask) {
        uint64_t v = __atomic_load_n(&sh->slots[i], __ATOMIC_ACQUIRE);
        if (!v) return NULL;
        const shared_entry_t *en = entry_of(v, k, n, h);
        if (en) return en;
    }
    return NULL;
}

// ---------------------------------------------------------------------------------------------------------------
// The pre-tokenizer regex on UTF-8 text: a backtracking program whose instructions are (op, a, b) triples.
// CLASS k: the next character is in class k. SPLIT a b: run a, and b on failure. JMP a. MATCH. LOOKNOT k: the next
// character is absent or outside class k. LOOK k: the next character is in class k. An ASCII character's classes are
// 128-bit masks; any other character's are one 64-bit mask, named by its one-byte id once its block is taught.

enum { OP_CLASS, OP_SPLIT, OP_JMP, OP_MATCH, OP_LOOKNOT, OP_LOOK };

// Pieces of one chunk at most, and bytes of one piece the BPE runs on; a longer chunk or piece goes to Python.
#define MAX_PIECES 512
#define MAX_PIECE_BYTES 512

// A program step that met a character no mask is taught for.
#define UNKNOWN_CHARACTER (-3)

// Code points up to U+10FFFF, taught in blocks of 256, and the masks their one-byte ids name.
#define CHARS 0x110000
#define MASKS 256

typedef struct {
    uint64_t key;
    int32_t rank, id;  // rank -1 marks an empty slot
} merge_t;

typedef struct {
    table_t chunks, pieces, vocab;
    int32_t *code;
    uint64_t *classes;
    // A taught character's mask is char_masks[char_ids[cp]], id 0 naming none; char_ids holds a block once
    // block_taught marks it, which every clone reads.
    uint8_t *block_taught, *char_ids;
    uint64_t *char_masks;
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
    int clone;  // the tables above the caches belong to the encoder this was cloned from
    shared_t *shared;  // the root's, which its clones share
    char *grab_at, *grab_end;  // what is left of the arena bytes this encoder took
    size_t uncounted;          // entries this encoder put in the shared table and has not added to its count
} encoder_t;

// Caches a chunk in the shared table, unless it is long or the table takes no more: the entry, another thread's when
// it cached the same chunk first, or NULL.
static const shared_entry_t *shared_put(encoder_t *e, const char *k, size_t n, uint64_t h, const int32_t *ids,
                                        size_t m) {
    shared_t *sh = e->shared;
    if (n > SHARED_KEY_MAX || __atomic_load_n(&sh->used, __ATOMIC_RELAXED) >= sh->limit) return NULL;
    size_t size = (sizeof(shared_entry_t) + m * sizeof(int32_t) + n + 7) & ~(size_t)7;
    if (size > SHARED_GRAB) return NULL;
    if ((size_t)(e->grab_end - e->grab_at) < size) {
        size_t at = __atomic_fetch_add(&sh->arena_used, SHARED_GRAB, __ATOMIC_RELAXED);
        if (at + SHARED_GRAB > sh->arena_cap) {  // spent: the count check above turns every later put away
            __atomic_store_n(&sh->used, sh->limit, __ATOMIC_RELAXED);
            return NULL;
        }
        e->grab_at = sh->arena + at;
        e->grab_end = e->grab_at + SHARED_GRAB;
    }
    shared_entry_t *en = (shared_entry_t *)e->grab_at;
    if ((uintptr_t)en & ~ADDRESS_MASK) return NULL;
    e->grab_at += size;
    en->hash = h;
    en->key_len = (uint32_t)n;
    en->ids_len = (uint32_t)m;
    memcpy(en->ids, ids, m * sizeof(int32_t));
    memcpy((char *)(en->ids + m), k, n);
    uint64_t entry = (h >> 48) << 48 | (uintptr_t)en;
    for (size_t probe = 0, i = h & sh->mask; probe < SHARED_PROBES; probe++, i = (i + 1) & sh->mask) {
        uint64_t v = __atomic_load_n(&sh->slots[i], __ATOMIC_ACQUIRE);
        if (!v && __atomic_compare_exchange_n(&sh->slots[i], &v, entry, 0, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
            if (++e->uncounted == SHARED_COUNT_STEP) {
                __atomic_fetch_add(&sh->used, SHARED_COUNT_STEP, __ATOMIC_RELAXED);
                e->uncounted = 0;
            }
            return en;
        }
        const shared_entry_t *other = entry_of(v, k, n, h);  // v is what the slot holds when the swap failed
        if (other) {
            e->grab_at = (char *)en;
            return other;
        }
    }
    e->grab_at = (char *)en;
    return NULL;
}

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

// Whether the character at s[p] (p < n) is in class k: 1 or 0, UNKNOWN_CHARACTER when the table gives it no mask.
static int in_class(const encoder_t *e, int32_t k, const unsigned char *s, size_t p, size_t *width) {
    uint32_t cp = decode(s, p, width);
    if (cp < 128) return (e->classes[2 * k + (cp >> 6)] >> (cp & 63)) & 1;
    if (cp >= CHARS || !__atomic_load_n(&e->block_taught[cp >> 8], __ATOMIC_ACQUIRE)) return UNKNOWN_CHARACTER;
    uint8_t id = e->char_ids[cp];
    if (!id) return UNKNOWN_CHARACTER;
    return (e->char_masks[id] >> k) & 1;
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
        const char *k = (const char *)key;
        if (!table_put(&e->vocab, k, (size_t)len, hash_bytes(k, (size_t)len), &value, 1)) break;
    }
    free(key);
    return -1;
}

#define MAX_THREADS 256
#define MERGE_GROUP 4096  // merges a thread reads at a time

// Runs fn on each of nthreads arguments laid size bytes apart at args, one thread each, the calling thread on the
// first. A thread that cannot start leaves its share to the others, which take their work from a shared counter.
static void run_parallel(void *(*fn)(void *), void *args, size_t size, long nthreads) {
    pthread_t threads[MAX_THREADS];
    long started = 0;
    for (long t = 1; t < nthreads && t < MAX_THREADS; t++)
        if (!pthread_create(&threads[started], NULL, fn, (char *)args + t * size)) started++;
    fn(args);
    for (long t = 0; t < started; t++) pthread_join(threads[t], NULL);
}

// The offset in s of merge entries 0, MERGE_GROUP, 2 * MERGE_GROUP and so on, into starts, which holds max_groups;
// returns the number of entries, -1 when the list is malformed or holds more. An entry is a ["left","right"] pair or
// a "left right" string.
static long merge_starts(const char *s, size_t n, size_t *starts, long max_groups) {
    long count = 0;
    int depth = 0;
    for (size_t i = 0; i < n; i++) {
        int entry = 0;
        if (s[i] == '"') {
            entry = depth == 1;
            if (entry && count % MERGE_GROUP == 0 && count / MERGE_GROUP < max_groups) starts[count / MERGE_GROUP] = i;
            for (i++; i < n && s[i] != '"'; i++)
                if (s[i] == '\\') i++;
        } else if (s[i] == '[') {
            entry = ++depth == 2;
            if (entry && count % MERGE_GROUP == 0 && count / MERGE_GROUP < max_groups) starts[count / MERGE_GROUP] = i;
        } else if (s[i] == ']' && --depth == 0) {
            return count;
        }
        if (entry && ++count > max_groups * MERGE_GROUP) return -1;
    }
    return -1;
}

// Reads the merge entry at s + *pos into the ids of its left and right tokens and of their join, and moves *pos past
// it; -1 when it is malformed or names a token the vocabulary lacks.
static int read_merge(const encoder_t *e, const char *s, size_t n, size_t *pos, const int16_t *byte_of,
                      int32_t ids[3]) {
    size_t i = *pos;
    unsigned char left[MAX_PIECE_BYTES * 2], right[MAX_PIECE_BYTES];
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
    ids[0] = vocab_id(e, left, (size_t)nl);
    ids[1] = vocab_id(e, right, (size_t)nr);
    memcpy(left + nl, right, (size_t)nr);
    ids[2] = vocab_id(e, left, (size_t)(nl + nr));
    *pos = i;
    return ids[0] < 0 || ids[1] < 0 || ids[2] < 0 ? -1 : 0;
}

typedef struct {
    const encoder_t *e;
    const char *s;
    size_t n;
    const int16_t *byte_of;
    const size_t *starts;
    long count, ngroups, *next;
    int32_t *ids;  // three per merge, by rank
    int *failed;
} merge_reader_t;

static void *read_merge_groups(void *arg) {
    const merge_reader_t *r = arg;
    for (long g; (g = __atomic_fetch_add(r->next, 1, __ATOMIC_RELAXED)) < r->ngroups;) {
        size_t i = r->starts[g];
        long end = (g + 1) * MERGE_GROUP < r->count ? (g + 1) * MERGE_GROUP : r->count;
        for (long k = g * MERGE_GROUP; k < end; k++) {
            while (i < r->n && (r->s[i] == ' ' || r->s[i] == ',' || r->s[i] == '\n')) i++;
            if (i >= r->n || read_merge(r->e, r->s, r->n, &i, r->byte_of, r->ids + 3 * k)) {
                __atomic_store_n(r->failed, 1, __ATOMIC_RELAXED);
                return NULL;
            }
        }
    }
    return NULL;
}

// Reads the merges list at s, of at most nmerges entries, on nthreads threads, then ranks them in list order.
static int add_merges(encoder_t *e, const char *s, size_t n, long nmerges, const int16_t *byte_of, long nthreads) {
    long max_groups = nmerges / MERGE_GROUP + 1, next = 0;
    int failed = 0;
    size_t *starts = malloc((size_t)max_groups * sizeof *starts);
    int32_t *ids = malloc((size_t)max_groups * MERGE_GROUP * 3 * sizeof *ids);
    merge_reader_t readers[MAX_THREADS];
    long count = starts && ids ? merge_starts(s, n, starts, max_groups) : -1;
    if (count < 0) {
        free(starts);
        free(ids);
        return -1;
    }
    long ngroups = (count + MERGE_GROUP - 1) / MERGE_GROUP;
    if (nthreads > ngroups) nthreads = ngroups;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    for (long t = 0; t < nthreads; t++)
        readers[t] = (merge_reader_t){e, s, n, byte_of, starts, count, ngroups, &next, ids, &failed};
    if (nthreads > 0) run_parallel(read_merge_groups, readers, sizeof *readers, nthreads);
    for (long rank = 0; !failed && rank < count; rank++) {
        const int32_t *m = ids + 3 * rank;
        merge_t *pair = &e->merges[merge_slot(e, pair_key(m[0], m[1]))];
        pair->key = pair_key(m[0], m[1]);  // a repeated pair takes its last rank, as tokenizers' merge map does
        pair->rank = (int32_t)rank;
        pair->id = m[2];
    }
    free(starts);
    free(ids);
    return failed ? -1 : 0;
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
    free(e->backtrack);
    free(e->scratch);
    if (!e->clone) {
        table_free(&e->vocab);
        free(e->code);
        free(e->classes);
        free(e->block_taught);
        free(e->char_ids);
        free(e->char_masks);
        free(e->spaces);
        free(e->merges);
        shared_free(e->shared);
    }
    free(e);
}

static int caches_init(encoder_t *e, long cache_limit) {
    e->backtrack_cap = 1 << 10;
    e->backtrack = malloc(e->backtrack_cap * sizeof(int32_t));
    e->scratch_cap = 1 << 12;
    e->scratch = malloc(e->scratch_cap * sizeof(int32_t));
    if (!e->backtrack || !e->scratch) return -1;
    return table_init(&e->chunks, (size_t)cache_limit) || table_init(&e->pieces, (size_t)cache_limit) ? -1 : 0;
}

// code: ncode (op, a, b) triples; classes: nclasses pairs of 64-bit masks; spaces: every code point str.isspace takes;
// json: the tokenizer's JSON, whose model vocabulary object starts at vocab_at and merges list at merges_at, with
// nvocab tokens and at most nmerges merges; byte_of: 512 entries mapping a ByteLevel code point to its byte;
// cache_limit: entries of each of an encoder's own caches; shared_limit: entries of the chunk cache its clones share;
// nthreads: threads that read the merges. Returns NULL when a table cannot be built.
encoder_t *ncb_new(const int32_t *code, long ncode, const uint64_t *classes, long nclasses, const uint32_t *spaces,
                   long nspaces, const char *json, long json_len, long vocab_at, long nvocab, long merges_at,
                   long nmerges, const int16_t *byte_of, int ignore_merges, long cache_limit, long shared_limit,
                   long nthreads) {
    encoder_t *e = calloc(1, sizeof *e);
    if (!e) return NULL;
    if (caches_init(e, cache_limit) || table_init(&e->vocab, (size_t)nvocab)) goto fail;
    if (!(e->shared = shared_new((size_t)shared_limit))) goto fail;
    e->code = malloc((size_t)ncode * 3 * sizeof(int32_t));
    e->classes = malloc((size_t)nclasses * 2 * sizeof(uint64_t));
    e->spaces = malloc(((size_t)nspaces + 1) * sizeof(uint32_t));
    e->block_taught = calloc(CHARS >> 8, 1);
    e->char_ids = calloc(CHARS, 1);
    e->char_masks = calloc(MASKS, sizeof(uint64_t));
    if (!e->code || !e->classes || !e->spaces || !e->block_taught || !e->char_ids || !e->char_masks) goto fail;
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
    if (add_merges(e, json + merges_at, (size_t)(json_len - merges_at), nmerges, byte_of, nthreads)) goto fail;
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

// Names masks[i] by id first + i (bit k: in class k), for the blocks taught after; ids name the same mask for good.
void ncb_set_masks(encoder_t *e, long first, const uint64_t *masks, long n) {
    for (long i = 0; i < n && first + i < MASKS; i++) e->char_masks[first + i] = masks[i];
}

// Marks marks[b], one of CHARS >> 8, for each block b not yet taught that a character of the n UTF-8 bytes at s falls
// in; a sequence cut at the end is passed over. Threads may mark one array at once.
static void mark_untaught(const encoder_t *e, const char *s, size_t n, uint8_t *marks) {
    const unsigned char *u = (const unsigned char *)s;
    for (size_t i = 0; i < n;) {
        if (i + 8 <= n && !(load8(s + i) & 0x8080808080808080ULL)) {
            i += 8;
            continue;
        }
        if (u[i] < 0xC0) {  // ASCII, or a byte inside a sequence
            i++;
            continue;
        }
        size_t width = u[i] < 0xE0 ? 2 : u[i] < 0xF0 ? 3 : 4;
        if (i + width > n) break;
        uint32_t cp = decode(u, i, &width);
        if (cp < CHARS && !__atomic_load_n(&e->block_taught[cp >> 8], __ATOMIC_RELAXED))
            __atomic_store_n(&marks[cp >> 8], 1, __ATOMIC_RELAXED);
        i += width;
    }
}

// Teaches block b, code points 256 * b to 256 * b + 255, the id of each one's mask, 0 for none. Clones encoding in
// other threads see the block whole or not at all.
void ncb_set_block(encoder_t *e, long b, const uint8_t *ids) {
    if (b < 0 || b >= CHARS >> 8) return;
    memcpy(e->char_ids + ((size_t)b << 8), ids, 256);
    __atomic_store_n(&e->block_taught[b], 1, __ATOMIC_RELEASE);
}

// An encoder that reads e's tables, which must outlive it, with caches of its own: one per thread, each used by one
// thread at a time. NULL when memory runs out.
encoder_t *ncb_clone(const encoder_t *e, long cache_limit) {
    encoder_t *c = malloc(sizeof *c);
    if (!c) return NULL;
    *c = *e;
    c->clone = 1;
    c->chunks = c->pieces = (table_t){0};
    c->backtrack = NULL;
    c->scratch = NULL;
    c->grab_at = c->grab_end = NULL;
    c->uncounted = 0;
    if (caches_init(c, cache_limit)) {
        encoder_free(c);
        return NULL;
    }
    return c;
}

// The BPE ids of one raw-byte word, at most n of them.
long ncb_bpe(encoder_t *e, const char *w, size_t n, int32_t *out) {
    return n && n <= MAX_PIECE_BYTES ? (long)bpe_word(e, (const unsigned char *)w, n, out) : -1;
}

// The ids cached for the key of n bytes at k with hash h, in the shared table or else own, the encoder's table for its
// kind; *count their number. NULL on a miss.
static const int32_t *cached_ids(const encoder_t *e, const table_t *own, const char *k, size_t n, uint64_t h,
                                 size_t *count) {
    const shared_entry_t *en = shared_find(e->shared, k, n, h);
    if (en) {
        *count = en->ids_len;
        return en->ids;
    }
    if (!own->used) return NULL;
    const slot_t *s = table_find(own, k, n, h);
    if (!s->hash) return NULL;
    *count = s->ids_len;
    return slot_ids(own, s);
}

// Caches m ids for the key, in the shared table or else own: the cached ids, *count their number; NULL when memory
// runs out.
static const int32_t *put_ids(encoder_t *e, table_t *own, const char *k, size_t n, uint64_t h, const int32_t *ids,
                              size_t m, size_t *count) {
    const shared_entry_t *en = shared_put(e, k, n, h, ids, m);
    if (en) {
        *count = en->ids_len;
        return en->ids;
    }
    const slot_t *s = table_put(own, k, n, h, ids, m);
    if (!s) return NULL;
    *count = s->ids_len;
    return slot_ids(own, s);
}

int ncb_put_chunk(encoder_t *e, const char *k, size_t n, const int32_t *ids, size_t m) {
    size_t count;
    return put_ids(e, &e->chunks, k, n, hash_bytes(k, n), ids, m, &count) ? 0 : -1;
}

// A chunk's cached ids, *count their number, building them from the program and the BPE, its pieces cached as the
// chunks are; NULL when Python must encode it.
static const int32_t *chunk_ids(encoder_t *e, const char *k, size_t n, uint64_t h, size_t *count) {
    const int32_t *cached = cached_ids(e, &e->chunks, k, n, h, count);
    if (cached) return cached;
    uint32_t ends[MAX_PIECES];
    long npieces = split_chunk(e, (const unsigned char *)k, n, ends);
    if (npieces < 0 || reserve((void **)&e->scratch, &e->scratch_cap, n, sizeof(int32_t))) return NULL;
    size_t written = 0, begin = 0;
    for (long q = 0; q < npieces; q++) {
        size_t len = ends[q] - begin, m;
        uint64_t ph = hash_bytes(k + begin, len) ^ PIECE_SALT;
        const int32_t *piece = cached_ids(e, &e->pieces, k + begin, len, ph, &m);
        if (!piece) {
            int32_t ids[MAX_PIECE_BYTES];
            if (len > MAX_PIECE_BYTES) return NULL;
            m = bpe_word(e, (const unsigned char *)k + begin, len, ids);
            if (!(piece = put_ids(e, &e->pieces, k + begin, len, ph, ids, m, &m))) return NULL;
        }
        copy_ids(e->scratch + written, piece, m);
        written += m;
        begin = ends[q];
    }
    return put_ids(e, &e->chunks, k, n, h, e->scratch, written, count);
}

// The first space at or past i in a text of n bytes, n when none; eight bytes a step, words being short.
static size_t next_space(const unsigned char *s, size_t n, size_t i) {
    for (; i + 8 <= n; i += 8) {
        uint64_t x = load8((const char *)s + i) ^ 0x2020202020202020ULL;
#if __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
        x = __builtin_bswap64(x);  // the first byte lowest, as below
#endif
        // A byte equal to a space is zero in x; the lowest flag marks the first one, a borrow raising only higher ones.
        uint64_t zero = (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
        if (zero) return i + (__builtin_ctzll(zero) >> 3);
    }
    while (i < n && s[i] != ' ') i++;
    return i;
}

// The next place at or past *from where a text of n bytes is cut: before a space that follows a non-space; n when none.
static size_t next_cut(const encoder_t *e, const unsigned char *s, size_t n, size_t *from) {
    for (;;) {
        size_t i = next_space(s, n, *from);
        if (i == n) return *from = n;
        *from = i + 1;
        if (i && !is_space(e, last_char(s, i))) return i;
    }
}

// Chunks looked up together, so the slots and entries of a block load while the block before it is copied.
#define BLOCK 32

// One pass over texts, a UTF-8 blob cut at offsets[ntexts + 1], cutting each before every space that follows a
// non-space; a text with skip set is passed over. It writes each text's ids to out, gap places after the last text's,
// and their count to lengths, and for each chunk Python must encode records a (text, position in the text's ids,
// start, length) quadruple in requests, its ids left out; *nrequests gets their count, which may pass requests_cap.
// Returns the places written, -2 when out is full.
static long encode_texts(encoder_t *e, const char *blob, const int64_t *offsets, long ntexts, const uint8_t *skip,
                         int32_t *out, size_t out_cap, size_t gap, int64_t *lengths, uint32_t *requests,
                         size_t requests_cap, int64_t *nrequests) {
    size_t written = 0, nreq = 0;
    for (long t = 0; t < ntexts; t++) {
        size_t base = (size_t)offsets[t], n = (size_t)(offsets[t + 1] - offsets[t]), before = written;
        if (written + gap > out_cap) return -2;
        if (skip[t]) {
            lengths[t] = 0;
            written += gap;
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
            const shared_t *sh = e->shared;
            for (size_t j = 0; j < count; j++) {
                hashes[j] = hash_bytes((const char *)s + begins[j], lens[j]);
                __builtin_prefetch(&sh->slots[hashes[j] & sh->mask]);
            }
            for (size_t j = 0; j < count; j++) {
                uint64_t v = __atomic_load_n(&sh->slots[hashes[j] & sh->mask], __ATOMIC_RELAXED);
                if (v) __builtin_prefetch((const void *)(uintptr_t)(v & ADDRESS_MASK));
            }
            for (size_t j = 0; j < count; j++) {
                size_t m;
                const int32_t *ids = chunk_ids(e, blob + base + begins[j], lens[j], hashes[j], &m);
                if (!ids) {
                    if (nreq < requests_cap) {
                        uint32_t *r = requests + 4 * nreq;
                        r[0] = (uint32_t)t;
                        r[1] = (uint32_t)(written - before);
                        r[2] = (uint32_t)begins[j];
                        r[3] = (uint32_t)lens[j];
                    }
                    nreq++;
                } else {
                    if (written + m > out_cap) return -2;
                    copy_ids(out + written, ids, m);
                    written += m;
                }
            }
        }
        lengths[t] = (int64_t)(written - before);
        if (written + gap > out_cap) return -2;
        written += gap;
    }
    *nrequests = (int64_t)nreq;
    return (long)written;
}

// Moves each text's ids in src, lengths[t] of them followed by gap free places, to the rows the bake writes in dst: a
// text without ids is left out, one with more than cap (when cap >= 0) keeps its first cap, and eos (when eos >= 0)
// follows each. dst may be src when the gap of 1 an eos needs is there. Writes the rows' nrows + 1 offsets and returns
// the ids kept.
static size_t pack_rows(const int32_t *src, int32_t *dst, const int64_t *lengths, long ntexts, size_t gap, long cap,
                        long eos, int32_t *row_offsets, int64_t *nrows) {
    size_t read = 0, kept = 0;
    int64_t rows = 0;
    row_offsets[0] = 0;
    for (long t = 0; t < ntexts; t++) {
        size_t n = (size_t)lengths[t], keep = cap >= 0 && n > (size_t)cap ? (size_t)cap : n;
        if (n) {
            memmove(dst + kept, src + read, keep * sizeof(int32_t));
            kept += keep;
            if (eos >= 0) dst[kept++] = (int32_t)eos;
            row_offsets[++rows] = (int32_t)kept;
        }
        read += n + gap;
    }
    *nrows = rows;
    return kept;
}

// encode_texts with out holding ntexts places more than the texts' bytes when eos >= 0, after emptying a cache past
// its entry limit. When rows is set and no chunk is left to Python, out then holds the rows pack_rows makes and
// *nrows their count; otherwise each text's ids, one after another, and *nrows is -1.
static long encode_block(encoder_t *e, const char *blob, const int64_t *offsets, long ntexts, const uint8_t *skip,
                         int32_t *out, size_t out_cap, int64_t *lengths, uint32_t *requests, size_t requests_cap,
                         int64_t *nrequests, int rows, long cap, long eos, int32_t *row_offsets, int64_t *nrows) {
    // A cache past its entry limit empties before a call only, so a slot read during one stays valid.
    if (e->chunks.used >= e->chunks.limit) table_clear(&e->chunks);
    if (e->pieces.used >= e->pieces.limit) table_clear(&e->pieces);
    size_t gap = rows && eos >= 0;
    long written = encode_texts(e, blob, offsets, ntexts, skip, out, out_cap, gap, lengths, requests, requests_cap,
                                nrequests);
    *nrows = -1;
    if (written < 0) return written;
    if (rows && !*nrequests) return (long)pack_rows(out, out, lengths, ntexts, gap, cap, eos, row_offsets, nrows);
    if (!gap) return written;
    int64_t texts_with_ids;  // the chunks left to Python go in first, so the gaps close and no row is cut yet
    return (long)pack_rows(out, out, lengths, ntexts, gap, -1, -1, row_offsets, &texts_with_ids);
}

// One block of texts for ncb_encode_blocks: encode_block's arguments, then what it returns and counts.
typedef struct {
    const char *blob;
    const int64_t *offsets;
    long ntexts;
    const uint8_t *skip;
    int rows;
    long cap, eos;
    int32_t *out;
    size_t out_cap;
    int64_t *lengths;
    uint32_t *requests;
    size_t requests_cap;
    int32_t *row_offsets;
    int64_t nrequests, nrows;
    long written;
} block_t;

typedef struct {
    encoder_t *encoder;
    block_t *blocks;
    long nblocks, *next;
    uint8_t *marks;  // set: mark the blocks not taught that the texts' characters fall in, instead of encoding
} worker_t;

static void *run_blocks(void *arg) {
    const worker_t *w = arg;
    for (long i; (i = __atomic_fetch_add(w->next, 1, __ATOMIC_RELAXED)) < w->nblocks;) {
        block_t *b = &w->blocks[i];
        if (w->marks)
            mark_untaught(w->encoder, b->blob + b->offsets[0], (size_t)(b->offsets[b->ntexts] - b->offsets[0]),
                          w->marks);
        else
            b->written = encode_block(w->encoder, b->blob, b->offsets, b->ntexts, b->skip, b->out, b->out_cap,
                                      b->lengths, b->requests, b->requests_cap, &b->nrequests, b->rows, b->cap,
                                      b->eos, b->row_offsets, &b->nrows);
    }
    return NULL;
}

// Runs nblocks blocks on one thread per encoder of encoders, distinct clones, each taking the next block left; the
// calling thread is the first. A thread that cannot start leaves its share to the others.
static void run_threads(encoder_t *const *encoders, long nthreads, block_t *blocks, long nblocks, uint8_t *marks) {
    long next = 0;
    worker_t workers[MAX_THREADS];
    if (nthreads > nblocks) nthreads = nblocks;
    if (nthreads > MAX_THREADS) nthreads = MAX_THREADS;
    for (long t = 0; t < nthreads; t++) workers[t] = (worker_t){encoders[t], blocks, nblocks, &next, marks};
    if (nthreads > 0) run_parallel(run_blocks, workers, sizeof *workers, nthreads);
}

// encode_block on each block.
void ncb_encode_blocks(encoder_t *const *encoders, long nthreads, block_t *blocks, long nblocks) {
    run_threads(encoders, nthreads, blocks, nblocks, NULL);
}

// mark_untaught over each block's texts, into marks.
void ncb_mark_untaught(encoder_t *const *encoders, long nthreads, block_t *blocks, long nblocks, uint8_t *marks) {
    run_threads(encoders, nthreads, blocks, nblocks, marks);
}

// pack_rows from texts' ids laid one after another in src to dst, which holds ntexts places more.
long ncb_pack_rows(const int32_t *src, int32_t *dst, const int64_t *lengths, long ntexts, long cap, long eos,
                   int32_t *row_offsets, int64_t *nrows) {
    return (long)pack_rows(src, dst, lengths, ntexts, 0, cap, eos, row_offsets, nrows);
}
