// Force the Hand of Fate streak finder (AMD/Zen-tuned).
//
// Finds seeds where `count` consecutive spell numbers ALL produce the effect you pick, either
//   * by casting Force the Hand of Fate directly, or
//   * by casting Gambler's Fever Dream (GFD) and having it pick Force the Hand of Fate,
// for the "no change" layout, the "1 change" layout, or both at once.  The effect can also be
// "any success" or "any outcome" (with GFD: simply GFD picking FtHoF), and the whole search can be
// inverted to find the longest runs WITHOUT the chosen effect.  Or give a custom list such as
// "clot, elder frenzy, frenzy, click frenzy" and it finds every place where consecutive spell
// numbers produce exactly that sequence.  Seeds can be all 26^5 five-letter seeds, a handful you type
// in, or a list read from a file (one per line); a short seed list is split across threads by spell range.
//
// Build (GCC/Clang), pick the line matching your CPU:
//   g++ -O3 -march=znver4 -std=c++17 -pthread seedfinder.cpp -o seedfinder   // Zen 4
//   g++ -O3 -march=znver3 -std=c++17 -pthread seedfinder.cpp -o seedfinder   // Zen 3
//   g++ -O3 -march=znver5 -std=c++17 -pthread seedfinder.cpp -o seedfinder   // Zen 5 (GCC 14+)
//   g++ -O3 -march=native -std=c++17 -pthread seedfinder.cpp -o seedfinder   // whatever this machine is
// Build (MSVC):      cl /O2 /arch:AVX2 /std:c++17 /EHsc seedfinder.cpp
//
// Tuning: LANES below is the main knob. Try 4, 6 and 8 and keep the fastest.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <cctype>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <conio.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define FORCE_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define FORCE_INLINE __forceinline
#else
#define FORCE_INLINE inline
#endif

namespace {

using i64 = long long;

#ifndef LANES
#define LANES 4        // independent RC4 states interleaved per thread (try 4/6/8)
#endif
static_assert(LANES >= 2, "LANES must be at least 2");
constexpr int    MAXKEY     = 48;  // "xxxxx/" + up to 20 digits fits easily
constexpr i64    MAX_SEEDS  = 11881376LL; // 26^5

// ---------------------------------------------------------------------------
// Hand of Fate model (from the call table). Every cast reseeds the RNG with
// "seed/spellNumber" and then consumes Math.random() calls in this order.
//
// Layout "no change":   call 1 backfire roll, call 2 X, call 3 Y, pool calls start at call 4
// Layout "1 change":    call 1 backfire roll, call 2 appearance, call 3 X, call 4 Y, pool calls start at call 5
//
// Success pool calls            Backfire pool calls
//   a  < 0.1    +storm,storm,blab   a  < 0.1    +cursed finger, elder frenzy
//   b  < 0.25   +building special   b  < 0.003  +sweet
//                (only if >= 10     c  < 0.1    pool becomes [blab]
//                 buildings owned)  d  pick
//   c  < 0.15   pool = [storm drop]
//   d  < 0.0001 +sweet
//   e  pick = pool[floor(r * size)]
//
// Success pool starts as [Frenzy, Lucky, Click Frenzy]; backfire pool as [Clot, Ruin].
//
// Gambler's Fever Dream (from the game source):
//   * GFD cast at spell count N has no backfire roll of its own: call 1 of "seed/N" is used
//     directly to choose the spell: list[floor(r * list.size())], list = spells in grimoire order
//     that are currently affordable (GFD excluded).
//   * Casting GFD raises the spell count to N+1, then the chosen spell resolves ~1s later using
//     "seed/(N+1)" WITHOUT raising the count again, with backfire chance max(normal, 50%).
//   * So a GFD->FtHoF at count N gives exactly the effect layout of "seed/(N+1)", with the
//     success test  r1 < 1 - max(0.15 + 0.15*goldenCookies, 0.5)  (r1 < 0.5 with no golden cookies).
//     A streak of consecutive GFD casts therefore starts at spell count N and runs N, N+1, ...
// ---------------------------------------------------------------------------
enum Effect : int {
    E_ANY_BACKFIRE = 0,
    E_FRENZY, E_LUCKY, E_CLICK_FRENZY, E_STORM, E_BLAB_WIN, E_BUILDING, E_STORM_DROP, E_SWEET_WIN,
    E_CLOT, E_RUIN, E_CURSED, E_ELDER, E_BLAB_FAIL, E_SWEET_FAIL,
    E_ANY_SUCCESS,      // any successful FtHoF
    E_ANY_OUTCOME,      // anything (via GFD: just "GFD picks FtHoF", success or backfire)
    E_CUSTOM,           // custom list: one effect (or alternatives / negation / wildcard) per consecutive spell
    E_COUNT
};

const char* const EFFECT_NAME[E_COUNT] = {
    "Any backfire",
    "Frenzy", "Lucky", "Click Frenzy", "Cookie Storm", "Blab (success pool)", "Building Special",
    "Storm Drop", "Free Sugar Lump (success pool)",
    "Clot", "Ruin Cookies", "Cursed Finger", "Elder Frenzy", "Blab (backfire pool)",
    "Free Sugar Lump (backfire pool)",
    "Any success",
    "Any outcome (GFD just has to pick FtHoF)",
    "Custom list of effects (you type it in)"
};
const char* const EFFECT_SLUG[E_COUNT] = {
    "AnyBackfire",
    "Frenzy", "Lucky", "ClickFrenzy", "CookieStorm", "BlabWin", "BuildingSpecial",
    "StormDrop", "SweetWin",
    "Clot", "Ruin", "CursedFinger", "ElderFrenzy", "BlabFail", "SweetFail",
    "AnySuccess", "AnyOutcome", "Custom"
};

inline bool isBackfireEffect(int e) { return e == E_ANY_BACKFIRE || (e >= E_CLOT && e <= E_SWEET_FAIL); }

enum Stage : int {
    STAGE_DIRECT = 0, STAGE_GFD_PICK = 1, STAGE_GFD_RESOLVE = 2,       // boolean: matches the single target?
    STAGE_DIRECT_ID = 3, STAGE_GFD_PICK_ID = 4, STAGE_GFD_RESOLVE_ID = 5   // outcome id (custom lists)
};

// Concrete outcome ids used by custom lists: the FtHoF effects are E_FRENZY..E_SWEET_FAIL (1..14);
// when GFD picks any other spell the outcome is that spell.  O_MIXED = the "no change" and "1 change"
// layouts disagree (only possible with changes == 2); only a wildcard matches it.
constexpr int O_CONJURE = 20, O_STRETCH = 21, O_EDIFICE = 22, O_HAGGLER = 23,
              O_PIXIES = 24, O_RESURRECT = 25, O_DIMINISH = 26, O_MIXED = 27;
// grimoire order: 0 conjure, 1 FtHoF, 2 stretch, 3 edifice, 4 haggler, 5 pixies, 6 resurrect, 7 diminish
constexpr uint8_t SPELL_OUTCOME[8] = {O_CONJURE, 0 /* FtHoF: resolves separately */, O_STRETCH, O_EDIFICE,
                                      O_HAGGLER, O_PIXIES, O_RESURRECT, O_DIMINISH};
constexpr int MAXP = 256;           // longest custom list

struct Config {
    int    target       = E_CLICK_FRENZY;
    int    changes      = 0;       // 0 = "no change" rows, 1 = "1 change" rows, 2 = both must match
    bool   has10        = true;    // own >= 10 buildings (success pool: building-special call is made)
    bool   wantBackfire = false;
    bool   invert       = false;   // look for runs WITHOUT the effect
    bool   custom       = false;   // search a custom list (see Pattern)
    bool   gfd          = false;   // cast through Gambler's Fever Dream
    int    gfdSpell[8]  = {0, 1, 2, 3, 4, 5, 6, 7};   // grimoire index of each entry of GFD's list
    int    gfdListSize  = 8;       // number of spells GFD can choose from
    int    gfdIndex     = 1;       // position of Force the Hand of Fate in that list (0-based)
    double thrDirect    = 0.85;    // direct cast succeeds if call 1 < thrDirect
    double thrGfd       = 0.5;     // GFD-cast FtHoF succeeds if call 1 < thrGfd
} cfg;                             // written once in main() before any thread starts
std::atomic<i64> g_prog{0};   // spells covered so far (all threads, all seeds)

alignas(64) uint8_t IDENT[256];
struct IdentInit { IdentInit() { for (int i = 0; i < 256; i++) IDENT[i] = (uint8_t)i; } } identInit;

// ---------------------------------------------------------------------------
// Key = seed + "/" + spell number, as raw bytes. (For keys shorter than 256
// bytes the original "smear" mixing is a no-op, so the key is just the bytes.)
// ---------------------------------------------------------------------------
struct Key {
    uint8_t b[MAXKEY];
    int len = 0;
    int prefixLen = 0;

    void setPrefix(const std::string& seed) {
        prefixLen = (int)seed.size();
        std::memcpy(b, seed.data(), seed.size());
        b[prefixLen++] = '/';
        len = prefixLen;
    }
    void setSpell(uint64_t v) {
        char tmp[24];
        int n = 0;
        do { tmp[n++] = (char)('0' + v % 10); v /= 10; } while (v);
        int p = prefixLen;
        while (n) b[p++] = (uint8_t)tmp[--n];
        len = p;
    }
};

// Repeat the key cyclically to fill 256 bytes (doubling memcpy). The key
// schedule can then index key bytes with the loop counter itself, which
// removes the per-lane wrap-around counter (fewer registers, fewer uops).
static FORCE_INLINE void expandKey(const Key& k, uint8_t* e) {
    std::memcpy(e, k.b, (size_t)k.len);
    int n = k.len;
    while (n < 256) {
        int c = std::min(n, 256 - n);
        std::memcpy(e + n, e, (size_t)c);
        n += c;
    }
}

// ---------------------------------------------------------------------------
// Continues an RC4 stream from an already-initialised (and 256-byte-discarded)
// state, and produces doubles exactly like the original SeedRandom::next().
// Each double consumes 7 bytes (8 with probability 1/16, etc.), so successive
// calls are strictly sequential.
// ---------------------------------------------------------------------------
struct Stream {
    uint8_t* S;
    unsigned i, j;

    FORCE_INLINE unsigned byte() {
        i = (i + 1) & 255u;
        unsigned t = S[i];
        j = (j + t) & 255u;
        S[i] = S[j];
        S[j] = (uint8_t)t;
        return S[(S[i] + S[j]) & 255u];
    }

    FORCE_INLINE double next() {
        uint64_t n = 0;
        for (int c = 0; c < 6; c++) n = n * 256 + byte();
        double d = 281474976710656.0;   // 2^48
        uint64_t x = 0;
        while (n < (1ULL << 52)) {
            n = (n + x) * 256;
            d *= 256;
            x = byte();
        }
        while (n >= (1ULL << 53)) {
            n /= 2;
            d /= 2;
            x >>= 1;
        }
        return (double)(n + x) / d;
    }
};

// The doubles of one spell's stream, generated lazily and cached. The "no
// change" and "1 change" layouts read the SAME stream, just offset by one
// call, so both can be evaluated from one key schedule.  v[0] is call 1.
struct Seq {
    Stream r;
    double v[16];
    int n = 0;
    FORCE_INLINE double at(int k) {
        while (n <= k) v[n++] = r.next();
        return v[k];
    }
};

// Resolve the effect for one layout. `skipped` = unused calls between the
// backfire roll and the pool calls (2 for no change, 3 for one change).
static FORCE_INLINE int layoutEffect(Seq& s, int skipped, bool backfire) {
    int c = 1 + skipped;                                        // index of the first pool call
    uint8_t pool[8];
    int n = 0;
    if (!backfire) {
        pool[n++] = E_FRENZY; pool[n++] = E_LUCKY; pool[n++] = E_CLICK_FRENZY;
        if (s.at(c++) < 0.1) { pool[n++] = E_STORM; pool[n++] = E_STORM; pool[n++] = E_BLAB_WIN; }
        if (cfg.has10 && s.at(c++) < 0.25) pool[n++] = E_BUILDING;   // call skipped when < 10 buildings
        if (s.at(c++) < 0.15) { n = 0; pool[n++] = E_STORM_DROP; }
        if (s.at(c++) < 0.0001) pool[n++] = E_SWEET_WIN;
    } else {
        pool[n++] = E_CLOT; pool[n++] = E_RUIN;
        if (s.at(c++) < 0.1) { pool[n++] = E_CURSED; pool[n++] = E_ELDER; }
        if (s.at(c++) < 0.003) pool[n++] = E_SWEET_FAIL;
        if (s.at(c++) < 0.1) { n = 0; pool[n++] = E_BLAB_FAIL; }
    }
    return pool[(int)(s.at(c) * n)];
}

static FORCE_INLINE bool layoutMatches(Seq& s, int skipped, bool backfire) {
    return layoutEffect(s, skipped, backfire) == cfg.target;
}

// Concrete effect id of a FtHoF resolving on this stream (custom lists).
static FORCE_INLINE int effectId(Stream& r, double thr) {
    Seq s{r};
    const bool backfire = !(s.at(0) < thr);
    if (cfg.changes == 0) return layoutEffect(s, 2, backfire);
    if (cfg.changes == 1) return layoutEffect(s, 3, backfire);
    const int a = layoutEffect(s, 2, backfire);
    const int b = layoutEffect(s, 3, backfire);
    return a == b ? a : O_MIXED;
}

// Does a Force the Hand of Fate resolving on this stream give the chosen effect?
// `thr`: the cast succeeds if call 1 < thr.  Early exit as soon as the backfire
// roll disagrees with the target's pool (each cast has its own freshly seeded
// stream, so not consuming the remaining calls is harmless).
// cfg.changes: 0 = no change, 1 = one change, 2 = BOTH layouts must give the effect.
static FORCE_INLINE bool matchesTarget(Stream& r, double thr) {
    if (cfg.target == E_ANY_OUTCOME) return true;
    Seq s{r};
    const bool backfire = !(s.at(0) < thr);                     // call 1 (same in both layouts)
    if (backfire != cfg.wantBackfire) return false;
    if (cfg.target == E_ANY_BACKFIRE || cfg.target == E_ANY_SUCCESS) return true;

    if (cfg.changes == 0) return layoutMatches(s, 2, backfire);
    if (cfg.changes == 1) return layoutMatches(s, 3, backfire);
    return layoutMatches(s, 2, backfire) && layoutMatches(s, 3, backfire);
}

// ---------------------------------------------------------------------------
// N independent RC4 instances: key schedule and the 256-byte discard are done
// interleaved in lock-step (this is the expensive, latency-bound part); then
// each lane runs its (short, early-exiting) chain for the requested stage.
// cls[l] = 1 if the lane satisfies the stage's predicate, else 0.
//
// Zen notes: the state (N*256 B) plus expanded keys (N*256 B) stay well inside
// the 32 KB L1D; counters are kept as 32-bit values masked with 0xFF so the
// compiler never emits partial-register (8-bit) merges, which AMD cores do
// not rename.
// ---------------------------------------------------------------------------
template <int N>
static FORCE_INLINE void classify(const Key* kb, uint8_t* cls, int stage) {
    alignas(64) uint8_t S[N][256];
    alignas(64) uint8_t KX[N][256];
    unsigned J[N];
    for (int l = 0; l < N; l++) {
        std::memcpy(S[l], IDENT, 256);
        expandKey(kb[l], KX[l]);
        J[l] = 0;
    }

    // key schedule
    for (int k = 0; k < 256; k++) {
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
        for (int l = 0; l < N; l++) {
            unsigned t = S[l][k];
            unsigned j = (J[l] + KX[l][k] + t) & 255u;
            J[l] = j;
            S[l][k] = S[l][j];
            S[l][j] = (uint8_t)t;
        }
    }

    // discard 256 bytes (i is identical for every lane); ends with i == 0
    for (int l = 0; l < N; l++) J[l] = 0;
    for (int s = 1; s <= 256; s++) {
        const unsigned i = (unsigned)s & 255u;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC unroll 8
#endif
        for (int l = 0; l < N; l++) {
            unsigned t = S[l][i];
            unsigned j = (J[l] + t) & 255u;
            J[l] = j;
            S[l][i] = S[l][j];
            S[l][j] = (uint8_t)t;
        }
    }

    // per-lane chain
    for (int l = 0; l < N; l++) {
        Stream r{S[l], 0u, J[l]};
        uint8_t v;
        switch (stage) {
            case STAGE_GFD_PICK:        v = (int)(r.next() * cfg.gfdListSize) == cfg.gfdIndex; break;
            case STAGE_GFD_RESOLVE:     v = matchesTarget(r, cfg.thrGfd); break;
            case STAGE_DIRECT_ID:       v = (uint8_t)effectId(r, cfg.thrDirect); break;
            case STAGE_GFD_PICK_ID:     v = SPELL_OUTCOME[cfg.gfdSpell[(int)(r.next() * cfg.gfdListSize)]]; break;
            case STAGE_GFD_RESOLVE_ID:  v = (uint8_t)effectId(r, cfg.thrGfd); break;
            default:                    v = matchesTarget(r, cfg.thrDirect); break;
        }
        cls[l] = v;
    }
}

// ---------------------------------------------------------------------------
// Evaluates "does spell number s hit?" for batches of spell numbers.
//   direct mode : hit(s) = FtHoF cast at count s gives the effect.
//   GFD mode    : hit(s) = GFD cast at count s picks FtHoF  AND  the FtHoF that
//                 resolves on stream s+1 gives the effect.  The pick stage is run
//                 first for all lanes; only the ~1/listSize that pass need a second
//                 key schedule (batched together).
// ---------------------------------------------------------------------------
struct Eval {
    Key ka[LANES], kb[LANES];

    void init(const std::string& seed) {
        for (auto& k : ka) k.setPrefix(seed);
        for (auto& k : kb) k.setPrefix(seed);
    }

    // sp[0..n) spell numbers, n <= W <= LANES  ->  hit[0..n)
    template <int W>
    void run(const i64* sp, int n, uint8_t* hit) {
        for (int l = 0; l < W; l++) ka[l].setSpell((uint64_t)sp[l < n ? l : n - 1]);
        uint8_t c[W];
        classify<W>(ka, c, cfg.gfd ? STAGE_GFD_PICK : STAGE_DIRECT);
        if (!cfg.gfd) {
            for (int l = 0; l < n; l++) hit[l] = c[l];
            return;
        }
        if (cfg.target == E_ANY_OUTCOME) {        // only the GFD pick matters
            for (int l = 0; l < n; l++) hit[l] = c[l];
            return;
        }
        int idx[W], m = 0;
        for (int l = 0; l < n; l++) {
            hit[l] = 0;
            if (c[l] == 1) idx[m++] = l;
        }
        if (m == 0) return;
        for (int l = 0; l < W; l++) kb[l].setSpell((uint64_t)sp[idx[l < m ? l : m - 1]] + 1);
        uint8_t d[W];
        if (m == 1)                classify<1>(kb, d, STAGE_GFD_RESOLVE);
        else if (m == 2)           classify<2>(kb, d, STAGE_GFD_RESOLVE);
        else                       classify<W>(kb, d, STAGE_GFD_RESOLVE);
        for (int l = 0; l < m; l++) hit[idx[l]] = d[l];
    }

    // Same batching, but returns the concrete outcome id of each spell number (custom lists).
    template <int W>
    void runIds(const i64* sp, int n, uint8_t* ids) {
        for (int l = 0; l < W; l++) ka[l].setSpell((uint64_t)sp[l < n ? l : n - 1]);
        uint8_t c[W];
        classify<W>(ka, c, cfg.gfd ? STAGE_GFD_PICK_ID : STAGE_DIRECT_ID);
        if (!cfg.gfd) {
            for (int l = 0; l < n; l++) ids[l] = c[l];
            return;
        }
        int idx[W], m = 0;
        for (int l = 0; l < n; l++) {
            ids[l] = c[l];
            if (c[l] == 0) idx[m++] = l;              // GFD picked FtHoF -> needs its resolution
        }
        if (m == 0) return;
        for (int l = 0; l < W; l++) kb[l].setSpell((uint64_t)sp[idx[l < m ? l : m - 1]] + 1);
        uint8_t d[W];
        if (m == 1)                classify<1>(kb, d, STAGE_GFD_RESOLVE_ID);
        else if (m == 2)           classify<2>(kb, d, STAGE_GFD_RESOLVE_ID);
        else                       classify<W>(kb, d, STAGE_GFD_RESOLVE_ID);
        for (int l = 0; l < m; l++) ids[idx[l]] = d[l];
    }
};

// ---------------------------------------------------------------------------
// Find every maximal run of >= `count` consecutive hitting spell numbers in
// [lo, hi] under one seed.
//
// Any run of length >= count must contain a probe point from the grid
// lo+count-1, lo+2*count-1, ...  so only every count-th spell is evaluated;
// neighbours are examined only when a probe hits.
// emit(length, start) is called once per maximal run.
// ---------------------------------------------------------------------------
template <class Emit>
void searchSeedRange(const std::string& seed, i64 lo, i64 hi, i64 count, i64 pa, i64 pb, Emit&& emit) {
    // Probes are the global grid lo+count-1, lo+2*count-1, ...; this call only probes grid points in
    // [pa, pb] (a slice of the range, so threads can share one seed).  A run is reported by the slice that
    // contains its FIRST grid point, so slices never duplicate or truncate a run.
    const i64 g0 = lo + count - 1;
    const i64 probeHi = std::min(pb, hi);
    Eval ev;
    ev.init(seed);

    auto hitAt = [&](i64 s) -> bool {
        uint8_t h;
        ev.run<1>(&s, 1, &h);
        return h == 1;
    };
    auto hitPair = [&](i64 a, i64 b, bool& ha, bool& hb) {
        i64 sp[2] = {a, b};
        uint8_t h[2];
        ev.run<2>(sp, 2, h);
        ha = h[0] == 1;
        hb = h[1] == 1;
    };

    i64 scanned = lo - 1;            // highest index already examined by run expansion
    i64 p = g0;                      // first probe point at or after pa
    if (pa > g0) p = g0 + ((pa - g0 + count - 1) / count) * count;

    while (p <= probeHi) {
        i64 probes[LANES];
        int n = 0;
        for (i64 q = p; n < LANES && q <= probeHi; q += count) probes[n++] = q;

        uint8_t cls[LANES];
        ev.run<LANES>(probes, n, cls);

        for (int l = 0; l < n; l++) {
            const i64 pp = probes[l];
            if (pp <= scanned) continue;                  // inside a run we already measured
            if (cls[l] != 1) continue;

            const i64 floorIdx = std::max(lo, scanned + 1);
            i64 s = pp, e = pp;
            const bool haveL = pp - 1 >= floorIdx;
            const bool haveR = pp + 1 <= hi;
            bool hl = false, hr = false;
            if (haveL && haveR) hitPair(pp - 1, pp + 1, hl, hr);
            else if (haveL)     hl = hitAt(pp - 1);
            else if (haveR)     hr = hitAt(pp + 1);

            if (hl) {
                s--;
                while (s - 1 >= floorIdx && hitAt(s - 1)) s--;
            }
            if (hr) {
                e++;
                while (e + 1 <= hi && hitAt(e + 1)) e++;
            }
            scanned = e + 1;                              // e+1 is a known miss (or past hi)
            if (e - s + 1 >= count) {
                const i64 p0 = (s <= g0) ? g0 : g0 + ((s - g0 + count - 1) / count) * count;   // first grid point in the run
                if (p0 >= pa && p0 <= pb) emit(e - s + 1, s);
            }
        }
        const i64 np = probes[n - 1] + count;
        g_prog.fetch_add(std::min(np, probeHi + 1) - p, std::memory_order_relaxed);
        p = np;
    }
}

template <class Emit>
void searchSeed(const std::string& seed, i64 lo, i64 hi, i64 count, Emit&& emit) {
    searchSeedRange(seed, lo, hi, count, lo, hi, emit);
}

// ---------------------------------------------------------------------------
// Inverted search: maximal runs of >= `count` consecutive spell numbers in
// [lo, hi] that are all NON-hits (no occurrence of the chosen effect).  A run
// of non-hits can only be certified by looking at every spell in it, so this
// is a plain sequential scan (batched LANES at a time), not the probe grid.
// ---------------------------------------------------------------------------
template <class Emit>
void searchSeedGapsRange(const std::string& seed, i64 lo, i64 hi, i64 count, i64 a, i64 b, Emit&& emit) {
    // Scans positions a..b of the range [lo, hi]; keeps going past b only to finish a run that is still
    // open.  Runs that began before a belong to the previous slice (which runs past its b to finish them).
    Eval ev;
    ev.init(seed);
    bool prevNonHit = false;
    if (a > lo) {
        i64 s = a - 1;
        uint8_t h;
        ev.run<1>(&s, 1, &h);
        prevNonHit = (h == 0);
    }
    i64 runStart = -1;               // first spell of the current non-hit run, or -1
    bool skipRun = false;            // current run started before a -> not ours
    bool stop = false;
    for (i64 base = a; base <= hi && !stop; base += LANES) {
        i64 sp[LANES];
        int n = 0;
        for (i64 q = base; n < LANES && q <= hi; q++) sp[n++] = q;
        uint8_t h[LANES];
        ev.run<LANES>(sp, n, h);
        g_prog.fetch_add(n, std::memory_order_relaxed);
        for (int l = 0; l < n; l++) {
            const i64 pos = sp[l];
            if (pos > b && runStart < 0) { stop = true; break; }
            if (h[l] == 1) {
                if (runStart >= 0) {
                    if (!skipRun && pos - runStart >= count) emit(pos - runStart, runStart);
                    runStart = -1;
                }
            } else if (runStart < 0) {
                runStart = pos;
                skipRun = (pos == a && prevNonHit);
            }
        }
    }
    if (!stop && runStart >= 0 && !skipRun && hi - runStart + 1 >= count) emit(hi - runStart + 1, runStart);
}

template <class Emit>
void searchSeedGaps(const std::string& seed, i64 lo, i64 hi, i64 count, Emit&& emit) {
    searchSeedGapsRange(seed, lo, hi, count, lo, hi, emit);
}

// ---------------------------------------------------------------------------
// Custom list search. pat.mask[k] is a bitmask over outcome ids: the spell at
// position k of the run must have an outcome whose bit is set.  Every spell in
// the range has to be evaluated anyway (the rare entries can only be located
// by looking), so this is a sequential scan, LANES spells per batch, with a
// sliding window over the last P outcomes.
// emit(P, start) is called for every start where the whole list matches.
// ---------------------------------------------------------------------------
struct Pattern {
    int len = 0;
    uint32_t mask[MAXP];
} pat;

template <class Emit>
void searchSeedPattern(const std::string& seed, i64 lo, i64 hi, Emit&& emit) {
    const int P = pat.len;
    if (hi - lo + 1 < P) return;
    Eval ev;
    ev.init(seed);
    uint8_t ring[MAXP];
    for (i64 base = lo; base <= hi; base += LANES) {
        i64 sp[LANES];
        int n = 0;
        for (i64 q = base; n < LANES && q <= hi; q++) sp[n++] = q;
        uint8_t ids[LANES];
        ev.runIds<LANES>(sp, n, ids);
        g_prog.fetch_add(n, std::memory_order_relaxed);
        for (int l = 0; l < n; l++) {
            const i64 pos = sp[l];
            ring[(pos - lo) % P] = ids[l];
            if (pos - lo + 1 < P) continue;
            const i64 start = pos - P + 1;
            bool ok = true;
            for (int j = 0; j < P; j++) {
                if (!((pat.mask[j] >> ring[(start - lo + j) % P]) & 1u)) { ok = false; break; }
            }
            if (ok) emit((i64)P, start);
        }
    }
}

// ----- parsing "clot, elder frenzy, frenzy|lucky, !click frenzy, ?" -----------------------------
inline uint32_t bitOf(int id) { return 1u << id; }

std::string normName(const std::string& s) {
    std::string out;
    bool space = false;
    for (char ch : s) {
        if (std::isspace((unsigned char)ch)) { space = !out.empty(); continue; }
        if (space) { out += ' '; space = false; }
        out += (char)std::tolower((unsigned char)ch);
    }
    return out;
}

// Returns false if the name is unknown.
bool lookupName(const std::string& name, uint32_t& m) {
    uint32_t successAll = 0, backfireAll = 0, fthofAll = 0, otherSpells = 0;
    for (int id = E_FRENZY; id <= E_SWEET_WIN; id++) successAll |= bitOf(id);
    for (int id = E_CLOT; id <= E_SWEET_FAIL; id++) backfireAll |= bitOf(id);
    fthofAll = successAll | backfireAll;
    for (int id : {O_CONJURE, O_STRETCH, O_EDIFICE, O_HAGGLER, O_PIXIES, O_RESURRECT, O_DIMINISH}) otherSpells |= bitOf(id);

    struct Entry { const char* name; uint32_t mask; };
    const Entry table[] = {
        {"frenzy", bitOf(E_FRENZY)},
        {"lucky", bitOf(E_LUCKY)}, {"multiply cookies", bitOf(E_LUCKY)}, {"multiply", bitOf(E_LUCKY)},
        {"click frenzy", bitOf(E_CLICK_FRENZY)}, {"click", bitOf(E_CLICK_FRENZY)},
        {"cookie storm", bitOf(E_STORM)}, {"storm", bitOf(E_STORM)},
        {"blab", bitOf(E_BLAB_WIN) | bitOf(E_BLAB_FAIL)},
        {"building special", bitOf(E_BUILDING)}, {"building", bitOf(E_BUILDING)}, {"bs", bitOf(E_BUILDING)},
        {"storm drop", bitOf(E_STORM_DROP)}, {"cookie storm drop", bitOf(E_STORM_DROP)}, {"drop", bitOf(E_STORM_DROP)},
        {"sweet", bitOf(E_SWEET_WIN) | bitOf(E_SWEET_FAIL)}, {"free sugar lump", bitOf(E_SWEET_WIN) | bitOf(E_SWEET_FAIL)},
        {"sugar lump", bitOf(E_SWEET_WIN) | bitOf(E_SWEET_FAIL)}, {"lump", bitOf(E_SWEET_WIN) | bitOf(E_SWEET_FAIL)},
        {"clot", bitOf(E_CLOT)},
        {"ruin", bitOf(E_RUIN)}, {"ruin cookies", bitOf(E_RUIN)},
        {"cursed finger", bitOf(E_CURSED)}, {"cursed", bitOf(E_CURSED)},
        {"elder frenzy", bitOf(E_ELDER)}, {"blood frenzy", bitOf(E_ELDER)}, {"elder", bitOf(E_ELDER)}, {"ef", bitOf(E_ELDER)},
        {"success", successAll}, {"backfire", backfireAll}, {"fthof", fthofAll},
        // spells Gambler's Fever Dream can pick instead of Force the Hand of Fate
        {"conjure baked goods", bitOf(O_CONJURE)}, {"conjure", bitOf(O_CONJURE)},
        {"stretch time", bitOf(O_STRETCH)}, {"stretch", bitOf(O_STRETCH)},
        {"spontaneous edifice", bitOf(O_EDIFICE)}, {"edifice", bitOf(O_EDIFICE)}, {"se", bitOf(O_EDIFICE)},
        {"haggler's charm", bitOf(O_HAGGLER)}, {"hagglers charm", bitOf(O_HAGGLER)}, {"haggler", bitOf(O_HAGGLER)},
        {"summon crafty pixies", bitOf(O_PIXIES)}, {"crafty pixies", bitOf(O_PIXIES)}, {"pixies", bitOf(O_PIXIES)},
        {"resurrect abomination", bitOf(O_RESURRECT)}, {"resurrect", bitOf(O_RESURRECT)}, {"abomination", bitOf(O_RESURRECT)},
        {"diminish ineptitude", bitOf(O_DIMINISH)}, {"diminish", bitOf(O_DIMINISH)}, {"di", bitOf(O_DIMINISH)},
        {"other spell", otherSpells}, {"other", otherSpells},
    };
    if (name == "?" || name == "*" || name == "any") { m = 0xFFFFFFFFu; return true; }
    for (const auto& e : table) {
        if (name == e.name) { m = e.mask; return true; }
    }
    return false;
}

// Parses a comma-separated list. Each item: names joined by '|' (alternatives), optional leading '!'
// (anything except), or '?' (anything at all).  Returns an empty string on success, else an error message.
std::string parsePattern(const std::string& text, bool viaGfd) {
    uint32_t concrete = 0;
    for (int id = E_FRENZY; id <= E_SWEET_FAIL; id++) concrete |= bitOf(id);
    if (viaGfd) for (int id : {O_CONJURE, O_STRETCH, O_EDIFICE, O_HAGGLER, O_PIXIES, O_RESURRECT, O_DIMINISH}) concrete |= bitOf(id);

    pat.len = 0;
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t comma = text.find(',', pos);
        if (comma == std::string::npos) comma = text.size();
        std::string item = normName(text.substr(pos, comma - pos));
        pos = comma + 1;
        if (item.empty()) continue;
        bool negate = false;
        if (item[0] == '!') { negate = true; item = normName(item.substr(1)); }
        uint32_t m = 0;
        size_t p2 = 0;
        while (p2 <= item.size()) {
            size_t bar = item.find('|', p2);
            if (bar == std::string::npos) bar = item.size();
            std::string nm = normName(item.substr(p2, bar - p2));
            p2 = bar + 1;
            uint32_t one = 0;
            if (!lookupName(nm, one)) return "Unknown effect name: \"" + nm + "\"";
            m |= one;
        }
        if (negate) m = ~m & concrete;
        if (m == 0) return "Nothing in \"" + item + "\" can occur";
        if (pat.len >= MAXP) return "List too long (max 64 items)";
        pat.mask[pat.len++] = m;
    }
    if (pat.len == 0) return "The list is empty";
    if (!viaGfd) {
        uint32_t spellBits = 0;
        for (int id : {O_CONJURE, O_STRETCH, O_EDIFICE, O_HAGGLER, O_PIXIES, O_RESURRECT, O_DIMINISH}) spellBits |= bitOf(id);
        for (int k = 0; k < pat.len; k++)
            if ((pat.mask[k] & ~spellBits) == 0 && pat.mask[k] != 0xFFFFFFFFu)
                return "Item " + std::to_string(k + 1) + " only names other grimoire spells, which only exist via Gambler's Fever Dream";
    }
    return "";
}

std::string indexToSeed(i64 idx) {
    std::string s(5, 'a');
    for (int p = 4; p >= 0; p--) {
        s[p] = (char)('a' + idx % 26);
        idx /= 26;
    }
    return s;
}

// Seeds to search. Empty = all five-letter seeds (indexToSeed), otherwise exactly these.
std::vector<std::string> g_seeds;
static std::string fmtDuration(double sec) {
    if (!(sec >= 0) || sec > 1e9) return "?";
    long long s = (long long)(sec + 0.5);
    long long d = s / 86400; s %= 86400;
    long long h = s / 3600;  s %= 3600;
    long long m = s / 60;    s %= 60;
    char buf[64];
    if (d)      std::snprintf(buf, sizeof buf, "%lldd %lldh %02lldm", d, h, m);
    else if (h) std::snprintf(buf, sizeof buf, "%lldh %02lldm %02llds", h, m, s);
    else if (m) std::snprintf(buf, sizeof buf, "%lldm %02llds", m, s);
    else        std::snprintf(buf, sizeof buf, "%llds", s);
    return buf;
}
void streakFinder(i64 numSeeds, i64 lo, i64 hi, i64 count,
                  std::ofstream& out, unsigned numThreads = 0) {
    // On Ryzen/EPYC hardware_concurrency() reports SMT threads. RC4 is
    // memory-latency bound so SMT helps; use every logical core.
    if (numThreads == 0) numThreads = std::max(1u, std::thread::hardware_concurrency());
    const bool useList = !g_seeds.empty();
    const i64 seedTotal = useList ? (i64)g_seeds.size() : std::min(numSeeds, MAX_SEEDS);

    // With only a few seeds there is not enough work to keep every thread busy, so each seed's spell
    // range is cut into slices (see searchSeedRange / searchSeedGapsRange for how slices stay exact).
    const i64 range = hi - lo + 1;
    i64 nChunks = 1;
    if (range > 0 && seedTotal < (i64)numThreads * 8 && range > 20000) {
        nChunks = std::min<i64>((i64)numThreads * 8 / std::max<i64>(seedTotal, 1) + 1, range / 10000);
        if (nChunks < 1) nChunks = 1;
    }
    const i64 chunkLen = nChunks > 1 ? (range + nChunks - 1) / nChunks : range;
    const i64 items = seedTotal * nChunks;
    const i64 BLOCK = (nChunks == 1 && range < 100000) ? 256 : 1;

    std::atomic<i64> nextItem{0};
    std::atomic<i64> done{0};
    std::mutex outMutex;
    const auto start = std::chrono::steady_clock::now();

    auto worker = [&]() {
        std::string line;
        while (true) {
            i64 begin = nextItem.fetch_add(BLOCK);
            if (begin >= items) break;
            i64 end = std::min(begin + BLOCK, items);
            for (i64 it = begin; it < end; it++) {
                const i64 si = it / nChunks, c = it % nChunks;
                const i64 a = lo + c * chunkLen;
                const i64 b = std::min(hi, a + chunkLen - 1);
                if (a > hi) continue;
                const std::string seed = useList ? g_seeds[(size_t)si] : indexToSeed(si);
                auto emitFn = [&](i64 len, i64 st) {
                    line = std::to_string(len) + ", " + std::to_string(st) + ", " + seed;
                    std::lock_guard<std::mutex> lock(outMutex);
                    std::cout << line << "\n";
                    out << line << "\n";
                    out.flush();
                };
                if (cfg.custom) {
                    // slice owns the matches that START in [a, b]; scan P-1 extra spells to complete them
                    searchSeedPattern(seed, a, std::min(hi, b + pat.len - 1),
                                      [&](i64 len, i64 st) { if (st <= b) emitFn(len, st); });
                } else if (cfg.invert) {
                    searchSeedGapsRange(seed, lo, hi, count, a, b, emitFn);
                } else {
                    searchSeedRange(seed, lo, hi, count, a, b, emitFn);
                }
            }
            done += (end - begin);
        }
    };

    std::vector<std::thread> threads;
    for (unsigned t = 0; t < numThreads; t++) threads.emplace_back(worker);

    const double totalUnits = (double)seedTotal * (double)range;
    auto lastPrint = start;
    i64 lastProg = 0;
    double rateEma = 0;                       // smoothed spells/sec
    while (done.load() < items) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        auto now = std::chrono::steady_clock::now();
        if (now - lastPrint >= std::chrono::seconds(5)) {
            const double dt = std::chrono::duration<double>(now - lastPrint).count();
            lastPrint = now;
            const i64 p = g_prog.load(std::memory_order_relaxed);
            const double inst = (double)(p - lastProg) / dt;
            lastProg = p;
            rateEma = rateEma == 0 ? inst : 0.9 * rateEma + 0.1 * inst;
            const double elapsed = std::chrono::duration<double>(now - start).count();
            const double avg = p / std::max(elapsed, 1e-9);
            const double rate = rateEma > 0 ? rateEma : avg;
            const double frac = std::min(1.0, p / totalUnits);
            const double eta = rate > 0 ? (totalUnits - p) / rate : -1;
            std::lock_guard<std::mutex> lock(outMutex);
            std::printf("\033[1;31m~%.0f/%lld seeds (%lld whole)   %.6f%%   %.3g spells/s   elapsed %s   ETA %s\033[0m\n",
                        frac * items, (long long)items, (long long)done.load(), 100.0 * frac,
                        rate, fmtDuration(elapsed).c_str(), fmtDuration(eta).c_str());
            std::fflush(stdout);
        }
    }
    for (auto& th : threads) th.join();

    std::chrono::duration<double> el = std::chrono::steady_clock::now() - start;
    std::cout << "\033[1;31mTime elapsed: " << el.count() << "s\033[0m\n";
}

// Splits on whitespace and commas; skips '#' comment lines; drops duplicates (keeps first occurrence).
void addSeedTokens(const std::string& text, std::vector<std::string>& out) {
    std::string tok;
    auto flush = [&]() {
        if (tok.empty()) return;
        if (std::find(out.begin(), out.end(), tok) == out.end()) out.push_back(tok);
        tok.clear();
    };
    for (char ch : text) {
        if (std::isspace((unsigned char)ch) || ch == ',') flush();
        else tok += ch;
    }
    flush();
}

// Returns an error message, or "" on success. Seeds longer than 27 characters don't fit the key buffer.
std::string finishSeedList() {
    if (g_seeds.empty()) return "No seeds given";
    for (const auto& s : g_seeds)
        if (s.size() > 27) return "Seed too long (max 27 characters): " + s;
    return "";
}

#ifdef _WIN32
void enableAnsi() {
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD m = 0;
    if (GetConsoleMode(h, &m)) SetConsoleMode(h, m | 0x0004);  // ENABLE_VIRTUAL_TERMINAL_PROCESSING
}
#endif

} // namespace

#ifndef SEEDFINDER_NO_MAIN
int main() {
#ifdef _WIN32
    enableAnsi();
#endif
    i64 currentSpellCount = 0, maximumSpellCount = 0, seedCount = MAX_SEEDS, streakCount = 5;
    int target = E_CLICK_FRENZY, changes = 0, has10 = 1, viaGfd = 0, goldens = 0, invert = 0;
    std::string mask = "11111111";

    std::cout << "Cast \033[1;35mhow\033[0m? 0 = Force the Hand of Fate directly, "
                 "1 = Force the Hand of Fate via Gambler's Fever Dream (\033[1;31mas an integer\033[0m)" << std::endl;
    std::cin >> viaGfd;
    if (viaGfd != 0 && viaGfd != 1) {
        std::cerr << "Cast type must be 0 or 1\n";
        return 1;
    }

    if (viaGfd) {
        std::cout << "Which spells can Gambler's Fever Dream pick from? Enter 8 digits, 1 = available, 0 = not,\n"
                     "in the order: Conjure Baked Goods, Force the Hand of Fate, Stretch Time, Spontaneous Edifice,\n"
                     "Haggler's Charm, Summon Crafty Pixies, Resurrect Abomination, Diminish Ineptitude.\n"
                     "(all available = 11111111)" << std::endl;
        std::cin >> mask;
        bool ok = mask.size() == 8;
        for (char c : mask) ok = ok && (c == '0' || c == '1');
        if (!ok || mask[1] != '1') {
            std::cerr << "Need exactly 8 digits of 0/1, and Force the Hand of Fate (2nd digit) must be 1.\n";
            return 1;
        }
    }

    std::cout << "Which \033[1;35meffect\033[0m do you want a streak of?\n";
    for (int e = 0; e < E_COUNT; e++) std::cout << "  " << e << " = " << EFFECT_NAME[e] << "\n";
    std::cin >> target;
    if (target < 0 || target >= E_COUNT) {
        std::cerr << "Unknown effect number\n";
        return 1;
    }
    if (target == E_ANY_OUTCOME && !viaGfd) {
        std::cerr << "\"Any outcome\" only makes sense via Gambler's Fever Dream (every direct cast has an outcome).\n";
        return 1;
    }
    if (target != E_CUSTOM) {
        std::cout << "Look for streaks \033[1;35mOF\033[0m this effect (0), or the longest streaks \033[1;35mWITHOUT\033[0m it (1)? "
                     "(\033[1;31mas an integer\033[0m)" << std::endl;
        std::cin >> invert;
        if (invert != 0 && invert != 1) {
            std::cerr << "Must be 0 or 1\n";
            return 1;
        }
    }
    std::cout << "\033[1;35mChanges\033[0m: 0 = no change, 1 = one change, 2 = both at once "
                 "(spell must give the effect in both layouts) (\033[1;31mas an integer\033[0m)" << std::endl;
    std::cin >> changes;
    if (changes < 0 || changes > 2) {
        std::cerr << "Changes must be 0, 1 or 2\n";
        return 1;
    }
    std::cout << "Golden cookies on screen when casting? (0 for none; each adds 15% backfire chance) "
                 "(\033[1;31mas an integer\033[0m)" << std::endl;
    std::cin >> goldens;
    if (goldens < 0) goldens = 0;
    if ((target >= E_FRENZY && target <= E_SWEET_WIN) || target == E_CUSTOM) {
        std::cout << "Own 10 or more buildings? 1 = yes, 0 = no (\033[1;31mas an integer\033[0m)" << std::endl;
        std::cin >> has10;
        if (!has10 && target == E_BUILDING) {
            std::cerr << "Building Special can't appear with fewer than 10 buildings.\n";
            return 1;
        }
    }
    std::string listText;
    if (target == E_CUSTOM) {
        std::cout << "Enter the list, one item per consecutive spell, comma separated, e.g.\n"
                     "  clot, elder frenzy, frenzy, click frenzy\n"
                     "Items: frenzy, lucky, click frenzy, cookie storm, blab, building special, storm drop, sweet,\n"
                     "       clot, ruin, cursed finger, elder frenzy (also: success, backfire)\n"
                     "       'a|b' = either, '!a' = anything except a, '?' = anything\n";
        if (viaGfd)
            std::cout << "       via GFD also: conjure, stretch, edifice, haggler, pixies, resurrect, diminish, other\n";
        std::getline(std::cin >> std::ws, listText);
        const std::string err = parsePattern(listText, viaGfd != 0);
        if (!err.empty()) {
            std::cerr << err << "\n";
            return 1;
        }
    }

    cfg.target       = target;
    cfg.changes      = changes;
    cfg.has10        = has10 != 0;
    cfg.wantBackfire = isBackfireEffect(target);
    cfg.gfd          = viaGfd != 0;
    cfg.invert       = invert != 0;
    cfg.custom       = (target == E_CUSTOM);
    {
        const double base = 0.15 + 0.15 * goldens;                  // Force the Hand of Fate backfire chance
        cfg.thrDirect = std::max(0.0, 1.0 - base);
        cfg.thrGfd    = std::max(0.0, 1.0 - std::max(base, 0.5));   // GFD raises it to at least 50%
        int size = 0, idx = 0;
        for (int i = 0; i < 8; i++) {
            if (mask[i] == '1') {
                if (i == 1) idx = size;
                cfg.gfdSpell[size] = i;
                size++;
            }
        }
        cfg.gfdListSize = size;
        cfg.gfdIndex    = idx;
    }

    std::cout << "Enter \033[1;34mcurrent spell count\033[0m \033[1;31m(as an integer)\033[0m" << std::endl;
    std::cin >> currentSpellCount;
    std::cout << "Enter \033[1;36mmaximum spell count\033[0m (to make a range of spells; \033[1;31mas an integer\033[0m)" << std::endl;
    std::cin >> maximumSpellCount;
    int seedMode = 0;
    std::cout << "Which \033[1;35mseeds\033[0m? 0 = all five-letter seeds, 1 = type some seeds, 2 = read a seed list file "
                 "(\033[1;31mas an integer\033[0m)" << std::endl;
    std::cin >> seedMode;
    if (seedMode == 0) {
        std::cout << "How many seeds to search? (default is 26^5 or 11,881,376 seeds; \033[1;31mas an integer\033[0m)" << std::endl;
        std::cin >> seedCount;
    } else if (seedMode == 1) {
        std::cout << "Enter the seeds, separated by spaces or commas:" << std::endl;
        std::string line;
        std::getline(std::cin >> std::ws, line);
        addSeedTokens(line, g_seeds);
    } else if (seedMode == 2) {
        std::cout << "Seed list file name (one seed per line; blank lines and lines starting with # are ignored):" << std::endl;
        std::string fname;
        std::getline(std::cin >> std::ws, fname);
        while (!fname.empty() && (std::isspace((unsigned char)fname.back()) || fname.back() == '"')) fname.pop_back();
        while (!fname.empty() && fname.front() == '"') fname.erase(fname.begin());
        std::ifstream in(fname);
        if (!in) {
            std::cerr << "Could not open " << fname << "\n";
            return 1;
        }
        std::string line;
        while (std::getline(in, line)) {
            size_t k = line.find_first_not_of(" \t\r\n");
            if (k == std::string::npos || line[k] == '#') continue;
            addSeedTokens(line, g_seeds);
        }
    } else {
        std::cerr << "Seed source must be 0, 1 or 2\n";
        return 1;
    }
    if (seedMode != 0) {
        const std::string err = finishSeedList();
        if (!err.empty()) {
            std::cerr << err << "\n";
            return 1;
        }
        std::cout << g_seeds.size() << " seed(s) loaded\n";
    }
    if (target == E_CUSTOM) {
        streakCount = pat.len;                       // the list length
    } else {
        std::cout << "How many in a row? defaulted to 5 (\033[1;31mas an integer\033[0m)" << std::endl;
        std::cin >> streakCount;
    }

    if (currentSpellCount < 0) currentSpellCount = 0;
    if (streakCount < 1) streakCount = 1;

    // One output file per search type, so different searches never mix.
    const char* const CHANGE_SLUG[3] = {"0change", "1change", "bothchange"};
    const char* const CHANGE_NAME[3] = {"no change", "1 change", "no change AND 1 change"};
    std::string effectSlug = EFFECT_SLUG[target];
    if (target == E_CUSTOM) {                        // put the list in the file name so lists never mix
        std::string s;
        for (char ch : normName(listText)) {
            char c2 = std::isalnum((unsigned char)ch) ? ch : '_';
            if (c2 == '_' && !s.empty() && s.back() == '_') continue;
            s += c2;
        }
        if (s.size() > 60) s.resize(60);
        effectSlug += "_" + s;
    }
    const std::string fileName = std::string("streaks_") + (viaGfd ? "GFD_" : "") + (invert ? "NOT_" : "") +
                                 effectSlug + "_" +
                                 CHANGE_SLUG[changes] + ".txt";
    std::ofstream out(fileName, std::ios::app);
    if (!out) {
        std::cerr << "Could not open " << fileName << "\n";
        return 1;
    }

    std::cout << "\n=== " << (viaGfd ? "via Gambler's Fever Dream: " : "") << (invert ? "WITHOUT " : "")
              << (target == E_CUSTOM ? "list [" + listText + "]" : std::string(EFFECT_NAME[target])) << ", "
              << CHANGE_NAME[changes] << ", x" << streakCount << " in a row -> " << fileName << " ===\n";
    if (viaGfd)
        std::cout << "GFD list size " << cfg.gfdListSize << ", FtHoF at position " << cfg.gfdIndex
                  << "; each line's start = spell count when the first GFD is cast\n";
    std::cout << "\n";
    streakFinder(seedCount, currentSpellCount, maximumSpellCount, streakCount, out);
    std::cout << "Done. Check '" << fileName << "' to see the results, press any key to exit." << std::endl;
#ifdef _WIN32
    _getch();
#else
    std::cin.ignore();
    std::cin.get();
#endif
    return 0;
}
#endif
