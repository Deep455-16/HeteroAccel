// tests/hydroxl/test_expert_cache.cpp
// The expert cache must always hand out the exact bytes of the file, whatever was evicted,
// prefetched, cancelled or given back to the system in between.

#include "mini_test.h"

#include "hardware/MemoryTelemetry.h"
#include "hydroxl/ExpertCache.h"

#if defined(__APPLE__)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <list>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace agr;
using namespace agr::hydroxl;

namespace {

constexpr uint32_t LAYERS = 4, EXPERTS = 40;

uint8_t patternAt(uint64_t offset) { return static_cast<uint8_t>((offset * 2654435761ull) >> 13); }

/// Two files; layers alternate between them and differ in slice size. Offsets are only 32-byte aligned.
struct Fixture {
    std::vector<std::string> files{"test_expert_cache_a.bin", "test_expert_cache_b.bin"};
    ExpertCache::Layout layout;
    Fixture() {
        layout.files = files;
        layout.n_experts = EXPERTS;
        uint64_t at[2] = {32, 4096 + 96};
        for (uint32_t l = 0; l < LAYERS; ++l) {
            for (uint64_t slice : {20480ull + l * 32, 20480ull + l * 32, 16384ull}) {
                layout.tensors.push_back({at[l % 2], slice, l % 2});
                at[l % 2] += slice * EXPERTS + 64;
            }
        }
        for (int f = 0; f < 2; ++f) {
            std::vector<char> bytes(static_cast<size_t>(at[f]) - 64);  // the last slice ends the file
            for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = static_cast<char>(patternAt(i));
            std::ofstream(files[f], std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
    }
    ~Fixture() { for (const auto& f : files) std::remove(f.c_str()); }

    bool correct(uint32_t layer, uint32_t id, const ExpertWeights& w) const {
        const uint8_t* p[3] = {w.gate, w.up, w.down};
        for (uint32_t t = 0; t < 3; ++t) {
            const auto& place = layout.tensors[layer * 3 + t];
            const uint64_t begin = place.file_offset + id * place.slice_bytes;
            for (uint64_t i = 0; i < place.slice_bytes; ++i) if (p[t][i] != patternAt(begin + i)) return false;
        }
        return true;
    }
};

uint64_t slotBytes(const Fixture& f) {
    ExpertCache c;
    std::string err;
    ExpertCache::Config cfg;
    cfg.budget_bytes = 64u << 20;
    AGR_CHECK(c.open(f.layout, cfg, err));
    return c.slotBytes();
}

ExpertCache::Config config(const Fixture& f, uint32_t slots, uint32_t chunk = 4, uint32_t threads = 8) {
    ExpertCache::Config cfg;
    cfg.budget_bytes = slots * slotBytes(f);
    cfg.chunk_slots = chunk;
    cfg.io_threads = threads;
    cfg.watch_pressure = false;
    return cfg;
}

bool use(ExpertCache& c, const Fixture& f, uint32_t layer, const std::vector<uint32_t>& ids) {
    std::vector<ExpertWeights> w(ids.size());
    std::string err;
    if (!c.acquire(layer, ids.data(), static_cast<uint32_t>(ids.size()), w.data(), err)) return false;
    bool ok = true;
    for (size_t i = 0; i < ids.size(); ++i) ok &= f.correct(layer, ids[i], w[i]);
    c.release(layer, ids.data(), static_cast<uint32_t>(ids.size()));
    return ok;
}

std::vector<uint32_t> pick(std::mt19937& rng, uint32_t n, uint32_t range = EXPERTS) {
    std::set<uint32_t> s;
    while (s.size() < n) s.insert(rng() % range);
    std::vector<uint32_t> v(s.begin(), s.end());
    std::shuffle(v.begin(), v.end(), rng);
    return v;
}

void testAgainstReferenceLru(const Fixture& f) {
    constexpr uint32_t SLOTS = 50;
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, SLOTS), err));
    AGR_CHECK(c.capacity() == SLOTS);
    std::list<uint32_t> lru;  // most recent first
    uint64_t hits = 0, misses = 0;
    std::mt19937 rng(7);
    bool ok = true;
    for (int step = 0; step < 400; ++step) {
        const uint32_t layer = static_cast<uint32_t>(step) % LAYERS;
        const auto ids = pick(rng, 1 + rng() % 9, 25);
        for (uint32_t id : ids) {
            const uint32_t x = layer * EXPERTS + id;
            const auto it = std::find(lru.begin(), lru.end(), x);
            if (it == lru.end()) ++misses;
            else { ++hits; lru.erase(it); }
        }
        while (lru.size() + ids.size() > SLOTS) lru.pop_back();
        for (uint32_t id : ids) lru.push_front(layer * EXPERTS + id);
        ok &= use(c, f, layer, ids);
        c.tick(1);
    }
    AGR_CHECK(ok);
    const auto s = c.stats();
    AGR_CHECK(s.hits == hits && s.misses == misses && s.late == 0);
    AGR_CHECK(s.experts_read == misses && s.resident_experts == SLOTS);
    AGR_CHECK(s.evictions == misses - SLOTS);
    AGR_CHECK(s.tokens == 400 && s.stall_ns > 0 && s.io_busy_ns > 0 && s.bytes_read >= misses * s.expert_bytes);
    std::printf("  %llu hits, %llu misses, both as in the reference model\n", static_cast<unsigned long long>(hits),
                static_cast<unsigned long long>(misses));
}

void testPinningAndCapacity(const Fixture& f) {
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 8), err));
    std::vector<uint32_t> held{1, 2, 3, 4, 5};
    std::vector<ExpertWeights> w(held.size());
    AGR_CHECK(c.acquire(0, held.data(), 5, w.data(), err));
    for (uint32_t i = 0; i < 30; ++i) AGR_CHECK(use(c, f, 1, {i, i + 1}));  // churns the other three slots
    for (size_t i = 0; i < held.size(); ++i) AGR_CHECK(f.correct(0, held[i], w[i]));
    AGR_CHECK(!use(c, f, 2, {1, 2, 3, 4}));  // four do not fit beside five pinned ones
    AGR_CHECK(use(c, f, 2, {1, 2, 3}));      // the failure pinned nothing
    c.release(0, held.data(), 5);
    AGR_CHECK(use(c, f, 2, {10, 11, 12, 13, 14, 15, 16, 17}));
    AGR_CHECK(!use(c, f, 2, pick(*std::make_unique<std::mt19937>(1), 9)));
    AGR_CHECK(use(c, f, 3, {0, 39}));

    ExpertCache tiny;
    AGR_CHECK(!tiny.open(f.layout, config(f, 1), err) && !err.empty());
    ExpertCache lost;
    auto layout = f.layout;
    layout.files[1] = "no_such_file.bin";
    AGR_CHECK(!lost.open(layout, config(f, 8), err) && err.find("no_such_file") != std::string::npos);
}

/// Long passes put what they used least at the end of the line, so that the experts of other layers stay.
void testDemotionAndLimit(const Fixture& f) {
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 16), err));
    c.limit(6);
    AGR_CHECK(c.capacity() == 6);
    AGR_CHECK(use(c, f, 0, {1, 2, 3}) && use(c, f, 1, {1, 2, 3}));  // oldest first: layer 0, then layer 1
    const auto misses = [&] { return c.stats().misses; };
    const uint32_t least[] = {2, 3, 30};  // 30 was never loaded
    c.demote(1, least, 3);
    AGR_CHECK(use(c, f, 2, {7, 8}));
    const uint64_t before = misses();
    AGR_CHECK(c.stats().evictions == 2);
    AGR_CHECK(use(c, f, 0, {1, 2, 3}) && use(c, f, 1, {1}) && misses() == before);  // all still there
    AGR_CHECK(use(c, f, 1, {2, 3}) && misses() == before + 2);                      // these made room

    // What is in use stays, demoted or not.
    std::vector<ExpertWeights> w(2);
    const uint32_t held[] = {20, 21};
    AGR_CHECK(c.acquire(3, held, 2, w.data(), err));
    c.demote(3, held, 2);
    for (uint32_t i = 0; i < 12; ++i) AGR_CHECK(use(c, f, 2, {i, i + 1}));
    AGR_CHECK(f.correct(3, 20, w[0]) && f.correct(3, 21, w[1]));
    c.release(3, held, 2);
    AGR_CHECK(!use(c, f, 2, {1, 2, 3, 4, 5, 6, 7}));  // seven do not fit into six
    AGR_CHECK(use(c, f, 2, {1, 2, 3, 4, 5, 6}));
}

void testPrefetch(const Fixture& f) {
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 30), err));
    const std::vector<uint32_t> guess{3, 4, 5, 6};
    c.prefetch(1, guess.data(), 4);
    for (int i = 0; i < 2000 && c.stats().experts_read < 4; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    AGR_CHECK(use(c, f, 1, {5, 3, 9}));
    auto s = c.stats();
    AGR_CHECK(s.prefetch_issued == 4 && s.prefetch_used == 2 && s.prefetch_unused == 2 && s.prefetch_hits == 2);
    AGR_CHECK(s.hits == 2 && s.misses == 1);
    AGR_CHECK(s.predicted == 4 && s.predicted_right == 2 && s.prediction_targets == 3);
    AGR_CHECK(use(c, f, 1, {4, 6}));  // a wrong guess still is a valid resident expert
    AGR_CHECK(c.stats().hits == 4);

    // Whether a prefetch is done, running or still queued when its layer arrives, results are right.
    std::mt19937 rng(3);
    bool ok = true;
    for (int step = 0; step < 600; ++step) {
        const uint32_t layer = rng() % LAYERS;
        const auto g = pick(rng, 6);
        c.prefetch(layer, g.data(), 6);
        ok &= use(c, f, layer, rng() % 2 ? std::vector<uint32_t>{g[1], g[4], (g[0] + 1) % EXPERTS == g[1] || (g[0] + 1) % EXPERTS == g[4] ? g[0] : (g[0] + 1) % EXPERTS}
                                         : pick(rng, 4));
        c.tick(1);
    }
    AGR_CHECK(ok);
    s = c.stats();
    AGR_CHECK(s.prefetch_used + s.prefetch_unused + s.prefetch_cancelled == s.prefetch_issued);
    std::printf("  %llu prefetched: %llu used, %llu unused, %llu cancelled; %llu were late\n",
                static_cast<unsigned long long>(s.prefetch_issued), static_cast<unsigned long long>(s.prefetch_used),
                static_cast<unsigned long long>(s.prefetch_unused), static_cast<unsigned long long>(s.prefetch_cancelled),
                static_cast<unsigned long long>(s.late));
}

void testUselessPrefetchingStops(const Fixture& f) {
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 24), err));
    AGR_CHECK(c.prefetchWorthwhile());
    bool ok = true;
    for (uint32_t step = 0; step < 200; ++step) {
        std::vector<uint32_t> wrong;
        for (uint32_t i = 0; i < 8; ++i) wrong.push_back(20 + (step * 8 + i) % 20);
        c.prefetch(step % LAYERS, wrong.data(), 8);
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        ok &= use(c, f, step % LAYERS, {(step / LAYERS) % 20});  // 80 experts in turn: 24 slots always miss
        c.tick(1);
    }
    AGR_CHECK(ok && !c.prefetchWorthwhile());
    const auto issued = c.stats().prefetch_issued;
    const uint32_t id = 30;
    c.prefetch(0, &id, 1);
    AGR_CHECK(c.stats().prefetch_issued == issued);
    c.prefetch(0, &id, 1, /*always=*/true);  // a long pass knows better
    AGR_CHECK(c.stats().prefetch_issued == issued + 1);
}

/// Few right guesses are still worth it when the wrong ones cost nothing the layers were waiting for.
void testInaccuratePrefetchingStaysWhenItHelps(const Fixture& f) {
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 32), err));
    bool ok = true;
    for (uint32_t step = 0; step < 300; ++step) {
        const uint32_t l = step % LAYERS, real = (step / LAYERS) % 20;  // 80 experts in turn: 32 slots always miss
        std::vector<uint32_t> guess = {real};
        for (uint32_t w = 0; w < 3; ++w) guess.push_back(20 + (step * 3 + w) % 20);
        if (c.prefetchWorthwhile()) c.prefetch(l, guess.data(), 4);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ok &= use(c, f, l, {real});
        c.tick(1);
    }
    const auto s = c.stats();
    AGR_CHECK(ok && c.prefetchWorthwhile());
    AGR_CHECK(s.prefetch_used * 2 < s.prefetch_issued && s.prefetch_hits > 200);
}

/// Reading a prompt in batches, where nothing can be fetched in time, must not disable it for the answer.
void testBatchesDoNotJudgePrefetching(const Fixture& f) {
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 32), err));
    bool ok = true;
    for (uint32_t step = 0; step < 40; ++step) {
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < 8; ++i) ids.push_back((step * 8 + i) % EXPERTS);
        ok &= use(c, f, step % LAYERS, ids);
        c.tick(32);
    }
    AGR_CHECK(ok && c.prefetchWorthwhile());
}

/// Once everything selected fits, guesses must stop displacing it; when it no longer fits, they resume.
void testPrefetchingFollowsNeed(const Fixture& f) {
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 48), err));
    std::mt19937 rng(9);
    bool ok = true;
    auto run = [&](int tokens, uint32_t range) {
        for (int t = 0; t < tokens; ++t) {
            for (uint32_t l = 0; l < LAYERS; ++l) {
                const auto real = pick(rng, 4, range);
                auto guess = real;  // right, plus two wrong ones
                for (uint32_t w = 0; w < 2; ++w) guess.push_back(range + rng() % (EXPERTS - range));
                if (guess[4] == guess[5]) guess.pop_back();
                if (c.prefetchWorthwhile()) c.prefetch(l, guess.data(), static_cast<uint32_t>(guess.size()));
                ok &= use(c, f, l, real);
            }
            c.tick(1);
        }
    };
    run(60, 10);  // 40 distinct experts in 48 slots
    AGR_CHECK(!c.prefetchWorthwhile());
    c.resetStats();
    run(40, 10);
    auto s = c.stats();
    AGR_CHECK(s.prefetch_issued == 0 && s.misses == 0);
    run(60, 30);  // 120 distinct experts
    AGR_CHECK(c.prefetchWorthwhile());
    s = c.stats();
    AGR_CHECK(ok && s.prefetch_used > 0);
}

void testReadErrors() {
    Fixture f;
    {   // Cut the second file inside the last expert tensor of layer 3.
        std::ifstream in(f.files[1], std::ios::binary);
        std::vector<char> all((std::istreambuf_iterator<char>(in)), {});
        in.close();
        all.resize(static_cast<size_t>(f.layout.tensors[3 * 3 + 2].file_offset + 20 * 16384 + 100));
        std::ofstream(f.files[1], std::ios::binary | std::ios::trunc).write(all.data(), static_cast<std::streamsize>(all.size()));
    }
    ExpertCache c;
    std::string err;
    AGR_CHECK(c.open(f.layout, config(f, 12), err));
    const uint32_t bad[] = {1, 20, 2};
    c.prefetch(3, bad, 3);  // a failing prefetch must not matter
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    AGR_CHECK(use(c, f, 3, {1, 19, 2}));
    for (int again = 0; again < 20; ++again) {
        ExpertWeights w[3];
        err.clear();
        AGR_CHECK(!c.acquire(3, bad, 3, w, err) && err.find("layer 3") != std::string::npos);
        AGR_CHECK(use(c, f, 3, {1, 2, 3}) && use(c, f, 0, {20, 21, 22, 23, 24, 25, 26, 27, 28}));
    }
}

/// A model can be started while the system reports pressure. Everything one layer needs must still fit.
void testStartUnderPressure(const Fixture& f) {
    for (SystemMemoryPressure p : {SystemMemoryPressure::WARNING, SystemMemoryPressure::CRITICAL}) {
        ExpertCache c;
        std::string err;
        auto cfg = config(f, 120);
        cfg.watch_pressure = true;
        MemoryTelemetry::setSimulatedAvailableBytesForTesting(1ull << 30, p);
        AGR_CHECK(c.open(f.layout, cfg, err));
        std::vector<uint32_t> all(EXPERTS);
        for (uint32_t i = 0; i < EXPERTS; ++i) all[i] = i;
        bool ok = true;
        for (uint32_t l = 0; l < LAYERS; ++l) {
            c.tick(1);  // before the first layer, as in a forward pass
            ok &= use(c, f, l, all);
        }
        AGR_CHECK(ok && c.stats().resident_bytes < 120 * c.slotBytes());
    }
    MemoryTelemetry::clearSimulatedAvailableBytesForTesting();
}

/// Memory given back must count at once: the next model's cache is sized right after the last one is closed.
void testReleasedMemoryCounts() {
#if defined(__APPLE__)
    constexpr size_t SIZE = 1ull << 30;
    bool seen = false;
    for (int attempt = 0; attempt < 3 && !seen; ++attempt) {  // other programs use memory, too
        void* block = mmap(nullptr, SIZE, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);  // not kept by malloc
        if (block == MAP_FAILED) return;
        std::memset(block, 1, SIZE);
        MemoryTelemetry::awaitCurrentReading();
        uint64_t held = 0;
        for (int i = 0; i < 40; ++i) held = MemoryTelemetry::captureSystem().available_reclaimable_bytes;
        munmap(block, SIZE);
        MemoryTelemetry::awaitCurrentReading();
        seen = MemoryTelemetry::captureSystem().available_reclaimable_bytes > held + SIZE / 2;
    }
    AGR_CHECK(seen);
#endif
}

void testMemoryPressure(const Fixture& f) {
    ExpertCache c;
    std::string err;
    auto cfg = config(f, 120);
    cfg.watch_pressure = true;
    cfg.pin = false;
    MemoryTelemetry::setSimulatedAvailableBytesForTesting(64ull << 30, SystemMemoryPressure::NORMAL);
    AGR_CHECK(c.open(f.layout, cfg, err));
    std::map<uint32_t, ExpertCache::Chunk> live;
    bool hooks_ok = true;
    AGR_CHECK(c.setChunkHooks([&](const ExpertCache::Chunk& k) { hooks_ok &= k.data && live.emplace(k.id, k).second; return true; },
                              [&](const ExpertCache::Chunk& k) { hooks_ok &= live.erase(k.id) == 1; }));
    std::mt19937 rng(11);
    auto run = [&](int steps) {
        bool ok = true;
        for (int i = 0; i < steps; ++i) {
            const auto g = pick(rng, 5);
            c.prefetch((static_cast<uint32_t>(i) + 1) % LAYERS, g.data(), 5);
            ok &= use(c, f, static_cast<uint32_t>(i) % LAYERS, pick(rng, 8));
            c.tick(1);
        }
        return ok;
    };
    AGR_CHECK(run(200));
    const uint64_t full = c.stats().resident_bytes;
    AGR_CHECK(full == 120 * c.slotBytes());
    MemoryTelemetry::setSimulatedAvailableBytesForTesting(1ull << 30, SystemMemoryPressure::CRITICAL);
    AGR_CHECK(run(40));
    const auto s = c.stats();
    AGR_CHECK(s.resident_bytes < full * 2 / 3 && s.pressure_shrinks > 0);
    AGR_CHECK(s.resident_bytes >= EXPERTS * c.slotBytes());  // never below what one layer can need
    AGR_CHECK(run(200) && c.stats().resident_bytes <= s.resident_bytes);  // no regrowth under pressure
    MemoryTelemetry::setSimulatedAvailableBytesForTesting(64ull << 30, SystemMemoryPressure::NORMAL);
    AGR_CHECK(run(700));
    AGR_CHECK(c.stats().resident_bytes == full);
    // The system may report no pressure and still compress the cache. That makes it smaller, too, and for longer.
    MemoryTelemetry::setSimulatedDecompressedBytesForTesting(64ull << 30);
    AGR_CHECK(run(20));
    const uint64_t squeezed = c.stats().resident_bytes;
    AGR_CHECK(squeezed < full && squeezed >= full * 3 / 4);
    AGR_CHECK(run(700) && c.stats().resident_bytes == squeezed);
    AGR_CHECK(run(4000) && c.stats().resident_bytes == full);
    MemoryTelemetry::setSimulatedDecompressedBytesForTesting(0);
    // A device without room for it gets half of it back, which stays so for the time asked for and a while after that.
    const uint64_t back = c.giveBack(300);
    const uint64_t halved = c.stats().resident_bytes;
    AGR_CHECK(back > 0 && halved == full - back && halved >= full / 2 - 8 * c.slotBytes() && halved <= full * 2 / 3);
    AGR_CHECK(run(700) && c.stats().resident_bytes == halved);
    for (int i = 0; i < 5; ++i) (void)c.giveBack(0);
    AGR_CHECK(c.stats().resident_bytes >= EXPERTS * c.slotBytes() && run(8));
    AGR_CHECK(run(1200) && c.stats().resident_bytes == full);
    uint64_t hooked = 0;
    for (const auto& kv : live) hooked += kv.second.bytes;
    AGR_CHECK(hooks_ok && hooked == full);
    // The recommended size follows available memory, leaves a reserve, and never becomes nothing.
    const uint64_t ram = MemoryTelemetry::captureSystem().total_physical_bytes;
    uint64_t last = 0;
    for (uint64_t part : {16, 8, 4, 2, 1}) {
        MemoryTelemetry::setSimulatedAvailableBytesForTesting(ram / part, SystemMemoryPressure::NORMAL);
        const uint64_t budget = ExpertCache::recommendedBudget(ram / 10);
        AGR_CHECK(budget > 0 && budget >= last && budget < ram / part);
        last = budget;
    }
    MemoryTelemetry::clearSimulatedAvailableBytesForTesting();
    std::printf("  arena %llu KiB, under pressure %llu KiB\n", static_cast<unsigned long long>(full >> 10),
                static_cast<unsigned long long>(s.resident_bytes >> 10));
    c.setChunkHooks(nullptr, nullptr);

    // A device that refuses a chunk limits the arena instead of breaking it.
    ExpertCache d;
    AGR_CHECK(d.open(f.layout, config(f, 60), err));
    int accepted = 0;
    AGR_CHECK(d.setChunkHooks([&](const ExpertCache::Chunk&) { return ++accepted <= 5; }, nullptr));
    bool ok = true;
    for (uint32_t i = 0; i < 100; ++i) ok &= use(d, f, i % LAYERS, pick(rng, 8));
    AGR_CHECK(ok && d.stats().resident_bytes == 20 * d.slotBytes());
}

} // namespace

int main() {
    Fixture f;
    std::printf("=== Least recently used ===\n");
    testAgainstReferenceLru(f);
    std::printf("=== Pinning and capacity ===\n");
    testPinningAndCapacity(f);
    testDemotionAndLimit(f);
    std::printf("=== Prefetching ===\n");
    testPrefetch(f);
    testUselessPrefetchingStops(f);
    testInaccuratePrefetchingStaysWhenItHelps(f);
    testBatchesDoNotJudgePrefetching(f);
    testPrefetchingFollowsNeed(f);
    std::printf("=== Memory pressure ===\n");
    testStartUnderPressure(f);
    testReleasedMemoryCounts();
    testMemoryPressure(f);
    std::printf("=== Single reader thread ===\n");
    {
        ExpertCache c;
        std::string err;
        AGR_CHECK(c.open(f.layout, config(f, 16, 4, 1), err));
        std::mt19937 rng(5);
        bool ok = true;
        for (uint32_t i = 0; i < 200; ++i) {
            const auto g = pick(rng, 6);
            c.prefetch((i + 1) % LAYERS, g.data(), 6);
            ok &= use(c, f, i % LAYERS, pick(rng, 7));
        }
        AGR_CHECK(ok);
    }
    std::printf("=== Read errors ===\n");
    testReadErrors();  // last: it rewrites the files
    AGR_TEST_MAIN_END()
}
