// tests/hydroxl/test_parallel_pool.cpp
// Every item of every parallel loop runs exactly once and before the call returns, for loop sizes
// around the thread count, idle gaps long enough for workers to sleep, and competing callers.

#include "mini_test.h"

#include "hydroxl/HydroXLOps.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

using namespace agr::hydroxl;

namespace {

/// The context lives on the caller's stack, so a late worker touching an old job would be caught
/// by the counters here or by a sanitizer.
bool loopIsExact(uint32_t total, uint32_t chunk) {
    std::vector<uint32_t> hits(total, 0);
    struct Ctx { uint32_t* hits; uint32_t total; } ctx{hits.data(), total};
    hydroxl_parallel_for(total, chunk, [](uint32_t b, uint32_t e, void* p) {
        auto* c = static_cast<Ctx*>(p);
        for (uint32_t i = b; i < e && i < c->total; ++i) ++c->hits[i];
    }, &ctx);
    for (uint32_t h : hits) if (h != 1) return false;
    return true;
}

/// Work that arrives just as the workers fall asleep, after about 250 us without any. A wake-up that gets lost leaves the
/// caller waiting forever: on x86 this now and then stopped test_arch_parity until its time was up.
void testFallingAsleep() {
    using Clock = std::chrono::steady_clock;
    std::atomic<uint32_t> rounds{0};
    std::atomic<bool> done{false};
    std::thread watch([&] {
        uint32_t seen = 0;
        for (auto since = Clock::now(); !done; std::this_thread::sleep_for(std::chrono::milliseconds(20))) {
            if (rounds != seen) {
                seen = rounds;
                since = Clock::now();
            } else if (Clock::now() - since > std::chrono::seconds(60)) {
                std::cerr << "FAIL: a worker slept through a parallel loop, after " << seen << " of them\n" << std::flush;
                std::_Exit(1);
            }
        }
    });
    bool ok = true;
    uint32_t random = 1;
    for (const auto end = Clock::now() + std::chrono::seconds(2); Clock::now() < end; ++rounds) {
        random = random * 1103515245u + 12345u;
        const auto until = Clock::now() + std::chrono::nanoseconds(240000 + (random >> 16) % 25000);
        while (Clock::now() < until) {}
        ok &= loopIsExact(8, 1);
    }
    done = true;
    watch.join();
    AGR_CHECK(ok && rounds > 100);
    std::cout << "  " << rounds << " loops began as the workers fell asleep\n";
}

} // namespace

int main() {
    bool ok = true;
    for (uint32_t round = 0; round < 20000; ++round) ok &= loopIsExact(1u + (round * 7u) % 97u, 1u + round % 9u);
    AGR_CHECK(ok);
    for (uint32_t round = 0; round < 60; ++round) {
        std::this_thread::sleep_for(std::chrono::microseconds(100 + 20 * round));  // workers fall asleep
        ok &= loopIsExact(64, 1) && loopIsExact(3, 1);
    }
    AGR_CHECK(ok);
    testFallingAsleep();

    std::atomic<bool> all{true};
    std::vector<std::thread> callers;
    for (int t = 0; t < 4; ++t) {
        callers.emplace_back([&all, t] {
            for (uint32_t r = 0; r < 4000; ++r) if (!loopIsExact(1u + (r + static_cast<uint32_t>(t)) % 50u, 2)) all = false;
        });
    }
    for (auto& c : callers) c.join();
    AGR_CHECK(all.load());
    AGR_TEST_MAIN_END()
}
