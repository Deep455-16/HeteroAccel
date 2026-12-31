// tests/test_parallel_pool.cpp
// Every item of every parallel loop runs exactly once and before the call returns, for loop sizes
// around the thread count, idle gaps long enough for workers to sleep, and competing callers.

#include "mini_test.h"

#include "hydroxl/HydroXLOps.h"

#include <atomic>
#include <chrono>
#include <cstdint>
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
