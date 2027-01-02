// src/hydroxl/ExpertCache.h
// Keeps the experts of a mixture-of-experts model that is larger than memory in a bounded
// arena, and reads the others from the model file when they are selected.
//
// Policy: least recently used. On recorded Qwen3-Coder-Next routing it missed fewer experts
// than every frequency-based variant tried (docs/design/EXPERT_CACHE.md).
//
// The arena grows in chunks while the system reports no memory pressure, and shrinks when it
// does. Reads bypass the page cache where the system allows it, so an expert is not held twice.
//
// Threading: one inference thread calls everything public; worker threads only read files.

#pragma once

#include "hydroxl/ExpertStats.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace agr {
namespace hydroxl {

class DirectFile;

/// Weights of one resident expert. Valid from acquire() to the matching release().
struct ExpertWeights {
    const uint8_t* gate = nullptr;
    const uint8_t* up   = nullptr;
    const uint8_t* down = nullptr;
};

class ExpertCache {
public:
    /// Where one expert tensor of one layer lies: expert i starts at offset + i * slice_bytes.
    struct TensorPlace {
        uint64_t file_offset = 0;
        uint64_t slice_bytes = 0;
        uint32_t file = 0;
    };
    struct Layout {
        std::vector<std::string> files;
        std::vector<TensorPlace> tensors;   ///< [layer * 3 + {gate, up, down}]
        uint32_t n_experts = 0;
    };
    struct Config {
        uint64_t budget_bytes = 0;          ///< Upper limit of the arena
        uint32_t io_threads   = 8;
        uint32_t chunk_slots  = 64;         ///< Experts per arena allocation
        bool     watch_pressure = true;
        bool     pin = true;                ///< Keep the arena in memory where the system permits; a GPU does so itself
    };
    /// One arena allocation. `id` is unique over the cache's lifetime.
    struct Chunk {
        uint32_t id    = 0;
        uint8_t* data  = nullptr;
        size_t   bytes = 0;
    };

    ExpertCache();
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    bool open(Layout layout, const Config& cfg, std::string& error);

    /// Called after a chunk is allocated and before it is freed, so that a GPU backend can make the
    /// memory visible to its device. Returning false from `added` refuses the chunk and ends growth.
    /// Existing chunks are reported at once.
    bool setChunkHooks(std::function<bool(const Chunk&)> added, std::function<void(const Chunk&)> removed);

    /// A GPU backend forbids growth while its device may be using the arena, and instead makes room
    /// for `slots` more experts beforehand. Returns how many can be loaded without evicting.
    void     allowGrowth(bool allowed);
    /// Hold at most this many experts. Call before the first use; lets tests have a small cache with a large budget.
    void limit(uint32_t slots);
    uint32_t reserve(uint32_t slots);

    /// Make `n` distinct experts of `layer` resident and pin them. Blocks until all are read.
    /// On failure (read error, or more experts than fit) nothing stays pinned.
    bool acquire(uint32_t layer, const uint32_t* ids, uint32_t n, ExpertWeights* out, std::string& error);
    void release(uint32_t layer, const uint32_t* ids, uint32_t n);
    /// The next experts to be replaced: these, if nothing has them pinned.
    void demote(uint32_t layer, const uint32_t* ids, uint32_t n);

    /// Start reading the experts `layer` will probably need. Never blocks and never affects results.
    /// Whatever has not begun when `layer` is acquired, and is not needed then, is cancelled.
    /// `always`: also while prefetchWorthwhile() is false, which judges single tokens only.
    void prefetch(uint32_t layer, const uint32_t* ids, uint32_t n, bool always = false);
    /// False while prefetching costs more than it saves: when layers wait about as often as they
    /// would without it, or when nearly everything selected would be in memory anyway and wrong
    /// guesses would only displace it.
    bool prefetchWorthwhile() const { return prefetch_helps_ && prefetch_needed_; }

    /// Frees half of the arena, but keeps room for one layer, and does not grow again for `hold` tokens and some more: the
    /// device had no room for it. Call with nothing pinned and the device idle. Returns the bytes freed.
    uint64_t giveBack(uint32_t hold);

    /// Call once per forward pass: reacts to memory pressure.
    void tick(uint32_t tokens);

    ExpertCacheStats stats() const;
    void             resetStats();
    void             addExecutionTime(uint64_t ns) { s_.execution_ns += ns; }

    uint32_t residentCapacity() const { std::lock_guard<std::mutex> lk(m_); return live_slots_; }  ///< Experts the arena holds now
    uint32_t capacity() const { return max_slots_; }   ///< Experts the budget allows
    uint64_t slotBytes() const { return slot_bytes_; }

    /// Arena limit for this machine, given what else the process needs to keep in memory.
    static uint64_t recommendedBudget(uint64_t other_bytes);

private:
    using Clock = std::chrono::steady_clock;
    enum class State : uint8_t { ABSENT, LOADING, READY };
    static constexpr uint32_t kNone = UINT32_MAX;

    struct Expert {
        uint32_t slot = kNone;
        uint32_t last_token = kNone;
        uint32_t uses = 0;
        State    state = State::ABSENT;
        uint8_t  reads_left = 0, reads_started = 0;
        bool     failed = false;
        bool     speculative = false;       ///< Prefetched, and its layer has not run since
        bool     demanded = false;          ///< Its reads are in the demand queue
        Clock::time_point requested;
    };
    struct Slot {
        uint8_t* data = nullptr;
        uint32_t expert = kNone;            ///< layer * n_experts + id
        uint32_t chunk = kNone;
        uint32_t pins = 0;
        uint32_t prev = kNone, next = kNone;
        bool     linked = false;            ///< In the recency list: resident and not pinned
    };
    /// Which experts a cache of this size would hold if nothing was ever prefetched. Ids only.
    struct Shadow {
        std::vector<uint32_t> prev, next;   ///< Circular list; the last element is the anchor
        uint32_t size = 0;
        void reset(uint32_t experts);
        bool touch(uint32_t expert);        ///< Returns whether it was present; makes it the newest
        void trim(uint32_t capacity);
    };
    struct Read {
        uint32_t expert;
        uint32_t tensor;
    };

    void worker();
    bool readTensor(const Read& r, uint8_t* slot, uint64_t& bytes) const;
    uint64_t dataOffset(uint32_t expert, uint32_t tensor) const;  ///< Within a slot
    // m_ is held by the caller of everything below.
    uint32_t takeSlot();
    bool     grow();
    bool     freeOneChunk();
    void     evict(uint32_t slot);
    void     unlink(uint32_t slot);
    void     pushFront(uint32_t slot);
    void     pushBack(uint32_t slot);
    void     startLoad(uint32_t expert, uint32_t slot, bool speculative);
    void     finishLoad(uint32_t expert);
    void     demand(uint32_t expert);
    void     settlePrefetches(uint32_t layer);
    void     unpin(uint32_t expert);

    Layout   layout_;
    Config   cfg_;
    uint32_t page_ = 4096, max_slots_ = 0, limit_slots_ = 0, floor_slots_ = 0, live_slots_ = 0;
    uint64_t slot_bytes_ = 0, region_[3] = {0, 0, 0};
    std::vector<std::unique_ptr<DirectFile>> files_;

    mutable std::mutex      m_;
    std::condition_variable work_cv_, done_cv_;
    std::deque<Read>        demand_q_, prefetch_q_;
    std::vector<Expert>     experts_;
    std::vector<Slot>       slots_;
    std::vector<uint32_t>   free_;
    std::vector<Chunk>      chunks_;        ///< Indexed by id; data is null once freed
    std::vector<std::vector<uint32_t>> wanted_, predicted_;  ///< Per layer
    uint32_t head_ = kNone, tail_ = kNone;  ///< Most and least recently used
    uint32_t token_ = 0, next_check_ = 0, grow_after_ = 0;
    uint32_t last_check_ = 0;
    uint64_t decompressed_ = 0;             ///< By this process, at the last check
    uint32_t reads_active_ = 0, prefetch_active_ = 0;
    Clock::time_point io_since_;
    bool     stop_ = false, hook_refused_ = false, growth_allowed_ = true;
    bool     compressible_ = false;         ///< Part of the arena could not be pinned
    std::function<bool(const Chunk&)> chunk_added_;
    std::function<void(const Chunk&)> chunk_removed_;
    std::vector<std::thread> workers_;
    ExpertCacheStats s_;

    Shadow   shadow_;
    uint64_t shadow_misses_ = 0, shadow_selections_ = 0;  ///< Since the last check
    uint32_t shadow_check_ = 0;
    bool     prefetch_helps_ = true, prefetch_needed_ = true;
    uint32_t prefetch_review_ = 0;
    uint64_t review_blocked_ = 0, review_shadow_ = 0;
};

} // namespace hydroxl
} // namespace agr
