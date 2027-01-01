// src/hydroxl/ExpertCache.cpp
#include "hydroxl/ExpertCache.h"

#include "hardware/MemoryTelemetry.h"

#include <algorithm>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <filesystem>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace agr {
namespace hydroxl {

namespace {

/// More than this decompressed per token means that the system compresses the cache to keep other things. Measured:
/// about 1.5 MB when it fits, 110 to 160 MB when it does not, which more than halves the speed.
constexpr uint64_t kMaxDecompressedPerToken = 16ull << 20;
constexpr uint32_t kSqueezeHoldTokens = 4096;    ///< No regrowth after that for
constexpr uint32_t kPressureCheckTokens = 16;   ///< How often tick() looks at the system
constexpr uint32_t kShrinkHoldTokens    = 512;  ///< No regrowth for this long after shrinking
constexpr uint32_t kPrefetchReviewTokens = 64;
constexpr uint32_t kPrefetchRetryTokens  = 256;
constexpr uint32_t kShadowCheckTokens    = 8;
constexpr double   kMinShadowMissRate    = 0.02;  ///< Below this, prefetching displaces more than it brings
constexpr uint64_t kGiB = 1ull << 30;

uint64_t alignUp(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

uint64_t elapsedNs(std::chrono::steady_clock::time_point t) {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count());
}

uint32_t pageSize() {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize;
#else
    return static_cast<uint32_t>(::sysconf(_SC_PAGESIZE));
#endif
}

uint8_t* allocPages(size_t bytes) {
#if defined(_WIN32)
    return static_cast<uint8_t*>(VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
#else
    void* p = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return p == MAP_FAILED ? nullptr : static_cast<uint8_t*>(p);
#endif
}

void freePages(uint8_t* p, size_t bytes) {
#if defined(_WIN32)
    (void)bytes;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    ::munmap(p, bytes);
#endif
}

/// Asks the system not to compress or swap these pages out in favour of its file cache; freePages() undoes it. Where
/// that is not permitted, nothing changes and tick() watches for compression.
bool keepResident(uint8_t* p, size_t bytes) {
#if defined(_WIN32)
    (void)p;
    (void)bytes;
    return false;
#else
    return ::mlock(p, bytes) == 0;
#endif
}

/// Keep this much available for the system and other programs.
uint64_t systemReserve(uint64_t physical) { return std::max<uint64_t>(physical / 8, kGiB); }

} // namespace

/// Positional reads from several threads, without filling the page cache where possible.
class DirectFile {
public:
    explicit DirectFile(const std::string& path) {
#if defined(_WIN32)
        h_ = CreateFileW(std::filesystem::u8path(path).wstring().c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                         OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
#if defined(__APPLE__)
        if (fd_ >= 0) {
            (void)::fcntl(fd_, F_NOCACHE, 1);
            (void)::fcntl(fd_, F_RDAHEAD, 0);
        }
#endif
#endif
    }
    ~DirectFile() {
#if defined(_WIN32)
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    bool ok() const {
#if defined(_WIN32)
        return h_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    /// Read up to `bytes`; true once at least `needed` of them arrived (the file may end earlier).
    bool read(uint64_t offset, uint8_t* dst, size_t bytes, size_t needed) const {
        size_t got = 0;
        while (got < bytes) {
#if defined(_WIN32)
            OVERLAPPED o{};
            o.Offset     = static_cast<DWORD>(offset + got);
            o.OffsetHigh = static_cast<DWORD>((offset + got) >> 32);
            DWORD n = 0;
            if (!ReadFile(h_, dst + got, static_cast<DWORD>(std::min<size_t>(bytes - got, 1u << 30)), &n, &o) || n == 0) break;
#else
            const ssize_t n = ::pread(fd_, dst + got, bytes - got, static_cast<off_t>(offset + got));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) break;
#endif
            got += static_cast<size_t>(n);
        }
        return got >= needed;
    }

private:
#if defined(_WIN32)
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

ExpertCache::ExpertCache() = default;

ExpertCache::~ExpertCache() {
    {
        std::lock_guard<std::mutex> lk(m_);
        stop_ = true;
    }
    work_cv_.notify_all();
    for (auto& t : workers_) t.join();
    for (auto& c : chunks_) {
        if (!c.data) continue;
        if (chunk_removed_) chunk_removed_(c);
        freePages(c.data, c.bytes);
    }
}

uint64_t ExpertCache::recommendedBudget(uint64_t other_bytes) {
    MemoryTelemetry::awaitCurrentReading();  // the model used before may have been closed just now
    const auto sys = MemoryTelemetry::captureSystem();
    const uint64_t spoken_for = other_bytes + systemReserve(sys.total_physical_bytes);
    const uint64_t left = sys.available_reclaimable_bytes > spoken_for ? sys.available_reclaimable_bytes - spoken_for : 0;
    // Short of memory, a small cache still beats letting the system page the experts.
    const uint64_t least = std::min(sys.total_physical_bytes / 16, sys.available_reclaimable_bytes / 3);
    return std::min(std::max(left, least), sys.total_physical_bytes / 2);
}

bool ExpertCache::open(Layout layout, const Config& cfg, std::string& error) {
    layout_ = std::move(layout);
    cfg_ = cfg;
    cfg_.io_threads = std::max(1u, cfg.io_threads);
    cfg_.chunk_slots = std::max(1u, cfg.chunk_slots);
    const uint32_t layers = static_cast<uint32_t>(layout_.tensors.size() / 3);
    if (layers == 0 || layout_.n_experts == 0 || layout_.tensors.size() % 3 != 0) {
        error = "Expert cache: the model has no expert tensors";
        return false;
    }
    page_ = std::max(4096u, pageSize());
    slot_bytes_ = 0;
    for (uint32_t t = 0; t < 3; ++t) {
        uint64_t largest = 0;
        for (uint32_t l = 0; l < layers; ++l) {
            const TensorPlace& p = layout_.tensors[l * 3 + t];
            if (p.slice_bytes == 0 || p.file >= layout_.files.size()) {
                error = "Expert cache: layer " + std::to_string(l) + " has no expert weights";
                return false;
            }
            largest = std::max(largest, p.slice_bytes);
        }
        region_[t] = slot_bytes_;
        slot_bytes_ += alignUp(largest + page_ - 1, page_);  // whole pages around an unaligned slice
    }
    max_slots_ = static_cast<uint32_t>(std::min<uint64_t>(cfg_.budget_bytes / slot_bytes_, static_cast<uint64_t>(layers) * layout_.n_experts));
    cfg_.chunk_slots = std::min(cfg_.chunk_slots, std::max(1u, max_slots_));
    floor_slots_ = std::min(max_slots_, layout_.n_experts);
    if (max_slots_ < 2) {
        error = "Expert cache: a budget of " + std::to_string(cfg_.budget_bytes >> 20) + " MiB holds fewer than two experts";
        return false;
    }
    limit_slots_ = max_slots_;
    decompressed_ = MemoryTelemetry::captureProcess().decompressed_bytes;
    for (const auto& path : layout_.files) {
        files_.push_back(std::make_unique<DirectFile>(path));
        if (!files_.back()->ok()) {
            error = "Expert cache: cannot open " + path;
            return false;
        }
    }
    experts_.assign(static_cast<size_t>(layers) * layout_.n_experts, {});
    shadow_.reset(static_cast<uint32_t>(experts_.size()));
    wanted_.assign(layers, {});
    predicted_.assign(layers, {});
    for (uint32_t i = 0; i < cfg_.io_threads; ++i) workers_.emplace_back([this] { worker(); });
    return true;
}

bool ExpertCache::setChunkHooks(std::function<bool(const Chunk&)> added, std::function<void(const Chunk&)> removed) {
    std::lock_guard<std::mutex> lk(m_);
    for (const auto& c : chunks_) {
        if (c.data && added && !added(c)) return false;
    }
    chunk_added_ = std::move(added);
    chunk_removed_ = std::move(removed);
    hook_refused_ = false;
    return true;
}

// ---------------------------------------------------------------- recency list

void ExpertCache::unlink(uint32_t i) {
    Slot& s = slots_[i];
    if (!s.linked) return;
    (s.prev == kNone ? head_ : slots_[s.prev].next) = s.next;
    (s.next == kNone ? tail_ : slots_[s.next].prev) = s.prev;
    s.prev = s.next = kNone;
    s.linked = false;
}

void ExpertCache::pushFront(uint32_t i) {
    Slot& s = slots_[i];
    s.prev = kNone;
    s.next = head_;
    (head_ == kNone ? tail_ : slots_[head_].prev) = i;
    head_ = i;
    s.linked = true;
}

void ExpertCache::pushBack(uint32_t i) {
    Slot& s = slots_[i];
    s.next = kNone;
    s.prev = tail_;
    (tail_ == kNone ? head_ : slots_[tail_].next) = i;
    tail_ = i;
    s.linked = true;
}

// ---------------------------------------------------------------- arena

bool ExpertCache::grow() {
    if (!growth_allowed_ || live_slots_ >= limit_slots_ || hook_refused_) return false;
    // What one layer may need is not optional, whatever the system reports: a model can be started under pressure.
    if (token_ < grow_after_ && live_slots_ >= floor_slots_) return false;
    const uint32_t count = std::min(cfg_.chunk_slots, limit_slots_ - live_slots_);
    Chunk c;
    c.id = static_cast<uint32_t>(chunks_.size());
    c.bytes = static_cast<size_t>(count) * slot_bytes_;
    if (cfg_.watch_pressure && live_slots_ >= floor_slots_) {
        const auto sys = MemoryTelemetry::captureSystem();
        if (sys.pressure != SystemMemoryPressure::NORMAL ||
            sys.available_reclaimable_bytes < c.bytes + systemReserve(sys.total_physical_bytes) / 2) {
            ++s_.growth_refusals;
            grow_after_ = token_ + kPressureCheckTokens;
            return false;
        }
    }
    c.data = allocPages(c.bytes);
    if (c.data && !(cfg_.pin && (chunk_added_ || keepResident(c.data, c.bytes)))) compressible_ = true;
    if (c.data && chunk_added_ && !chunk_added_(c)) {
        freePages(c.data, c.bytes);
        c.data = nullptr;
        hook_refused_ = true;
    }
    if (!c.data) {
        ++s_.growth_refusals;
        grow_after_ = token_ + kPressureCheckTokens;
        return false;
    }
    chunks_.push_back(c);
    for (uint32_t i = 0; i < count; ++i) {
        Slot s;
        s.data = c.data + static_cast<size_t>(i) * slot_bytes_;
        s.chunk = c.id;
        free_.push_back(static_cast<uint32_t>(slots_.size()));
        slots_.push_back(s);
    }
    live_slots_ += count;
    return true;
}

void ExpertCache::allowGrowth(bool allowed) {
    std::lock_guard<std::mutex> lk(m_);
    growth_allowed_ = allowed;
}

void ExpertCache::limit(uint32_t slots) {
    std::lock_guard<std::mutex> lk(m_);
    max_slots_ = limit_slots_ = std::max(live_slots_, std::min(max_slots_, std::max(2u, slots)));
    floor_slots_ = std::min(floor_slots_, max_slots_);
}

uint32_t ExpertCache::reserve(uint32_t slots) {
    std::lock_guard<std::mutex> lk(m_);
    while (free_.size() < slots && grow()) {}
    return static_cast<uint32_t>(free_.size());
}

void ExpertCache::evict(uint32_t i) {
    Slot& s = slots_[i];
    unlink(i);
    Expert& e = experts_[s.expert];
    e.state = State::ABSENT;
    e.slot = kNone;
    s.expert = kNone;
    ++s_.evictions;
}

bool ExpertCache::freeOneChunk() {
    for (size_t k = chunks_.size(); k-- > 0;) {
        Chunk& c = chunks_[k];
        if (!c.data) continue;
        uint32_t count = 0;
        bool busy = false;
        for (const Slot& s : slots_) {
            if (s.chunk != c.id) continue;
            ++count;
            busy |= s.expert != kNone && !s.linked;  // pinned or being read
        }
        if (busy) continue;
        free_.erase(std::remove_if(free_.begin(), free_.end(), [&](uint32_t i) { return slots_[i].chunk == c.id; }), free_.end());
        for (uint32_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].chunk != c.id) continue;
            if (slots_[i].expert != kNone) evict(i);
            slots_[i] = Slot{};  // never reused: indices stay stable
        }
        if (chunk_removed_) chunk_removed_(c);
        freePages(c.data, c.bytes);
        c.data = nullptr;
        live_slots_ -= count;
        return true;
    }
    return false;
}

void ExpertCache::Shadow::reset(uint32_t experts) {
    prev.assign(experts + 1, kNone);
    next.assign(experts + 1, kNone);
    prev[experts] = next[experts] = experts;
    size = 0;
}

bool ExpertCache::Shadow::touch(uint32_t x) {
    const uint32_t anchor = static_cast<uint32_t>(prev.size()) - 1;
    const bool present = prev[x] != kNone;
    if (present) {
        next[prev[x]] = next[x];
        prev[next[x]] = prev[x];
    } else {
        ++size;
    }
    prev[x] = anchor;
    next[x] = next[anchor];
    prev[next[x]] = x;
    next[anchor] = x;
    return present;
}

void ExpertCache::Shadow::trim(uint32_t capacity) {
    const uint32_t anchor = static_cast<uint32_t>(prev.size()) - 1;
    for (; size > capacity; --size) {
        const uint32_t x = prev[anchor];
        prev[anchor] = prev[x];
        next[prev[x]] = anchor;
        prev[x] = next[x] = kNone;
    }
}

uint32_t ExpertCache::takeSlot() {
    if (free_.empty()) (void)grow();
    if (!free_.empty()) {
        const uint32_t i = free_.back();
        free_.pop_back();
        return i;
    }
    const uint32_t i = tail_;
    if (i != kNone) evict(i);
    return i;
}

// ---------------------------------------------------------------- reading

uint64_t ExpertCache::dataOffset(uint32_t expert, uint32_t tensor) const {
    const uint32_t layer = expert / layout_.n_experts, id = expert % layout_.n_experts;
    const TensorPlace& p = layout_.tensors[layer * 3 + tensor];
    return region_[tensor] + (p.file_offset + id * p.slice_bytes) % page_;
}

bool ExpertCache::readTensor(const Read& r, uint8_t* slot, uint64_t& bytes) const {
    const uint32_t layer = r.expert / layout_.n_experts, id = r.expert % layout_.n_experts;
    const TensorPlace& p = layout_.tensors[layer * 3 + r.tensor];
    const uint64_t begin = p.file_offset + id * p.slice_bytes, lead = begin % page_;
    bytes = alignUp(lead + p.slice_bytes, page_);
    return files_[p.file]->read(begin - lead, slot + region_[r.tensor], static_cast<size_t>(bytes),
                                static_cast<size_t>(lead + p.slice_bytes));
}

void ExpertCache::worker() {
    std::unique_lock<std::mutex> lk(m_);
    for (;;) {
        // Two threads stay free for experts that are needed right now.
        const auto canPrefetch = [&] { return !prefetch_q_.empty() && prefetch_active_ + 2 < std::max(3u, cfg_.io_threads); };
        work_cv_.wait(lk, [&] { return stop_ || !demand_q_.empty() || canPrefetch(); });
        if (stop_) return;
        const bool speculative = demand_q_.empty();
        auto& q = speculative ? prefetch_q_ : demand_q_;
        const Read r = q.front();
        q.pop_front();
        ++experts_[r.expert].reads_started;
        uint8_t* slot = slots_[experts_[r.expert].slot].data;
        prefetch_active_ += speculative;
        if (reads_active_++ == 0) io_since_ = Clock::now();
        lk.unlock();

        uint64_t bytes = 0;
        const bool ok = readTensor(r, slot, bytes);

        lk.lock();
        if (--reads_active_ == 0) s_.io_busy_ns += elapsedNs(io_since_);
        prefetch_active_ -= speculative;
        s_.bytes_read += bytes;
        Expert& e = experts_[r.expert];
        e.failed |= !ok;
        if (--e.reads_left == 0) finishLoad(r.expert);
        if (speculative && !prefetch_q_.empty()) work_cv_.notify_one();
    }
}

void ExpertCache::startLoad(uint32_t x, uint32_t slot, bool speculative) {
    Expert& e = experts_[x];
    e.slot = slot;
    e.state = State::LOADING;
    e.reads_left = 3;
    e.reads_started = 0;
    e.failed = false;
    e.speculative = speculative;
    e.demanded = !speculative;
    e.requested = Clock::now();
    slots_[slot].expert = x;
    for (uint32_t t = 0; t < 3; ++t) (speculative ? prefetch_q_ : demand_q_).push_back({x, t});
}

void ExpertCache::finishLoad(uint32_t x) {
    Expert& e = experts_[x];
    ++s_.experts_read;
    s_.read_latency_ns += elapsedNs(e.requested);
    if (e.failed && slots_[e.slot].pins == 0) {  // a prefetch nobody waits for: retried on demand
        slots_[e.slot].expert = kNone;
        free_.push_back(e.slot);
        e.slot = kNone;
        e.state = State::ABSENT;
    } else {
        e.state = State::READY;
        if (slots_[e.slot].pins == 0) pushFront(e.slot);
    }
    done_cv_.notify_all();
}

void ExpertCache::demand(uint32_t x) {
    if (experts_[x].demanded) return;
    experts_[x].demanded = true;
    for (size_t i = 0; i < prefetch_q_.size();) {
        if (prefetch_q_[i].expert == x) {
            demand_q_.push_back(prefetch_q_[i]);
            prefetch_q_.erase(prefetch_q_.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

// ---------------------------------------------------------------- inference side

void ExpertCache::settlePrefetches(uint32_t layer) {
    for (uint32_t x : wanted_[layer]) {
        Expert& e = experts_[x];
        if (!e.speculative) continue;  // used, or already evicted
        e.speculative = false;
        if (e.state == State::LOADING && e.reads_started == 0) {
            prefetch_q_.erase(std::remove_if(prefetch_q_.begin(), prefetch_q_.end(), [&](const Read& r) { return r.expert == x; }),
                              prefetch_q_.end());
            slots_[e.slot].expert = kNone;
            free_.push_back(e.slot);
            e.slot = kNone;
            e.state = State::ABSENT;
            ++s_.prefetch_cancelled;
        } else {
            ++s_.prefetch_unused;
        }
    }
    wanted_[layer].clear();
}

void ExpertCache::unpin(uint32_t x) {
    Slot& s = slots_[experts_[x].slot];
    if (--s.pins == 0 && experts_[x].state == State::READY) pushFront(experts_[x].slot);
}

bool ExpertCache::acquire(uint32_t layer, const uint32_t* ids, uint32_t n, ExpertWeights* out, std::string& error) {
    const uint32_t base = layer * layout_.n_experts;
    std::unique_lock<std::mutex> lk(m_);
    if (!predicted_[layer].empty()) {
        for (uint32_t i = 0; i < n; ++i) {
            s_.predicted_right += std::find(predicted_[layer].begin(), predicted_[layer].end(), ids[i]) != predicted_[layer].end();
        }
        s_.predicted += predicted_[layer].size();
        s_.prediction_targets += n;
        predicted_[layer].clear();
    }
    // Pin what is present before looking for room, so that it cannot be evicted for the rest.
    std::vector<uint32_t> absent;
    bool queued = false;
    uint64_t late = 0, shadow_missed = 0;
    for (uint32_t i = 0; i < n; ++i) {
        Expert& e = experts_[base + ids[i]];
        if (e.state == State::ABSENT) {
            absent.push_back(base + ids[i]);
            ++s_.misses;
        } else {
            if (e.state == State::READY) {
                ++s_.hits;
                s_.prefetch_hits += e.speculative;
                unlink(e.slot);
            } else {
                ++s_.late;
                ++late;
                demand(base + ids[i]);
                queued = true;
            }
            if (e.speculative) {
                ++s_.prefetch_used;
                e.speculative = false;
            }
            ++slots_[e.slot].pins;
        }
        if (e.last_token != kNone && token_ > e.last_token) {
            uint32_t b = 0;
            for (uint32_t d = token_ - e.last_token; d > 1 && b + 1 < ExpertCacheStats::kReuseBuckets; d >>= 1) ++b;
            ++s_.reuse[b];
        }
        e.last_token = token_;
        ++e.uses;
        shadow_missed += !shadow_.touch(base + ids[i]);
    }
    shadow_misses_ += shadow_missed;
    shadow_selections_ += n;
    if (prefetchWorthwhile()) {
        review_blocked_ += 2 * absent.size() + late;  // a read already under way costs about half the wait
        review_shadow_  += 2 * shadow_missed;
    }
    shadow_.trim(hook_refused_ || token_ < grow_after_ ? live_slots_ : limit_slots_);
    settlePrefetches(layer);
    bool full = false;
    size_t started = 0;
    for (; started < absent.size(); ++started) {
        uint32_t slot = takeSlot();
        // Prefetches for later layers may hold the last slots: wait for them instead of failing.
        while (slot == kNone && reads_active_ + demand_q_.size() + prefetch_q_.size() > 0) {
            work_cv_.notify_all();
            done_cv_.wait(lk);
            slot = takeSlot();
        }
        if (slot == kNone) {
            full = true;
            break;
        }
        startLoad(absent[started], slot, false);
        ++slots_[slot].pins;
    }
    if (started > 0 || queued) {
        work_cv_.notify_all();
        const auto t0 = Clock::now();
        done_cv_.wait(lk, [&] {
            for (uint32_t i = 0; i < n; ++i) {
                if (experts_[base + ids[i]].state == State::LOADING) return false;
            }
            return true;
        });
        s_.stall_ns += elapsedNs(t0);
    }
    bool failed = false;
    for (uint32_t i = 0; i < n; ++i) {
        const Expert& e = experts_[base + ids[i]];
        failed |= e.state == State::READY && e.failed;
    }
    if (full || failed) {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t x = base + ids[i];
            Expert& e = experts_[x];
            if (e.state != State::READY) continue;
            unpin(x);
            if (e.failed) {  // its contents are incomplete
                const uint32_t slot = e.slot;
                evict(slot);
                free_.push_back(slot);
                e.failed = false;
            }
        }
        error = failed ? "Reading expert weights of layer " + std::to_string(layer) + " from the model file failed"
                       : "The expert cache (" + std::to_string(max_slots_) + " experts) is too small for the " +
                             std::to_string(n) + " experts layer " + std::to_string(layer) + " needs at once";
        return false;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t x = base + ids[i];
        const uint8_t* d = slots_[experts_[x].slot].data;
        out[i] = {d + dataOffset(x, 0), d + dataOffset(x, 1), d + dataOffset(x, 2)};
    }
    return true;
}

void ExpertCache::release(uint32_t layer, const uint32_t* ids, uint32_t n) {
    std::lock_guard<std::mutex> lk(m_);
    for (uint32_t i = 0; i < n; ++i) unpin(layer * layout_.n_experts + ids[i]);
}

void ExpertCache::demote(uint32_t layer, const uint32_t* ids, uint32_t n) {
    std::lock_guard<std::mutex> lk(m_);
    for (uint32_t i = 0; i < n; ++i) {
        const Expert& e = experts_[layer * layout_.n_experts + ids[i]];
        if (e.slot == kNone || !slots_[e.slot].linked) continue;
        unlink(e.slot);
        pushBack(e.slot);
    }
}

void ExpertCache::prefetch(uint32_t layer, const uint32_t* ids, uint32_t n, bool always) {
    std::lock_guard<std::mutex> lk(m_);
    const uint32_t base = layer * layout_.n_experts;
    bool queued = false;
    for (uint32_t i = 0; i < n; ++i) {
        predicted_[layer].push_back(ids[i]);
        const uint32_t x = base + ids[i];
        if (!(always || prefetchWorthwhile()) || experts_[x].state != State::ABSENT) continue;
        const uint32_t slot = takeSlot();
        if (slot == kNone) break;
        startLoad(x, slot, true);
        wanted_[layer].push_back(x);
        ++s_.prefetch_issued;
        queued = true;
    }
    if (queued) work_cv_.notify_all();
}

void ExpertCache::tick(uint32_t tokens) {
    std::lock_guard<std::mutex> lk(m_);
    token_ += tokens;
    s_.tokens += tokens;
    if (tokens > 1 && prefetch_helps_) {
        // A batch selects too much at once to be fetched ahead. That says nothing about single tokens.
        review_blocked_ = review_shadow_ = 0;
        prefetch_review_ = token_ + kPrefetchReviewTokens;
    }
    if (token_ >= prefetch_review_) {
        // The shadow cache tells how often layers would have waited without prefetching;
        // it has to save at least a tenth of that. How many guesses are right says nothing about this.
        if (prefetch_helps_ && review_blocked_ >= 64 && 10 * review_blocked_ > 9 * review_shadow_) {
            prefetch_helps_ = false;
            prefetch_review_ = token_ + kPrefetchRetryTokens;
        } else {
            prefetch_helps_ = true;
            prefetch_review_ = token_ + kPrefetchReviewTokens;
        }
        review_blocked_ = review_shadow_ = 0;
    }
    if (token_ >= shadow_check_ && shadow_selections_ > 0) {
        prefetch_needed_ = static_cast<double>(shadow_misses_) >= kMinShadowMissRate * static_cast<double>(shadow_selections_);
        shadow_misses_ = shadow_selections_ = 0;
        shadow_check_ = token_ + kShadowCheckTokens;
    }
    if (!cfg_.watch_pressure || token_ < next_check_) return;
    next_check_ = token_ + kPressureCheckTokens;
    const auto pressure = MemoryTelemetry::captureSystem().pressure;
    const uint64_t decompressed = MemoryTelemetry::captureProcess().decompressed_bytes;
    const bool squeezed = compressible_ && live_slots_ > floor_slots_ && decompressed > decompressed_ && (decompressed - decompressed_) / (token_ - last_check_) > kMaxDecompressedPerToken;
    decompressed_ = decompressed;
    last_check_ = token_;
    if (pressure == SystemMemoryPressure::NORMAL && !squeezed) {
        if (token_ >= grow_after_) limit_slots_ = max_slots_;
        return;
    }
    const uint32_t keep = pressure == SystemMemoryPressure::CRITICAL ? live_slots_ / 2 : live_slots_ - live_slots_ / 8;
    const uint32_t target = std::max(floor_slots_, keep);
    bool freed = false;
    while (live_slots_ > target && freeOneChunk()) freed = true;
    limit_slots_ = std::max(live_slots_, floor_slots_);
    grow_after_ = std::max(grow_after_, token_ + (squeezed ? kSqueezeHoldTokens : kShrinkHoldTokens));
    s_.pressure_shrinks += freed;
}

uint64_t ExpertCache::giveBack(uint32_t hold) {
    std::lock_guard<std::mutex> lk(m_);
    const uint32_t before = live_slots_, target = std::max(floor_slots_, live_slots_ / 2);
    while (live_slots_ > target && freeOneChunk()) {}
    limit_slots_ = std::max(live_slots_, floor_slots_);
    grow_after_ = std::max(grow_after_, token_ + hold + kShrinkHoldTokens);
    s_.pressure_shrinks += live_slots_ < before;
    return static_cast<uint64_t>(before - live_slots_) * slot_bytes_;
}

ExpertCacheStats ExpertCache::stats() const {
    std::lock_guard<std::mutex> lk(m_);
    ExpertCacheStats r = s_;
    r.active = true;
    r.budget_bytes = static_cast<uint64_t>(max_slots_) * slot_bytes_;
    r.resident_bytes = static_cast<uint64_t>(live_slots_) * slot_bytes_;
    r.total_experts = static_cast<uint32_t>(experts_.size());
    for (uint32_t t = 0; t < 3; ++t) r.expert_bytes += layout_.tensors[t].slice_bytes;
    std::vector<uint32_t> uses;
    uses.reserve(experts_.size());
    uint64_t total = 0, top = 0;
    for (const Expert& e : experts_) {
        uses.push_back(e.uses);
        total += e.uses;
        r.distinct_used += e.uses > 0;
        r.resident_experts += e.state == State::READY;
    }
    const auto tenth = uses.begin() + static_cast<std::ptrdiff_t>(uses.size() / 10);
    std::nth_element(uses.begin(), tenth, uses.end(), [](uint32_t a, uint32_t b) { return a > b; });
    for (auto it = uses.begin(); it != tenth; ++it) top += *it;
    r.top_tenth_share = total ? static_cast<double>(top) / static_cast<double>(total) : 0.0;
    return r;
}

void ExpertCache::resetStats() {
    std::lock_guard<std::mutex> lk(m_);
    s_ = {};
    for (Expert& e : experts_) e.uses = 0;
}

} // namespace hydroxl
} // namespace agr
