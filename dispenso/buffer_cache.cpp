/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/buffer_cache.h>

#include <dispenso/cpu_set.h>
#include <dispenso/detail/system_memory.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <new>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define DISPENSO_BUFFER_CACHE_ASAN 1
#endif
#if __has_feature(memory_sanitizer)
#define DISPENSO_BUFFER_CACHE_MSAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__) && !defined(DISPENSO_BUFFER_CACHE_ASAN)
#define DISPENSO_BUFFER_CACHE_ASAN 1
#endif
#if defined(DISPENSO_BUFFER_CACHE_ASAN)
#include <sanitizer/asan_interface.h>
#endif
#if defined(DISPENSO_BUFFER_CACHE_MSAN)
#include <sanitizer/msan_interface.h>
#endif

namespace dispenso {
namespace detail {

namespace {

// Cached buffers' sizes are rounded up to a multiple of this, so requests of nearly equal size
// match exactly. A size quantum, not a page: the buffers come from malloc, not page-aligned.
constexpr size_t kSizeQuantum = 4096;
// Buffers below this go to malloc and back (malloc keeps them in its heap anyway).
constexpr size_t kBufferCacheMin = 64 * 1024;
// A node's budget: its share of the memory available to the process, / 1024, within these bounds.
// Building the library with DISPENSO_BUFFER_CACHE_BYTES set replaces this rule with that many
// bytes per node (0 turns the cache off); see buffer_cache.h.
constexpr size_t kMinNodeBudget = size_t{16} << 20;
constexpr size_t kMaxNodeBudget = size_t{1} << 30;
constexpr size_t kMaxEntries = 64;
// Buffers unused this long go back to malloc (checked whenever the cache is used: no thread).
constexpr int64_t kMaxIdleNs = 1000 * 1000 * 1000;
// At most one bufferCacheTrimIdle sweep per this long.
constexpr int64_t kTrimIntervalNs = 250 * 1000 * 1000;

// Buffers cached across all nodes (changed under the nodes' locks), so an idle trim with nothing
// cached reads one line; and when the next trim may run.
std::atomic<size_t> g_cachedBuffers{0};
std::atomic<int64_t> g_nextTrimNs{0};
// One cache per NUMA node (beyond kMaxNodes, nodes share): a buffer goes back to the cache of the
// node whose thread allocated it (for serial fills, the thread that first wrote its pages), and a
// thread reuses only its own node's buffers, since remote memory for long-lived data would cost
// more than the page faults saved. Each node's cache has its own lock.
constexpr size_t kMaxNodes = 8;

// Header just before the returned pointer: the allocation, its size, and its cache node.
struct Header {
  void* raw;
  size_t total;
  size_t node;
};

int64_t nowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// While a buffer sits in the cache it is poisoned (ASan reports any use as use-after-poison);
// handed out again, it is unpoisoned and, under MSan, marked uninitialized as malloc's would be.
void poison(void* raw, size_t total) {
#if defined(DISPENSO_BUFFER_CACHE_ASAN)
  ASAN_POISON_MEMORY_REGION(raw, total);
#endif
  (void)raw;
  (void)total;
}
void unpoison(void* raw, size_t total) {
#if defined(DISPENSO_BUFFER_CACHE_ASAN)
  ASAN_UNPOISON_MEMORY_REGION(raw, total);
#endif
#if defined(DISPENSO_BUFFER_CACHE_MSAN)
  __msan_allocated_memory(raw, total);
#endif
  (void)raw;
  (void)total;
}

// Entries in the order they were cached (oldest first).
struct Cache {
  std::mutex mu;
  void* raw[kMaxEntries];
  size_t total[kMaxEntries];
  int64_t when[kMaxEntries];
  size_t count = 0;
  size_t bytes = 0;
  size_t budget = kMinNodeBudget;

  void removeAt(size_t i) {
    g_cachedBuffers.fetch_sub(1, std::memory_order_relaxed);
    bytes -= total[i];
    for (size_t j = i + 1; j < count; ++j) {
      raw[j - 1] = raw[j];
      total[j - 1] = total[j];
      when[j - 1] = when[j];
    }
    --count;
  }

  // Moves entries idle longer than kMaxIdleNs to out (to be freed outside the lock).
  size_t expire(int64_t now, void** outRaw, size_t* outTotal) {
    size_t n = 0;
    while (count > 0 && now - when[0] > kMaxIdleNs) {
      outRaw[n] = raw[0];
      outTotal[n] = total[0];
      ++n;
      removeAt(0);
    }
    return n;
  }
};

void freeAll(void** raw, const size_t* total, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    unpoison(raw[i], total[i]);
    std::free(raw[i]);
  }
}

size_t numCaches() {
  static const size_t n = std::min<size_t>(
      kMaxNodes, static_cast<size_t>(std::max<int32_t>(1, CpuSet::totalNumaNodes())));
  return n;
}

size_t nodeBudget() {
  static const size_t b = []() {
#if defined(DISPENSO_BUFFER_CACHE_BYTES)
    return static_cast<size_t>(DISPENSO_BUFFER_CACHE_BYTES);
#else
    const size_t perNode = availablePhysicalMemory() / numCaches();
    return std::min(kMaxNodeBudget, std::max(kMinNodeBudget, perNode / 1024));
#endif // DISPENSO_BUFFER_CACHE_BYTES
  }();
  return b;
}

bool cacheOn() {
  return nodeBudget() > 0;
}

// The largest buffer worth caching: half a node's budget, so a container that fits keeps its
// largest bucket.
size_t maxCachedBuffer() {
  return nodeBudget() / 2;
}

// Never destroyed: containers with static storage may free buffers after it would have been.
Cache& cache(size_t node) {
  static Cache* c = []() {
    Cache* cs = new Cache[kMaxNodes];
    for (size_t i = 0; i < kMaxNodes; ++i) {
      cs[i].budget = nodeBudget();
    }
    return cs;
  }();
  return c[node];
}

size_t myNode() {
  if (numCaches() == 1) {
    return 0;
  }
  const int32_t n = CpuSet::currentNumaNode();
  return n < 0 ? 0 : static_cast<size_t>(n) % numCaches();
}

void* take(size_t node, size_t total) {
  Cache& c = cache(node);
  void* expiredRaw[kMaxEntries];
  size_t expiredTotal[kMaxEntries];
  size_t expired;
  void* got = nullptr;
  {
    std::lock_guard<std::mutex> lock(c.mu);
    expired = c.expire(nowNs(), expiredRaw, expiredTotal);
#if defined(DISPENSO_BUFFER_CACHE_ASAN)
    // Oldest match: the longest a freed buffer stays poisoned before reuse.
    for (size_t i = 0; i < c.count; ++i) {
#else
    // Newest match: the most likely still in cache.
    for (size_t i = c.count; i-- > 0;) {
#endif
      // An exact match, so the header bufferAlloc writes (total) is the buffer's capacity. A
      // looser match (a larger buffer for a smaller request) would have to keep the buffer's own
      // size in the header, or put, the budget and expiry would lose the difference.
      if (c.total[i] == total) {
        got = c.raw[i];
        c.removeAt(i);
        break;
      }
    }
  }
  freeAll(expiredRaw, expiredTotal, expired);
  if (got) {
    unpoison(got, total);
  }
  return got;
}

// Keeps raw, making room by dropping the oldest entries.
void put(size_t node, void* raw, size_t total) {
  Cache& c = cache(node);
  void* dropRaw[kMaxEntries + 1];
  size_t dropTotal[kMaxEntries + 1];
  size_t dropped;
  poison(raw, total);
  {
    std::lock_guard<std::mutex> lock(c.mu);
    const int64_t now = nowNs();
    dropped = c.expire(now, dropRaw, dropTotal);
    while (c.count > 0 && (c.count == kMaxEntries || c.bytes + total > c.budget)) {
      dropRaw[dropped] = c.raw[0];
      dropTotal[dropped] = c.total[0];
      ++dropped;
      c.removeAt(0);
    }
    c.raw[c.count] = raw;
    c.total[c.count] = total;
    c.when[c.count] = now;
    ++c.count;
    g_cachedBuffers.fetch_add(1, std::memory_order_relaxed);
    c.bytes += total;
  }
  freeAll(dropRaw, dropTotal, dropped);
}

[[noreturn]] void outOfMemory() {
#if defined(__cpp_exceptions)
  throw std::bad_alloc();
#else
  std::abort();
#endif // __cpp_exceptions
}

} // namespace

void* bufferAlloc(size_t bytes, size_t alignment) {
  alignment = std::max(alignment, size_t{16});
  // Reserve space for the header and the worst-case padding for the requested alignment.
  const size_t overhead = sizeof(Header) + (alignment - 1);
  if (bytes > ~size_t{0} - overhead - kSizeQuantum) {
    outOfMemory();
  }
  size_t total = bytes + overhead;
  const bool large = total >= kBufferCacheMin && cacheOn();
  if (large) {
    total = (total + kSizeQuantum - 1) / kSizeQuantum * kSizeQuantum;
  }
  const size_t node = large ? myNode() : 0;
  void* raw = (large && total <= maxCachedBuffer()) ? take(node, total) : nullptr;
  if (!raw) {
    raw = std::malloc(total);
    if (!raw) {
      outOfMemory();
    }
  }
  uintptr_t base = (reinterpret_cast<uintptr_t>(raw) + overhead) & ~(alignment - 1);
  void* header = reinterpret_cast<Header*>(base) - 1;
  new (header) Header{raw, total, node};
  return reinterpret_cast<void*>(base);
}

void bufferCacheTrimIdle() {
  if (g_cachedBuffers.load(std::memory_order_relaxed) == 0) {
    return;
  }
  const int64_t now = nowNs();
  int64_t next = g_nextTrimNs.load(std::memory_order_relaxed);
  if (now < next ||
      !g_nextTrimNs.compare_exchange_strong(
          next, now + kTrimIntervalNs, std::memory_order_relaxed)) {
    return;
  }
  for (size_t node = 0; node < numCaches(); ++node) {
    Cache& c = cache(node);
    void* expiredRaw[kMaxEntries];
    size_t expiredTotal[kMaxEntries];
    size_t expired;
    {
      std::lock_guard<std::mutex> lock(c.mu);
      expired = c.expire(now, expiredRaw, expiredTotal);
    }
    freeAll(expiredRaw, expiredTotal, expired);
  }
}

void bufferFree(void* p) {
  if (!p) {
    return;
  }
  const Header* h = reinterpret_cast<const Header*>(p) - 1;
  void* raw = h->raw;
  const size_t total = h->total;
  const size_t node = h->node;
  if (total >= kBufferCacheMin && total <= maxCachedBuffer() && cacheOn()) {
    put(node, raw, total);
    return;
  }
  std::free(raw);
}

} // namespace detail
} // namespace dispenso
