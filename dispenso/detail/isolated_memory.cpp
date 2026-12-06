/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/isolated_memory.h>

#include <atomic>
#include <cstring>
#include <new>
#include <type_traits>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define DISPENSO_HAS_MMAP 1
#endif

namespace dispenso {
namespace detail {

namespace {

// The OS page size (4K if unknown).
size_t osPageSize() {
  static const size_t page = []() {
    size_t p = 0;
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    p = static_cast<size_t>(info.dwPageSize);
#elif defined(DISPENSO_HAS_MMAP)
    long s = sysconf(_SC_PAGESIZE);
    p = s > 0 ? static_cast<size_t>(s) : 0;
#endif
    return p > 0 ? p : size_t{4096};
  }();
  return page;
}

// Whether to map blocks from the OS: only where a page is exactly one block, so a mapping's
// alignment and rounding are the block's. Larger pages would round small runs up to a page, and
// smaller ones would not align to a block; the heap serves those.
bool mapsBlocks() {
#if defined(_WIN32) || defined(DISPENSO_HAS_MMAP)
  static const bool maps = osPageSize() == kIsolationBytes;
  return maps;
#else
  return false;
#endif
}

} // namespace

IsolatedBlock::IsolatedBlock(size_t minBytes) {
  size_t bytes = isolationRoundUp(minBytes);
  if (bytes == 0) {
    bytes = kIsolationBytes;
  }
  void* mem = nullptr;
  if (mapsBlocks()) {
#if defined(_WIN32)
    mem = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(DISPENSO_HAS_MMAP)
    mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
      mem = nullptr;
    }
#endif
  }
  mapped_ = mem != nullptr;
  if (!mem) {
    mem = alignedMallocOrThrow(bytes, kIsolationBytes);
    std::memset(mem, 0, bytes);
  }
  data_ = mem;
  size_ = bytes;
}

namespace {

void* mapBytes(size_t bytes) {
  if (!mapsBlocks()) {
    return alignedMalloc(bytes, kIsolationBytes);
  }
#if defined(_WIN32)
  return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(DISPENSO_HAS_MMAP)
  void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return mem == MAP_FAILED ? nullptr : mem;
#else
  return nullptr;
#endif
}

void unmapBytes(void* mem, size_t bytes) {
  if (!mapsBlocks()) {
    (void)bytes;
    alignedFree(mem);
    return;
  }
#if defined(_WIN32)
  (void)bytes;
  VirtualFree(mem, 0, MEM_RELEASE);
#elif defined(DISPENSO_HAS_MMAP)
  munmap(mem, bytes);
#else
  (void)mem;
  (void)bytes;
#endif
}

// Bytes of free runs kept for each run length (build-time knob; default 1 MiB). 0 turns the cache
// off, for memory-tight (e.g. embedded) builds: every run is then allocated when asked for and
// freed when returned.
#ifndef DISPENSO_ISOLATION_CACHE_BYTES
#define DISPENSO_ISOLATION_CACHE_BYTES (1u << 20)
#endif

constexpr size_t kCacheBytes = static_cast<size_t>(DISPENSO_ISOLATION_CACHE_BYTES);
// Runs of 1..kMaxCachedBlocks blocks are cached, each length in its own fixed-capacity slot;
// longer runs go straight to the OS (or the heap).
constexpr size_t kMaxCachedBlocks = 16;

// Slot k - 1 holds free runs of k blocks, up to kCacheBytes of them, behind a spin lock held only
// to push or pop a pointer. The slots' pointers share one flat array, each slot's run starting on
// a cache line of its own. (A slot type per size, nested one in the next, exceeds MSVC's limit on
// nested initializers.)
constexpr size_t slotCapacity(size_t blocks) {
  return kCacheBytes / (blocks * kIsolationBytes);
}
constexpr size_t kPointersPerLine = kDestructiveInterferenceSize / sizeof(void*);
constexpr size_t slotOffset(size_t slot) {
  size_t offset = 0;
  for (size_t k = 1; k <= slot; ++k) {
    offset += (slotCapacity(k) + kPointersPerLine - 1) / kPointersPerLine * kPointersPerLine;
  }
  return offset;
}
constexpr size_t kTotalSlotPointers = slotOffset(kMaxCachedBlocks);

// Per slot, computed at compile time so push and pop do no arithmetic beyond an index.
struct SlotTable {
  size_t offset[kMaxCachedBlocks];
  size_t capacity[kMaxCachedBlocks];
  constexpr SlotTable() : offset(), capacity() {
    for (size_t i = 0; i < kMaxCachedBlocks; ++i) {
      offset[i] = slotOffset(i);
      capacity[i] = slotCapacity(i + 1);
    }
  }
};
constexpr SlotTable kSlots{};

struct alignas(kDestructiveInterferenceSize) SlotHead {
  std::atomic<bool> locked{false};
  size_t count = 0;
};

struct BlockSlots {
  SlotHead heads[kMaxCachedBlocks];
  alignas(
      kDestructiveInterferenceSize) void* blocks[kTotalSlotPointers == 0 ? 1 : kTotalSlotPointers];

  static void lock(SlotHead& h) {
    while (h.locked.exchange(true, std::memory_order_acquire)) {
      while (h.locked.load(std::memory_order_relaxed)) {
        cpuRelax();
      }
    }
  }
  static void unlock(SlotHead& h) {
    h.locked.store(false, std::memory_order_release);
  }
  // n (blocks in a run) is 1..kMaxCachedBlocks.
  void* pop(size_t n) {
    if (kSlots.capacity[n - 1] == 0) {
      return nullptr;
    }
    SlotHead& h = heads[n - 1];
    void** mine = blocks + kSlots.offset[n - 1];
    lock(h);
    void* b = h.count != 0 ? mine[--h.count] : nullptr;
    unlock(h);
    return b;
  }
  bool push(size_t n, void* b) {
    if (kSlots.capacity[n - 1] == 0) {
      return false;
    }
    SlotHead& h = heads[n - 1];
    void** mine = blocks + kSlots.offset[n - 1];
    lock(h);
    const bool kept = h.count < kSlots.capacity[n - 1];
    if (kept) {
      mine[h.count++] = b;
    }
    unlock(h);
    return kept;
  }
};

BlockSlots& blockSlots() {
  // Trivially destructible, so usable by blocks freed during static destruction.
  static BlockSlots slots;
  return slots;
}
static_assert(
    std::is_trivially_destructible<BlockSlots>::value,
    "freed blocks may outlive statics");

} // namespace

IsolatedSpan allocIsolated(size_t numBlocks) {
  const size_t n = numBlocks == 0 ? 1 : numBlocks;
  if (n <= kMaxCachedBlocks && kCacheBytes != 0) {
    if (void* b = blockSlots().pop(n)) {
      return {b, n};
    }
  }
  void* mem = mapBytes(n * kIsolationBytes);
  if (!mem) {
#if defined(__cpp_exceptions)
    throw std::bad_alloc();
#else
    std::abort();
#endif
  }
  return {mem, n};
}

void freeIsolated(IsolatedSpan span) {
  if (!span.data) {
    return;
  }
  if (span.numBlocks <= kMaxCachedBlocks && kCacheBytes != 0 &&
      blockSlots().push(span.numBlocks, span.data)) {
    return;
  }
  unmapBytes(span.data, span.numBlocks * kIsolationBytes);
}

IsolatedBlock::~IsolatedBlock() {
  if (!data_) {
    return;
  }
  if (!mapped_) {
    alignedFree(data_);
    return;
  }
#if defined(_WIN32)
  VirtualFree(data_, 0, MEM_RELEASE);
#elif defined(DISPENSO_HAS_MMAP)
  munmap(data_, size_);
#endif
}

} // namespace detail
} // namespace dispenso
