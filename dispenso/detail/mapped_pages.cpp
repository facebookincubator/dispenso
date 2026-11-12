/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/mapped_pages.h>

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

size_t MappedPages::pageSize() {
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
    return p > 4096 ? p : size_t{4096};
  }();
  return page;
}

MappedPages::MappedPages(size_t minBytes) {
  size_t page = pageSize();
  size_t bytes = (minBytes + page - 1) / page * page;
  if (bytes == 0) {
    bytes = page;
  }
  void* mem = nullptr;
#if defined(_WIN32)
  mem = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(DISPENSO_HAS_MMAP)
  mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    mem = nullptr;
  }
#endif
  mapped_ = mem != nullptr;
  if (!mem) {
    mem = alignedMallocOrThrow(bytes, page);
    std::memset(mem, 0, bytes);
  }
  data_ = mem;
  size_ = bytes;
}

namespace {

void* mapBytes(size_t bytes) {
#if defined(_WIN32)
  return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(DISPENSO_HAS_MMAP)
  void* mem = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return mem == MAP_FAILED ? nullptr : mem;
#else
  return alignedMalloc(bytes, MappedPages::pageSize());
#endif
}

void unmapBytes(void* mem, size_t bytes) {
#if defined(_WIN32)
  (void)bytes;
  VirtualFree(mem, 0, MEM_RELEASE);
#elif defined(DISPENSO_HAS_MMAP)
  munmap(mem, bytes);
#else
  (void)bytes;
  alignedFree(mem);
#endif
}

// Bytes of free blocks kept for each block size (build-time knob; default 1 MiB). 0 turns the
// cache off, for memory-tight (e.g. embedded) builds: every block is then mapped when allocated and
// unmapped when freed.
#ifndef DISPENSO_PAGE_CACHE_BYTES
#define DISPENSO_PAGE_CACHE_BYTES (1u << 20)
#endif

constexpr size_t kCacheBytes = static_cast<size_t>(DISPENSO_PAGE_CACHE_BYTES);
// Blocks of 1..kMaxCachedPages pages are cached, each size in its own fixed-capacity slot; larger
// blocks go straight to the OS.
constexpr size_t kMaxCachedPages = 16;
constexpr size_t kMinPageSize = 4096;

// Slot k - 1 holds free blocks of k pages: room for kCacheBytes of them at the smallest page size
// (a larger page size uses fewer entries), behind a spin lock held only to push or pop a pointer.
// The slots' pointers share one flat array, each slot's run starting on a cache line of its own.
// (A slot type per size, nested one in the next, exceeds MSVC's limit on nested initializers.)
constexpr size_t slotCapacity(size_t pages) {
  return kCacheBytes / (pages * kMinPageSize);
}
constexpr size_t kPointersPerLine = kDestructiveInterferenceSize / sizeof(void*);
constexpr size_t slotOffset(size_t slot) {
  size_t offset = 0;
  for (size_t k = 1; k <= slot; ++k) {
    offset += (slotCapacity(k) + kPointersPerLine - 1) / kPointersPerLine * kPointersPerLine;
  }
  return offset;
}
constexpr size_t kTotalSlotPointers = slotOffset(kMaxCachedPages);

// Per slot, computed at compile time so push and pop do no arithmetic beyond an index.
struct SlotTable {
  size_t offset[kMaxCachedPages];
  size_t capacity[kMaxCachedPages];
  constexpr SlotTable() : offset(), capacity() {
    for (size_t i = 0; i < kMaxCachedPages; ++i) {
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

struct PageSlots {
  SlotHead heads[kMaxCachedPages];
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
  // pages is 1..kMaxCachedPages.
  void* pop(size_t pages) {
    if (kSlots.capacity[pages - 1] == 0) {
      return nullptr;
    }
    SlotHead& h = heads[pages - 1];
    void** mine = blocks + kSlots.offset[pages - 1];
    lock(h);
    void* b = h.count != 0 ? mine[--h.count] : nullptr;
    unlock(h);
    return b;
  }
  bool push(size_t pages, void* b, size_t pageSize) {
    if (kSlots.capacity[pages - 1] == 0) {
      return false;
    }
    SlotHead& h = heads[pages - 1];
    void** mine = blocks + kSlots.offset[pages - 1];
    lock(h);
    const bool kept = h.count < kCacheBytes / (pages * pageSize);
    if (kept) {
      mine[h.count++] = b;
    }
    unlock(h);
    return kept;
  }
};

PageSlots& pageSlots() {
  // Trivially destructible, so usable by blocks freed during static destruction.
  static PageSlots slots;
  return slots;
}
static_assert(std::is_trivially_destructible<PageSlots>::value, "freed blocks may outlive statics");

} // namespace

PageSpan allocPages(size_t numPages) {
  const size_t pages = numPages == 0 ? 1 : numPages;
  if (pages <= kMaxCachedPages && kCacheBytes != 0) {
    if (void* b = pageSlots().pop(pages)) {
      return {b, pages};
    }
  }
  void* mem = mapBytes(pages * MappedPages::pageSize());
  if (!mem) {
#if defined(__cpp_exceptions)
    throw std::bad_alloc();
#else
    std::abort();
#endif
  }
  return {mem, pages};
}

void freePages(PageSpan span) {
  if (!span.data) {
    return;
  }
  const size_t page = MappedPages::pageSize();
  if (span.numPages <= kMaxCachedPages && kCacheBytes != 0 &&
      pageSlots().push(span.numPages, span.data, page)) {
    return;
  }
  unmapBytes(span.data, span.numPages * page);
}

MappedPages::~MappedPages() {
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
