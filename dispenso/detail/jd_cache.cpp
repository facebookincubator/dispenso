/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/jd_cache.h>

#include <dispenso/detail/mapped_pages.h>

namespace dispenso {
namespace detail {
namespace {

constexpr size_t kSlotsPerKind = 8;
constexpr uintptr_t kClassMask = 0xff;

// The capacity class of a block of at least `pages` pages: four steps per octave of pages.
uint32_t classFor(size_t pages, size_t* capacityPages) {
  size_t octave = 0;
  while ((size_t{4} << octave) < pages) {
    ++octave;
  }
  // Within the octave [4 << (octave - 1), 4 << octave): steps of (1 << octave) pages, or single
  // pages below 4.
  const size_t step = octave == 0 ? 1 : (size_t{1} << (octave - 1));
  const size_t base = octave == 0 ? 0 : (size_t{4} << (octave - 1));
  const size_t k = (pages - base + step - 1) / step; // 1..4 above base (1..4 for octave 0)
  *capacityPages = base + k * step;
  return static_cast<uint32_t>(octave * 4 + (k - 1) + 1); // never 0
}

// The capacity in pages of class cls (the inverse of classFor).
size_t capacityOfClass(uint32_t cls) {
  const size_t octave = (cls - 1) / 4;
  const size_t k = (cls - 1) % 4 + 1;
  const size_t step = octave == 0 ? 1 : (size_t{1} << (octave - 1));
  const size_t base = octave == 0 ? 0 : (size_t{4} << (octave - 1));
  return base + k * step;
}

struct alignas(kDestructiveInterferenceSize) KindSlots {
  std::atomic<uintptr_t> words[kSlotsPerKind];
};
struct alignas(kDestructiveInterferenceSize) KindStats {
  std::atomic<uint64_t> hits{0};
  std::atomic<uint64_t> misses{0};
  std::atomic<uint64_t> frees{0};
};

// Trivially destructible, so blocks released during static destruction still have somewhere to go.
struct Cache {
  KindSlots kinds[static_cast<size_t>(JdKind::kCount)];
  KindStats stats[static_cast<size_t>(JdKind::kCount)];
};

Cache& cache() {
  static Cache c;
  return c;
}

void bump(std::atomic<uint64_t>& counter) {
  counter.fetch_add(1, std::memory_order_relaxed);
}

} // namespace

JdBlock jdAcquire(JdKind kind, size_t bytes) {
  const size_t page = MappedPages::pageSize();
  size_t capPages;
  const uint32_t cls = classFor(pagesFor(bytes), &capPages);
  const size_t k = static_cast<size_t>(kind);
  for (std::atomic<uintptr_t>& w : cache().kinds[k].words) {
    uintptr_t v = w.load(std::memory_order_relaxed);
    if (v != 0 && (v & kClassMask) == cls &&
        w.compare_exchange_strong(v, 0, std::memory_order_acquire)) {
      bump(cache().stats[k].hits);
      return {reinterpret_cast<char*>(v & ~kClassMask), capPages * page, false};
    }
  }
  bump(cache().stats[k].misses);
  return {static_cast<char*>(allocPages(capPages).data), capPages * page, true};
}

void jdRelease(JdKind kind, const JdBlock& block) {
  if (block.data == nullptr) {
    return;
  }
  const size_t page = MappedPages::pageSize();
  size_t capPages;
  const uint32_t cls = classFor(block.bytes / page, &capPages);
  const uintptr_t v = reinterpret_cast<uintptr_t>(block.data) | cls;
  const size_t k = static_cast<size_t>(kind);
  for (std::atomic<uintptr_t>& w : cache().kinds[k].words) {
    uintptr_t none = 0;
    if (w.load(std::memory_order_relaxed) == 0 &&
        w.compare_exchange_strong(none, v, std::memory_order_release)) {
      return;
    }
  }
  // Full: the block replaces one of another size, which is freed instead. Blocks of sizes nobody
  // asks for any more (pools of other sizes, a pool before a resize) would otherwise hold every
  // slot, and each block of the size in use would be mapped and freed again on every acquire.
  for (std::atomic<uintptr_t>& w : cache().kinds[k].words) {
    uintptr_t old = w.load(std::memory_order_relaxed);
    if (old != 0 && (old & kClassMask) != cls &&
        w.compare_exchange_strong(old, v, std::memory_order_acq_rel)) {
      bump(cache().stats[k].frees);
      freePages(PageSpan{
          reinterpret_cast<char*>(old & ~kClassMask),
          capacityOfClass(static_cast<uint32_t>(old & kClassMask))});
      return;
    }
  }
  bump(cache().stats[k].frees);
  freePages(PageSpan{block.data, capPages});
}

JdCacheStats jdCacheStats(JdKind kind) {
  const KindStats& s = cache().stats[static_cast<size_t>(kind)];
  return {
      s.hits.load(std::memory_order_relaxed),
      s.misses.load(std::memory_order_relaxed),
      s.frees.load(std::memory_order_relaxed)};
}

} // namespace detail
} // namespace dispenso
