/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file small_buffer_allocator.h
 * @ingroup group_alloc
 * A file providing SmallBufferAllocator.  This allocator can allocate and deallocate chunks of a
 * set size in a way that is efficient and scales quite well across many threads.
 **/

#pragma once

#include <cstddef>

#include <dispenso/detail/math.h>
#include <dispenso/platform.h>

namespace dispenso {

/**
 * Set a standard for the maximum chunk size for use within dispenso.  The reason for this limit is
 * that there are diminishing returns after a certain size, and each new pool has it's own memory
 * overhead.
 **/
constexpr size_t kMaxSmallBufferSize = 256;

namespace detail {

DISPENSO_DLL_ACCESS char* allocSmallBufferImpl(size_t ordinal);
DISPENSO_DLL_ACCESS void deallocSmallBufferImpl(size_t ordinal, void* buf);

constexpr size_t kNumSmallBufferOrdinals = 7; // block sizes 4, 8, ..., 256

// The calling thread's buffer cache for each block size, owned by the library (its thread-local
// arrays). Header code pops and pushes here without calling into the library; the library refills
// and flushes. `limit` stays 0 until the library has registered the thread's cleanup for that size
// (so that buffers cached here return to the central store when the thread exits), which sends the
// first dealloc of each size on a thread through the library.
struct SmallBufferThreadCache {
  char** buffers;
  size_t* count;
  size_t limit;
};
struct SmallBufferThreadCaches {
  SmallBufferThreadCache bySize[kNumSmallBufferOrdinals];
};

// The calling thread's caches (set up on the thread's first call).
DISPENSO_DLL_ACCESS SmallBufferThreadCaches* smallBufferThreadCachesImpl();

#if defined(_WIN32)
// Thread-locals are never shared between DLLs, so each module has its own slot.
#define DISPENSO_MODULE_LOCAL
#define DISPENSO_MODULE_TLS DISPENSO_THREAD_LOCAL
#else
// Hidden: one slot per module (not merged across shared objects at load time), so every access is
// to the module's own variable. Where it is known to be safe (see DISPENSO_HAS_INITIAL_EXEC_TLS),
// initial-exec makes each access an offset from the thread pointer rather than a call; the slot
// is one pointer, well within the static TLS reserved for dlopen()ed libraries.
#define DISPENSO_MODULE_LOCAL __attribute__((visibility("hidden")))
#if DISPENSO_HAS_INITIAL_EXEC_TLS
#define DISPENSO_MODULE_TLS __thread __attribute__((tls_model("initial-exec")))
#else
#define DISPENSO_MODULE_TLS DISPENSO_THREAD_LOCAL
#endif
#endif

// This module's pointer to the calling thread's caches.
template <int kUnused = 0>
struct DISPENSO_MODULE_LOCAL SmallBufferCachesSlot {
  static DISPENSO_MODULE_TLS SmallBufferThreadCaches* caches;
};
template <int kUnused>
DISPENSO_MODULE_TLS SmallBufferThreadCaches* SmallBufferCachesSlot<kUnused>::caches = nullptr;

inline SmallBufferThreadCaches* smallBufferThreadCaches() {
  SmallBufferThreadCaches* c = SmallBufferCachesSlot<>::caches;
  if (DISPENSO_EXPECT(c == nullptr, false)) {
    c = smallBufferThreadCachesImpl();
    SmallBufferCachesSlot<>::caches = c;
  }
  return c;
}

DISPENSO_DLL_ACCESS size_t approxBytesAllocatedSmallBufferImpl(size_t ordinal);

// This has the effect of selecting actual block sizes starting with 4 bytes.  Smaller requests
// (e.g. 1 byte, 2 bytes) will still utilize 4-byte blocks.  Choice of 4 bytes as the smallest
// mainly aligns to sizeof(ptr) on 32-bit platforms, where we'd expect most common use cases to be
// no smaller than one pointer.  Retaining 4-byte buckets on 64-bit platforms doesn't cost much
// (tiny startup/teardown cost, and trivial amount of memory) when not using 4-byte or smaller
// allocations, and makes the code simpler.
constexpr size_t getOrdinal(size_t blockSize) {
  // floor(log2): a size that is not a power of two maps to the class below it (see
  // kIsValidSmallBufferSize).
  return static_cast<size_t>(std::max<ssize_t>(0, static_cast<ssize_t>(log2const(blockSize)) - 2));
}

// Sizes up to 4 share the 4-byte class; above that, a block class is chosen by floor(log2(size)),
// so a size that is not a power of two would get a block smaller than itself (24 bytes -> a
// 16-byte block, overlapping its neighbour).
template <size_t kBlockSize>
constexpr bool kIsValidSmallBufferSize = kBlockSize > 0 &&
    (kBlockSize <= 4 || (kBlockSize & (kBlockSize - 1)) == 0);

template <size_t kBlockSize>
inline std::enable_if_t<(kBlockSize <= kMaxSmallBufferSize), char*> allocSmallOrLarge() {
#if defined(DISPENSO_NO_SMALL_BUFFER_ALLOCATOR)
  return reinterpret_cast<char*>(alignedMallocOrThrow(kBlockSize, kBlockSize));
#else
  constexpr size_t kOrdinal = getOrdinal(kBlockSize);
  SmallBufferThreadCache& cache = smallBufferThreadCaches()->bySize[kOrdinal];
  size_t n = *cache.count;
  if (DISPENSO_EXPECT(n > 0, true)) {
    *cache.count = n - 1;
    return cache.buffers[n - 1];
  }
  return allocSmallBufferImpl(kOrdinal);
#endif // DISPENSO_NO_SMALL_BUFFER_ALLOCATOR
}

template <size_t kBlockSize>
inline std::enable_if_t<(kBlockSize > kMaxSmallBufferSize), char*> allocSmallOrLarge() {
  return reinterpret_cast<char*>(alignedMallocOrThrow(kBlockSize, kBlockSize));
}

template <size_t kBlockSize>
inline std::enable_if_t<(kBlockSize <= kMaxSmallBufferSize), void> deallocSmallOrLarge(void* buf) {
#if defined(DISPENSO_NO_SMALL_BUFFER_ALLOCATOR)
  alignedFree(buf);
#else
  constexpr size_t kOrdinal = getOrdinal(kBlockSize);
  SmallBufferThreadCache& cache = smallBufferThreadCaches()->bySize[kOrdinal];
  size_t n = *cache.count;
  // Leave the push that fills the cache to the library, which then flushes part of it.
  if (DISPENSO_EXPECT(n + 1 < cache.limit, true)) {
    cache.buffers[n] = static_cast<char*>(buf);
    *cache.count = n + 1;
    return;
  }
  deallocSmallBufferImpl(kOrdinal, buf);
#endif // DISPENSO_NO_SMALL_BUFFER_ALLOCATOR
}

template <size_t kBlockSize>
inline std::enable_if_t<(kBlockSize > kMaxSmallBufferSize), void> deallocSmallOrLarge(void* buf) {
  alignedFree(buf);
}

} // namespace detail

/**
 * Allocate a small buffer from a small buffer pool.
 *
 * @tparam kBlockSize The size of the block to allocate.  Must be a power of two (sizes up to 4 are
 * also accepted and use 4-byte blocks); checked at compile time.
 * @return The pointer to the allocated block of memory.
 * @note: The returned buffer must be returned to the pool via deallocSmallBuffer templatized on the
 * same block size.  If kBlockSize > kMaxSmallBufferSize, this function falls back on alignedMalloc.
 * If DISPENSO_NO_SMALL_BUFFER_ALLOCATOR is defined, we will always fall back on
 * alignedMalloc/alignedFree.
 **/
template <size_t kBlockSize>
inline char* allocSmallBuffer() {
  static_assert(
      detail::kIsValidSmallBufferSize<kBlockSize>,
      "allocSmallBuffer: the block size must be a power of two (round up, e.g. with "
      "detail::nextPow2(sizeof(T)))");
  return detail::allocSmallOrLarge<kBlockSize>();
}
/**
 * Free a small buffer from a small buffer pool.
 *
 * @tparam kBlockSize The size of the block to allocate.  Must be a power of two (sizes up to 4 are
 * also accepted and use 4-byte blocks); checked at compile time.
 * @param buf the pointer to block of memory to return to the pool.  Must have been allocated with
 * allocSmallBuffer templatized on the same block size.
 * @note: If kBlockSize > kMaxSmallBufferSize, this function falls back on alignedFree.
 **/
template <size_t kBlockSize>
inline void deallocSmallBuffer(void* buf) {
  static_assert(
      detail::kIsValidSmallBufferSize<kBlockSize>,
      "deallocSmallBuffer: the block size must be a power of two (round up, e.g. with "
      "detail::nextPow2(sizeof(T)))");
  detail::deallocSmallOrLarge<kBlockSize>(buf);
}

/**
 * Get the approximate bytes allocated for a single small buffer pool (associated with
 *kBlockSize). This function is not highly performant and locks, and should only be used for
 *diagnostics (e.g. tests).
 *
 * @tparam kBlockSize The block size for the pool to query.
 **/
template <size_t kBlockSize>
size_t approxBytesAllocatedSmallBuffer() {
  static_assert(
      detail::kIsValidSmallBufferSize<kBlockSize>,
      "approxBytesAllocatedSmallBuffer: the block size must be a power of two");
  return detail::approxBytesAllocatedSmallBufferImpl(detail::getOrdinal(kBlockSize));
}

} // namespace dispenso
