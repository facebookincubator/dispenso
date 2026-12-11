/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>

#include <dispenso/platform.h>

// Memory for hot scheduler state that shares its isolation block with nothing else. Not a public
// header.
//
// The hardware prefetchers that move lines in groups (the L2 streamer, the adjacent-line
// prefetcher, and their counterparts on AMD and Arm cores) stay within an aligned 4 KB block, the
// smallest page they can assume to be physically contiguous. Data written hard in one such block
// therefore does not drag lines of another block into the writers' caches, however close the two
// are; inside one block it does, even lines 3.5 KB apart (Skylake-SP). Isolation is thus a matter
// of aligned 4 KB blocks, not of the OS page size: where pages are larger (16 KB on Apple and
// recent Android, 64 KB on some Arm servers), several blocks share a page and memory is spent
// accordingly.
//
// DISPENSO_ISOLATION_BYTES sets the block size (a power of two; define it the same way in every
// translation unit). DISPENSO_NO_REGION_ISOLATION (likewise) gives up isolation for memory: the
// state that would get blocks of its own is kept apart only by kDestructiveInterferenceSize, in
// the objects that own it. A hot neighbour can then slow the pool's threads down.
#ifndef DISPENSO_ISOLATION_BYTES
#define DISPENSO_ISOLATION_BYTES 4096
#endif

namespace dispenso {
namespace detail {

constexpr size_t kIsolationBytes = static_cast<size_t>(DISPENSO_ISOLATION_BYTES);
static_assert(
    kIsolationBytes >= 4 * kDestructiveInterferenceSize &&
        (kIsolationBytes & (kIsolationBytes - 1)) == 0,
    "DISPENSO_ISOLATION_BYTES must be a power of two of at least four interference sizes");

// Whole isolation blocks of zeroed, read-write memory, aligned to kIsolationBytes: mapped from the
// OS (mmap on POSIX, VirtualAlloc on Windows) where its page is exactly one block, otherwise
// block-aligned from the heap. The size is rounded up to whole blocks. Move-only; the memory is
// released when the owner is destroyed. Throws std::bad_alloc (or aborts without exceptions) if no
// memory can be had.
class IsolatedBlock {
 public:
  IsolatedBlock() = default;
  DISPENSO_DLL_ACCESS explicit IsolatedBlock(size_t minBytes);
  DISPENSO_DLL_ACCESS ~IsolatedBlock();

  IsolatedBlock(IsolatedBlock&& other) noexcept
      : data_(other.data_), size_(other.size_), mapped_(other.mapped_) {
    other.data_ = nullptr;
    other.size_ = 0;
  }
  IsolatedBlock& operator=(IsolatedBlock&& other) noexcept {
    if (this != &other) {
      IsolatedBlock old(static_cast<IsolatedBlock&&>(*this));
      data_ = other.data_;
      size_ = other.size_;
      mapped_ = other.mapped_;
      other.data_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }
  IsolatedBlock(const IsolatedBlock&) = delete;
  IsolatedBlock& operator=(const IsolatedBlock&) = delete;

  void* data() const {
    return data_;
  }
  size_t size() const {
    return size_;
  }

 private:
  void* data_ = nullptr;
  size_t size_ = 0;
  bool mapped_ = false;
};

// A run of whole isolation blocks from allocIsolated: where it starts and how many blocks it has.
struct IsolatedSpan {
  void* data = nullptr;
  size_t numBlocks = 0;
};

// Runs of isolation blocks for hot scheduler state (job descriptors and the like) that must share
// no block with anything else: a neighbour's writes would otherwise bounce the lines that
// participants poll, and where a caller keeps such state (its stack, say) is out of the library's
// hands. Runs of up to 16 blocks are kept in a central cache, one fixed-capacity slot per length,
// so a job can get and return one without a system call; longer runs are allocated and freed each
// time. The library build's DISPENSO_ISOLATION_CACHE_BYTES sets the bytes kept per length
// (default 1 MiB); 0 disables the cache. The memory is not zeroed. Throws std::bad_alloc (or
// aborts without exceptions) if no memory can be had.
DISPENSO_DLL_ACCESS IsolatedSpan allocIsolated(size_t numBlocks);
// Returns a run from allocIsolated (null data is ignored).
DISPENSO_DLL_ACCESS void freeIsolated(IsolatedSpan span);

// Isolation blocks needed to hold bytes (at least one).
constexpr size_t isolationBlocksFor(size_t bytes) {
  return bytes == 0 ? 1 : (bytes + kIsolationBytes - 1) / kIsolationBytes;
}
// bytes rounded up to whole isolation blocks.
constexpr size_t isolationRoundUp(size_t bytes) {
  return (bytes + kIsolationBytes - 1) / kIsolationBytes * kIsolationBytes;
}

} // namespace detail
} // namespace dispenso
