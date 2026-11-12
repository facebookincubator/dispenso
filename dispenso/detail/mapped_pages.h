/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>

#include <dispenso/platform.h>

namespace dispenso {
namespace detail {

// Whole pages of zeroed, read-write memory that share no page with any other allocation: mapped
// from the OS (mmap on POSIX, VirtualAlloc on Windows), or page-aligned from the heap where that
// is unavailable or fails. The size is rounded up to whole pages of at least 4K. Move-only; the
// pages are released when the owner is destroyed. Throws std::bad_alloc (or aborts without
// exceptions) if no memory can be had.
class MappedPages {
 public:
  MappedPages() = default;
  DISPENSO_DLL_ACCESS explicit MappedPages(size_t minBytes);
  DISPENSO_DLL_ACCESS ~MappedPages();

  MappedPages(MappedPages&& other) noexcept
      : data_(other.data_), size_(other.size_), mapped_(other.mapped_) {
    other.data_ = nullptr;
    other.size_ = 0;
  }
  MappedPages& operator=(MappedPages&& other) noexcept {
    if (this != &other) {
      MappedPages old(static_cast<MappedPages&&>(*this));
      data_ = other.data_;
      size_ = other.size_;
      mapped_ = other.mapped_;
      other.data_ = nullptr;
      other.size_ = 0;
    }
    return *this;
  }
  MappedPages(const MappedPages&) = delete;
  MappedPages& operator=(const MappedPages&) = delete;

  void* data() const {
    return data_;
  }
  size_t size() const {
    return size_;
  }

  // The granularity sizes are rounded to: the system page size, or 4K if that is smaller or
  // unknown.
  DISPENSO_DLL_ACCESS static size_t pageSize();

 private:
  void* data_ = nullptr;
  size_t size_ = 0;
  bool mapped_ = false;
};

// A block of whole pages from allocPages: where it starts and how many pages it has.
struct PageSpan {
  void* data = nullptr;
  size_t numPages = 0;
};

// Blocks of whole pages for hot scheduler state (job descriptors and the like) that must share no
// page with anything else: a neighbour's writes would otherwise bounce the lines that participants
// poll (through the adjacent-line and streaming prefetchers, which work within a page), and where
// a caller keeps such state (its stack, say) is out of the library's hands. Blocks of up to 16
// pages are kept in a central cache, one fixed-capacity slot per size, so a job can get and return
// one without a system call; larger blocks are mapped and unmapped each time. The library build's
// DISPENSO_PAGE_CACHE_BYTES sets the bytes kept per size (default 1 MiB); 0 disables the cache.
// The memory is not zeroed. Throws std::bad_alloc (or aborts without exceptions) if no memory can
// be had.
DISPENSO_DLL_ACCESS PageSpan allocPages(size_t numPages);
// Returns a block from allocPages (null data is ignored).
DISPENSO_DLL_ACCESS void freePages(PageSpan pages);

// Pages needed to hold bytes (at least one).
inline size_t pagesFor(size_t bytes) {
  const size_t page = MappedPages::pageSize();
  const size_t n = (bytes + page - 1) / page;
  return n == 0 ? 1 : n;
}

} // namespace detail
} // namespace dispenso
