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

} // namespace detail
} // namespace dispenso
