/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <dispenso/detail/mapped_pages.h>

#include <cstring>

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
