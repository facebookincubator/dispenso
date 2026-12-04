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

// Allocation for containers' large buffers (ConcurrentVector's buckets). A freed buffer of 64 KB
// or more is kept for reuse instead of going back to malloc: buffers this large usually come
// straight from mmap and go back to the OS when freed, so a container built and dropped
// repeatedly would otherwise fault in fresh zeroed pages every time (about a thousand faults for
// 4 MB). Smaller buffers go straight to malloc, which keeps them in its heap anyway.
//
// There is a cache per NUMA node, each with its own lock. A buffer returns to the cache of the
// node whose thread allocated it, and is reused only by threads on that node. Each node's cache
// holds at most its share of the memory available to the process (see availablePhysicalMemory)
// divided by 1024, between 16 MB and 1 GB, and buffers up to half of that; it drops its oldest
// buffers to make room, and returns buffers idle for more than a second to malloc (when the cache
// is next used, or when an idle pool thread's sleep times out: see bufferCacheTrimIdle). Under
// AddressSanitizer, cached buffers are poisoned, so a use after free is still reported.
//
// Building the library with DISPENSO_BUFFER_CACHE_BYTES defined replaces the automatic budget
// with that many bytes per node; 0 turns the cache off.
//
// bufferAlloc returns memory aligned to `alignment` (at most 4096); bufferFree takes only the
// pointer (the size is kept in a header before it). Never returns null: throws std::bad_alloc
// (aborts without exceptions).
DISPENSO_DLL_ACCESS void* bufferAlloc(size_t bytes, size_t alignment);
DISPENSO_DLL_ACCESS void bufferFree(void* p);

// Returns buffers idle for more than a second to malloc, from every node's cache. Expiry otherwise
// happens only when a cache is used again, so a process that frees a large container and then
// goes quiet would keep its buffers. Idle pool threads call this when their sleep times out; it
// reads one line when nothing is cached, and sweeps at most every 250 ms.
DISPENSO_DLL_ACCESS void bufferCacheTrimIdle();

} // namespace detail
} // namespace dispenso
