/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Library-internal: included only by the library's own sources.

#pragma once

#include <cstdint>

#include <dispenso/detail/job_region.h>
#include <dispenso/detail/module_slot.h>
#include <dispenso/detail/per_thread_info.h>
#include <dispenso/detail/weyl_probe.h>
#include <dispenso/small_buffer_allocator.h>
#include <dispenso/task_set.h>

namespace dispenso {
namespace detail {

struct ThreadCounterPages;

// Everything the library keeps per thread, in one block laid out by when it is used, so a task's
// run touches few lines. Header code reaches its records (PerThreadInfo, the task stack, the
// region context, the small-buffer caches) through their own slots (see ModuleSlot), filled from
// here.
struct DISPENSO_CACHELINE_ALIGNED ThreadState {
  // Every schedule and every inline task.
  PerThreadInfo info;

  // Running a task set's task: the task stack's depth and innermost sets (pushed and popped
  // around every task) beside a concurrent set's work-stealing state (the pop floor and victim
  // sequence, when helping and stealing).
  DISPENSO_CACHELINE_ALIGNED int64_t popFloor = INT64_MIN;
  WeylProbe probe;
  ThreadTaskStack taskStack;
  // Every task set's construction and destruction: its counter page.
  ThreadCounterPages* counterPages = nullptr;
  // Set once the thread's counter pages are released (thread exit).
  bool counterPagesGone = false;

  // Every region task.
  DISPENSO_CACHELINE_ALIGNED RegionContext region;

  // Every small-buffer allocation and free: the cache entry of the buffer's size.
  DISPENSO_CACHELINE_ALIGNED SmallBufferThreadCaches caches = {};
  bool cachesBound = false;

  // An idle worker's look at the fork-join job entries (ThreadPool::helpOpenJobs): the pool, and
  // the generation of each slot's job this thread found nothing to take in.
  DISPENSO_CACHELINE_ALIGNED const void* openJobsPool = nullptr;
  uint64_t openJobsSeen[8] = {};
};

// The calling thread's block.
extern DISPENSO_THREAD_LOCAL ThreadState g_threadState;

#if defined(DISPENSO_SHARED_LIB) && !defined(_WIN32) && DISPENSO_HAS_INITIAL_EXEC_TLS
// In an ELF shared library the block, a dynamic-TLS variable, costs a __tls_get_addr call per
// access; it is too large for the static TLS left to dlopen()ed libraries, so the library reaches
// it through one initial-exec pointer slot instead, set on the thread's first access.
DISPENSO_INLINE ThreadState& threadState() {
  ThreadState* s = ModuleSlot<ThreadState>::get();
  if (DISPENSO_EXPECT(s == nullptr, false)) {
    s = &g_threadState;
    ModuleSlot<ThreadState>::get() = s;
  }
  return *s;
}
#else
// Linked into the executable, or a DLL (whose thread-locals are reached without a call): direct.
DISPENSO_INLINE ThreadState& threadState() {
  return g_threadState;
}
#endif

} // namespace detail
} // namespace dispenso
